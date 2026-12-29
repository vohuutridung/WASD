"""Gaussian-smoothed teacher DLA geometry, with exact full-vocabulary mixtures.

The only approximation is Monte Carlo integration over mixture samples, drawn
from the teacher mixture P (forward) or the comparison mixture Q (reverse).
The chain-rule estimator is KL(p||r) - E_P KL(p(v|z)||r(v|z)), or the same with
p and r exchanged; its first-order gradient is evaluated directly and saved,
with no teacher or kernel graph.
"""
import math
from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .dlakd import DLAFeatures, _assistant_log_probs, _assistant_pullback


@contextmanager
def _full_precision(device):
    # Autocast/TF32 must not coarsen the distances, particularly for narrow
    # kernels; restore the surrounding training policy afterwards.
    previous = torch.get_float32_matmul_precision() if device.type == "cuda" else None
    try:
        if previous is not None:
            torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        if previous is not None:
            torch.set_float32_matmul_precision(previous)


def _centered_projection(features, start, end, dtype, weight, mean_weight_sq, eps):
    a = features.normalized_chunk(start, end, dtype).detach()
    a = a - a.mean(dim=1, keepdim=True)
    scale = ((a.square().sum((1, 2)) + eps) * mean_weight_sq).clamp_min(torch.finfo(dtype).tiny)
    return a / scale.sqrt()[:, None, None]  # [C,R,d]


def _project(a, weight):
    return (a @ weight.T).transpose(1, 2)  # [C,V,R]


def _selected_projection(a, weight, indices):
    # Avoid expanding the entire vocabulary for calibration or sampled centers.
    return torch.bmm(weight[indices], a.transpose(1, 2))


@torch.no_grad()
def calibration_distances(teacher_logits, labels, features, *, eps=1e-8, max_contexts=64, top_tokens=8):
    """Fixed-size, zero-padded positive pair distances among teacher top tokens.

    This inexpensive calibration projects only selected tokens, not V tokens.
    The contexts are evenly spaced among the supervised positions.
    """
    vocab = teacher_logits.shape[-1]
    k = min(vocab, top_tokens)
    pairs = torch.triu_indices(k, k, offset=1, device=teacher_logits.device)
    out = torch.zeros(max_contexts * pairs.shape[1], device=teacher_logits.device, dtype=torch.float32)
    positions = labels.reshape(-1).ne(-100).nonzero(as_tuple=True)[0]
    n = positions.numel()
    if not n or k < 2:
        return out
    # Use at most max_contexts, including both endpoints when possible.
    chosen = torch.linspace(0, n - 1, min(n, max_contexts), device=positions.device).long()
    with _full_precision(teacher_logits.device):
        weight = features.unembedding.detach().float()
        mean_weight_sq = weight.norm().square() / vocab
        # Only collect the selected residual positions.
        selected = DLAFeatures(
            tuple(x.index_select(0, chosen) for x in features.components),
            features.final_residual.index_select(0, chosen), features.norm_weight,
            features.norm_eps, features.layer_norm, features.unembedding,
        )
        a = _centered_projection(selected, 0, len(chosen), torch.float32, weight, mean_weight_sq, eps)
        indices = teacher_logits.detach().reshape(-1, vocab).index_select(0, positions[chosen]).topk(k, dim=-1).indices
        phi = _selected_projection(a, weight, indices)
        distances = (phi[:, pairs[0]] - phi[:, pairs[1]]).norm(dim=-1).flatten()
        out[:distances.numel()] = distances
    return out


class GMDState:
    """Run-local fixed/fallback bandwidth and dedicated Monte Carlo RNG."""
    def __init__(self, sigma=None, sigma_scale=0.25, seed=0, bandwidth="fixed"):
        if bandwidth not in {"fixed", "adaptive"}:
            raise ValueError("GMD bandwidth must be fixed or adaptive")
        if bandwidth == "adaptive" and sigma is not None:
            raise ValueError("--gmd-sigma is only valid with --gmd-bandwidth fixed; adaptive uses --gmd-sigma-scale")
        if sigma is not None and (not math.isfinite(sigma) or sigma <= 0):
            raise ValueError("gmd_sigma must be finite and positive")
        if not math.isfinite(sigma_scale) or sigma_scale <= 0:
            raise ValueError("gmd_sigma_scale must be finite and positive")
        self.sigma = sigma
        self.sigma_scale = sigma_scale
        self.bandwidth = bandwidth
        self.median_distance = None
        self.source = "fixed" if sigma is not None else "pending"
        self.seed = seed
        self.generator = None
        self.weight_generator = None

    def rng(self, device):
        if self.generator is None:
            self.generator = torch.Generator(device=device)
            self.generator.manual_seed(self.seed)
        return self.generator

    def weight_rng(self, device):
        """Separate stream, so KL weighting never changes the GMD samples."""
        if self.weight_generator is None:
            self.weight_generator = torch.Generator(device=device)
            self.weight_generator.manual_seed(self.seed + 15485863)
        return self.weight_generator

    def resolve(self, teacher_logits, labels, features, eps):
        """Calibrate global fixed/fallback sigma once across all ranks."""
        if self.sigma is not None:
            return self.sigma
        distances = calibration_distances(teacher_logits, labels, features, eps=eps)
        if dist.is_available() and dist.is_initialized():
            gathered = [torch.empty_like(distances) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, distances)
            distances = torch.cat(gathered)
        positive = distances[torch.isfinite(distances) & (distances > 0)]
        if positive.numel():
            self.median_distance = positive.median().item()
            self.sigma = self.sigma_scale * self.median_distance
            self.source = "calibrated"
            return self.sigma
        # All-ignored or degenerate top-token geometry: keep calibration pending.
        # This temporary value is explicitly logged and never becomes the fixed bandwidth.
        return 0.01


def _adaptive_sigma(a, weight, log_p, scale, fallback, top_tokens=8):
    """One teacher-only bandwidth per context, using positive finite distances.

    The lower median matches Tensor.median() used in global calibration.
    Project only top-k tokens; full-vocabulary density evaluation is unchanged.
    A context without any valid positive distance uses the global fallback.
    """
    k = min(weight.shape[0], top_tokens)
    if k < 2:
        return a.new_full((a.shape[0],), fallback), a.new_ones((a.shape[0],), dtype=torch.bool)
    indices = log_p.topk(k, dim=-1).indices
    phi = _selected_projection(a, weight, indices)
    pairs = torch.triu_indices(k, k, offset=1, device=a.device)
    distances = (phi[:, pairs[0]] - phi[:, pairs[1]]).norm(dim=-1)
    valid = torch.isfinite(distances) & (distances > 0)
    counts = valid.sum(dim=-1)
    ordered = distances.masked_fill(~valid, float("inf")).sort(dim=-1).values
    median = ordered.gather(1, ((counts - 1).clamp_min(0) // 2).unsqueeze(1)).squeeze(1)
    sigma = median * scale
    use_fallback = (counts == 0) | ~torch.isfinite(sigma) | (sigma <= 0)
    return torch.where(use_fallback, fallback, sigma), use_fallback


def _log_kernel(phi, anchors, noise, indices, start, sigma):
    """Relative log Gaussian [C,M,K], omitting the common -||noise||²/2.

    z = anchor + sigma * noise. Using the anchor displacement instead of z
    avoids cancellation of the sampled Gaussian's own squared distance for
    small sigma. All similarities are still computed by matrix multiplication.
    """
    phi_t = phi.transpose(1, 2)
    distance_sq = (anchors.square().sum(-1, keepdim=True) + torch.linalg.vector_norm(phi, dim=-1).square()[:, None, :]
                   - 2 * torch.bmm(anchors, phi_t)).clamp_min_(0)
    cross = torch.bmm(noise, phi_t) - (noise * anchors).sum(-1, keepdim=True)
    if torch.is_tensor(sigma):
        sigma = sigma[:, None, None]
    kernel = -0.5 * (distance_sq / sigma) / sigma + cross / sigma
    # The selected component has exactly zero displacement, even in FP32.
    local = indices - start
    inside = (local >= 0) & (local < phi.shape[1])
    safe = local.clamp(0, phi.shape[1] - 1).unsqueeze(-1)
    old = kernel.gather(-1, safe)
    kernel.scatter_(-1, safe, torch.where(inside.unsqueeze(-1), torch.zeros_like(old), old))
    return kernel


def _estimate(log_p, log_r, kernel_blocks, estimator, interp=1.0, reverse=False):
    """Compute per-context estimates and exact per-sample logit derivatives.

    Forward: (1-interp) * KL(p||r) + interp * KL(P||Q), with samples z ~ P.
    Reverse: (1-interp) * KL(r||p) + interp * KL(Q||P), with samples z ~ Q.
    By the KL chain rule either equals its discrete KL minus interp times the
    expected posterior KL. The discrete KL is exact, so only the
    interp-weighted part carries sampling noise. Contexts with infinite
    discrete KL use pure GMD, whatever interp is. A negative interp = -c gives
    KL(p||r) + c * (posterior KL); see fine_weight in dla_gmd.

    Q depends on the student, so the reverse gradient is not the derivative of
    the fixed-sample value. Differentiating the integral over z gives, w.r.t.
    comparison logits, E_Q[(rho_r - r) log(Q/P)]. Subtracting the same identity
    for the discrete KL (whose expectation is known exactly) leaves the chain
    form r (log(r/p) - KL(r||p)) - E_Q[rho_r log(rho_r/rho_p) - r KL(rho_r||rho_p)].

    kernel_blocks is a callable yielding (start, kernel); it is replayed for
    posterior moments after the global mixture log normalizers are known.
    Returns the loss [C], logit gradient [C,V] and per-context statistics [8,C].
    """
    p, r = log_p.exp(), log_r.exp()
    # source || other is the direction of the divergence; samples are from source.
    log_source, log_other, source = (log_r, log_p, r) if reverse else (log_p, log_r, p)
    log_ratio = torch.where(source > 0, log_source - log_other, 0.0)
    discrete = torch.where(source > 0, source * log_ratio, 0.0).sum(-1)
    log_P = log_Q = None
    for start, kernel in kernel_blocks():
        end = start + kernel.shape[-1]
        lp = torch.logsumexp(log_p[:, None, start:end] + kernel, -1)
        lr = torch.logsumexp(log_r[:, None, start:end] + kernel, -1)
        log_P = lp if log_P is None else torch.logaddexp(log_P, lp)
        log_Q = lr if log_Q is None else torch.logaddexp(log_Q, lr)
    direct = log_Q - log_P if reverse else log_P - log_Q
    correction = torch.zeros_like(direct)
    # With disjoint discrete support the chain-rule subtraction is inf-inf.
    # The continuous mixture KL remains finite; use its direct estimator.
    chain_valid = torch.isfinite(discrete) & ~(torch.isfinite(log_source) & torch.isneginf(log_other)).any(-1)
    use_chain = chain_valid if estimator == "chain" else torch.zeros_like(chain_valid)
    grad = torch.empty_like(r)
    for start, kernel in kernel_blocks():
        end = start + kernel.shape[-1]
        log_post_p = log_p[:, None, start:end] + kernel - log_P.unsqueeze(-1)
        log_post_r = log_r[:, None, start:end] + kernel - log_Q.unsqueeze(-1)
        post_p, post_r = log_post_p.exp(), log_post_r.exp()
        r_block = r[:, start:end]
        if reverse:
            # If a token has zero student mass it contributes zero posterior KL.
            pointwise = torch.where(post_r > 0, post_r * (log_post_r - log_post_p), 0.0)
            correction += pointwise.sum(-1)
            discrete_grad = r_block * (log_ratio[:, start:end] - discrete[:, None])
            # The term r * mean(correction) needs all blocks; it is added below.
            chain_grad = discrete_grad - interp * pointwise.mean(1)
            direct_grad = (post_r * direct.unsqueeze(-1)).mean(1) - r_block * direct.mean(1, keepdim=True)
        else:
            # If a token has zero teacher mass it contributes zero posterior KL.
            correction += torch.where(post_p > 0, post_p * (log_post_p - log_post_r), 0.0).sum(-1)
            discrete_grad = r_block - p[:, start:end]
            chain_grad = discrete_grad + interp * (post_p - post_r).mean(1)
            direct_grad = r_block - post_r.mean(1)
        if interp != 1.0:
            direct_grad = torch.where(chain_valid[:, None], (1.0 - interp) * discrete_grad + interp * direct_grad, direct_grad)
        grad[:, start:end] = torch.where(use_chain[:, None], chain_grad, direct_grad)
    if reverse:
        grad = torch.where(use_chain[:, None], grad + interp * r * correction.mean(1, keepdim=True), grad)
    chain = discrete[:, None] - interp * correction
    selected_direct = direct
    if interp != 1.0:
        selected_direct = torch.where(chain_valid[:, None], (1.0 - interp) * discrete[:, None] + interp * direct, direct)
    samples = torch.where(use_chain[:, None], chain, selected_direct)
    loss = samples.mean(-1)
    m = samples.shape[-1]
    var = samples.var(-1, unbiased=True) / m if m > 1 else torch.zeros_like(loss)
    direct_var = direct.var(-1, unbiased=True) / m if m > 1 else torch.zeros_like(loss)
    # [objective (GMD at interp=1), direct MC, discrete KL, posterior KL, variance
    #  of selected estimator mean, direct variance, negative estimates, fallbacks]
    stats = torch.stack((loss, direct.mean(-1), discrete, correction.mean(-1), var, direct_var,
                         (loss < 0).to(loss.dtype), (~chain_valid).to(loss.dtype)))
    return loss, grad, stats


def _mix_directions(estimates):
    """Weighted sum of [(weight, loss, grad, stats)] with independent samples."""
    if len(estimates) == 1:
        return estimates[0][2], estimates[0][3]
    grad = sum(w * g for w, _, g, _ in estimates)
    loss = sum(w * l for w, l, _, _ in estimates)
    stats = sum(w * x for w, _, _, x in estimates)
    stats[4:6] = sum(w * w * x[4:6] for w, _, _, x in estimates)
    stats[6] = (loss < 0).to(loss.dtype)
    stats[7] = torch.stack([x[7] for *_, x in estimates]).amax(0)
    return grad, stats


KL_WEIGHTS = ("none", "geo", "token", "kl")


class KLWeight(NamedTuple):
    """Per-position weight 1 + gamma * omega on the discrete KL, omega in [0, 1].

    With y the token at the supervised position, p the teacher and q the
    student at temperature 1 (the distribution on-policy tokens are drawn from):
      geo:   E_z[1 - min(1, P(z)/Q(z))], z = phi(y) + sigma_w * noise, where P
             and Q are the Gaussian mixtures of p and q over the teacher DLA
             signatures. This is the speculative-sampling rejection
             probability, smoothed so that tokens near y also count.
      token: 1 - min(1, p(y)/q(y)), the same without geometry (control).
      kl:    1 - exp(-KL(p||r)), the size of the KL only (control).
    omega is treated as a constant: no gradient flows through the weight.
    sigma_ratio is sigma_w divided by the GMD bandwidth of the context.
    """
    mode: str
    gamma: float
    sigma_ratio: float = 2.0
    num_samples: int = 16
    generator: Optional[torch.Generator] = None
    noise: Optional[torch.Tensor] = None  # fixed [N,M,R], for reproducible comparisons


def check_kl_weight(mode, gamma, sigma_ratio, num_samples, interp, reverse_weight, fine_weight):
    if mode not in KL_WEIGHTS:
        raise ValueError(f"gmd_kl_weight must be one of {KL_WEIGHTS}")
    if mode == "none":
        return
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gmd_kl_weight_gamma must be finite and nonnegative")
    if not math.isfinite(sigma_ratio) or sigma_ratio <= 0 or num_samples <= 0:
        raise ValueError("gmd_kl_weight needs a positive bandwidth scale and sample count")
    if interp != 0.0 or reverse_weight or fine_weight:
        raise ValueError("gmd_kl_weight weights the plain KL: it needs gmd_interp=0, "
                         "gmd_reverse_weight=0 and gmd_fine_weight=0")


def _log_ratio_to_rejection(log_ratio):
    # 1 - min(1, exp(log_ratio)); expm1 stays accurate for ratios near one.
    return -torch.expm1(log_ratio.clamp(max=0.0))


def _smoothed_rejection(log_p, log_q, targets, noise, a, weight, phi, vocab_chunk, sigma):
    """E_z[1 - min(1, P(z)/Q(z))] around the target tokens, exact in the vocabulary."""
    vocab, num_samples = weight.shape[0], noise.shape[1]
    indices = targets.unsqueeze(-1).expand(-1, num_samples)
    anchors = _selected_projection(a, weight, indices)
    log_P = log_Q = None
    for start in range(0, vocab, vocab_chunk):
        end = min(vocab, start + vocab_chunk)
        block = phi if phi is not None else _project(a, weight[start:end])
        kernel = _log_kernel(block, anchors, noise, indices, start, sigma)
        lp = torch.logsumexp(log_p[:, None, start:end] + kernel, -1)
        lq = torch.logsumexp(log_q[:, None, start:end] + kernel, -1)
        log_P = lp if log_P is None else torch.logaddexp(log_P, lp)
        log_Q = lq if log_Q is None else torch.logaddexp(log_Q, lq)
    return _log_ratio_to_rejection(log_P - log_Q).mean(-1)


class _GMDLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, teacher_logits, mask, features, sigma, num_samples,
                context_chunk, vocab_chunk, eps, temperature, alpha, lam, estimator,
                generator, fixed_samples, adaptive_scale, interp, reverse_weight,
                labels, kl_weight):
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        positions = mask.reshape(-1).nonzero(as_tuple=True)[0]
        n, vocab = positions.numel(), logits.shape[-1]
        ctx.shape, ctx.logit_dtype, ctx.chunk_size = logits.shape, logits.dtype, context_chunk
        flat_logits, flat_teacher = logits.reshape(-1, vocab), teacher_logits.detach().reshape(-1, vocab)
        gradient = torch.empty((n, vocab), device=logits.device, dtype=dtype)
        # [token count, eight estimator statistics, grad squared sum]
        stats = torch.zeros(10, device=logits.device, dtype=dtype)
        stats[0] = n
        bandwidths = torch.empty(n, device=logits.device, dtype=dtype)
        bandwidth_fallbacks = torch.zeros((), device=logits.device, dtype=dtype)
        # Over contexts with finite KL: [count, omega, omega^2, KL, KL^2, omega*KL, omega > 1/2]
        weight_stats = torch.zeros(7, device=logits.device, dtype=dtype)
        with _full_precision(logits.device):
            if n:
                weight = features.unembedding.detach().to(dtype)
                mean_weight_sq = weight.norm().square() / vocab
            for start in range(0, n, context_chunk):
                end = min(n, start + context_chunk)
                idx = positions[start:end]
                log_q = F.log_softmax(flat_logits.index_select(0, idx).to(dtype) / temperature, -1)
                log_p = F.log_softmax(flat_teacher.index_select(0, idx).to(dtype), -1)
                if lam:
                    log_r, q_share = _assistant_log_probs(log_p, log_q, alpha, lam)
                else:
                    log_r, q_share = log_q, None
                a = _centered_projection(features, start, end, dtype, weight, mean_weight_sq, eps)
                if adaptive_scale is not None:
                    chunk_sigma, used_fallback = _adaptive_sigma(a, weight, log_p, adaptive_scale, sigma)
                    bandwidth_fallbacks += used_fallback.sum()
                else:
                    chunk_sigma = sigma
                bandwidths[start:end] = chunk_sigma
                # The full vocabulary path projects once, shared by both directions.
                phi = _project(a, weight) if vocab_chunk >= vocab else None
                omega = None
                if kl_weight is not None and kl_weight.mode != "kl":
                    targets = labels.reshape(-1)[idx]
                    # The student that generates tokens, i.e. without the loss temperature.
                    log_student = F.log_softmax(flat_logits.index_select(0, idx).to(dtype), -1)
                    if kl_weight.mode == "token":
                        at = targets.unsqueeze(-1)
                        omega = _log_ratio_to_rejection((log_p.gather(-1, at) - log_student.gather(-1, at)).squeeze(-1))
                    else:
                        if kl_weight.noise is None:
                            weight_noise = torch.randn(end - start, kl_weight.num_samples, a.shape[1], device=logits.device,
                                                       dtype=dtype, generator=kl_weight.generator)
                        else:
                            weight_noise = kl_weight.noise[start:end].to(dtype)
                        omega = _smoothed_rejection(log_p, log_student, targets, weight_noise, a, weight, phi,
                                                    vocab_chunk, chunk_sigma * kl_weight.sigma_ratio)
                        del weight_noise
                    del log_student
                estimates = []
                for reverse, direction_weight in ((False, 1.0 - reverse_weight), (True, reverse_weight)):
                    if not direction_weight:
                        continue
                    if fixed_samples is None:
                        source = log_r if reverse else log_p
                        indices = torch.multinomial(source.exp(), num_samples, replacement=True, generator=generator)
                        noise = torch.randn(end - start, num_samples, a.shape[1], device=logits.device,
                                            dtype=dtype, generator=generator)
                    else:
                        indices = fixed_samples[0][start:end]
                        noise = fixed_samples[1][start:end].to(dtype)
                    if phi is not None:
                        # Fast path: retain only [C,M,V] once phi is released.
                        anchors = phi.gather(1, indices.unsqueeze(-1).expand(-1, -1, phi.shape[-1]))
                        kernel = _log_kernel(phi, anchors, noise, indices, 0, chunk_sigma)
                        if reverse or not reverse_weight:
                            phi = None
                        def blocks():
                            yield 0, kernel
                    else:
                        # Two passes, without retaining [C,V,R] or [C,M,V].
                        anchors = _selected_projection(a, weight, indices)
                        def blocks():
                            for vstart in range(0, vocab, vocab_chunk):
                                block = _project(a, weight[vstart:vstart + vocab_chunk])
                                yield vstart, _log_kernel(block, anchors, noise, indices, vstart, chunk_sigma)
                    estimates.append((direction_weight, *_estimate(log_p, log_r, blocks, estimator, interp, reverse)))
                    kernel = None
                    del blocks, anchors, indices, noise
                grad, moments = _mix_directions(estimates)
                if kl_weight is not None:
                    kl = moments[2]
                    if kl_weight.mode == "kl":
                        omega = -torch.expm1(-kl.clamp_min(0.0))
                    position_weight = 1.0 + kl_weight.gamma * omega
                    grad = grad * position_weight[:, None]
                    # Only the objective and its variance are weighted; the
                    # logged KL and GMD terms stay comparable with other runs.
                    moments = moments.clone()
                    moments[0] *= position_weight
                    moments[4] *= position_weight.square()
                    finite = torch.isfinite(kl)
                    w, k = omega[finite], kl[finite]
                    weight_stats += torch.stack((finite.sum().to(dtype), w.sum(), w.square().sum(), k.sum(),
                                                 k.square().sum(), (w * k).sum(), (w > 0.5).sum().to(dtype)))
                if lam:
                    grad = _assistant_pullback(grad, log_q.exp(), q_share)
                grad = grad / temperature
                stats[1:9] += moments.sum(-1)
                stats[9] += grad.square().sum()
                gradient[start:end] = grad / max(n, 1)
                del a, log_p, log_q, log_r, grad, moments, estimates, q_share
        loss = stats[1] / max(n, 1)
        ctx.save_for_backward(positions, gradient)
        ctx.mark_non_differentiable(stats, bandwidths, bandwidth_fallbacks, weight_stats)
        return loss, stats, bandwidths, bandwidth_fallbacks, weight_stats

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output, grad_stats, grad_bandwidths, grad_bandwidth_fallbacks, grad_weight_stats):
        positions, gradient = ctx.saved_tensors
        result = torch.zeros(ctx.shape, dtype=ctx.logit_dtype, device=gradient.device)
        flat = result.view(-1, ctx.shape[-1])
        for start in range(0, positions.numel(), ctx.chunk_size):
            end = min(positions.numel(), start + ctx.chunk_size)
            flat.index_copy_(0, positions[start:end], (gradient[start:end] * grad_output).to(result.dtype))
        return (result,) + (None,) * 19


def check_fine_weight(fine_weight, interp, reverse_weight):
    if not math.isfinite(fine_weight) or fine_weight < 0:
        raise ValueError("gmd_fine_weight must be finite and nonnegative")
    if fine_weight and (interp != 1.0 or reverse_weight):
        raise ValueError("gmd_fine_weight > 0 needs the default gmd_interp=1 and gmd_reverse_weight=0")


def dla_gmd(logits, teacher_logits, labels, features, *, sigma, num_samples=8,
            context_chunk=8, vocab_chunk=0, eps=1e-8, student_temp=1.0,
            amid_alpha=-5.0, amid_lam=0.0, estimator="chain", generator=None,
            return_stats=False, fixed_samples=None, adaptive_scale=None,
            return_bandwidth_stats=False, interp=1.0, reverse_weight=0.0, fine_weight=0.0,
            kl_weight=None, return_weight_stats=False):
    """Mean GMD with full vocabulary Monte Carlo samples from the fixed teacher geometry.

    interp in [0, 1] selects (1-interp) * KL(p||r) + interp * GMD: 1 is GMD
    (default), 0 is the discrete KL on the same (AMiD or student) target.
    reverse_weight in [0, 1] selects the direction of both terms: 0 is
    KL(p||r) and KL(P||Q) (default), 1 is KL(r||p) and KL(Q||P), and values in
    between take the weighted sum, with separate samples for each direction.
    fine_weight = c > 0 replaces GMD by KL(p||r) + c * E_z KL(rho_p||rho_r),
    i.e. coarse + (1+c) * fine in the chain rule KL(p||r) = KL(P||Q) + fine.
    It lies in [KL, (1+c) * KL] and is zero only at p = r. It is forward only
    and cannot be combined with interp; 0 (default) leaves the loss unchanged.

    kl_weight, a KLWeight, trains on mean((1 + gamma * omega) * KL(p||r)) with a
    detached per-position omega in [0, 1]. It needs interp=0 and no reverse or
    fine weight; gamma=0 is exactly the plain KL. return_weight_stats appends
    seven sums over contexts with finite KL to the output (see GMDWindow).

    fixed_samples=(indices[N,M], noise[N,M,R]) is for reproducible comparisons
    (used for every selected direction).
    adaptive_scale enables per-context bandwidth; sigma is then the fallback.
    return_bandwidth_stats returns (loss, stats, per-context sigmas, fallback count).
    The custom backward supports the exact first-order gradient, not higher orders.
    """
    if logits.shape != teacher_logits.shape or logits.shape[:-1] != labels.shape:
        raise ValueError("GMD requires aligned logits, labels and shared vocabulary")
    if not math.isfinite(sigma) or sigma <= 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("GMD requires finite sigma and eps > 0")
    if adaptive_scale is not None and (not math.isfinite(adaptive_scale) or adaptive_scale <= 0):
        raise ValueError("GMD adaptive bandwidth scale must be finite and positive")
    if num_samples <= 0 or context_chunk <= 0 or vocab_chunk < 0:
        raise ValueError("GMD needs positive sample/context counts and nonnegative vocabulary chunk size")
    if not math.isfinite(student_temp) or student_temp <= 0:
        raise ValueError("student_temp must be finite and positive")
    if not math.isfinite(amid_alpha) or not math.isfinite(amid_lam) or not 0 <= amid_lam <= 1:
        raise ValueError("GMD requires finite AMiD alpha and lambda in [0, 1]")
    if not math.isfinite(interp) or not 0 <= interp <= 1:
        raise ValueError("gmd_interp must be finite and in [0, 1]")
    if not math.isfinite(reverse_weight) or not 0 <= reverse_weight <= 1:
        raise ValueError("gmd_reverse_weight must be finite and in [0, 1]")
    check_fine_weight(fine_weight, interp, reverse_weight)
    if kl_weight is not None:
        check_kl_weight(kl_weight.mode, kl_weight.gamma, kl_weight.sigma_ratio, kl_weight.num_samples,
                        interp, reverse_weight, fine_weight)
        if kl_weight.mode == "none":
            kl_weight = None
    if estimator not in {"chain", "direct"}:
        raise ValueError("GMD estimator must be chain or direct")
    n = int(labels.ne(-100).sum())
    if features is None or features.final_residual.shape[0] != n or any(
        component.shape != features.final_residual.shape for component in features.components
    ):
        raise ValueError("GMD requires DLA features aligned with the supervised positions")
    if features.unembedding.shape != (logits.shape[-1], features.final_residual.shape[-1]):
        raise ValueError("GMD requires aligned teacher LM head")
    if fixed_samples is not None:
        if (fixed_samples[0].shape != (n, num_samples) or
                fixed_samples[1].shape != (n, num_samples, len(features.components))):
            raise ValueError("GMD fixed samples have incorrect shapes")
    if kl_weight is not None and kl_weight.noise is not None and (
            kl_weight.noise.shape != (n, kl_weight.num_samples, len(features.components))):
        raise ValueError("KL weight noise has an incorrect shape")
    loss, stats, bandwidths, bandwidth_fallbacks, weight_stats = _GMDLoss.apply(
        logits, teacher_logits, labels.ne(-100), features, sigma, num_samples,
        context_chunk, vocab_chunk or logits.shape[-1], eps, student_temp,
        amid_alpha, amid_lam, estimator, generator, fixed_samples, adaptive_scale,
        -fine_weight if fine_weight else interp, reverse_weight, labels, kl_weight,
    )
    if return_bandwidth_stats:
        result = (loss, stats, bandwidths, bandwidth_fallbacks)
    else:
        result = (loss, stats) if return_stats else (loss,)
    if return_weight_stats:
        result += (weight_stats,)
    return result if len(result) > 1 else loss
