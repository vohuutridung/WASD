"""DLA-KD: forward KL plus centered teacher attribution geometry.

Optionally use AMiD's assistant distribution in place of the student. Only the teacher's residual
updates at supervised positions are retained; the geometry is evaluated in
chunks without OT or a vocabulary-by-vocabulary cost/DLA matrix.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class DLAFeatures:
    # Components in residual-stream order, each [N, d], N = supervised tokens.
    components: tuple
    final_residual: torch.Tensor
    norm_weight: torch.Tensor
    norm_eps: float
    layer_norm: bool
    unembedding: torch.Tensor  # [V, d], teacher LM head (not input embeddings)

    def normalized_chunk(self, start, end, dtype):
        """Return B^T [chunk, R, d] with the final norm statistics frozen."""
        residual = self.final_residual[start:end].to(dtype)
        components = torch.stack(
            [component[start:end].to(dtype) for component in self.components], dim=1
        )
        if self.layer_norm:
            residual = residual - residual.mean(dim=-1, keepdim=True)
            components = components - components.mean(dim=-1, keepdim=True)
        scale = (residual.square().mean(dim=-1) + self.norm_eps).rsqrt()
        return components * scale[:, None, None] * self.norm_weight.to(dtype)


def _hidden_tensor(value):
    # Attention implementations return a tuple; MLPs return a tensor.
    return value[0] if isinstance(value, (tuple, list)) else value


@torch.no_grad()
def teacher_forward_with_dla(teacher, model_batch, labels):
    """Collect exact additive updates for supported pre-norm decoder architectures.

    GPT-2 uses LayerNorm; the listed Llama-style decoders use RMSNorm. The input
    of the first block includes positional embeddings where applicable. Hooks
    run only for this forward and are removed even if it raises an exception.
    """
    model_type = teacher.config.model_type
    if model_type == "gpt2":
        if getattr(teacher.config, "add_cross_attention", False):
            raise NotImplementedError("DLA-KD does not support GPT-2 cross-attention")
        blocks = teacher.transformer.h
        norm = teacher.transformer.ln_f
        attention_name = "attn"
        layer_norm = True
        norm_eps = norm.eps
    elif model_type in {"llama", "qwen2", "qwen3", "mistral"}:
        blocks = teacher.model.layers
        norm = teacher.model.norm
        attention_name = "self_attn"
        layer_norm = False
        norm_eps = norm.variance_epsilon
    else:
        raise NotImplementedError(
            f"DLA-KD does not have a verified additive residual decomposition for {model_type!r}"
        )

    head = teacher.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear):
        raise NotImplementedError("DLA-KD requires a linear teacher LM head")
    if getattr(teacher.config, "final_logit_softcapping", None):
        raise NotImplementedError("DLA-KD does not support nonlinear final logit soft-capping")

    positions = labels.reshape(-1).ne(-100).nonzero(as_tuple=True)[0]
    components = [None] * (2 * len(blocks) + 1)
    final_residual = None
    handles = []

    def select(value):
        value = _hidden_tensor(value)
        if value.shape[:2] != labels.shape:
            raise ValueError("DLA-KD expects [batch, sequence, hidden] teacher activations")
        return value.detach().reshape(-1, value.shape[-1]).index_select(0, positions)

    def pre_hidden(args, kwargs):
        return args[0] if args else kwargs["hidden_states"]

    def initial_hook(module, args, kwargs):
        components[0] = select(pre_hidden(args, kwargs))

    def component_hook(index):
        def hook(module, args, output):
            components[index] = select(output)
        return hook

    def final_hook(module, args, kwargs):
        nonlocal final_residual
        final_residual = select(pre_hidden(args, kwargs))

    teacher.eval()
    try:
        handles.append(blocks[0].register_forward_pre_hook(initial_hook, with_kwargs=True))
        for i, block in enumerate(blocks):
            handles.append(getattr(block, attention_name).register_forward_hook(component_hook(2 * i + 1)))
            handles.append(block.mlp.register_forward_hook(component_hook(2 * i + 2)))
        handles.append(norm.register_forward_pre_hook(final_hook, with_kwargs=True))
        logits = teacher(**model_batch, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()

    if final_residual is None or any(component is None for component in components):
        raise RuntimeError("DLA-KD did not capture every residual component")
    return logits, DLAFeatures(
        tuple(components), final_residual, norm.weight.detach(), float(norm_eps),
        layer_norm, head.weight.detach(),
    )


def _assistant_log_probs(log_p, log_q, alpha, lam):
    """AMiD mixture and derivative of log unnormalized r w.r.t. log q.

    Match the assistant construction in losses.amid, including its geometric
    branch for alpha >= 1. The log-space form avoids raising tiny probabilities
    to powers directly. lam=0 is handled by the standalone fast path.
    """
    if lam == 1.0:
        return log_p, 0.0
    if alpha >= 1.0:
        return F.log_softmax(lam * log_p + (1.0 - lam) * log_q, dim=-1), 1.0 - lam
    power = 0.5 * (1.0 - alpha)
    t1 = math.log(lam) + power * log_p
    t2 = math.log1p(-lam) + power * log_q
    log_mix = torch.logaddexp(t1, t2)
    q_share = (t2 - log_mix).exp()
    # A token masked out by both distributions has no assistant mass and
    # contributes zero gradient (avoid the indeterminate -inf - -inf).
    q_share.masked_fill_(torch.isneginf(log_mix), 0.0)
    return F.log_softmax(log_mix / power, dim=-1), q_share


def _assistant_pullback(grad, q, q_share):
    """Pull a gradient w.r.t. assistant logits back to student z/T."""
    grad = grad * q_share
    return grad - q * grad.sum(dim=-1, keepdim=True)


def _ab_divergence(log_p, log_r, ab):
    """AB divergence D(p || r) per token and its gradient w.r.t. assistant logits.

    Same definition as ``ab`` with order ``pr`` in losses.amid. It tends to
    KL(p || r) as alpha -> 1 and beta -> 0.
    """
    a, b = ab
    cross = (a * log_p + b * log_r).exp()
    p_term, r_term = ((a + b) * log_p).exp(), ((a + b) * log_r).exp()
    loss = ((a * p_term + b * r_term) / (a + b) - cross).sum(-1) / (a * b)
    grad = (r_term - cross) / a  # w.r.t. log r
    return loss, grad - log_r.exp() * grad.sum(-1, keepdim=True)


class _DLAKDLoss(torch.autograd.Function):
    """Exact first-order gradient, with chunk-local FP32 geometry intermediates.

    For v=(r-p)W and A=B P represented as A^T=[R,d], geo=||A^T v||²/S.
    r=q for standalone DLA-KD, otherwise r is the AMiD mixture.
    Its probability gradient is 2 W A A^T v/S. Apply the softmax Jacobian to
    obtain the assistant-logit gradient, and add r-p from KL. For AMiD,
    apply the mixture chain rule and the student log-softmax Jacobian.
    Saving only this compact
    supervised-position gradient avoids retaining FP32 residual matrices or
    a separate softmax/geometry autograd graph for every position chunk.
    """

    @staticmethod
    def forward(ctx, logits, teacher_logits, mask, features, beta, eps, chunk_size, temperature,
                collect_grad_stats, amid_alpha, amid_lam, token_weights, ab):
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        positions = mask.reshape(-1).nonzero(as_tuple=True)[0]
        n = positions.numel()
        vocab = logits.shape[-1]
        ctx.shape = logits.shape
        ctx.logit_dtype = logits.dtype
        ctx.chunk_size = chunk_size
        flat_logits = logits.reshape(-1, vocab)
        flat_teacher = teacher_logits.detach().reshape(-1, vocab)
        if token_weights is not None:
            token_weights = token_weights.reshape(-1).index_select(0, positions).to(dtype)
        gradient = torch.empty((n, vocab), dtype=dtype, device=logits.device)
        fkl = torch.zeros((), dtype=dtype, device=logits.device)
        geo = torch.zeros_like(fkl)
        # [supervised tokens, sum ||g_FKL||², sum ||g_geo||², sum <g_FKL,g_geo>].
        # Gradients are per-token w.r.t. student logits, before averaging over
        # positions or weighting by beta. Pool sufficient statistics, not ratios.
        grad_stats = torch.zeros(4, dtype=dtype, device=logits.device)
        if collect_grad_stats:
            grad_stats[0] = n

        # A surrounding mixed-precision training context must not downcast
        # the probability-space projections or the loss/gradient reductions.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            if beta and n:
                if features.final_residual.shape[0] != n or any(
                    component.shape != features.final_residual.shape for component in features.components
                ):
                    raise ValueError("DLA features must match the supervised token positions")
                weight = features.unembedding.to(dtype)
                mean_weight_sq = torch.linalg.vector_norm(weight).square() / vocab
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                idx = positions[start:end]
                log_q = F.log_softmax(flat_logits.index_select(0, idx).to(dtype) / temperature, dim=-1)
                log_p = F.log_softmax(flat_teacher.index_select(0, idx).to(dtype), dim=-1)
                p, q = log_p.exp(), log_q.exp()
                if amid_lam:
                    log_r, q_share = _assistant_log_probs(log_p, log_q, amid_alpha, amid_lam)
                    r = log_r.exp()
                else:
                    log_r, r, q_share = log_q, q, None
                if ab is None:
                    # True KL (rather than cross entropy); 0 log(0/r) is zero.
                    terms = torch.where(p > 0, p * (log_p - log_r), 0.0)
                    delta = r - p
                else:
                    terms, delta = _ab_divergence(log_p, log_r, ab)
                    terms = terms[:, None]
                grad = _assistant_pullback(delta, q, q_share) if amid_lam else delta
                if token_weights is None:
                    fkl += terms.sum()
                else:
                    w = token_weights[start:end]
                    fkl += (w * terms.sum(-1)).sum()
                    grad = grad * w[:, None]
                del terms
                if collect_grad_stats:
                    grad_stats[1] += torch.linalg.vector_norm(grad).square()
                if beta:
                    # Center along the residual-component axis, independently
                    # for every supervised context. No VxR or VxV tensor.
                    a = features.normalized_chunk(start, end, dtype)
                    a = a - a.mean(dim=1, keepdim=True)
                    scale = ((a.square().sum(dim=(1, 2)) + eps) * mean_weight_sq)
                    scale = scale.clamp_min(torch.finfo(dtype).tiny)
                    v = delta @ weight
                    g = torch.bmm(a, v.unsqueeze(-1)).squeeze(-1)
                    geo += (g.square().sum(dim=-1) / scale).sum()
                    grad_v = 2.0 * torch.bmm(g.unsqueeze(1), a).squeeze(1) / scale[:, None]
                    grad_r = grad_v @ weight.T
                    grad_r = grad_r - (r * grad_r).sum(dim=-1, keepdim=True)
                    if amid_lam:
                        geo_grad = _assistant_pullback(r * grad_r, q, q_share)
                        if collect_grad_stats:
                            grad_stats[2] += torch.linalg.vector_norm(geo_grad).square()
                            grad_stats[3] += torch.dot(grad.flatten(), geo_grad.flatten())
                        grad = grad + beta * geo_grad
                        del geo_grad
                    else:
                        # Preserve the standalone arithmetic and fast path.
                        if collect_grad_stats:
                            geo_grad = q * grad_r
                            grad_stats[2] += torch.linalg.vector_norm(geo_grad).square()
                            grad_stats[3] += torch.dot(grad.flatten(), geo_grad.flatten())
                            del geo_grad
                        grad = grad + beta * q * grad_r
                gradient[start:end] = grad / (max(n, 1) * temperature)
                del log_p, log_q, log_r, p, q, r, q_share, delta, grad

        fkl = fkl / max(n, 1)
        geo = geo / max(n, 1)
        # Both logit derivatives include the chain rule for student temperature.
        if collect_grad_stats:
            grad_stats[1:] /= temperature ** 2
        ctx.save_for_backward(positions, gradient)
        ctx.mark_non_differentiable(fkl, geo, grad_stats)
        return fkl + beta * geo, fkl, geo, grad_stats

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output, grad_fkl, grad_geo, grad_stats):
        positions, gradient = ctx.saved_tensors
        result = torch.zeros(ctx.shape, dtype=ctx.logit_dtype, device=gradient.device)
        flat = result.view(-1, ctx.shape[-1])
        # Apply upstream/AMP scaling before casting to the student's dtype.
        for start in range(0, positions.numel(), ctx.chunk_size):
            end = min(start + ctx.chunk_size, positions.numel())
            flat.index_copy_(0, positions[start:end], (gradient[start:end] * grad_output).to(result.dtype))
        return result, *[None] * 12


def dlakd(logits, teacher_logits, labels, features=None, *, beta=1.0, eps=1e-8,
          chunk_size=128, student_temp=1.0, return_components=False, return_grad_stats=False,
          amid_alpha=-5.0, amid_lam=0.0, token_weights=None, ab=None):
    """Mean FKL(p,r) + beta * normalized centered DLA-MMD(p,r).

    r=q when amid_lam=0 (default); otherwise use the differentiable AMiD
    assistant distribution. ``features`` must be collected in the order of
    non-ignored labels. Beta=0 is FKL(p,r) without attribution hooks. The optional component
    values are detached logging scalars; only the combined loss is differentiable.
    ``return_grad_stats`` returns (total, fkl, geo, stats), where stats contains
    the token count, squared gradient norms and dot product summed over tokens.
    Geo statistics are zero placeholders when beta=0 (geometry is not computed).
    With beta=0, optional detached token_weights scale each KL and its gradient
    before the mean over supervised positions. ``ab=(alpha, beta)`` replaces
    the KL by the AB divergence D(p || r), also with beta=0 only.
    """
    if logits.shape != teacher_logits.shape or logits.shape[:-1] != labels.shape:
        raise ValueError("DLA-KD requires aligned logits, labels, and a shared token vocabulary")
    if not math.isfinite(beta) or beta < 0 or not math.isfinite(eps) or eps <= 0 or chunk_size <= 0:
        raise ValueError("DLA-KD requires finite beta >= 0, eps > 0, and chunk_size > 0")
    if not math.isfinite(student_temp) or student_temp <= 0:
        raise ValueError("student_temp must be finite and positive")
    if not math.isfinite(amid_alpha) or not math.isfinite(amid_lam) or not 0.0 <= amid_lam <= 1.0:
        raise ValueError("DLA-KD requires finite AMiD alpha and lambda in [0, 1]")
    if token_weights is not None and (beta or token_weights.shape != labels.shape):
        raise ValueError("token_weights require beta=0 and one weight per label")
    if ab is not None and (beta or not all(math.isfinite(x) and x > 0 for x in ab)):
        raise ValueError("The AB divergence requires beta=0 and finite positive exponents")
    if beta:
        if features is None:
            raise ValueError("DLA features are required when beta > 0")
        if features.unembedding.shape != (logits.shape[-1], features.final_residual.shape[-1]):
            raise ValueError("DLA unembedding shape does not match teacher logits and hidden size")
    total, fkl, geo, stats = _DLAKDLoss.apply(
        logits, teacher_logits, labels.ne(-100), features, beta, eps, chunk_size, student_temp, return_grad_stats,
        amid_alpha, amid_lam, token_weights, ab
    )
    if return_grad_stats:
        return total, fkl, geo, stats
    return (total, fkl, geo) if return_components else total
