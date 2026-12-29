"""In-batch Probability Gradient weighting for shared-vocabulary forward KL."""

import math

import torch
import torch.nn.functional as F

from .dlakd import _ab_divergence, _assistant_log_probs, _assistant_pullback, dlakd


def _pairwise_weights(scores, alpha, chunk_size):
    """Compare tokens in one sample using [valid positions, other samples] affinities."""
    n = scores.size(0)
    weights = scores.new_ones(n)
    if n < 2 or scores.size(1) < 2:
        return weights

    # E[D²] = E[D]² + Var(D). Zero differences (including the diagonal)
    # contribute zero. Antisymmetry preserves the sum of weights without tanh.
    for start in range(0, n, chunk_size):
        block = scores[start:start + chunk_size]
        diff = block[:, None, :] - scores[None, :, :]
        rms = diff.square().mean(dim=-1).sqrt().clamp_min_(1e-12)
        consensus = diff.mean(dim=-1) / rms
        weights[start:start + chunk_size] += alpha * consensus.sum(dim=1) / (n - 1)
    return weights


@torch.no_grad()
def probability_weights(logits, teacher_logits, labels, *, rule="tangent", alpha=0.5,
                        chunk_size=128, student_temp=2.0, direction="residual",
                        amid_alpha=-5.0, amid_lam=0.0, ab=None):
    """Detached [batch, length] weights. Each nonempty row averages one over valid tokens.

    With q=softmax(student/T) and p=softmax(teacher), a token's direction is
    q-p ("residual"), or the gradient of the training loss with respect to
    student/T ("amid"). That loss is KL(p || r), or the AB divergence D(p || r)
    with exponents ab, where r is the AMiD assistant. Both directions are
    the same for KL with amid_lam=0. Each row is
    one sample in the local microbatch. Two passes avoid storing N x V residuals
    or an N x N Gram matrix. Scratch space is O((batch + chunk_size) * V + N).
    Pairwise adds O(chunk_size * longest_sample * batch) for within-row comparisons.
    """
    if labels.ndim != 2 or logits.shape[:-1] != labels.shape or logits.shape != teacher_logits.shape:
        raise ValueError("PG needs aligned [batch, length, vocab] logits and [batch, length] labels")
    if rule not in ("uniform", "mean", "doc", "center", "tangent", "pairwise"):
        raise ValueError(f"Unknown PG rule: {rule}")
    if direction not in ("residual", "amid"):
        raise ValueError(f"Unknown PG direction: {direction}")
    if not 0 <= alpha <= 0.5 or chunk_size <= 0:
        raise ValueError("PG requires alpha in [0, 0.5] and positive chunk_size")

    if not math.isfinite(student_temp) or student_temp <= 0:
        raise ValueError("student_temp must be finite and positive")
    if direction == "amid" and (not math.isfinite(amid_alpha) or not 0 <= amid_lam <= 1):
        raise ValueError("PG direction amid requires finite AMiD alpha and lambda in [0, 1]")

    valid = labels.ne(-100)
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    weights = valid.to(dtype).contiguous()
    if rule == "uniform" or alpha == 0:
        return weights

    counts = valid.sum(1).tolist()
    active = [a for a, n in enumerate(counts) if n]
    if len(active) < 2 or (rule == "pairwise" and len(active) < 3):
        return weights
    rows = valid.flatten().nonzero(as_tuple=True)[0].split(counts)
    student = logits.flatten(0, 1)
    teacher = teacher_logits.flatten(0, 1)
    eps = 1e-12
    # The assistant gradient does not cancel exactly when r=p. Below this
    # norm it is rounding error, so the token gets no direction.
    noise = 16 * torch.finfo(dtype).eps

    def units(idx):
        if direction == "amid" and (amid_lam or ab is not None):
            log_q = (student.index_select(0, idx).to(dtype) / student_temp).log_softmax(-1)
            log_p = teacher.index_select(0, idx).to(dtype).log_softmax(-1)
            log_r, q_share = _assistant_log_probs(log_p, log_q, amid_alpha, amid_lam) if amid_lam else (log_q, 1.0)
            delta = log_r.exp() - log_p.exp() if ab is None else _ab_divergence(log_p, log_r, ab)[1]
            grad = _assistant_pullback(delta, log_q.exp(), q_share)
            norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
            return torch.where(norm > noise, grad / norm.clamp_min(noise), 0.0)
        q = (student.index_select(0, idx).to(dtype) / student_temp).softmax(-1)
        p = teacher.index_select(0, idx).to(dtype).softmax(-1)
        return F.normalize(q - p, dim=-1, eps=eps)

    with torch.autocast(device_type=logits.device.type, enabled=False):
        # Every sample casts one vote, except in the token-mean control.
        sums = logits.new_zeros((len(active), logits.size(-1)), dtype=dtype)
        for i, a in enumerate(active):
            for idx in rows[a].split(chunk_size):
                sums[i].add_(units(idx).sum(0))
            if rule != "mean":
                sums[i].div_(counts[a])

        if rule == "pairwise":
            for i, a in enumerate(active):
                if counts[a] < 2:
                    continue
                # Exclude the current sample after projection to avoid copying V-wide means.
                affinities = torch.cat([units(idx) @ sums.T for idx in rows[a].split(chunk_size)])
                peers = torch.cat((affinities[:, :i], affinities[:, i + 1:]), dim=1)
                w = _pairwise_weights(peers, alpha, chunk_size)
                weights.view(-1).index_copy_(0, rows[a], w)
            return weights

        total = sums.sum(0)
        scores = []
        for i, a in enumerate(active):
            denom = sum(counts) - counts[a] if rule == "mean" else len(active) - 1
            ref = (total - sums[i]) / denom
            if rule == "tangent":
                # Remove the component parallel to the current sample mean.
                mu = sums[i]
                ref = ref - mu * (mu.dot(ref) / mu.dot(mu).clamp_min(eps))
            score = torch.cat([(units(idx) * ref).sum(-1) for idx in rows[a].split(chunk_size)])
            scores.append(score - score.mean() if rule == "center" else score)

        # One RMS across valid tokens. Center *after* tanh to conserve row mass.
        rms = torch.cat(scores).square().mean().sqrt()
        for a, score in zip(active, scores):
            tilt = torch.tanh(score / (rms + eps))
            weights.view(-1).index_copy_(0, rows[a], 1 + alpha * (tilt - tilt.mean()))
    return weights


def pg_loss(logits, teacher_logits, labels, *, rule="tangent", alpha=0.5, reduction="sample",
            chunk_size=128, student_temp=2.0, amid_alpha=-5.0, amid_lam=0.0, direction="residual", ab=None):
    """Weighted KL (or AB divergence, with exponents ab) and additive diagnostics, using the existing chunked AMiD backward."""
    if reduction not in ("token", "sample"):
        raise ValueError("PG reduction must be token or sample")
    weights = probability_weights(logits, teacher_logits, labels, rule=rule, alpha=alpha,
                                  chunk_size=chunk_size, student_temp=student_temp,
                                  direction=direction, amid_alpha=amid_alpha, amid_lam=amid_lam, ab=ab)
    valid = labels.ne(-100)
    counts = valid.sum(1, keepdim=True)
    tokens = counts.sum()
    samples = counts.gt(0).sum()
    stats = torch.stack((tokens, samples, weights.sum(), (weights - valid.to(weights)).square().sum()))
    if reduction == "sample":
        # dlakd divides by N. Convert that to 1 / (B_valid * n_a) per token.
        weights = weights * (tokens.to(weights) / (samples.clamp_min(1) * counts.clamp_min(1)))
    loss = dlakd(logits, teacher_logits, labels, beta=0, chunk_size=chunk_size,
                 student_temp=student_temp, amid_alpha=amid_alpha, amid_lam=amid_lam,
                 token_weights=weights, ab=ab)
    return loss, stats


class PGWindow:
    """Pool token statistics across ranks and accumulation steps."""
    def __init__(self):
        self.micro_batches = self.tokens = self.samples = 0
        self.mass = self.squared_deviation = 0.0

    def add(self, tokens, samples, mass, squared_deviation):
        self.micro_batches += 1
        self.tokens += int(tokens)
        self.samples += int(samples)
        self.mass += mass
        self.squared_deviation += squared_deviation

    def summary(self):
        return dict(micro_batches_per_rank=self.micro_batches,
                    supervised_tokens=self.tokens, pg_valid_samples=self.samples,
                    pg_weight_mean=self.mass / self.tokens if self.tokens else None,
                    pg_weight_std=math.sqrt(self.squared_deviation / self.tokens) if self.tokens else None)
