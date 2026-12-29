"""Window-level DLA-KD diagnostics, independent of Torch/DeepSpeed."""

import math


class DLAWindow:
    """Accumulate rank-reduced microbatch losses and token gradient moments."""

    def __init__(self, beta):
        self.beta = beta
        self.micro_batches = 0
        self.fkl = self.geo = self.tokens = 0.0
        self.fkl_sq = self.geo_sq = self.dot = 0.0

    def add(self, fkl, geo, tokens, fkl_sq, geo_sq, dot):
        # fkl/geo already averaged over ranks; other quantities summed over ranks.
        self.micro_batches += 1
        self.fkl += fkl
        self.geo += geo
        self.tokens += tokens
        self.fkl_sq += fkl_sq
        self.geo_sq += geo_sq
        self.dot += dot

    def summary(self):
        if not self.micro_batches:
            raise ValueError("Cannot summarize an empty DLA logging window")

        def ratio(a, b):
            return a / b if b > 0 else None

        def rms(squared_sum):
            return math.sqrt(max(0.0, squared_sum) / self.tokens) if self.tokens and math.isfinite(squared_sum) else None

        fkl = self.fkl / self.micro_batches
        geo = self.geo / self.micro_batches
        weighted_geo = self.beta * geo
        fkl_rms = rms(self.fkl_sq)
        geo_rms = rms(self.geo_sq) if self.beta else None
        weighted_geo_rms = self.beta * geo_rms if geo_rms is not None else (0.0 if not self.beta and self.tokens else None)
        cosine = None
        if self.beta and self.fkl_sq > 0 and self.geo_sq > 0:
            cosine = self.dot / (math.sqrt(self.fkl_sq) * math.sqrt(self.geo_sq))
            if math.isfinite(cosine):
                cosine = max(-1.0, min(1.0, cosine))
        combined_sq = self.fkl_sq + self.beta ** 2 * self.geo_sq + 2 * self.beta * self.dot

        metrics = {
            "beta": self.beta,
            "micro_batches_per_rank": self.micro_batches,
            "supervised_tokens": int(self.tokens),
            "dla_fkl": fkl,
            "dla_geo": geo if self.beta else None,
            "dla_weighted_geo": weighted_geo,
            "dla_loss_ratio": ratio(weighted_geo, fkl),
            "dla_grad_fkl_rms": fkl_rms,
            "dla_grad_geo_rms": geo_rms,
            "dla_grad_weighted_geo_rms": weighted_geo_rms,
            "dla_grad_ratio": ratio(weighted_geo_rms, fkl_rms) if weighted_geo_rms is not None and fkl_rms is not None else None,
            "dla_grad_cosine": cosine,
            "dla_grad_kd_rms": rms(combined_sq),
            "dla_grad_fkl_sq_sum": self.fkl_sq,
            "dla_grad_geo_sq_sum": self.geo_sq if self.beta else None,
            "dla_grad_dot_sum": self.dot if self.beta else None,
        }
        # JSON null for undefined or non-finite diagnostics, not nonstandard NaN.
        return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in metrics.items()}


class GMDWindow:
    """Token-weighted GMD diagnostics, with rank-reduced sufficient statistics."""

    def __init__(self, num_samples):
        self.num_samples = num_samples
        self.micro_batches = 0
        self.sums = [0.0] * 10
        self.sigmas = []
        self.sigma_fallbacks = 0
        self.weight_sums = None

    def add(self, stats, sigma, sigma_fallbacks=0, weight_stats=None):
        self.micro_batches += 1
        if weight_stats is not None:
            self.weight_sums = [a + b for a, b in zip(self.weight_sums or [0.0] * 7, weight_stats)]
        self.sums = [a + b for a, b in zip(self.sums, stats)]
        # Fixed scalar applies to all rank-reduced contexts. Adaptive lists
        # are local and pooled across ranks once at the logging boundary.
        if isinstance(sigma, (int, float)):
            self.sigmas.extend([sigma] * int(stats[0]))
        else:
            self.sigmas.extend(sigma)
        self.sigma_fallbacks += int(sigma_fallbacks)

    def summary(self, pooled_sigmas=None):
        if not self.micro_batches:
            raise ValueError("Cannot summarize an empty GMD logging window")
        n, loss, direct, fkl, posterior, var, direct_var, neg, fallback, grad_sq = self.sums
        def mean(value):
            return value / n if n else None
        sigmas = sorted(self.sigmas if pooled_sigmas is None else pooled_sigmas)
        if len(sigmas) != int(n):
            raise ValueError("GMD bandwidth diagnostics must cover every supervised context")
        sigma_mean = math.fsum(sigmas) / n if n else None
        def quantile(q):
            if not sigmas:
                return None
            index = (len(sigmas) - 1) * q
            low, high = math.floor(index), math.ceil(index)
            return sigmas[low] + (sigmas[high] - sigmas[low]) * (index - low)
        metrics = {
            "micro_batches_per_rank": self.micro_batches,
            "supervised_tokens": int(n),
            "gmd_loss": mean(loss),
            "gmd_direct_mc": mean(direct),
            "gmd_discrete_fkl": mean(fkl),
            "gmd_posterior_kl": mean(posterior),
            "gmd_geometry_ratio": posterior / fkl if math.isfinite(fkl) and fkl > 0 else None,
            "gmd_mc_variance": mean(var) if self.num_samples > 1 else None,
            "gmd_direct_mc_variance": mean(direct_var) if self.num_samples > 1 else None,
            "gmd_negative_fraction": mean(neg),
            "gmd_support_mismatch_contexts": int(fallback),
            "gmd_grad_kd_rms": math.sqrt(max(0., grad_sq) / n) if n and math.isfinite(grad_sq) else None,
            "gmd_sigma_min": sigmas[0] if sigmas else None,
            "gmd_sigma_max": sigmas[-1] if sigmas else None,
            "gmd_sigma_mean": sigma_mean,
            "gmd_sigma_std": math.sqrt(math.fsum((s - sigma_mean)**2 for s in sigmas) / n) if n else None,
            "gmd_sigma_p10": quantile(.1),
            "gmd_sigma_p50": quantile(.5),
            "gmd_sigma_p90": quantile(.9),
            "gmd_sigma_fallback_count": self.sigma_fallbacks,
            "gmd_sigma_fallback_fraction": mean(self.sigma_fallbacks),
        }
        if self.weight_sums is not None:
            # Detached omega of the KL weight 1 + gamma * omega, over contexts with finite KL.
            count, w, w_sq, kl, kl_sq, w_kl, high = self.weight_sums
            w_var = count * w_sq - w * w
            kl_var = count * kl_sq - kl * kl
            defined = count > 1 and w_var > 0 and kl_var > 0
            metrics.update(
                gmd_omega_mean=w / count if count else None,
                gmd_omega_std=math.sqrt(max(0.0, w_var)) / count if count else None,
                gmd_omega_high_fraction=high / count if count else None,
                gmd_omega_kl_corr=max(-1.0, min(1.0, (count * w_kl - w * kl) / math.sqrt(w_var) / math.sqrt(kl_var)))
                    if defined else None,
            )
        return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in metrics.items()}
