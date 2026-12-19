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
