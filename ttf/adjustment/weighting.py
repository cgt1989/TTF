"""Propensity score weights, truncation and trimming.

Weights (A = treatment indicator, e = propensity score):

* IPTW (ATE):             A / e + (1 - A) / (1 - e)
* stabilized IPTW (ATE):  A * P(A=1) / e + (1 - A) * P(A=0) / (1 - e)
* ATT weights:            A + (1 - A) * e / (1 - e)
* overlap weights (ATO):  A * (1 - e) + (1 - A) * e

Truncation caps weights at percentiles of their distribution (Cole and Hernán,
2008). Trimming excludes individuals with extreme propensity scores and
therefore changes the target population. Neither is ever applied silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ttf.config import TRUNCATION_PERCENTILES, WeightingConfig


def compute_weights(a: np.ndarray, ps: np.ndarray, method: str) -> np.ndarray:
    a = np.asarray(a, float)
    e = np.asarray(ps, float)
    if method == "iptw":
        return a / e + (1 - a) / (1 - e)
    if method == "stabilized_iptw":
        p1 = a.mean()
        return a * p1 / e + (1 - a) * (1 - p1) / (1 - e)
    if method == "att":
        return a + (1 - a) * e / (1 - e)
    if method == "overlap":
        return a * (1 - e) + (1 - a) * e
    if method == "none":
        return np.ones_like(a)
    if method == "matching":
        raise ValueError("Matching weights are produced by ttf.adjustment.matching.match_on_ps.")
    if method in ("ipwra", "aipw"):
        raise NotImplementedError(f"The '{method}' method is planned for a future version.")
    raise ValueError(f"Unknown weighting method: {method}")


@dataclass
class TruncationResult:
    weights: np.ndarray
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    n_truncated_lower: int
    n_truncated_upper: int
    percentiles: Optional[tuple[float, float]]

    def to_dict(self) -> dict:
        return {"lower_bound": self.lower_bound, "upper_bound": self.upper_bound,
                "n_truncated_lower": self.n_truncated_lower, "n_truncated_upper": self.n_truncated_upper,
                "percentiles": self.percentiles}


def truncation_percentiles(cfg: WeightingConfig) -> Optional[tuple[float, float]]:
    if cfg.truncation == "custom":
        lo = 0.0 if cfg.truncation_lower is None else float(cfg.truncation_lower)
        hi = 100.0 if cfg.truncation_upper is None else float(cfg.truncation_upper)
        if not (0 <= lo < hi <= 100):
            raise ValueError("Custom truncation percentiles must satisfy 0 <= lower < upper <= 100.")
        return lo, hi
    return TRUNCATION_PERCENTILES.get(cfg.truncation)


def truncate_weights(w: np.ndarray, cfg: WeightingConfig) -> TruncationResult:
    """Cap weights at the chosen percentiles (linear interpolation, R quantile type 7)."""
    pct = truncation_percentiles(cfg)
    w = np.asarray(w, float)
    if pct is None:
        return TruncationResult(w.copy(), None, None, 0, 0, None)
    lo, hi = np.percentile(w, [pct[0], pct[1]])
    out = np.clip(w, lo, hi)
    return TruncationResult(out, float(lo), float(hi), int((w < lo).sum()), int((w > hi).sum()), pct)


def ps_trim_bounds(cfg: WeightingConfig) -> Optional[tuple[float, float]]:
    if cfg.ps_trimming == "none":
        return None
    if cfg.ps_trimming == "symmetric":
        lo = 0.1 if cfg.ps_trim_lower is None else float(cfg.ps_trim_lower)
        return lo, 1.0 - lo
    lo = 0.0 if cfg.ps_trim_lower is None else float(cfg.ps_trim_lower)
    hi = 1.0 if cfg.ps_trim_upper is None else float(cfg.ps_trim_upper)
    if not (0 <= lo < hi <= 1):
        raise ValueError("Propensity score trimming bounds must satisfy 0 <= lower < upper <= 1.")
    return lo, hi


def ps_trim_mask(ps: pd.Series, cfg: WeightingConfig) -> pd.Series:
    b = ps_trim_bounds(cfg)
    if b is None:
        return pd.Series(True, index=ps.index)
    return (ps >= b[0]) & (ps <= b[1])


def effective_sample_size(w: np.ndarray) -> float:
    w = np.asarray(w, float)
    s2 = np.sum(w ** 2)
    return float(np.sum(w) ** 2 / s2) if s2 > 0 else float("nan")


def weight_summary(w: np.ndarray, a: np.ndarray) -> pd.DataFrame:
    rows = []
    for label, m in (("Treatment", a == 1), ("Comparator", a == 0), ("Overall", np.ones_like(a, bool))):
        x = np.asarray(w)[m]
        if x.size == 0:
            continue
        q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
        top = np.sort(x)[::-1]
        k = max(1, int(np.ceil(0.01 * x.size)))
        rows.append({
            "group": label, "n": int(x.size), "sum": float(x.sum()), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "min": float(x.min()), "p1": q[0], "p5": q[1], "p25": q[2], "median": q[3], "p75": q[4], "p95": q[5], "p99": q[6],
            "max": float(x.max()), "ess": effective_sample_size(x), "ess_pct": 100 * effective_sample_size(x) / x.size,
            "top1pct_share": float(top[:k].sum() / x.sum()) if x.sum() > 0 else float("nan"),
        })
    return pd.DataFrame(rows)
