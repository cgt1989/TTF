"""Propensity score matching (greedy nearest-neighbour matching on the logit of the propensity score).

Each treated participant is matched to up to ``ratio`` comparator participants whose logit(PS) lies
within a caliper of ``caliper`` standard deviations of the logit(PS). The standard deviation is the
pooled one, sqrt((s1² + s0²) / 2); a caliper of 0.2 is the width recommended by Austin (2011).
Treated participants are processed in a deterministic order (by default from the largest to the
smallest PS, ties by row order) so that the exported R and Stata scripts reproduce the same matched
sample. Without replacement a comparator is used at most once.

The matched sample is represented by weights: 1 for matched treated participants and, for each
comparator, the sum over its matched sets of 1 / (number of comparators in the set). Unmatched
participants receive weight 0, so that the "before" balance and the crude analysis still use the
whole eligible cohort. The estimand is the ATT in the matched treated participants; when treated
participants remain unmatched it no longer refers to all treated individuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

MATCHING_ORDERS = ("largest", "smallest", "data")


@dataclass
class MatchResult:
    weights: np.ndarray
    matched_set: np.ndarray          # matched-set identifier (treated row position); -1 when unmatched
    n_treated: int
    n_treated_matched: int
    n_comparator: int
    n_comparator_matched: int
    n_sets_complete: int             # sets with the full number of comparators
    caliper_width: Optional[float]   # on the logit(PS) scale
    sd_logit: float
    ratio: int
    replace: bool
    order: str

    @property
    def n_treated_unmatched(self) -> int:
        return self.n_treated - self.n_treated_matched

    def to_dict(self) -> dict:
        return {"n_treated": self.n_treated, "n_treated_matched": self.n_treated_matched,
                "n_treated_unmatched": self.n_treated_unmatched, "n_comparator": self.n_comparator,
                "n_comparator_matched": self.n_comparator_matched, "n_sets_complete": self.n_sets_complete,
                "caliper_width_logit": self.caliper_width, "sd_logit_ps": self.sd_logit, "ratio": self.ratio,
                "replace": self.replace, "order": self.order}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def pooled_sd(x: np.ndarray, a: np.ndarray) -> float:
    v1 = np.var(x[a == 1], ddof=1) if (a == 1).sum() > 1 else 0.0
    v0 = np.var(x[a == 0], ddof=1) if (a == 0).sum() > 1 else 0.0
    return float(np.sqrt((v1 + v0) / 2))


def match_on_ps(ps: np.ndarray, a: np.ndarray, ratio: int = 1, caliper: Optional[float] = 0.2, replace: bool = False,
                order: str = "largest") -> MatchResult:
    """Greedy nearest-neighbour matching of treated (a = 1) to comparator (a = 0) participants."""
    if ratio < 1:
        raise ValueError("The matching ratio must be at least 1.")
    if order not in MATCHING_ORDERS:
        raise ValueError(f"Unknown matching order: {order}")
    a = np.asarray(a, float)
    lp = logit(ps)
    n = len(a)
    sd = pooled_sd(lp, a)
    width = None if caliper is None or caliper <= 0 else float(caliper) * sd
    treated = np.flatnonzero(a == 1)
    controls = np.flatnonzero(a == 0)
    if order == "largest":
        treated = treated[np.lexsort((treated, -lp[treated]))]
    elif order == "smallest":
        treated = treated[np.lexsort((treated, lp[treated]))]
    available = np.ones(len(controls), bool)
    weights = np.zeros(n)
    matched_set = np.full(n, -1, dtype=np.int64)
    n_complete = 0
    for i in treated:
        dist = np.abs(lp[controls] - lp[i])
        ok = available.copy() if not replace else np.ones(len(controls), bool)
        if width is not None:
            ok &= dist <= width
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            continue
        # nearest first; ties broken by row order
        chosen = cand[np.lexsort((controls[cand], dist[cand]))][:ratio]
        k = len(chosen)
        weights[i] = 1.0
        matched_set[i] = i
        weights[controls[chosen]] += 1.0 / k
        if not replace:
            available[chosen] = False
            matched_set[controls[chosen]] = i
        n_complete += int(k == ratio)
    return MatchResult(weights, matched_set, int(len(treated)), int((weights[a == 1] > 0).sum()), int(len(controls)),
                       int((weights[a == 0] > 0).sum()), n_complete, width, sd, int(ratio), bool(replace), order)
