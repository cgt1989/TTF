"""Nonparametric bootstrap that re-estimates the propensity score in every replicate.

Resampling individuals of the eligible cohort and repeating the propensity
score model, the weights (including truncation and trimming) and the outcome
model propagates the uncertainty of the estimated weights, which the robust
sandwich variance ignores (Austin, Stat Med 2016).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.config import StudyConfig
from ttf.design.cohort import EVENT, TIME, TREAT, Y, CENTER
from ttf.adjustment.adjust import W, adjust
from ttf.adjustment.propensity import CovariateCoding
from ttf.outcome.cox import fit_cox
from ttf.outcome.effects import binary_effect, continuous_effect
from ttf.outcome.survival import rmst_difference


@dataclass
class BootstrapResult:
    n_requested: int
    n_successful: int
    seed: int
    estimates: pd.DataFrame
    summary: pd.DataFrame
    failures: list[str] = field(default_factory=list)

    def ci(self, name: str) -> Optional[dict]:
        row = self.summary[self.summary["statistic"] == name]
        return None if row.empty else row.iloc[0].to_dict()

    def to_dict(self) -> dict:
        return {"n_requested": self.n_requested, "n_successful": self.n_successful, "seed": self.seed,
                "summary": self.summary.to_dict(orient="records"), "n_failures": len(self.failures)}


def _estimates(df: pd.DataFrame, config: StudyConfig, taus: list[float]) -> dict:
    if config.weighting.method != "none" and W in df:
        df = df[df[W] > 0]  # matching: unmatched participants (weight 0) are not part of the analysed sample
    a = df[TREAT].to_numpy(float)
    w = df[W].to_numpy(float) if config.weighting.method != "none" else None
    out = {}
    if config.outcome.type == "time_to_event":
        t, e = df[TIME].to_numpy(float), df[EVENT].to_numpy(float)
        strata = df[CENTER].to_numpy() if (config.survival.stratify_by_center and CENTER in df) else None
        cox = fit_cox(t, e, a, weights=w, strata=strata, ties=config.survival.ties, robust=False)
        out["log_hr"] = float(cox.coef[0])
        for tau in taus:
            r = rmst_difference(t, e, a, tau, w)
            out[f"rmst_diff_{tau:g}"] = r.difference
    elif config.outcome.type == "binary":
        b = binary_effect(df[Y].to_numpy(float), a, w)
        out.update({"risk_difference": b.rd, "log_rr": float(np.log(b.rr)), "log_or": float(np.log(b.or_))})
    else:
        c = continuous_effect(df[Y].to_numpy(float), a, w)
        out["mean_difference"] = c.difference
    return out


def bootstrap(cohort_df: pd.DataFrame, config: StudyConfig, codings: Optional[list[CovariateCoding]],
              taus: list[float], n_boot: Optional[int] = None, seed: Optional[int] = None,
              conf_level: Optional[float] = None, progress=None) -> BootstrapResult:
    n_boot = n_boot or config.survival.n_bootstrap
    seed = config.survival.bootstrap_seed if seed is None else seed
    conf_level = conf_level or config.survival.confidence_level
    rng = np.random.default_rng(seed)
    n = len(cohort_df)
    rows, failures = [], []
    base = cohort_df.reset_index(drop=True)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = base.iloc[idx].reset_index(drop=True)
        try:
            adj = adjust(sample, config, codings=codings, compute_diagnostics=False)
            if any(i.severity == "Critical" for i in adj.issues):
                raise RuntimeError("; ".join(i.message for i in adj.issues if i.severity == "Critical"))
            rows.append(_estimates(adj.data, config, taus))
        except Exception as exc:  # replicates with separation or empty groups are recorded, not hidden
            failures.append(f"replicate {b + 1}: {exc}")
        if progress is not None:
            progress((b + 1) / n_boot)
    est = pd.DataFrame(rows)
    alpha = 1 - conf_level
    summ = []
    for col in est.columns:
        v = est[col].dropna().to_numpy()
        if v.size == 0:
            continue
        lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rec = {"statistic": col, "se": float(v.std(ddof=1)) if v.size > 1 else np.nan, "lower": float(lo), "upper": float(hi)}
        if col.startswith("log_"):
            rec.update({"exp_lower": float(np.exp(lo)), "exp_upper": float(np.exp(hi))})
        summ.append(rec)
    return BootstrapResult(n_boot, len(rows), seed, est, pd.DataFrame(summ), failures)
