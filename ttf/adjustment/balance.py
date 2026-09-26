"""Covariate balance: standardized mean differences (SMD).

* Continuous covariates: (mean_1 - mean_0) / SD_ref
* Binary covariates and each level of categorical covariates:
  (p_1 - p_0) / sqrt(pooled p(1 - p))

The denominator is always computed in the unweighted sample (pooled SD of both
groups for ATE and ATO, SD of the treated group for ATT) and is the same before
and after weighting, so that changes in the SMD reflect changes in the means
only (Austin and Stuart, Stat Med 2015). Hypothesis tests are not used to assess
balance. Variance ratios are reported for continuous covariates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ttf.adjustment.propensity import CovariateCoding, level_series, MISSING_LEVEL


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * x) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def _wvar(x: np.ndarray, w: np.ndarray) -> float:
    """Weighted variance with the reliability-weights correction (equals var() when w = 1)."""
    sw = np.sum(w)
    if sw <= 0:
        return float("nan")
    m = np.sum(w * x) / sw
    denom = sw - np.sum(w ** 2) / sw
    return float(np.sum(w * (x - m) ** 2) / denom) if denom > 0 else float("nan")


def _smd(m1, m0, v1, v0, estimand: str) -> float:
    ref = v1 if estimand == "ATT" else (v1 + v0) / 2.0
    if not np.isfinite(ref) or ref <= 0:
        return 0.0 if abs(m1 - m0) < 1e-12 else float("inf")
    return float((m1 - m0) / np.sqrt(ref))


def balance_table(df: pd.DataFrame, codings: list[CovariateCoding], a: np.ndarray, w: Optional[np.ndarray],
                  estimand: str = "ATE") -> pd.DataFrame:
    a = np.asarray(a, float)
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    ones = np.ones_like(a)
    t, c = a == 1, a == 0
    rows = []
    for cod in codings:
        s = df[cod.name]
        if cod.linear:
            x = pd.to_numeric(s, errors="coerce").to_numpy(float) if not pd.api.types.is_numeric_dtype(s) else s.to_numpy(float)
            items = [(None, x, "continuous" if cod.type == "continuous" else "ordinal (linear)")]
        else:
            lv = level_series(s)
            if cod.missing_level_added:
                lv = lv.where(lv.notna(), MISSING_LEVEL)
            items = [(level, (lv == level).to_numpy(float), cod.type) for level in cod.levels]
            if cod.type == "binary" and len(cod.levels) == 2:
                non_ref = [lvl for lvl in cod.levels if lvl != cod.reference]
                items = [(lvl, (lv == lvl).to_numpy(float), "binary") for lvl in non_ref]
        for level, x, kind in items:
            ok = np.isfinite(x)
            x1, x0 = x[t & ok], x[c & ok]
            u1, u0 = ones[t & ok], ones[c & ok]
            w1, w0 = w[t & ok], w[c & ok]
            is_prop = kind not in ("continuous", "ordinal (linear)")
            m1u, m0u = _wmean(x1, u1), _wmean(x0, u0)
            m1w, m0w = _wmean(x1, w1), _wmean(x0, w0)
            if is_prop:
                v1u, v0u = m1u * (1 - m1u), m0u * (1 - m0u)
                v1w, v0w = m1w * (1 - m1w), m0w * (1 - m0w)
            else:
                v1u, v0u = _wvar(x1, u1), _wvar(x0, u0)
                v1w, v0w = _wvar(x1, w1), _wvar(x0, w0)
            rows.append({
                "covariate": cod.name,
                "level": level,
                "label": cod.name if level is None else f"{cod.name}: {level}",
                "type": kind,
                "reference": (level == cod.reference) if level is not None else False,
                "treated_unweighted": m1u,
                "comparator_unweighted": m0u,
                "smd_unweighted": _smd(m1u, m0u, v1u, v0u, estimand),
                "treated_weighted": m1w,
                "comparator_weighted": m0w,
                "smd_weighted": _smd(m1w, m0w, v1u, v0u, estimand),
                "variance_ratio_unweighted": (v1u / v0u) if (not is_prop and v0u > 0) else np.nan,
                "variance_ratio_weighted": (v1w / v0w) if (not is_prop and v0w > 0) else np.nan,
            })
    out = pd.DataFrame(rows)
    if len(out):
        out["abs_smd_unweighted"] = out["smd_unweighted"].abs()
        out["abs_smd_weighted"] = out["smd_weighted"].abs()
    return out


def balance_summary(bal: pd.DataFrame, threshold: float = 0.10) -> dict:
    if bal is None or bal.empty:
        return {"max_smd_before": float("nan"), "max_smd_after": float("nan"), "n_imbalanced_before": 0,
                "n_imbalanced_after": 0, "n_items": 0, "threshold": threshold}
    return {
        "max_smd_before": float(bal["abs_smd_unweighted"].max()),
        "max_smd_after": float(bal["abs_smd_weighted"].max()),
        "n_imbalanced_before": int((bal["abs_smd_unweighted"] > threshold).sum()),
        "n_imbalanced_after": int((bal["abs_smd_weighted"] > threshold).sum()),
        "imbalanced_after": bal.loc[bal["abs_smd_weighted"] > threshold, "label"].tolist(),
        "n_items": int(len(bal)),
        "threshold": threshold,
    }
