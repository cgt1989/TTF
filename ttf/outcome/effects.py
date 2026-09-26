"""Weighted effect estimates for binary and continuous outcomes.

Standard errors use the influence function of the weighted (Hajek) means,
treating the weights as fixed (robust variance).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _wmean_if(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    W = w.sum()
    m = float(np.sum(w * y) / W)
    infl = w * (y - m) / W
    return m, float(np.sqrt(np.sum(infl ** 2)))


@dataclass
class BinaryEffect:
    risk_treated: float
    risk_comparator: float
    se_treated: float
    se_comparator: float
    rd: float
    rd_lower: float
    rd_upper: float
    rr: float
    rr_lower: float
    rr_upper: float
    or_: float
    or_lower: float
    or_upper: float
    p_value: float
    n_treated: int
    n_comparator: int
    events_treated: int
    events_comparator: int

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["OR"] = d.pop("or_")
        return d


def binary_effect(y, a, w=None, conf_level: float = 0.95) -> BinaryEffect:
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    z = stats.norm.ppf(0.5 + conf_level / 2)
    t, c = a == 1, a == 0
    p1, s1 = _wmean_if(y[t], w[t])
    p0, s0 = _wmean_if(y[c], w[c])
    rd = p1 - p0
    se_rd = np.sqrt(s1 ** 2 + s0 ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lrr = np.log(p1 / p0)
        se_lrr = np.sqrt((s1 / p1) ** 2 + (s0 / p0) ** 2)
        lor = np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0))
        se_lor = np.sqrt((s1 / (p1 * (1 - p1))) ** 2 + (s0 / (p0 * (1 - p0))) ** 2)
    p = float(2 * stats.norm.sf(abs(rd / se_rd))) if se_rd > 0 else float("nan")
    return BinaryEffect(p1, p0, s1, s0, rd, rd - z * se_rd, rd + z * se_rd,
                        float(np.exp(lrr)), float(np.exp(lrr - z * se_lrr)), float(np.exp(lrr + z * se_lrr)),
                        float(np.exp(lor)), float(np.exp(lor - z * se_lor)), float(np.exp(lor + z * se_lor)), p,
                        int(t.sum()), int(c.sum()), int(y[t].sum()), int(y[c].sum()))


@dataclass
class ContinuousEffect:
    mean_treated: float
    mean_comparator: float
    se_treated: float
    se_comparator: float
    difference: float
    lower: float
    upper: float
    p_value: float
    n_treated: int
    n_comparator: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def continuous_effect(y, a, w=None, conf_level: float = 0.95) -> ContinuousEffect:
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    z = stats.norm.ppf(0.5 + conf_level / 2)
    t, c = a == 1, a == 0
    m1, s1 = _wmean_if(y[t], w[t])
    m0, s0 = _wmean_if(y[c], w[c])
    diff = m1 - m0
    se = np.sqrt(s1 ** 2 + s0 ** 2)
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else float("nan")
    return ContinuousEffect(m1, m0, s1, s0, diff, diff - z * se, diff + z * se, p, int(t.sum()), int(c.sum()))
