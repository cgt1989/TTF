"""Clinical effectiveness measures for the cost-effectiveness analysis.

Every measure is computed from the participants and weights of the emulated trial, so the effectiveness refers to
the same target population as the clinical analysis. The hazard ratio is never used as a measure of effectiveness:
survival is transformed into absolute, clinically interpretable quantities (restricted mean survival time, life
years, survival probabilities, events avoided).

Each estimator returns the estimate and the per-participant influence contributions (``w_i * IF_i``), whose sum of
squares is the robust variance. The contributions of costs and effects of the same participants give their
covariance, which the probabilistic analysis uses to represent the sampling uncertainty of the clinical data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ttf.config import DAYS_PER_UNIT


def units_per_year(unit: str) -> float:
    return DAYS_PER_UNIT["years"] / DAYS_PER_UNIT[unit]


def continuous_rate(annual_rate_pct: Optional[float], unit: str) -> float:
    """Continuous discount rate per time unit for an annual rate in percent: (1 + r)^(-t) = exp(-k t)."""
    r = (annual_rate_pct or 0.0) / 100.0
    return np.log1p(r) / units_per_year(unit)


def discount_integral(a, b, k: float):
    """Integral of exp(-k t) from a to b (equals b - a when k = 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if k == 0:
        return b - a
    return (np.exp(-k * a) - np.exp(-k * b)) / k


@dataclass
class Estimate:
    value: float
    contrib: np.ndarray        # per-participant influence contributions (same order as the input)

    @property
    def se(self) -> float:
        return float(np.sqrt(np.sum(self.contrib ** 2)))


def _km_parts(time, event, weights):
    t = np.asarray(time, float)
    d = np.asarray(event, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)
    uniq, inv = np.unique(t, return_inverse=True)
    m = uniq.size
    wd = np.bincount(inv, weights=w * d, minlength=m)
    n_risk = np.cumsum(np.bincount(inv, weights=w, minlength=m)[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n_risk > 0, wd / n_risk, 0.0)
    surv = np.cumprod(1.0 - h)
    return t, d, w, uniq, inv, wd, n_risk, h, surv


def km_area(time, event, tau: float, weights=None, k: float = 0.0) -> Estimate:
    """Discounted area under the weighted Kaplan-Meier curve from 0 to ``tau``: integral of S(t) exp(-k t) dt.

    With k = 0 this is the restricted mean survival time and reproduces ``ttf.outcome.survival.rmst``."""
    t, d, w, uniq, inv, wd, n_risk, h, surv = _km_parts(time, event, weights)
    m = uniq.size
    K = np.searchsorted(uniq, tau, side="right")
    grid = np.concatenate(([0.0], uniq[:K], [tau]))
    s_steps = np.concatenate(([1.0], surv[:K]))
    areas = s_steps * discount_integral(grid[:-1], grid[1:], k)
    est = float(areas.sum())
    A = np.zeros(m)
    if K > 0:
        A[:K] = np.cumsum(areas[::-1])[::-1][1:]
    nd = n_risk - wd
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(nd > 0, A * h / nd, 0.0)
        a_nd = np.where(nd > 0, A / nd, 0.0)
    C = np.cumsum(c)
    j = np.minimum(inv, K - 1) if K > 0 else np.full_like(inv, -1)
    infl = np.where(j >= 0, C[np.maximum(j, 0)], 0.0) - d * (inv < K) * a_nd[inv]
    return Estimate(est, w * infl)


def km_survival_at(time, event, t0: float, weights=None) -> Estimate:
    """Weighted Kaplan-Meier survival probability at ``t0`` with its influence contributions."""
    t, d, w, uniq, inv, wd, n_risk, h, surv = _km_parts(time, event, weights)
    K = np.searchsorted(uniq, t0, side="right")
    s = float(surv[K - 1]) if K > 0 else 1.0
    nd = n_risk - wd
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = np.where(nd > 0, h / nd, 0.0)             # Greenwood-type increments
        jump = np.where(nd > 0, 1.0 / nd, 0.0)
    cum = np.cumsum(dl)
    j = np.minimum(inv, K - 1) if K > 0 else np.full_like(inv, -1)
    at_risk_part = np.where(j >= 0, cum[np.maximum(j, 0)], 0.0)
    event_part = d * (inv < K) * jump[inv]
    infl = -s * (event_part - at_risk_part)
    return Estimate(s, w * infl)


def km_curve(time, event, weights=None) -> tuple[np.ndarray, np.ndarray]:
    t, d, w, uniq, inv, wd, n_risk, h, surv = _km_parts(time, event, weights)
    return uniq, surv


def weighted_mean(values, weights=None) -> Estimate:
    v = np.asarray(values, float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    sw = w.sum()
    m = float(np.sum(w * v) / sw)
    return Estimate(m, w * (v - m) / sw)


def pfs_data(os_time, os_event, t0_dates, prog_dates, days_per_unit: float, prog_indicator=None):
    """Progression-free survival: time to progression or death, whichever occurs first.

    Progression after the end of follow-up of the overall survival analysis is ignored (censored)."""
    import pandas as pd

    ot = np.asarray(os_time, float)
    oe = np.asarray(os_event, float)
    pt = (pd.to_datetime(prog_dates) - pd.to_datetime(t0_dates)).dt.days.to_numpy(float) / days_per_unit
    has = ~np.isnan(pt)
    if prog_indicator is not None:
        has &= np.asarray(prog_indicator, bool)
    prog = has & (pt <= ot) & (pt >= 0)
    time = np.where(prog, pt, ot)
    event = np.where(prog, 1.0, oe)
    n_negative = int(np.sum(has & (pt < 0)))
    return time, event, n_negative


@dataclass
class SurvivalCurve:
    """Survival function of one arm: Kaplan-Meier, parametric, or Kaplan-Meier followed by a parametric tail."""
    kind: str                                # "km", "parametric" or "km_then_parametric"
    km_time: np.ndarray
    km_surv: np.ndarray
    parametric: Optional[Callable] = None     # t -> S(t)
    cut: Optional[float] = None               # end of the Kaplan-Meier part

    def __call__(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        km = self._km(t)
        if self.kind == "km" or self.parametric is None:
            return km
        if self.kind == "parametric":
            return self.parametric(t)
        s_cut = self._km(np.array([self.cut]))[0]
        p_cut = max(float(self.parametric(np.array([self.cut]))[0]), 1e-300)
        return np.where(t <= self.cut, km, s_cut * self.parametric(t) / p_cut)

    def _km(self, t):
        idx = np.searchsorted(self.km_time, t, side="right")
        return np.where(idx > 0, self.km_surv[np.maximum(idx - 1, 0)], 1.0)
