"""Kaplan-Meier estimation and restricted mean survival time (RMST).

Both estimators accept case weights. Variances are computed with the
infinitesimal jackknife (influence function) treating the weights as fixed:

* for the unweighted Kaplan-Meier estimator this reduces exactly to
  Greenwood's formula;
* for the unweighted RMST it reduces exactly to the variance used by
  ``survRM2`` (sum of A_j^2 d_j / (Y_j (Y_j - d_j)));
* with inverse probability weights it provides a robust (sandwich type)
  variance that ignores the estimation of the propensity score. A bootstrap
  that re-estimates the propensity score is available in
  :mod:`ttf.outcome.bootstrap`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class KMResult:
    time: np.ndarray
    n_risk: np.ndarray          # weighted
    n_event: np.ndarray         # weighted
    n_censor: np.ndarray        # weighted
    n_risk_unweighted: np.ndarray
    n_event_unweighted: np.ndarray
    surv: np.ndarray
    se_log: np.ndarray          # standard error of log S(t)
    lower: np.ndarray
    upper: np.ndarray
    conf_level: float
    conf_type: str
    weighted: bool
    median: float
    median_lower: float
    median_upper: float
    # internals for RMST / influence functions
    _subject_index: Optional[np.ndarray] = None
    _time_in: Optional[np.ndarray] = None
    _event_in: Optional[np.ndarray] = None
    _w_in: Optional[np.ndarray] = None

    @property
    def se(self) -> np.ndarray:
        return self.surv * self.se_log

    def at(self, t: float) -> dict:
        """Survival estimate at time ``t`` (right-continuous step function)."""
        k = np.searchsorted(self.time, t, side="right") - 1
        n_risk_w = float(np.sum(self._w_in[self._time_in >= t]))
        n_risk_u = int(np.sum(self._time_in >= t))
        if k < 0:
            return {"time": t, "surv": 1.0, "lower": 1.0, "upper": 1.0, "se": 0.0,
                    "n_risk": n_risk_u, "n_risk_weighted": n_risk_w, "cum_events": 0}
        cum_ev = int(np.sum((self._time_in <= t) & (self._event_in == 1)))
        return {"time": t, "surv": float(self.surv[k]), "lower": float(self.lower[k]), "upper": float(self.upper[k]),
                "se": float(self.se[k]), "n_risk": n_risk_u, "n_risk_weighted": n_risk_w, "cum_events": cum_ev}

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "time": self.time, "n_risk": self.n_risk, "n_event": self.n_event, "n_censor": self.n_censor,
            "n_risk_unweighted": self.n_risk_unweighted, "n_event_unweighted": self.n_event_unweighted,
            "surv": self.surv, "se": self.se, "lower": self.lower, "upper": self.upper,
        })


def _check_inputs(time, event, weights):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    w = np.ones_like(time) if weights is None else np.asarray(weights, dtype=float)
    if time.shape != event.shape or time.shape != w.shape:
        raise ValueError("time, event and weights must have the same length")
    if np.any(~np.isfinite(time)) or np.any(~np.isfinite(event)) or np.any(~np.isfinite(w)):
        raise ValueError("time, event and weights must be finite")
    if np.any(time < 0):
        raise ValueError("negative follow-up times are not allowed")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    if not np.all(np.isin(event, (0.0, 1.0))):
        raise ValueError("event must be coded 0/1")
    return time, event, w


def _conf_int(surv, se_log, z, conf_type):
    with np.errstate(divide="ignore", invalid="ignore"):
        if conf_type == "log-log":
            logs = np.log(surv)
            valid = (surv > 0) & (surv < 1)
            e1 = np.exp(-z * se_log / logs)
            e2 = np.exp(z * se_log / logs)
            lower = np.where(valid, surv ** e1, np.nan)
            upper = np.where(valid, surv ** e2, np.nan)
        elif conf_type == "log":
            lower = surv * np.exp(-z * se_log)
            upper = np.minimum(1.0, surv * np.exp(z * se_log))
            lower = np.where(surv > 0, lower, np.nan)
            upper = np.where(surv > 0, upper, np.nan)
        elif conf_type == "plain":
            se = surv * se_log
            lower = np.maximum(0.0, surv - z * se)
            upper = np.minimum(1.0, surv + z * se)
        else:
            raise ValueError(f"unknown conf_type {conf_type}")
    one = surv >= 1.0
    lower = np.where(one, 1.0, lower)
    upper = np.where(one, 1.0, upper)
    return lower, upper


def _quantile(time: np.ndarray, curve: np.ndarray, p: float = 0.5, tol: float = 1e-10) -> float:
    """First time at which ``curve`` <= p. When the curve equals p exactly over an
    interval, return the midpoint to the next drop (same convention as R ``survfit``)."""
    idx = np.where(curve <= p + tol)[0]
    if idx.size == 0 or not np.isfinite(curve[idx[0]]):
        return float("nan")
    k = idx[0]
    if abs(curve[k] - p) < tol:
        later = np.where(curve < p - tol)[0]
        if later.size:
            return float((time[k] + time[later[0]]) / 2.0)
        return float(time[k])
    return float(time[k])


def kaplan_meier(time, event, weights=None, conf_level: float = 0.95, conf_type: str = "log-log") -> KMResult:
    t, d, w = _check_inputs(time, event, weights)
    weighted = weights is not None and not np.allclose(w, 1.0)
    uniq, inv = np.unique(t, return_inverse=True)
    m = uniq.size
    wd = np.bincount(inv, weights=w * d, minlength=m)
    wc = np.bincount(inv, weights=w * (1 - d), minlength=m)
    w_at = np.bincount(inv, weights=w, minlength=m)
    n_risk = np.cumsum(w_at[::-1])[::-1]
    ud = np.bincount(inv, weights=d, minlength=m)
    u_at = np.bincount(inv, minlength=m).astype(float)
    un_risk = np.cumsum(u_at[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n_risk > 0, wd / n_risk, 0.0)
    surv = np.cumprod(1.0 - h)
    # Influence function of log S(t) (infinitesimal jackknife); equals Greenwood when w = 1.
    nd = n_risk - wd
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(nd > 0, h / nd, 0.0)
        inv_nd = np.where(nd > 0, 1.0 / nd, 0.0)
    C = np.cumsum(c)
    b = C[inv] - d * inv_nd[inv]          # final influence value of each subject (after its exit)
    w2 = w ** 2
    w2_by_t = np.bincount(inv, weights=w2, minlength=m)
    w2b2_by_t = np.bincount(inv, weights=w2 * b ** 2, minlength=m)
    w2_gt = w2.sum() - np.cumsum(w2_by_t)   # subjects still at risk after t_k
    var_log = C ** 2 * w2_gt + np.cumsum(w2b2_by_t)
    dead = nd <= 0
    first_dead = np.argmax(dead) if dead.any() and np.any(wd[dead] > 0) else None
    se_log = np.sqrt(np.maximum(var_log, 0.0))
    if first_dead is not None:
        se_log[first_dead:] = np.nan
    z = stats.norm.ppf(0.5 + conf_level / 2.0)
    lower, upper = _conf_int(surv, se_log, z, conf_type)
    ev = wd > 0
    med = _quantile(uniq[ev], surv[ev]) if ev.any() else float("nan")
    # The lower confidence limit of the median is where the lower band crosses 0.5 (Brookmeyer-Crowley).
    med_lo = _quantile(uniq[ev], lower[ev]) if ev.any() else float("nan")
    med_hi = _quantile(uniq[ev], upper[ev]) if ev.any() else float("nan")
    return KMResult(
        time=uniq, n_risk=n_risk, n_event=wd, n_censor=wc, n_risk_unweighted=un_risk,
        n_event_unweighted=ud, surv=surv, se_log=se_log, lower=lower, upper=upper,
        conf_level=conf_level, conf_type=conf_type, weighted=weighted,
        median=med, median_lower=med_lo, median_upper=med_hi,
        _subject_index=inv, _time_in=t, _event_in=d, _w_in=w,
    )


@dataclass
class RMSTResult:
    tau: float
    rmst: float
    se: float
    lower: float
    upper: float
    conf_level: float
    #: weighted influence contribution of each subject (w_i * IF_i), used for clustered variances
    influence: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {"tau": self.tau, "rmst": self.rmst, "se": self.se, "lower": self.lower, "upper": self.upper}


def _cluster_var(contrib: np.ndarray, cluster) -> float:
    """Sum of squared influence contributions, aggregated within clusters when given."""
    if cluster is None:
        return float(np.sum(contrib ** 2))
    codes = pd.factorize(pd.Series(cluster).astype(str))[0]
    return float(np.sum(np.bincount(codes, weights=contrib) ** 2))


def rmst(time, event, tau: float, weights=None, conf_level: float = 0.95, cluster=None) -> RMSTResult:
    """Area under the (weighted) Kaplan-Meier curve from 0 to ``tau``.

    ``cluster`` (for example, the center) aggregates the influence functions within clusters
    before squaring (cluster-robust variance)."""
    t, d, w = _check_inputs(time, event, weights)
    uniq, inv = np.unique(t, return_inverse=True)
    m = uniq.size
    wd = np.bincount(inv, weights=w * d, minlength=m)
    w_at = np.bincount(inv, weights=w, minlength=m)
    n_risk = np.cumsum(w_at[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n_risk > 0, wd / n_risk, 0.0)
    surv = np.cumprod(1.0 - h)
    K = np.searchsorted(uniq, tau, side="right")  # unique times <= tau are 0..K-1
    grid = np.concatenate(([0.0], uniq[:K], [tau]))
    s_steps = np.concatenate(([1.0], surv[:K]))
    widths = np.diff(grid)
    areas = widths * s_steps
    est = float(areas.sum())
    # A_j = integral of S from t_j to tau, for j < K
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
    contrib = w * infl
    var = _cluster_var(contrib, cluster)
    se = float(np.sqrt(var))
    z = stats.norm.ppf(0.5 + conf_level / 2.0)
    return RMSTResult(float(tau), est, se, est - z * se, est + z * se, conf_level, contrib)


@dataclass
class RMSTDifference:
    tau: float
    rmst_treated: RMSTResult
    rmst_comparator: RMSTResult
    difference: float
    se: float
    lower: float
    upper: float
    p_value: float
    ratio: float
    ratio_lower: float
    ratio_upper: float
    method: str = "influence function"

    def to_dict(self) -> dict:
        return {
            "tau": self.tau,
            "rmst_treated": self.rmst_treated.rmst, "rmst_treated_lower": self.rmst_treated.lower,
            "rmst_treated_upper": self.rmst_treated.upper,
            "rmst_comparator": self.rmst_comparator.rmst, "rmst_comparator_lower": self.rmst_comparator.lower,
            "rmst_comparator_upper": self.rmst_comparator.upper,
            "difference": self.difference, "se": self.se, "lower": self.lower, "upper": self.upper,
            "p_value": self.p_value, "ratio": self.ratio, "ratio_lower": self.ratio_lower,
            "ratio_upper": self.ratio_upper, "method": self.method,
        }


def rmst_difference(time, event, treat, tau: float, weights=None, conf_level: float = 0.95,
                    cluster=None) -> RMSTDifference:
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    treat = np.asarray(treat, float)
    w = None if weights is None else np.asarray(weights, float)
    cl = None if cluster is None else np.asarray(cluster)
    g1, g0 = treat == 1, treat == 0
    r1 = rmst(time[g1], event[g1], tau, None if w is None else w[g1], conf_level, None if cl is None else cl[g1])
    r0 = rmst(time[g0], event[g0], tau, None if w is None else w[g0], conf_level, None if cl is None else cl[g0])
    diff = r1.rmst - r0.rmst
    if cl is None:
        se = float(np.sqrt(r1.se ** 2 + r0.se ** 2))
    else:
        # both strategies share clusters, so the influence of the difference is aggregated jointly
        contrib = np.zeros(len(time))
        contrib[g1] = r1.influence
        contrib[g0] = -r0.influence
        se = float(np.sqrt(_cluster_var(contrib, cl)))
    z = stats.norm.ppf(0.5 + conf_level / 2.0)
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else float("nan")
    lr = np.log(r1.rmst / r0.rmst)
    se_lr = float(np.sqrt((r1.se / r1.rmst) ** 2 + (r0.se / r0.rmst) ** 2))
    return RMSTDifference(float(tau), r1, r0, diff, se, diff - z * se, diff + z * se, p,
                          float(np.exp(lr)), float(np.exp(lr - z * se_lr)), float(np.exp(lr + z * se_lr)),
                          "influence function" + (", clustered" if cl is not None else ""))


def max_followup_by_group(time, treat) -> tuple[float, float]:
    time = np.asarray(time, float)
    treat = np.asarray(treat, float)
    return float(time[treat == 1].max()), float(time[treat == 0].max())


def reverse_km_median_followup(time, event) -> dict:
    """Median potential follow-up by the reverse Kaplan-Meier method."""
    km = kaplan_meier(time, 1 - np.asarray(event, float), conf_type="log-log")
    return {"median": km.median, "lower": km.median_lower, "upper": km.median_upper}


@dataclass
class NelsonAalenResult:
    time: np.ndarray
    cumhaz: np.ndarray
    se: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n_risk: np.ndarray
    n_event: np.ndarray
    n_risk_unweighted: np.ndarray
    weighted: bool
    conf_level: float

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"time": self.time, "cumhaz": self.cumhaz, "se": self.se, "lower": self.lower,
                             "upper": self.upper, "n_risk": self.n_risk, "n_event": self.n_event,
                             "n_risk_unweighted": self.n_risk_unweighted})


def nelson_aalen(time, event, weights=None, conf_level: float = 0.95) -> NelsonAalenResult:
    """(Weighted) Nelson-Aalen cumulative hazard, H(t) = sum of d_j / n_j over event times <= t.

    Without weights the variance is Aalen's estimator; with weights it is the infinitesimal
    jackknife treating the weights as fixed (both as in ``survival::survfit``). Confidence
    intervals are computed on the log scale.
    """
    t, d, w = _check_inputs(time, event, weights)
    weighted = weights is not None and not np.allclose(w, 1.0)
    uniq, inv = np.unique(t, return_inverse=True)
    m = uniq.size
    wd = np.bincount(inv, weights=w * d, minlength=m)
    w_at = np.bincount(inv, weights=w, minlength=m)
    n_risk = np.cumsum(w_at[::-1])[::-1]
    un_risk = np.cumsum(np.bincount(inv, minlength=m)[::-1])[::-1].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n_risk > 0, wd / n_risk, 0.0)
        c = np.where(n_risk > 0, h / n_risk, 0.0)
        inv_n = np.where(n_risk > 0, 1.0 / n_risk, 0.0)
    H = np.cumsum(h)
    C = np.cumsum(c)
    b = C[inv] - d * inv_n[inv]
    w2 = w ** 2
    w2_gt = w2.sum() - np.cumsum(np.bincount(inv, weights=w2, minlength=m))
    var = C ** 2 * w2_gt + np.cumsum(np.bincount(inv, weights=w2 * b ** 2, minlength=m))
    if not weighted:
        # Aalen's variance, sum d_j / n_j^2 (the convention of survival::survfit without weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.cumsum(np.where(n_risk > 0, wd / n_risk ** 2, 0.0))
    se = np.sqrt(np.maximum(var, 0.0))
    z = stats.norm.ppf(0.5 + conf_level / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(H > 0, np.exp(z * se / H), 1.0)
    return NelsonAalenResult(uniq, H, se, H / f, H * f, n_risk, wd, un_risk, weighted, conf_level)
