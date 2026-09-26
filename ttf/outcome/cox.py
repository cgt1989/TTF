"""Weighted Cox proportional hazards model.

Implements the partial likelihood with case weights, Efron or Breslow handling
of tied event times, optional strata, the model-based variance, the robust
(sandwich) variance of Lin and Wei based on weighted score residuals, and the
Schoenfeld residuals used by the proportional hazards diagnostics.

The computations follow the conventions of the R ``survival`` package
(``coxph``), so that exported R scripts reproduce the estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from ttf.i18n import tr


@dataclass
class _EventTimeStats:
    """Per event time quantities of one stratum at a given beta."""

    times: np.ndarray            # unique event times (ascending)
    H: np.ndarray                # sum_k meanwt / d_k
    XH: np.ndarray               # sum_k meanwt * xbar_k / d_k             (m x p)
    H2: np.ndarray               # sum_k (1 - k/nd) meanwt / d_k
    XH2: np.ndarray              # sum_k (1 - k/nd) meanwt * xbar_k / d_k   (m x p)
    mean: np.ndarray             # average of xbar_k over k                 (m x p)
    info: np.ndarray             # information increments                   (m x p x p)
    dw: np.ndarray               # total weight of deaths
    nd: np.ndarray               # number of deaths


@dataclass
class CoxResult:
    names: list[str]
    coef: np.ndarray
    var_model: np.ndarray
    var_robust: Optional[np.ndarray]
    loglik_null: float
    loglik: float
    n: int
    n_events: int
    weighted_n: float
    weighted_events: float
    ties: str
    iterations: int
    converged: bool
    conf_level: float = 0.95
    robust: bool = True
    score_residuals: Optional[np.ndarray] = None
    schoenfeld: Optional[pd.DataFrame] = None
    stratified: bool = False
    warnings: list[str] = field(default_factory=list)
    #: Quantities reused by the proportional hazards test (not serialised).
    internals: Optional[dict] = field(default=None, repr=False)

    @property
    def var(self) -> np.ndarray:
        return self.var_robust if (self.robust and self.var_robust is not None) else self.var_model

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.var))

    @property
    def se_model(self) -> np.ndarray:
        return np.sqrt(np.diag(self.var_model))

    def summary(self) -> pd.DataFrame:
        z = stats.norm.ppf(0.5 + self.conf_level / 2.0)
        se = self.se
        zval = self.coef / se
        return pd.DataFrame({
            "term": self.names,
            "coef": self.coef,
            "se_model": self.se_model,
            "se_robust": np.sqrt(np.diag(self.var_robust)) if self.var_robust is not None else np.nan,
            "HR": np.exp(self.coef),
            "lower": np.exp(self.coef - z * se),
            "upper": np.exp(self.coef + z * se),
            "z": zval,
            "p_value": 2 * stats.norm.sf(np.abs(zval)),
        })

    def hr(self, term: Optional[str] = None) -> dict:
        s = self.summary()
        row = s.iloc[0] if term is None else s[s.term == term].iloc[0]
        return {"term": row.term, "HR": float(row.HR), "lower": float(row.lower), "upper": float(row.upper),
                "p_value": float(row.p_value), "coef": float(row.coef), "se": float(row.se_robust if self.robust else row.se_model),
                "se_model": float(row.se_model), "variance": "robust" if self.robust else "model-based"}


def _stratum_stats(t: np.ndarray, d: np.ndarray, w: np.ndarray, X: np.ndarray, eta: np.ndarray,
                   ties: str) -> tuple[_EventTimeStats, float, np.ndarray]:
    """Event time statistics for one stratum. Returns (stats, loglik, score)."""
    n, p = X.shape
    r = np.exp(eta)
    wr = w * r
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    uniq, first = np.unique(ts, return_index=True)
    # risk-set sums at each unique time (all subjects with time >= u)
    cs0 = np.cumsum(wr[order][::-1])[::-1]
    cs1 = np.cumsum((wr[:, None] * X)[order][::-1], axis=0)[::-1]
    XX = X[:, :, None] * X[:, None, :]
    cs2 = np.cumsum((wr[:, None, None] * XX)[order][::-1], axis=0)[::-1]
    S0_all, S1_all, S2_all = cs0[first], cs1[first], cs2[first]
    # death sets
    inv = np.searchsorted(uniq, t)
    dmask = d == 1
    m_all = uniq.size
    D0 = np.bincount(inv[dmask], weights=wr[dmask], minlength=m_all)
    D1 = np.zeros((m_all, p))
    np.add.at(D1, inv[dmask], (wr[:, None] * X)[dmask])
    D2 = np.zeros((m_all, p, p))
    np.add.at(D2, inv[dmask], (wr[:, None, None] * XX)[dmask])
    dw = np.bincount(inv[dmask], weights=w[dmask], minlength=m_all)
    nd = np.bincount(inv[dmask], minlength=m_all)
    ev = nd > 0
    uniq, S0, S1, S2, D0, D1, D2, dw, nd = (a[ev] for a in (uniq, S0_all, S1_all, S2_all, D0, D1, D2, dw, nd))
    m = uniq.size
    if ties == "breslow":
        steps_nd = np.ones(m, dtype=int)
        meanwt = dw
    else:
        steps_nd = nd
        meanwt = dw / nd
    H = np.zeros(m)
    H2 = np.zeros(m)
    XH = np.zeros((m, p))
    XH2 = np.zeros((m, p))
    mean = np.zeros((m, p))
    info = np.zeros((m, p, p))
    loglik = float(np.sum((w * eta)[dmask]))
    score = (w[:, None] * X)[dmask].sum(axis=0)
    kmax = int(steps_nd.max()) if m else 0
    for k in range(kmax):
        act = steps_nd > k
        frac = np.where(act, k / steps_nd, 0.0)
        dk = S0 - frac * D0
        xbar = (S1 - frac[:, None] * D1) / dk[:, None]
        mw = np.where(act, meanwt, 0.0)
        loglik -= float(np.sum(mw[act] * np.log(dk[act])))
        score -= (mw[:, None] * xbar).sum(axis=0)
        h = mw / dk
        H += h
        H2 += (1 - frac) * h
        XH += h[:, None] * xbar
        XH2 += ((1 - frac) * h)[:, None] * xbar
        mean += np.where(act[:, None], xbar, 0.0) / steps_nd[:, None]
        s2 = (S2 - frac[:, None, None] * D2) / dk[:, None, None]
        info += mw[:, None, None] * (s2 - xbar[:, :, None] * xbar[:, None, :])
    st = _EventTimeStats(uniq, H, XH, H2, XH2, mean, info, dw, nd)
    return st, loglik, score


def _score_residuals(t, d, X, eta, st: _EventTimeStats) -> np.ndarray:
    """Score residuals (one row per subject), following survival::coxph conventions."""
    n, p = X.shape
    r = np.exp(eta)
    times = st.times
    cumH = np.concatenate(([0.0], np.cumsum(st.H)))
    cumXH = np.vstack((np.zeros((1, p)), np.cumsum(st.XH, axis=0)))
    k_lt = np.searchsorted(times, t, side="left")          # number of event times strictly before t
    resid = -r[:, None] * (X * cumH[k_lt][:, None] - cumXH[k_lt])
    at = (k_lt < times.size) & (times[np.minimum(k_lt, times.size - 1)] == t) if times.size else np.zeros(n, bool)
    if at.any():
        j = k_lt[at]
        died = d[at] == 1
        xa = X[at]
        ra = r[at]
        contrib = np.where(
            died[:, None],
            (xa - st.mean[j]) - ra[:, None] * (xa * st.H2[j][:, None] - st.XH2[j]),
            -ra[:, None] * (xa * st.H[j][:, None] - st.XH[j]),
        )
        resid[at] += contrib
    return resid


def _schoenfeld(t, d, w, X, st: _EventTimeStats, strata_label) -> pd.DataFrame:
    dmask = d == 1
    j = np.searchsorted(st.times, t[dmask])
    res = X[dmask] - st.mean[j]
    out = pd.DataFrame(res, columns=[f"x{i}" for i in range(X.shape[1])])
    out.insert(0, "time", t[dmask])
    out.insert(1, "weight", w[dmask])
    out.insert(2, "stratum", strata_label)
    return out


def cox_ph(time, event, X, weights=None, strata=None, cluster=None, names: Optional[Sequence[str]] = None,
           ties: str = "efron", robust: bool = True, conf_level: float = 0.95, max_iter: int = 30,
           eps: float = 1e-9) -> CoxResult:
    t = np.asarray(time, float)
    d = np.asarray(event, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    if strata is None:
        s_codes = np.zeros(n, dtype=int)
    else:
        s_codes = pd.factorize(pd.Series(strata).astype(str))[0]
    names = list(names) if names is not None else [f"x{i}" for i in range(p)]
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'")
    # centring (does not change estimates, improves numerical stability)
    Xc = X - np.average(X, axis=0, weights=w)
    groups = [np.where(s_codes == g)[0] for g in np.unique(s_codes)]

    def evaluate(beta):
        eta = Xc @ beta
        ll, U, I = 0.0, np.zeros(p), np.zeros((p, p))
        sts = []
        for g in groups:
            st, lg, sc = _stratum_stats(t[g], d[g], w[g], Xc[g], eta[g], ties)
            ll += lg
            U += sc
            I += st.info.sum(axis=0)
            sts.append(st)
        return ll, U, I, sts

    beta = np.zeros(p)
    ll0, U, I, sts = evaluate(beta)
    ll = ll0
    converged = False
    it = 0
    warn: list[str] = []
    for it in range(1, max_iter + 1):
        try:
            step = np.linalg.solve(I, U)
        except np.linalg.LinAlgError:
            warn.append(tr("Singular information matrix; the model may be over-parameterised or show separation.",
                              "Matriz de información singular; el modelo puede estar sobreparametrizado o presentar separación."))
            break
        new = beta + step
        ll_new, U_new, I_new, sts_new = evaluate(new)
        halvings = 0
        while (not np.isfinite(ll_new) or ll_new < ll - 1e-12) and halvings < 20:
            step /= 2
            new = beta + step
            ll_new, U_new, I_new, sts_new = evaluate(new)
            halvings += 1
        done = abs(ll_new - ll) / (abs(ll_new) + 1e-12) < eps if np.isfinite(ll_new) else False
        beta, ll, U, I, sts = new, ll_new, U_new, I_new, sts_new
        if done:
            converged = True
            break
    if not converged:
        warn.append(tr("The Cox model did not converge; estimates may be unreliable (possible monotone likelihood).",
                          "El modelo de Cox no convergió; las estimaciones pueden no ser fiables (posible verosimilitud monótona)."))
    if np.any(np.abs(beta) > 15):
        warn.append(tr("Very large coefficient: possible monotone likelihood (no events in one group).",
                          "Coeficiente muy grande: posible verosimilitud monótona (sin eventos en un grupo)."))
    try:
        V = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        V = np.full((p, p), np.nan)
    eta = Xc @ beta
    resid = np.zeros((n, p))
    sch_frames = []
    for g, st in zip(groups, sts):
        resid[g] = _score_residuals(t[g], d[g], Xc[g], eta[g], st)
        sch_frames.append(_schoenfeld(t[g], d[g], w[g], Xc[g], st, int(s_codes[g[0]])))
    V_rob = None
    if robust:
        dfb = (resid * w[:, None]) @ V
        if cluster is not None:
            cl = pd.factorize(pd.Series(cluster).astype(str))[0]
            agg = np.zeros((cl.max() + 1, p))
            np.add.at(agg, cl, dfb)
            dfb = agg
        V_rob = dfb.T @ dfb
    sch = pd.concat(sch_frames, ignore_index=True)
    sch.columns = ["time", "weight", "stratum"] + names
    return CoxResult(
        names=names, coef=beta, var_model=V, var_robust=V_rob, loglik_null=ll0, loglik=ll, n=n,
        n_events=int(d.sum()), weighted_n=float(w.sum()), weighted_events=float((w * d).sum()), ties=ties,
        iterations=it, converged=converged, conf_level=conf_level, robust=robust, score_residuals=resid,
        schoenfeld=sch, stratified=strata is not None, warnings=warn,
        internals={"sts": sts, "groups": groups, "w": w, "t": t, "d": d, "strata": s_codes},
    )


fit_cox = cox_ph
