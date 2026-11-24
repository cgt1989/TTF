"""Proportional hazards diagnostics.

The test is the score test of Grambsch and Therneau (Biometrika 1994) for a
time-varying coefficient beta(t) = beta + theta * g(t), evaluated at the fitted
Cox model. This is the formulation used by ``survival::cox.zph`` since version
3.0. With case weights the weighted residuals and information are used, which
treats the weights as fixed; the result is therefore approximate with inverse
probability weights and should be read together with the graphical diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ttf.i18n import tr
from ttf.outcome.cox import CoxResult
from ttf.outcome.survival import kaplan_meier


@dataclass
class PHTest:
    table: pd.DataFrame            # per term and GLOBAL: chisq, df, p
    transform: str
    residuals: pd.DataFrame        # scaled Schoenfeld residuals with g(t)
    global_p: float
    note: str = ""

    def to_dict(self) -> dict:
        return {"transform": self.transform, "global_p": self.global_p,
                "table": self.table.to_dict(orient="records"), "note": self.note}


def _transform_times(fit: CoxResult, transform: str) -> tuple[np.ndarray, np.ndarray]:
    """g(t) for each event time of each stratum (list aligned with ``internals['sts']``)."""
    t_all, d_all = fit.internals["t"], fit.internals["d"]
    out = []
    ev_times = np.concatenate([st.times for st in fit.internals["sts"]]) if fit.internals["sts"] else np.array([])
    if transform == "km":
        km = kaplan_meier(t_all, d_all)
        for st in fit.internals["sts"]:
            # left-continuous KM: S(t-)
            k = np.searchsorted(km.time, st.times, side="left") - 1
            s_left = np.where(k >= 0, km.surv[np.maximum(k, 0)], 1.0)
            out.append(1.0 - s_left)
    elif transform == "rank":
        # rank of each time among all observed times, ties averaged (as rank() in R)
        ranks = stats.rankdata(t_all)
        lookup = pd.Series(ranks).groupby(t_all).mean()
        for st in fit.internals["sts"]:
            out.append(lookup.reindex(st.times).to_numpy())
    elif transform == "identity":
        out = [st.times.astype(float) for st in fit.internals["sts"]]
    elif transform == "log":
        out = [np.log(st.times.astype(float)) for st in fit.internals["sts"]]
    else:
        raise ValueError(f"unknown transform {transform}")
    return out, ev_times


def ph_test(fit: CoxResult, transform: str = "km") -> PHTest:
    sts = fit.internals["sts"]
    p = len(fit.names)
    gs, _ = _transform_times(fit, transform)
    sch = fit.schoenfeld
    # score increments per event time from weighted Schoenfeld residuals
    Ibb = np.zeros((p, p))
    Ibt = np.zeros((p, p))
    Itt = np.zeros((p, p))
    Ut = np.zeros(p)
    rows = []
    for s_idx, (st, g) in enumerate(zip(sts, gs)):
        Ibb += st.info.sum(axis=0)
        Ibt += np.einsum("m,mij->ij", g, st.info)
        Itt += np.einsum("m,mij->ij", g ** 2, st.info)
        sub = sch[sch["stratum"] == s_idx]
        j = np.searchsorted(st.times, sub["time"].to_numpy())
        res = sub[fit.names].to_numpy()
        wts = sub["weight"].to_numpy()
        Ut += ((wts * g[j])[:, None] * res).sum(axis=0)
        rows.append(pd.DataFrame({"time": sub["time"].to_numpy(), "g": g[j], "weight": wts}))
    # Full information for (beta, theta); the score for beta is zero at the MLE.
    imat = np.block([[Ibb, Ibt], [Ibt.T, Itt]])
    u = np.concatenate([np.zeros(p), Ut])
    out = []
    for i in range(p):
        idx = list(range(p)) + [p + i]
        sub_i = imat[np.ix_(idx, idx)]
        chisq = float(u[idx] @ np.linalg.solve(sub_i, u[idx]))
        out.append({"term": fit.names[i], "chisq": chisq, "df": 1, "p_value": float(stats.chi2.sf(chisq, 1))})
    chisq = float(u @ np.linalg.solve(imat, u))
    out.append({"term": "GLOBAL", "chisq": chisq, "df": p, "p_value": float(stats.chi2.sf(chisq, p))})
    table = pd.DataFrame(out)
    # scaled Schoenfeld residuals: beta + n_events * V * s
    V = fit.var_model
    n_ev = len(sch)
    scaled = fit.coef[None, :] + n_ev * (sch[fit.names].to_numpy() @ V)
    info = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["time", "g", "weight"])
    resid = pd.DataFrame(scaled, columns=fit.names)
    resid.insert(0, "time", info["time"].to_numpy())
    resid.insert(1, "g", info["g"].to_numpy())
    resid.insert(2, "weight", info["weight"].to_numpy())
    note = (tr("Weights treated as fixed; with inverse probability weights the test is approximate.",
               "Pesos tratados como fijos; con pesos de probabilidad inversa la prueba es aproximada.")
            if not np.allclose(fit.internals["w"], 1.0) else "")
    return PHTest(table, transform, resid, float(table.iloc[-1]["p_value"]), note)
