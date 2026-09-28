"""Center-level analyses of multicenter data.

* Kaplan-Meier and Nelson-Aalen cumulative hazard curves by center and strategy, unweighted and
  weighted. The weights come from the single propensity score model of the primary analysis
  (which may include the center as a covariate); they are not re-estimated within each center.
* Center-specific hazard ratios from weighted Cox models fitted within each center, with a
  forest plot, Cochran's Q and I^2 (Higgins and Thompson, Stat Med 2002), and a Wald test of the
  treatment by center interaction in a Cox model stratified by center.

All center-specific results are exploratory: centers are usually small, the tests have low power
and several comparisons are made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from ttf.audit import INFORMATION, WARNING, Issue
from ttf.i18n import tr
from ttf.config import StudyConfig
from ttf.design.cohort import CENTER, EVENT, TIME, TREAT
from ttf.adjustment.adjust import W
from ttf.outcome.cox import fit_cox
from ttf.outcome.survival import KMResult, NelsonAalenResult, kaplan_meier, nelson_aalen


def _labels(config: StudyConfig) -> tuple[str, str]:
    t = config.treatment
    return (t.treated_label or str(t.treated_level)), (t.comparator_label or str(t.comparator_level))


@dataclass
class CenterCurves:
    centers: list[str]
    km: dict[str, dict[str, KMResult]]
    km_weighted: Optional[dict[str, dict[str, KMResult]]]
    na: dict[str, dict[str, NelsonAalenResult]]
    na_weighted: Optional[dict[str, dict[str, NelsonAalenResult]]]
    counts: pd.DataFrame


def center_curves(df: pd.DataFrame, config: StudyConfig) -> Optional[CenterCurves]:
    if CENTER not in df or TIME not in df:
        return None
    return group_curves(df, config, df[CENTER].astype(str))


def group_curves(df: pd.DataFrame, config: StudyConfig, groups: pd.Series, order: Optional[list] = None) -> Optional[CenterCurves]:
    """Kaplan-Meier and Nelson-Aalen curves by strategy within each level of ``groups`` (centers or subgroups).

    Weighted curves use the weights of the primary analysis and only participants with positive weight.
    """
    if TIME not in df:
        return None
    lt, lc = _labels(config)
    weighted = config.weighting.method != "none" and W in df
    cl = config.survival.confidence_level
    km, kmw, na, naw, rows = {}, {}, {}, {}, []
    g_all = groups.reindex(df.index)
    levels = order or sorted(g_all.dropna().astype(str).unique().tolist())
    for c in levels:
        g = df[g_all.astype(str) == c]
        km[c], kmw[c], na[c], naw[c] = {}, {}, {}, {}
        for arm, v in ((lt, 1.0), (lc, 0.0)):
            s = g[g[TREAT] == v]
            rows.append({"center": c, "strategy": arm, "n": int(len(s)), "events": int(s[EVENT].sum()) if len(s) else 0})
            if len(s) == 0:
                continue
            t, e = s[TIME].to_numpy(float), s[EVENT].to_numpy(float)
            km[c][arm] = kaplan_meier(t, e, conf_level=cl, conf_type=config.survival.km_conf_type)
            na[c][arm] = nelson_aalen(t, e, conf_level=cl)
            if weighted:
                w = s[W].to_numpy(float)
                keep = w > 0
                if keep.any():
                    kmw[c][arm] = kaplan_meier(t[keep], e[keep], w[keep], conf_level=cl, conf_type=config.survival.km_conf_type)
                    naw[c][arm] = nelson_aalen(t[keep], e[keep], w[keep], conf_level=cl)
    return CenterCurves(levels, km, kmw if weighted else None, na, naw if weighted else None, pd.DataFrame(rows))


def subgroup_labels(s: pd.Series, cutpoints: Optional[list] = None, n_groups: int = 3) -> tuple[pd.Series, list[str]]:
    """Group labels of a variable: its categories, or intervals for numeric variables with many values.

    Numeric variables with more than 6 distinct values are cut at ``cutpoints`` (left-closed intervals) or, if none
    are given, at quantiles into ``n_groups`` groups of similar size.
    """
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() == s.notna().sum() and num.nunique() > 6:
        if cutpoints:
            edges = [-np.inf] + sorted(float(c) for c in cutpoints) + [np.inf]
        else:
            q = np.unique(np.nanquantile(num, np.linspace(0, 1, max(int(n_groups), 2) + 1)[1:-1]))
            edges = [-np.inf] + list(q) + [np.inf]
        labels = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            if np.isinf(lo):
                labels.append(f"< {hi:g}")
            elif np.isinf(hi):
                labels.append(f"≥ {lo:g}")
            else:
                labels.append(f"[{lo:g}, {hi:g})")
        cat = pd.cut(num, edges, right=False, labels=labels)
        return cat.astype(object).where(cat.notna(), None), labels
    lab = s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))
    return lab, sorted(lab.dropna().unique().tolist())


def subgroup_curves(df: pd.DataFrame, config: StudyConfig, variable: str, cutpoints: Optional[list] = None,
                    n_groups: int = 3) -> Optional[CenterCurves]:
    if variable not in df:
        return None
    labels, order = subgroup_labels(df[variable], cutpoints, n_groups)
    return group_curves(df, config, labels, order)


@dataclass
class CenterEffects:
    table: pd.DataFrame
    stratified: Optional[dict]
    pooled_fixed: Optional[dict]
    heterogeneity: dict
    interaction: dict
    weighted: bool
    clustered_note: str = ""
    issues: list[Issue] = field(default_factory=list)

    @property
    def n_estimable(self) -> int:
        return int(self.table["estimable"].sum()) if len(self.table) else 0

    def to_dict(self) -> dict:
        return {"table": self.table.replace({np.nan: None}).to_dict(orient="records"), "stratified": self.stratified,
                "pooled_fixed": self.pooled_fixed, "heterogeneity": self.heterogeneity, "interaction": self.interaction,
                "weighted": self.weighted}


def _hr_dict(coef: float, se: float, z: float) -> dict:
    return {"HR": float(np.exp(coef)), "lower": float(np.exp(coef - z * se)), "upper": float(np.exp(coef + z * se)),
            "log_hr": float(coef), "se": float(se), "p_value": float(2 * stats.norm.sf(abs(coef / se))) if se > 0 else np.nan}


def center_effects(df: pd.DataFrame, config: StudyConfig) -> Optional[CenterEffects]:
    if CENTER not in df or TIME not in df:
        return None
    sc = config.survival
    weighted = config.weighting.method != "none" and W in df
    z = stats.norm.ppf(0.5 + sc.confidence_level / 2)
    min_ev = config.center.min_events
    rows = []
    issues: list[Issue] = []
    for c in sorted(df[CENTER].astype(str).unique().tolist()):
        g = df[df[CENTER].astype(str) == c]
        a = g[TREAT].to_numpy(float)
        e = g[EVENT].to_numpy(float)
        n1, n0 = int((a == 1).sum()), int((a == 0).sum())
        e1, e0 = int(e[a == 1].sum()), int(e[a == 0].sum())
        row = {"center": c, "n": int(len(g)), "n_treated": n1, "n_comparator": n0, "events_treated": e1,
               "events_comparator": e0, "HR": np.nan, "lower": np.nan, "upper": np.nan, "log_hr": np.nan, "se": np.nan,
               "p_value": np.nan, "estimable": False, "note": ""}
        if n1 == 0 or n0 == 0:
            row["note"] = "single strategy"
        elif e1 == 0 or e0 == 0:
            row["note"] = "no events in one strategy"
        else:
            f = fit_cox(g[TIME].to_numpy(float), e, a, weights=g[W].to_numpy(float) if weighted else None,
                        names=["treatment"], ties=sc.ties, robust=True, conf_level=sc.confidence_level)
            if f.converged and np.isfinite(f.coef[0]) and abs(f.coef[0]) < 15:
                row.update(_hr_dict(float(f.coef[0]), float(f.se[0]), z))
                row["estimable"] = True
                if min(e1, e0) < min_ev:
                    row["note"] = f"fewer than {min_ev} events in one strategy"
            else:
                row["note"] = "model did not converge"
        rows.append(row)
    tab = pd.DataFrame(rows)
    est = tab[tab["estimable"]]
    # Cochran's Q and I^2 across center-specific log hazard ratios
    het = {"Q": np.nan, "df": 0, "p_value": np.nan, "I2": np.nan, "k": int(len(est))}
    pooled = None
    if len(est) >= 2:
        wts = 1 / est["se"].to_numpy() ** 2
        b = est["log_hr"].to_numpy()
        bbar = float(np.sum(wts * b) / np.sum(wts))
        q = float(np.sum(wts * (b - bbar) ** 2))
        dfq = len(est) - 1
        het = {"Q": q, "df": dfq, "p_value": float(stats.chi2.sf(q, dfq)), "I2": float(max(0.0, (q - dfq) / q) * 100) if q > 0 else 0.0,
               "k": int(len(est))}
        pooled = _hr_dict(bbar, float(np.sqrt(1 / np.sum(wts))), z)
    # Global Cox stratified by center and treatment x center interaction (centers with estimable HR)
    strat = None
    inter = {"chisq": np.nan, "df": 0, "p_value": np.nan}
    if len(est) >= 1:
        keep = df[CENTER].astype(str).isin(est["center"])
        d = df[keep]
        a = d[TREAT].to_numpy(float)
        cl = d[CENTER].astype(str).to_numpy()
        wv = d[W].to_numpy(float) if weighted else None
        f = fit_cox(d[TIME].to_numpy(float), d[EVENT].to_numpy(float), a, weights=wv, strata=cl, names=["treatment"],
                    ties=sc.ties, robust=True, cluster=cl if sc.cluster_by_center else None, conf_level=sc.confidence_level)
        strat = _hr_dict(float(f.coef[0]), float(f.se[0]), z)
        levels = sorted(est["center"].tolist())
        if len(levels) >= 2:
            X = np.column_stack([a] + [a * (cl == lv) for lv in levels[1:]])
            names = ["treatment"] + [f"treatment:center[{lv}]" for lv in levels[1:]]
            fi = fit_cox(d[TIME].to_numpy(float), d[EVENT].to_numpy(float), X, weights=wv, strata=cl, names=names,
                         ties=sc.ties, robust=True, conf_level=sc.confidence_level)
            bi = fi.coef[1:]
            Vi = fi.var[1:, 1:]
            try:
                chisq = float(bi @ np.linalg.solve(Vi, bi))
                inter = {"chisq": chisq, "df": len(bi), "p_value": float(stats.chi2.sf(chisq, len(bi)))}
            except np.linalg.LinAlgError:
                pass
    n_not = int((~tab["estimable"]).sum())
    if n_not:
        issues.append(Issue(INFORMATION, "CENTER_HR_NOT_ESTIMABLE", "survival",
                            tr(f"The hazard ratio could not be estimated in {n_not} centers "
                               f"({', '.join(tab.loc[~tab['estimable'], 'center'])}).",
                               f"El hazard ratio no pudo estimarse en {n_not} centros ({', '.join(tab.loc[~tab['estimable'], 'center'])})."),
                            recommendation=tr("These centers are excluded from the heterogeneity analysis.",
                                              "Estos centros se excluyen del análisis de heterogeneidad.")))
    if len(est) >= 2 and het["p_value"] < 0.05:
        issues.append(Issue(WARNING, "CENTER_HETEROGENEITY", "survival",
                            tr(f"Heterogeneity of the hazard ratio between centers (Q = {het['Q']:.2f}, df = {het['df']}, "
                               f"p = {het['p_value']:.3g}, I² = {het['I2']:.0f}%).",
                               f"Heterogeneidad del hazard ratio entre centros (Q = {het['Q']:.2f}, gl = {het['df']}, "
                               f"p = {het['p_value']:.3g}, I² = {het['I2']:.0f}%)."),
                            detail=tr("Exploratory analysis with low power; differences may reflect case mix, practice or chance.",
                                      "Análisis exploratorio con baja potencia; las diferencias pueden reflejar la casuística, la práctica o el azar."),
                            recommendation=tr("Examine center characteristics and consider whether a common effect is plausible.",
                                              "Examine las características de los centros y valore si es plausible un efecto común.")))
    note = tr("Center-specific models use the weights of the primary propensity score model.",
              "Los modelos por centro usan los pesos del modelo de propensity score principal.")
    return CenterEffects(tab, strat, pooled, het, inter, weighted, note, issues)
