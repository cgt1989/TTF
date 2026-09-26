"""Outcome analysis layer.

Receives the weighted analytic sample produced by the adjustment layer and the
configuration, and returns structured estimates. No data processing or design
decisions are taken here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue
from ttf.config import StudyConfig
from ttf.design.cohort import CENTER, EVENT, TIME, TREAT, Y
from ttf.adjustment.adjust import W
from ttf.outcome.cox import CoxResult, fit_cox
from ttf.outcome.effects import binary_effect, continuous_effect
from ttf.outcome.ph import PHTest, ph_test
from ttf.outcome.survival import KMResult, RMSTDifference, kaplan_meier, reverse_km_median_followup, rmst_difference


@dataclass
class SurvivalAnalysis:
    km: dict[str, KMResult]
    km_weighted: Optional[dict[str, KMResult]]
    cox: Optional[CoxResult]
    cox_unweighted: Optional[CoxResult]
    ph: Optional[PHTest]
    rmst: list[RMSTDifference]
    rmst_unweighted: list[RMSTDifference]
    survival_at: pd.DataFrame
    followup: dict
    events: pd.DataFrame
    weighted: bool
    issues: list[Issue] = field(default_factory=list)

    def hr(self) -> Optional[dict]:
        return self.cox.hr("treatment") if self.cox is not None else None

    def primary_rmst(self, tau: Optional[float] = None) -> Optional[RMSTDifference]:
        if not self.rmst:
            return None
        if tau is None:
            return self.rmst[0]
        for r in self.rmst:
            if abs(r.tau - tau) < 1e-9:
                return r
        return self.rmst[0]


@dataclass
class PointOutcomeAnalysis:
    kind: str
    weighted: object
    unweighted: object
    issues: list[Issue] = field(default_factory=list)


def _arm_labels(config: StudyConfig) -> tuple[str, str]:
    t = config.treatment
    return (t.treated_label or str(t.treated_level)), (t.comparator_label or str(t.comparator_level))


def analyze_survival(df: pd.DataFrame, config: StudyConfig) -> SurvivalAnalysis:
    sc = config.survival
    issues: list[Issue] = []
    lt, lc = _arm_labels(config)
    time = df[TIME].to_numpy(float)
    event = df[EVENT].to_numpy(float)
    a = df[TREAT].to_numpy(float)
    w = df[W].to_numpy(float) if W in df else np.ones_like(time)
    weighted = config.weighting.method != "none"
    arms = {lt: a == 1, lc: a == 0}
    cl, ct = sc.confidence_level, sc.km_conf_type
    km = {k: kaplan_meier(time[m], event[m], conf_level=cl, conf_type=ct) for k, m in arms.items()}
    km_w = {k: kaplan_meier(time[m], event[m], w[m], conf_level=cl, conf_type=ct) for k, m in arms.items()} if weighted else None
    ev_t, ev_c = int(event[a == 1].sum()), int(event[a == 0].sum())
    th = config.thresholds
    if ev_t + ev_c == 0:
        issues.append(Issue(CRITICAL, "SURV_NO_EVENTS", "survival", "There are no events; survival effects cannot be estimated."))
    elif min(ev_t, ev_c) == 0:
        issues.append(Issue(CRITICAL, "SURV_NO_EVENTS_GROUP", "survival",
                            f"One strategy has no events (treatment {ev_t}, comparator {ev_c}); the hazard ratio is not estimable."))
    else:
        if ev_t + ev_c < th.min_events_total:
            issues.append(Issue(WARNING, "SURV_FEW_EVENTS", "survival", f"Only {ev_t + ev_c} events in total; estimates are imprecise."))
        if min(ev_t, ev_c) < th.min_events_per_group:
            issues.append(Issue(WARNING, "SURV_FEW_EVENTS_GROUP", "survival",
                                f"Few events in one strategy (treatment {ev_t}, comparator {ev_c})."))
    if (1 - event).sum() == 0:
        issues.append(Issue(INFORMATION, "SURV_NO_CENSORING", "survival", "No participant was censored."))
    cox = cox_u = ph = None
    strata = None
    if sc.stratify_by_center:
        if CENTER in df:
            strata = df[CENTER].to_numpy()
        else:
            issues.append(Issue(WARNING, "SURV_NO_CENTER", "survival", "Stratification by center requested but no center variable is defined."))
    cluster = None
    if sc.cluster_by_center:
        if CENTER in df:
            cluster = df[CENTER].to_numpy()
            n_cl = int(pd.Series(cluster).nunique())
            if n_cl < 30:
                issues.append(Issue(WARNING, "CENTER_CLUSTER_FEW", "survival",
                                    f"Cluster-robust variance with only {n_cl} centers.",
                                    detail="With few clusters the sandwich estimator tends to underestimate the variance.",
                                    recommendation="Interpret clustered confidence intervals with caution and compare them with "
                                                   "the subject-level robust variance and with the Cox model stratified by center."))
        else:
            issues.append(Issue(WARNING, "SURV_NO_CENTER", "survival",
                                "Clustering by center requested but no center variable is defined."))
    if min(ev_t, ev_c) > 0:
        cox = fit_cox(time, event, a, weights=w if weighted else None, strata=strata, cluster=cluster, names=["treatment"],
                      ties=sc.ties, robust=True, conf_level=cl)
        cox_u = fit_cox(time, event, a, strata=strata, cluster=cluster, names=["treatment"], ties=sc.ties, robust=True,
                        conf_level=cl)
        for msg in cox.warnings:
            issues.append(Issue(WARNING, "COX_WARNING", "survival", msg))
        try:
            ph = ph_test(cox, sc.ph_transform)
            if ph.global_p < th.ph_alpha:
                issues.append(Issue(WARNING, "PH_VIOLATION", "survival",
                                    f"Evidence against proportional hazards (Grambsch-Therneau test p = {ph.global_p:.3g}).",
                                    detail="The hazard ratio then summarises a time-varying effect with weights that depend on the censoring pattern.",
                                    recommendation="Interpret the hazard ratio with caution and give priority to survival curves and RMST differences."))
        except Exception as exc:  # pragma: no cover
            issues.append(Issue(WARNING, "PH_TEST_FAILED", "survival", f"Proportional hazards test could not be computed: {exc}"))
    # RMST
    rm, rm_u = [], []
    max_t, max_c = float(time[a == 1].max()), float(time[a == 0].max())
    for tau in config.horizon.rmst_tau:
        if tau is None or tau <= 0:
            continue
        if tau > min(max_t, max_c):
            issues.append(Issue(CRITICAL if tau == config.horizon.primary_tau else WARNING, "RMST_TAU_TOO_LARGE", "survival",
                                f"τ = {tau:g} exceeds the maximum follow-up of one strategy (treatment {max_t:.1f}, comparator {max_c:.1f}); "
                                "the RMST is not identifiable beyond the last observation.",
                                recommendation=f"Choose τ ≤ {min(max_t, max_c):.1f} {config.outcome.time_unit}."))
            continue
        rm.append(rmst_difference(time, event, a, tau, w if weighted else None, cl, cluster))
        rm_u.append(rmst_difference(time, event, a, tau, None, cl, cluster))
    # Survival probabilities at time points
    rows = []
    points = config.horizon.time_points or _default_points(time, config)
    curves = km_w if weighted else km
    for tp in points:
        for arm, k in curves.items():
            r = k.at(tp)
            r_u = km[arm].at(tp)
            rows.append({"time": tp, "strategy": arm, "survival": r["surv"], "lower": r["lower"], "upper": r["upper"],
                         "n_at_risk": r_u["n_risk"], "n_at_risk_weighted": r["n_risk_weighted"], "cumulative_events": r_u["cum_events"]})
    surv_at = pd.DataFrame(rows)
    # Follow-up
    fu = {}
    for arm, m in (("Overall", np.ones_like(a, bool)), (lt, a == 1), (lc, a == 0)):
        tt = time[m]
        fu[arm] = {
            "median_observed": float(np.median(tt)),
            "q1_observed": float(np.percentile(tt, 25)),
            "q3_observed": float(np.percentile(tt, 75)),
            "reverse_km_median": reverse_km_median_followup(tt, event[m])["median"],
            "person_time": float(tt.sum()),
            "events": int(event[m].sum()),
            "censored": int((1 - event[m]).sum()),
            "n": int(m.sum()),
        }
    ev_rows = []
    for arm in (lt, lc):
        f = fu[arm]
        ev_rows.append({"strategy": arm, "n": f["n"], "events": f["events"], "censored": f["censored"],
                        "person_time": f["person_time"],
                        "rate_per_100": 100 * f["events"] / f["person_time"] if f["person_time"] > 0 else np.nan,
                        "median_survival": km[arm].median, "median_lower": km[arm].median_lower, "median_upper": km[arm].median_upper,
                        "median_survival_weighted": km_w[arm].median if km_w else np.nan,
                        "median_weighted_lower": km_w[arm].median_lower if km_w else np.nan,
                        "median_weighted_upper": km_w[arm].median_upper if km_w else np.nan})
    return SurvivalAnalysis(km, km_w, cox, cox_u, ph, rm, rm_u, surv_at, fu, pd.DataFrame(ev_rows), weighted, issues)


def _default_points(time: np.ndarray, config: StudyConfig) -> list[float]:
    unit = config.outcome.time_unit
    step = {"days": 180.0, "weeks": 26.0, "months": 6.0, "years": 1.0}[unit]
    mx = float(np.max(time))
    pts = list(np.arange(step, mx + 1e-9, step))
    if len(pts) > 12:
        step = step * np.ceil(len(pts) / 12)
        pts = list(np.arange(step, mx + 1e-9, step))
    return [float(p) for p in pts]


def analyze_point_outcome(df: pd.DataFrame, config: StudyConfig) -> PointOutcomeAnalysis:
    y = df[Y].to_numpy(float)
    a = df[TREAT].to_numpy(float)
    w = df[W].to_numpy(float) if W in df else None
    cl = config.survival.confidence_level
    weighted = config.weighting.method != "none"
    if config.outcome.type == "binary":
        issues = []
        if y[a == 1].sum() == 0 or y[a == 0].sum() == 0:
            issues.append(Issue(WARNING, "BIN_NO_EVENTS_GROUP", "survival", "One strategy has no outcome events; ratio measures are not estimable."))
        return PointOutcomeAnalysis("binary", binary_effect(y, a, w if weighted else None, cl), binary_effect(y, a, None, cl), issues)
    return PointOutcomeAnalysis("continuous", continuous_effect(y, a, w if weighted else None, cl), continuous_effect(y, a, None, cl))
