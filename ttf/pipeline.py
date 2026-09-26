"""Orchestration of the analysis layers.

``run_core`` chains the independent layers:

    data (read-only) -> design.build_cohort -> adjustment.adjust -> outcome analysis

``run_analysis`` adds validation, the optional bootstrap, the sensitivity
analyses, the center analysis and the metadata required for reproducibility.
"""

from __future__ import annotations

import datetime as _dt
import platform
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ttf.adjustment.adjust import AdjustmentResult, adjust
from ttf.audit import CRITICAL, AnalysisBlockedError, Issue, ProcessingLog
from ttf.config import StudyConfig
from ttf.design.cohort import CENTER, EVENT, TIME, TREAT, Cohort, build_cohort
from ttf.design.population import FlowStep
from ttf.outcome.analysis import PointOutcomeAnalysis, SurvivalAnalysis, analyze_point_outcome, analyze_survival
from ttf.outcome.bootstrap import BootstrapResult, bootstrap
from ttf.validation import ValidationReport, cohort_checks, make_report
from ttf.version import RELEASE_NAME, VERSION_LABEL, __version__


@dataclass
class CoreResult:
    cohort: Cohort
    adjustment: Optional[AdjustmentResult]
    survival: Optional[SurvivalAnalysis]
    point: Optional[PointOutcomeAnalysis]
    issues: list[Issue]
    evaluated: list[str]

    @property
    def flow(self) -> list[FlowStep]:
        return list(self.cohort.flow) + (list(self.adjustment.flow) if self.adjustment else [])

    @property
    def blocked(self) -> bool:
        return any(i.severity == CRITICAL for i in self.issues)


def run_core(df: pd.DataFrame, config: StudyConfig, stop_at: str = "outcome") -> CoreResult:
    """Run design, adjustment and outcome analysis. Stops early when a stage has critical problems."""
    cohort = build_cohort(df, config)
    issues = list(cohort.issues) + cohort_checks(cohort, config)
    evaluated = ["design"]
    design_blocked = any(i.severity == CRITICAL for i in issues)
    adj = surv = point = None
    if stop_at == "design" or design_blocked or cohort.n == 0:
        return CoreResult(cohort, None, None, None, issues, evaluated)
    adj = adjust(cohort.data, config)
    issues.extend(adj.issues)
    evaluated.append("adjustment")
    if stop_at == "adjustment" or any(i.severity == CRITICAL for i in adj.issues):
        return CoreResult(cohort, adj, None, None, issues, evaluated)
    if config.outcome.type == "time_to_event":
        surv = analyze_survival(adj.data, config)
        issues.extend(surv.issues)
    else:
        point = analyze_point_outcome(adj.data, config)
        issues.extend(point.issues)
    evaluated.append("outcome")
    return CoreResult(cohort, adj, surv, point, issues, evaluated)


def validate(df: pd.DataFrame, config: StudyConfig) -> tuple[ValidationReport, CoreResult]:
    core = run_core(df, config)
    return make_report(core.issues, core.evaluated, config), core


@dataclass
class AnalysisResult:
    config: StudyConfig
    metadata: dict
    core: CoreResult
    validation: ValidationReport
    bootstrap: Optional[BootstrapResult] = None
    sensitivity: Optional[pd.DataFrame] = None
    sensitivity_issues: list[Issue] = field(default_factory=list)
    centers: Optional[pd.DataFrame] = None
    center_curves: Optional[object] = None
    center_effects: Optional[object] = None
    multiverse: Optional[object] = None

    @property
    def cohort(self) -> Cohort:
        return self.core.cohort

    @property
    def adjustment(self) -> Optional[AdjustmentResult]:
        return self.core.adjustment

    @property
    def survival(self) -> Optional[SurvivalAnalysis]:
        return self.core.survival

    @property
    def point(self) -> Optional[PointOutcomeAnalysis]:
        return self.core.point

    @property
    def log(self) -> ProcessingLog:
        log = ProcessingLog()
        log.extend(self.core.cohort.log)
        if self.core.adjustment:
            log.extend(self.core.adjustment.log)
        return log

    def dashboard(self) -> dict:
        return dashboard(self)

    def to_dict(self) -> dict:
        return results_to_dict(self)


def software_versions() -> dict:
    import scipy
    import statsmodels

    return {"ttf": __version__, "ttf_release": RELEASE_NAME, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "statsmodels": statsmodels.__version__}


def run_analysis(df: pd.DataFrame, config: StudyConfig, run_bootstrap: Optional[bool] = None,
                 run_sensitivity: bool = True, raise_on_critical: bool = True,
                 progress: Optional[Callable[[str, float], None]] = None,
                 multiverse_result: Optional[object] = None) -> AnalysisResult:
    """Run the complete analysis. ``multiverse_result`` reuses a multiverse already computed with this configuration."""
    started = _dt.datetime.now()
    report, core = validate(df, config)
    if report.blocked and raise_on_critical:
        raise AnalysisBlockedError(report.issues)
    meta = {
        "app": "Target Trial Facilitator (TTF)",
        "app_version": __version__,
        "app_release": RELEASE_NAME,
        "app_version_label": VERSION_LABEL,
        "analysis_datetime": started.isoformat(timespec="seconds"),
        "data_file": config.data.filename,
        "data_sha256": config.data.sha256,
        "n_rows_source": int(len(df)),
        "software": software_versions(),
    }
    result = AnalysisResult(config, meta, core, report)
    if report.blocked:
        return result
    if run_bootstrap is None:
        run_bootstrap = config.survival.variance == "bootstrap"
    if run_bootstrap and core.adjustment is not None:
        codings = core.adjustment.ps_model.codings if core.adjustment.ps_model else None
        taus = [r.tau for r in core.survival.rmst] if core.survival else []
        cb = (lambda f: progress("bootstrap", f)) if progress else None
        result.bootstrap = bootstrap(core.cohort.data, config, codings, taus, progress=cb)
    if config.center.variable and CENTER in core.cohort.data:
        result.centers = center_table(core, config)
        if config.outcome.type == "time_to_event" and core.adjustment is not None:
            from ttf.outcome.centers import center_curves, center_effects

            result.center_curves = center_curves(core.adjustment.data, config)
            result.center_effects = center_effects(core.adjustment.data, config)
            if result.center_effects is not None:
                result.sensitivity_issues.extend(result.center_effects.issues)
    if config.multiverse.enabled and config.outcome.type == "time_to_event":
        from ttf.multiverse import run_multiverse

        if multiverse_result is not None:
            result.multiverse = multiverse_result
        else:
            cb = (lambda f: progress("multiverse", f)) if progress else None
            result.multiverse = run_multiverse(df, config, progress=cb)
    if run_sensitivity and config.sensitivity.analyses:
        from ttf.sensitivity import run_sensitivity_analyses

        cb = (lambda f: progress("sensitivity", f)) if progress else None
        result.sensitivity, result.sensitivity_issues = run_sensitivity_analyses(df, config, core, progress=cb)
    meta["duration_seconds"] = round((_dt.datetime.now() - started).total_seconds(), 2)
    return result


def center_table(core: CoreResult, config: StudyConfig) -> pd.DataFrame:
    df = core.adjustment.data if core.adjustment is not None else core.cohort.data
    rows = []
    for center, g in df.groupby(CENTER):
        a = g[TREAT]
        row = {"center": center, "n": int(len(g)), "n_treated": int((a == 1).sum()), "n_comparator": int((a == 0).sum()),
               "pct_treated": 100 * float((a == 1).mean())}
        if EVENT in g:
            row.update({"events": int(g[EVENT].sum()), "events_treated": int(g.loc[a == 1, EVENT].sum()),
                        "events_comparator": int(g.loc[a == 0, EVENT].sum()),
                        "median_followup": float(g[TIME].median())})
        flags = []
        if len(g) < config.center.min_participants:
            flags.append("few participants")
        if EVENT in g and g[EVENT].sum() < config.center.min_events:
            flags.append("few events")
        if a.nunique() < 2:
            flags.append("single strategy")
        row["flags"] = ", ".join(flags)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------


def dashboard(res: AnalysisResult) -> dict:
    core = res.core
    c = core.cohort
    adj = core.adjustment
    d: dict = {"cohort": {}, "follow_up": {}, "balance": {}, "survival": {}, "diagnostics": {}}
    data = adj.data if adj is not None else c.data
    a = data[TREAT] if TREAT in data else pd.Series(dtype=float)
    d["cohort"] = {"n_source": c.n_initial, "n_total": int(len(data)), "n_treated": int((a == 1).sum()),
                   "n_comparator": int((a == 0).sum())}
    s = core.survival
    if s is not None:
        fo = s.followup["Overall"]
        d["follow_up"] = {"median": fo["median_observed"], "q1": fo["q1_observed"], "q3": fo["q3_observed"],
                          "reverse_km_median": fo["reverse_km_median"], "events": fo["events"], "censored": fo["censored"],
                          "unit": res.config.outcome.time_unit}
        hr = s.hr()
        rm = s.primary_rmst(res.config.horizon.primary_tau)
        med = s.events.set_index("strategy")
        col = "median_survival_weighted" if s.weighted else "median_survival"
        d["survival"] = {
            "median_treated": float(med.iloc[0][col]), "median_comparator": float(med.iloc[1][col]),
            "hr": hr["HR"] if hr else None, "hr_lower": hr["lower"] if hr else None, "hr_upper": hr["upper"] if hr else None,
            "hr_p": hr["p_value"] if hr else None,
            "rmst_tau": rm.tau if rm else None, "rmst_difference": rm.difference if rm else None,
            "rmst_lower": rm.lower if rm else None, "rmst_upper": rm.upper if rm else None,
        }
        if res.bootstrap is not None:
            b = res.bootstrap.ci("log_hr")
            if b:
                d["survival"]["hr_boot_lower"], d["survival"]["hr_boot_upper"] = b["exp_lower"], b["exp_upper"]
        d["diagnostics"]["ph_global_p"] = s.ph.global_p if s.ph else None
    if adj is not None and adj.balance_summary:
        d["balance"] = {"max_smd_before": adj.balance_summary["max_smd_before"],
                        "max_smd_after": adj.balance_summary["max_smd_after"],
                        "ess_treated": adj.positivity.get("ess_treated"), "ess_comparator": adj.positivity.get("ess_comparator")}
        d["diagnostics"].update({"n_outside_common_support": adj.positivity.get("n_outside_common_support"),
                                 "max_weight": adj.positivity.get("max_weight"),
                                 "common_support": (adj.positivity.get("common_support_lower"), adj.positivity.get("common_support_upper"))})
    d["validation"] = res.validation.counts()
    return d


def _df(x):
    return None if x is None else x.replace({np.nan: None}).to_dict(orient="records")


def results_to_dict(res: AnalysisResult) -> dict:
    from ttf.config import _to_jsonable

    core = res.core
    out = {"metadata": res.metadata, "config": res.config.to_dict(), "dashboard": dashboard(res),
           "flow": [f.to_dict() for f in core.flow], "validation": {
               "issues": [i.to_dict() for i in res.validation.issues],
               "checklist": _df(res.validation.checklist)},
           "processing_log": res.log.to_records()}
    adj = core.adjustment
    if adj is not None:
        out["propensity_score"] = adj.ps_model.to_dict() if adj.ps_model else None
        out["weights"] = {"summary": _df(adj.weights_summary), "truncation": adj.truncation.to_dict() if adj.truncation else None,
                          "method": adj.method, "estimand": adj.estimand}
        out["positivity"] = adj.positivity
        out["ps_summary"] = _df(adj.ps_summary)
        out["balance"] = {"table": _df(adj.balance), "summary": adj.balance_summary}
    s = core.survival
    if s is not None:
        out["survival"] = {
            "cox": s.cox.summary().to_dict(orient="records") if s.cox else None,
            "cox_unweighted": s.cox_unweighted.summary().to_dict(orient="records") if s.cox_unweighted else None,
            "cox_info": {"n": s.cox.n, "events": s.cox.n_events, "ties": s.cox.ties, "converged": s.cox.converged} if s.cox else None,
            "ph_test": s.ph.to_dict() if s.ph else None,
            "rmst": [r.to_dict() for r in s.rmst],
            "rmst_unweighted": [r.to_dict() for r in s.rmst_unweighted],
            "survival_at": _df(s.survival_at),
            "events": _df(s.events),
            "follow_up": s.followup,
        }
    if core.point is not None:
        out["point_outcome"] = {"kind": core.point.kind, "weighted": core.point.weighted.to_dict(),
                                "unweighted": core.point.unweighted.to_dict()}
    if res.bootstrap is not None:
        out["bootstrap"] = res.bootstrap.to_dict()
    if res.sensitivity is not None:
        out["sensitivity"] = _df(res.sensitivity)
    if res.centers is not None:
        out["centers"] = _df(res.centers)
    if res.center_effects is not None:
        out["center_effects"] = res.center_effects.to_dict()
    if res.multiverse is not None:
        out["multiverse"] = res.multiverse.to_dict()
    return _to_jsonable(out)
