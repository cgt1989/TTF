"""Sensitivity and subgroup analyses.

Each analysis is a transformation of the configuration that is re-run through
the same layers as the primary analysis. No analysis is labelled as 'best';
the table reports every estimate side by side.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from ttf.audit import INFORMATION, WARNING, Issue
from ttf.i18n import tr
from ttf.config import METHOD_ESTIMAND, Criterion, SensitivitySpec, StudyConfig

WEIGHTING_LABELS = {"iptw": "IPTW", "stabilized_iptw": "Stabilized IPTW", "overlap": "Overlap weighting",
                    "att": "ATT weighting", "matching": "PS matching", "none": "Unadjusted"}


def expand(spec: SensitivitySpec, config: StudyConfig, center_levels: Optional[list] = None) -> list[tuple[SensitivitySpec, StudyConfig]]:
    """Return one or more (spec, modified config) pairs for a sensitivity specification."""
    p = spec.params or {}
    out: list[tuple[SensitivitySpec, StudyConfig]] = []

    def new() -> StudyConfig:
        c = config.copy()
        c.sensitivity.analyses = []
        c.survival.variance = "robust"
        return c

    t = spec.type
    if t == "unadjusted":
        c = new()
        c.weighting.method = "none"
        c.weighting.truncation = "none"
        c.weighting.ps_trimming = "none"
        out.append((spec, c))
    elif t == "weighting_method":
        c = new()
        c.weighting.method = p.get("method", "iptw")
        c.weighting.estimand = p.get("estimand") or METHOD_ESTIMAND.get(c.weighting.method) or c.weighting.estimand
        out.append((spec, c))
    elif t == "truncation":
        c = new()
        c.weighting.truncation = p.get("truncation", "p1_99")
        c.weighting.truncation_lower = p.get("lower")
        c.weighting.truncation_upper = p.get("upper")
        out.append((spec, c))
    elif t == "ps_trimming":
        c = new()
        c.weighting.ps_trimming = p.get("ps_trimming", "symmetric")
        c.weighting.ps_trim_lower = p.get("lower", 0.1)
        c.weighting.ps_trim_upper = p.get("upper")
        out.append((spec, c))
    elif t == "ps_covariates":
        c = new()
        remove = set(p.get("remove", []))
        c.covariates.covariates = [cv for cv in c.covariates.covariates if cv.name not in remove]
        from ttf.config import CovariateSpec
        for add in p.get("add", []):
            c.covariates.covariates.append(CovariateSpec(**add) if isinstance(add, dict) else CovariateSpec(name=add))
        out.append((spec, c))
    elif t == "horizon":
        c = new()
        c.horizon.max_followup = p.get("max_followup")
        if c.horizon.max_followup:
            c.horizon.rmst_tau = [x for x in c.horizon.rmst_tau if x <= c.horizon.max_followup]
        out.append((spec, c))
    elif t == "subgroup":
        levels = p.get("levels")
        if levels is None:
            levels = [p.get("level")]
        for lv in levels:
            c = new()
            c.population.criteria.append(Criterion(p["variable"], "in" if isinstance(lv, list) else "==", lv, "inclusion",
                                                   f"Subgroup: {p['variable']} = {lv}"))
            # a covariate that is constant within the subgroup cannot enter the propensity score
            c.covariates.covariates = [cv for cv in c.covariates.covariates if cv.name != p["variable"]]
            s = SensitivitySpec(spec.label or f"Subgroup {p['variable']} = {lv}", t, {"variable": p["variable"], "level": lv}, True)
            if len(levels) > 1:
                s.label = f"{spec.label or 'Subgroup'}: {p['variable']} = {lv}"
            out.append((s, c))
    elif t == "exclude_level":
        c = new()
        c.population.criteria.append(Criterion(p["variable"], "==", p["level"], "exclusion", f"Exclude {p['variable']} = {p['level']}"))
        out.append((spec, c))
    elif t == "restrict_centers":
        c = new()
        c.population.criteria.append(Criterion(config.center.variable, "in", list(p.get("centers", [])), "inclusion",
                                               f"Restricted to centers {p.get('centers')}"))
        out.append((spec, c))
    elif t == "leave_one_center_out":
        for lv in center_levels or []:
            c = new()
            c.population.criteria.append(Criterion(config.center.variable, "!=", lv, "inclusion", f"Excluding center {lv}"))
            out.append((SensitivitySpec(f"Excluding center {lv}", t, {"center": lv}), c))
    elif t == "restrict":
        c = new()
        crit = p.get("criterion", {})
        c.population.criteria.append(Criterion(**crit) if isinstance(crit, dict) else crit)
        out.append((spec, c))
    elif t == "stratify_center":
        c = new()
        c.survival.stratify_by_center = True
        out.append((spec, c))
    elif t == "missing_strategy":
        c = new()
        c.propensity_score.missing_data = p.get("missing_data", "missing_indicator")
        out.append((spec, c))
    else:
        raise ValueError(f"Unknown sensitivity analysis type: {t}")
    return out


def _row(spec: SensitivitySpec, cfg: StudyConfig, core) -> dict:
    method = cfg.weighting.method
    row = {"analysis": spec.label or spec.type, "type": spec.type, "exploratory": bool(spec.exploratory or spec.type == "subgroup"),
           "N": None, "events": None, "estimand": METHOD_ESTIMAND.get(method) or "None (crude)",
           "method": WEIGHTING_LABELS.get(method, method), "HR": np.nan, "HR_lower": np.nan, "HR_upper": np.nan, "HR_p": np.nan,
           "RMST_tau": np.nan, "RMST_difference": np.nan, "RMST_lower": np.nan, "RMST_upper": np.nan,
           "effect": np.nan, "effect_lower": np.nan, "effect_upper": np.nan, "max_smd_after": np.nan, "ph_p": np.nan, "note": ""}
    if cfg.weighting.truncation != "none":
        row["method"] += f", truncation {cfg.weighting.truncation}"
    if cfg.weighting.ps_trimming != "none":
        row["method"] += ", PS trimming"
    if cfg.survival.stratify_by_center:
        row["method"] += ", Cox stratified by center"
    adj = core.adjustment
    data = adj.data if adj is not None else core.cohort.data
    row["N"] = int(len(data))
    if "ttf_event" in data:
        row["events"] = int(data["ttf_event"].sum())
    if core.blocked:
        crit = [i.message for i in core.issues if i.severity == "Critical"]
        row["note"] = "Not estimable: " + "; ".join(crit[:2])
        return row
    if adj is not None and adj.balance_summary:
        row["max_smd_after"] = adj.balance_summary.get("max_smd_after")
    s = core.survival
    if s is not None and s.cox is not None:
        hr = s.hr()
        row.update({"HR": hr["HR"], "HR_lower": hr["lower"], "HR_upper": hr["upper"], "HR_p": hr["p_value"]})
        if s.ph is not None:
            row["ph_p"] = s.ph.global_p
        rm = s.primary_rmst(cfg.horizon.primary_tau)
        if rm is not None:
            row.update({"RMST_tau": rm.tau, "RMST_difference": rm.difference, "RMST_lower": rm.lower, "RMST_upper": rm.upper})
    if core.point is not None:
        e = core.point.weighted
        if core.point.kind == "binary":
            row.update({"effect": e.rd, "effect_lower": e.rd_lower, "effect_upper": e.rd_upper})
        else:
            row.update({"effect": e.difference, "effect_lower": e.lower, "effect_upper": e.upper})
    warn = [i for i in core.issues if i.severity == "Warning"]
    if warn:
        row["note"] = f"{len(warn)} warnings"
    return row


def run_sensitivity_analyses(df: pd.DataFrame, config: StudyConfig, primary_core,
                             progress: Optional[Callable[[float], None]] = None) -> tuple[pd.DataFrame, list[Issue]]:
    from ttf.pipeline import run_core

    issues: list[Issue] = []
    rows = [_row(SensitivitySpec("Primary analysis", "primary", {}), config, primary_core)]
    centers = None
    if config.center.variable and config.center.variable in df:
        centers = sorted(df[config.center.variable].dropna().unique().tolist(), key=str)
    jobs = []
    for spec in config.sensitivity.analyses:
        try:
            jobs.extend(expand(spec, config, centers))
        except (KeyError, ValueError) as exc:
            issues.append(Issue(WARNING, "SENS_INVALID", "sensitivity", tr(f"Sensitivity analysis '{spec.label}' is not valid: {exc}",
                                                                                   f"El análisis de sensibilidad '{spec.label}' no es válido: {exc}")))
    n_sub = sum(1 for s, _ in jobs if s.type == "subgroup")
    for k, (spec, cfg) in enumerate(jobs):
        try:
            core = run_core(df, cfg)
            rows.append(_row(spec, cfg, core))
        except Exception as exc:
            rows.append({"analysis": spec.label, "type": spec.type, "note": f"Failed: {exc}"})
        if progress:
            progress((k + 1) / max(len(jobs), 1))
    if n_sub:
        issues.append(Issue(INFORMATION if n_sub < 5 else WARNING, "SENS_MULTIPLICITY", "sensitivity",
                            tr(f"{n_sub} subgroup analyses were run. They are exploratory; with multiple comparisons some "
                               "differences are expected by chance and no adjustment for multiplicity was applied.",
                               f"Se realizaron {n_sub} análisis de subgrupos. Son exploratorios; con comparaciones múltiples cabe esperar algunas "
                               "diferencias por azar y no se aplicó ajuste por multiplicidad."),
                            recommendation=tr("Pre-specify subgroups, report all of them and avoid interpreting subgroup-specific p values.",
                                              "Preespecifique los subgrupos, infórmelos todos y evite interpretar valores p específicos de cada subgrupo.")))
    return pd.DataFrame(rows), issues
