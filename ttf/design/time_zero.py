"""Time zero: start of follow-up and temporal compatibility checks.

In a target trial, eligibility, treatment assignment and the start of
follow-up coincide. Misalignment of these three elements is a common source of
immortal time and selection bias (Hernán et al., J Clin Epidemiol 2016).
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue
from ttf.config import CovariateConfig, StudyConfig, TimeZeroConfig, TreatmentConfig
from ttf.data.profiling import parse_dates

#: Names suggesting that a variable was measured after time zero or is an outcome.
POST_BASELINE_PATTERN = re.compile(
    r"(post|after|despu[eé]s|follow|seguim|_fu$|^fu_|response|respuesta|progress|progres|death|muerte|"
    r"fallec|died|dead|outcome|resultado|during|durante|discontinu|suspens|adverse|advers|toxic|"
    r"relapse|recaida|reca[ií]da|recurr|last_|ultimo|[uú]ltim|\d+\s*(m|mo|month|meses|w|wk|week|semanas)$)",
    re.I,
)


def time_zero_dates(df: pd.DataFrame, cfg: TimeZeroConfig, date_formats: Optional[dict] = None) -> Optional[pd.Series]:
    if not cfg.date_variable:
        return None
    return parse_dates(df[cfg.date_variable], (date_formats or {}).get(cfg.date_variable))


def check_time_zero(df: pd.DataFrame, config: StudyConfig) -> list[Issue]:
    """Checks on the time zero definition itself and its alignment with treatment initiation."""
    issues: list[Issue] = []
    tz = config.time_zero
    fmts = config.data.date_formats
    needs_date = config.outcome.type == "time_to_event" and config.outcome.input_mode == "dates"
    if not tz.date_variable:
        if needs_date:
            issues.append(Issue(CRITICAL, "T0_UNDEFINED", "time_zero",
                                "Time zero is not defined; follow-up cannot be computed from dates."))
        else:
            issues.append(Issue(WARNING, "T0_NO_DATE", "time_zero",
                                "No time zero date variable was selected. Temporal checks of covariates and treatment initiation are not possible.",
                                recommendation="Select the date that defines the start of follow-up whenever it is available."))
        return issues
    if tz.date_variable not in df.columns:
        issues.append(Issue(CRITICAL, "T0_NOT_FOUND", "time_zero", f"Variable '{tz.date_variable}' not found."))
        return issues
    t0 = time_zero_dates(df, tz, fmts)
    n_missing = int(t0.isna().sum())
    if n_missing:
        issues.append(Issue(CRITICAL, "T0_MISSING", "time_zero",
                            f"{n_missing} participants have a missing or unparseable time zero date.",
                            recommendation="Exclude them with an explicit eligibility criterion ('is missing') or correct the source data.",
                            n_affected=n_missing))
    if not tz.common_to_all_strategies:
        issues.append(Issue(WARNING, "T0_NOT_COMMON", "time_zero",
                            "Time zero is not defined identically for both strategies.",
                            recommendation="Different start of follow-up by strategy can introduce immortal time or selection bias; justify the choice."))
    issues.extend(check_immortal_time(df, config.treatment, t0, fmts))
    if tz.definition in ("diagnosis", "eligibility") and not config.treatment.start_date_variable:
        issues.append(Issue(WARNING, "T0_TREATMENT_ALIGNMENT_UNKNOWN", "time_zero",
                            f"Time zero is the {tz.definition} date but no treatment initiation date was provided; "
                            "alignment between time zero and treatment assignment cannot be verified.",
                            recommendation="Provide the treatment start date so that immortal time can be assessed."))
    return issues


def check_immortal_time(df: pd.DataFrame, trt: TreatmentConfig, t0: Optional[pd.Series],
                        date_formats: Optional[dict] = None) -> list[Issue]:
    issues: list[Issue] = []
    if t0 is None or not trt.start_date_variable or trt.start_date_variable not in df.columns:
        return issues
    start = parse_dates(df[trt.start_date_variable], (date_formats or {}).get(trt.start_date_variable))
    gap = (start - t0).dt.total_seconds() / 86400.0
    valid = gap.notna()
    after = valid & (gap > trt.grace_period_days)
    within = valid & (gap > 0) & (gap <= trt.grace_period_days)
    before = valid & (gap < 0)
    if after.any():
        med = float(np.nanmedian(gap[after]))
        issues.append(Issue(
            CRITICAL, "T0_IMMORTAL_TIME", "time_zero",
            f"{int(after.sum())} participants initiated treatment after time zero (median gap {med:.0f} days) beyond the grace period of {trt.grace_period_days:g} days.",
            detail="Classifying individuals by a treatment that starts after the beginning of follow-up generates immortal time.",
            recommendation="Set time zero at treatment initiation, or restrict the comparison to individuals whose strategy is determined at time zero. "
                           "Grace periods require cloning, censoring and weighting, which are not implemented in this version.",
            n_affected=int(after.sum())))
    if within.any():
        issues.append(Issue(
            WARNING, "T0_GRACE_PERIOD", "time_zero",
            f"{int(within.sum())} participants initiated treatment within the grace period after time zero.",
            recommendation="Without cloning and artificial censoring, a grace period may still generate immortal time bias.",
            n_affected=int(within.sum())))
    if before.any():
        issues.append(Issue(
            WARNING, "T0_PREVALENT_USERS", "time_zero",
            f"{int(before.sum())} participants initiated treatment before time zero (prevalent users).",
            recommendation="A new-user design is usually preferable; consider an eligibility criterion requiring initiation at time zero.",
            n_affected=int(before.sum())))
    if start.isna().any():
        issues.append(Issue(INFORMATION, "T0_START_MISSING", "time_zero",
                            f"{int(start.isna().sum())} participants have no treatment start date; alignment could not be checked for them.",
                            n_affected=int(start.isna().sum())))
    return issues


def reserved_variables(config: StudyConfig) -> dict[str, str]:
    """Variables that define treatment, outcome, time zero or censoring and must never be covariates."""
    out: dict[str, str] = {}
    o, c, t = config.outcome, config.censoring, config.treatment
    for var, role in (
        (t.variable, "treatment"),
        (t.start_date_variable, "treatment start date"),
        (config.time_zero.date_variable, "time zero"),
        (o.event_date_variable, "outcome event date"),
        (o.event_indicator_variable, "outcome event indicator"),
        (o.time_variable, "outcome time"),
        (o.variable, "outcome"),
        (c.last_followup_variable, "last follow-up date"),
        (c.loss_to_followup_variable, "loss to follow-up date"),
    ):
        if var:
            out[var] = role
    for r in c.other_rules:
        if r.variable:
            out[r.variable] = "censoring date"
    if config.data.id_variable:
        out[config.data.id_variable] = "identifier"
    return out


def check_covariate_timing(df: pd.DataFrame, config: StudyConfig, t0: Optional[pd.Series] = None,
                           var_types: Optional[dict] = None) -> list[Issue]:
    """Temporal and conceptual compatibility of the baseline covariates with time zero."""
    issues: list[Issue] = []
    var_types = var_types or {}
    reserved = reserved_variables(config)
    fmts = config.data.date_formats
    if t0 is None and config.time_zero.date_variable and config.time_zero.date_variable in df.columns:
        t0 = time_zero_dates(df, config.time_zero, fmts)
    unknown: list[str] = []
    for cov in config.covariates.covariates:
        name = cov.name
        if name not in df.columns:
            issues.append(Issue(CRITICAL, "COV_NOT_FOUND", "covariates", f"Covariate '{name}' not found in the data."))
            continue
        if name in reserved:
            issues.append(Issue(CRITICAL, "COV_RESERVED", "covariates",
                                f"'{name}' defines the {reserved[name]} and cannot be used as a baseline covariate."))
        if cov.timing == "post_baseline":
            issues.append(Issue(CRITICAL, "COV_POST_BASELINE", "covariates",
                                f"'{name}' is declared as measured after time zero.",
                                detail="Adjusting for post-treatment variables (mediators, colliders, consequences of treatment) biases the effect estimate.",
                                recommendation="Remove it from the propensity score model."))
        elif cov.timing == "unknown":
            unknown.append(name)
        if POST_BASELINE_PATTERN.search(name):
            issues.append(Issue(WARNING, "COV_NAME_POST_BASELINE", "covariates",
                                f"The name of '{name}' suggests a measurement after time zero or an outcome-related variable.",
                                recommendation="Confirm that it was measured at or before time zero and is not a consequence of treatment."))
        vtype = var_types.get(name)
        if vtype == "date":
            detail = ""
            if t0 is not None:
                d = parse_dates(df[name], fmts.get(name))
                n_after = int(((d - t0).dt.total_seconds() > 0).sum())
                detail = f"{n_after} values are later than time zero."
                if n_after:
                    issues.append(Issue(CRITICAL, "COV_DATE_AFTER_T0", "covariates",
                                        f"Date covariate '{name}' has {n_after} values after time zero.", n_affected=n_after))
            issues.append(Issue(CRITICAL, "COV_DATE_TYPE", "covariates",
                                f"'{name}' is a date and cannot enter the propensity score directly.", detail=detail,
                                recommendation="Derive a baseline quantity (for example, time since diagnosis at time zero) as a new variable."))
        if cov.measurement_date_variable:
            if cov.measurement_date_variable not in df.columns:
                issues.append(Issue(CRITICAL, "COV_MDATE_NOT_FOUND", "covariates",
                                    f"Measurement date variable '{cov.measurement_date_variable}' for '{name}' not found."))
            elif t0 is not None:
                md = parse_dates(df[cov.measurement_date_variable], fmts.get(cov.measurement_date_variable))
                n_after = int(((md - t0).dt.total_seconds() > 0).sum())
                if n_after:
                    issues.append(Issue(CRITICAL, "COV_MEASURED_AFTER_T0", "covariates",
                                        f"'{name}' was measured after time zero in {n_after} participants.",
                                        recommendation="Use the last measurement at or before time zero.", n_affected=n_after))
    if unknown:
        issues.append(Issue(WARNING, "COV_TIMING_UNCONFIRMED", "covariates",
                            f"Timing relative to time zero not confirmed for: {', '.join(unknown)}.",
                            recommendation="Declare each covariate as 'baseline' after verifying that it was measured at or before time zero."))
    return issues
