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
from ttf.i18n import tr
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
                                tr("Time zero is not defined; follow-up cannot be computed from dates.",
                                   "El tiempo cero no está definido; el seguimiento no puede calcularse a partir de fechas.")))
        else:
            issues.append(Issue(WARNING, "T0_NO_DATE", "time_zero",
                                tr("No time zero date variable was selected. Temporal checks of covariates and treatment initiation are not possible.",
                                   "No se seleccionó una variable de fecha para el tiempo cero. No es posible verificar la temporalidad de las covariables ni del inicio del tratamiento."),
                                recommendation=tr("Select the date that defines the start of follow-up whenever it is available.",
                                                  "Seleccione la fecha que define el inicio del seguimiento siempre que esté disponible.")))
        return issues
    if tz.date_variable not in df.columns:
        issues.append(Issue(CRITICAL, "T0_NOT_FOUND", "time_zero", tr(f"Variable '{tz.date_variable}' not found.", f"No se encontró la variable '{tz.date_variable}'.")))
        return issues
    t0 = time_zero_dates(df, tz, fmts)
    n_missing = int(t0.isna().sum())
    if n_missing:
        issues.append(Issue(CRITICAL, "T0_MISSING", "time_zero",
                            tr(f"{n_missing} participants have a missing or unparseable time zero date.",
                               f"{n_missing} participantes tienen una fecha de tiempo cero ausente o no interpretable."),
                            recommendation=tr("Exclude them with an explicit eligibility criterion ('is missing') or correct the source data.",
                                              "Exclúyalos con un criterio de elegibilidad explícito ('is missing') o corrija los datos de origen."),
                            n_affected=n_missing))
    if not tz.common_to_all_strategies:
        issues.append(Issue(WARNING, "T0_NOT_COMMON", "time_zero",
                            tr("Time zero is not defined identically for both strategies.",
                               "El tiempo cero no se define de la misma forma para ambas estrategias."),
                            recommendation=tr("Different start of follow-up by strategy can introduce immortal time or selection bias; justify the choice.",
                                              "Un inicio del seguimiento distinto por estrategia puede introducir tiempo inmortal o sesgo de selección; justifique la decisión.")))
    issues.extend(check_immortal_time(df, config.treatment, t0, fmts))
    if tz.definition in ("diagnosis", "eligibility") and not config.treatment.start_date_variable:
        issues.append(Issue(WARNING, "T0_TREATMENT_ALIGNMENT_UNKNOWN", "time_zero",
                            tr(f"Time zero is the {tz.definition} date but no treatment initiation date was provided; "
                               "alignment between time zero and treatment assignment cannot be verified.",
                               f"El tiempo cero corresponde a la fecha de {_T0_ES.get(tz.definition, tz.definition)}, pero no se indicó la fecha de inicio del "
                               "tratamiento; no puede verificarse la alineación entre el tiempo cero y la asignación del tratamiento."),
                            recommendation=tr("Provide the treatment start date so that immortal time can be assessed.",
                                              "Indique la fecha de inicio del tratamiento para evaluar el tiempo inmortal.")))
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
            tr(f"{int(after.sum())} participants initiated treatment after time zero (median gap {med:.0f} days) beyond the grace period of {trt.grace_period_days:g} days.",
               f"{int(after.sum())} participantes iniciaron el tratamiento después del tiempo cero (diferencia mediana {med:.0f} días), más allá del periodo de gracia de {trt.grace_period_days:g} días."),
            detail=tr("Classifying individuals by a treatment that starts after the beginning of follow-up generates immortal time.",
                      "Clasificar a los individuos según un tratamiento que comienza después del inicio del seguimiento genera tiempo inmortal."),
            recommendation=tr("Set time zero at treatment initiation, or restrict the comparison to individuals whose strategy is determined at time zero. "
                              "Grace periods require cloning, censoring and weighting, which are not implemented in this version.",
                              "Sitúe el tiempo cero en el inicio del tratamiento o restrinja la comparación a individuos cuya estrategia queda determinada en el "
                              "tiempo cero. Los periodos de gracia requieren clonación, censura y ponderación, que no están implementadas en esta versión."),
            n_affected=int(after.sum())))
    if within.any():
        issues.append(Issue(
            WARNING, "T0_GRACE_PERIOD", "time_zero",
            tr(f"{int(within.sum())} participants initiated treatment within the grace period after time zero.",
               f"{int(within.sum())} participantes iniciaron el tratamiento dentro del periodo de gracia posterior al tiempo cero."),
            recommendation=tr("Without cloning and artificial censoring, a grace period may still generate immortal time bias.",
                              "Sin clonación ni censura artificial, un periodo de gracia puede seguir generando sesgo de tiempo inmortal."),
            n_affected=int(within.sum())))
    if before.any():
        issues.append(Issue(
            WARNING, "T0_PREVALENT_USERS", "time_zero",
            tr(f"{int(before.sum())} participants initiated treatment before time zero (prevalent users).",
               f"{int(before.sum())} participantes iniciaron el tratamiento antes del tiempo cero (usuarios prevalentes)."),
            recommendation=tr("A new-user design is usually preferable; consider an eligibility criterion requiring initiation at time zero.",
                              "Suele ser preferible un diseño de nuevos usuarios; considere un criterio de elegibilidad que exija el inicio en el tiempo cero."),
            n_affected=int(before.sum())))
    if start.isna().any():
        issues.append(Issue(INFORMATION, "T0_START_MISSING", "time_zero",
                            tr(f"{int(start.isna().sum())} participants have no treatment start date; alignment could not be checked for them.",
                               f"{int(start.isna().sum())} participantes no tienen fecha de inicio del tratamiento; no pudo verificarse su alineación."),
                            n_affected=int(start.isna().sum())))
    return issues


_T0_ES = {"treatment_start": "inicio del tratamiento", "diagnosis": "diagnóstico", "eligibility": "elegibilidad",
          "intervention": "intervención", "custom": "definición personalizada"}
_ROLE_ES = {"treatment": "el tratamiento", "treatment start date": "la fecha de inicio del tratamiento", "time zero": "el tiempo cero",
            "outcome event date": "la fecha del evento", "outcome event indicator": "el indicador del evento",
            "outcome time": "el tiempo de seguimiento", "outcome": "el desenlace", "last follow-up date": "la fecha de último seguimiento",
            "loss to follow-up date": "la fecha de pérdida de seguimiento", "censoring date": "una fecha de censura",
            "identifier": "el identificador"}


def classifiable_variables(columns, config: StudyConfig, var_types: Optional[dict] = None) -> list[str]:
    """Variables of the data set that must be classified as adjustment covariate or 'not used in the adjustment'.

    Variables that define the design (treatment, outcome, dates, identifier, censoring) are excluded, as are
    derived ``ttf_`` columns and free-text variables.
    """
    reserved = reserved_variables(config)
    var_types = var_types or {}
    return [c for c in columns if not str(c).startswith("ttf_") and c not in reserved
            and var_types.get(c) not in ("identifier", "text")]


def unclassified_variables(columns, config: StudyConfig, var_types: Optional[dict] = None) -> list[str]:
    done = set(config.covariates.names) | set(config.covariates.excluded_names)
    return [c for c in classifiable_variables(columns, config, var_types) if c not in done]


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
            issues.append(Issue(CRITICAL, "COV_NOT_FOUND", "covariates", tr(f"Covariate '{name}' not found in the data.", f"No se encontró la covariable '{name}' en los datos.")))
            continue
        if name in reserved:
            issues.append(Issue(CRITICAL, "COV_RESERVED", "covariates",
                                tr(f"'{name}' defines the {reserved[name]} and cannot be used as a baseline covariate.",
                                   f"'{name}' define {_ROLE_ES.get(reserved[name], reserved[name])} y no puede usarse como covariable basal.")))
        if cov.timing == "post_baseline":
            issues.append(Issue(CRITICAL, "COV_POST_BASELINE", "covariates",
                                tr(f"'{name}' is declared as measured after time zero.", f"'{name}' está declarada como medida después del tiempo cero."),
                                detail=tr("Adjusting for post-treatment variables (mediators, colliders, consequences of treatment) biases the effect estimate.",
                                          "Ajustar por variables posteriores al tratamiento (mediadores, colisionadores, consecuencias del tratamiento) sesga la estimación del efecto."),
                                recommendation=tr("Remove it from the propensity score model.", "Elimínela del modelo de propensity score.")))
        elif cov.timing == "unknown":
            unknown.append(name)
        if POST_BASELINE_PATTERN.search(name):
            issues.append(Issue(WARNING, "COV_NAME_POST_BASELINE", "covariates",
                                tr(f"The name of '{name}' suggests a measurement after time zero or an outcome-related variable.",
                                   f"El nombre de '{name}' sugiere una medición posterior al tiempo cero o una variable relacionada con el desenlace."),
                                recommendation=tr("Confirm that it was measured at or before time zero and is not a consequence of treatment.",
                                                  "Confirme que se midió en el tiempo cero o antes y que no es consecuencia del tratamiento.")))
        vtype = var_types.get(name)
        if vtype == "date":
            detail = ""
            if t0 is not None:
                d = parse_dates(df[name], fmts.get(name))
                n_after = int(((d - t0).dt.total_seconds() > 0).sum())
                detail = tr(f"{n_after} values are later than time zero.", f"{n_after} valores son posteriores al tiempo cero.")
                if n_after:
                    issues.append(Issue(CRITICAL, "COV_DATE_AFTER_T0", "covariates",
                                        tr(f"Date covariate '{name}' has {n_after} values after time zero.",
                                           f"La covariable de fecha '{name}' tiene {n_after} valores posteriores al tiempo cero."), n_affected=n_after))
            issues.append(Issue(CRITICAL, "COV_DATE_TYPE", "covariates",
                                tr(f"'{name}' is a date and cannot enter the propensity score directly.",
                                   f"'{name}' es una fecha y no puede incluirse directamente en el propensity score."), detail=detail,
                                recommendation=tr("Derive a baseline quantity (for example, time since diagnosis at time zero) as a new variable.",
                                                  "Derive una magnitud basal (por ejemplo, el tiempo desde el diagnóstico en el tiempo cero) como variable nueva.")))
        if cov.measurement_date_variable:
            if cov.measurement_date_variable not in df.columns:
                issues.append(Issue(CRITICAL, "COV_MDATE_NOT_FOUND", "covariates",
                                    tr(f"Measurement date variable '{cov.measurement_date_variable}' for '{name}' not found.",
                                       f"No se encontró la variable de fecha de medición '{cov.measurement_date_variable}' de '{name}'.")))
            elif t0 is not None:
                md = parse_dates(df[cov.measurement_date_variable], fmts.get(cov.measurement_date_variable))
                n_after = int(((md - t0).dt.total_seconds() > 0).sum())
                if n_after:
                    issues.append(Issue(CRITICAL, "COV_MEASURED_AFTER_T0", "covariates",
                                        tr(f"'{name}' was measured after time zero in {n_after} participants.",
                                           f"'{name}' se midió después del tiempo cero en {n_after} participantes."),
                                        recommendation=tr("Use the last measurement at or before time zero.",
                                                          "Use la última medición en el tiempo cero o antes."), n_affected=n_after))
    if unknown:
        issues.append(Issue(WARNING, "COV_TIMING_UNCONFIRMED", "covariates",
                            tr(f"Timing relative to time zero not confirmed for: {', '.join(unknown)}.",
                               f"Temporalidad respecto del tiempo cero no confirmada para: {', '.join(unknown)}."),
                            recommendation=tr("Declare each covariate as 'baseline' after verifying that it was measured at or before time zero.",
                                              "Declare cada covariable como 'baseline' después de verificar que se midió en el tiempo cero o antes.")))
    return issues
