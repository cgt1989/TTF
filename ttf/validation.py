"""Validation engine: the 'Analysis validation check'.

Issues produced by every layer are collected and mapped onto the fifteen
checks of the specification. Critical problems block the final analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, SEVERITY_ORDER, WARNING, Issue, sort_issues
from ttf.i18n import join, loc, localize_frame, tr
from ttf.adjustment.propensity import level_series
from ttf.config import StudyConfig
from ttf.design.cohort import CENTER, EVENT, TIME, TREAT, Cohort
from ttf.design.time_zero import check_covariate_timing, unclassified_variables

#: The fifteen checks of the specification and the issue codes that feed each one.
CHECKS: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "Treatment and comparator defined and present", ("TRT_",)),
    (2, "Time zero defined", ("T0_UNDEFINED", "T0_NOT_FOUND", "T0_MISSING", "T0_NO_DATE", "T0_NOT_COMMON", "OUT_NO_T0")),
    (3, "No negative follow-up times", ("OUT_NEGATIVE_TIME",)),
    (4, "Events present", ("SURV_NO_EVENTS", "VAL_NO_EVENTS", "BIN_NO_EVENTS")),
    (5, "Censoring present", ("SURV_NO_CENSORING",)),
    (6, "Covariates available at time zero", ("COV_", "T0_IMMORTAL_TIME", "T0_GRACE_PERIOD", "T0_PREVALENT_USERS",
                                              "T0_TREATMENT_ALIGNMENT_UNKNOWN", "PS_NO_COVARIATES")),
    (7, "Missing values", ("VAL_MISSING", "PS_COMPLETE_CASE", "OUT_MISSING", "OUT_INDICATOR_MISSING", "TRT_MISSING",
                           "POP_MISSING", "DATA_MISSING_ID", "CENTER_MISSING")),
    (8, "Categories with very low frequency", ("VAL_RARE_CATEGORY",)),
    (9, "Positivity", ("POS_NO_COMMON_SUPPORT", "POS_PS_NEAR_0_1", "POS_PS_EXTREME", "PS_MODEL_WARNING", "PSM_NO_MATCHES",
                       "PSM_UNMATCHED_TREATED")),
    (10, "Extreme weights", ("POS_EXTREME_WEIGHTS", "POS_LOW_ESS", "PSM_REUSED_COMPARATORS")),
    (11, "Covariate balance after adjustment", ("BAL_",)),
    (12, "Proportional hazards assumption", ("PH_",)),
    (13, "Sufficient events and sample size for the models", ("SURV_FEW_EVENTS", "VAL_FEW_EVENTS", "PS_FEW_SUBJECTS",
                                                             "COX_WARNING", "CENTER_FEW", "CENTER_CLUSTER", "TRT_SMALL_GROUP")),
    (14, "No duplicated participants", ("DATA_DUPLICATE", "DATA_NO_ID")),
    (15, "Consistent dates", ("OUT_LASTFU_BEFORE_EVENT", "OUT_EVENT_NO_DATE", "OUT_DATE_NO_EVENT", "OUT_NO_END_DATE",
                              "OUT_EVENT_AFTER_CENSORING", "OUT_ZERO_TIME", "T0_START_MISSING")),
]


@dataclass
class ValidationReport:
    issues: list[Issue]
    checklist: pd.DataFrame
    evaluated_stages: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(i.severity == CRITICAL for i in self.issues)

    def counts(self) -> dict:
        return {s: sum(1 for i in self.issues if i.severity == s) for s in (CRITICAL, WARNING, INFORMATION)}

    def checklist_frame(self, lang: str = "en") -> pd.DataFrame:
        """The fifteen checks with descriptions, statuses and messages in ``lang``."""
        if lang != "es":
            return self.checklist
        df = self.checklist.copy()
        prefixes = {num: p for num, _, p in CHECKS}
        df["messages"] = [" | ".join(loc(i.message, lang) for i in sort_issues(self.issues)
                                     if any(i.code.startswith(p) for p in prefixes[num])) for num in df["check"]]
        return localize_frame(df, lang)


def cohort_checks(cohort: Cohort, config: StudyConfig) -> list[Issue]:
    """Checks that need the constructed cohort (missing data, rare categories, events, centers)."""
    issues: list[Issue] = []
    th = config.thresholds
    df = cohort.data
    if df.empty or TREAT not in df:
        return issues
    a = df[TREAT]
    issues.extend(check_covariate_timing(df, config, df.get("ttf_t0"), cohort.var_types))
    pending = unclassified_variables(df.columns, config, cohort.var_types)
    if pending:
        issues.append(Issue(WARNING, "COV_UNCLASSIFIED", "covariates",
                            tr(f"{len(pending)} available variables were not classified as adjustment covariate or 'not used in the "
                               f"adjustment': {', '.join(map(str, pending))}.",
                               f"{len(pending)} variables disponibles no se clasificaron como covariable de ajuste ni como 'no usar en el "
                               f"ajuste': {', '.join(map(str, pending))}."),
                            recommendation=tr("Classify every available variable so that the adjustment set is an explicit causal "
                                              "decision (Step 6).",
                                              "Clasifique todas las variables disponibles para que el conjunto de ajuste sea una decisión "
                                              "causal explícita (paso 6)."),
                            n_affected=len(pending)))
    both = sorted(set(config.covariates.names) & set(config.covariates.excluded_names))
    if both:
        issues.append(Issue(WARNING, "COV_CONFLICTING_CLASSIFICATION", "covariates",
                            tr(f"Variables classified both for and against adjustment: {', '.join(both)}.",
                               f"Variables clasificadas a la vez para el ajuste y como 'no usar': {', '.join(both)}."),
                            recommendation=tr("Keep a single classification for each variable.",
                                              "Mantenga una sola clasificación para cada variable.")))
    for cov in config.covariates.covariates:
        if cov.name not in df:
            continue
        s = df[cov.name]
        miss_t = float(s[a == 1].isna().mean()) if (a == 1).any() else 0.0
        miss_c = float(s[a == 0].isna().mean()) if (a == 0).any() else 0.0
        if max(miss_t, miss_c) > th.high_missing_fraction:
            issues.append(Issue(WARNING, "VAL_MISSING", "covariates",
                                tr(f"'{cov.name}' has a high proportion of missing values (treatment {100 * miss_t:.1f}%, comparator {100 * miss_c:.1f}%).",
                                   f"'{cov.name}' tiene una proporción alta de valores faltantes (tratamiento {100 * miss_t:.1f}%, comparador {100 * miss_c:.1f}%)."),
                                recommendation=tr("Consider whether missingness is informative; complete-case analysis may be biased.",
                                                  "Valore si la ausencia de datos es informativa; el análisis de casos completos puede estar sesgado.")))
        elif max(miss_t, miss_c) > 0:
            issues.append(Issue(INFORMATION, "VAL_MISSING", "covariates",
                                tr(f"'{cov.name}' has missing values (treatment {100 * miss_t:.1f}%, comparator {100 * miss_c:.1f}%).",
                                   f"'{cov.name}' tiene valores faltantes (tratamiento {100 * miss_t:.1f}%, comparador {100 * miss_c:.1f}%).")))
        linear = cov.type == "continuous" or (cov.type == "ordinal" and cov.ordinal_coding == "linear")
        if not linear:
            lv = level_series(s)
            tab = pd.crosstab(lv, a)
            for level, row in tab.iterrows():
                low = [int(row.get(g, 0)) for g in (1.0, 0.0)]
                if min(low) < th.min_category_count:
                    issues.append(Issue(WARNING, "VAL_RARE_CATEGORY", "covariates",
                                        tr(f"Category '{level}' of '{cov.name}' is rare (treatment {low[0]}, comparator {low[1]}).",
                                           f"La categoría '{level}' de '{cov.name}' es poco frecuente (tratamiento {low[0]}, comparador {low[1]})."),
                                        recommendation=tr("Sparse categories can cause separation and extreme weights; consider merging "
                                                          "categories on substantive grounds.",
                                                          "Las categorías escasas pueden causar separación y pesos extremos; considere agrupar "
                                                          "categorías con fundamento sustantivo.")))
                    break
        if cov.type == "continuous" and pd.api.types.is_numeric_dtype(s) and s.nunique() <= 2:
            issues.append(Issue(INFORMATION, "COV_TYPE_CHECK", "covariates",
                                tr(f"'{cov.name}' is declared continuous but has at most two distinct values.",
                                   f"'{cov.name}' está declarada como continua, pero tiene como máximo dos valores distintos.")))
    if config.outcome.type == "time_to_event" and EVENT in df:
        ev = df[EVENT]
        n_ev = int(ev.sum()) if ev.notna().all() else int(ev.fillna(0).sum())
        if n_ev == 0:
            issues.append(Issue(CRITICAL, "VAL_NO_EVENTS", "outcome", tr("No events were observed in the analytic cohort.",
                                                                            "No se observaron eventos en la cohorte analítica.")))
        elif n_ev < th.min_events_total:
            issues.append(Issue(WARNING, "VAL_FEW_EVENTS", "outcome", tr(f"Only {n_ev} events were observed.", f"Solo se observaron {n_ev} eventos.")))
    if config.center.variable and CENTER in df:
        g = df.groupby(CENTER)
        small = [str(k) for k, v in g.size().items() if v < config.center.min_participants]
        if small:
            issues.append(Issue(WARNING, "CENTER_FEW_PARTICIPANTS", "data",
                                tr(f"Centers with fewer than {config.center.min_participants} participants: {', '.join(small)}.",
                                   f"Centros con menos de {config.center.min_participants} participantes: {', '.join(small)}.")))
        if EVENT in df:
            few = [str(k) for k, v in g[EVENT].sum().items() if v < config.center.min_events]
            if few:
                issues.append(Issue(WARNING, "CENTER_FEW_EVENTS", "data",
                                    tr(f"Centers with fewer than {config.center.min_events} events: {', '.join(few)}.",
                                       f"Centros con menos de {config.center.min_events} eventos: {', '.join(few)}."),
                                    recommendation=tr("Center-specific estimates will be very imprecise; avoid over-interpretation.",
                                                      "Las estimaciones por centro serán muy imprecisas; evite sobreinterpretarlas.")))
        one_arm = [str(k) for k, v in g[TREAT].agg(lambda x: x.nunique()).items() if v < 2]
        if one_arm:
            issues.append(Issue(WARNING, "CENTER_ONE_STRATEGY", "data",
                                tr(f"Centers where only one strategy was used: {', '.join(one_arm)} (center-level positivity problem).",
                                   f"Centros donde solo se usó una estrategia: {', '.join(one_arm)} (problema de positividad a nivel de centro)."),
                                recommendation=tr("Stratification by center excludes the information of these centers from the within-center comparison.",
                                                  "La estratificación por centro excluye la información de estos centros de la comparación dentro de cada centro.")))
    return issues


def build_checklist(issues: list[Issue], evaluated: list[str], config: StudyConfig) -> pd.DataFrame:
    rows = []
    for num, label, prefixes in CHECKS:
        found = [i for i in issues if any(i.code.startswith(p) for p in prefixes)]
        if found:
            worst = min(found, key=lambda i: SEVERITY_ORDER[i.severity]).severity
            status = worst
        else:
            status = "Pass"
        needs = {9: "adjustment", 10: "adjustment", 11: "adjustment", 12: "outcome", 5: "outcome"}
        if num in needs and needs[num] not in evaluated and not found:
            status = "Not evaluated"
        if num in (5, 12) and config.outcome.type != "time_to_event":
            status = "Not applicable"
        rows.append({"check": num, "description": label, "status": status,
                     "messages": join(" | ", (i.message for i in sort_issues(found)))})
    return pd.DataFrame(rows)


def dedupe(issues: list[Issue]) -> list[Issue]:
    seen, out = set(), []
    for i in issues:
        key = (i.severity, i.code, i.message)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return sort_issues(out)


def make_report(issues: list[Issue], evaluated: list[str], config: StudyConfig) -> ValidationReport:
    iss = dedupe(issues)
    return ValidationReport(iss, build_checklist(iss, evaluated, config), evaluated)
