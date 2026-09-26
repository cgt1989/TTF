"""Construction of the emulated trial cohort (study design layer).

``build_cohort`` never modifies the source data frame. It returns a copy of the
eligible rows with derived variables prefixed ``ttf_``, the participant flow,
the processing log and the design-level issues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, WARNING, INFORMATION, Issue, ProcessingLog
from ttf.i18n import tr
from ttf.config import StudyConfig
from ttf.data.profiling import variable_types
from ttf.design.outcome import build_outcome
from ttf.design.population import FlowStep, apply_population
from ttf.design.time_zero import check_time_zero, time_zero_dates
from ttf.design.treatment import summarize_treatment, treatment_indicator

ROW_ID = "ttf_row"
TREAT = "ttf_treat"
T0 = "ttf_t0"
TIME = "ttf_time"
EVENT = "ttf_event"
REASON = "ttf_end_reason"
Y = "ttf_y"
CENTER = "ttf_center"


@dataclass
class Cohort:
    data: pd.DataFrame
    flow: list[FlowStep] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    log: ProcessingLog = field(default_factory=ProcessingLog)
    n_initial: int = 0
    var_types: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.data))

    @property
    def n_treated(self) -> int:
        return int((self.data[TREAT] == 1).sum())

    @property
    def n_comparator(self) -> int:
        return int((self.data[TREAT] == 0).sum())

    @property
    def n_events(self) -> Optional[int]:
        return int(self.data[EVENT].sum()) if EVENT in self.data else None


def build_cohort(df: pd.DataFrame, config: StudyConfig) -> Cohort:
    th = config.thresholds
    vtypes = variable_types(df, config.data.variable_types)
    log = ProcessingLog()
    issues: list[Issue] = []
    work = df.copy()
    work[ROW_ID] = np.arange(len(df))
    log.add("data", "Row identifier created", tr("ttf_row = position of the row in the source file (0-based)",
                                                   "ttf_row = posición de la fila en el archivo de origen (desde 0)"), len(df), ROW_ID)

    issues.extend(_check_duplicates(df, config))

    # 1. Eligibility
    pop = apply_population(work, config.population, vtypes, config.data.date_formats)
    log.extend(pop.log)
    issues.extend(pop.issues)
    flow = list(pop.flow)
    work = work.loc[pop.mask].copy()

    # 2. Treatment strategies
    trt = config.treatment
    if trt.variable and trt.variable in work.columns:
        summary = summarize_treatment(work, trt, th)
        issues.extend(summary.issues)
        a = treatment_indicator(work, trt)
        work[TREAT] = a
        log.add("treatment", "Treatment indicator derived",
                tr(f"ttf_treat = 1 if {trt.variable} == {trt.treated_level}; 0 if {trt.variable} == {trt.comparator_level}",
                   f"ttf_treat = 1 si {trt.variable} == {trt.treated_level}; 0 si {trt.variable} == {trt.comparator_level}"),
                int(a.notna().sum()), TREAT)
        keep = a.notna()
        n_before = len(work)
        flow.append(FlowStep("Not assigned to either treatment strategy", n_before, int((~keep).sum()), int(keep.sum()),
                             kind="treatment"))
        work = work.loc[keep].copy()
    else:
        issues.append(Issue(CRITICAL, "TRT_UNDEFINED", "treatment", tr("The treatment variable is not defined.",
                                                                        "La variable de tratamiento no está definida.")))
        work[TREAT] = np.nan

    # 3. Time zero
    issues.extend(check_time_zero(work, config))
    t0 = time_zero_dates(work, config.time_zero, config.data.date_formats) if config.time_zero.date_variable \
        and config.time_zero.date_variable in work.columns else None
    if t0 is not None:
        work[T0] = t0
        log.add("time_zero", "Time zero date parsed", f"ttf_t0 = {config.time_zero.date_variable} ({config.time_zero.definition})",
                int(t0.notna().sum()), T0)

    # 4. Outcome
    od = build_outcome(work, config, t0)
    issues.extend(od.issues)
    log.extend(od.log)
    if config.outcome.type == "time_to_event":
        if od.time is not None:
            work[TIME] = od.time
            work[EVENT] = od.event
            work[REASON] = od.reason
        if config.outcome.negative_time_handling == "exclude" and od.negative is not None:
            neg = od.negative.fillna(False).astype(bool)
            n_before = len(work)
            flow.append(FlowStep("Negative follow-up time (excluded by explicit decision)", n_before, int(neg.sum()),
                                 n_before - int(neg.sum()), kind="outcome"))
            work = work.loc[~neg].copy()
        # Rows with an invalid outcome are never dropped silently: a critical issue blocks the analysis instead.
    else:
        if od.y is not None:
            work[Y] = od.y
            miss = od.invalid.fillna(True).astype(bool)
            if miss.any():
                n_before = len(work)
                flow.append(FlowStep("Missing outcome (complete-case analysis)", n_before, int(miss.sum()),
                                     n_before - int(miss.sum()), kind="outcome"))
                work = work.loc[~miss].copy()

    # 5. Center
    cv = config.center.variable
    if cv and cv in work.columns:
        work[CENTER] = work[cv].astype("string").fillna("Missing")
        log.add("center", "Center variable", tr(f"ttf_center = {cv} (as text; missing coded 'Missing')",
                                                  f"ttf_center = {cv} (como texto; faltantes codificados 'Missing')"), len(work), CENTER)
        if work[cv].isna().any():
            issues.append(Issue(WARNING, "CENTER_MISSING", "data", tr(f"{int(work[cv].isna().sum())} participants have no center.",
                                   f"{int(work[cv].isna().sum())} participantes no tienen centro."),
                                n_affected=int(work[cv].isna().sum())))

    return Cohort(work, flow, issues, log, n_initial=len(df), var_types=vtypes)


def _check_duplicates(df: pd.DataFrame, config: StudyConfig) -> list[Issue]:
    issues = []
    idv = config.data.id_variable
    if idv and idv in df.columns:
        dup = df[idv].duplicated(keep=False) & df[idv].notna()
        if dup.any():
            issues.append(Issue(CRITICAL, "DATA_DUPLICATE_ID", "data",
                                tr(f"{int(dup.sum())} rows share an identifier with another row ({int(df.loc[dup, idv].nunique())} identifiers).",
                                   f"{int(dup.sum())} filas comparten identificador con otra fila ({int(df.loc[dup, idv].nunique())} identificadores)."),
                                detail=tr("This version emulates a single trial with one row per individual.",
                                          "Esta versión emula un único ensayo con una fila por individuo."),
                                recommendation=tr("Remove duplicated records or restructure the data before the analysis.",
                                                  "Elimine los registros duplicados o reestructure los datos antes del análisis."),
                                n_affected=int(dup.sum())))
        if df[idv].isna().any():
            issues.append(Issue(WARNING, "DATA_MISSING_ID", "data", tr(f"{int(df[idv].isna().sum())} rows have no identifier.",
                                   f"{int(df[idv].isna().sum())} filas no tienen identificador."),
                                n_affected=int(df[idv].isna().sum())))
    else:
        issues.append(Issue(INFORMATION, "DATA_NO_ID", "data",
                            tr("No identifier variable selected; duplicated participants cannot be detected reliably.",
                               "No se seleccionó una variable identificadora; los participantes duplicados no pueden detectarse de forma fiable.")))
    full_dup = df.duplicated(keep=False)
    if full_dup.any():
        issues.append(Issue(WARNING, "DATA_DUPLICATE_ROWS", "data", tr(f"{int(full_dup.sum())} rows are exact duplicates of another row.",
                               f"{int(full_dup.sum())} filas son duplicados exactos de otra fila."),
                            n_affected=int(full_dup.sum())))
    return issues
