"""Eligibility criteria and the participant selection flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from ttf.audit import INFORMATION, WARNING, Issue, ProcessingLog
from ttf.i18n import tr
from ttf.config import Criterion, PopulationConfig
from ttf.data.profiling import parse_dates

OPERATOR_TEXT = {
    "==": "=",
    "!=": "≠",
    ">": ">",
    ">=": "≥",
    "<": "<",
    "<=": "≤",
    "in": "in",
    "not_in": "not in",
    "between": "between",
    "is_missing": "is missing",
    "not_missing": "is not missing",
}


@dataclass
class FlowStep:
    label: str
    n_before: int
    n_excluded: int
    n_after: int
    n_missing: int = 0
    kind: str = "criterion"

    @property
    def pct_excluded(self) -> float:
        return 100.0 * self.n_excluded / self.n_before if self.n_before else 0.0

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "kind": self.kind,
            "n_before": self.n_before,
            "n_excluded": self.n_excluded,
            "pct_excluded": round(self.pct_excluded, 2),
            "n_after": self.n_after,
            "n_missing": self.n_missing,
        }


@dataclass
class PopulationResult:
    mask: pd.Series
    flow: list[FlowStep] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    log: ProcessingLog = field(default_factory=ProcessingLog)

    @property
    def n_initial(self) -> int:
        return int(len(self.mask))

    @property
    def n_eligible(self) -> int:
        return int(self.mask.sum())


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str) and ";" in value:
        return [v.strip() for v in value.split(";") if v.strip() != ""]
    return [value]


def _coerce_value(value: Any, series: pd.Series, is_date: bool) -> Any:
    if value is None:
        return None
    if is_date:
        return pd.Timestamp(value)
    if pd.api.types.is_bool_dtype(series):
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "si", "sí")
        return bool(value)
    if pd.api.types.is_numeric_dtype(series):
        if isinstance(value, str):
            return float(value.strip().replace(",", "."))
        return float(value)
    return str(value).strip()


def column_for_comparison(df: pd.DataFrame, variable: str, var_type: Optional[str],
                          date_format: Optional[str]) -> tuple[pd.Series, bool]:
    s = df[variable]
    is_date = var_type == "date"
    if is_date:
        return parse_dates(s, date_format), True
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s, False
    return s.astype("string").str.strip(), False


def evaluate_criterion(df: pd.DataFrame, c: Criterion, var_type: Optional[str] = None,
                       date_format: Optional[str] = None) -> tuple[pd.Series, pd.Series]:
    """Evaluate a condition.

    Returns ``(condition, missing)``. ``condition`` is a boolean series that is
    False where the variable is missing (the condition cannot be evaluated).
    """
    if c.variable not in df.columns:
        raise KeyError(f"Variable '{c.variable}' not found in the data.")
    s, is_date = column_for_comparison(df, c.variable, var_type, date_format)
    missing = s.isna().astype(bool)
    op = c.operator
    if op == "is_missing":
        return missing.copy(), pd.Series(False, index=df.index)
    if op == "not_missing":
        return ~missing, pd.Series(False, index=df.index)
    if op in ("in", "not_in"):
        values = [_coerce_value(v, s, is_date) for v in _as_list(c.value)]
        cond = s.isin(values).fillna(False).astype(bool)
        if op == "not_in":
            cond = ~cond
    elif op == "between":
        vals = _as_list(c.value)
        if len(vals) != 2:
            raise ValueError(f"'between' requires two values (criterion on {c.variable}).")
        lo, hi = (_coerce_value(v, s, is_date) for v in vals)
        cond = ((s >= lo) & (s <= hi)).fillna(False).astype(bool)
    else:
        v = _coerce_value(c.value, s, is_date)
        ops = {
            "==": lambda a: a == v,
            "!=": lambda a: a != v,
            ">": lambda a: a > v,
            ">=": lambda a: a >= v,
            "<": lambda a: a < v,
            "<=": lambda a: a <= v,
        }
        if op not in ops:
            raise ValueError(f"Unknown operator: {op}")
        cond = ops[op](s).fillna(False).astype(bool)
    cond = cond & ~missing
    return cond, missing


def criterion_text(c: Criterion) -> str:
    if c.label:
        return c.label
    op = OPERATOR_TEXT.get(c.operator, c.operator)
    if c.operator in ("is_missing", "not_missing"):
        cond = f"{c.variable} {op}"
    elif c.operator in ("in", "not_in"):
        cond = f"{c.variable} {op} {{{', '.join(str(v) for v in _as_list(c.value))}}}"
    elif c.operator == "between":
        lo, hi = _as_list(c.value)
        cond = f"{lo} ≤ {c.variable} ≤ {hi}"
    else:
        cond = f"{c.variable} {op} {c.value}"
    return ("Include if " if c.kind == "inclusion" else "Exclude if ") + cond


def apply_population(df: pd.DataFrame, cfg: PopulationConfig, var_types: Optional[dict] = None,
                     date_formats: Optional[dict] = None) -> PopulationResult:
    """Apply the eligibility criteria sequentially and record the selection flow."""
    var_types = var_types or {}
    date_formats = date_formats or {}
    mask = pd.Series(True, index=df.index)
    res = PopulationResult(mask=mask)
    res.log.add("population", "Initial data set", tr(f"{len(df)} rows", f"{len(df)} filas"), len(df))
    for c in cfg.criteria:
        cond, missing = evaluate_criterion(df, c, var_types.get(c.variable), date_formats.get(c.variable))
        n_before = int(mask.sum())
        n_missing_current = int((missing & mask).sum())
        if c.kind == "inclusion":
            keep = cond
        elif c.kind == "exclusion":
            keep = ~cond  # rows with missing values cannot meet the exclusion condition and are retained
        else:
            raise ValueError(f"Criterion kind must be 'inclusion' or 'exclusion', got {c.kind!r}")
        new_mask = mask & keep
        n_after = int(new_mask.sum())
        step = FlowStep(criterion_text(c), n_before, n_before - n_after, n_after, n_missing_current, kind=c.kind)
        res.flow.append(step)
        res.log.add("population", "Eligibility criterion applied", step.label, step.n_excluded)
        if n_missing_current:
            if c.kind == "inclusion" and c.operator not in ("is_missing", "not_missing"):
                res.issues.append(Issue(
                    INFORMATION, "POP_MISSING_INCLUSION", "population",
                    tr(f"{n_missing_current} participants with missing '{c.variable}' did not meet the inclusion criterion and were excluded.",
                       f"{n_missing_current} participantes con '{c.variable}' ausente no cumplieron el criterio de inclusión y fueron excluidos."),
                    detail=step.label,
                    recommendation=tr("Confirm that excluding participants with unknown values reflects the target trial eligibility criteria.",
                                      "Confirme que excluir a participantes con valores desconocidos refleja los criterios de elegibilidad del ensayo objetivo."),
                    n_affected=n_missing_current))
            elif c.kind == "exclusion" and c.operator not in ("is_missing", "not_missing"):
                res.issues.append(Issue(
                    WARNING, "POP_MISSING_EXCLUSION", "population",
                    tr(f"{n_missing_current} participants with missing '{c.variable}' were retained because the exclusion condition could not be evaluated.",
                       f"{n_missing_current} participantes con '{c.variable}' ausente se mantuvieron porque la condición de exclusión no pudo evaluarse."),
                    detail=step.label,
                    recommendation=tr("Decide explicitly whether participants with unknown values should be excluded (add an exclusion criterion 'is missing').",
                                      "Decida explícitamente si se excluye a participantes con valores desconocidos (agregue un criterio de exclusión 'is missing')."),
                    n_affected=n_missing_current))
        mask = new_mask
    res.mask = mask
    if int(mask.sum()) == 0:
        from ttf.audit import CRITICAL
        res.issues.append(Issue(CRITICAL, "POP_EMPTY", "population", tr("No participants meet the eligibility criteria.", "Ningún participante cumple los criterios de elegibilidad.")))
    return res


def flow_frame(flow: list[FlowStep]) -> pd.DataFrame:
    return pd.DataFrame([f.to_dict() for f in flow],
                        columns=["label", "kind", "n_before", "n_excluded", "pct_excluded", "n_after", "n_missing"])
