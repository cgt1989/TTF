"""Treatment strategies: classification of eligible individuals at time zero."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue
from ttf.config import TreatmentConfig, ValidationThresholds
from ttf.i18n import tr


def _match(series: pd.Series, level: Any) -> pd.Series:
    if level is None:
        return pd.Series(False, index=series.index)
    if pd.api.types.is_bool_dtype(series):
        lv = level if isinstance(level, bool) else str(level).strip().lower() in ("true", "1", "yes")
        return (series == lv).fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        try:
            return (series == float(level)).fillna(False).astype(bool)
        except (TypeError, ValueError):
            return pd.Series(False, index=series.index)
    return (series.astype("string").str.strip() == str(level).strip()).fillna(False).astype(bool)


def treatment_indicator(df: pd.DataFrame, cfg: TreatmentConfig) -> pd.Series:
    """1 = treatment strategy, 0 = comparator, NaN = neither strategy."""
    s = df[cfg.variable]
    t = _match(s, cfg.treated_level)
    c = _match(s, cfg.comparator_level)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out[c] = 0.0
    out[t] = 1.0
    return out


def treatment_levels(df: pd.DataFrame, variable: str) -> list:
    return [v for v in df[variable].dropna().unique().tolist()]


@dataclass
class TreatmentSummary:
    n_treated: int
    n_comparator: int
    n_other: int
    n_missing: int
    issues: list[Issue] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return self.n_treated + self.n_comparator

    def to_dict(self) -> dict:
        tot = max(self.n_total, 1)
        return {
            "n_treated": self.n_treated,
            "n_comparator": self.n_comparator,
            "pct_treated": round(100 * self.n_treated / tot, 1),
            "pct_comparator": round(100 * self.n_comparator / tot, 1),
            "n_other_strategies": self.n_other,
            "n_missing_treatment": self.n_missing,
        }


def summarize_treatment(df: pd.DataFrame, cfg: TreatmentConfig,
                        th: ValidationThresholds = ValidationThresholds()) -> TreatmentSummary:
    issues: list[Issue] = []
    if not cfg.variable or cfg.variable not in df.columns:
        issues.append(Issue(CRITICAL, "TRT_UNDEFINED", "treatment", tr("The treatment variable is not defined.",
                                                                        "La variable de tratamiento no está definida.")))
        return TreatmentSummary(0, 0, 0, 0, issues)
    if cfg.treated_level is None or cfg.comparator_level is None:
        issues.append(Issue(CRITICAL, "TRT_LEVELS_UNDEFINED", "treatment",
                            tr("The treatment and comparator categories must both be defined.",
                               "Deben definirse tanto la categoría de tratamiento como la de comparación.")))
        return TreatmentSummary(0, 0, 0, 0, issues)
    if str(cfg.treated_level) == str(cfg.comparator_level):
        issues.append(Issue(CRITICAL, "TRT_SAME_LEVEL", "treatment",
                            tr("The treatment and comparator categories are identical.",
                               "Las categorías de tratamiento y de comparación son idénticas.")))
    a = treatment_indicator(df, cfg)
    n1 = int((a == 1).sum())
    n0 = int((a == 0).sum())
    n_missing = int(df[cfg.variable].isna().sum())
    n_other = int(len(df) - n1 - n0 - n_missing)
    if n1 == 0 or n0 == 0:
        issues.append(Issue(CRITICAL, "TRT_EMPTY_GROUP", "treatment",
                            tr(f"One strategy has no participants (treatment n={n1}, comparator n={n0}).",
                               f"Una estrategia no tiene participantes (tratamiento n={n1}, comparador n={n0}).")))
    else:
        if min(n1, n0) < th.min_group_size:
            issues.append(Issue(WARNING, "TRT_SMALL_GROUP", "treatment",
                                tr(f"Small group size (treatment n={n1}, comparator n={n0}); estimates may be unstable.",
                                   f"Tamaño de grupo pequeño (tratamiento n={n1}, comparador n={n0}); las estimaciones pueden ser inestables."),
                                recommendation=tr("Consider whether the target trial is feasible with the available data.",
                                                  "Evalúe si el ensayo objetivo es factible con los datos disponibles.")))
        ratio = max(n1, n0) / min(n1, n0)
        if ratio > th.group_ratio_warning:
            issues.append(Issue(WARNING, "TRT_IMBALANCED_GROUPS", "treatment",
                                tr(f"Marked disproportion between groups (ratio {ratio:.1f}:1).",
                                   f"Marcada desproporción entre los grupos (razón {ratio:.1f}:1)."),
                                recommendation=tr("Inspect positivity carefully; extreme weights are more likely.",
                                                  "Revise con cuidado la positividad; los pesos extremos son más probables.")))
    if n_other:
        issues.append(Issue(INFORMATION, "TRT_OTHER_LEVELS", "treatment",
                            tr(f"{n_other} eligible participants received other strategies and are excluded from this comparison.",
                               f"{n_other} participantes elegibles recibieron otras estrategias y quedan fuera de esta comparación."),
                            n_affected=n_other))
    if n_missing:
        issues.append(Issue(WARNING, "TRT_MISSING", "treatment",
                            tr(f"{n_missing} eligible participants have missing treatment information and are excluded.",
                               f"{n_missing} participantes elegibles no tienen información de tratamiento y se excluyen."),
                            recommendation=tr("Missing treatment status may introduce selection bias; document the reason.",
                                              "La ausencia del estado de tratamiento puede introducir sesgo de selección; documente el motivo."),
                            n_affected=n_missing))
    return TreatmentSummary(n1, n0, n_other, n_missing, issues)
