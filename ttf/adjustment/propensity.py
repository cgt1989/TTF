"""Propensity score estimation.

Version 1 uses logistic regression, P(A = 1 | X), with an explicit and
reproducible coding of the covariates. Coefficients and p values are reported
for transparency only; they are never used to select covariates.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ttf.config import CovariateSpec
from ttf.i18n import tr

_NOT_CONVERGED = tr("The propensity score model did not converge.", "El modelo de propensity score no convergió.")

MISSING_LEVEL = "Missing"


def format_level(v: Any) -> str:
    """String representation of a category, identical to ``as.character`` in R for common cases."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return MISSING_LEVEL
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return str(v).strip()


def level_series(s: pd.Series) -> pd.Series:
    """Categorical column as strings; missing values stay missing."""
    out = s.map(lambda v: None if pd.isna(v) else format_level(v))
    return out.astype(object)


@dataclass
class CovariateCoding:
    name: str
    type: str
    levels: list[str] = field(default_factory=list)       # all observed levels (strings)
    reference: Optional[str] = None
    columns: list[str] = field(default_factory=list)      # design matrix column names
    column_levels: list[Optional[str]] = field(default_factory=list)
    linear: bool = False
    missing_level_added: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class DesignMatrix:
    X: pd.DataFrame
    codings: list[CovariateCoding]
    complete: pd.Series                                   # rows usable (no missing covariate)
    n_missing_by_covariate: dict[str, int]


def _numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype("string").str.replace(",", ".", regex=False), errors="coerce")


def build_design(df: pd.DataFrame, covariates: list[CovariateSpec], missing_strategy: str = "complete_case",
                 codings: Optional[list[CovariateCoding]] = None) -> DesignMatrix:
    """Build the covariate design matrix.

    When ``codings`` is given (for example in a bootstrap replicate) the same
    levels and reference categories are reused so that the design is stable.
    """
    cols: dict[str, pd.Series] = {}
    out_codings: list[CovariateCoding] = []
    complete = pd.Series(True, index=df.index)
    n_missing: dict[str, int] = {}
    prior = {c.name: c for c in codings} if codings else {}
    for spec in covariates:
        s = df[spec.name]
        n_missing[spec.name] = int(s.isna().sum())
        linear = spec.type == "continuous" or (spec.type == "ordinal" and spec.ordinal_coding == "linear")
        if linear:
            x = _numeric(s)
            complete &= x.notna()
            cols[spec.name] = x
            out_codings.append(CovariateCoding(spec.name, spec.type, columns=[spec.name], column_levels=[None], linear=True))
            continue
        lv = level_series(s)
        add_missing = False
        if missing_strategy == "missing_indicator" and lv.isna().any():
            lv = lv.where(lv.notna(), MISSING_LEVEL)
            add_missing = True
        complete &= lv.notna()
        if spec.name in prior:
            coding = prior[spec.name]
            levels, ref = coding.levels, coding.reference
        else:
            observed = sorted(set(lv.dropna().tolist()), key=_sort_key)
            levels = observed
            ref = format_level(spec.reference_level) if spec.reference_level not in (None, "") else None
            if ref not in levels:
                ref = levels[0] if levels else None
        coding = CovariateCoding(spec.name, spec.type, levels=levels, reference=ref, missing_level_added=add_missing)
        for level in levels:
            if level == ref:
                continue
            cname = f"{spec.name}[{level}]"
            cols[cname] = (lv == level).astype(float).where(lv.notna())
            coding.columns.append(cname)
            coding.column_levels.append(level)
        out_codings.append(coding)
    X = pd.DataFrame(cols, index=df.index)
    return DesignMatrix(X, out_codings, complete.astype(bool), n_missing)


def _sort_key(v: str):
    try:
        return (0, float(v), v)
    except ValueError:
        return (1, 0.0, v)


@dataclass
class PSModel:
    method: str
    table: pd.DataFrame
    ps: pd.Series
    codings: list[CovariateCoding]
    n: int
    n_treated: int
    n_parameters: int
    converged: bool
    aic: float
    c_statistic: float
    warnings: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    formula: str = ""

    def to_dict(self) -> dict:
        return {
            "method": self.method, "n": self.n, "n_treated": self.n_treated, "n_parameters": self.n_parameters,
            "converged": self.converged, "aic": self.aic, "c_statistic": self.c_statistic,
            "warnings": self.warnings, "dropped_columns": self.dropped_columns, "formula": self.formula,
            "table": self.table.to_dict(orient="records"),
        }


def c_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney formulation)."""
    y = np.asarray(y)
    r = stats.rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic_ps(a: pd.Series, design: DesignMatrix, conf_level: float = 0.95, max_iter: int = 100) -> PSModel:
    import statsmodels.api as sm

    X = design.X.copy()
    warn: list[str] = []
    dropped = []
    # Remove constant columns (e.g. a level absent after restriction); they are not estimable.
    for c in list(X.columns):
        if X[c].nunique(dropna=True) <= 1:
            dropped.append(c)
    if dropped:
        X = X.drop(columns=dropped)
        warn.append(f"Constant design columns removed (not estimable): {', '.join(dropped)}.")
    Xc = sm.add_constant(X, has_constant="add")
    Xc = Xc.rename(columns={"const": "(Intercept)"})
    # Remove exactly collinear columns, keeping the first occurrence.
    rank = np.linalg.matrix_rank(Xc.to_numpy())
    if rank < Xc.shape[1]:
        keep = []
        for c in Xc.columns:
            trial = keep + [c]
            if np.linalg.matrix_rank(Xc[trial].to_numpy()) == len(trial):
                keep.append(c)
            else:
                dropped.append(c)
                warn.append(tr(f"Column '{c}' is collinear with other covariates and was removed.",
                               f"La columna '{c}' es colineal con otras covariables y se eliminó."))
        Xc = Xc[keep]
    y = a.astype(float).to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sm.GLM(y, Xc.to_numpy(), family=sm.families.Binomial())
        try:
            res = model.fit(maxiter=max_iter)
            converged = bool(res.converged)
        except Exception as exc:  # perfect separation raises in some statsmodels versions
            raise RuntimeError(f"Propensity score model could not be fitted: {exc}") from exc
    for w in caught:
        msg = str(w.message)
        if "separation" in msg.lower():
            warn.append(tr("Perfect or quasi-complete separation detected: some covariate pattern predicts treatment "
                           "perfectly (positivity violation).",
                           "Se detectó separación completa o cuasi completa: algún patrón de covariables predice perfectamente el "
                           "tratamiento (violación de la positividad)."))
        elif "converge" in msg.lower():
            warn.append(_NOT_CONVERGED)
    if not converged:
        warn.append(_NOT_CONVERGED)
    params = np.asarray(res.params)
    bse = np.asarray(res.bse)
    z = stats.norm.ppf(0.5 + conf_level / 2)
    table = pd.DataFrame({
        "term": list(Xc.columns),
        "coef": params,
        "se": bse,
        "OR": np.exp(params),
        "lower": np.exp(params - z * bse),
        "upper": np.exp(params + z * bse),
        "p_value": np.asarray(res.pvalues),
    })
    if np.any(np.abs(params[1:]) > 10) or np.any(bse > 1e3):
        warn.append("Very large coefficients or standard errors suggest separation (sparse covariate patterns).")
    ps = pd.Series(np.asarray(res.fittedvalues), index=a.index, name="ttf_ps")
    formula = "logit P(A=1) = " + " + ".join(["b0"] + [f"b*{c}" for c in Xc.columns[1:]])
    return PSModel(
        method="logistic", table=table, ps=ps, codings=design.codings, n=int(len(y)), n_treated=int(y.sum()),
        n_parameters=int(Xc.shape[1]), converged=converged, aic=float(res.aic), c_statistic=c_statistic(y, ps.to_numpy()),
        warnings=sorted(set(warn), key=warn.index), dropped_columns=dropped, formula=formula,
    )
