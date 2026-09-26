"""Variable profiling and type inference.

The inferred types are proposals. The user can correct them and the
corrections are stored in ``StudyConfig.data.variable_types``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d.%m.%Y",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%y",
    "%Y%m%d",
)

_ID_PATTERN = re.compile(r"(^id$|^id_|_id$|^patient|^subject|^record|^nhc$|^mrn$|^rut$|^dni$|identifier)", re.I)
_ORDINAL_HINT = re.compile(r"(ecog|stage|estadio|grade|grado|score|level|nivel|class|clase|nyha|tnm|ps$)", re.I)
_BOOL_TRUE = {"1", "true", "yes", "si", "sí", "y", "s", "t", "positive", "positivo"}
_BOOL_FALSE = {"0", "false", "no", "n", "f", "negative", "negativo"}


@dataclass
class VariableProfile:
    name: str
    dtype: str
    inferred_type: str
    n: int
    n_missing: int
    pct_missing: float
    n_unique: int
    date_format: Optional[str] = None
    is_constant: bool = False
    is_possible_identifier: bool = False
    high_missing: bool = False
    minimum: Any = None
    maximum: Any = None
    mean: Optional[float] = None
    sd: Optional[float] = None
    median: Optional[float] = None
    categories: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def detect_date_format(series: pd.Series, min_fraction: float = 0.9) -> Optional[str]:
    """Return the first candidate format that parses at least ``min_fraction`` of the values."""
    s = series.dropna()
    if s.empty:
        return None
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return None
    s = s.astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        return None
    sample = s.iloc[:2000]
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        if parsed.notna().mean() >= min_fraction:
            return fmt
    return None


def parse_dates(series: pd.Series, fmt: Optional[str] = None) -> pd.Series:
    """Parse a column into ``datetime64``. Unparseable values become NaT."""
    if pd.api.types.is_datetime64_any_dtype(series):
        out = pd.to_datetime(series, errors="coerce")
    elif fmt and fmt != "datetime":
        out = pd.to_datetime(series.astype("string").str.strip(), format=fmt, errors="coerce")
    else:
        fmt = detect_date_format(series)
        if fmt and fmt != "datetime":
            out = pd.to_datetime(series.astype("string").str.strip(), format=fmt, errors="coerce")
        else:
            out = pd.to_datetime(series, errors="coerce")
    try:
        out = out.dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    return out.astype("datetime64[ns]")


def _is_integer_valued(s: pd.Series) -> bool:
    v = s.dropna().to_numpy(dtype=float)
    return v.size > 0 and bool(np.all(np.isclose(v, np.round(v))))


def infer_type(series: pd.Series, name: str = "") -> tuple[str, Optional[str]]:
    """Infer the analytical type of a column. Returns ``(type, date_format)``."""
    s = series.dropna()
    n = len(series)
    n_unique = s.nunique()
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date", "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "binary", None
    if pd.api.types.is_numeric_dtype(series):
        if n_unique <= 2:
            return "binary", None
        if _ID_PATTERN.search(name) and n_unique >= 0.95 * len(s) and _is_integer_valued(s):
            return "identifier", None
        if _is_integer_valued(s) and n_unique <= 10:
            return ("ordinal" if _ORDINAL_HINT.search(name) else "categorical"), None
        return "continuous", None
    fmt = detect_date_format(series)
    if fmt:
        return "date", fmt
    if n_unique <= 2:
        return "binary", None
    if _ID_PATTERN.search(name) and n_unique >= 0.95 * max(len(s), 1):
        return "identifier", None
    # Numeric values stored as text (e.g. decimal comma).
    as_num = pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")
    if len(s) and as_num.notna().mean() > 0.95 and n_unique > 10:
        return "continuous", None
    if n_unique <= 20 or n_unique <= 0.05 * max(n, 1):
        return ("ordinal" if _ORDINAL_HINT.search(name) else "categorical"), None
    if n_unique >= 0.95 * max(len(s), 1):
        return "identifier", None
    return "text", None


def profile_variable(series: pd.Series, name: str, override_type: Optional[str] = None,
                     high_missing_fraction: float = 0.20, max_categories: int = 30) -> VariableProfile:
    n = int(len(series))
    n_missing = int(series.isna().sum())
    s = series.dropna()
    inferred, fmt = infer_type(series, name)
    vtype = override_type or inferred
    n_unique = int(s.nunique())
    prof = VariableProfile(
        name=name,
        dtype=str(series.dtype),
        inferred_type=vtype,
        n=n,
        n_missing=n_missing,
        pct_missing=round(100.0 * n_missing / n, 2) if n else 0.0,
        n_unique=n_unique,
        date_format=fmt if vtype == "date" else None,
        is_constant=n_unique <= 1,
        is_possible_identifier=(vtype == "identifier") or (bool(_ID_PATTERN.search(name)) and n_unique >= 0.95 * max(len(s), 1)),
        high_missing=(n_missing / n > high_missing_fraction) if n else False,
    )
    if vtype == "continuous" or (vtype in ("ordinal",) and pd.api.types.is_numeric_dtype(series)):
        num = pd.to_numeric(s, errors="coerce") if pd.api.types.is_numeric_dtype(series) else \
            pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")
        num = num.dropna()
        if len(num):
            prof.minimum = float(num.min())
            prof.maximum = float(num.max())
            prof.mean = float(num.mean())
            prof.sd = float(num.std(ddof=1)) if len(num) > 1 else None
            prof.median = float(num.median())
    if vtype == "date":
        d = parse_dates(series, fmt).dropna()
        if len(d):
            prof.minimum = d.min().date().isoformat()
            prof.maximum = d.max().date().isoformat()
    if vtype in ("binary", "categorical", "ordinal"):
        vc = s.value_counts(dropna=True)
        prof.categories = {str(k): int(v) for k, v in vc.iloc[:max_categories].items()}
    return prof


def profile_dataframe(df: pd.DataFrame, overrides: Optional[dict[str, str]] = None,
                      high_missing_fraction: float = 0.20) -> list[VariableProfile]:
    overrides = overrides or {}
    return [profile_variable(df[c], c, overrides.get(c), high_missing_fraction) for c in df.columns]


def profiles_frame(profiles: list[VariableProfile]) -> pd.DataFrame:
    rows = []
    for p in profiles:
        rows.append({
            "variable": p.name,
            "type": p.inferred_type,
            "storage": p.dtype,
            "n_missing": p.n_missing,
            "pct_missing": p.pct_missing,
            "n_unique": p.n_unique,
            "n_categories": len(p.categories) if p.categories else None,
            "min": p.minimum,
            "max": p.maximum,
            "mean": None if p.mean is None else round(p.mean, 3),
            "sd": None if p.sd is None else round(p.sd, 3),
            "flags": ", ".join(f for f, on in (
                ("constant", p.is_constant),
                ("possible identifier", p.is_possible_identifier),
                ("high missingness", p.high_missing),
            ) if on),
        })
    return pd.DataFrame(rows)


def variable_types(df: pd.DataFrame, overrides: Optional[dict[str, str]] = None) -> dict[str, str]:
    overrides = overrides or {}
    out = {}
    for c in df.columns:
        out[c] = overrides.get(c) or infer_type(df[c], c)[0]
    return out


def date_formats(df: pd.DataFrame) -> dict[str, str]:
    out = {}
    for c in df.columns:
        t, fmt = infer_type(df[c], c)
        if t == "date" and fmt:
            out[c] = fmt
    return out


def coerce_binary(series: pd.Series) -> pd.Series:
    """Map common yes/no encodings to 1/0 without altering the source column."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    low = series.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out[low.isin(_BOOL_TRUE)] = 1.0
    out[low.isin(_BOOL_FALSE)] = 0.0
    return out
