"""Data import. The loaded data frame is treated as read-only by every layer."""

from __future__ import annotations

import hashlib
import io
import os
from typing import BinaryIO, Optional, Union

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")
PLANNED_EXTENSIONS = (".sav", ".dta", ".parquet")


def file_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_data(source: Union[str, os.PathLike, bytes, BinaryIO], filename: Optional[str] = None,
              sheet: Optional[str] = None, **read_kwargs) -> tuple[pd.DataFrame, dict]:
    """Load a CSV or XLSX file.

    Returns the data frame and a metadata dictionary (file name, SHA-256 hash,
    dimensions) that is stored in the configuration for traceability.
    """
    if isinstance(source, (str, os.PathLike)):
        filename = filename or os.path.basename(str(source))
        with open(source, "rb") as fh:
            content = fh.read()
    elif isinstance(source, bytes):
        content = source
    else:
        content = source.read()
    if not filename:
        raise ValueError("A file name is required to determine the file format.")
    ext = os.path.splitext(filename)[1].lower()
    buffer = io.BytesIO(content)
    if ext == ".csv":
        df = _read_csv(buffer, **read_kwargs)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(buffer, sheet_name=sheet or 0, **read_kwargs)
    elif ext in PLANNED_EXTENSIONS:
        raise NotImplementedError(f"Format {ext} is planned for a future version. Please export the data to CSV or XLSX.")
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicated column names: {dups}")
    meta = {
        "filename": filename,
        "sha256": file_sha256(content),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "sheet": sheet,
    }
    return df, meta


def _read_csv(buffer: io.BytesIO, **kwargs) -> pd.DataFrame:
    if "sep" in kwargs:
        return pd.read_csv(buffer, **kwargs)
    # Detect ';' separated files (frequent with European locale exports).
    head = buffer.getvalue()[:4096].decode("utf-8", errors="ignore")
    first = head.splitlines()[0] if head else ""
    if first.count(";") > first.count(","):
        # Semicolon-separated exports usually use the decimal comma.
        kwargs.setdefault("decimal", ",")
        sep = ";"
    else:
        sep = ","
    buffer.seek(0)
    return pd.read_csv(buffer, sep=sep, **kwargs)
