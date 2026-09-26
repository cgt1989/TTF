"""Audit trail primitives: validation issues and the processing log.

Every transformation of the data and every automatic check produces a record
that is kept with the results. Nothing is changed silently.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

CRITICAL = "Critical"
WARNING = "Warning"
INFORMATION = "Information"
SEVERITY_ORDER = {CRITICAL: 0, WARNING: 1, INFORMATION: 2}

#: Wizard step to which each validation issue belongs (used for the sidebar status).
STEPS = (
    "data",
    "population",
    "time_zero",
    "treatment",
    "outcome",
    "covariates",
    "propensity_score",
    "weighting",
    "diagnostics",
    "survival",
    "sensitivity",
    "report",
)


@dataclass
class Issue:
    severity: str
    code: str
    step: str
    message: str
    detail: str = ""
    recommendation: str = ""
    n_affected: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LogEntry:
    stage: str
    action: str
    detail: str = ""
    n_affected: Optional[int] = None
    new_variable: Optional[str] = None
    timestamp: str = field(default_factory=lambda: _dt.datetime.now().isoformat(timespec="seconds"))


class ProcessingLog:
    """Ordered record of data transformations and analytical decisions."""

    def __init__(self) -> None:
        self.entries: list[LogEntry] = []

    def add(self, stage: str, action: str, detail: str = "", n_affected: Optional[int] = None,
            new_variable: Optional[str] = None) -> None:
        self.entries.append(LogEntry(stage, action, detail, n_affected, new_variable))

    def extend(self, other: "ProcessingLog") -> None:
        self.entries.extend(other.entries)

    def to_records(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.entries]

    def to_frame(self, lang: str = "en"):
        """The log as a table; bilingual details are resolved in ``lang``."""
        import pandas as pd

        from ttf.i18n import loc

        cols = ["stage", "action", "detail", "n_affected", "new_variable", "timestamp"]
        rows = [{**r, "detail": loc(e.detail, lang)} for r, e in zip(self.to_records(), self.entries)]
        return pd.DataFrame(rows, columns=cols)

    def __len__(self) -> int:
        return len(self.entries)


def sort_issues(issues: list[Issue]) -> list[Issue]:
    return sorted(issues, key=lambda i: (SEVERITY_ORDER.get(i.severity, 9), STEPS.index(i.step) if i.step in STEPS else 99))


def has_critical(issues: list[Issue]) -> bool:
    return any(i.severity == CRITICAL for i in issues)


def issues_frame(issues: list[Issue], lang: str = "en"):
    """Issues as a table; with ``lang='es'`` texts, severities, stages and headers are in Spanish."""
    import pandas as pd

    from ttf.i18n import localize_frame, localize_issues

    cols = ["severity", "code", "step", "message", "detail", "recommendation", "n_affected"]
    return localize_frame(pd.DataFrame(localize_issues(sort_issues(issues), lang), columns=cols), lang)


class AnalysisBlockedError(RuntimeError):
    """Raised when the analysis cannot run because critical problems exist."""

    def __init__(self, issues: list[Issue]):
        self.issues = [i for i in issues if i.severity == CRITICAL]
        msg = "; ".join(f"[{i.code}] {i.message}" for i in self.issues)
        super().__init__(f"Analysis blocked by critical problems: {msg}")
