"""Outcome construction: follow-up time, event indicator and censoring mechanisms.

For time-to-event outcomes the follow-up of each individual starts at time
zero and ends at the earliest of: the event, loss to follow-up, the
administrative end of the study, any other censoring rule, the date of last
follow-up, or the end of the time horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue, ProcessingLog
from ttf.config import DAYS_PER_UNIT, StudyConfig
from ttf.data.profiling import coerce_binary, parse_dates
from ttf.design.treatment import _match

EVENT = "event"
REASON_LAST_FU = "last follow-up"
REASON_LOSS = "loss to follow-up"
REASON_ADMIN = "administrative end of study"
REASON_HORIZON = "end of time horizon"
REASON_CENSORED = "censored"


@dataclass
class OutcomeData:
    """Derived outcome columns (aligned with the input index)."""

    time: Optional[pd.Series] = None
    event: Optional[pd.Series] = None
    reason: Optional[pd.Series] = None
    y: Optional[pd.Series] = None
    time_before_horizon: Optional[pd.Series] = None
    invalid: pd.Series = None  # rows whose outcome cannot be computed
    negative: pd.Series = None
    issues: list[Issue] = field(default_factory=list)
    log: ProcessingLog = field(default_factory=ProcessingLog)


def convert_time(values: pd.Series, from_unit: str, to_unit: str) -> pd.Series:
    return values * DAYS_PER_UNIT[from_unit] / DAYS_PER_UNIT[to_unit]


def _event_indicator(df: pd.DataFrame, var: str, value) -> pd.Series:
    s = df[var]
    if value is None:
        b = coerce_binary(s)
        return b
    m = _match(s, value).astype(float)
    m[s.isna()] = np.nan
    return m


def build_outcome(df: pd.DataFrame, config: StudyConfig, t0: Optional[pd.Series]) -> OutcomeData:
    o = config.outcome
    idx = df.index
    out = OutcomeData(invalid=pd.Series(False, index=idx), negative=pd.Series(False, index=idx))
    if o.type == "binary":
        return _binary_outcome(df, config, out)
    if o.type == "continuous":
        return _continuous_outcome(df, config, out)
    if o.input_mode == "precomputed":
        _precomputed_tte(df, config, out)
    else:
        _dates_tte(df, config, t0, out)
    _apply_horizon(config, out)
    return out


# ---------------------------------------------------------------------------
# Time to event from dates
# ---------------------------------------------------------------------------


def _dates_tte(df: pd.DataFrame, config: StudyConfig, t0: Optional[pd.Series], out: OutcomeData) -> None:
    o, c = config.outcome, config.censoring
    fmts = config.data.date_formats
    idx = df.index
    if t0 is None:
        out.issues.append(Issue(CRITICAL, "OUT_NO_T0", "outcome", "Time zero date is required to compute follow-up from dates."))
        out.invalid[:] = True
        return
    if not o.event_date_variable and not o.event_indicator_variable:
        out.issues.append(Issue(CRITICAL, "OUT_UNDEFINED", "outcome", "Neither an event date nor an event indicator was defined."))
        out.invalid[:] = True
        return
    event_date = parse_dates(df[o.event_date_variable], fmts.get(o.event_date_variable)) if o.event_date_variable else \
        pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
    if o.event_indicator_variable:
        ind = _event_indicator(df, o.event_indicator_variable, o.event_indicator_value)
        n_ind_missing = int(ind.isna().sum())
        if n_ind_missing:
            out.issues.append(Issue(CRITICAL, "OUT_INDICATOR_MISSING", "outcome",
                                    f"{n_ind_missing} participants have a missing event indicator.", n_affected=n_ind_missing))
    else:
        ind = event_date.notna().astype(float)
        out.log.add("outcome", "Event indicator derived from the presence of an event date", o.event_date_variable)
    has_event = ind == 1
    if o.event_date_variable:
        n_nodate = int((has_event & event_date.isna()).sum())
        if n_nodate:
            out.issues.append(Issue(CRITICAL, "OUT_EVENT_NO_DATE", "outcome",
                                    f"{n_nodate} participants have an event without an event date.",
                                    recommendation="Correct the source data or exclude these participants explicitly.",
                                    n_affected=n_nodate))
        n_date_noevent = int(((ind == 0) & event_date.notna()).sum())
        if n_date_noevent:
            out.issues.append(Issue(WARNING, "OUT_DATE_NO_EVENT", "outcome",
                                    f"{n_date_noevent} participants have an event date but the event indicator is 0; they are treated as censored.",
                                    n_affected=n_date_noevent))
    else:
        out.issues.append(Issue(CRITICAL, "OUT_NO_EVENT_DATE", "outcome",
                                "An event date variable is required to compute the time to event from dates."))
        out.invalid[:] = True
        return

    # Censoring dates that truncate follow-up (the event is not observed after them).
    trunc: dict[str, pd.Series] = {}
    if c.loss_to_followup_variable:
        trunc[REASON_LOSS] = parse_dates(df[c.loss_to_followup_variable], fmts.get(c.loss_to_followup_variable))
    if c.administrative_end_date:
        trunc[REASON_ADMIN] = pd.Series(pd.Timestamp(c.administrative_end_date), index=idx, dtype="datetime64[ns]")
    for r in c.other_rules:
        if r.variable:
            trunc[r.label or r.variable] = parse_dates(df[r.variable], fmts.get(r.variable))
    last_fu = parse_dates(df[c.last_followup_variable], fmts.get(c.last_followup_variable)) if c.last_followup_variable else None

    if trunc:
        tframe = pd.DataFrame(trunc)
        c_trunc, c_trunc_reason = _earliest(tframe)
    else:
        c_trunc = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
        c_trunc_reason = pd.Series(None, index=idx, dtype=object)

    event_observed = has_event & event_date.notna() & (c_trunc.isna() | (event_date <= c_trunc))
    event_after_censor = has_event & event_date.notna() & c_trunc.notna() & (event_date > c_trunc)
    if event_after_censor.any():
        out.issues.append(Issue(INFORMATION, "OUT_EVENT_AFTER_CENSORING", "outcome",
                                f"{int(event_after_censor.sum())} events occurred after a censoring date and were treated as censored at that date.",
                                n_affected=int(event_after_censor.sum())))
    # Censoring date: earliest of last follow-up and the truncating dates.
    cands = {}
    if last_fu is not None:
        cands[REASON_LAST_FU] = last_fu
    for k, v in trunc.items():
        cands[k] = v
    if cands:
        cens_date, cens_reason = _earliest(pd.DataFrame(cands))
    else:
        cens_date = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
        cens_reason = pd.Series(None, index=idx, dtype=object)

    end = cens_date.where(~event_observed, event_date)
    reason = cens_reason.where(~event_observed, EVENT).astype(object)
    event = event_observed.astype(float)

    if last_fu is not None:
        inconsistent = event_observed & last_fu.notna() & (last_fu < event_date)
        if inconsistent.any():
            out.issues.append(Issue(WARNING, "OUT_LASTFU_BEFORE_EVENT", "outcome",
                                    f"{int(inconsistent.sum())} participants have a last follow-up date earlier than the event date.",
                                    recommendation="Check the source data; the event date was used as the end of follow-up.",
                                    n_affected=int(inconsistent.sum())))
    no_end = end.isna() & ind.notna()
    if no_end.any():
        out.issues.append(Issue(CRITICAL, "OUT_NO_END_DATE", "outcome",
                                f"{int(no_end.sum())} participants without an event have no censoring date.",
                                recommendation="Define the last follow-up date or an administrative end of study.",
                                n_affected=int(no_end.sum())))
    days = (end - t0).dt.total_seconds() / 86400.0
    time = convert_time(days, "days", config.outcome.time_unit)
    out.time, out.event, out.reason = time, event, reason
    out.invalid = time.isna() | event.isna() | ind.isna()
    out.log.add("outcome", "Follow-up time derived", f"ttf_time = (end of follow-up date - time zero) in {o.time_unit}",
                int(time.notna().sum()), "ttf_time")
    out.log.add("outcome", "Event indicator derived", "ttf_event = 1 if the event occurred before any censoring date",
                int(event.sum()), "ttf_event")
    _check_negative(config, out)


def _earliest(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Earliest date across columns and the name of the column that provides it (ties: first column)."""
    earliest = frame.min(axis=1)
    filled = frame.fillna(pd.Timestamp.max)
    reason = filled.idxmin(axis=1).astype(object).where(earliest.notna(), None)
    return earliest, reason


def _precomputed_tte(df: pd.DataFrame, config: StudyConfig, out: OutcomeData) -> None:
    o = config.outcome
    if not o.time_variable or not o.event_indicator_variable:
        out.issues.append(Issue(CRITICAL, "OUT_UNDEFINED", "outcome", "Both the follow-up time and the event indicator variables are required."))
        out.invalid[:] = True
        return
    raw = pd.to_numeric(df[o.time_variable], errors="coerce")
    time = convert_time(raw, o.time_variable_unit, o.time_unit)
    ind = _event_indicator(df, o.event_indicator_variable, o.event_indicator_value)
    out.time = time
    out.event = ind
    out.reason = pd.Series(np.where(ind == 1, EVENT, REASON_CENSORED), index=df.index, dtype=object)
    out.invalid = time.isna() | ind.isna()
    if out.invalid.any():
        out.issues.append(Issue(CRITICAL, "OUT_MISSING", "outcome",
                                f"{int(out.invalid.sum())} participants have missing follow-up time or event status.",
                                n_affected=int(out.invalid.sum())))
    out.issues.append(Issue(INFORMATION, "OUT_PRECOMPUTED", "outcome",
                            f"Follow-up time taken from '{o.time_variable}'. The software cannot verify that it is measured from time zero.",
                            recommendation="Confirm that the time variable starts at time zero for every participant."))
    out.log.add("outcome", "Follow-up time taken from precomputed variable",
                f"ttf_time = {o.time_variable} converted from {o.time_variable_unit} to {o.time_unit}", int(time.notna().sum()), "ttf_time")
    out.log.add("outcome", "Event indicator", f"ttf_event = 1 if {o.event_indicator_variable} == {o.event_indicator_value}",
                int((ind == 1).sum()), "ttf_event")
    _check_negative(config, out)


def _check_negative(config: StudyConfig, out: OutcomeData) -> None:
    neg = (out.time < 0).fillna(False)
    out.negative = neg
    if neg.any():
        n = int(neg.sum())
        if config.outcome.negative_time_handling == "exclude":
            out.issues.append(Issue(WARNING, "OUT_NEGATIVE_TIME_EXCLUDED", "outcome",
                                    f"{n} participants with negative follow-up were excluded (explicit user decision).",
                                    n_affected=n))
            out.log.add("outcome", "Participants with negative follow-up excluded", "negative_time_handling = exclude", n)
        else:
            out.issues.append(Issue(CRITICAL, "OUT_NEGATIVE_TIME", "outcome",
                                    f"{n} participants have negative follow-up (end of follow-up before time zero).",
                                    recommendation="Correct the dates, exclude these participants with an explicit criterion, "
                                                   "or choose 'exclude' as the handling of negative times.",
                                    n_affected=n))
    zero = (out.time == 0).fillna(False)
    if zero.any():
        out.issues.append(Issue(INFORMATION, "OUT_ZERO_TIME", "outcome",
                                f"{int(zero.sum())} participants have zero follow-up time (end of follow-up on the day of time zero).",
                                n_affected=int(zero.sum())))


def _apply_horizon(config: StudyConfig, out: OutcomeData) -> None:
    h = config.horizon.max_followup
    if out.time is None:
        return
    out.time_before_horizon = out.time.copy()
    if h is None or h <= 0:
        return
    beyond = (out.time > h).fillna(False)
    n_events_beyond = int((beyond & (out.event == 1)).sum())
    out.time = out.time.where(~beyond, float(h))
    out.event = out.event.where(~beyond, 0.0)
    out.reason = out.reason.where(~beyond, REASON_HORIZON)
    out.log.add("outcome", "Administrative censoring at the time horizon",
                f"follow-up truncated at {h:g} {config.outcome.time_unit}; {n_events_beyond} later events not counted",
                int(beyond.sum()))


# ---------------------------------------------------------------------------
# Binary and continuous outcomes
# ---------------------------------------------------------------------------


def _binary_outcome(df: pd.DataFrame, config: StudyConfig, out: OutcomeData) -> OutcomeData:
    o = config.outcome
    if not o.variable:
        out.issues.append(Issue(CRITICAL, "OUT_UNDEFINED", "outcome", "The outcome variable is not defined."))
        out.invalid[:] = True
        return out
    s = df[o.variable]
    y = _match(s, o.binary_event_value).astype(float)
    y[s.isna()] = np.nan
    out.y = y
    out.invalid = y.isna()
    if out.invalid.any():
        out.issues.append(Issue(WARNING, "OUT_MISSING", "outcome",
                                f"{int(out.invalid.sum())} participants have a missing outcome and are excluded (complete-case analysis).",
                                recommendation="Missing outcomes can bias the estimate if missingness depends on treatment and prognosis.",
                                n_affected=int(out.invalid.sum())))
    out.log.add("outcome", "Binary outcome derived", f"ttf_y = 1 if {o.variable} == {o.binary_event_value}", int((y == 1).sum()), "ttf_y")
    return out


def _continuous_outcome(df: pd.DataFrame, config: StudyConfig, out: OutcomeData) -> OutcomeData:
    o = config.outcome
    if not o.variable:
        out.issues.append(Issue(CRITICAL, "OUT_UNDEFINED", "outcome", "The outcome variable is not defined."))
        out.invalid[:] = True
        return out
    y = pd.to_numeric(df[o.variable], errors="coerce")
    out.y = y
    out.invalid = y.isna()
    if out.invalid.any():
        out.issues.append(Issue(WARNING, "OUT_MISSING", "outcome",
                                f"{int(out.invalid.sum())} participants have a missing outcome and are excluded (complete-case analysis).",
                                n_affected=int(out.invalid.sum())))
    out.log.add("outcome", "Continuous outcome", f"ttf_y = {o.variable}", int(y.notna().sum()), "ttf_y")
    return out


def censoring_table(time: pd.Series, event: pd.Series, reason: pd.Series, treat: pd.Series,
                    labels: tuple[str, str]) -> pd.DataFrame:
    """Counts of events and of each censoring mechanism, overall and by strategy."""
    rows = []
    groups = [("Overall", pd.Series(True, index=reason.index)),
              (labels[0], treat == 1), (labels[1], treat == 0)]
    reasons = [EVENT] + sorted(r for r in reason.dropna().unique() if r != EVENT)
    for r in reasons:
        row = {"End of follow-up": r if r != EVENT else "Event"}
        for g, m in groups:
            n = int(m.sum())
            k = int(((reason == r) & m).sum())
            row[g] = f"{k} ({100 * k / n:.1f}%)" if n else "0"
        rows.append(row)
    total = {"End of follow-up": "Total"}
    for g, m in groups:
        total[g] = str(int(m.sum()))
    rows.append(total)
    return pd.DataFrame(rows)
