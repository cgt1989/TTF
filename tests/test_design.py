import numpy as np
import pandas as pd
import pytest

from ttf.audit import CRITICAL
from ttf.config import (CensoringConfig, Criterion, HorizonConfig, OutcomeConfig, PopulationConfig, StudyConfig,
                        TimeZeroConfig, TreatmentConfig)
from ttf.design.cohort import build_cohort
from ttf.design.population import apply_population


def _df():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "age": [17, 30, 45, np.nan, 60, 70],
        "prior": ["No", "Yes", "No", "No", None, "No"],
        "arm": ["A", "B", "A", "B", "A", "C"],
        "t0": ["2020-01-01"] * 6,
        "start": ["2020-01-01", "2020-01-01", "2020-02-15", "2020-01-01", "2020-01-01", "2020-01-01"],
        "death": ["2020-03-01", None, "2021-06-01", "2019-12-01", None, "2020-05-01"],
        "last": ["2020-03-01", "2020-12-31", "2020-06-01", "2020-06-01", "2021-12-31", "2020-05-01"],
        "loss": [None, "2020-06-30", None, None, None, None],
    })


def _cfg(**kw):
    c = StudyConfig(
        data=__import__("ttf.config", fromlist=["DataSourceConfig"]).DataSourceConfig(
            id_variable="id", date_formats={v: "%Y-%m-%d" for v in ("t0", "start", "death", "last", "loss")}),
        time_zero=TimeZeroConfig("treatment_start", "t0"),
        treatment=TreatmentConfig("arm", "A", "B", "A", "B"),
        outcome=OutcomeConfig(event_date_variable="death", time_unit="days"),
        censoring=CensoringConfig(last_followup_variable="last", loss_to_followup_variable="loss"),
    )
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_inclusion_and_exclusion_with_missing_values():
    df = _df()
    pop = PopulationConfig([Criterion("age", ">=", 18, "inclusion"), Criterion("prior", "==", "Yes", "exclusion")])
    res = apply_population(df, pop, {"age": "continuous", "prior": "binary"})
    # age 17 excluded, missing age excluded (inclusion), prior == Yes excluded, missing prior retained
    assert res.mask.tolist() == [False, False, True, False, True, True]
    assert [f.n_excluded for f in res.flow] == [2, 1]
    codes = {i.code for i in res.issues}
    assert {"POP_MISSING_INCLUSION", "POP_MISSING_EXCLUSION"} <= codes


def test_original_data_not_modified():
    df = _df()
    before = df.copy()
    build_cohort(df, _cfg())
    pd.testing.assert_frame_equal(df, before)


def test_negative_time_blocks_by_default_and_can_be_excluded():
    df = _df()
    c = build_cohort(df, _cfg())
    assert any(i.code == "OUT_NEGATIVE_TIME" and i.severity == CRITICAL for i in c.issues)
    cfg = _cfg()
    cfg.outcome.negative_time_handling = "exclude"
    c2 = build_cohort(df, cfg)
    assert (c2.data["ttf_time"] >= 0).all()
    assert any(f.label.startswith("Negative follow-up") for f in c2.flow)


def test_time_and_censoring_construction():
    cfg = _cfg()
    cfg.outcome.negative_time_handling = "exclude"
    c = build_cohort(_df(), cfg)
    d = c.data.set_index("id")
    # id 1: death on 2020-03-01 -> 60 days, event
    assert d.loc[1, "ttf_time"] == 60 and d.loc[1, "ttf_event"] == 1
    # id 2: lost 2020-06-30 before last follow-up -> censored at loss
    assert d.loc[2, "ttf_event"] == 0 and d.loc[2, "ttf_end_reason"] == "loss to follow-up"
    assert d.loc[2, "ttf_time"] == 181
    # id 3: death after last follow-up (inconsistent) is still the end of follow-up, with a warning
    assert d.loc[3, "ttf_event"] == 1
    assert any(i.code == "OUT_LASTFU_BEFORE_EVENT" for i in c.issues)
    # arm C is not part of the comparison
    assert 6 not in d.index


def test_horizon_applies_administrative_censoring():
    cfg = _cfg(horizon=HorizonConfig(max_followup=100))
    cfg.outcome.negative_time_handling = "exclude"
    d = build_cohort(_df(), cfg).data.set_index("id")
    assert d["ttf_time"].max() <= 100
    assert d.loc[3, "ttf_event"] == 0 and d.loc[3, "ttf_end_reason"] == "end of time horizon"


def test_immortal_time_is_critical():
    cfg = _cfg()
    cfg.treatment.start_date_variable = "start"
    cfg.outcome.negative_time_handling = "exclude"
    c = build_cohort(_df(), cfg)
    assert any(i.code == "T0_IMMORTAL_TIME" and i.severity == CRITICAL for i in c.issues)


def test_duplicated_identifiers_are_critical():
    df = _df()
    df.loc[1, "id"] = 1
    c = build_cohort(df, _cfg())
    assert any(i.code == "DATA_DUPLICATE_ID" and i.severity == CRITICAL for i in c.issues)
