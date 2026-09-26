import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from ttf.audit import AnalysisBlockedError, CRITICAL
from ttf.config import CovariateSpec, StudyConfig
from ttf.pipeline import run_analysis, run_core, validate

EM_DASH = "\u2014"


def test_demo_end_to_end(demo):
    df, cfg, _ = demo
    res = run_analysis(df, cfg)
    d = res.dashboard()
    assert d["cohort"]["n_total"] == 915
    assert d["validation"]["Critical"] == 0
    assert 0.4 < d["survival"]["hr"] < 0.9
    assert d["balance"]["max_smd_after"] < 0.1 < d["balance"]["max_smd_before"]
    assert res.sensitivity is not None and len(res.sensitivity) >= 7
    assert res.sensitivity["exploratory"].sum() == 2
    json.dumps(res.to_dict(), default=str)


def test_config_roundtrip(demo):
    _, cfg, _ = demo
    again = StudyConfig.from_json(cfg.to_json())
    assert again.to_dict() == cfg.to_dict()


def test_post_baseline_covariate_blocks(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.covariates.covariates.append(CovariateSpec("response_3m", "categorical", "post_baseline"))
    rep, core = validate(df, c)
    assert rep.blocked
    assert any(i.code == "COV_POST_BASELINE" for i in rep.issues)
    with pytest.raises(AnalysisBlockedError):
        run_analysis(df, c)


def test_name_heuristic_and_unconfirmed_timing(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.covariates.covariates.append(CovariateSpec("response_3m", "categorical", "unknown"))
    rep, _ = validate(df, c)
    codes = {i.code for i in rep.issues}
    assert {"COV_NAME_POST_BASELINE", "COV_TIMING_UNCONFIRMED"} <= codes


def test_outcome_variable_cannot_be_covariate(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.covariates.covariates.append(CovariateSpec("death", "binary", "baseline"))
    rep, _ = validate(df, c)
    assert any(i.code == "COV_RESERVED" for i in rep.issues)


def test_estimand_mismatch_blocks(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.weighting.method = "overlap"
    c.weighting.estimand = "ATE"
    rep, _ = validate(df, c)
    assert any(i.code == "ADJ_ESTIMAND_MISMATCH" and i.severity == CRITICAL for i in rep.issues)


def test_checklist_has_fifteen_checks(demo):
    df, cfg, _ = demo
    rep, _ = validate(df, cfg)
    assert rep.checklist["check"].tolist() == list(range(1, 16))


def test_bootstrap_runs(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.survival.variance = "bootstrap"
    c.survival.n_bootstrap = 20
    c.sensitivity.analyses = []
    res = run_analysis(df, c)
    b = res.bootstrap.ci("log_hr")
    assert res.bootstrap.n_successful == 20
    assert b["exp_lower"] < res.survival.hr()["HR"] < b["exp_upper"]


def test_binary_outcome(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.outcome.type = "binary"
    c.outcome.variable = "death"
    c.outcome.binary_event_value = 1
    c.sensitivity.analyses = []
    res = run_analysis(df, c)
    e = res.point.weighted
    assert -1 < e.rd < 1 and e.rr_lower < e.rr < e.rr_upper


@pytest.mark.parametrize("lang", ["es", "en"])
def test_report_builds_without_em_dash(demo, lang):
    from ttf.reporting.report import build_report

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = c.sensitivity.analyses[:2]
    res = run_analysis(df, c)
    html = build_report(res, lang)
    assert "TARGET" in html and "<img" in html
    text = re.sub(r"<[^>]+>", " ", html)
    assert EM_DASH not in text


def test_exported_python_script_is_valid(demo):
    from ttf.export.scripts import python_script, r_script, stata_script

    _, cfg, _ = demo
    compile(python_script(cfg), "ttf_analysis.py", "exec")
    assert "coxph" in r_script(cfg)
    assert "stcox" in stata_script(cfg)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_exported_r_script_reproduces_engine(demo, tmp_path):
    from ttf.export.scripts import r_script

    df, cfg, path = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    res = run_analysis(df, c)
    (tmp_path / "a.R").write_text(r_script(c, str(path)))
    out = subprocess.run(["Rscript", "a.R"], cwd=tmp_path, capture_output=True, text=True)
    if "there is no package called" in out.stderr:
        pytest.skip("R package 'survival' not available")
    assert out.returncode == 0, out.stderr
    cox = pd.read_csv(tmp_path / "ttf_R_cox.csv")
    hr = res.survival.hr()
    assert cox["HR"][0] == pytest.approx(hr["HR"], rel=1e-5)
    assert cox["lower"][0] == pytest.approx(hr["lower"], rel=1e-5)
    assert cox["ph_global_p"][0] == pytest.approx(res.survival.ph.global_p, rel=1e-3)
    rm = pd.read_csv(tmp_path / "ttf_R_rmst.csv")
    ours = res.survival.rmst
    np.testing.assert_allclose(rm["difference"], [r.difference for r in ours], rtol=1e-6)
    np.testing.assert_allclose(rm["lower"], [r.lower for r in ours], rtol=1e-6)
