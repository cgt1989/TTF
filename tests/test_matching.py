"""Propensity score matching: algorithm, integration in the pipeline, report and exported R script."""

import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from ttf.adjustment.matching import logit, match_on_ps, pooled_sd
from ttf.pipeline import run_analysis, run_core

PS = np.array([0.8, 0.6, 0.75, 0.55, 0.3])
A = np.array([1, 1, 0, 0, 0])


def test_nearest_neighbour_without_replacement():
    m = match_on_ps(PS, A, ratio=1, caliper=None)
    # treated 0 (largest PS) takes comparator 2; treated 1 then takes comparator 3
    np.testing.assert_array_equal(m.weights, [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(m.matched_set, [0, 1, 0, 1, -1])
    assert m.n_treated_matched == 2 and m.n_comparator_matched == 2


def test_order_changes_greedy_matches():
    # processed from the smallest PS, treated 1 takes comparator 3 first and treated 0 still takes comparator 2
    m = match_on_ps(PS, A, ratio=1, caliper=None, order="smallest")
    np.testing.assert_array_equal(m.matched_set, [0, 1, 0, 1, -1])
    ps = np.array([0.7, 0.62, 0.65, 0.3])
    a = np.array([1, 1, 0, 0])
    assert match_on_ps(ps, a, caliper=None, order="largest").matched_set[2] == 0
    assert match_on_ps(ps, a, caliper=None, order="smallest").matched_set[2] == 1


def test_ratio_with_replacement_weights():
    m = match_on_ps(PS, A, ratio=2, caliper=None, replace=True)
    # both treated use comparators 2 and 3; each receives 1/2 + 1/2
    np.testing.assert_allclose(m.weights, [1, 1, 1, 1, 0])
    m3 = match_on_ps(PS, A, ratio=3, caliper=None, replace=True)
    np.testing.assert_allclose(m3.weights[2:], [2 / 3, 2 / 3, 2 / 3])


def test_caliper_excludes_distant_treated():
    lp = logit(PS)
    sd = pooled_sd(lp, A)
    m = match_on_ps(PS, A, ratio=1, caliper=0.25)
    width = 0.25 * sd
    assert m.caliper_width == pytest.approx(width)
    for i in np.flatnonzero(A == 1):
        nearest = np.min(np.abs(lp[A == 0] - lp[i]))
        if nearest > width:
            assert m.weights[i] == 0
    assert m.n_treated_unmatched == int((m.weights[A == 1] == 0).sum())


def _psm(cfg, replace=False, ratio=1):
    c = cfg.copy()
    c.sensitivity.analyses = []
    w = c.weighting
    w.method, w.estimand, w.matching_replacement, w.matching_ratio = "matching", "ATT", replace, ratio
    return c


def test_pipeline_uses_matched_sample(demo):
    df, cfg, _ = demo
    core = run_core(df, _psm(cfg))
    m = core.adjustment.matching
    sv = core.survival
    assert sv.cox.n == m.n_treated_matched + m.n_comparator_matched
    assert "PSM_UNMATCHED_TREATED" in {i.code for i in core.issues}   # 600 treated, 315 comparators, 1:1 without replacement
    ev = sv.events.set_index("strategy")
    assert ev["n_matched"].sum() == sv.cox.n
    assert core.adjustment.balance_summary["max_smd_after"] < core.adjustment.balance_summary["max_smd_before"]
    rep = run_core(df, _psm(cfg, replace=True))
    assert rep.adjustment.matching.n_treated_matched > m.n_treated_matched
    assert "PSM_REPLACEMENT_VARIANCE" in {i.code for i in rep.issues}


@pytest.mark.parametrize("lang,words", [("es", ["emparejamiento por propensity score", "Se emparejaron", "conjunto emparejado"]),
                                        ("en", ["propensity score matching", "were matched to", "clustered by matched set"])])
def test_report_describes_matching(demo, lang, words):
    from ttf.reporting.report import build_report

    df, cfg, _ = demo
    html = build_report(run_analysis(df, _psm(cfg)), lang)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    for w in words:
        assert w in text
    assert "Austin PC. Optimal caliper widths" in text
    assert "—" not in text


def test_matching_as_sensitivity_analysis(demo):
    from ttf.config import SensitivitySpec
    from ttf.sensitivity import run_sensitivity_analyses

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = [SensitivitySpec("PSM", "weighting_method", {"method": "matching"})]
    tab, _ = run_sensitivity_analyses(df, c, run_core(df, c))
    row = tab.iloc[-1]
    assert row["estimand"] == "ATT" and np.isfinite(row["HR"])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
@pytest.mark.parametrize("replace,ratio", [(False, 1), (True, 2)])
def test_r_script_reproduces_matching(demo, tmp_path, replace, ratio):
    from ttf.export.scripts import r_script

    df, cfg, path = demo
    c = _psm(cfg, replace, ratio)
    res = run_analysis(df, c)
    (tmp_path / "a.R").write_text(r_script(c, str(path)))
    out = subprocess.run(["Rscript", "a.R"], cwd=tmp_path, capture_output=True, text=True)
    if "there is no package called" in out.stderr:
        pytest.skip("R package 'survival' not available")
    assert out.returncode == 0, out.stderr
    m = res.adjustment.matching
    assert f"Matched treated: {m.n_treated_matched} of {m.n_treated} ; matched comparators: {m.n_comparator_matched}" in out.stdout
    cox = pd.read_csv(tmp_path / "ttf_R_cox.csv")
    hr = res.survival.hr()
    np.testing.assert_allclose(cox[["HR", "lower", "upper"]].iloc[0], [hr["HR"], hr["lower"], hr["upper"]], rtol=1e-5)
    assert cox["ph_global_p"][0] == pytest.approx(res.survival.ph.global_p, rel=1e-4)
    rm = pd.read_csv(tmp_path / "ttf_R_rmst.csv")
    np.testing.assert_allclose(rm["lower"], [r.lower for r in res.survival.rmst], rtol=1e-6)
