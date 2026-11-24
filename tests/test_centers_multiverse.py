"""Nelson-Aalen, clustered variance, center analyses and multiverse."""

import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from ttf.outcome.cox import fit_cox
from ttf.outcome.survival import nelson_aalen
from ttf.pipeline import run_analysis, run_core


def test_nelson_aalen_matches_r(ref_data):
    s = ref_data[ref_data.x1 == 1]
    ref = {  # survival 3.5-8: survfit(..., weights = w, robust = TRUE) and survfit(...) without weights
        "weighted": ([0.7883965, 1.408288, 2.701537], [0.09893808, 0.1669686, 0.374397]),
        "unweighted": ([0.7734475, 1.36193, 2.51512], [0.09675732, 0.1616111, 0.384343]),
    }
    for key, w in (("weighted", s.w), ("unweighted", None)):
        na = nelson_aalen(s.time, s.ev, w)
        idx = np.isin(na.time, [5, 10, 20])
        np.testing.assert_allclose(na.cumhaz[idx], ref[key][0], rtol=1e-5)
        np.testing.assert_allclose(na.se[idx], ref[key][1], rtol=1e-5)


def test_cluster_robust_cox_and_interaction_match_r(ref_data):
    d = ref_data
    f = fit_cox(d.time, d.ev, d.x1, weights=d.w, cluster=d.st)
    assert f.coef[0] == pytest.approx(0.4236446, rel=1e-6)
    assert f.se[0] == pytest.approx(0.1993753, rel=1e-5)
    X = np.column_stack([d.x1] + [d.x1 * (d.st == k) for k in (1, 2)])
    fi = fit_cox(d.time, d.ev, X, weights=d.w, strata=d.st)
    b, V = fi.coef[1:], fi.var_robust[1:, 1:]
    assert float(b @ np.linalg.solve(V, b)) == pytest.approx(6.112131, rel=1e-5)


def test_center_effects_on_demo(demo):
    from ttf.outcome.centers import center_curves, center_effects

    df, cfg, _ = demo
    core = run_core(df, cfg)
    ce = center_effects(core.adjustment.data, cfg)
    assert ce.n_estimable == 5
    assert 0 <= ce.heterogeneity["I2"] <= 100
    assert ce.interaction["df"] == 4
    assert ce.stratified["lower"] < ce.stratified["HR"] < ce.stratified["upper"]
    cc = center_curves(core.adjustment.data, cfg)
    assert len(cc.centers) == 5 and cc.na_weighted is not None


def test_cluster_option_widens_or_changes_intervals_and_warns(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    base = run_core(df, c).survival
    c.survival.cluster_by_center = True
    core = run_core(df, c)
    assert core.survival.hr()["HR"] == pytest.approx(base.hr()["HR"])
    assert core.survival.hr()["se"] != pytest.approx(base.hr()["se"])
    assert any(i.code == "CENTER_CLUSTER_FEW" for i in core.issues)


def test_multiverse_grid_and_summary(demo):
    from ttf.multiverse import (
        apply_choices,
        dimensions,
        n_specifications,
        run_multiverse,
    )

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    c.multiverse.weighting_methods = ["overlap"]
    c.multiverse.optional_covariates = ["smoking"]
    c.multiverse.horizons = [36]
    assert n_specifications(c) == 8
    assert [d.key for d in dimensions(c)] == ["weighting", "cov:smoking", "horizon"]
    alt = apply_choices(c, {"weighting": "overlap", "cov:smoking": False, "horizon": 36.0})
    assert alt.weighting.estimand == "ATO" and "smoking" not in alt.covariates.names and alt.horizon.max_followup == 36
    r = run_multiverse(df, c)
    assert len(r.table) == 8 and r.table["is_primary"].sum() == 1
    assert (r.table["status"] == "ok").all()
    prim = r.table[r.table["is_primary"]].iloc[0]
    assert prim["HR"] == pytest.approx(run_core(df, c).survival.hr()["HR"])
    assert r.summary["n_estimable"] == 8 and "variance_ratio" in r.summary
    assert set(r.influence["decision"]) >= {"Weighting method"}
    assert any("estimands" in n for n in r.notes)


def test_multiverse_sampling_keeps_primary(demo):
    from ttf.multiverse import run_multiverse

    df, cfg, _ = demo
    c = cfg.copy()
    c.multiverse.weighting_methods = ["iptw", "overlap"]
    c.multiverse.truncations = ["p1_99"]
    c.multiverse.max_specifications = 3
    r = run_multiverse(df, c)
    assert r.sampled and r.n_total == 6 and len(r.table) == 3 and r.table["is_primary"].sum() == 1


@pytest.mark.parametrize("lang", ["es", "en"])
def test_report_with_centers_and_multiverse(demo, lang):
    from ttf.reporting.report import build_report

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    c.survival.cluster_by_center = True
    c.multiverse.enabled = True
    c.multiverse.weighting_methods = ["overlap"]
    c.multiverse.horizons = [36]
    res = run_analysis(df, c)
    html = build_report(res, lang)
    assert html.count("<img") >= 12
    assert ("Multiverso" if lang == "es" else "Multiverse") in html
    assert ("Puntos a la izquierda de 1" if lang == "es" else "Points left of 1") in html
    assert "\u2014" not in re.sub(r"<[^>]+>", " ", html)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_r_script_reproduces_center_analyses_and_clustering(demo, tmp_path):
    from ttf.export.scripts import r_script

    df, cfg, path = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    c.survival.cluster_by_center = True
    res = run_analysis(df, c)
    (tmp_path / "a.R").write_text(r_script(c, str(path)))
    out = subprocess.run(["Rscript", "a.R"], cwd=tmp_path, capture_output=True, text=True)
    if "there is no package called" in out.stderr:
        pytest.skip("R package 'survival' not available")
    assert out.returncode == 0, out.stderr
    cox = pd.read_csv(tmp_path / "ttf_R_cox.csv")
    assert cox["lower"][0] == pytest.approx(res.survival.hr()["lower"], rel=1e-5)
    rm = pd.read_csv(tmp_path / "ttf_R_rmst.csv")
    np.testing.assert_allclose(rm["lower"], [r.lower for r in res.survival.rmst], rtol=1e-6)
    cen = pd.read_csv(tmp_path / "ttf_R_centers.csv")
    ours = res.center_effects.table.set_index("center")
    np.testing.assert_allclose(cen["HR"], ours.loc[cen["center"], "HR"], rtol=1e-5)
