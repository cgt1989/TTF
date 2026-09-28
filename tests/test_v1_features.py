"""Version 1.0.0: covariate classification and DAG, PS overlap, Kaplan-Meier by subgroup, figure export and live code."""

import io
import re

import numpy as np
import pandas as pd
import pytest

from ttf.config import ExcludedVariable
from ttf.data.profiling import variable_types
from ttf.design.time_zero import classifiable_variables, unclassified_variables
from ttf.pipeline import run_analysis, run_core
from ttf.reporting import figures as F


def _codes(core):
    return {i.code for i in core.issues}


def test_demo_classifies_every_variable(demo):
    df, cfg, _ = demo
    vt = variable_types(df, cfg.data.variable_types)
    avail = classifiable_variables(df.columns, cfg, vt)
    assert cfg.treatment.variable not in avail and cfg.outcome.event_indicator_variable not in avail
    assert set(avail) == set(cfg.covariates.names) | set(cfg.covariates.excluded_names)
    assert unclassified_variables(df.columns, cfg, vt) == []
    assert "COV_UNCLASSIFIED" not in _codes(run_core(df, cfg))


def test_unclassified_and_conflicting_variables_are_flagged(demo):
    df, cfg, _ = demo
    c = cfg.copy()
    c.covariates.excluded = [e for e in c.covariates.excluded if e.name != "response_3m"]
    c.covariates.excluded.append(ExcludedVariable("age", "not_confounder"))
    core = run_core(df, c)
    iss = {i.code: i for i in core.issues}
    assert iss["COV_UNCLASSIFIED"].n_affected == 1 and "response_3m" in iss["COV_UNCLASSIFIED"].message
    assert "COV_CONFLICTING_CLASSIFICATION" in iss
    assert not core.blocked


def test_classification_survives_json_round_trip(demo):
    from ttf.config import StudyConfig

    _, cfg, _ = demo
    back = StudyConfig.from_json(cfg.to_json())
    assert [(e.name, e.reason, e.note) for e in back.covariates.excluded] == \
           [(e.name, e.reason, e.note) for e in cfg.covariates.excluded]


@pytest.mark.parametrize("lang", ["es", "en"])
def test_dag_plot_places_declared_roles(lang):
    fig = F.dag_plot("A", "Y", ["age", "sex"], [("z", "instrument"), ("m", "mediator"), ("c", "collider"), ("p", "post_treatment"),
                                                 ("x", "")], lang)
    texts = [t.get_text() for t in fig.axes[0].texts]
    for label in ("I  A", "O  Y", "age", "sex", "Z  z", "M  m", "C  c", "P  p", "x"):
        assert label in texts
    arrows = [c for c in fig.axes[0].get_children() if type(c).__name__ == "Annotation"]
    assert len(arrows) == 1 + 2 * 2 + 1 + 2 + 2 + 1          # I->O, adjustment, Z, M, C, P
    F.to_bytes(fig)


def test_ps_overlap_densities_integrate_to_one():
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.5, 400)
    ps = np.clip(rng.beta(2 + a, 3 - a), 0.01, 0.99)
    grid = np.linspace(0, 1, 400)
    d = F._wkde(ps[a == 1], None, grid)
    assert np.trapezoid(d, grid) == pytest.approx(1, abs=0.05)
    dw = F._wkde(ps, np.where(a == 1, 0.0, 1.0), grid)       # zero weights drop participants
    np.testing.assert_allclose(dw, F._wkde(ps[a == 0], None, grid))
    fig = F.ps_overlap(ps, a, ("T", "C"), np.ones_like(ps), "es")
    assert len(fig.axes) == 2


def test_subgroup_labels_numeric_and_categorical():
    from ttf.outcome.centers import subgroup_labels

    s = pd.Series(np.arange(100, dtype=float))
    lab, order = subgroup_labels(s, [30, 60])
    assert order == ["< 30", "[30, 60)", "≥ 60"]
    assert lab.value_counts().reindex(order).tolist() == [30, 30, 40]
    lab, order = subgroup_labels(s, None, 4)
    assert len(order) == 4 and lab.value_counts().max() - lab.value_counts().min() <= 1
    lab, order = subgroup_labels(pd.Series(["F", "M", None, "F"]))
    assert order == ["F", "M"] and lab.isna().sum() == 1


def test_subgroup_curves_reproduce_restricted_kaplan_meier(demo):
    from ttf.outcome.centers import subgroup_curves
    from ttf.outcome.survival import kaplan_meier

    df, cfg, _ = demo
    c = cfg.copy()
    c.weighting.method = "none"
    data = run_core(df, c).adjustment.data
    cur = subgroup_curves(data, c, "sex")
    assert cur is not None
    sub = data[(data["sex"].astype(str) == "Female") & (data["ttf_treat"] == 1)]
    km = kaplan_meier(sub["ttf_time"].to_numpy(), sub["ttf_event"].to_numpy())
    lt = c.treatment.treated_label or str(c.treatment.treated_level)
    got = cur.km["Female"][lt]
    np.testing.assert_allclose(got.surv, km.surv)
    np.testing.assert_allclose(got.time, km.time)
    assert cur.km_weighted is None and cur.centers == ["Female", "Male"]


def test_report_includes_v1_figures(demo):
    from ttf.reporting.report import build_report, figure_set

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    c.survival.km_subgroup_variable = "age"
    c.survival.km_subgroup_cutpoints = [65]
    res = run_analysis(df, c)
    figs = figure_set(res, "es")
    assert {"dag", "ps_overlap", "km_subgroup"} <= set(figs)
    html = build_report(res, "es", figs)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    for w in ("Clasificación causal de las variables", "Solapamiento del propensity score", "Curvas de Kaplan-Meier por subgrupos de age",
              "El balance estadístico no demuestra", "VanderWeele TJ. Principles of confounder selection", "Guardar como PDF",
              "Variable posterior al tratamiento"):
        assert w in text, w
    assert "—" not in text
    assert "@media print" in html and ".print{display:none}" in html


@pytest.mark.parametrize("fmt,magic", [("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml"), ("tiff", b"II*\x00"),
                                       ("jpeg", b"\xff\xd8")])
def test_figure_export_formats(fmt, magic):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    out = F.to_bytes(fig, fmt, 300)
    assert out.startswith(magic)


def test_figure_resolution_follows_dpi():
    import matplotlib.pyplot as plt
    from PIL import Image

    sizes = []
    for dpi in (150, 600):
        fig, ax = plt.subplots(figsize=(2, 1))
        ax.set_axis_off()
        sizes.append(Image.open(io.BytesIO(F.to_bytes(fig, "png", dpi))).size[0])
    assert sizes[1] == pytest.approx(4 * sizes[0], rel=0.05)


def test_live_code_sections(demo):
    from ttf.export.live import sections, step_code
    from ttf.export.scripts import r_script, stata_script

    _, cfg, _ = demo
    assert sorted(sections(r_script(cfg), "#")) == list(range(9))
    assert sorted(sections(stata_script(cfg), "*")) == list(range(7))
    cov = step_code(cfg, "covariates", "r")
    assert cov.startswith("# ---- 4. Propensity score") and "glm(" in cov
    assert "Not used: response_3m (post-treatment variable)" in cov
    assert "read.csv" in step_code(cfg, "data", "r") and "ttf_date <- function" not in step_code(cfg, "data", "r")
    assert "stcox" in step_code(cfg, "survival", "stata")
    py = step_code(cfg, "weighting", "python")
    compile(py, "<panel>", "exec")
    assert "CONFIG['weighting']" in py
    assert step_code(cfg, "sensitivity", "r") == r_script(cfg)
