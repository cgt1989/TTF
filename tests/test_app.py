"""Smoke test of the Streamlit interface: every step renders without exceptions in both languages."""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
STEPS = ["guide", "data", "population", "time_zero", "treatment", "outcome", "covariates", "propensity_score", "weighting",
         "diagnostics", "survival", "sensitivity", "multiverse", "economics", "report", "dashboard"]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("TTF_WELCOME_SHOWN", "1")
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def _headings(at) -> str:
    return " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("lang,guide_title", [("es", "Paso 0 · Cómo preparar tus datos"),
                                               ("en", "Step 0 · How to prepare your data")])
def test_every_step_renders(app, lang, guide_title):
    at = app
    if lang != "es":
        at.selectbox(key="lang").set_value(lang).run()
    assert not at.exception
    assert at.session_state["nav"] == "guide"
    assert guide_title in _headings(at)
    assert "carlos.gonzalezt@postgrado.uv.cl" in " ".join(i.value for i in at.info)
    at.sidebar.radio(key="nav").set_value("data").run()
    at.button(key="load_demo").click().run()
    for step in STEPS:
        at.sidebar.radio(key="nav").set_value(step).run()
        assert not at.exception, (step, [e.value for e in at.exception])
        assert at.session_state["nav"] == step


def test_code_panel_follows_steps(app):
    at = app
    at.sidebar.radio(key="nav").set_value("data").run()
    at.button(key="load_demo").click().run()
    at.toggle(key="show_code").set_value(True).run()
    for step, fragment in (("population", "Eligibility criteria"), ("covariates", "Propensity score"), ("weighting", "Weights")):
        at.sidebar.radio(key="nav").set_value(step).run()
        assert not at.exception, [e.value for e in at.exception]
        assert any(fragment in c.value for c in at.code), step
    at.radio(key="code_lang").set_value("python").run()
    assert any("CONFIG['weighting']" in c.value for c in at.code)


def test_covariate_classification_gates_next_step(app):
    at = app
    at.sidebar.radio(key="nav").set_value("data").run()
    at.button(key="load_demo").click().run()
    at.sidebar.radio(key="nav").set_value("covariates").run()
    assert not at.button(key="next_step").disabled
    at.session_state["cfg"].covariates.excluded = at.session_state["cfg"].covariates.excluded[:1]
    at.session_state["cls_ver"] = 99
    at.run()
    assert at.button(key="next_step").disabled
    at.button(key="cls_rest").click().run()
    assert not at.exception
    assert not at.button(key="next_step").disabled


@pytest.mark.parametrize("lang", ["es", "en"])
def test_cost_effectiveness_step(app, lang):
    at = app
    if lang != "es":
        at.selectbox(key="lang").set_value(lang).run()
    at.sidebar.radio(key="nav").set_value("data").run()
    at.button(key="load_demo").click().run()
    at.sidebar.radio(key="nav").set_value("economics").run()
    assert not at.exception
    at.toggle(key="cea_enabled").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    for sub in ("perspective", "horizon", "currency", "costs", "measure", "estimation", "base", "sensitivity", "psa", "results", "report"):
        at.radio(key="cea_sub").set_value(sub).run()
        assert not at.exception, (sub, [e.value for e in at.exception])
    assert not any(e.value for e in at.error), [e.value for e in at.error]
    at.sidebar.radio(key="nav").set_value("report").run()
    assert not at.exception


def test_currency_defaults_to_dollars_and_switch_asks_for_the_rate(app):
    at = app
    at.selectbox(key="lang").set_value("en").run()
    at.sidebar.radio(key="nav").set_value("data").run()
    at.button(key="load_demo").click().run()
    at.sidebar.radio(key="nav").set_value("economics").run()
    at.toggle(key="cea_enabled").set_value(True).run()
    at.radio(key="cea_sub").set_value("currency").run()
    assert at.selectbox(key="cea_cur").value == "USD"
    at.selectbox(key="cea_cur").set_value("CLP").run()
    assert not at.exception, [e.value for e in at.exception]
    s = at.session_state["cfg"].economics.analysis_settings
    assert s.currency == "CLP"
    assert [(c.currency, c.rate) for c in s.conversions] == [("USD", None)]
    assert any("exchange rate to CLP" in w.value for w in at.warning)
