"""Smoke test of the Streamlit interface: every step renders without exceptions in both languages."""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
STEPS = ["guide", "data", "population", "time_zero", "treatment", "outcome", "covariates", "propensity_score", "weighting",
         "diagnostics", "survival", "sensitivity", "multiverse", "report", "dashboard"]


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
