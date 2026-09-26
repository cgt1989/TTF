"""Bilingual interface texts: engine messages, validation tables, report and welcome window."""

import copy
import pickle

import pytest

from ttf.audit import issues_frame
from ttf.i18n import Text, join, loc, localize_frame, tr


def test_text_keeps_both_languages():
    t = tr("Hello", "Hola")
    assert t == "Hello" and loc(t, "es") == "Hola" and loc(t, "en") == "Hello"
    assert pickle.loads(pickle.dumps(t)).es == "Hola"
    assert copy.deepcopy(t).es == "Hola"
    assert loc("plain", "es") == "plain"
    j = join(" | ", [tr("a", "b"), "c"])
    assert isinstance(j, Text) and j == "a | c" and j.es == "b | c"


def test_every_demo_issue_has_a_spanish_message(demo):
    from ttf.pipeline import run_core
    from ttf.validation import make_report

    df, cfg, _ = demo
    core = run_core(df, cfg)
    rep = make_report(core.issues, core.evaluated, cfg)
    assert rep.issues
    for i in rep.issues:
        assert isinstance(i.message, Text), i.code
        assert i.message.es != str(i.message), i.code
    es = issues_frame(rep.issues, "es")
    assert list(es.columns)[:3] == ["Gravedad", "Código", "Etapa"]
    assert set(es["Gravedad"]) <= {"Crítico", "Advertencia", "Información"}
    en = issues_frame(rep.issues, "en")
    assert list(en.columns)[:3] == ["severity", "code", "step"]
    chk = rep.checklist_frame("es")
    assert chk["Comprobación"].iloc[0] == "Tratamiento y comparador definidos y presentes"
    assert "participantes" in " ".join(chk["Mensajes"])


def test_localize_frame_translates_headers_and_values():
    import pandas as pd

    df = pd.DataFrame({"group": ["Treatment", "Overall"], "n": [1, 2], "95% CI": ["0.5 to 0.8", ""]})
    out = localize_frame(df, "es")
    assert list(out.columns) == ["Grupo", "n", "IC 95%"]
    assert out["Grupo"].tolist() == ["Tratamiento", "Total"]
    assert out["IC 95%"].iloc[0] == "0.5 a 0.8"
    assert localize_frame(df, "en") is df


@pytest.mark.parametrize("lang,expected,absent", [
    ("es", "participantes elegibles recibieron otras estrategias", "eligible participants received other strategies"),
    ("en", "eligible participants received other strategies", "participantes elegibles recibieron otras estrategias"),
])
def test_report_validation_log_follows_report_language(demo, lang, expected, absent):
    from ttf.pipeline import run_analysis
    from ttf.reporting.report import build_report

    df, cfg, _ = demo
    c = cfg.copy()
    c.sensitivity.analyses = []
    html = build_report(run_analysis(df, c), lang)
    assert expected in html
    assert absent not in html


def test_welcome_texts_in_both_languages():
    from ttf import welcome

    assert welcome.texts("en")["title"] == "Welcome to TTF"
    assert welcome.texts("es")["title"] == "Bienvenido a TTF"
    assert "AUTHORS" in welcome.html_panel("en") and "AUTORES" in welcome.html_panel("es")
    assert len(welcome.texts("en")["features"]) == len(welcome.texts("es")["features"])


def test_language_preference_is_saved(tmp_path, monkeypatch):
    from ttf import settings

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert settings.language() == "es"
    settings.save(language="en")
    assert settings.language() == "en"
    settings.save(language="xx")
    assert settings.language() == "es"
