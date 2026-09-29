"""Content of the welcome window, shared by the desktop window and the web interface.

This module depends only on the standard library so that the desktop window can
be shown before the scientific libraries are loaded.
"""

from __future__ import annotations

import base64
import html
import os

from ttf.version import APP_ACRONYM, APP_NAME, VERSION_LABEL

AUTHORS = (
    "Carlos González-Torres",
    "Eva Madrid",
    "Jean-Gabriel Minonzio",
    "Leonel Muñoz",
)
INSTITUTION = "Universidad de Valparaíso"

#: Texts of the window in each language of the interface.
TEXTS = {
    "es": {
        "title": f"Bienvenido a {APP_ACRONYM}",
        "headline": "Emulación de ensayos objetivo con datos observacionales",
        "authors": "AUTORES",
        "code": "Código: github.com/cgt1989/TTF",
        "features": (
            ("Diseño", "Población elegible, tiempo cero, estrategias de tratamiento y desenlace definidos de forma explícita, "
                       "con detección de tiempo inmortal."),
            ("Ajuste", "Clasificación causal de covariables con DAG, propensity score, IPTW, emparejamiento (PSM) y "
                       "ponderación por solapamiento, con balance por SMD y diagnóstico de positividad."),
            ("Supervivencia", "Kaplan-Meier ponderado, Cox con varianza robusta, residuos de Schoenfeld y RMST."),
            ("Validación", "Quince comprobaciones automáticas que detienen el análisis ante problemas críticos."),
            ("Costo-efectividad", "Análisis opcional con desenlaces clínicos: ICER, beneficio monetario neto, PSA y curva de "
                                  "aceptabilidad."),
            ("Informe", "Métodos, resultados e interpretación prudente, con las listas TARGET y CHEERS 2022."),
            ("Exportación", "Scripts reproducibles en Python, R y Stata, código en vivo y figuras en alta calidad."),
        ),
        "dont_show": "No volver a mostrar",
        "enter": "Entrar  →",
        "icon_alt": "Icono de TTF",
    },
    "en": {
        "title": f"Welcome to {APP_ACRONYM}",
        "headline": "Target trial emulation with observational data",
        "authors": "AUTHORS",
        "code": "Code: github.com/cgt1989/TTF",
        "features": (
            ("Design", "Eligible population, time zero, treatment strategies and outcome defined explicitly, "
                       "with detection of immortal time."),
            ("Adjustment", "Causal classification of covariates with a DAG, propensity score, IPTW, matching (PSM) and "
                           "overlap weighting, with SMD balance and positivity diagnostics."),
            ("Survival", "Weighted Kaplan-Meier, Cox model with robust variance, Schoenfeld residuals and RMST."),
            ("Validation", "Fifteen automatic checks that stop the analysis when critical problems are found."),
            ("Cost-effectiveness", "Optional analysis with clinical outcomes: ICER, net monetary benefit, PSA and "
                                   "acceptability curve."),
            ("Report", "Methods, results and cautious interpretation, with the TARGET and CHEERS 2022 checklists."),
            ("Export", "Reproducible scripts in Python, R and Stata, live code and high-quality figures."),
        ),
        "dont_show": "Do not show again",
        "enter": "Enter  →",
        "icon_alt": "TTF icon",
    },
}


def texts(lang: str = "es") -> dict:
    return TEXTS.get(lang, TEXTS["es"])


# Spanish texts under their historical names.
WINDOW_TITLE = TEXTS["es"]["title"]
HEADLINE = TEXTS["es"]["headline"]
CODE_NOTE = TEXTS["es"]["code"]
FEATURES = TEXTS["es"]["features"]
DONT_SHOW = TEXTS["es"]["dont_show"]
ENTER = TEXTS["es"]["enter"]

# Palette of the window (left panel, accents, text).
NAVY = "#16324f"
NAVY_TEXT = "#ffffff"
NAVY_MUTED = "#a9bfd8"
NAVY_ACCENT = "#7fb2e5"
TITLE = "#16324f"
LABEL = "#1f5fa8"
BODY = "#1b1b1b"
RULE = "#d9d9d9"


def asset(name: str) -> str:
    return os.path.join(os.path.dirname(__file__), "assets", name)


ICON_PNG = asset("ttf_icon.png")
ICON_96_PNG = asset("ttf_icon_96.png")
FALP_LOGO_PNG = asset("falp_logo.png")


def _data_uri(path: str) -> str:
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def html_panel(lang: str = "es") -> str:
    """Two-panel welcome card for the web interface (same layout as the desktop window)."""
    e = html.escape
    t = texts(lang)
    authors = "".join(f'<div class="ttfw-author">{e(a)}</div>' for a in AUTHORS)
    feats = "".join(f'<p><span class="ttfw-lab">{e(k)}</span> {e(v)}</p>' for k, v in t["features"])
    logo = (f'<img class="ttfw-logo" src="{_data_uri(FALP_LOGO_PNG)}" alt="Fundación Arturo López Pérez (FALP)">'
            if os.path.exists(FALP_LOGO_PNG) else "")
    return f"""
<style>
.ttfw {{display:flex;min-height:470px;border-radius:10px;overflow:hidden;border:1px solid {RULE};font-family:"Segoe UI",
  -apple-system,Helvetica,Arial,sans-serif}}
.ttfw-left {{background:{NAVY};color:{NAVY_TEXT};width:36%;padding:26px 24px;display:flex;flex-direction:column}}
.ttfw-left img {{width:84px;height:84px;border-radius:14px}}
.ttfw-name {{font-size:44px;font-weight:700;line-height:1.1;margin-top:14px}}
.ttfw-full {{font-size:15px;color:#dbe6f2;margin-top:2px}}
.ttfw-ver {{font-size:14px;color:{NAVY_MUTED};margin:8px 0 22px}}
.ttfw-h {{font-size:13px;font-weight:700;letter-spacing:.08em;color:{NAVY_ACCENT};margin-bottom:6px}}
.ttfw-author {{font-size:15.5px;line-height:1.45}}
.ttfw-inst {{font-size:14px;color:{NAVY_MUTED};margin-top:12px}}
.ttfw-code {{font-size:12px;color:{NAVY_MUTED};margin-top:auto;padding-top:20px}}
.ttfw-right {{background:#fff;color:{BODY};flex:1;padding:26px 28px;display:flex;flex-direction:column}}
.ttfw-title {{font-size:22px;font-weight:700;color:{TITLE};line-height:1.25;padding-bottom:12px;border-bottom:1px solid {RULE}}}
.ttfw-right p {{margin:10px 0 0;font-size:14.5px;line-height:1.45}}
.ttfw-lab {{color:{LABEL};font-weight:700}}
.ttfw-logo {{width:200px;height:auto;margin-top:auto;padding-top:18px;align-self:flex-start;box-sizing:content-box}}
@media (max-width:640px) {{.ttfw {{flex-direction:column}} .ttfw-left {{width:auto}}}}
</style>
<div class="ttfw">
  <div class="ttfw-left">
    <img src="{_data_uri(ICON_96_PNG if os.path.exists(ICON_96_PNG) else ICON_PNG)}" alt="{e(t['icon_alt'])}">
    <div class="ttfw-name">{e(APP_ACRONYM)}</div>
    <div class="ttfw-full">{e(APP_NAME)}</div>
    <div class="ttfw-ver">{e(VERSION_LABEL)}</div>
    <div class="ttfw-h">{e(t['authors'])}</div>
    {authors}
    <div class="ttfw-inst">{e(INSTITUTION)}</div>
    <div class="ttfw-code">{e(t['code'])}</div>
  </div>
  <div class="ttfw-right">
    <div class="ttfw-title">{e(t['headline'])}</div>
    {feats}
    {logo}
  </div>
</div>
"""
