"""Content of the welcome window, shared by the desktop window and the web interface.

This module depends only on the standard library so that the desktop window can
be shown before the scientific libraries are loaded.
"""

from __future__ import annotations

import base64
import html
import os

from ttf.version import APP_ACRONYM, APP_NAME, __version__

WINDOW_TITLE = f"Bienvenido a {APP_ACRONYM}"
HEADLINE = "Emulación de ensayos objetivo con datos observacionales"
AUTHORS = (
    "Carlos González-Torres",
    "Eva Madrid",
    "Jean-Gabriel Minonzio",
    "Leonel Muñoz",
)
INSTITUTION = "Universidad de Valparaíso"
CODE_NOTE = "Código: github.com/cgt1989/TTF"
FEATURES = (
    ("Diseño", "Población elegible, tiempo cero, estrategias de tratamiento y desenlace definidos de forma explícita, "
               "con detección de tiempo inmortal."),
    ("Ajuste", "Propensity score, IPTW, IPTW estabilizada, ponderación por solapamiento y pesos ATT, con balance "
               "por SMD y diagnóstico de positividad."),
    ("Supervivencia", "Kaplan-Meier ponderado, Cox con varianza robusta, residuos de Schoenfeld y RMST."),
    ("Validación", "Quince comprobaciones automáticas que detienen el análisis ante problemas críticos."),
    ("Informe", "Métodos, resultados e interpretación prudente, con la lista de chequeo TARGET."),
    ("Exportación", "Scripts reproducibles en Python, R y Stata."),
)
DONT_SHOW = "No volver a mostrar"
ENTER = "Entrar  →"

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


def html_panel() -> str:
    """Two-panel welcome card for the web interface (same layout as the desktop window)."""
    e = html.escape
    authors = "".join(f'<div class="ttfw-author">{e(a)}</div>' for a in AUTHORS)
    feats = "".join(f'<p><span class="ttfw-lab">{e(k)}</span> {e(v)}</p>' for k, v in FEATURES)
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
    <img src="{_data_uri(ICON_96_PNG if os.path.exists(ICON_96_PNG) else ICON_PNG)}" alt="Icono de TTF">
    <div class="ttfw-name">{e(APP_ACRONYM)}</div>
    <div class="ttfw-full">{e(APP_NAME)}</div>
    <div class="ttfw-ver">versión {e(__version__)}</div>
    <div class="ttfw-h">AUTORES</div>
    {authors}
    <div class="ttfw-inst">{e(INSTITUTION)}</div>
    <div class="ttfw-code">{e(CODE_NOTE)}</div>
  </div>
  <div class="ttfw-right">
    <div class="ttfw-title">{e(HEADLINE)}</div>
    {feats}
    {logo}
  </div>
</div>
"""
