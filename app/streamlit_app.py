"""Target Trial Facilitator (TTF): wizard interface.

Run with:  streamlit run app/streamlit_app.py

The interface only edits a structured :class:`ttf.config.StudyConfig` and
displays results returned by the analysis layers; it contains no statistics.
It is available in Spanish and English (selector at the top right).
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ttf import VERSION_LABEL, branding, welcome
from ttf import settings as user_settings
from ttf.audit import CRITICAL, INFORMATION, WARNING, issues_frame
from ttf.config import (
    COVARIATE_TIMING,
    COVARIATE_TYPES,
    CRITERION_OPERATORS,
    DAYS_PER_UNIT,
    ESTIMANDS,
    METHOD_ESTIMAND,
    PH_TRANSFORMS,
    TIME_UNITS,
    TIME_ZERO_DEFINITIONS,
    TRUNCATION_OPTIONS,
    VARIABLE_TYPES,
    CensoringRule,
    CovariateSpec,
    Criterion,
    SensitivitySpec,
    StudyConfig,
)
from ttf.data.io import load_data
from ttf.data.profiling import (
    date_formats,
    profile_dataframe,
    profiles_frame,
    variable_types,
)
from ttf.design.population import flow_frame
from ttf.i18n import (
    HEADERS_ES,
    LANGUAGES,
    SEVERITY_ES,
    UNITS_ES,
    VALUES_ES,
    loc,
    localize_frame,
    localize_log,
)
from ttf.pipeline import run_analysis, run_core
from ttf.reporting import figures as F
from ttf.reporting import tables as T
from ttf.validation import make_report

st.set_page_config(page_title="Target Trial Facilitator (TTF)", page_icon=branding.asset_path("ttf_favicon.png"), layout="wide")

# ---------------------------------------------------------------------------
# Language
# ---------------------------------------------------------------------------

ss = st.session_state
if "lang" not in ss:
    ss.lang = user_settings.language()


def tx(en: str, es: str) -> str:
    """Interface text in the selected language."""
    return es if ss.lang == "es" else en


def lang() -> str:
    return ss.lang


def _on_language_change():
    user_settings.save(language=ss.lang)
    if "cfg" in ss:
        ss.cfg.report.language = ss.lang


# The selector sits where Streamlit shows its toolbar (hidden with client.toolbarMode = "minimal").
st.markdown("""
<style>
.st-key-lang_switch {position: fixed; top: 0.55rem; right: 1.4rem; z-index: 1000001; width: 10.5rem !important;}
.st-key-lang_switch [data-testid="stWidgetLabel"] {display: none;}
.st-key-code_switch {position: fixed; top: 0.95rem; right: 12.6rem; z-index: 1000001; width: auto !important;}
.st-key-code_panel {position: sticky; top: 3.2rem; border-left: 1px solid rgba(49, 51, 63, 0.15); padding-left: 1rem;}
</style>
""", unsafe_allow_html=True)
with st.container(key="lang_switch"):
    st.selectbox("Idioma / Language", list(LANGUAGES), key="lang", format_func=lambda k: "🌐  " + LANGUAGES[k],
                 label_visibility="collapsed", on_change=_on_language_change)
with st.container(key="code_switch"):
    st.toggle(tx("Live code", "Código en vivo"), key="show_code",
              help=tx("Show, next to the analysis, the R, Stata or Python code equivalent to the current step.",
                      "Muestra, junto al análisis, el código de R, Stata o Python equivalente al paso actual."))


def unit(u: str) -> str:
    return UNITS_ES.get(u, u) if ss.lang == "es" else u


def value(v):
    """Frequent engine values (types, timings, reasons) in the selected language."""
    return VALUES_ES.get(v, v) if ss.lang == "es" and isinstance(v, str) else v


def table(df: pd.DataFrame) -> pd.DataFrame:
    return localize_frame(df, ss.lang)


STEP_NAMES = [
    ("guide", "0. How to prepare your data", "0. Cómo preparar tus datos"),
    ("data", "1. Data", "1. Datos"),
    ("population", "2. Population", "2. Población"),
    ("time_zero", "3. Time zero", "3. Tiempo cero"),
    ("treatment", "4. Treatment", "4. Tratamiento"),
    ("outcome", "5. Outcome", "5. Desenlace"),
    ("covariates", "6. Baseline covariates", "6. Covariables basales"),
    ("propensity_score", "7. Propensity score", "7. Propensity score"),
    ("weighting", "8. Weighting", "8. Ponderación"),
    ("diagnostics", "9. Diagnostics", "9. Diagnóstico"),
    ("survival", "10. Survival analysis", "10. Análisis de supervivencia"),
    ("sensitivity", "11. Sensitivity analysis", "11. Análisis de sensibilidad"),
    ("multiverse", "11b. Multiverse (optional)", "11b. Multiverso (opcional)"),
    ("economics", "12. Cost-effectiveness (optional)", "12. Costo-efectividad (opcional)"),
    ("report", "13. Report", "13. Informe"),
    ("dashboard", "Dashboard", "Panel de resultados"),
]
STEPS = [(k, tx(en, es)) for k, en, es in STEP_NAMES]
ICON = {"done": "✓", "warning": "⚠", "error": "✕", "pending": "○", "info": "ℹ"}

WEIGHTING_METHOD_LABELS = {
    "iptw": "IPTW (ATE)", "stabilized_iptw": tx("Stabilized IPTW (ATE)", "IPTW estabilizada (ATE)"),
    "overlap": tx("Overlap weighting (ATO)", "Ponderación por solapamiento (ATO)"), "att": tx("ATT weighting (ATT)", "Pesos ATT (ATT)"),
    "none": tx("None (unadjusted)", "Ninguno (sin ajuste)"), "matching": tx("Propensity score matching (ATT)", "Emparejamiento por propensity score (ATT)"),
    "ipwra": tx("IPWRA (planned)", "IPWRA (previsto)"), "aipw": tx("AIPW (planned)", "AIPW (previsto)"),
}
ESTIMAND_HELP = {
    "ATE": tx("Average treatment effect in the whole eligible population: what would happen if everyone followed the treatment "
              "strategy versus if everyone followed the comparator.",
              "Efecto promedio del tratamiento en toda la población elegible: qué ocurriría si todos siguieran la estrategia de "
              "tratamiento frente a si todos siguieran la de comparación."),
    "ATT": tx("Average treatment effect in the treated: the effect among individuals like those who actually initiated the treatment strategy.",
              "Efecto promedio del tratamiento en los tratados: el efecto en individuos como los que efectivamente iniciaron la estrategia de tratamiento."),
    "ATO": tx("Average treatment effect in the overlap population: individuals with similar probabilities of receiving either strategy "
              "(clinical equipoise). Targeted by overlap weights; it is not the whole eligible population.",
              "Efecto promedio del tratamiento en la población de solapamiento: individuos con probabilidades similares de recibir "
              "cualquiera de las estrategias (equipoise clínico). Lo estiman los pesos de solapamiento; no es toda la población elegible."),
}
TRUNCATION_LABELS = {
    "none": tx("No truncation", "Sin truncamiento"), "p1_99": tx("Percentiles 1 and 99", "Percentiles 1 y 99"),
    "p2.5_97.5": tx("Percentiles 2.5 and 97.5", "Percentiles 2,5 y 97,5"), "p5_95": tx("Percentiles 5 and 95", "Percentiles 5 y 95"),
    "custom": tx("Custom percentiles", "Percentiles personalizados"),
}

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

if "cfg" not in ss:
    ss.cfg = StudyConfig()
    ss.cfg.report.language = ss.lang
    ss.df = None
    ss.step = "guide"
    ss.result = None
    ss.cache = {}


def cfg() -> StudyConfig:
    return ss.cfg


def columns(types: tuple = ()) -> list[str]:
    if ss.df is None:
        return []
    if not types:
        return list(ss.df.columns)
    vt = variable_types(ss.df, cfg().data.variable_types)
    return [c for c in ss.df.columns if vt.get(c) in types]


def opt(options: list, value, none_label: bool = True) -> tuple[list, int]:
    opts = ([None] if none_label else []) + list(options)
    return opts, (opts.index(value) if value in opts else 0)


def NONE_FMT():
    """Formatter of optional selections that does not read the session state when called (AppTest-safe)."""
    none = tx("(none)", "(ninguna)")
    return lambda x: none if x is None else str(x)


def fmt_none(x):
    return tx("(none)", "(ninguna)") if x is None else str(x)


def core_result():
    """Run design, adjustment and outcome layers; cached by configuration and data fingerprint."""
    if ss.df is None:
        return None
    d = cfg().to_dict()
    d.pop("economics", None)          # the economic evaluation never changes the clinical analysis
    key = json.dumps(d, sort_keys=True, default=str) + str(cfg().data.sha256)
    if key not in ss.cache:
        ss.cache = {key: run_core(ss.df, cfg())}
    return ss.cache[key]


def eco():
    return cfg().economics


def cea_result():
    """Economic evaluation of the current emulation; cached by the economic settings and the clinical analysis."""
    from ttf.economics.uncertainty import run_cea

    core = core_result()
    if core is None:
        return None
    key = (id(core), json.dumps(dataclasses.asdict(cfg().economics), sort_keys=True, default=str),
           str(cfg().economics.cost_data.linked_sha256), ss.lang)
    cache = ss.setdefault("cea_cache", {})
    if key not in cache:
        with st.spinner(tx("Running the economic evaluation", "Ejecutando la evaluación económica")):
            ss.cea_cache = {key: run_cea(core, cfg(), ss.get("cea_linked"), ss.lang)}
    return ss.cea_cache[key]


def step_status(step: str) -> str:
    c = cfg()
    if step == "guide":
        return "info"
    if step == "dashboard":
        return "done" if ss.result is not None else "pending"
    if step == "economics":
        if ss.df is None or not c.economics.enabled:
            return "info"
        try:
            r = cea_result()
        except Exception:
            return "error"
        if r is None or r.blocked:
            return "error"
        return "warning" if any(i.severity == WARNING and i.code != "ECON_SYNTHETIC" for i in r.base.issues) else "done"
    if ss.df is None:
        return "pending"
    required = {
        "data": True,
        "population": True,
        "time_zero": bool(c.time_zero.date_variable) or c.outcome.input_mode == "precomputed",
        "treatment": bool(c.treatment.variable and c.treatment.treated_level is not None and c.treatment.comparator_level is not None),
        "outcome": bool(c.outcome.event_date_variable or c.outcome.time_variable or c.outcome.variable),
        "covariates": bool(c.covariates.covariates),
        "propensity_score": bool(c.covariates.covariates),
        "weighting": True,
        "diagnostics": True,
        "survival": True,
        "sensitivity": True,
        "multiverse": True,
        "report": ss.result is not None,
    }
    if not required.get(step, True):
        return "pending"
    order = [s for s, _ in STEPS]
    if order.index(step) >= order.index("time_zero") and not required["treatment"] and step != "time_zero":
        return "pending"
    try:
        core = core_result()
    except Exception:
        return "error"
    issues = [i for i in core.issues if i.step == step] if core else []
    if any(i.severity == CRITICAL for i in issues):
        return "error"
    if any(i.severity == WARNING for i in issues):
        return "warning"
    return "done"


def severity(s: str) -> str:
    return SEVERITY_ES.get(s, s) if ss.lang == "es" else s


def show_message(i):
    """One validation message, coloured by severity."""
    msg = loc(i.message, ss.lang)
    rec = loc(i.recommendation, ss.lang)
    text = f"**{severity(i.severity)}** · {msg}" + (f"  \n_{rec}_" if rec else "")
    if i.severity == CRITICAL:
        st.error(text, icon=":material/cancel:")
    elif i.severity == WARNING:
        st.warning(text, icon="⚠")
    else:
        st.info(text, icon="ℹ")


def show_issues(step: str | None = None, core=None):
    core = core or core_result()
    if core is None:
        return
    iss = [i for i in core.issues if step is None or i.step == step]
    for i in sorted(iss, key=lambda x: {CRITICAL: 0, WARNING: 1, INFORMATION: 2}[x.severity]):
        show_message(i)


def multiselect(container, label, options, **kw):
    """Multiselect with the placeholder in the selected language."""
    return container.multiselect(label, options, placeholder=tx("Choose options", "Elija opciones"), **kw)


def metric(col, label, value, note: str = ""):
    col.metric(label, value)
    if note:
        col.caption(note)


def fig(f):
    st.pyplot(f, clear_figure=True, width="stretch")


def ci(lo: float, hi: float, d: int = 2) -> str:
    return tx(f"95% CI {lo:.{d}f} to {hi:.{d}f}", f"IC 95% {lo:.{d}f} a {hi:.{d}f}")


def labels() -> tuple[str, str]:
    t = cfg().treatment
    return (t.treated_label or tx("Treatment", "Tratamiento"), t.comparator_label or tx("Comparator", "Comparador"))


# ---------------------------------------------------------------------------
# Welcome window (shown once per session unless disabled; the desktop launcher shows its own native window)
# ---------------------------------------------------------------------------


def welcome_dialog():
    w = welcome.texts(ss.lang)

    @st.dialog(w["title"], width="large")
    def _dialog():
        st.html(welcome.html_panel(ss.lang))
        c1, c2 = st.columns([3, 1])
        dont_show = c1.checkbox(w["dont_show"], value=False)
        if c2.button(w["enter"], width="stretch", type="primary"):
            if dont_show:
                user_settings.save(show_welcome=False)
            st.rerun()

    _dialog()


UPCOMING = [
    (("Validation of the application through a complete Target Trial Emulation",
      "Validación de la aplicación mediante una Target Trial Emulation completa"),
     ("Evaluation of TTF by conducting a target trial emulation from scratch, comparing the decisions and results obtained with a "
      "reference analysis previously defined by the creators of the application.",
      "Evaluación de TTF mediante la realización de una emulación de target trial desde cero, comparando las decisiones y resultados "
      "obtenidos con un análisis de referencia previamente definido por los creadores de la aplicación.")),
    (("Economic analyses", "Implementación de análisis económicos"),
     ("Progressive incorporation of tools to perform economic analyses associated with the evaluation of health interventions, "
      "potentially including cost analyses and other relevant methodologies. Version 1.0.1 already includes the cost-effectiveness "
      "analysis with clinical outcomes (Step 12).",
      "Incorporación progresiva de herramientas para realizar análisis económicos asociados a la evaluación de intervenciones en "
      "salud, incluyendo potencialmente análisis de costos y otras metodologías pertinentes. La versión 1.0.1 ya incorpora el "
      "análisis de costo-efectividad con desenlaces clínicos (paso 12).")),
    (("Native version without Streamlit dependency", "Versión nativa sin dependencia de Streamlit"), ("", "")),
    (("Version for macOS", "Versión para Mac"), ("", "")),
    (("Interoperability with clinical data management and capture platforms",
      "Interoperabilidad con plataformas de gestión y captura de datos clínicos"),
     ("Development of mechanisms to facilitate importing and exporting data from platforms such as REDCap, integrating the data "
      "collected in clinical or research systems directly into the TTF workflow.",
      "Desarrollo de mecanismos para facilitar la importación y exportación de datos desde plataformas como REDCap, permitiendo "
      "integrar los datos recopilados en sistemas clínicos o de investigación directamente al flujo de trabajo de TTF.")),
]


def upcoming_dialog():
    @st.dialog(tx("Upcoming features", "Próximas implementaciones"), width="large")
    def _dialog():
        st.caption(tx(f"Main developments planned after {VERSION_LABEL}.", f"Principales desarrollos planificados después de {VERSION_LABEL}."))
        for title, text in UPCOMING:
            body = tx(*text)
            st.markdown(f"- **{tx(*title)}**" + (f": {body[:1].lower() + body[1:]}" if body else ""))
        st.info(tx("Suggestions are welcome at **carlos.gonzalezt@postgrado.uv.cl**.",
                   "Las sugerencias son bienvenidas en **carlos.gonzalezt@postgrado.uv.cl**."), icon="✉️")

    _dialog()


if "welcome_done" not in ss:
    ss.welcome_done = True
    if os.environ.get("TTF_WELCOME_SHOWN") != "1" and user_settings.show_welcome():
        welcome_dialog()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image(branding.asset_path("ttf_icon.png"), width=84)
    st.markdown("### Target Trial Facilitator\n<span style='color:#8b8a85'>" + VERSION_LABEL + "<br>Target Trial Emulation</span>",
                unsafe_allow_html=True)
    # Options are the stable step keys; only the displayed label (with its status icon) changes,
    # so the widget keeps its identity and no click is lost when a status or the language changes.
    status = {key: step_status(key) for key, _ in STEPS}
    names = dict(STEPS)
    if "nav" not in ss:
        ss.nav = ss.step
    elif ss.nav not in names:
        # When a status icon (or the language) changes between runs, Streamlit may return the displayed
        # label instead of the option; map it back to the step key so that navigation is not lost.
        label = str(ss.nav).lstrip("✓⚠✕○ℹ ").strip()
        ss.nav = next((k for k, en, es in STEP_NAMES if label in (en, es)), ss.step)
    st.radio(tx("Workflow", "Flujo de trabajo"), [k for k, _ in STEPS], key="nav", label_visibility="collapsed",
             format_func=lambda k: f"{ICON[status[k]]}  {names[k]}")
    ss.step = ss.nav
    st.caption(tx("✓ completed · ⚠ warning · ✕ error · ○ pending", "✓ completada · ⚠ advertencia · ✕ error · ○ pendiente"))
    if st.button(tx("About TTF", "Acerca de TTF"), width="stretch"):
        welcome_dialog()
    if st.button(tx("Upcoming features", "Próximas implementaciones"), width="stretch", key="upcoming"):
        upcoming_dialog()
    st.divider()
    st.download_button(tx("Save configuration (JSON)", "Guardar configuración (JSON)"), cfg().to_json(), file_name="ttf_config.json",
                       mime="application/json", width="stretch")
    up = st.file_uploader(tx("Load configuration", "Cargar configuración"), type=["json"], key="cfg_upload")
    if up is not None and st.button(tx("Apply configuration", "Aplicar configuración"), width="stretch"):
        new = StudyConfig.from_json(up.getvalue().decode("utf-8"))
        new.data.sha256 = cfg().data.sha256 or new.data.sha256
        ss.cfg = new
        ss.result = None
        st.rerun()


def _goto(step: str):
    ss.nav = step
    ss.step = step


def nav_buttons():
    order = [k for k, _ in STEPS]
    i = order.index(ss.step)
    c1, _, c3 = st.columns([2, 3, 2] if ss.get("show_code") else [1, 4, 1])
    if i > 0:
        c1.button(tx("← Previous", "← Anterior"), width="stretch", on_click=_goto, args=(order[i - 1],))
    if i < len(order) - 1:
        blocked = ss.step == "covariates" and bool(pending_classification())
        c3.button(tx("Next →", "Siguiente →"), width="stretch", type="primary", on_click=_goto, args=(order[i + 1],),
                  disabled=blocked, key="next_step",
                  help=tx("Classify every available variable to continue.", "Clasifique todas las variables disponibles para continuar.")
                  if blocked else None)


def header(title: str, subtitle: str = ""):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def need_data() -> bool:
    if ss.df is None:
        st.info(tx("Load data first.", "Cargue primero los datos."))
        return True
    return False


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def page_data():
    header(tx("Step 1 · Data", "Paso 1 · Datos"),
           tx("Import and review the data. The source data are never modified; every transformation creates a new "
              "variable and is recorded in the processing log.",
              "Importe y revise los datos. Los datos de origen nunca se modifican; cada transformación crea una variable nueva "
              "y queda registrada en el registro de procesamiento."))
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader(tx("Data file (CSV or XLSX)", "Archivo de datos (CSV o XLSX)"), type=["csv", "xlsx", "xls"])
        if up is not None and (ss.df is None or cfg().data.filename != up.name):
            df, meta = load_data(up.getvalue(), filename=up.name)
            ss.df = df
            ss.cfg = StudyConfig(data=cfg().data)
            ss.cfg.report.language = ss.lang
            d = cfg().data
            d.filename, d.sha256, d.n_rows, d.n_columns = meta["filename"], meta["sha256"], meta["n_rows"], meta["n_columns"]
            d.date_formats = date_formats(df)
            ss.result = None
            st.rerun()
    with c2:
        st.write("")
        st.write("")
        if st.button(tx("Load simulated demonstration data (NSCLC, afatinib vs chemotherapy)",
                        "Cargar datos de demostración (CPNM simulado, afatinib vs. quimioterapia)"), width="stretch",
                     key="load_demo"):
            from ttf.demo import demo_config, simulate_nsclc
            from ttf.economics.demo import demo_economics, simulate_resources

            raw = simulate_nsclc()
            buf = raw.to_csv(index=False).encode()
            df, meta = load_data(buf, filename="demo_nsclc.csv")
            c = demo_config()
            c.data.sha256, c.data.n_rows, c.data.n_columns = meta["sha256"], meta["n_rows"], meta["n_columns"]
            c.data.date_formats = date_formats(df)
            c.report.language = ss.lang
            if ss.lang == "en":
                c.report.title = c.title
            lk, lmeta = load_data(simulate_resources(raw).to_csv(index=False).encode(), filename="demo_nsclc_resources.csv")
            c.economics = demo_economics()
            c.economics.cost_data.linked_sha256 = lmeta["sha256"]
            ss.df, ss.cfg, ss.result, ss.cea_linked = df, c, None, lk
            ss.cea_ver = ss.get("cea_ver", 0) + 1
            st.rerun()
    if ss.df is None:
        st.info(tx("Upload a data set or load the demonstration data to begin. Formats SAV and DTA are planned for future versions.",
                   "Suba una base de datos o cargue los datos de demostración para comenzar. Los formatos SAV y DTA están previstos "
                   "para versiones futuras."))
        return
    df = ss.df
    d = cfg().data
    m = st.columns(4)
    m[0].metric(tx("Participants (rows)", "Participantes (filas)"), f"{len(df):,}")
    m[1].metric(tx("Variables", "Variables"), df.shape[1])
    m[2].metric(tx("Cells missing", "Celdas faltantes"), f"{100 * df.isna().mean().mean():.1f}%")
    m[3].metric(tx("File", "Archivo"), d.filename)
    st.caption(f"SHA-256: `{d.sha256}`")
    prof = profile_dataframe(df, d.variable_types)
    pf = profiles_frame(prof)
    st.markdown(tx("#### Variables", "#### Variables"))
    st.caption(tx("Types are inferred automatically. Correct them in the 'type' column when needed; corrections are stored in the configuration.",
                  "Los tipos se infieren automáticamente. Corríjalos en la columna 'Tipo' cuando sea necesario; las correcciones se "
                  "guardan en la configuración."))
    heads = {c: HEADERS_ES.get(c, c) if ss.lang == "es" else c for c in pf.columns}
    ccfg = {c: st.column_config.Column(heads[c]) for c in pf.columns if c != "type"}
    ccfg["type"] = st.column_config.SelectboxColumn(heads["type"], options=list(VARIABLE_TYPES), required=True)
    shown = pf.copy()
    shown["flags"] = shown["flags"].map(lambda v: ", ".join(value(p) for p in v.split(", ")) if isinstance(v, str) and v else v)
    edited = st.data_editor(shown, hide_index=True, width="stretch", height=420, key="types_editor", column_config=ccfg,
                            disabled=[c for c in pf.columns if c != "type"])
    inferred = {p.name: p.inferred_type for p in profile_dataframe(df)}
    overrides = {r["variable"]: r["type"] for _, r in edited.iterrows() if r["type"] != inferred.get(r["variable"])}
    if overrides != d.variable_types:
        d.variable_types = overrides
        st.rerun()
    ids = [p.name for p in prof if p.is_possible_identifier]
    opts, i = opt(list(df.columns), d.id_variable or (ids[0] if ids else None))
    d.id_variable = st.selectbox(tx("Participant identifier", "Identificador del participante"), opts, index=i, format_func=fmt_none,
                                 help=tx("Used to detect duplicated participants.", "Se usa para detectar participantes duplicados."))
    with st.expander(tx("Distribution of a variable", "Distribución de una variable")):
        v = st.selectbox(tx("Variable", "Variable"), list(df.columns))
        p = next(x for x in prof if x.name == v)
        if p.categories:
            st.bar_chart(pd.Series(p.categories, name="n"))
        elif p.inferred_type == "continuous":
            st.write({tx("min", "mín."): p.minimum, tx("max", "máx."): p.maximum, tx("mean", "media"): p.mean,
                      tx("sd", "DE"): p.sd, tx("median", "mediana"): p.median})
        d.descriptions[v] = st.text_input(tx("Description (data dictionary)", "Descripción (diccionario de datos)"),
                                          d.descriptions.get(v, ""), key=f"desc_{v}")
    with st.expander(tx("Preview of the source data (read-only)", "Vista previa de los datos de origen (solo lectura)")):
        st.dataframe(df.head(50), width="stretch")
    show_issues("data")


def page_population():
    header(tx("Step 2 · Population", "Paso 2 · Población"),
           tx("Eligibility criteria of the target trial, applied sequentially. Exclusion criteria remove the "
              "participants who meet the condition.",
              "Criterios de elegibilidad del ensayo objetivo, aplicados de forma secuencial. Los criterios de exclusión eliminan "
              "a los participantes que cumplen la condición."))
    if need_data():
        return
    crit = cfg().population.criteria
    base = pd.DataFrame([{"kind": c.kind, "variable": c.variable, "operator": c.operator,
                          "value": "" if c.value is None else (";".join(map(str, c.value)) if isinstance(c.value, list) else str(c.value)),
                          "label": c.label} for c in crit], columns=["kind", "variable", "operator", "value", "label"])
    st.caption(tx("Values: for 'in', 'not_in' separate values with ';'. For 'between' write 'low;high'. Dates as YYYY-MM-DD.",
                  "Valores: para 'in' y 'not_in' separe los valores con ';'. Para 'between' escriba 'mínimo;máximo'. Fechas como AAAA-MM-DD."))
    ed = st.data_editor(base, num_rows="dynamic", width="stretch", hide_index=True, key="crit_editor",
                        column_config={
                            "kind": st.column_config.SelectboxColumn(tx("kind", "tipo"), options=["inclusion", "exclusion"], required=True,
                                                                     default="inclusion"),
                            "variable": st.column_config.SelectboxColumn(tx("variable", "variable"), options=list(ss.df.columns), required=True),
                            "operator": st.column_config.SelectboxColumn(tx("operator", "operador"), options=list(CRITERION_OPERATORS),
                                                                         required=True, default="=="),
                            "value": st.column_config.TextColumn(tx("value", "valor")),
                            "label": st.column_config.TextColumn(tx("label (as reported)", "etiqueta (como se informa)")),
                        })
    new = []
    for _, r in ed.iterrows():
        if not r.get("variable"):
            continue
        val = r.get("value")
        val = None if val in (None, "") or (isinstance(val, float) and np.isnan(val)) else str(val)
        if val is not None and r["operator"] in ("in", "not_in", "between"):
            val = [v.strip() for v in val.split(";") if v.strip()]
        new.append(Criterion(r["variable"], r["operator"] or "==", val, r["kind"] or "inclusion", r.get("label") or ""))
    if [c.__dict__ for c in new] != [c.__dict__ for c in crit]:
        cfg().population.criteria = new
        st.rerun()
    cfg().population.description = st.text_area(tx("Description of the target population (for the protocol table)",
                                                   "Descripción de la población objetivo (para la tabla del protocolo)"),
                                                cfg().population.description)
    try:
        core = run_core(ss.df, cfg(), stop_at="design")
    except Exception as exc:
        st.error(tx(f"The criteria could not be evaluated: {exc}", f"Los criterios no pudieron evaluarse: {exc}"))
        return
    ff = flow_frame(core.cohort.flow)
    ff["label"] = ff["label"].map(lambda v: F.flow_label(v, ss.lang))
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(tx("#### Selection in real time", "#### Selección en tiempo real"))
        st.metric(tx("Initial N", "N inicial"), core.cohort.n_initial)
        st.dataframe(table(ff), hide_index=True, width="stretch")
    with c2:
        a = core.cohort.data.get("ttf_treat", pd.Series(dtype=float))
        lt = cfg().treatment.treated_label or str(cfg().treatment.treated_level)
        lc = cfg().treatment.comparator_label or str(cfg().treatment.comparator_level)
        fig(F.flow_diagram(core.cohort.flow, core.cohort.n_initial, int((a == 1).sum()), int((a == 0).sum()), (lt, lc), ss.lang))
    show_issues("population", core)


def page_time_zero():
    header(tx("Step 3 · Time zero", "Paso 3 · Tiempo cero"),
           tx("Start of follow-up. In the target trial eligibility, assignment and time zero coincide; "
              "misalignment generates immortal time bias.",
              "Inicio del seguimiento. En el ensayo objetivo, la elegibilidad, la asignación y el tiempo cero coinciden; "
              "su desalineación genera sesgo de tiempo inmortal."))
    if need_data():
        return
    tz = cfg().time_zero
    c1, c2 = st.columns(2)
    t0_labels = {"treatment_start": tx("Treatment start date", "Fecha de inicio del tratamiento"),
                 "diagnosis": tx("Diagnosis date", "Fecha de diagnóstico"), "eligibility": tx("Eligibility date", "Fecha de elegibilidad"),
                 "intervention": tx("Intervention date", "Fecha de la intervención"), "custom": tx("Custom date", "Fecha personalizada")}
    tz.definition = c1.selectbox(tx("Time zero corresponds to", "El tiempo cero corresponde a"), list(TIME_ZERO_DEFINITIONS),
                                 index=list(TIME_ZERO_DEFINITIONS).index(tz.definition), format_func=t0_labels.get)
    dates = columns(("date",))
    opts, i = opt(dates, tz.date_variable)
    tz.date_variable = c2.selectbox(tx("Date variable defining time zero", "Variable de fecha que define el tiempo cero"), opts,
                                    index=i, format_func=fmt_none)
    tz.description = st.text_input(tx("Operational definition (reported in Methods)", "Definición operativa (se informa en Métodos)"),
                                   tz.description)
    tz.common_to_all_strategies = st.checkbox(tx("The same time zero definition applies to both strategies",
                                                 "La misma definición de tiempo cero se aplica a ambas estrategias"),
                                              tz.common_to_all_strategies)
    t = cfg().treatment
    st.markdown(tx("#### Alignment with treatment initiation", "#### Alineación con el inicio del tratamiento"))
    c1, c2 = st.columns(2)
    opts, i = opt(dates, t.start_date_variable)
    t.start_date_variable = c1.selectbox(tx("Treatment initiation date (to detect immortal time)",
                                            "Fecha de inicio del tratamiento (para detectar tiempo inmortal)"),
                                         opts, index=i, format_func=fmt_none)
    t.grace_period_days = c2.number_input(tx("Grace period (days)", "Periodo de gracia (días)"), 0.0, 3650.0, float(t.grace_period_days),
                                          step=1.0, help=tx("Grace periods require cloning, censoring and weighting (planned); a warning is shown when used.",
                                                            "Los periodos de gracia requieren clonación, censura y ponderación (previstas); "
                                                            "si se usan, se muestra una advertencia."))
    if tz.date_variable:
        core = core_result()
        if core is not None and "ttf_t0" in core.cohort.data:
            t0 = core.cohort.data["ttf_t0"]
            st.caption(tx(f"Time zero range in the eligible cohort: {t0.min().date()} to {t0.max().date()}",
                          f"Rango del tiempo cero en la cohorte elegible: {t0.min().date()} a {t0.max().date()}"))
    show_issues("time_zero")


def page_treatment():
    header(tx("Step 4 · Treatment strategy", "Paso 4 · Estrategia de tratamiento"),
           tx("Variable and categories that define the treatment and comparator strategies at time zero.",
              "Variable y categorías que definen las estrategias de tratamiento y de comparación en el tiempo cero."))
    if need_data():
        return
    t = cfg().treatment
    cand = columns(("binary", "categorical", "ordinal"))
    opts, i = opt(cand, t.variable)
    t.variable = st.selectbox(tx("Treatment variable", "Variable de tratamiento"), opts, index=i, format_func=fmt_none)
    if not t.variable:
        return
    levels = ss.df[t.variable].dropna().unique().tolist()
    levels_s = [str(v) for v in levels]
    c1, c2 = st.columns(2)
    ti = levels_s.index(str(t.treated_level)) if str(t.treated_level) in levels_s else 0
    ci_ = levels_s.index(str(t.comparator_level)) if str(t.comparator_level) in levels_s else min(1, len(levels_s) - 1)
    tl = c1.selectbox(tx("Treatment category", "Categoría de tratamiento"), levels_s, index=ti)
    cl = c2.selectbox(tx("Comparator category", "Categoría de comparación"), levels_s, index=ci_)
    t.treated_level, t.comparator_level = levels[levels_s.index(tl)], levels[levels_s.index(cl)]
    if isinstance(t.treated_level, np.generic):
        t.treated_level = t.treated_level.item()
    if isinstance(t.comparator_level, np.generic):
        t.comparator_level = t.comparator_level.item()
    t.treated_label = c1.text_input(tx("Label of the treatment strategy", "Etiqueta de la estrategia de tratamiento"), t.treated_label or tl)
    t.comparator_label = c2.text_input(tx("Label of the comparator strategy", "Etiqueta de la estrategia de comparación"),
                                       t.comparator_label or cl)
    t.description = c1.text_area(tx("Treatment strategy (dose, duration, rules)", "Estrategia de tratamiento (dosis, duración, reglas)"),
                                 t.description)
    t.comparator_description = c2.text_area(tx("Comparator strategy", "Estrategia de comparación"), t.comparator_description)
    core = run_core(ss.df, cfg(), stop_at="design")
    a = core.cohort.data.get("ttf_treat", pd.Series(dtype=float))
    n1, n0 = int((a == 1).sum()), int((a == 0).sum())
    m = st.columns(3)
    of = tx("of the comparison", "de la comparación")
    metric(m[0], f"N {t.treated_label}", n1, f"{100 * n1 / max(n1 + n0, 1):.1f}% {of}")
    metric(m[1], f"N {t.comparator_label}", n0, f"{100 * n0 / max(n1 + n0, 1):.1f}% {of}")
    m[2].metric(tx("Ratio", "Razón"), f"{max(n1, n0) / max(min(n1, n0), 1):.1f} : 1")
    show_issues("treatment", core)


def page_outcome():
    header(tx("Step 5 · Outcome, censoring and time horizon", "Paso 5 · Desenlace, censura y horizonte temporal"),
           tx("The software builds ttf_time (from time zero to event or censoring) and ttf_event. Negative follow-up is never "
              "accepted silently.",
              "La aplicación construye ttf_time (desde el tiempo cero hasta el evento o la censura) y ttf_event. Un seguimiento "
              "negativo nunca se acepta de forma silenciosa."))
    if need_data():
        return
    o, c, h = cfg().outcome, cfg().censoring, cfg().horizon
    c1, c2, c3 = st.columns(3)
    types = ["time_to_event", "binary", "continuous"]
    type_labels = {"time_to_event": tx("time to event", "tiempo hasta el evento"), "binary": tx("binary", "binario"),
                   "continuous": tx("continuous", "continuo")}
    o.type = c1.selectbox(tx("Outcome type", "Tipo de desenlace"), types, index=types.index(o.type), format_func=type_labels.get)
    o.name = c2.text_input(tx("Outcome name", "Nombre del desenlace"), o.name)
    o.description = c3.text_input(tx("Definition of the event", "Definición del evento"), o.description)
    allc = list(ss.df.columns)
    dates = columns(("date",))
    unit_labels = {u: unit(u) for u in TIME_UNITS}
    if o.type == "time_to_event":
        o.input_mode = st.radio(tx("Follow-up time is", "El tiempo de seguimiento se"), ["dates", "precomputed"],
                                index=["dates", "precomputed"].index(o.input_mode),
                                format_func={"dates": tx("computed from dates (recommended)", "calcula a partir de fechas (recomendado)"),
                                             "precomputed": tx("an existing time variable", "toma de una variable de tiempo existente")}.get,
                                horizontal=True)
        c1, c2, c3 = st.columns(3)
        if o.input_mode == "dates":
            opts, i = opt(dates, o.event_date_variable)
            o.event_date_variable = c1.selectbox(tx("Event date", "Fecha del evento"), opts, index=i, format_func=fmt_none)
        else:
            opts, i = opt(columns(("continuous",)), o.time_variable)
            o.time_variable = c1.selectbox(tx("Follow-up time variable", "Variable de tiempo de seguimiento"), opts, index=i,
                                           format_func=fmt_none)
            o.time_variable_unit = c1.selectbox(tx("Unit of that variable", "Unidad de esa variable"), list(TIME_UNITS),
                                                index=list(TIME_UNITS).index(o.time_variable_unit), format_func=unit_labels.get)
        opts, i = opt(allc, o.event_indicator_variable)
        o.event_indicator_variable = c2.selectbox(tx("Event indicator (optional with dates)", "Indicador de evento (opcional con fechas)"),
                                                  opts, index=i, format_func=fmt_none)
        if o.event_indicator_variable:
            lv = [str(v) for v in ss.df[o.event_indicator_variable].dropna().unique().tolist()]
            vi = lv.index(str(o.event_indicator_value)) if str(o.event_indicator_value) in lv else 0
            raw = ss.df[o.event_indicator_variable].dropna().unique().tolist()
            sel = c2.selectbox(tx("Value indicating the event", "Valor que indica el evento"), lv, index=vi)
            o.event_indicator_value = raw[lv.index(sel)].item() if isinstance(raw[lv.index(sel)], np.generic) else raw[lv.index(sel)]
        o.time_unit = c3.selectbox(tx("Analysis time unit", "Unidad de tiempo del análisis"), list(TIME_UNITS),
                                   index=list(TIME_UNITS).index(o.time_unit), format_func=unit_labels.get)
        o.negative_time_handling = c3.selectbox(tx("Negative follow-up", "Seguimiento negativo"), ["block", "exclude"],
                                                index=["block", "exclude"].index(o.negative_time_handling),
                                                format_func={"block": tx("block the analysis (default)", "bloquear el análisis (predeterminado)"),
                                                             "exclude": tx("exclude and report", "excluir e informar")}.get)
        if o.input_mode == "dates":
            st.markdown(tx("#### Censoring", "#### Censura"))
            c1, c2, c3 = st.columns(3)
            opts, i = opt(dates, c.last_followup_variable)
            c.last_followup_variable = c1.selectbox(tx("Date of last follow-up", "Fecha de último seguimiento"), opts, index=i,
                                                    format_func=fmt_none)
            opts, i = opt(dates, c.loss_to_followup_variable)
            c.loss_to_followup_variable = c2.selectbox(tx("Date of loss to follow-up", "Fecha de pérdida de seguimiento"), opts, index=i,
                                                       format_func=fmt_none)
            ad = c3.text_input(tx("Administrative end of study (YYYY-MM-DD)", "Fin administrativo del estudio (AAAA-MM-DD)"),
                               c.administrative_end_date or "")
            c.administrative_end_date = ad or None
            rules = pd.DataFrame([{"variable": r.variable, "label": r.label} for r in c.other_rules], columns=["variable", "label"])
            ed = st.data_editor(rules, num_rows="dynamic", hide_index=True, width="stretch", key="cens_rules",
                                column_config={"variable": st.column_config.SelectboxColumn(
                                                   tx("other censoring date", "otra fecha de censura"), options=dates),
                                               "label": st.column_config.TextColumn(tx("label", "etiqueta"))})
            newr = [CensoringRule(r["variable"], r.get("label") or r["variable"]) for _, r in ed.iterrows() if r.get("variable")]
            if [x.__dict__ for x in newr] != [x.__dict__ for x in c.other_rules]:
                c.other_rules = newr
                st.rerun()
        st.markdown(tx("#### Time horizon", "#### Horizonte temporal"))
        c1, c2 = st.columns(2)
        mf = c1.number_input(tx(f"Maximum follow-up ({o.time_unit}); 0 = no truncation",
                                f"Seguimiento máximo ({unit(o.time_unit)}); 0 = sin truncar"), 0.0, 1e5, float(h.max_followup or 0.0))
        h.max_followup = mf or None
        tp = c2.text_input(tx("Time points for survival probabilities (comma separated)",
                              "Tiempos para las probabilidades de supervivencia (separados por comas)"),
                           ", ".join(f"{x:g}" for x in h.time_points))
        try:
            h.time_points = [float(x) for x in tp.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error(tx("Time points must be numbers.", "Los tiempos deben ser números."))
    else:
        opts, i = opt(allc, o.variable)
        o.variable = st.selectbox(tx("Outcome variable", "Variable de desenlace"), opts, index=i, format_func=fmt_none)
        if o.type == "binary" and o.variable:
            lv = [str(v) for v in ss.df[o.variable].dropna().unique()]
            o.binary_event_value = st.selectbox(tx("Value indicating the outcome", "Valor que indica el desenlace"), lv,
                                                index=lv.index(str(o.binary_event_value)) if str(o.binary_event_value) in lv else 0)
    core = core_result()
    if core is not None and o.type == "time_to_event" and "ttf_time" in core.cohort.data:
        d = core.cohort.data
        st.markdown(tx("#### Constructed follow-up", "#### Seguimiento construido"))
        m = st.columns(4)
        m[0].metric(tx("Events", "Eventos"), int(d["ttf_event"].sum()))
        m[1].metric(tx("Censored", "Censuras"), int((d["ttf_event"] == 0).sum()))
        m[2].metric(tx(f"Median follow-up ({o.time_unit})", f"Mediana de seguimiento ({unit(o.time_unit)})"), f"{d['ttf_time'].median():.1f}")
        m[3].metric(tx("Negative times", "Tiempos negativos"), int((d["ttf_time"] < 0).sum()))
        if "ttf_treat" in d:
            from ttf.design.outcome import censoring_table
            st.dataframe(table(censoring_table(d["ttf_time"], d["ttf_event"], d["ttf_end_reason"], d["ttf_treat"], labels())),
                         hide_index=True, width="stretch")
    show_issues("outcome")


COVARIATE_GUIDANCE = (
    ("Covariate selection should rest mainly on clinical knowledge and causal reasoning, not only on the statistical associations "
     "observed in the data.\n\n"
     "The propensity score does not determine which variables are confounders. Causal reasoning determines which variables should "
     "enter the propensity score model.\n\n"
     "Prioritize pre-treatment variables, that is, variables measured before treatment assignment that may be related to the choice "
     "of treatment and/or to the outcome. Consider the clinical evidence and previous literature and, when possible, use a DAG "
     "(Directed Acyclic Graph) to define the adjustment set.\n\n"
     "Avoid selecting covariates only by their p value in bivariate analyses. Do not include variables measured after treatment "
     "initiation, mediators or variables that may act as colliders.\n\n"
     "Before selecting a covariate, ask yourself: Did it exist before treatment? Could it be related to treatment assignment? "
     "Could it be related to the outcome? Does its inclusion help block a confounding path?\n\n"
     "The goal is not to include as many variables as possible, but to define a causally appropriate adjustment set for the research "
     "question."),
    ("La selección de covariables debe basarse principalmente en el conocimiento clínico y el razonamiento causal, y no únicamente "
     "en las asociaciones estadísticas observadas en los datos.\n\n"
     "El propensity score no determina qué variables son confusoras. El razonamiento causal determina qué variables deben incluirse "
     "en el modelo del propensity score.\n\n"
     "Priorice variables pretratamiento, es decir, medidas antes de la asignación de la intervención, que puedan estar relacionadas "
     "con la elección del tratamiento y/o con el outcome. Considere la evidencia clínica, la literatura previa y, cuando sea posible, "
     "utilice un DAG (Directed Acyclic Graph) para definir el conjunto de ajuste.\n\n"
     "Evite seleccionar covariables únicamente por su valor de p en análisis bivariados. No incluya variables posteriores al inicio "
     "del tratamiento, mediadores o variables que puedan actuar como colliders.\n\n"
     "Antes de seleccionar una covariable, pregúntese: ¿Existía antes del tratamiento? ¿Podría estar relacionada con la asignación "
     "del tratamiento? ¿Podría estar relacionada con el outcome? ¿Su inclusión contribuye a bloquear una vía de confusión?\n\n"
     "El objetivo no es incluir el mayor número posible de variables, sino definir un conjunto de ajuste causalmente apropiado para "
     "la pregunta de investigación."),
)
BALANCE_GUIDANCE = (
    ("**Statistical balance does not show that the adjustment set is causally correct.**\n\n"
     "Good balance after adjustment indicates that the distributions of the selected covariates are more comparable between "
     "treatment groups, but it does not by itself validate the causal specification of the model.\n\n"
     "The choice of the adjustment set should be justified before assessing balance, using clinical knowledge, previous evidence "
     "and causal reasoning."),
    ("**El balance estadístico no demuestra que el conjunto de ajuste sea causalmente correcto.**\n\n"
     "Un buen balance después del ajuste indica que las distribuciones de las covariables seleccionadas son más comparables entre "
     "los grupos de tratamiento, pero no valida por sí mismo la especificación causal del modelo.\n\n"
     "La selección del conjunto de ajuste debe justificarse antes de evaluar el balance, utilizando conocimiento clínico, evidencia "
     "previa y razonamiento causal."),
)
ROLE_KEYS = ("adjust", "not_used", "unclassified")


def role_label(k: str) -> str:
    return {"adjust": tx("Adjust (propensity score)", "Ajustar (propensity score)"),
            "not_used": tx("Do not use in the adjustment", "No utilizar en el ajuste"),
            "unclassified": tx("Not classified", "Sin clasificar")}[k]


def guidance(text: tuple[str, str], title: tuple[str, str]):
    with st.container(border=True, key=f"guide_{title[0][:12].replace(' ', '_')}"):
        st.markdown(f"**{tx(*title)}**")
        st.markdown(tx(*text))


def pending_classification() -> list[str]:
    """Available variables not yet classified as adjustment covariate or 'not used' (Step 6)."""
    if ss.df is None:
        return []
    from ttf.design.time_zero import unclassified_variables

    return unclassified_variables(ss.df.columns, cfg(), variable_types(ss.df, cfg().data.variable_types))


def _bump_classification():
    ss.cls_ver = ss.get("cls_ver", 0) + 1


def page_covariates():
    header(tx("Step 6 · Baseline covariates", "Paso 6 · Covariables basales"),
           tx("Classify every available variable: adjustment covariate of the propensity score or not used in the adjustment. "
              "The causal diagram is built from your classification.",
              "Clasifique todas las variables disponibles: covariable de ajuste del propensity score o no utilizada en el ajuste. "
              "El diagrama causal se construye a partir de su clasificación."))
    guidance(COVARIATE_GUIDANCE, ("Causal reasoning before statistics", "Razonamiento causal antes que estadística"))
    if need_data():
        return
    from ttf.config import EXCLUSION_REASONS, ExcludedVariable
    from ttf.design.time_zero import (
        POST_BASELINE_PATTERN,
        classifiable_variables,
        reserved_variables,
    )
    from ttf.i18n import reason_label
    from ttf.reporting.report import dag_names

    c = cfg()
    cv = c.covariates
    vt = variable_types(ss.df, c.data.variable_types)
    available = classifiable_variables(ss.df.columns, c, vt)
    reserved = reserved_variables(c)
    ver = ss.get("cls_ver", 0)

    tn, on = dag_names(c)
    st.markdown(tx("#### 1. Roles defined in previous steps", "#### 1. Roles definidos en los pasos anteriores"))
    m = st.columns(3)
    metric(m[0], tx("Treatment", "Tratamiento"), tn, tx("Excluded from the propensity score", "Excluido del propensity score"))
    metric(m[1], tx("Outcome", "Desenlace"), on, tx("Excluded from the propensity score", "Excluido del propensity score"))
    role_es = {"treatment": "tratamiento", "treatment start date": "fecha de inicio del tratamiento", "time zero": "tiempo cero",
               "outcome event date": "fecha del evento", "outcome event indicator": "indicador del evento", "outcome time": "tiempo",
               "outcome": "desenlace", "last follow-up date": "fecha de último control", "loss to follow-up date": "fecha de pérdida",
               "censoring date": "fecha de censura", "identifier": "identificador"}
    others = [f"{k} ({role_es.get(v, v) if ss.lang == 'es' else v})" for k, v in reserved.items() if k not in (tn, on)]
    metric(m[2], tx("Design variables", "Variables del diseño"), str(len(reserved)),
           tx("Dates, identifier and censoring variables are not classified", "Fechas, identificador y censura no se clasifican"))
    if others:
        st.caption(", ".join(others))

    st.markdown(tx("#### 2. Classify every available variable", "#### 2. Clasifique todas las variables disponibles"))
    adjust = {s.name for s in cv.covariates}
    excl = {e.name: e for e in cv.excluded}
    reasons = [""] + list(EXCLUSION_REASONS)
    reason_lab = {r: ("" if r == "" else reason_label(r, ss.lang)) for r in reasons}
    rows = []
    for v in available:
        role = "adjust" if v in adjust else ("not_used" if v in excl else "unclassified")
        e = excl.get(v)
        rows.append({"variable": v, "type": value(vt.get(v, "")),
                     "flag": tx("name suggests post-baseline", "el nombre sugiere una medición posterior") if POST_BASELINE_PATTERN.search(v) else "",
                     "role": role_label(role), "reason": reason_lab.get(e.reason, "") if e else "", "note": e.note if e else ""})
    tab = pd.DataFrame(rows, columns=["variable", "type", "flag", "role", "reason", "note"])
    ed = st.data_editor(
        tab, hide_index=True, width="stretch", key=f"cls_editor_{ver}", disabled=["variable", "type", "flag"],
        height=min(38 + 35 * max(len(tab), 1), 460),
        column_config={
            "variable": st.column_config.Column(tx("variable", "variable")),
            "type": st.column_config.Column(tx("type", "tipo")),
            "flag": st.column_config.Column(tx("flag", "alerta")),
            "role": st.column_config.SelectboxColumn(tx("classification", "clasificación"), options=[role_label(k) for k in ROLE_KEYS],
                                                     required=True),
            "reason": st.column_config.SelectboxColumn(
                tx("justification (optional)", "justificación (opcional)"), options=[reason_lab[r] for r in reasons],
                help=tx("Why the variable is not used in the adjustment. Optional; it does not block the analysis.",
                        "Por qué la variable no se utiliza en el ajuste. Opcional; no bloquea el análisis.")),
            "note": st.column_config.TextColumn(tx("note (free text)", "nota (texto libre)")),
        })
    from_role = {role_label(k): k for k in ROLE_KEYS}
    from_reason = {lab: r for r, lab in reason_lab.items()}
    new_cov = [s for s in cv.covariates if s.name not in available]      # keep variables no longer classifiable (flagged by validation)
    new_exc = [e for e in cv.excluded if e.name not in available]
    old_cov = {s.name: s for s in cv.covariates}
    for _, r in ed.iterrows():
        v, role = r["variable"], from_role.get(r["role"], "unclassified")
        reason = from_reason.get(r["reason"] or "", "")
        note = r["note"] or ""
        if role == "unclassified" and (reason or note):
            role = "not_used"                   # a justification implies the decision not to adjust
        if role == "adjust":
            t = vt.get(v)
            new_cov.append(old_cov.get(v) or CovariateSpec(name=v, type=t if t in COVARIATE_TYPES else "categorical", timing="unknown",
                                                           description=c.data.descriptions.get(v, "")))
        elif role == "not_used":
            new_exc.append(ExcludedVariable(v, reason, note))
    order = {v: i for i, v in enumerate(available)}
    keep_order = lambda lst: sorted(lst, key=lambda x: order.get(x.name, -1))
    new_cov, new_exc = keep_order(new_cov), keep_order(new_exc)
    if ([(s.name) for s in new_cov], [(e.name, e.reason, e.note) for e in new_exc]) != \
            ([s.name for s in cv.covariates], [(e.name, e.reason, e.note) for e in cv.excluded]):
        cv.covariates, cv.excluded = new_cov, new_exc
        _bump_classification()
        st.rerun()

    pending = pending_classification()
    m = st.columns(4)
    metric(m[0], tx("Classified", "Clasificadas"), f"{len(available) - len(pending)} / {len(available)}")
    metric(m[1], tx("Adjustment", "Ajuste"), str(len(cv.covariates)))
    metric(m[2], tx("Not used", "No utilizadas"), str(len(cv.excluded)))
    metric(m[3], tx("Not classified", "Sin clasificar"), str(len(pending)))
    if pending:
        st.warning(tx(f"{len(pending)} variables are not classified yet: {', '.join(pending)}. Classify every variable before "
                      "continuing; the justification is optional.",
                      f"Aún quedan {len(pending)} variables sin clasificar: {', '.join(pending)}. Clasifique todas las variables antes "
                      "de continuar; la justificación es opcional."), icon=":material/rule:")
        if st.button(tx(f"Classify the {len(pending)} remaining variables as “Do not use in the adjustment”",
                        f"Clasificar las {len(pending)} variables restantes como «No utilizar en el ajuste»"), key="cls_rest"):
            cv.excluded = keep_order(cv.excluded + [ExcludedVariable(v) for v in pending])
            _bump_classification()
            st.rerun()
    else:
        st.success(tx("All available variables are classified.", "Todas las variables disponibles están clasificadas."),
                   icon=":material/check_circle:")

    st.markdown(tx("#### 3. Causal diagram (DAG) of the declared classification",
                   "#### 3. Diagrama causal (DAG) de la clasificación declarada"))
    fig(F.dag_plot(tn, on, cv.names, [(e.name, e.reason) for e in cv.excluded], ss.lang))
    st.caption(tx("The diagram represents your declared assumptions, not relationships estimated from the data. Variables justified as "
                  "instrument, mediator, collider or post-treatment are drawn in red in their causal position; the remaining variables "
                  "not used are drawn in grey. It is included in the report as a reproducible record of the adjustment decisions.",
                  "El diagrama representa los supuestos declarados, no relaciones estimadas a partir de los datos. Las variables "
                  "justificadas como instrumento, mediador, colisionadora o posterior al tratamiento se dibujan en rojo en su posición "
                  "causal; el resto de las variables no utilizadas se dibuja en gris. Se incluye en el informe como registro "
                  "reproducible de las decisiones de ajuste."))

    new = cv.covariates
    if new:
        st.markdown(tx("#### 4. Adjustment covariates: type and timing (edit if needed)",
                       "#### 4. Covariables de ajuste: tipo y temporalidad (edite si es necesario)"))
        tab = pd.DataFrame([{"name": c.name, "type": c.type, "timing": c.timing,
                             "reference_level": "" if c.reference_level is None else str(c.reference_level),
                             "ordinal_coding": c.ordinal_coding, "measurement_date_variable": c.measurement_date_variable or "",
                             "rationale": c.rationale, "description": c.description} for c in new])
        ed = st.data_editor(tab, hide_index=True, width="stretch", key=f"cov_editor_{ss.get('cls_ver', 0)}", disabled=["name"],
                            column_config={
                                "name": st.column_config.Column(tx("name", "nombre")),
                                "type": st.column_config.SelectboxColumn(tx("type", "tipo"), options=list(COVARIATE_TYPES), required=True),
                                "timing": st.column_config.SelectboxColumn(
                                    tx("timing", "temporalidad"), options=list(COVARIATE_TIMING), required=True,
                                    help=tx("Confirm 'baseline' only after checking the measurement window.",
                                            "Confirme 'baseline' solo después de revisar la ventana de medición.")),
                                "reference_level": st.column_config.TextColumn(tx("reference level", "categoría de referencia")),
                                "ordinal_coding": st.column_config.SelectboxColumn(tx("ordinal coding", "codificación ordinal"),
                                                                                   options=["categorical", "linear"]),
                                "measurement_date_variable": st.column_config.SelectboxColumn(tx("measurement date", "fecha de medición"),
                                                                                              options=[""] + columns(("date",))),
                                "rationale": st.column_config.TextColumn(tx("why a confounder?", "¿por qué es un confusor?")),
                                "description": st.column_config.TextColumn(tx("description", "descripción")),
                            })
        changed = False
        for spec, (_, r) in zip(new, ed.iterrows()):
            vals = dict(type=r["type"], timing=r["timing"], reference_level=(r["reference_level"] or None),
                        ordinal_coding=r["ordinal_coding"] or "categorical", measurement_date_variable=(r["measurement_date_variable"] or None),
                        rationale=r["rationale"] or "", description=r["description"] or "")
            for k, v in vals.items():
                if getattr(spec, k) != v:
                    setattr(spec, k, v)
                    changed = True
        if changed:
            st.rerun()
        if st.button(tx("Confirm all as measured at or before time zero (baseline)",
                        "Confirmar todas como medidas en el tiempo cero o antes (baseline)")):
            for c in new:
                c.timing = "baseline" if c.timing == "unknown" else c.timing
            st.rerun()
    show_issues("covariates")


def page_ps():
    header("Paso 7 · Propensity score" if ss.lang == "es" else "Step 7 · Propensity score",
           tx("P(Treatment = 1 | X) estimated by logistic regression. Coefficients are shown for transparency; p values are not a "
              "criterion to include or exclude covariates.",
              "P(Tratamiento = 1 | X) estimada por regresión logística. Los coeficientes se muestran por transparencia; los valores p "
              "no son un criterio para incluir o excluir covariables."))
    if need_data():
        return
    p = cfg().propensity_score
    c1, c2 = st.columns(2)
    c1.selectbox(tx("Estimation method", "Método de estimación"), [tx("Logistic regression", "Regresión logística")],
                 help=tx("Super Learner, GBM and random forest are planned for future versions.",
                         "Super Learner, GBM y random forest están previstos para versiones futuras."))
    p.method = "logistic"
    c1.caption(tx("Planned: Super Learner · GBM · random forest", "Previstos: Super Learner · GBM · random forest"))
    p.missing_data = c2.selectbox(tx("Missing covariate data", "Datos faltantes en covariables"), ["complete_case", "missing_indicator"],
                                  index=["complete_case", "missing_indicator"].index(p.missing_data),
                                  format_func={"complete_case": tx("Complete-case analysis", "Análisis de casos completos"),
                                               "missing_indicator": tx("Missing category for categorical covariates",
                                                                       "Categoría 'faltante' para covariables categóricas")}.get)
    core = core_result()
    if core is None or core.adjustment is None or core.adjustment.ps_model is None:
        show_issues("propensity_score")
        show_issues("covariates")
        st.info(tx("Complete the previous steps without critical problems to estimate the propensity score.",
                   "Complete los pasos anteriores sin problemas críticos para estimar el propensity score."))
        return
    pm = core.adjustment.ps_model
    m = st.columns(4)
    m[0].metric("n", pm.n)
    m[1].metric(tx("Parameters", "Parámetros"), pm.n_parameters)
    m[2].metric(tx("C statistic", "Estadístico C"), f"{pm.c_statistic:.3f}")
    m[3].metric(tx("Converged", "Convergió"), tx("yes", "sí") if pm.converged else "no")
    st.dataframe(table(T.ps_model_table(pm)), hide_index=True, width="stretch")
    adj = core.adjustment
    c1, c2 = st.columns(2)
    with c1:
        fig(F.ps_distribution(adj.data["ttf_ps"].to_numpy(), adj.treat, labels(), lang=ss.lang))
    with c2:
        fig(F.ps_overlap(adj.data["ttf_ps"].to_numpy(), adj.treat, labels(), lang=ss.lang))
    st.caption(tx("Left: mirrored histograms. Right: kernel densities (overlap); wide overlap is compatible with positivity.",
                  "Izquierda: histogramas especulares. Derecha: densidades kernel (solapamiento); un solapamiento amplio es compatible "
                  "con la positividad."))
    st.dataframe(table(adj.ps_summary.round(3)), hide_index=True, width="stretch")
    show_issues("propensity_score")


def page_weighting():
    header(tx("Step 8 · Confounding adjustment", "Paso 8 · Ajuste por confusión"),
           tx("Select the estimand, the weighting method and, explicitly, any truncation or trimming.",
              "Seleccione el estimando, el método de ponderación y, de forma explícita, cualquier truncamiento o trimming."))
    if need_data():
        return
    w = cfg().weighting
    c1, c2 = st.columns(2)
    w.estimand = c1.selectbox(tx("Estimand", "Estimando"), list(ESTIMANDS), index=list(ESTIMANDS).index(w.estimand))
    c1.info(ESTIMAND_HELP[w.estimand])
    methods = ["iptw", "stabilized_iptw", "overlap", "att", "matching", "none", "ipwra", "aipw"]
    w.method = c2.selectbox(tx("Method", "Método"), methods, index=methods.index(w.method), format_func=WEIGHTING_METHOD_LABELS.get)
    implied = METHOD_ESTIMAND.get(w.method)
    if implied and implied != w.estimand:
        c2.error(tx(f"This method targets the {implied}. Change the estimand or the method.",
                    f"Este método estima el {implied}. Cambie el estimando o el método."))
    if w.method == "matching":
        st.markdown(tx("#### Propensity score matching", "#### Emparejamiento por propensity score"))
        st.caption(tx("Greedy nearest-neighbour matching on the logit of the PS. Each treated participant is matched to up to k comparators "
                      "within the caliper; unmatched participants keep weight 0 and are excluded from the matched analysis.",
                      "Vecino más cercano voraz sobre el logit del PS. Cada tratado se empareja con hasta k comparadores dentro del caliper; "
                      "los no emparejados reciben peso 0 y quedan fuera del análisis emparejado."))
        c1, c2, c3, c4 = st.columns(4)
        w.matching_ratio = int(c1.number_input(tx("Comparators per treated (k)", "Comparadores por tratado (k)"), 1, 10, int(w.matching_ratio)))
        use_cal = c2.checkbox(tx("Use caliper", "Usar caliper"), w.matching_caliper is not None)
        if use_cal:
            w.matching_caliper = float(c2.number_input(tx("Caliper (SD of logit PS)", "Caliper (DE del logit del PS)"), 0.01, 2.0,
                                                       float(w.matching_caliper or 0.2), step=0.05,
                                                       help=tx("0.2 is the width recommended by Austin (2011).",
                                                               "0,2 es el ancho recomendado por Austin (2011).")))
        else:
            w.matching_caliper = None
        w.matching_replacement = c3.checkbox(tx("With replacement", "Con reemplazo"), w.matching_replacement,
                                             help=tx("Useful when comparators are scarce; use bootstrap confidence intervals.",
                                                     "Útil cuando hay pocos comparadores; use intervalos de confianza bootstrap."))
        orders = ["largest", "smallest", "data"]
        w.matching_order = c4.selectbox(tx("Order of treated", "Orden de los tratados"), orders, index=orders.index(w.matching_order),
                                        format_func={"largest": tx("Descending PS", "PS decreciente"), "smallest": tx("Ascending PS", "PS creciente"),
                                                     "data": tx("Data order", "Orden de los datos")}.get)
        core = core_result()
        mt = core.adjustment.matching if (core is not None and core.adjustment is not None) else None
        if mt is not None:
            m = st.columns(4)
            m[0].metric(tx("Matched treated", "Tratados emparejados"), f"{mt.n_treated_matched} / {mt.n_treated}")
            m[1].metric(tx("Matched comparators", "Comparadores emparejados"), f"{mt.n_comparator_matched} / {mt.n_comparator}")
            m[2].metric(tx("Unmatched treated", "Tratados sin pareja"), mt.n_treated_unmatched)
            m[3].metric(tx("Caliper (logit PS)", "Caliper (logit PS)"), "-" if mt.caliper_width is None else f"{mt.caliper_width:.4f}")
    st.markdown(tx("#### Weight truncation", "#### Truncamiento de pesos"))
    c1, c2, c3 = st.columns(3)
    w.truncation = c1.radio(tx("Truncation", "Truncamiento"), list(TRUNCATION_OPTIONS), index=list(TRUNCATION_OPTIONS).index(w.truncation),
                            format_func=TRUNCATION_LABELS.get, disabled=w.method == "matching")
    if w.truncation == "custom":
        w.truncation_lower = c2.number_input(tx("Lower percentile", "Percentil inferior"), 0.0, 49.0, float(w.truncation_lower or 1.0))
        w.truncation_upper = c3.number_input(tx("Upper percentile", "Percentil superior"), 51.0, 100.0, float(w.truncation_upper or 99.0))
    st.markdown(tx("#### Trimming by propensity score (changes the target population)",
                   "#### Trimming por propensity score (cambia la población objetivo)"))
    c1, c2, c3 = st.columns(3)
    w.ps_trimming = c1.radio("Trimming", ["none", "symmetric", "custom"], index=["none", "symmetric", "custom"].index(w.ps_trimming),
                             format_func={"none": tx("No trimming", "Sin trimming"), "symmetric": tx("Symmetric [a, 1 − a]", "Simétrico [a, 1 − a]"),
                                          "custom": tx("Custom bounds", "Límites personalizados")}.get)
    if w.ps_trimming != "none":
        w.ps_trim_lower = c2.number_input(tx("Lower bound a", "Límite inferior a"), 0.0, 0.49, float(w.ps_trim_lower or 0.1))
        if w.ps_trimming == "custom":
            w.ps_trim_upper = c3.number_input(tx("Upper bound", "Límite superior"), 0.51, 1.0, float(w.ps_trim_upper or 0.9))
    core = core_result()
    if core is not None and core.adjustment is not None and not core.adjustment.weights_summary.empty:
        adj = core.adjustment
        st.dataframe(table(adj.weights_summary.round(3)), hide_index=True, width="stretch")
        if w.method != "none" and not (w.method == "matching" and not w.matching_replacement):
            fig(F.weight_distribution(adj.weights, adj.treat, labels(), lang=ss.lang))
    show_issues("weighting")


def page_diagnostics():
    header(tx("Step 9 · Diagnostics", "Paso 9 · Diagnóstico"),
           tx("Analysis validation check, covariate balance (SMD) and positivity.",
              "Validación del análisis, balance de covariables (SMD) y positividad."))
    if need_data():
        return
    core = core_result()
    rep = make_report(core.issues, core.evaluated, cfg())
    n = rep.counts()
    m = st.columns(3)
    m[0].metric(tx("Critical", "Críticos"), n[CRITICAL])
    m[1].metric(tx("Warnings", "Advertencias"), n[WARNING])
    m[2].metric(tx("Information", "Información"), n[INFORMATION])
    st.markdown(tx("#### Analysis validation check", "#### Validación del análisis"))
    st.dataframe(rep.checklist_frame(ss.lang), hide_index=True, width="stretch")
    adj = core.adjustment
    if adj is not None and not adj.balance.empty:
        st.markdown(tx("#### Covariate balance and positivity", "#### Balance de covariables y positividad"))
        guidance(BALANCE_GUIDANCE, ("Balance is not causal validation", "El balance no es una validación causal"))
        c1, c2 = st.columns([1, 1])
        with c1:
            fig(F.love_plot(adj.balance, cfg().thresholds.smd_threshold, lang=ss.lang, matched=cfg().weighting.method == "matching"))
        with c2:
            b = adj.balance_summary
            st.metric(tx("Maximum |SMD| before → after", "|SMD| máxima antes → después"), f"{b['max_smd_before']:.3f} → {b['max_smd_after']:.3f}")
            pos = adj.positivity
            metric(st, tx("Common support", "Soporte común"), f"[{pos['common_support_lower']:.3f}, {pos['common_support_upper']:.3f}]",
                   tx(f"{pos['n_outside_common_support']} participants outside", f"{pos['n_outside_common_support']} participantes fuera"))
            st.metric(tx("Effective sample size (treatment / comparator)", "Tamaño muestral efectivo (tratamiento / comparador)"),
                      f"{pos['ess_treated']:.0f} / {pos['ess_comparator']:.0f}")
            st.metric(tx("Maximum weight", "Peso máximo"), f"{pos['max_weight']:.2f}")
        st.dataframe(table(T.balance_display(adj.balance)), hide_index=True, width="stretch")
        w = adj.weights if cfg().weighting.method != "none" else None
        psm = cfg().weighting.method == "matching"
        c1, c2 = st.columns([2, 3])
        with c1:
            fig(F.ps_distribution(adj.data["ttf_ps"].to_numpy(), adj.treat, labels(), w, lang=ss.lang, matched=psm))
        with c2:
            fig(F.ps_overlap(adj.data["ttf_ps"].to_numpy(), adj.treat, labels(), w, lang=ss.lang, matched=psm))
    with st.expander(tx("All validation messages", "Todos los mensajes de validación")):
        st.dataframe(issues_frame(rep.issues, ss.lang), hide_index=True, width="stretch")


def page_survival():
    header(tx("Step 10 · Outcome analysis", "Paso 10 · Análisis del desenlace"),
           tx("Kaplan-Meier (unweighted and weighted), weighted Cox model with robust variance, proportional hazards diagnostics and RMST.",
              "Kaplan-Meier (sin ponderar y ponderado), modelo de Cox ponderado con varianza robusta, diagnóstico de riesgos "
              "proporcionales y RMST."))
    if need_data():
        return
    s, h = cfg().survival, cfg().horizon
    c1, c2, c3, c4 = st.columns(4)
    s.ties = c1.selectbox(tx("Ties", "Empates"), ["efron", "breslow"], index=["efron", "breslow"].index(s.ties))
    s.km_conf_type = c2.selectbox(tx("KM confidence interval", "Intervalo de confianza de KM"), ["log-log", "log", "plain"],
                                  index=["log-log", "log", "plain"].index(s.km_conf_type))
    s.ph_transform = c3.selectbox(tx("PH test time transform", "Transformación del tiempo (prueba de RP)"), list(PH_TRANSFORMS),
                                  index=list(PH_TRANSFORMS).index(s.ph_transform))
    s.stratify_by_center = c4.checkbox(tx("Cox stratified by center", "Cox estratificado por centro"), s.stratify_by_center,
                                       disabled=not cfg().center.variable)
    s.cluster_by_center = c4.checkbox(tx("SE clustered by center", "EE agrupados por centro"), s.cluster_by_center,
                                      disabled=not cfg().center.variable,
                                      help=tx("Cluster-robust variance for the hazard ratio and the RMST difference. "
                                              "Unreliable with few centers (a warning is shown below 30).",
                                              "Varianza robusta agrupada para el hazard ratio y la diferencia de RMST. "
                                              "Poco fiable con pocos centros (se advierte por debajo de 30)."))
    c1, c2, c3 = st.columns(3)
    s.variance = c1.radio(tx("Confidence intervals", "Intervalos de confianza"), ["robust", "bootstrap"],
                          index=["robust", "bootstrap"].index(s.variance),
                          format_func={"robust": tx("Robust (sandwich / influence function)", "Robustos (sándwich / función de influencia)"),
                                       "bootstrap": tx("Robust + bootstrap re-estimating the PS", "Robustos + bootstrap que reestima el PS")}.get)
    if s.variance == "bootstrap":
        s.n_bootstrap = c2.number_input(tx("Bootstrap replicates", "Réplicas bootstrap"), 50, 5000, int(s.n_bootstrap), step=50)
        s.bootstrap_seed = c3.number_input(tx("Seed", "Semilla"), 0, 2 ** 31 - 1, int(s.bootstrap_seed))
    u = cfg().outcome.time_unit
    taus = st.text_input(tx(f"RMST horizons τ ({u}, comma separated)", f"Horizontes τ del RMST ({unit(u)}, separados por comas)"),
                         ", ".join(f"{x:g}" for x in h.rmst_tau))
    try:
        h.rmst_tau = [float(x) for x in taus.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.error(tx("τ must be numeric.", "τ debe ser numérico."))
    if h.rmst_tau:
        pi = h.rmst_tau.index(h.primary_tau) if h.primary_tau in h.rmst_tau else 0
        h.primary_tau = st.selectbox(tx("Primary τ", "τ principal"), h.rmst_tau, index=pi)
    core = core_result()
    if core is None or core.survival is None:
        show_issues("survival", core)
        if core is not None and core.blocked:
            st.error(tx("The analysis is blocked by critical problems. Review the Diagnostics step.",
                        "El análisis está bloqueado por problemas críticos. Revise el paso de Diagnóstico."))
        return
    sv = core.survival
    pts = h.time_points or sorted(sv.survival_at["time"].unique().tolist())
    from ttf.reporting.report import _risk_table
    risk = _risk_table(sv.km, pts)
    hr = sv.hr()
    m = st.columns(4)
    metric(m[0], "Hazard ratio", f"{hr['HR']:.2f}", ci(hr["lower"], hr["upper"]))
    rm = sv.primary_rmst(h.primary_tau)
    if rm:
        metric(m[1], tx(f"RMST difference (τ = {rm.tau:g})", f"Diferencia de RMST (τ = {rm.tau:g})"), f"{rm.difference:.2f}",
               ci(rm.lower, rm.upper))
    if sv.ph:
        m[2].metric(tx("PH test (global p)", "Prueba de RP (p global)"), T.fmt_p(sv.ph.global_p))
    m[3].metric(tx("Events", "Eventos"), f"{sv.cox.n_events} / {sv.cox.n}")
    c1, c2 = st.columns(2)
    with c1:
        fig(F.km_plot(sv.km, u, None, risk, pts, h.max_followup, lang=ss.lang))
    with c2:
        if sv.km_weighted:
            psm = cfg().weighting.method == "matching"
            fig(F.km_plot(sv.km_weighted, u, None, _risk_table(sv.km_weighted, pts) if psm else risk, pts, h.max_followup,
                          weighted=True, lang=ss.lang, matched=psm))
    st.dataframe(table(T.survival_display(sv.survival_at)), hide_index=True, width="stretch")
    st.markdown(tx("#### Cox model", "#### Modelo de Cox"))
    st.dataframe(table(pd.concat([sv.cox.summary().assign(model="weighted" if sv.weighted else "unweighted"),
                                  sv.cox_unweighted.summary().assign(model="unweighted")]).round(4)), hide_index=True, width="stretch")
    if sv.ph:
        st.markdown(tx("#### Proportional hazards", "#### Riesgos proporcionales"))
        c1, c2 = st.columns(2)
        with c1:
            fig(F.schoenfeld_plot(sv.ph, float(sv.cox.coef[0]), lang=ss.lang))
        with c2:
            fig(F.loglog_plot(sv.km_weighted or sv.km, u, lang=ss.lang))
        st.dataframe(table(sv.ph.table.round(4)), hide_index=True)
        if sv.ph.note:
            st.caption(loc(sv.ph.note, ss.lang))
    if sv.rmst:
        st.markdown(tx("#### Restricted mean survival time", "#### Tiempo medio de supervivencia restringido (RMST)"))
        st.caption(tx("Interpretation: average difference in event-free time within the horizon τ.",
                      "Interpretación: diferencia promedio del tiempo libre de evento dentro del horizonte τ."))
        st.dataframe(table(pd.DataFrame([r.to_dict() for r in sv.rmst]).round(3)), hide_index=True, width="stretch")
    st.dataframe(table(sv.events.round(3)), hide_index=True, width="stretch")
    if core.adjustment is not None:
        render_subgroups(core)
    if cfg().center.variable and core.adjustment is not None:
        render_centers(core)
    show_issues("survival", core)


def render_subgroups(core):
    """Kaplan-Meier curves by subgroups of a variable chosen by the user (descriptive)."""
    from ttf.design.time_zero import reserved_variables
    from ttf.outcome.centers import subgroup_curves, subgroup_labels

    st.markdown(tx("### Kaplan-Meier curves by subgroup (descriptive)", "### Curvas de Kaplan-Meier por subgrupos (descriptivo)"))
    s = cfg().survival
    data = core.adjustment.data
    vt = variable_types(ss.df, cfg().data.variable_types)
    reserved = reserved_variables(cfg())
    cand = [c for c in ss.df.columns if c in data and c not in reserved and vt.get(c) not in ("identifier", "text", "date")]
    cand = sorted(cand, key=lambda c: (c not in cfg().covariates.names, list(ss.df.columns).index(c)))
    opts, i = opt(cand, s.km_subgroup_variable)
    c1, c2, c3 = st.columns([2, 2, 1])
    var = c1.selectbox(tx("Subgroup variable", "Variable de subgrupos"), opts, index=i, format_func=fmt_none, key="km_sub_var",
                       help=tx("For example sex, categorized age or any baseline variable.",
                               "Por ejemplo sexo, edad categorizada o cualquier variable basal."))
    s.km_subgroup_variable = var
    if not var:
        st.caption(tx("Choose a variable to draw the curves; the selection is added to the report.",
                      "Elija una variable para dibujar las curvas; la selección se añade al informe."))
        return
    num = pd.to_numeric(data[var], errors="coerce")
    if num.notna().sum() == data[var].notna().sum() and num.nunique() > 6:
        cuts = c2.text_input(tx("Cut points (comma separated; empty = quantile groups)",
                                "Puntos de corte (separados por comas; vacío = grupos por cuantiles)"),
                             ", ".join(f"{x:g}" for x in s.km_subgroup_cutpoints), key="km_sub_cuts")
        try:
            s.km_subgroup_cutpoints = [float(x) for x in cuts.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error(tx("Cut points must be numeric.", "Los puntos de corte deben ser numéricos."))
        if not s.km_subgroup_cutpoints:
            s.km_subgroup_groups = int(c3.number_input(tx("Groups", "Grupos"), 2, 6, int(s.km_subgroup_groups), key="km_sub_groups"))
    else:
        s.km_subgroup_cutpoints = []
    weighted = cfg().weighting.method != "none"
    sg = subgroup_curves(data, cfg(), var, s.km_subgroup_cutpoints, s.km_subgroup_groups)
    if sg is None:
        return
    ncol = min(3, len(sg.centers))
    with (st.columns([ncol, 3 - ncol])[0] if ncol < 3 else st.container()):   # keep the panel size of the 3-column layout
        fig(F.subgroup_km_plot(sg, var, weighted, cfg().outcome.time_unit, ss.lang, cfg().horizon.max_followup))
    lab, order = subgroup_labels(data[var], s.km_subgroup_cutpoints, s.km_subgroup_groups)
    n = pd.crosstab(lab, data["ttf_treat"].map({1: labels()[0], 0: labels()[1]})).reindex(order)
    st.dataframe(n, width="stretch")
    st.caption(tx("Descriptive analysis. Adjusted curves use the weights of the primary analysis; the propensity score is not "
                  "re-estimated within subgroups, so balance within each subgroup is not guaranteed.",
                  "Análisis descriptivo. Las curvas ajustadas usan los pesos del análisis principal; el propensity score no se "
                  "reestima dentro de los subgrupos, por lo que el balance dentro de cada subgrupo no está garantizado.")
               if weighted else tx("Descriptive, unadjusted analysis.", "Análisis descriptivo sin ajuste."))


def render_centers(core):
    from ttf.outcome.centers import center_curves, center_effects

    st.markdown(tx("### By center (exploratory)", "### Por centro (exploratorio)"))
    data = core.adjustment.data
    cc = center_curves(data, cfg())
    ce = center_effects(data, cfg())
    if cc is None or ce is None:
        st.info(tx("Center analyses need a time-to-event outcome and a center variable (Step 11).",
                   "Los análisis por centro requieren un desenlace de tiempo hasta el evento y una variable de centro (paso 11)."))
        return
    c1, c2 = st.columns(2)
    kind = c1.radio(tx("Curves", "Curvas"), ["km", "na"], horizontal=True,
                    format_func={"km": "Kaplan-Meier", "na": tx("Nelson-Aalen cumulative hazard", "Hazard acumulado de Nelson-Aalen")}.get,
                    key="center_kind")
    weighted = c2.checkbox(tx("Weighted", "Ponderado"), value=cfg().weighting.method != "none", disabled=cfg().weighting.method == "none",
                           key="center_weighted")
    fig(F.center_curves_plot(cc, kind, weighted, cfg().outcome.time_unit, ss.lang, cfg().horizon.max_followup))
    if ce.n_estimable:
        fig(F.center_forest(ce, ss.lang))
    h, it = ce.heterogeneity, ce.interaction
    m = st.columns(4)
    if ce.stratified:
        metric(m[0], tx("HR stratified by center", "HR estratificado por centro"), f"{ce.stratified['HR']:.2f}",
               ci(ce.stratified["lower"], ce.stratified["upper"]))
    if h.get("k", 0) >= 2:
        metric(m[1], tx("Cochran Q (p)", "Q de Cochran (p)"), f"{h['Q']:.2f}", tx(f"df {h['df']}, p = {T.fmt_p(h['p_value'])}",
                                                                                  f"gl {h['df']}, p = {T.fmt_p(h['p_value'])}"))
        m[2].metric("I²", f"{h['I2']:.0f}%")
        metric(m[3], tx("Treatment × center interaction", "Interacción tratamiento × centro"), T.fmt_p(it.get("p_value")),
               f"Wald χ² = {it.get('chisq', float('nan')):.2f}")
    st.dataframe(table(ce.table.round(3)), hide_index=True, width="stretch")
    st.caption(loc(ce.clustered_note, ss.lang) + " " + tx("Few centers imply low power: a non-significant heterogeneity test does not "
                                                          "demonstrate homogeneity.",
                                                          "Pocos centros implican baja potencia: una prueba de heterogeneidad no "
                                                          "significativa no demuestra homogeneidad."))
    for i in ce.issues:
        (st.warning if i.severity == WARNING else st.info)(loc(i.message, ss.lang))


SENS_LABELS = {
    "unadjusted": tx("Unadjusted (crude) analysis", "Análisis sin ajustar (crudo)"),
    "weighting_method": tx("Another weighting method", "Otro método de ponderación"),
    "truncation": tx("Weight truncation", "Truncamiento de pesos"), "ps_trimming": tx("Propensity score trimming", "Trimming por propensity score"),
    "ps_covariates": tx("Alternative PS specification (remove covariates)", "Especificación alternativa del PS (quitar covariables)"),
    "horizon": tx("Different time horizon", "Otro horizonte temporal"),
    "subgroup": tx("Subgroup analysis (exploratory)", "Análisis de subgrupos (exploratorio)"),
    "exclude_level": tx("Exclude a category", "Excluir una categoría"), "restrict_centers": tx("Restrict to centers", "Restringir a centros"),
    "leave_one_center_out": tx("Leave one center out", "Excluir un centro cada vez"),
    "restrict": tx("Restrict to a clinical characteristic", "Restringir a una característica clínica"),
    "stratify_center": tx("Cox stratified by center", "Cox estratificado por centro"),
    "missing_strategy": tx("Missing indicator for categorical covariates", "Categoría 'faltante' en covariables categóricas"),
}


def page_sensitivity():
    header(tx("Step 11 · Sensitivity and subgroup analyses", "Paso 11 · Análisis de sensibilidad y de subgrupos"),
           tx("Each analysis repeats the whole adjustment process. No analysis is selected automatically as the best one.",
              "Cada análisis repite todo el proceso de ajuste. Ningún análisis se selecciona automáticamente como el mejor."))
    if need_data():
        return
    ctr = cfg().center
    c1, c2, c3 = st.columns(3)
    opts, i = opt(columns(("categorical", "binary", "ordinal")), ctr.variable)
    ctr.variable = c1.selectbox(tx("Center variable", "Variable de centro"), opts, index=i, format_func=fmt_none)
    ctr.min_participants = c2.number_input(tx("Minimum participants per center", "Mínimo de participantes por centro"), 1, 10000,
                                           ctr.min_participants)
    ctr.min_events = c3.number_input(tx("Minimum events per center", "Mínimo de eventos por centro"), 1, 10000, ctr.min_events)
    lst = cfg().sensitivity.analyses
    st.markdown(tx("#### Planned analyses", "#### Análisis planificados"))
    for k, s in enumerate(lst):
        cc = st.columns([6, 1])
        cc[0].write(f"**{s.label}** · {SENS_LABELS.get(s.type, s.type)} · `{json.dumps(s.params)}`"
                    + (tx(" · exploratory", " · exploratorio") if s.exploratory else ""))
        if cc[1].button(tx("Remove", "Quitar"), key=f"rm_{k}"):
            lst.pop(k)
            st.rerun()
    with st.expander(tx("Add an analysis", "Agregar un análisis"), expanded=not lst):
        t = st.selectbox(tx("Type", "Tipo"), list(SENS_LABELS), format_func=SENS_LABELS.get)
        params = {}
        cols = list(ss.df.columns)
        if t == "weighting_method":
            params["method"] = st.selectbox(tx("Method", "Método"), ["iptw", "stabilized_iptw", "overlap", "att", "matching"],
                                            format_func=WEIGHTING_METHOD_LABELS.get)
        elif t == "truncation":
            params["truncation"] = st.selectbox(tx("Truncation", "Truncamiento"), ["p1_99", "p2.5_97.5", "p5_95"],
                                                format_func=TRUNCATION_LABELS.get)
        elif t == "ps_trimming":
            params["ps_trimming"] = "symmetric"
            params["lower"] = st.number_input(tx("a (keep a ≤ PS ≤ 1 − a)", "a (conservar a ≤ PS ≤ 1 − a)"), 0.01, 0.49, 0.1)
        elif t == "ps_covariates":
            params["remove"] = multiselect(st, tx("Covariates to remove", "Covariables que se quitan"), cfg().covariates.names)
        elif t == "horizon":
            params["max_followup"] = st.number_input(tx(f"Maximum follow-up ({cfg().outcome.time_unit})",
                                                        f"Seguimiento máximo ({unit(cfg().outcome.time_unit)})"), 1.0, 1e5, 36.0)
        elif t in ("subgroup", "exclude_level"):
            v = st.selectbox(tx("Variable", "Variable"), cols)
            lv = sorted(ss.df[v].dropna().astype(str).unique().tolist())
            if t == "subgroup":
                params = {"variable": v, "levels": multiselect(st, tx("Levels (one analysis per level)", "Niveles (un análisis por nivel)"),
                                                                  lv, default=lv[:2])}
            else:
                params = {"variable": v, "level": st.selectbox(tx("Level to exclude", "Nivel que se excluye"), lv)}
        elif t == "restrict_centers" and ctr.variable:
            params["centers"] = multiselect(st, tx("Centers", "Centros"), sorted(ss.df[ctr.variable].dropna().astype(str).unique()))
        elif t == "restrict":
            v = st.selectbox(tx("Variable", "Variable"), cols)
            op = st.selectbox(tx("Operator", "Operador"), list(CRITERION_OPERATORS))
            val = st.text_input(tx("Value", "Valor"))
            params["criterion"] = {"variable": v, "operator": op, "value": val, "kind": "inclusion", "label": f"{v} {op} {val}"}
        elif t == "missing_strategy":
            params["missing_data"] = "missing_indicator"
        label = st.text_input(tx("Label", "Etiqueta"), SENS_LABELS[t])
        if st.button(tx("Add", "Agregar")):
            lst.append(SensitivitySpec(label, t, params, t == "subgroup"))
            st.rerun()
    if any(s.type == "subgroup" for s in lst):
        st.warning(tx("Subgroup analyses are exploratory. Several subgroups imply multiple comparisons; no correction is applied "
                      "and differences between subgroups may arise by chance.",
                      "Los análisis de subgrupos son exploratorios. Varios subgrupos implican comparaciones múltiples; no se aplica "
                      "corrección y las diferencias entre subgrupos pueden deberse al azar."), icon="⚠")
    if st.button(tx("Run sensitivity analyses", "Ejecutar análisis de sensibilidad"), type="primary"):
        from ttf.sensitivity import run_sensitivity_analyses
        core = core_result()
        if core.blocked:
            st.error(tx("The primary analysis has critical problems.", "El análisis principal tiene problemas críticos."))
        else:
            with st.spinner(tx("Running...", "Ejecutando...")):
                ss.sens = run_sensitivity_analyses(ss.df, cfg(), core)
    if ss.get("sens") is not None:
        tab, iss = ss.sens
        st.dataframe(table(T.sensitivity_display(tab, cfg().outcome.time_unit)), hide_index=True, width="stretch")
        if tab["HR"].notna().sum() > 1:
            fig(F.forest_plot(tab, lang=ss.lang))
        for i in iss:
            (st.warning if i.severity == WARNING else st.info)(loc(i.message, ss.lang))
    if ctr.variable:
        core = core_result()
        if core and core.adjustment is not None:
            from ttf.pipeline import center_table
            st.markdown(tx("#### Description by center", "#### Descripción por centro"))
            st.dataframe(table(center_table(core, cfg()).round(2)), hide_index=True, width="stretch")


def _mv_key() -> str:
    c = cfg().copy()
    c.multiverse.enabled = True
    c.created_at = ""
    c.report = type(c.report)()
    c.sensitivity.analyses = []
    return c.to_json() + str(c.data.sha256)


def page_multiverse():
    from ttf.multiverse import localize

    header(tx("Step 11b · Multiverse of target trials (optional)", "Paso 11b · Multiverso de ensayos objetivo (opcional)"),
           tx("Vary defensible methodological decisions jointly and display every estimate as a specification curve. "
              "It describes how much the effect depends on analytical choices; it is not a hypothesis test and must not be used "
              "to pick a preferred specification.",
              "Varíe conjuntamente decisiones metodológicas defendibles y muestre cada estimación en una curva de especificación. "
              "Describe cuánto depende el efecto de las decisiones analíticas; no es una prueba de hipótesis y no debe usarse para "
              "elegir una especificación preferida."))
    if need_data():
        return
    mv = cfg().multiverse
    mv.enabled = st.toggle(tx("Include the multiverse in the final analysis and report", "Incluir el multiverso en el análisis final y en el informe"),
                           mv.enabled)
    st.caption(tx("An empty selection keeps a decision fixed at the value of the primary analysis; the primary analysis is always included.",
                  "Una selección vacía mantiene la decisión fija en el valor del análisis principal; el análisis principal siempre se incluye."))
    c1, c2 = st.columns(2)
    wl = {k: v for k, v in WEIGHTING_METHOD_LABELS.items() if k in ("iptw", "stabilized_iptw", "overlap", "att", "matching", "none")}
    mv.weighting_methods = multiselect(c1, tx("Weighting methods (changing the method may change the estimand)",
                                             "Métodos de ponderación (cambiar el método puede cambiar el estimando)"), list(wl),
                                          default=[x for x in mv.weighting_methods if x in wl], format_func=wl.get)
    tl = {k: v for k, v in TRUNCATION_LABELS.items() if k != "custom"}
    mv.truncations = multiselect(c2, tx("Weight truncation", "Truncamiento de pesos"), list(tl), default=[x for x in mv.truncations if x in tl],
                                    format_func=tl.get)
    trim_opts = [0.0, 0.01, 0.025, 0.05, 0.1]
    mv.trimming_levels = multiselect(c1, tx("Symmetric PS trimming a (keep a ≤ PS ≤ 1 − a; 0 = none)",
                                           "Trimming simétrico del PS a (conservar a ≤ PS ≤ 1 − a; 0 = ninguno)"), trim_opts,
                                        default=[x for x in mv.trimming_levels if x in trim_opts])
    ml = {"complete_case": tx("Complete-case", "Casos completos"), "missing_indicator": tx("Missing category", "Categoría 'faltante'")}
    mv.missing_strategies = multiselect(c2, tx("Missing covariate data", "Datos faltantes en covariables"), list(ml),
                                           default=[x for x in mv.missing_strategies if x in ml], format_func=ml.get)
    mv.optional_covariates = multiselect(c1, tx("Optional covariates (included / excluded)", "Covariables opcionales (incluidas / excluidas)"),
                                            cfg().covariates.names, default=[x for x in mv.optional_covariates if x in cfg().covariates.names])
    crit = cfg().population.criteria
    crit_labels = {i: (c.label or f"{c.kind}: {c.variable} {c.operator} {c.value}") for i, c in enumerate(crit)}
    mv.optional_criteria = multiselect(c2, tx("Optional eligibility criteria (applied / not applied)",
                                             "Criterios de elegibilidad opcionales (aplicados / no aplicados)"), list(crit_labels),
                                          default=[i for i in mv.optional_criteria if i in crit_labels], format_func=crit_labels.get)
    u = cfg().outcome.time_unit
    hz = c1.text_input(tx(f"Alternative time horizons ({u}, comma separated; 0 = full follow-up)",
                          f"Horizontes temporales alternativos ({unit(u)}, separados por comas; 0 = seguimiento completo)"),
                       ", ".join(f"{x:g}" for x in mv.horizons), key="mv_horizons")
    try:
        mv.horizons = [float(x) for x in hz.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        c1.error(tx("Horizons must be numeric.", "Los horizontes deben ser numéricos."))
    if cfg().center.variable:
        mv.stratify_center = [True, False] if c2.checkbox(tx("Cox stratified and not stratified by center",
                                                             "Cox estratificado y no estratificado por centro"),
                                                          bool(mv.stratify_center)) else []
    mv.max_specifications = int(c2.number_input(tx("Maximum number of specifications (random sample above it)",
                                                   "Número máximo de especificaciones (muestra aleatoria por encima)"), 10, 5000,
                                                int(mv.max_specifications), step=10))
    from ttf.multiverse import dimensions, n_specifications, run_multiverse
    n = n_specifications(cfg())
    run_n = min(n, mv.max_specifications)
    mins = max(1, round(run_n * 0.3 / 60))
    st.info(tx(f"{len(dimensions(cfg()))} decisions vary; {n} possible specifications; {run_n} will be analysed (about {mins} min).",
               f"Varían {len(dimensions(cfg()))} decisiones; {n} especificaciones posibles; se analizarán {run_n} (alrededor de {mins} min)."))
    if cfg().outcome.type != "time_to_event":
        st.warning(tx("The multiverse is available for time-to-event outcomes.",
                      "El multiverso está disponible para desenlaces de tiempo hasta el evento."))
        return
    if st.button(tx("Run multiverse", "Ejecutar multiverso"), type="primary", disabled=n <= 1):
        core = core_result()
        if core is None or core.blocked:
            st.error(tx("The primary analysis has critical problems; resolve them first.",
                        "El análisis principal tiene problemas críticos; resuélvalos primero."))
        else:
            running = tx("Running specifications", "Ejecutando especificaciones")
            bar = st.progress(0.0, running)
            ss.multiverse_result = run_multiverse(ss.df, cfg(), progress=lambda f: bar.progress(min(f, 1.0), running))
            ss.multiverse_key = _mv_key()
            bar.empty()
    r = ss.get("multiverse_result")
    if r is None:
        return
    s = r.summary
    m = st.columns(4)
    m[0].metric(tx("Specifications (estimable)", "Especificaciones (estimables)"), f"{s['n_specifications']} ({s['n_estimable']})")
    if s.get("n_estimable"):
        metric(m[1], tx("Median HR", "HR mediano"), f"{s['hr_median']:.2f}",
               tx(f"IQR {s['hr_q1']:.2f} to {s['hr_q3']:.2f}; range {s['hr_min']:.2f} to {s['hr_max']:.2f}",
                  f"RIC {s['hr_q1']:.2f} a {s['hr_q3']:.2f}; rango {s['hr_min']:.2f} a {s['hr_max']:.2f}"))
        metric(m[2], tx("CI entirely below 1", "IC completamente bajo 1"), f"{s['pct_ci_below_1']:.0f}%",
               tx(f"includes 1: {s['pct_ci_includes_1']:.0f}%; above 1: {s['pct_ci_above_1']:.0f}%",
                  f"incluye 1: {s['pct_ci_includes_1']:.0f}%; sobre 1: {s['pct_ci_above_1']:.0f}%"))
        if "variance_ratio" in s:
            metric(m[3], tx("Specification / sampling variance", "Varianza entre especificaciones / muestral"), f"{s['variance_ratio']:.2f}",
                   tx("variance of log HR across specifications relative to the mean sampling variance",
                      "varianza del log HR entre especificaciones respecto de la varianza muestral promedio"))
        fig(F.specification_curve(r, ss.lang))
    for note in r.notes:
        st.caption(loc(note, ss.lang))
    if len(r.influence):
        st.markdown(tx("#### Influence of each decision (descriptive)", "#### Influencia de cada decisión (descriptiva)"))
        fig(F.decision_influence_plot(r.influence, ss.lang))
        infl = r.influence.round(3)
        if ss.lang == "es":
            for col in ("decision", "option", "reference"):
                if col in infl:
                    infl[col] = infl[col].map(lambda v: localize(v, "es"))
        st.dataframe(table(infl), hide_index=True, width="stretch")
    st.markdown(tx("#### All specifications", "#### Todas las especificaciones"))
    st.dataframe(table(r.table.round(4)), hide_index=True, width="stretch")
    st.download_button(tx("Specifications (CSV)", "Especificaciones (CSV)"), r.table.to_csv(index=False), "ttf_multiverse.csv", "text/csv")


# ---------------------------------------------------------------------------
# Step 12 · Cost-effectiveness analysis (optional)
# ---------------------------------------------------------------------------

CEA_SUBSTEPS = [
    ("perspective", "1. Perspective", "1. Perspectiva"),
    ("horizon", "2. Time horizon", "2. Horizonte temporal"),
    ("currency", "3. Currency and discounting", "3. Moneda y descuento"),
    ("costs", "4. Cost data", "4. Datos de costos"),
    ("measure", "5. Effectiveness measure", "5. Medida de efectividad"),
    ("estimation", "6. Effectiveness estimation", "6. Estimación de la efectividad"),
    ("base", "7. Base case", "7. Caso base"),
    ("sensitivity", "8. Sensitivity analysis", "8. Análisis de sensibilidad"),
    ("psa", "9. Probabilistic analysis", "9. Análisis probabilístico"),
    ("results", "10. Results", "10. Resultados"),
    ("report", "11. Report", "11. Informe"),
]

CEA_HELP = {
    "perspective": (
        "The perspective defines whose costs are counted. The healthcare system, provider and payer perspectives include medical "
        "costs; the societal perspective adds costs borne by patients and society (out-of-pocket costs, travel, productivity losses, "
        "informal care); the patient perspective counts only the patient's costs. TTF limits the cost categories to those of the "
        "chosen perspective and does not judge which perspective is appropriate.",
        "La perspectiva define qué costos se cuentan. Las perspectivas del sistema de salud, del prestador y del pagador incluyen costos "
        "médicos; la perspectiva social agrega los costos que asumen los pacientes y la sociedad (gasto de bolsillo, traslados, pérdidas "
        "de productividad, cuidado informal); la del paciente cuenta solo sus costos. TTF limita las categorías de costo a las de la "
        "perspectiva elegida y no juzga cuál es la adecuada."),
    "horizon": (
        "The time horizon is the period over which costs and effects are counted. Within the observed follow-up, survival comes from "
        "the weighted Kaplan-Meier curves of the emulated trial. A longer horizon requires extrapolating survival with a parametric "
        "model that you choose in step 6; TTF never extrapolates automatically.",
        "El horizonte temporal es el periodo en que se cuentan costos y efectos. Dentro del seguimiento observado, la supervivencia proviene "
        "de las curvas de Kaplan-Meier ponderadas del ensayo emulado. Un horizonte mayor requiere extrapolar la supervivencia con un modelo "
        "paramétrico que usted elige en el paso 6; TTF nunca extrapola automáticamente."),
    "currency": (
        "All costs are expressed in one currency and price year. Parameters in another currency or year are converted with the rates "
        "and inflation factors you enter. Discounting gives less weight to future costs and effects; enter the annual rates explicitly "
        "(0% is a valid choice). TTF does not assume any rate.",
        "Todos los costos se expresan en una moneda y un año de precios. Los parámetros en otra moneda o año se convierten con los tipos "
        "de cambio y factores de inflación que usted introduce. El descuento da menos peso a los costos y efectos futuros; introduzca las "
        "tasas anuales explícitamente (0% es una opción válida). TTF no asume ninguna tasa."),
    "costs": (
        "Costs are built from patient-level data of the emulated trial or of a file linked by the participant identifier (observed "
        "costs, or quantities of resources multiplied by unit costs), from fixed amounts per patient, or from costs per unit of time "
        "alive, progression-free or after progression. Every parameter records its source. Missing economic data are never imputed.",
        "Los costos se construyen con datos individuales del ensayo emulado o de un archivo vinculado por el identificador del participante "
        "(costos observados, o cantidades de recursos multiplicadas por costos unitarios), con montos fijos por paciente o con costos por "
        "unidad de tiempo con vida, libre de progresión o tras la progresión. Cada parámetro registra su fuente. Los datos económicos "
        "faltantes nunca se imputan."),
    "measure": (
        "Effectiveness is an observable clinical outcome: survival time, life years, progression-free time, or events avoided. The "
        "hazard ratio describes relative differences in event rates and is not used as incremental effectiveness.",
        "La efectividad es un desenlace clínico observable: tiempo de supervivencia, años de vida, tiempo libre de progresión o eventos "
        "evitados. La razón de riesgos describe diferencias relativas en las tasas de eventos y no se usa como efectividad incremental."),
    "estimation": (
        "Effectiveness is estimated in the target population of the emulated trial with the weights of the primary analysis. The "
        "restricted mean survival time (area under the survival curve up to the horizon) turns survival into an absolute quantity. "
        "When the horizon exceeds the follow-up, compare the parametric fits (AIC, BIC and the observed versus fitted curves) and "
        "choose one; the lowest AIC is shown for information only.",
        "La efectividad se estima en la población objetivo del ensayo emulado con los pesos del análisis principal. El tiempo medio de "
        "supervivencia restringido (área bajo la curva hasta el horizonte) transforma la supervivencia en una cantidad absoluta. Cuando el "
        "horizonte supera el seguimiento, compare los ajustes paramétricos (AIC, BIC y curvas observadas frente a ajustadas) y elija uno; el "
        "menor AIC se muestra solo como información."),
    "base": (
        "The incremental cost-effectiveness ratio (ICER) is the incremental cost divided by the incremental effectiveness. The net "
        "monetary benefit (NMB = E × λ − C) uses a willingness-to-pay threshold λ that you enter; TTF does not set a universal "
        "threshold. Results are described by their position on the cost-effectiveness plane, without recommending a strategy.",
        "La razón de costo-efectividad incremental (ICER) es el costo incremental dividido por la efectividad incremental. El beneficio "
        "monetario neto (BMN = E × λ − C) usa un umbral de disposición a pagar λ que usted introduce; TTF no fija un umbral universal. Los "
        "resultados se describen según su posición en el plano de costo-efectividad, sin recomendar una estrategia."),
    "sensitivity": (
        "One-way analysis varies one parameter at a time between a low and a high value (tornado diagram); two-way analysis varies two "
        "parameters jointly; scenarios change structural choices (survival model, horizon, cost structure) and are reported separately.",
        "El análisis univariado varía un parámetro a la vez entre un valor bajo y uno alto (diagrama de tornado); el de dos vías varía dos "
        "parámetros a la vez; los escenarios cambian decisiones estructurales (modelo de supervivencia, horizonte, estructura de costos) y "
        "se informan por separado."),
    "psa": (
        "The probabilistic analysis draws the economic parameters from their distributions (gamma for costs, beta for probabilities, "
        "normal or log-normal for other quantities) and, optionally, the sampling uncertainty of the clinical and resource-use data. "
        "Each simulation gives costs, effects, increments, ICER and net monetary benefit; the acceptability curve summarises them.",
        "El análisis probabilístico muestrea los parámetros económicos de sus distribuciones (gamma para costos, beta para probabilidades, "
        "normal o log-normal para otras cantidades) y, opcionalmente, la incertidumbre muestral de los datos clínicos y de uso de recursos. "
        "Cada simulación entrega costos, efectos, incrementos, ICER y beneficio monetario neto; la curva de aceptabilidad los resume."),
    "results": (
        "Uncertainty is shown by source: sampling uncertainty of the clinical data, parameter uncertainty of costs and other inputs, and "
        "structural uncertainty (survival model, horizon, cost structure, effectiveness definition) explored with scenarios.",
        "La incertidumbre se muestra según su origen: incertidumbre muestral de los datos clínicos, incertidumbre de los parámetros de "
        "costo y otros insumos, e incertidumbre estructural (modelo de supervivencia, horizonte, estructura de costos, definición de "
        "efectividad) explorada con escenarios."),
    "report": (
        "The report follows the requested structure (objective to limitations), adds the CHEERS 2022 checklist and the traceability of "
        "every result, and states that the results depend on the data and assumptions entered by the user.",
        "El informe sigue la estructura solicitada (objetivo a limitaciones), agrega la lista CHEERS 2022 y la trazabilidad de cada "
        "resultado, e indica que los resultados dependen de los datos y supuestos introducidos por el usuario."),
}


def _nan(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()) else v


def _int(v):
    v = _nan(v)
    try:
        return None if v is None else int(float(v))
    except (TypeError, ValueError):
        return None


def _float(v):
    v = _nan(v)
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _what_is_this(key: str):
    with st.expander(tx("What is this?", "¿Qué es esto?"), icon=":material/help:"):
        st.markdown(tx(*CEA_HELP[key]))


def _cea_money(x) -> str:
    from ttf.economics.figures import fmt_money

    return fmt_money(x, eco().analysis_settings.currency_code)


def _cea_inherited():
    core = core_result()
    s = core.survival
    c = cfg()
    lt, lc = labels()
    with st.container(border=True):
        st.markdown(tx("**Clinical information inherited from the target trial emulation** (read only)",
                       "**Información clínica heredada de la emulación del ensayo objetivo** (solo lectura)"))
        data = core.adjustment.data if core.adjustment is not None else core.cohort.data
        hr = s.hr() if s is not None else None
        rows = [(tx("Intervention", "Intervención"), lt), (tx("Comparator", "Comparador"), lc),
                (tx("Primary outcome", "Desenlace principal"), c.outcome.name or c.outcome.event_indicator_variable or ""),
                (tx("Follow-up (maximum)", "Seguimiento (máximo)"), f"{data['ttf_time'].max():.1f} {unit(c.outcome.time_unit)}"),
                (tx("Sample size", "Tamaño muestral"), f"{len(data):,}"),
                ("HR", (f"{hr['HR']:.2f} " if hr else "NA ") + tx("(not used as effectiveness)", "(no se usa como efectividad)"))]
        cols = st.columns(3)
        for j, (k, v) in enumerate(rows):
            cols[j % 3].markdown(f"<span style='color:#8b8a85;font-size:.85rem'>{k}</span><br><b>{v}</b>", unsafe_allow_html=True)
        st.caption(tx("Population: ", "Población: ") + (eco().analysis_settings.population_description or c.population.description or ""))


def _cea_issues(r):
    for i in r.base.issues:
        (st.error if i.severity == CRITICAL else st.warning if i.severity == WARNING else st.info)(loc(i.message, ss.lang))


def page_economics():
    header(tx("Step 12 · Cost-effectiveness analysis (optional)", "Paso 12 · Análisis de costo-efectividad (opcional)"),
           tx("Target trial emulation → clinical effectiveness → costs → incremental effectiveness → ICER → uncertainty. Only "
              "cost-effectiveness analysis with clinical outcomes (no QALYs or utilities).",
              "Emulación del ensayo objetivo → efectividad clínica → costos → efectividad incremental → ICER → incertidumbre. Solo "
              "análisis de costo-efectividad con desenlaces clínicos (sin AVAC ni utilidades)."))
    if need_data():
        return
    s = eco().analysis_settings
    s.enabled = st.toggle(tx("Include a cost-effectiveness analysis", "Incluir un análisis de costo-efectividad"), s.enabled,
                          key="cea_enabled")
    if not s.enabled:
        st.info(tx("This step is optional. The clinical analysis is not affected by it.",
                   "Este paso es opcional. El análisis clínico no se ve afectado."))
        return
    core = core_result()
    if core is None or core.survival is None or core.blocked:
        st.error(tx("The economic evaluation needs a completed time-to-event emulation without critical problems.",
                    "La evaluación económica requiere una emulación completa de tiempo hasta el evento sin problemas críticos."))
        return
    _cea_inherited()
    keys = [k for k, _, _ in CEA_SUBSTEPS]
    names = {k: tx(en, es) for k, en, es in CEA_SUBSTEPS}
    if ss.get("cea_sub") not in keys:
        ss.cea_sub = keys[0]
    sub = st.radio(tx("Section", "Sección"), keys, format_func=names.get, horizontal=True, key="cea_sub", label_visibility="collapsed")
    st.markdown(f"### {names[sub]}")
    _what_is_this(sub)
    {"perspective": _cea_perspective, "horizon": _cea_horizon, "currency": _cea_currency, "costs": _cea_costs,
     "measure": _cea_measure, "estimation": _cea_estimation, "base": _cea_base, "sensitivity": _cea_sensitivity,
     "psa": _cea_psa, "results": _cea_results, "report": _cea_report}[sub]()
    i = keys.index(sub)
    c1, _, c3 = st.columns([1, 3, 1])
    if i > 0:
        c1.button(tx("← Previous section", "← Sección anterior"), key="cea_prev", width="stretch",
                  on_click=lambda: ss.__setitem__("cea_sub", keys[i - 1]))
    if i < len(keys) - 1:
        c3.button(tx("Next section →", "Sección siguiente →"), key="cea_next", width="stretch",
                  on_click=lambda: ss.__setitem__("cea_sub", keys[i + 1]))


def _cea_perspective():
    from ttf.economics.config import PERSPECTIVE_CATEGORIES, PERSPECTIVES
    from ttf.economics.labels import CATEGORY, PERSPECTIVE, lab

    s = eco().analysis_settings
    s.perspective = st.selectbox(tx("Economic perspective", "Perspectiva económica"), list(PERSPECTIVES),
                                 index=list(PERSPECTIVES).index(s.perspective), format_func={k: lab(PERSPECTIVE, k, ss.lang) for k in PERSPECTIVES}.get,
                                 key="cea_perspective")
    st.caption(tx("Cost categories that can be entered under this perspective: ", "Categorías de costo que pueden incorporarse bajo esta "
                  "perspectiva: ") + ", ".join(lab(CATEGORY, c, ss.lang) for c in PERSPECTIVE_CATEGORIES[s.perspective]))
    s.objective = st.text_area(tx("Objective of the economic evaluation", "Objetivo de la evaluación económica"), s.objective, key="cea_obj")
    s.population_description = st.text_input(tx("Target population", "Población objetivo"),
                                             s.population_description or cfg().population.description, key="cea_pop")


def _cea_horizon():
    from ttf.economics.config import HORIZONS
    from ttf.economics.labels import HORIZON, lab

    s = eco().analysis_settings
    core = core_result()
    fu = core.adjustment.data["ttf_time"].max()
    u = cfg().outcome.time_unit
    s.horizon = st.radio(tx("Time horizon", "Horizonte temporal"), list(HORIZONS), index=list(HORIZONS).index(s.horizon),
                         format_func={k: lab(HORIZON, k, ss.lang) for k in HORIZONS}.get, horizontal=True, key="cea_horizon")
    if s.horizon == "custom":
        s.horizon_custom_years = st.number_input(tx("Horizon (years)", "Horizonte (años)"), 0.1, 100.0,
                                                 float(s.horizon_custom_years or 5.0), key="cea_hcustom")
    if s.horizon == "lifetime":
        s.lifetime_years = st.number_input(tx("Upper limit of the lifetime horizon (years from time zero)",
                                              "Límite superior del horizonte de toda la vida (años desde el tiempo cero)"),
                                           1.0, 100.0, float(s.lifetime_years), key="cea_life")
        st.warning(tx("Lifetime analysis may require extrapolation beyond the observed follow-up period.",
                      "El análisis de toda la vida puede requerir extrapolación más allá del periodo de seguimiento observado."),
                   icon=":material/warning:")
    st.caption(tx(f"Maximum observed follow-up: {fu:.1f} {unit(u)} ({fu * DAYS_PER_UNIT[u] / 365.25:.2f} years). A longer horizon "
                  "requires choosing an extrapolation model in section 6.",
                  f"Seguimiento máximo observado: {fu:.1f} {unit(u)} ({fu * DAYS_PER_UNIT[u] / 365.25:.2f} años). Un horizonte mayor "
                  "requiere elegir un modelo de extrapolación en la sección 6."))


def _cea_currency_changed():
    """Exchange rates refer to the analysis currency, so a change discards them and asks for the ones now needed."""
    from ttf.economics.config import CurrencyConversion

    s = eco().analysis_settings
    s.currency = ss.cea_cur
    if s.currency == "custom":
        s.currency_custom = ss.get("cea_curc", s.currency_custom)
    s.conversions = []
    s.conversions = [CurrencyConversion(c) for c in eco().unconverted_currencies()]
    ss.cea_ver = ss.get("cea_ver", 0) + 1


def _cea_currency():
    from ttf.economics.config import CURRENCIES, CurrencyConversion, InflationAdjustment
    from ttf.economics.labels import CURRENCY, lab

    s = eco().analysis_settings
    c1, c2, c3 = st.columns(3)
    s.currency = c1.selectbox(tx("Currency", "Moneda"), list(CURRENCIES), index=list(CURRENCIES).index(s.currency), key="cea_cur",
                              format_func={k: lab(CURRENCY, k, ss.lang) for k in CURRENCIES}.get, on_change=_cea_currency_changed)
    if s.currency == "custom":
        s.currency_custom = c2.text_input(tx("Currency code", "Código de la moneda"), s.currency_custom, key="cea_curc",
                                          on_change=_cea_currency_changed)
    s.price_year = _int(c3.number_input(tx("Price year", "Año de precios"), 1950, 2100, s.price_year, key="cea_py", placeholder="—"))
    ver = ss.get("cea_ver", 0)
    st.markdown(tx("**Currency conversion** (analysis units per unit of each currency)",
                   "**Conversión de moneda** (unidades de la moneda del análisis por unidad de cada moneda)"))
    conv = st.data_editor(pd.DataFrame([dataclasses.asdict(c) for c in s.conversions], columns=["currency", "rate", "source"]),
                          num_rows="dynamic", key=f"cea_conv_{ver}", width="stretch",
                          column_config={"currency": st.column_config.TextColumn(tx("currency", "moneda")),
                                         "rate": st.column_config.NumberColumn(tx("rate", "tipo de cambio")),
                                         "source": st.column_config.TextColumn(tx("source", "fuente"))})
    s.conversions = [CurrencyConversion(str(r["currency"]).strip(), _float(r["rate"]), str(_nan(r["source"]) or ""))
                     for _, r in conv.iterrows() if _nan(r["currency"])]
    missing = ", ".join(eco().unconverted_currencies())
    if missing:
        st.warning(tx(f"There are costs in {missing}. Enter the exchange rate to {s.currency_code} and its source: TTF does not assume "
                      "exchange rates, and the analysis stops until the rate is entered.",
                      f"Hay costos en {missing}. Introduzca el tipo de cambio a {s.currency_code} y su fuente: TTF no asume tipos de "
                      "cambio y el análisis se detiene hasta que se introduzca."))
    if s.wtp_thresholds:
        st.caption(tx(f"The willingness-to-pay thresholds of section 7 are read in {s.currency_code} and are not converted when the "
                      "currency changes; please review them.",
                      f"Los umbrales de disposición a pagar de la sección 7 se interpretan en {s.currency_code} y no se convierten al "
                      "cambiar la moneda; revíselos."))
    st.markdown(tx("**Inflation adjustment** (factor from each price year to the analysis price year)",
                   "**Ajuste por inflación** (factor desde cada año de precios al año de precios del análisis)"))
    inf = st.data_editor(pd.DataFrame([dataclasses.asdict(i) for i in s.inflation], columns=["price_year", "factor", "source"]),
                         num_rows="dynamic", key=f"cea_inf_{ver}", width="stretch",
                         column_config={"price_year": st.column_config.NumberColumn(tx("price year", "año de precios"), format="%d"),
                                        "factor": st.column_config.NumberColumn(tx("factor", "factor")),
                                        "source": st.column_config.TextColumn(tx("source", "fuente"))})
    s.inflation = [InflationAdjustment(_int(r["price_year"]), _float(r["factor"]), str(_nan(r["source"]) or ""))
                   for _, r in inf.iterrows() if _int(r["price_year"])]
    st.markdown(tx("**Discounting** (annual rates in %; not assumed by TTF)", "**Descuento** (tasas anuales en %; TTF no las asume)"))
    c1, c2 = st.columns(2)
    s.cost_discount_rate = _float(c1.number_input(tx("Cost discount rate (%)", "Tasa de descuento de costos (%)"), 0.0, 20.0,
                                                  s.cost_discount_rate, step=0.5, key="cea_dc", placeholder=tx("not specified", "no especificada")))
    s.effect_discount_rate = _float(c2.number_input(tx("Effect discount rate (%)", "Tasa de descuento de efectos (%)"), 0.0, 20.0,
                                                    s.effect_discount_rate, step=0.5, key="cea_de", placeholder=tx("not specified", "no especificada")))
    if s.cost_discount_rate is not None and s.effect_discount_rate is not None:
        st.caption(tx(f"Costs will be discounted at {s.cost_discount_rate:g}% annually. Effects will be discounted at "
                      f"{s.effect_discount_rate:g}% annually.",
                      f"Los costos se descontarán a {s.cost_discount_rate:g}% anual. Los efectos se descontarán a "
                      f"{s.effect_discount_rate:g}% anual."))


def _cea_variables() -> list[str]:
    cols = [c for c in ss.df.columns]
    lk = ss.get("cea_linked")
    if lk is not None:
        cols += [c for c in lk.columns if c not in cols]
    return cols


def _cea_costs():
    from ttf.economics import analysis as AN
    from ttf.economics.config import (
        COST_ARMS,
        COST_MODES,
        COST_TIMINGS,
        DISTRIBUTIONS,
        PARAMETER_KINDS,
        PERSPECTIVE_CATEGORIES,
        CostItem,
        CostParameter,
    )
    from ttf.economics.labels import (
        ARM,
        CATEGORY,
        DISTRIBUTION,
        KIND,
        MODE,
        TIMING,
        lab,
    )

    e = eco()
    ver = ss.get("cea_ver", 0)
    st.markdown(tx("#### Patient-level resource use and costs", "#### Uso de recursos y costos por paciente"))
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader(tx("Linked file with resource use or costs per patient (CSV or XLSX), optional",
                             "Archivo vinculado con uso de recursos o costos por paciente (CSV o XLSX), opcional"),
                          type=["csv", "xlsx", "xls"], key="cea_upload")
    if up is not None and up.name != e.cost_data.linked_filename:
        lk, meta = load_data(up.getvalue(), filename=up.name)
        ss.cea_linked = lk
        e.cost_data.linked_filename, e.cost_data.linked_sha256 = up.name, meta["sha256"]
    lk = ss.get("cea_linked")
    if lk is not None:
        c2.metric(tx("Linked file", "Archivo vinculado"), e.cost_data.linked_filename or "", f"{len(lk):,} {tx('rows', 'filas')}")
        opts = list(lk.columns)
        e.cost_data.linked_id_variable = c2.selectbox(tx("Identifier in the linked file", "Identificador en el archivo vinculado"), opts,
                                                      index=opts.index(e.cost_data.linked_id_variable) if e.cost_data.linked_id_variable in opts else 0,
                                                      key="cea_linkid")
    allvars = _cea_variables()
    o, i = opt(allvars, e.cost_data.progression_date_variable)
    e.cost_data.progression_date_variable = st.selectbox(tx("Date of progression (for progression-free survival and progression costs)",
                                                            "Fecha de progresión (para supervivencia libre de progresión y costos de progresión)"),
                                                         o, index=i, format_func=NONE_FMT(), key="cea_prog")
    st.markdown(tx("#### Cost parameters (unit costs and other parameters, with their source)",
                   "#### Parámetros de costo (costos unitarios y otros parámetros, con su fuente)"))
    kinds = {lab(KIND, k, ss.lang): k for k in PARAMETER_KINDS}
    dists = {lab(DISTRIBUTION, d, ss.lang): d for d in DISTRIBUTIONS}
    ptab = pd.DataFrame([{**dataclasses.asdict(p), "kind": lab(KIND, p.kind, ss.lang),
                          "distribution": lab(DISTRIBUTION, p.distribution, ss.lang) if p.distribution else ""} for p in e.cost_parameters],
                        columns=["name", "value", "unit", "kind", "currency", "price_year", "distribution", "se", "low", "high", "source",
                                 "publication", "author", "year", "doi", "url", "country", "notes", "synthetic"])
    ped = st.data_editor(ptab, num_rows="dynamic", key=f"cea_params_{ver}", width="stretch", column_config={
        "name": st.column_config.TextColumn(tx("parameter", "parámetro"), required=True),
        "value": st.column_config.NumberColumn(tx("value", "valor")), "unit": st.column_config.TextColumn(tx("unit", "unidad")),
        "kind": st.column_config.SelectboxColumn(tx("type", "tipo"), options=list(kinds)),
        "currency": st.column_config.TextColumn(tx("currency", "moneda")),
        "price_year": st.column_config.NumberColumn(tx("price year", "año de precios"), format="%d"),
        "distribution": st.column_config.SelectboxColumn(tx("PSA distribution", "distribución (PSA)"), options=list(dists)),
        "se": st.column_config.NumberColumn(tx("SE (PSA)", "EE (PSA)")), "low": st.column_config.NumberColumn(tx("low (DSA)", "bajo (DSA)")),
        "high": st.column_config.NumberColumn(tx("high (DSA)", "alto (DSA)")), "source": st.column_config.TextColumn(tx("source", "fuente")),
        "publication": st.column_config.TextColumn(tx("publication", "publicación")),
        "author": st.column_config.TextColumn(tx("author", "autor")), "year": st.column_config.NumberColumn(tx("year", "año"), format="%d"),
        "doi": st.column_config.TextColumn("DOI"), "url": st.column_config.TextColumn("URL"),
        "country": st.column_config.TextColumn(tx("country", "país")), "notes": st.column_config.TextColumn(tx("notes", "notas")),
        "synthetic": st.column_config.CheckboxColumn(tx("synthetic", "sintético"))})
    e.cost_parameters = [CostParameter(
        name=str(r["name"]).strip(), value=_float(r["value"]), unit=str(_nan(r["unit"]) or ""), kind=kinds.get(r["kind"], "cost"),
        currency=str(_nan(r["currency"]) or ""), price_year=_int(r["price_year"]), distribution=dists.get(r["distribution"], ""),
        se=_float(r["se"]), low=_float(r["low"]), high=_float(r["high"]), source=str(_nan(r["source"]) or ""),
        publication=str(_nan(r["publication"]) or ""), author=str(_nan(r["author"]) or ""), year=_int(r["year"]),
        doi=str(_nan(r["doi"]) or ""), url=str(_nan(r["url"]) or ""), country=str(_nan(r["country"]) or ""),
        notes=str(_nan(r["notes"]) or ""), synthetic=bool(r["synthetic"]) if _nan(r["synthetic"]) is not None else False)
        for _, r in ped.iterrows() if _nan(r["name"])]
    st.markdown(tx("#### Cost items", "#### Ítems de costo"))
    cats = {lab(CATEGORY, c, ss.lang): c for c in PERSPECTIVE_CATEGORIES[e.analysis_settings.perspective]}
    modes = {lab(MODE, m, ss.lang): m for m in COST_MODES}
    arms = {lab(ARM, a, ss.lang): a for a in COST_ARMS}
    tims = {lab(TIMING, t, ss.lang): t for t in COST_TIMINGS}
    pnames = [p.name for p in e.cost_parameters]
    itab = pd.DataFrame([{"name": it.name, "category": lab(CATEGORY, it.category, ss.lang), "mode": lab(MODE, it.mode, ss.lang),
                          "variable": it.variable or "", "parameter": it.parameter or "", "quantity_parameter": it.quantity_parameter or "",
                          "arm": lab(ARM, it.arm, ss.lang), "timing": lab(TIMING, it.timing, ss.lang), "currency": it.currency,
                          "price_year": it.price_year, "notes": it.notes} for it in e.cost_items],
                        columns=["name", "category", "mode", "variable", "parameter", "quantity_parameter", "arm", "timing", "currency",
                                 "price_year", "notes"])
    ied = st.data_editor(itab, num_rows="dynamic", key=f"cea_items_{ver}", width="stretch", column_config={
        "name": st.column_config.TextColumn(tx("item", "ítem"), required=True),
        "category": st.column_config.SelectboxColumn(tx("category", "categoría"), options=list(cats)),
        "mode": st.column_config.SelectboxColumn(tx("calculation", "cálculo"), options=list(modes)),
        "variable": st.column_config.SelectboxColumn(tx("data variable", "variable de datos"), options=[""] + allvars),
        "parameter": st.column_config.SelectboxColumn(tx("unit cost / rate", "costo unitario / tasa"), options=[""] + pnames),
        "quantity_parameter": st.column_config.SelectboxColumn(tx("fixed quantity", "cantidad fija"), options=[""] + pnames),
        "arm": st.column_config.SelectboxColumn(tx("applies to", "se aplica a"), options=list(arms)),
        "timing": st.column_config.SelectboxColumn(tx("timing", "temporalidad"), options=list(tims)),
        "currency": st.column_config.TextColumn(tx("currency (observed costs)", "moneda (costos observados)")),
        "price_year": st.column_config.NumberColumn(tx("price year (observed costs)", "año de precios (costos observados)"), format="%d"),
        "notes": st.column_config.TextColumn(tx("notes", "notas"))})
    e.cost_items = [CostItem(
        name=str(r["name"]).strip(), category=cats.get(r["category"], "custom"), mode=modes.get(r["mode"], "patient_value"),
        variable=_nan(r["variable"]), parameter=_nan(r["parameter"]), quantity_parameter=_nan(r["quantity_parameter"]),
        arm=arms.get(r["arm"], "both"), timing=tims.get(r["timing"], "time_zero"), currency=str(_nan(r["currency"]) or ""),
        price_year=_int(r["price_year"]), notes=str(_nan(r["notes"]) or "")) for _, r in ied.iterrows() if _nan(r["name"])]
    st.caption(tx("Items with the category “Other (custom)” are shown with their own name in the breakdown.",
                  "Los ítems con categoría «Otra (personalizada)» se muestran con su propio nombre en la descomposición."))
    r = cea_result()
    _cea_issues(r)
    if r.blocked:
        return
    b = r.base
    st.markdown(tx("#### Cost calculation", "#### Cálculo de costos"))
    cs = AN.cost_summary(b, ss.lang)
    for col in ("mean", "median", "sd", "lower", "upper"):
        cs[col] = cs[col].map(_cea_money)
    st.dataframe(cs.rename(columns={"strategy": tx("strategy", "estrategia"), "mean": tx("mean", "media"), "median": tx("median", "mediana"),
                                    "sd": tx("SD", "DE"), "lower": tx("95% CI lower", "IC 95% inf."), "upper": tx("95% CI upper", "IC 95% sup.")}),
                 hide_index=True, width="stretch")
    lt, lc = labels()
    m = st.columns(3)
    metric(m[0], tx(f"Mean cost, {lt}", f"Costo medio, {lt}"), _cea_money(b.arms[1].cost))
    metric(m[1], tx(f"Mean cost, {lc}", f"Costo medio, {lc}"), _cea_money(b.arms[0].cost))
    metric(m[2], tx("Incremental cost ΔC", "Costo incremental ΔC"), _cea_money(b.d_cost))
    st.latex(r"\Delta C = C_{Intervention} - C_{Comparator}")
    cat = AN.category_table(b, ss.lang)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(cat.assign(**{k: cat[k].map(_cea_money) for k in ("treated", "comparator", "difference")}).rename(
            columns={"category": tx("category", "categoría"), "treated": lt, "comparator": lc, "difference": tx("difference", "diferencia")}),
            hide_index=True, width="stretch")
        pick = st.selectbox(tx("Show the items of a category", "Mostrar los ítems de una categoría"),
                            [None] + list(cat["category"][:-1]), format_func=NONE_FMT(), key="cea_catpick")
        if pick:
            it = AN.item_table(r.inputs, b, ss.lang)
            it = it[it["category"] == pick]
            st.dataframe(it.assign(**{k: it[k].map(_cea_money) for k in ("treated", "comparator", "difference")}), hide_index=True,
                         width="stretch")
    with c2:
        from ttf.economics import figures as EFG

        fig(EFG.cost_breakdown(cat, (lt, lc), eco().analysis_settings.currency_code, ss.lang))
    with st.expander(tx("Individual cost per patient", "Costo individual por paciente")):
        st.dataframe(b.patient_costs, hide_index=True, width="stretch", height=320)


def _cea_measure():
    from ttf.economics.config import COUNT_MEASURES
    from ttf.economics.labels import MEASURE, MEASURE_GROUP, effect_unit, lab

    e = eco().effectiveness
    groups = list(MEASURE_GROUP)
    cur_g = next(g for g, (_, ms) in MEASURE_GROUP.items() if e.measure in ms)
    g = st.radio(tx("Type of measure", "Tipo de medida"), groups, index=groups.index(cur_g), horizontal=True,
                 format_func={k: tx(*MEASURE_GROUP[k][0]) for k in groups}.get, key="cea_mgroup")
    ms = list(MEASURE_GROUP[g][1])
    e.measure = st.radio(tx("Effectiveness measure", "Medida de efectividad"), ms, index=ms.index(e.measure) if e.measure in ms else 0,
                         format_func={k: lab(MEASURE, k, ss.lang) for k in ms}.get, key=f"cea_measure_{g}")
    allvars = _cea_variables()
    u = cfg().outcome.time_unit
    if e.measure == "rmst":
        e.rmst_tau = _float(st.number_input(tx(f"RMST horizon ({u})", f"Horizonte del RMST ({unit(u)})"), 1.0, 1200.0,
                                            e.rmst_tau, key="cea_tau", placeholder=tx("economic horizon", "horizonte económico")))
    if e.measure in COUNT_MEASURES:
        o, i = opt(allvars, e.count_variable)
        e.count_variable = st.selectbox(tx("Variable with the number of events per patient", "Variable con el número de eventos por paciente"),
                                        o, index=i, format_func=NONE_FMT(), key="cea_count")
    if e.measure == "custom":
        o, i = opt(allvars, e.custom_variable)
        e.custom_variable = st.selectbox(tx("Numeric variable", "Variable numérica"), o, index=i, format_func=NONE_FMT(), key="cea_custom")
        e.custom_label = st.text_input(tx("Name of the outcome", "Nombre del desenlace"), e.custom_label, key="cea_clabel")
        e.custom_higher_is_better = st.radio(tx("Direction", "Dirección"), [True, False], index=0 if e.custom_higher_is_better else 1,
                                             format_func={True: tx("higher is better (gained)", "más es mejor (ganado)"),
                                                          False: tx("lower is better (avoided)", "menos es mejor (evitado)")}.get, horizontal=True, key="cea_cdir")
    unit_e, per = effect_unit(e.measure, u, ss.lang, e.custom_label, e.custom_higher_is_better, e.rmst_tau)
    st.success(tx(f"**Effectiveness = {unit_e}**. The ICER will be expressed in {eco().analysis_settings.currency_code} {per}.",
                  f"**Efectividad = {unit_e}**. El ICER se expresará en {eco().analysis_settings.currency_code} {per}."))
    st.warning(tx("Hazard ratios describe relative differences in event rates and should not be directly used as incremental "
                  "effectiveness in a cost effectiveness analysis.",
                  "Los hazard ratios describen diferencias relativas en las tasas de eventos y no deben usarse directamente como "
                  "efectividad incremental en un análisis de costo-efectividad."), icon=":material/info:")


def _cea_estimation():
    from ttf.economics import figures as EFG
    from ttf.economics.config import (
        EXTRAPOLATION_APPROACHES,
        PH_MODELS,
        SURVIVAL_MODELS,
    )
    from ttf.economics.effectiveness import km_curve
    from ttf.economics.extrapolation import MODEL_LABELS, best_by

    r = cea_result()
    b = r.base
    u = cfg().outcome.time_unit
    lt, lc = labels()
    rows = []
    for a in (1, 0):
        d = b.arms[a].details if b.arms else {}
        rows.append({tx("strategy", "estrategia"): (lt, lc)[1 - a], tx(f"median OS ({u})", f"mediana de SG ({unit(u)})"): d.get("median_os"),
                     tx(f"OS RMST ({u})", f"RMST de SG ({unit(u)})"): d.get("rmst_os"), tx("life years (RMST)", "años de vida (RMST)"):
                     d.get("life_years_os"), tx(f"median PFS ({u})", f"mediana de SLP ({unit(u)})"): d.get("median_pfs"),
                     tx(f"PFS RMST ({u})", f"RMST de SLP ({unit(u)})"): d.get("rmst_pfs"),
                     tx("events per patient", "eventos por paciente"): d.get("events")})
    if b.arms:
        st.caption(tx(f"Undiscounted clinical quantities of the emulated trial; RMST up to {b.arms[1].details.get('rmst_os_tau', 0):.1f} {u}.",
                      f"Cantidades clínicas sin descuento del ensayo emulado; RMST hasta {b.arms[1].details.get('rmst_os_tau', 0):.1f} {unit(u)}."))
        st.dataframe(pd.DataFrame(rows).dropna(axis=1, how="all").round(3), hide_index=True, width="stretch")
    x = eco().effectiveness.extrapolation
    st.markdown(tx("#### Survival extrapolation", "#### Extrapolación de la supervivencia"))
    x.enabled = st.checkbox(tx("Extrapolate survival with a parametric model", "Extrapolar la supervivencia con un modelo paramétrico"),
                            x.enabled, key="cea_xon")
    if not x.enabled:
        st.caption(tx("Without extrapolation, the horizon cannot exceed the observed follow-up.",
                      "Sin extrapolación, el horizonte no puede superar el seguimiento observado."))
        _cea_issues(r)
        return
    inp = r.inputs
    fits = {a: inp.fits_for("os", a) for a in (1, 0)}
    tab = []
    for a in (1, 0):
        for m, f in fits[a].items():
            tab.append({tx("strategy", "estrategia"): inp.arms[a].label, tx("model", "modelo"): MODEL_LABELS[m][1 if ss.lang == "es" else 0],
                        "k": f.k, "log-L": round(f.loglik, 2), "AIC": round(f.aic, 2), "BIC": round(f.bic, 2)})
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")
    low = {a: best_by(fits[a], "aic") for a in (1, 0)}
    st.caption(tx(f"Lowest AIC (information only, not applied): {lt}: {MODEL_LABELS[low[1]][0] if low[1] else 'NA'}; "
                  f"{lc}: {MODEL_LABELS[low[0]][0] if low[0] else 'NA'}. With weights, AIC and BIC are descriptive.",
                  f"Menor AIC (solo informativo, no se aplica): {lt}: {MODEL_LABELS[low[1]][1] if low[1] else 'NA'}; "
                  f"{lc}: {MODEL_LABELS[low[0]][1] if low[0] else 'NA'}. Con pesos, AIC y BIC son descriptivos."))
    o, i = opt(list(SURVIVAL_MODELS), x.model)
    c1, c2, c3 = st.columns(3)
    x.model = c1.selectbox(tx("Model used (chosen by you)", "Modelo utilizado (elegido por usted)"), o, index=i,
                           format_func={None: tx("(choose a model)", "(elija un modelo)"),
                                        **{m: MODEL_LABELS[m][1 if ss.lang == "es" else 0] for m in SURVIVAL_MODELS}}.get,
                           key="cea_model")
    x.approach = c2.radio(tx("Approach", "Enfoque"), list(EXTRAPOLATION_APPROACHES), index=list(EXTRAPOLATION_APPROACHES).index(x.approach),
                          format_func={"parametric": tx("Parametric curve over the whole horizon", "Curva paramétrica en todo el horizonte"),
                                       "km_then_parametric": tx("Kaplan-Meier, then parametric tail", "Kaplan-Meier y luego cola paramétrica")}.get,
                          key="cea_approach")
    x.treated_curve = c3.radio(tx("Intervention curve", "Curva de la intervención"), ["separate", "comparator_hr"],
                               index=["separate", "comparator_hr"].index(x.treated_curve),
                               format_func={"separate": tx("Fitted separately", "Ajustada por separado"),
                                            "comparator_hr": tx("Comparator curve × HR (PH models)", "Curva del comparador × HR (modelos RP)")}.get,
                               key="cea_tcurve")
    if x.treated_curve == "comparator_hr" and x.model not in PH_MODELS:
        st.warning(tx("The HR-based curve requires a proportional hazards model (exponential, Weibull or Gompertz); separate curves are used.",
                      "La curva basada en el HR requiere un modelo de riesgos proporcionales (exponencial, Weibull o Gompertz); se usan "
                      "curvas separadas."))
    km = {a: km_curve(inp.arms[a].time, inp.arms[a].event, inp.arms[a].w) for a in (1, 0)}
    fu = {a: inp.max_followup("os", a) for a in (1, 0)}
    hz = max(r.base.horizon if np.isfinite(r.base.horizon) else 0.0, max(fu.values()))
    fig(EFG.extrapolation_plot(None, km, fits, x.model, hz, fu, (lt, lc), unit(u), ss.lang,
                               {m: v[1 if ss.lang == "es" else 0] for m, v in MODEL_LABELS.items()}))
    _cea_issues(cea_result())


def _trace_dialog(r):
    from ttf.economics.report import trace_html

    @st.dialog(tx("How was this calculated?", "¿Cómo se calculó?"), width="large")
    def _d():
        st.html("<style>code{font-size:.85em}</style>" + trace_html(r.base.trace, ss.lang))

    _d()


def _cea_base():
    from ttf.economics import figures as EFG
    from ttf.economics.labels import DOMINANCE, lab
    from ttf.economics.report import incremental_table, nmb_table, units

    s = eco().analysis_settings
    wtp = st.text_input(tx(f"Willingness-to-pay thresholds ({s.currency_code} per unit of effectiveness, comma separated)",
                           f"Umbrales de disposición a pagar ({s.currency_code} por unidad de efectividad, separados por comas)"),
                        ", ".join(f"{x:.0f}" if float(x).is_integer() else f"{x:g}" for x in s.wtp_thresholds), key="cea_wtp",
                        help=tx("No universal threshold is assumed.", "No se asume un umbral universal."))
    try:
        s.wtp_thresholds = [float(v.replace(" ", "")) for v in wtp.split(",") if v.strip()]
    except ValueError:
        st.error(tx("Thresholds must be numeric.", "Los umbrales deben ser numéricos."))
    r = cea_result()
    _cea_issues(r)
    if r.blocked:
        return
    b = r.base
    unit_e, per = units(r, ss.lang)
    lt, lc = labels()
    m = st.columns(3)
    metric(m[0], lt, _cea_money(b.arms[1].cost), f"E = {b.arms[1].effect:.3f} {unit_e}")
    metric(m[1], lc, _cea_money(b.arms[0].cost), f"E = {b.arms[0].effect:.3f} {unit_e}")
    metric(m[2], tx("Incremental", "Incremental"), _cea_money(b.d_cost), f"ΔE = {b.d_effect:.3f} {unit_e}")
    st.latex(r"ICER = \frac{C_{Intervention}-C_{Comparator}}{E_{Intervention}-E_{Comparator}}")
    if np.isfinite(b.icer):
        st.markdown(f"#### ICER = {_cea_money(b.icer)} {per}")
    st.info(lab(DOMINANCE, b.situation, ss.lang) if b.situation in DOMINANCE else tx("ICER not defined.", "ICER no definido."))
    if st.button(tx("How was this calculated?", "¿Cómo se calculó?"), icon=":material/account_tree:", key="cea_trace"):
        _trace_dialog(r)
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(incremental_table(r, ss.lang), hide_index=True, width="stretch")
        if b.nmb:
            st.markdown(tx("**Net monetary benefit** (NMB = E × λ − C)", "**Beneficio monetario neto** (BMN = E × λ − C)"))
            st.dataframe(nmb_table(r, ss.lang), hide_index=True, width="stretch")
    with c2:
        fig(EFG.ce_plane(b.d_effect, b.d_cost, None, r.sampling.cov if r.sampling else None, s.wtp_thresholds, s.currency_code, unit_e, ss.lang))


def _cea_sensitivity():
    from ttf.economics import figures as EFG
    from ttf.economics.config import (
        HORIZONS,
        SURVIVAL_MODELS,
        Scenario,
        SensitivityParameter,
    )
    from ttf.economics.labels import HORIZON, lab
    from ttf.economics.report import one_way_display, scenario_display

    e = eco()
    ver = ss.get("cea_ver", 0)
    tlab = {"cost_parameter": tx("Cost parameter", "Parámetro de costo"), "item_quantity": tx("Item quantity (multiplier)", "Cantidad de un ítem (multiplicador)"),
            "cost_discount": tx("Cost discount rate (%)", "Tasa de descuento de costos (%)"),
            "effect_discount": tx("Effect discount rate (%)", "Tasa de descuento de efectos (%)"),
            "effect_treated": tx("Effectiveness of the intervention", "Efectividad de la intervención"),
            "effect_comparator": tx("Effectiveness of the comparator", "Efectividad del comparador"),
            "horizon_years": tx("Time horizon (years)", "Horizonte temporal (años)")}
    inv = {v: k for k, v in tlab.items()}
    st.markdown(tx("#### One-way sensitivity analysis", "#### Análisis de sensibilidad univariado"))
    st.caption(tx("Empty low/high values of an effectiveness row use its 95% CI.", "Los valores bajo/alto vacíos de una fila de efectividad "
                  "usan su IC 95%."))
    tab = pd.DataFrame([{**dataclasses.asdict(p), "target": tlab.get(p.target, p.target)} for p in e.sensitivity.one_way],
                       columns=["label", "target", "reference", "low", "high"])
    refs = [""] + [p.name for p in e.cost_parameters] + [i.name for i in e.cost_items]
    ed = st.data_editor(tab, num_rows="dynamic", key=f"cea_owsa_{ver}", width="stretch", column_config={
        "label": st.column_config.TextColumn(tx("label", "etiqueta"), required=True),
        "target": st.column_config.SelectboxColumn(tx("what varies", "qué varía"), options=list(tlab.values())),
        "reference": st.column_config.SelectboxColumn(tx("parameter or item", "parámetro o ítem"), options=refs),
        "low": st.column_config.NumberColumn(tx("low", "bajo")), "high": st.column_config.NumberColumn(tx("high", "alto"))})
    e.sensitivity.one_way = [SensitivityParameter(str(r["label"]), inv.get(r["target"], "cost_parameter"), str(_nan(r["reference"]) or ""),
                                                  _float(r["low"]), _float(r["high"])) for _, r in ed.iterrows() if _nan(r["label"])]
    r = cea_result()
    if r.blocked:
        _cea_issues(r)
        return
    b = r.base
    if len(r.one_way):
        outcome = st.radio(tx("Outcome of the tornado diagram", "Resultado del diagrama de tornado"), ["icer", "inmb"], horizontal=True,
                           format_func={"icer": "ICER", "inmb": tx("INMB (first threshold)", "BMNI (primer umbral)")}.get, key="cea_torn")
        s = e.analysis_settings
        base_v = b.icer if outcome == "icer" else ((b.d_effect * s.wtp_thresholds[0] - b.d_cost) if s.wtp_thresholds else np.nan)
        if np.isfinite(base_v):
            fig(EFG.tornado(r.one_way, base_v, outcome, s.currency_code, ss.lang))
        st.dataframe(one_way_display(r, ss.lang), hide_index=True, width="stretch")
    st.markdown(tx("#### Two-way sensitivity analysis", "#### Análisis de sensibilidad de dos vías"))
    names = [p.label or p.reference for p in e.sensitivity.one_way]
    c1, c2, c3 = st.columns([2, 2, 1])
    a = c1.selectbox(tx("Parameter A (rows)", "Parámetro A (filas)"), [None] + names,
                     index=(names.index(e.sensitivity.two_way[0]) + 1) if len(e.sensitivity.two_way) == 2 and e.sensitivity.two_way[0] in names else 0,
                     format_func=NONE_FMT(), key="cea_twa")
    bb = c2.selectbox(tx("Parameter B (columns)", "Parámetro B (columnas)"), [None] + names,
                      index=(names.index(e.sensitivity.two_way[1]) + 1) if len(e.sensitivity.two_way) == 2 and e.sensitivity.two_way[1] in names else 0,
                      format_func=NONE_FMT(), key="cea_twb")
    e.sensitivity.two_way_steps = int(c3.number_input(tx("Steps", "Pasos"), 2, 11, int(e.sensitivity.two_way_steps), key="cea_tws"))
    e.sensitivity.two_way = [a, bb] if a and bb and a != bb else []
    r = cea_result()
    if r.two_way is not None:
        fig(EFG.two_way_plot(r.two_way, e.analysis_settings.currency_code, ss.lang))
    st.markdown(tx("#### Scenario analysis (structural uncertainty)", "#### Análisis de escenarios (incertidumbre estructural)"))
    hz = {lab(HORIZON, h, ss.lang): h for h in HORIZONS}
    from ttf.economics.extrapolation import MODEL_LABELS
    mods = {MODEL_LABELS[m][1 if ss.lang == "es" else 0]: m for m in SURVIVAL_MODELS}
    stab = pd.DataFrame([{"name": sc.name, "description": sc.description, "horizon": lab(HORIZON, sc.horizon, ss.lang) if sc.horizon else "",
                          "years": sc.horizon_custom_years, "model": MODEL_LABELS[sc.extrapolation_model][1 if ss.lang == "es" else 0]
                          if sc.extrapolation_model else "", "cost_rate": sc.cost_discount_rate, "effect_rate": sc.effect_discount_rate,
                          "multipliers": "; ".join(f"{k}={v:g}" for k, v in (sc.item_multipliers or {}).items())}
                         for sc in e.sensitivity.scenarios],
                        columns=["name", "description", "horizon", "years", "model", "cost_rate", "effect_rate", "multipliers"])
    sed = st.data_editor(stab, num_rows="dynamic", key=f"cea_scen_{ver}", width="stretch", column_config={
        "name": st.column_config.TextColumn(tx("scenario", "escenario"), required=True),
        "description": st.column_config.TextColumn(tx("description", "descripción")),
        "horizon": st.column_config.SelectboxColumn(tx("horizon", "horizonte"), options=[""] + list(hz)),
        "years": st.column_config.NumberColumn(tx("custom years", "años (personalizado)")),
        "model": st.column_config.SelectboxColumn(tx("survival model", "modelo de supervivencia"), options=[""] + list(mods)),
        "cost_rate": st.column_config.NumberColumn(tx("cost discount (%)", "descuento costos (%)")),
        "effect_rate": st.column_config.NumberColumn(tx("effect discount (%)", "descuento efectos (%)")),
        "multipliers": st.column_config.TextColumn(tx("item multipliers (Item=1.2; ...)", "multiplicadores de ítems (Ítem=1.2; ...)"))})

    def _mult(t):
        out = {}
        for part in str(_nan(t) or "").split(";"):
            if "=" in part:
                k, v = part.rsplit("=", 1)
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    pass
        return out
    e.sensitivity.scenarios = [Scenario(str(r_["name"]), str(_nan(r_["description"]) or ""), hz.get(r_["horizon"]) or None, _float(r_["years"]),
                                        mods.get(r_["model"]) or None, None, _float(r_["cost_rate"]), _float(r_["effect_rate"]), _mult(r_["multipliers"]))
                               for _, r_ in sed.iterrows() if _nan(r_["name"])]
    r = cea_result()
    if len(r.scenarios):
        st.dataframe(scenario_display(r, ss.lang), hide_index=True, width="stretch")


def _cea_psa():
    from ttf.economics import figures as EFG
    from ttf.economics.config import PSA_SIZES
    from ttf.economics.labels import DISTRIBUTION, KIND, lab
    from ttf.economics.report import psa_summary, units

    ps = eco().sensitivity
    ps.psa_enabled = st.checkbox(tx("Run the probabilistic sensitivity analysis", "Ejecutar el análisis de sensibilidad probabilístico"),
                                 ps.psa_enabled, key="cea_psa_on")
    c1, c2, c3 = st.columns(3)
    ps.psa_simulations = c1.selectbox(tx("Simulations", "Simulaciones"), list(PSA_SIZES),
                                      index=list(PSA_SIZES).index(ps.psa_simulations) if ps.psa_simulations in PSA_SIZES else 0, key="cea_psa_n")
    ps.psa_seed = int(c2.number_input(tx("Random seed", "Semilla aleatoria"), 0, 2 ** 31 - 1, int(ps.psa_seed), key="cea_psa_seed"))
    ps.psa_sampling = c3.checkbox(tx("Include sampling uncertainty of the clinical data", "Incluir la incertidumbre muestral de los datos clínicos"),
                                  ps.psa_sampling, key="cea_psa_samp")
    dist = pd.DataFrame([{tx("parameter", "parámetro"): p.name, tx("type", "tipo"): lab(KIND, p.kind, ss.lang),
                          tx("value", "valor"): p.value, tx("SE", "EE"): p.se,
                          tx("distribution", "distribución"): lab(DISTRIBUTION, p.distribution or "fixed", ss.lang) if p.se else
                          tx("Fixed (no SE)", "Fijo (sin EE)")} for p in eco().cost_parameters])
    st.caption(tx("Distributions assigned in the cost parameters table (section 4):", "Distribuciones asignadas en la tabla de parámetros "
                  "de costo (sección 4):"))
    st.dataframe(dist, hide_index=True, width="stretch")
    if not ps.psa_enabled:
        return
    r = cea_result()
    if r.blocked or r.psa is None:
        _cea_issues(r)
        return
    unit_e, per = units(r, ss.lang)
    s = eco().analysis_settings
    st.dataframe(psa_summary(r, ss.lang), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig(EFG.ce_plane(r.base.d_effect, r.base.d_cost, r.psa, r.sampling.cov, s.wtp_thresholds, s.currency_code, unit_e, ss.lang))
    with c2:
        fig(EFG.ceac_plot(r.ceac, labels(), s.wtp_thresholds, s.currency_code, per, ss.lang))
    st.download_button(tx("Simulation results (CSV)", "Resultados de las simulaciones (CSV)"), r.psa.to_csv(index=False),
                       "ttf_cea_psa.csv", "text/csv", key="cea_psa_dl")


def _cea_results():
    from ttf.economics import figures as EFG
    from ttf.economics.labels import DOMINANCE, lab
    from ttf.economics.report import scenario_display, units

    r = cea_result()
    _cea_issues(r)
    if r.blocked:
        return
    b = r.base
    s = eco().analysis_settings
    unit_e, per = units(r, ss.lang)
    m = st.columns(4)
    metric(m[0], tx("Incremental cost", "Costo incremental"), _cea_money(b.d_cost),
           tx(f"95% CI {_cea_money(r.sampling.d_cost_ci[0])} to {_cea_money(r.sampling.d_cost_ci[1])}",
              f"IC 95% {_cea_money(r.sampling.d_cost_ci[0])} a {_cea_money(r.sampling.d_cost_ci[1])}"))
    metric(m[1], tx("Incremental effectiveness", "Efectividad incremental"), f"{b.d_effect:.3f}",
           f"{unit_e}; " + tx(f"95% CI {r.sampling.d_effect_ci[0]:.3f} to {r.sampling.d_effect_ci[1]:.3f}",
                              f"IC 95% {r.sampling.d_effect_ci[0]:.3f} a {r.sampling.d_effect_ci[1]:.3f}"))
    metric(m[2], "ICER", _cea_money(b.icer), per)
    if r.ceac is not None and s.wtp_thresholds:
        p = float((r.psa["inmb"] > 0).mean())
        metric(m[3], tx("P(INMB > 0), first threshold", "P(BMNI > 0), primer umbral"), f"{p:.2f}", _cea_money(s.wtp_thresholds[0]))
    st.info(lab(DOMINANCE, b.situation, ss.lang) if b.situation in DOMINANCE else "")
    st.markdown(tx("#### Uncertainty by source", "#### Incertidumbre según su origen"))
    st.markdown(tx(
        f"- **Sampling uncertainty** (clinical and resource-use data): 95% CI of ΔC and ΔE above and confidence ellipse.\n"
        f"- **Parameter uncertainty** (costs and other inputs): {'probabilistic analysis with ' + str(eco().sensitivity.psa_simulations) + ' simulations' if r.psa is not None else 'probabilistic analysis not run'}; one-way analysis.\n"
        f"- **Structural uncertainty** (survival model, horizon, cost structure, effectiveness definition): {len(r.scenarios)} scenarios.",
        f"- **Incertidumbre muestral** (datos clínicos y de uso de recursos): IC 95% de ΔC y ΔE y elipse de confianza.\n"
        f"- **Incertidumbre de parámetros** (costos y otros insumos): {'análisis probabilístico con ' + str(eco().sensitivity.psa_simulations) + ' simulaciones' if r.psa is not None else 'análisis probabilístico no ejecutado'}; análisis univariado.\n"
        f"- **Incertidumbre estructural** (modelo de supervivencia, horizonte, estructura de costos, definición de efectividad): {len(r.scenarios)} escenarios."))
    c1, c2 = st.columns(2)
    with c1:
        fig(EFG.ce_plane(b.d_effect, b.d_cost, r.psa, r.sampling.cov, s.wtp_thresholds, s.currency_code, unit_e, ss.lang))
    with c2:
        if r.ceac is not None:
            fig(EFG.ceac_plot(r.ceac, labels(), s.wtp_thresholds, s.currency_code, per, ss.lang))
    if len(r.scenarios):
        st.markdown(tx("#### Scenario analysis", "#### Análisis de escenarios"))
        st.dataframe(scenario_display(r, ss.lang), hide_index=True, width="stretch")
    if st.button(tx("How was this calculated?", "¿Cómo se calculó?"), icon=":material/account_tree:", key="cea_trace2"):
        _trace_dialog(r)


def _cea_report():
    from ttf.economics.report import build_cea_report, cea_figures, specification

    r = cea_result()
    _cea_issues(r)
    st.markdown(tx("#### Analysis specification", "#### Especificación del análisis"))
    spec = specification(r)
    st.json(spec, expanded=False)
    c = st.columns(3)
    c[0].download_button(tx("Specification (JSON)", "Especificación (JSON)"), json.dumps(spec, indent=2, ensure_ascii=False, default=str),
                         "ttf_cea_specification.json", "application/json", width="stretch", key="cea_spec_dl")
    if r.blocked:
        return
    with st.spinner(tx("Building the report", "Generando el informe")):
        figs = cea_figures(r, ss.lang)
        rep = build_cea_report(r, ss.lang, figs)
    c[1].download_button(tx("CEA report (HTML)", "Informe de CEA (HTML)"), rep, "ttf_cea_report.html", "text/html", width="stretch",
                         key="cea_rep_dl")
    c[2].download_button(tx("Economic results (JSON)", "Resultados económicos (JSON)"),
                         json.dumps(r.to_dict(), indent=2, ensure_ascii=False, default=str), "ttf_cea_results.json", "application/json",
                         width="stretch", key="cea_res_dl")
    st.caption(tx("The main report (Step 13) includes this analysis as a chapter when the step is enabled.",
                  "El informe principal (paso 13) incluye este análisis como un capítulo cuando el paso está activado."))
    with st.expander(tx("Preview of the report", "Vista previa del informe")):
        st.components.v1.html(rep, height=900, scrolling=True)


def page_report():
    header(tx("Step 13 · Report and reproducibility", "Paso 13 · Informe y reproducibilidad"),
           tx("Final analysis, automated report and reproducible scripts.", "Análisis final, informe automático y scripts reproducibles."))
    if need_data():
        return
    r = cfg().report
    c1, c2 = st.columns(2)
    r.language = c1.selectbox(tx("Report language", "Idioma del informe"), ["es", "en"], index=["es", "en"].index(r.language),
                              format_func=LANGUAGES.get)
    r.title = c2.text_input(tx("Title", "Título"), r.title or cfg().title)
    r.investigators = st.text_input(tx("Investigators / affiliation", "Investigadores / afiliación"), r.investigators)
    r.data_source_description = st.text_area(tx("Data source (purpose, type, location, setting, period, linkage)",
                                                "Fuente de datos (propósito, tipo, lugar, ámbito, periodo, vinculación)"), r.data_source_description)
    r.target_trial_rationale = st.text_area(tx("Rationale for emulating a target trial with these data",
                                               "Justificación para emular un ensayo objetivo con estos datos"), r.target_trial_rationale)
    core = core_result()
    rep = make_report(core.issues, core.evaluated, cfg())
    if rep.blocked:
        st.error(tx("The final analysis cannot run: there are critical problems.",
                    "El análisis final no puede ejecutarse: hay problemas críticos."))
        st.dataframe(issues_frame([i for i in rep.issues if i.severity == CRITICAL], ss.lang), hide_index=True, width="stretch")
        return
    if rep.counts()[WARNING]:
        k = rep.counts()[WARNING]
        st.warning(tx(f"{k} warning{'s' if k > 1 else ''} will be reported and considered in the interpretation.",
                      f"Se informará{'n' if k > 1 else ''} {k} advertencia{'s' if k > 1 else ''}, que se considerará{'n' if k > 1 else ''} "
                      "en la interpretación."), icon="⚠")
    if st.button(tx("Run final analysis", "Ejecutar análisis final"), type="primary"):
        bar = st.progress(0.0, tx("Running", "Ejecutando"))
        reuse = ss.get("multiverse_result") if ss.get("multiverse_key") == _mv_key() else None
        ss.result = run_analysis(ss.df, cfg().stamp(), progress=lambda stage, f: bar.progress(min(f, 1.0), stage),
                                 multiverse_result=reuse)
        bar.empty()
    res = ss.result
    if res is None:
        return
    from ttf.reporting.report import build_report, figure_set
    cea = None
    if cfg().economics.enabled:
        cea = cea_result()
        if cea is not None and cea.blocked:
            st.warning(tx("The cost-effectiveness analysis has critical problems (Step 12) and is not included in the report.",
                          "El análisis de costo-efectividad tiene problemas críticos (paso 12) y no se incluye en el informe."))
            cea = None
    with st.spinner(tx("Building report", "Generando el informe")):
        figs = figure_set(res, r.language)
        html_report = build_report(res, r.language, figs, economics=cea)
    st.success(tx("Final analysis completed.", "Análisis final completado."))
    c = st.columns(4)
    c[0].download_button(tx("Report (HTML)", "Informe (HTML)"), html_report, "ttf_report.html", "text/html", width="stretch")
    c[1].download_button(tx("Configuration (JSON)", "Configuración (JSON)"), res.config.to_json(), "ttf_config.json", "application/json",
                         width="stretch")
    c[2].download_button(tx("Results (JSON)", "Resultados (JSON)"), json.dumps(res.to_dict(), indent=2, default=str, ensure_ascii=False),
                         "ttf_results.json", "application/json", width="stretch")
    data = res.adjustment.data if res.adjustment is not None else res.cohort.data
    c[3].download_button(tx("Analysis data set (CSV)", "Base de análisis (CSV)"), data.to_csv(index=False), "ttf_analysis_dataset.csv",
                         "text/csv", width="stretch")
    try:
        from ttf.export import scripts
        c = st.columns(3)
        c[0].download_button(tx("Python script", "Script de Python"), scripts.python_script(res.config), "ttf_analysis.py", width="stretch")
        c[1].download_button(tx("R script", "Script de R"), scripts.r_script(res.config), "ttf_analysis.R", width="stretch")
        c[2].download_button(tx("Stata do-file", "Do-file de Stata"), scripts.stata_script(res.config), "ttf_analysis.do", width="stretch")
    except ImportError:
        st.caption(tx("Script export module not available in this build.", "El módulo de exportación de scripts no está disponible en esta versión."))
    st.caption(tx("To save the report as PDF, open the HTML report in the browser and press “Save as PDF” (top right of the report).",
                  "Para guardar el informe como PDF, ábralo en el navegador y pulse «Guardar como PDF» (arriba a la derecha del informe)."))
    if cea is not None:
        from ttf.economics.report import build_cea_report

        st.download_button(tx("Cost-effectiveness report (HTML)", "Informe de costo-efectividad (HTML)"), build_cea_report(cea, r.language),
                           "ttf_cea_report.html", "text/html", key="cea_report_main")
    from ttf.economics.report import cea_figure_keys

    render_figure_export(res, r.language, list(figs) + cea_figure_keys(cea), cea)
    st.markdown(tx("#### Processing log", "#### Registro de procesamiento"))
    st.dataframe(localize_log(res.log.to_frame(ss.lang), ss.lang), hide_index=True, width="stretch")
    with st.expander(tx("Preview of the report", "Vista previa del informe")):
        st.components.v1.html(html_report, height=900, scrolling=True)


FIGURE_LABELS = {
    "flow": ("Participant flow diagram", "Diagrama de flujo"), "dag": ("Causal diagram (DAG)", "Diagrama causal (DAG)"),
    "ps": ("Propensity score distribution", "Distribución del propensity score"),
    "ps_overlap": ("Propensity score overlap", "Solapamiento del propensity score"),
    "weights": ("Weight distribution", "Distribución de los pesos"), "love": ("Love plot (balance)", "Love plot (balance)"),
    "km": ("Unweighted Kaplan-Meier curves", "Curvas de Kaplan-Meier sin ponderar"),
    "km_weighted": ("Adjusted Kaplan-Meier curves", "Curvas de Kaplan-Meier ajustadas"),
    "km_subgroup": ("Kaplan-Meier curves by subgroup", "Curvas de Kaplan-Meier por subgrupos"),
    "schoenfeld": ("Schoenfeld residuals", "Residuos de Schoenfeld"), "loglog": ("Log(−log) plot", "Gráfico log(−log)"),
    "forest": ("Sensitivity analyses (forest plot)", "Análisis de sensibilidad (forest plot)"),
    "center_km": ("Kaplan-Meier by center", "Kaplan-Meier por centro"), "center_na": ("Nelson-Aalen by center", "Nelson-Aalen por centro"),
    "center_forest": ("Hazard ratio by center", "Hazard ratio por centro"),
    "spec_curve": ("Multiverse specification curve", "Curva de especificación del multiverso"),
    "decision_influence": ("Multiverse decision influence", "Influencia de las decisiones del multiverso"),
    "cea_costs": ("CEA: cost breakdown", "CEA: descomposición de costos"), "cea_plane": ("CEA: cost-effectiveness plane", "CEA: plano de costo-efectividad"),
    "cea_ceac": ("CEA: acceptability curve", "CEA: curva de aceptabilidad"), "cea_tornado": ("CEA: tornado diagram", "CEA: diagrama de tornado"),
    "cea_twoway": ("CEA: two-way analysis", "CEA: análisis de dos vías"),
    "cea_extrapolation_os": ("CEA: survival extrapolation", "CEA: extrapolación de la supervivencia"),
    "cea_extrapolation_pfs": ("CEA: PFS extrapolation", "CEA: extrapolación de la SLP"),
}
FIGURE_FORMATS = {"png": "PNG", "pdf": tx("PDF (vector)", "PDF (vectorial)"), "svg": tx("SVG (vector)", "SVG (vectorial)"),
                  "tiff": "TIFF (LZW)", "jpeg": "JPEG"}


def render_figure_export(res, report_lang: str, available: list[str], cea=None):
    """High-quality figures for manuscripts, with format and resolution selectors."""
    import zipfile

    from ttf.reporting.report import figure_set

    st.markdown(tx("#### High-quality figures", "#### Figuras en alta calidad"))
    c1, c2, c3 = st.columns([3, 1, 1])
    names = multiselect(c1, tx("Figures", "Figuras"), available, default=available, key="fig_sel",
                        format_func=lambda k: tx(*FIGURE_LABELS.get(k, (k, k))))
    fmt = c2.selectbox(tx("Format", "Formato"), list(FIGURE_FORMATS), format_func=FIGURE_FORMATS.get, key="fig_fmt")
    dpi = c3.selectbox("DPI", [150, 300, 600, 1200], index=1, key="fig_dpi",
                       help=tx("Resolution of raster formats (PNG, TIFF, JPEG). Journals usually require 300 to 600 dpi.",
                               "Resolución de los formatos de mapa de bits (PNG, TIFF, JPEG). Las revistas suelen exigir 300 a 600 dpi."))
    key = (id(res), report_lang, fmt, dpi, tuple(names))
    if st.button(tx("Prepare figures", "Preparar figuras"), disabled=not names, key="fig_prepare"):
        with st.spinner(tx("Rendering figures", "Generando figuras")):
            figs = figure_set(res, report_lang, fmt, dpi)
            if cea is not None:
                from ttf.economics.report import cea_figures

                figs.update(cea_figures(cea, report_lang, fmt, dpi))
            buf = io.BytesIO()
            ext = "jpg" if fmt == "jpeg" else ("tif" if fmt == "tiff" else fmt)
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for i, k in enumerate([n for n in names if n in figs], 1):
                    z.writestr(f"ttf_fig{i:02d}_{k}.{ext}", figs[k])
            ss.fig_zip = (key, buf.getvalue())
    if ss.get("fig_zip") and ss.fig_zip[0] == key:
        st.download_button(tx(f"Download {len(names)} figures ({fmt.upper()}, {dpi} dpi, ZIP)",
                              f"Descargar {len(names)} figuras ({fmt.upper()}, {dpi} dpi, ZIP)"), ss.fig_zip[1],
                           f"ttf_figures_{fmt}_{dpi}dpi.zip", "application/zip", key="fig_download")


def page_dashboard():
    header(tx("Dashboard", "Panel de resultados"), tx("Summary of the final analysis.", "Resumen del análisis final."))
    res = ss.result
    if res is None:
        st.info(tx("Run the final analysis in Step 13.", "Ejecute el análisis final en el paso 13."))
        return
    d = res.dashboard()
    u = cfg().outcome.time_unit
    st.markdown(tx("#### Cohort", "#### Cohorte"))
    c = st.columns(3)
    c[0].metric(tx("N total", "N total"), d["cohort"]["n_total"])
    c[1].metric(f"N {cfg().treatment.treated_label}", d["cohort"]["n_treated"])
    c[2].metric(f"N {cfg().treatment.comparator_label}", d["cohort"]["n_comparator"])
    if d.get("follow_up"):
        f = d["follow_up"]
        st.markdown(tx("#### Follow-up", "#### Seguimiento"))
        c = st.columns(4)
        c[0].metric(tx(f"Median follow-up ({u})", f"Mediana de seguimiento ({unit(u)})"), f"{f['median']:.1f}")
        c[1].metric(tx("IQR", "RIC"), tx(f"{f['q1']:.1f} to {f['q3']:.1f}", f"{f['q1']:.1f} a {f['q3']:.1f}"))
        c[2].metric(tx("Events", "Eventos"), f["events"])
        c[3].metric(tx("Censored", "Censuras"), f["censored"])
    if d.get("balance"):
        b = d["balance"]
        st.markdown(tx("#### Balance", "#### Balance"))
        c = st.columns(3)
        c[0].metric(tx("Maximum SMD before", "SMD máxima antes"), f"{b['max_smd_before']:.3f}")
        c[1].metric(tx("Maximum SMD after", "SMD máxima después"), f"{b['max_smd_after']:.3f}")
        c[2].metric(tx("Effective sample size", "Tamaño muestral efectivo"), f"{b['ess_treated']:.0f} / {b['ess_comparator']:.0f}")
    if d.get("survival"):
        s = d["survival"]
        st.markdown(tx("#### Survival", "#### Supervivencia"))
        c = st.columns(4)
        c[0].metric(tx(f"Median survival ({u})", f"Mediana de supervivencia ({unit(u)})"),
                    f"{T.fmt(s['median_treated'], 1)} vs {T.fmt(s['median_comparator'], 1)}")
        metric(c[1], tx("HR (95% CI)", "HR (IC 95%)"), f"{s['hr']:.2f}", tx(f"{s['hr_lower']:.2f} to {s['hr_upper']:.2f}",
                                                                          f"{s['hr_lower']:.2f} a {s['hr_upper']:.2f}"))
        if s.get("rmst_difference") is not None:
            metric(c[2], tx(f"RMST difference (τ = {s['rmst_tau']:g})", f"Diferencia de RMST (τ = {s['rmst_tau']:g})"),
                   f"{s['rmst_difference']:.2f}", ci(s["rmst_lower"], s["rmst_upper"]))
        if s.get("hr_boot_lower") is not None:
            c[3].metric(tx("HR bootstrap CI", "IC bootstrap del HR"), tx(f"{s['hr_boot_lower']:.2f} to {s['hr_boot_upper']:.2f}",
                                                                          f"{s['hr_boot_lower']:.2f} a {s['hr_boot_upper']:.2f}"))
    dg = d.get("diagnostics", {})
    st.markdown(tx("#### Diagnostics", "#### Diagnóstico"))
    c = st.columns(4)
    if dg.get("common_support"):
        c[0].metric(tx("Outside common support", "Fuera del soporte común"), dg.get("n_outside_common_support"))
        c[1].metric(tx("Maximum weight", "Peso máximo"), f"{dg.get('max_weight'):.2f}")
    if dg.get("ph_global_p") is not None:
        c[2].metric(tx("Proportional hazards (p)", "Riesgos proporcionales (p)"), T.fmt_p(dg["ph_global_p"]))
    v = d["validation"]
    c[3].metric(tx("Critical / warnings / info", "Críticos / advertencias / información"),
                f"{v['Critical']} / {v['Warning']} / {v['Information']}")
    if res.multiverse is not None and res.multiverse.summary.get("n_estimable"):
        sm = res.multiverse.summary
        st.markdown(tx("#### Multiverse", "#### Multiverso"))
        c = st.columns(3)
        c[0].metric(tx("Specifications", "Especificaciones"), sm["n_estimable"])
        metric(c[1], tx("HR range", "Rango del HR"), tx(f"{sm['hr_min']:.2f} to {sm['hr_max']:.2f}", f"{sm['hr_min']:.2f} a {sm['hr_max']:.2f}"),
               tx(f"median {sm['hr_median']:.2f}", f"mediana {sm['hr_median']:.2f}"))
        metric(c[2], tx("CI excludes 1", "IC excluye 1"), f"{sm['pct_ci_below_1'] + sm['pct_ci_above_1']:.0f}%")
    if res.survival is not None and res.survival.km_weighted:
        fig(F.km_plot(res.survival.km_weighted, u, None, None, None, cfg().horizon.max_followup, weighted=True, lang=ss.lang,
                      matched=cfg().weighting.method == "matching"))



GUIDE_TEMPLATE_COLUMNS = {
    "es": ["id", "tratamiento", "fecha_inicio", "evento", "fecha_evento", "fecha_ultimo_control", "edad", "sexo", "ecog", "centro"],
    "en": ["id", "treatment", "start_date", "event", "event_date", "last_followup_date", "age", "sex", "ecog", "center"],
}
GUIDE_TEMPLATE_ROWS = [
    (1, 1, "2019-03-04", 1, "2020-01-15", "2020-01-15", 64, "F", 1, "H01"),
    (2, 0, "2019-05-20", 0, "", "2022-06-30", 71, "M", 0, "H01"),
    (3, 1, "2020-02-11", 0, "", "2022-11-02", 58, "M", 2, "H02"),
    (4, 0, "2020-08-27", 1, "2021-03-09", "2021-03-09", 69, "F", 1, "H02"),
]


def page_guide():
    header(tx("Step 0 · How to prepare your data", "Paso 0 · Cómo preparar tus datos"),
           tx("Read this before loading your data: a well-prepared file avoids most errors in the following steps.",
              "Lea esto antes de cargar sus datos: un archivo bien preparado evita la mayoría de los errores de los pasos siguientes."))
    st.markdown(tx(
        "#### Why emulate a target trial?\n\n"
        "Randomized trials are the most reliable way to know whether a treatment works, but many questions cannot be answered "
        "with them: a trial may be too expensive, too slow or unethical, or it may exclude patients like those seen in everyday "
        "practice. Target trial emulation uses data that already exist, such as clinical records or registries, to reproduce step "
        "by step the trial we would have liked to run: who would be eligible, when follow-up starts, which treatment strategies are "
        "compared and which outcome is measured. Making these elements explicit prevents frequent errors of observational studies, "
        "such as immortal time bias, and makes the results easier to interpret and to compare with those of a trial. Observational "
        "data do not replace randomization, however: the results remain valid only if the relevant confounders were measured. "
        "TTF guides this process and records every decision.",
        "#### ¿Por qué emular un ensayo objetivo?\n\n"
        "Los ensayos clínicos aleatorizados son la forma más confiable de saber si un tratamiento funciona, pero muchas preguntas no "
        "pueden responderse con ellos: un ensayo puede ser demasiado costoso, lento o poco ético, o dejar fuera a pacientes como los "
        "que se atienden en la práctica diaria. La emulación de un ensayo objetivo (target trial emulation) usa datos que ya existen, "
        "como fichas clínicas o registros, para reproducir paso a paso el ensayo que nos habría gustado realizar: quiénes serían "
        "elegibles, cuándo comienza el seguimiento, qué estrategias de tratamiento se comparan y qué desenlace se mide. Definir estos "
        "elementos de forma explícita evita errores frecuentes de los estudios observacionales, como el sesgo de tiempo inmortal, y "
        "hace que los resultados sean más fáciles de interpretar y de comparar con los de un ensayo. Aun así, los datos observacionales "
        "no reemplazan a la aleatorización: los resultados solo son válidos si se midieron los factores de confusión relevantes. "
        "TTF guía este proceso y deja registrada cada decisión."))
    st.caption("Hernán MA, Robins JM. Am J Epidemiol. 2016;183(8):758-64. doi:10.1093/aje/kwv254 · "
               "Cashin AG, et al. JAMA. 2025;334(12):1084-93. doi:10.1001/jama.2025.13350")

    st.markdown(tx("#### 1. General format", "#### 1. Formato general"))
    st.markdown(tx(
        "- **One row per participant** and one column per variable; the first row contains the variable names.\n"
        "- File in **CSV** or **Excel (.xlsx)**, with a single table per sheet and no merged cells, totals or notes below the data.\n"
        "- Short names without spaces or symbols (for example `start_date` rather than `Start date (dd/mm)`).\n"
        "- A **unique identifier** per participant (it is used to detect duplicates).\n"
        "- **Missing values**: leave the cell empty (or write NA). Do not use codes such as 99, 999 or -1, which would be read as real values.\n"
        "- **Dates** in one single format in each column, preferably year-month-day (`2021-03-15`).",
        "- **Una fila por participante** y una columna por variable; la primera fila contiene los nombres de las variables.\n"
        "- Archivo en **CSV** o **Excel (.xlsx)**, con una sola tabla por hoja y sin celdas combinadas, totales ni notas bajo los datos.\n"
        "- Nombres cortos, sin espacios ni símbolos (por ejemplo `fecha_inicio` en lugar de `Fecha de inicio (dd/mm)`).\n"
        "- Un **identificador único** por participante (sirve para detectar duplicados).\n"
        "- **Datos faltantes**: deje la celda vacía (o escriba NA). No use códigos como 99, 999 o -1, que se leerían como valores reales.\n"
        "- **Fechas** en un único formato dentro de cada columna, idealmente año-mes-día (`2021-03-15`)."))

    st.markdown(tx("#### 2. Treatment", "#### 2. Tratamiento"))
    st.markdown(tx(
        "- One column with the strategy each participant **initiated at time zero**, coded preferably as **binary: 1 = treatment of "
        "interest, 0 = comparator**.\n"
        "- Two text categories (for example `Afatinib` and `Chemotherapy`) are also accepted; you choose which one is the treatment in Step 4. "
        "Participants with other categories are left out of the comparison and reported.\n"
        "- The column must describe the treatment decided at the start of follow-up, not treatments received later.\n"
        "- If available, add the **treatment start date**: it allows TTF to detect immortal time.",
        "- Una columna con la estrategia que cada participante **inició en el tiempo cero**, idealmente codificada como **binaria: "
        "1 = tratamiento de interés, 0 = comparador**.\n"
        "- También se aceptan dos categorías de texto (por ejemplo `Afatinib` y `Quimioterapia`); en el paso 4 se elige cuál es el "
        "tratamiento. Los participantes con otras categorías quedan fuera de la comparación y se informan.\n"
        "- La columna debe describir el tratamiento decidido al inicio del seguimiento, no tratamientos recibidos después.\n"
        "- Si está disponible, agregue la **fecha de inicio del tratamiento**: permite que TTF detecte tiempo inmortal."))

    st.markdown(tx("#### 3. Time zero and follow-up", "#### 3. Tiempo cero y seguimiento"))
    st.markdown(tx(
        "- A **date column that marks time zero**, when follow-up starts (usually the date of treatment initiation or of eligibility), "
        "the same definition for both strategies.\n"
        "- **Recommended option (dates)**: the date of the event and the date of last follow-up (last contact, or the event date for those "
        "who had it). A date of loss to follow-up can be added. The administrative end of the study is entered in Step 5.\n"
        "- **Alternative option (precomputed time)**: one column with the time from time zero to the event or censoring, **with the same "
        "unit for every participant** (days, weeks, months or years); the unit is declared in Step 5. Times cannot be negative.\n"
        "- The unit of the analysis (for example months) is chosen in Step 5 and TTF converts the dates to it.",
        "- Una **columna de fecha que marque el tiempo cero**, cuando comienza el seguimiento (habitualmente la fecha de inicio del "
        "tratamiento o de elegibilidad), con la misma definición para ambas estrategias.\n"
        "- **Opción recomendada (fechas)**: la fecha del evento y la fecha de último control (último contacto, o la fecha del evento para "
        "quienes lo presentaron). Puede agregar una fecha de pérdida de seguimiento. El fin administrativo del estudio se indica en el paso 5.\n"
        "- **Opción alternativa (tiempo precalculado)**: una columna con el tiempo desde el tiempo cero hasta el evento o la censura, **en la "
        "misma unidad para todos los participantes** (días, semanas, meses o años); la unidad se declara en el paso 5. Los tiempos no pueden "
        "ser negativos.\n"
        "- La unidad del análisis (por ejemplo, meses) se elige en el paso 5 y TTF convierte las fechas a esa unidad."))

    st.markdown(tx("#### 4. Outcome", "#### 4. Desenlace"))
    st.markdown(tx(
        "- **Time to event** (for example death): an **event indicator 1 = the event occurred, 0 = it did not occur (censored)**, together "
        "with the event date (empty when there was no event).\n"
        "- **Binary outcome** (for example 30-day readmission): one column coded **1 = yes, 0 = no**.\n"
        "- **Continuous outcome** (for example a laboratory value): one numeric column in a single unit.\n"
        "- The outcome must be measured after time zero and defined in the same way for both strategies.",
        "- **Tiempo hasta el evento** (por ejemplo, muerte): un **indicador de evento 1 = ocurrió el evento, 0 = no ocurrió (censura)**, "
        "junto con la fecha del evento (vacía si no hubo evento).\n"
        "- **Desenlace binario** (por ejemplo, reingreso a 30 días): una columna codificada **1 = sí, 0 = no**.\n"
        "- **Desenlace continuo** (por ejemplo, un valor de laboratorio): una columna numérica en una sola unidad.\n"
        "- El desenlace debe medirse después del tiempo cero y definirse igual para ambas estrategias."))

    st.markdown(tx("#### 5. Baseline covariates", "#### 5. Covariables basales"))
    st.markdown(tx(
        "- Include the variables that influence both the treatment decision and the outcome (confounders), **measured at or before time "
        "zero**. Never include variables measured after the start of treatment or that may be a consequence of it.\n"
        "- **Continuous** variables as plain numbers, without units or text (`65`, not `65 years`).\n"
        "- **Categorical** variables with consistent categories (always `F`/`M`, not a mixture of `F`, `female` and `Female`) and not too "
        "many levels; rare categories can be merged beforehand when it makes clinical sense.\n"
        "- **Ordinal** variables (for example ECOG 0, 1, 2) as numbers.\n"
        "- In multicenter studies, add a **center** column.",
        "- Incluya las variables que influyen tanto en la decisión de tratamiento como en el desenlace (factores de confusión), **medidas en "
        "el tiempo cero o antes**. Nunca incluya variables medidas después del inicio del tratamiento o que puedan ser consecuencia de él.\n"
        "- Variables **continuas** como números simples, sin unidades ni texto (`65`, no `65 años`).\n"
        "- Variables **categóricas** con categorías consistentes (siempre `F`/`M`, no una mezcla de `F`, `fem` y `Femenino`) y sin "
        "demasiados niveles; las categorías poco frecuentes pueden agruparse antes si tiene sentido clínico.\n"
        "- Variables **ordinales** (por ejemplo, ECOG 0, 1, 2) como números.\n"
        "- En estudios multicéntricos, agregue una columna de **centro**."))

    st.markdown(tx("#### Example", "#### Ejemplo"))
    tpl = pd.DataFrame(GUIDE_TEMPLATE_ROWS, columns=GUIDE_TEMPLATE_COLUMNS[ss.lang])
    st.dataframe(tpl, hide_index=True, width="stretch")
    st.caption(tx("Illustrative rows. Participant 2 had no event: the event is 0, the event date is empty and follow-up ends at the last "
                  "follow-up date.",
                  "Filas ilustrativas. El participante 2 no presentó el evento: el evento es 0, la fecha del evento queda vacía y el "
                  "seguimiento termina en la fecha de último control."))
    st.download_button(tx("Download template (CSV)", "Descargar plantilla (CSV)"), tpl.to_csv(index=False),
                       tx("ttf_template.csv", "ttf_plantilla.csv"), "text/csv")

    st.markdown(tx("#### Checklist before loading", "#### Lista de verificación antes de cargar"))
    st.markdown(tx(
        "- [ ] One row per participant and a unique identifier.\n"
        "- [ ] Treatment coded 1/0 (or two clear categories) at time zero.\n"
        "- [ ] Time zero date and follow-up dates (or a precomputed time in a single unit).\n"
        "- [ ] Event coded 1/0.\n"
        "- [ ] Covariates measured at or before time zero, numeric or with consistent categories.\n"
        "- [ ] Empty cells for missing data and one date format per column.",
        "- [ ] Una fila por participante y un identificador único.\n"
        "- [ ] Tratamiento codificado 1/0 (o dos categorías claras) en el tiempo cero.\n"
        "- [ ] Fecha del tiempo cero y fechas de seguimiento (o un tiempo precalculado en una sola unidad).\n"
        "- [ ] Evento codificado 1/0.\n"
        "- [ ] Covariables medidas en el tiempo cero o antes, numéricas o con categorías consistentes.\n"
        "- [ ] Celdas vacías para los datos faltantes y un solo formato de fecha por columna."))

    st.divider()
    st.markdown(tx("#### Credits", "#### Créditos"))
    st.markdown(tx(
        f"**Target Trial Facilitator (TTF)** {VERSION_LABEL} was developed by **{', '.join(welcome.AUTHORS[:-1])} and "
        f"{welcome.AUTHORS[-1]}** ({welcome.INSTITUTION}).",
        f"**Target Trial Facilitator (TTF)** {VERSION_LABEL} fue desarrollado por **{', '.join(welcome.AUTHORS[:-1])} y "
        f"{welcome.AUTHORS[-1]}** ({welcome.INSTITUTION})."))
    st.info(tx("Feedback and comments are welcome at **carlos.gonzalezt@postgrado.uv.cl**.",
               "Cualquier comentario o sugerencia es bienvenido en **carlos.gonzalezt@postgrado.uv.cl**."), icon="✉️")


PAGES = {
    "guide": page_guide, "data": page_data, "population": page_population, "time_zero": page_time_zero, "treatment": page_treatment,
    "outcome": page_outcome, "covariates": page_covariates, "propensity_score": page_ps, "weighting": page_weighting,
    "diagnostics": page_diagnostics, "survival": page_survival, "sensitivity": page_sensitivity, "multiverse": page_multiverse,
    "economics": page_economics, "report": page_report, "dashboard": page_dashboard,
}

def code_panel():
    """Right-hand panel with the code of the current step, regenerated from the configuration on every change."""
    from ttf.export.live import LANGUAGES as CODE_LANGUAGES
    from ttf.export.live import full_script, step_code

    with st.container(key="code_panel"):
        st.markdown(tx("#### ‹/› Live code", "#### ‹/› Código en vivo"))
        lg = st.radio(tx("Language", "Lenguaje"), list(CODE_LANGUAGES), format_func=CODE_LANGUAGES.get, horizontal=True, key="code_lang",
                      label_visibility="collapsed")
        st.caption(tx(f"Code equivalent to “{dict(STEPS)[ss.step]}”, generated from the current configuration; it changes as you "
                      "edit the analysis. The complete script reproduces the analysis from the CSV file.",
                      f"Código equivalente a «{dict(STEPS)[ss.step]}», generado a partir de la configuración actual; cambia a medida "
                      "que edita el análisis. El script completo reproduce el análisis desde el archivo CSV."))
        hl = {"r": "r", "python": "python", "stata": None}[lg]
        c = cfg()
        if ss.step == "guide" or ss.df is None:
            st.info(tx("Load data (Step 1) to see the code of each step.", "Cargue los datos (paso 1) para ver el código de cada paso."))
            return
        try:
            code, full = step_code(c, ss.step, lg), full_script(c, lg)
        except Exception as e:  # the configuration may be incomplete while the user edits it
            st.caption(tx(f"The code will appear when the step is complete ({type(e).__name__}).",
                          f"El código aparecerá cuando el paso esté completo ({type(e).__name__})."))
            return
        if code.count("\n") > 32:
            with st.container(height=640, border=False):
                st.code(code, language=hl, line_numbers=True, wrap_lines=True)
        else:
            st.code(code, language=hl, line_numbers=True, wrap_lines=True)
        ext = {"r": "R", "stata": "do", "python": "py"}[lg]
        with st.expander(tx("Complete script", "Script completo")):
            st.code(full, language=hl)
        st.download_button(tx("Download complete script", "Descargar script completo"), full, f"ttf_analysis.{ext}", width="stretch",
                           key="code_download")


if ss.get("show_code"):
    main_col, code_col = st.columns([3, 2], gap="medium")
    with main_col:
        PAGES[ss.step]()
        st.divider()
        nav_buttons()
    with code_col:
        code_panel()
else:
    PAGES[ss.step]()
    st.divider()
    nav_buttons()
