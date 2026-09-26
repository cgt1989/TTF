"""Target Trial Facilitator (TTF): wizard interface.

Run with:  streamlit run app/streamlit_app.py

The interface only edits a structured :class:`ttf.config.StudyConfig` and
displays results returned by the analysis layers; it contains no statistics.
"""

from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ttf import VERSION_LABEL, branding, welcome  # noqa: E402
from ttf import settings as user_settings  # noqa: E402
from ttf.audit import CRITICAL, INFORMATION, WARNING, issues_frame  # noqa: E402
from ttf.config import (COVARIATE_TIMING, COVARIATE_TYPES, CRITERION_OPERATORS, ESTIMANDS, METHOD_ESTIMAND,  # noqa: E402
                        PH_TRANSFORMS, TIME_UNITS, TIME_ZERO_DEFINITIONS, TRUNCATION_OPTIONS, VARIABLE_TYPES,
                        CensoringRule, CovariateSpec, Criterion, SensitivitySpec, StudyConfig)
from ttf.data.io import load_data  # noqa: E402
from ttf.data.profiling import date_formats, profile_dataframe, profiles_frame, variable_types  # noqa: E402
from ttf.design.population import flow_frame  # noqa: E402
from ttf.pipeline import run_analysis, run_core  # noqa: E402
from ttf.reporting import figures as F  # noqa: E402
from ttf.reporting import tables as T  # noqa: E402
from ttf.validation import make_report  # noqa: E402

st.set_page_config(page_title="Target Trial Facilitator (TTF)", page_icon=branding.asset_path("ttf_favicon.png"), layout="wide")

STEPS = [
    ("data", "1. Data"),
    ("population", "2. Population"),
    ("time_zero", "3. Time zero"),
    ("treatment", "4. Treatment"),
    ("outcome", "5. Outcome"),
    ("covariates", "6. Baseline covariates"),
    ("propensity_score", "7. Propensity score"),
    ("weighting", "8. Weighting"),
    ("diagnostics", "9. Diagnostics"),
    ("survival", "10. Survival analysis"),
    ("sensitivity", "11. Sensitivity analysis"),
    ("multiverse", "11b. Multiverse (optional)"),
    ("report", "12. Report"),
    ("dashboard", "Dashboard"),
]
ICON = {"done": "✓", "warning": "⚠", "error": "✕", "pending": "○"}

WEIGHTING_METHOD_LABELS = {
    "iptw": "IPTW (ATE)", "stabilized_iptw": "Stabilized IPTW (ATE)", "overlap": "Overlap weighting (ATO)",
    "att": "ATT weighting (ATT)", "none": "None (unadjusted)", "matching": "Matching (planned)",
    "ipwra": "IPWRA (planned)", "aipw": "AIPW (planned)",
}
ESTIMAND_HELP = {
    "ATE": "Average treatment effect in the whole eligible population: what would happen if everyone followed the treatment "
           "strategy versus if everyone followed the comparator.",
    "ATT": "Average treatment effect in the treated: the effect among individuals like those who actually initiated the treatment strategy.",
    "ATO": "Average treatment effect in the overlap population: individuals with similar probabilities of receiving either strategy "
           "(clinical equipoise). Targeted by overlap weights; it is not the whole eligible population.",
}

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

ss = st.session_state
if "cfg" not in ss:
    ss.cfg = StudyConfig()
    ss.df = None
    ss.step = "data"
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


def fmt_none(x):
    return "(none)" if x is None else str(x)


def core_result():
    """Run design, adjustment and outcome layers; cached by configuration and data fingerprint."""
    if ss.df is None:
        return None
    key = cfg().to_json() + str(cfg().data.sha256)
    if key not in ss.cache:
        ss.cache = {key: run_core(ss.df, cfg())}
    return ss.cache[key]


def step_status(step: str) -> str:
    c = cfg()
    if step == "dashboard":
        return "done" if ss.result is not None else "pending"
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


def show_issues(step: str | None = None, core=None):
    core = core or core_result()
    if core is None:
        return
    iss = [i for i in core.issues if step is None or i.step == step]
    for i in sorted(iss, key=lambda x: {CRITICAL: 0, WARNING: 1, INFORMATION: 2}[x.severity]):
        text = f"**{i.severity}** · {i.message}" + (f"  \n_{i.recommendation}_" if i.recommendation else "")
        if i.severity == CRITICAL:
            st.error(text, icon="✕")
        elif i.severity == WARNING:
            st.warning(text, icon="⚠")
        else:
            st.info(text, icon="ℹ")


def metric(col, label, value, note: str = ""):
    col.metric(label, value)
    if note:
        col.caption(note)


def fig(f):
    st.pyplot(f, clear_figure=True, width="stretch")


# ---------------------------------------------------------------------------
# Welcome window (shown once per session unless disabled; the desktop launcher shows its own native window)
# ---------------------------------------------------------------------------


@st.dialog(welcome.WINDOW_TITLE, width="large")
def welcome_dialog():
    st.html(welcome.html_panel())
    c1, c2 = st.columns([3, 1])
    dont_show = c1.checkbox(welcome.DONT_SHOW, value=False)
    if c2.button(welcome.ENTER, width="stretch", type="primary"):
        if dont_show:
            user_settings.save(show_welcome=False)
        st.rerun()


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
    # so the widget keeps its identity and no click is lost when a status changes.
    status = {key: step_status(key) for key, _ in STEPS}
    names = dict(STEPS)
    if "nav" not in ss:
        ss.nav = ss.step
    st.radio("Workflow", [k for k, _ in STEPS], key="nav", label_visibility="collapsed",
             format_func=lambda k: f"{ICON[status[k]]}  {names[k]}")
    ss.step = ss.nav
    st.caption("✓ completed · ⚠ warning · ✕ error · ○ pending")
    if st.button("Acerca de TTF", width="stretch"):
        welcome_dialog()
    st.divider()
    st.download_button("Save configuration (JSON)", cfg().to_json(), file_name="ttf_config.json", mime="application/json",
                       width="stretch")
    up = st.file_uploader("Load configuration", type=["json"], key="cfg_upload")
    if up is not None and st.button("Apply configuration", width="stretch"):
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
    c1, _, c3 = st.columns([1, 4, 1])
    if i > 0:
        c1.button("← Previous", width="stretch", on_click=_goto, args=(order[i - 1],))
    if i < len(order) - 1:
        c3.button("Next →", width="stretch", type="primary", on_click=_goto, args=(order[i + 1],))


def header(title: str, subtitle: str = ""):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def page_data():
    header("Step 1 · Data", "Import and review the data. The source data are never modified; every transformation creates a new "
                            "variable and is recorded in the processing log.")
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Data file (CSV or XLSX)", type=["csv", "xlsx", "xls"])
        if up is not None and (ss.df is None or cfg().data.filename != up.name):
            df, meta = load_data(up.getvalue(), filename=up.name)
            ss.df = df
            ss.cfg = StudyConfig(data=cfg().data)
            d = cfg().data
            d.filename, d.sha256, d.n_rows, d.n_columns = meta["filename"], meta["sha256"], meta["n_rows"], meta["n_columns"]
            d.date_formats = date_formats(df)
            ss.result = None
            st.rerun()
    with c2:
        st.write("")
        st.write("")
        if st.button("Load simulated demonstration data (NSCLC, afatinib vs chemotherapy)", width="stretch"):
            from ttf.demo import demo_config, simulate_nsclc

            buf = simulate_nsclc().to_csv(index=False).encode()
            df, meta = load_data(buf, filename="demo_nsclc.csv")
            c = demo_config()
            c.data.sha256, c.data.n_rows, c.data.n_columns = meta["sha256"], meta["n_rows"], meta["n_columns"]
            c.data.date_formats = date_formats(df)
            ss.df, ss.cfg, ss.result = df, c, None
            st.rerun()
    if ss.df is None:
        st.info("Upload a data set or load the demonstration data to begin. Formats SAV and DTA are planned for future versions.")
        return
    df = ss.df
    d = cfg().data
    m = st.columns(4)
    m[0].metric("Participants (rows)", f"{len(df):,}")
    m[1].metric("Variables", df.shape[1])
    m[2].metric("Cells missing", f"{100 * df.isna().mean().mean():.1f}%")
    m[3].metric("File", d.filename)
    st.caption(f"SHA-256: `{d.sha256}`")
    prof = profile_dataframe(df, d.variable_types)
    pf = profiles_frame(prof)
    st.markdown("#### Variables")
    st.caption("Types are inferred automatically. Correct them in the 'type' column when needed; corrections are stored in the configuration.")
    edited = st.data_editor(
        pf, hide_index=True, width="stretch", height=420, key="types_editor",
        column_config={"type": st.column_config.SelectboxColumn("type", options=list(VARIABLE_TYPES), required=True)},
        disabled=[c for c in pf.columns if c != "type"],
    )
    inferred = {p.name: p.inferred_type for p in profile_dataframe(df)}
    overrides = {r["variable"]: r["type"] for _, r in edited.iterrows() if r["type"] != inferred.get(r["variable"])}
    if overrides != d.variable_types:
        d.variable_types = overrides
        st.rerun()
    ids = [p.name for p in prof if p.is_possible_identifier]
    opts, i = opt(list(df.columns), d.id_variable or (ids[0] if ids else None))
    d.id_variable = st.selectbox("Participant identifier", opts, index=i, format_func=fmt_none,
                                 help="Used to detect duplicated participants.")
    with st.expander("Distribution of a variable"):
        v = st.selectbox("Variable", list(df.columns))
        p = next(x for x in prof if x.name == v)
        if p.categories:
            st.bar_chart(pd.Series(p.categories, name="n"))
        elif p.inferred_type == "continuous":
            st.write({"min": p.minimum, "max": p.maximum, "mean": p.mean, "sd": p.sd, "median": p.median})
        d.descriptions[v] = st.text_input("Description (data dictionary)", d.descriptions.get(v, ""), key=f"desc_{v}")
    with st.expander("Preview of the source data (read-only)"):
        st.dataframe(df.head(50), width="stretch")
    show_issues("data")


def page_population():
    header("Step 2 · Population", "Eligibility criteria of the target trial, applied sequentially. Exclusion criteria remove the "
                                  "participants who meet the condition.")
    if ss.df is None:
        st.info("Load data first.")
        return
    crit = cfg().population.criteria
    base = pd.DataFrame([{"kind": c.kind, "variable": c.variable, "operator": c.operator,
                          "value": "" if c.value is None else (";".join(map(str, c.value)) if isinstance(c.value, list) else str(c.value)),
                          "label": c.label} for c in crit], columns=["kind", "variable", "operator", "value", "label"])
    st.caption("Values: for 'in', 'not_in' separate values with ';'. For 'between' write 'low;high'. Dates as YYYY-MM-DD.")
    ed = st.data_editor(base, num_rows="dynamic", width="stretch", hide_index=True, key="crit_editor",
                        column_config={
                            "kind": st.column_config.SelectboxColumn("kind", options=["inclusion", "exclusion"], required=True, default="inclusion"),
                            "variable": st.column_config.SelectboxColumn("variable", options=list(ss.df.columns), required=True),
                            "operator": st.column_config.SelectboxColumn("operator", options=list(CRITERION_OPERATORS), required=True, default="=="),
                            "value": st.column_config.TextColumn("value"),
                            "label": st.column_config.TextColumn("label (as reported)"),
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
    cfg().population.description = st.text_area("Description of the target population (for the protocol table)",
                                                cfg().population.description)
    try:
        core = run_core(ss.df, cfg(), stop_at="design")
    except Exception as exc:
        st.error(f"The criteria could not be evaluated: {exc}")
        return
    ff = flow_frame(core.cohort.flow)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Selection in real time")
        st.metric("Initial N", core.cohort.n_initial)
        st.dataframe(ff, hide_index=True, width="stretch")
    with c2:
        a = core.cohort.data.get("ttf_treat", pd.Series(dtype=float))
        lt = cfg().treatment.treated_label or str(cfg().treatment.treated_level)
        lc = cfg().treatment.comparator_label or str(cfg().treatment.comparator_level)
        fig(F.flow_diagram(core.cohort.flow, core.cohort.n_initial, int((a == 1).sum()), int((a == 0).sum()), (lt, lc)))
    show_issues("population", core)


def page_time_zero():
    header("Step 3 · Time zero", "Start of follow-up. In the target trial eligibility, assignment and time zero coincide; "
                                 "misalignment generates immortal time bias.")
    if ss.df is None:
        st.info("Load data first.")
        return
    tz = cfg().time_zero
    c1, c2 = st.columns(2)
    labels = {"treatment_start": "Treatment start date", "diagnosis": "Diagnosis date", "eligibility": "Eligibility date",
              "intervention": "Intervention date", "custom": "Custom date"}
    tz.definition = c1.selectbox("Time zero corresponds to", list(TIME_ZERO_DEFINITIONS),
                                 index=list(TIME_ZERO_DEFINITIONS).index(tz.definition), format_func=labels.get)
    dates = columns(("date",))
    opts, i = opt(dates, tz.date_variable)
    tz.date_variable = c2.selectbox("Date variable defining time zero", opts, index=i, format_func=fmt_none)
    tz.description = st.text_input("Operational definition (reported in Methods)", tz.description)
    tz.common_to_all_strategies = st.checkbox("The same time zero definition applies to both strategies", tz.common_to_all_strategies)
    t = cfg().treatment
    st.markdown("#### Alignment with treatment initiation")
    c1, c2 = st.columns(2)
    opts, i = opt(dates, t.start_date_variable)
    t.start_date_variable = c1.selectbox("Treatment initiation date (to detect immortal time)", opts, index=i, format_func=fmt_none)
    t.grace_period_days = c2.number_input("Grace period (days)", 0.0, 3650.0, float(t.grace_period_days), step=1.0,
                                          help="Grace periods require cloning, censoring and weighting (planned); a warning is shown when used.")
    if tz.date_variable:
        core = core_result()
        if core is not None and "ttf_t0" in core.cohort.data:
            t0 = core.cohort.data["ttf_t0"]
            st.caption(f"Time zero range in the eligible cohort: {t0.min().date()} to {t0.max().date()}")
    show_issues("time_zero")


def page_treatment():
    header("Step 4 · Treatment strategy", "Variable and categories that define the treatment and comparator strategies at time zero.")
    if ss.df is None:
        st.info("Load data first.")
        return
    t = cfg().treatment
    cand = columns(("binary", "categorical", "ordinal"))
    opts, i = opt(cand, t.variable)
    t.variable = st.selectbox("Treatment variable", opts, index=i, format_func=fmt_none)
    if not t.variable:
        return
    levels = ss.df[t.variable].dropna().unique().tolist()
    levels_s = [str(v) for v in levels]
    c1, c2 = st.columns(2)
    ti = levels_s.index(str(t.treated_level)) if str(t.treated_level) in levels_s else 0
    ci = levels_s.index(str(t.comparator_level)) if str(t.comparator_level) in levels_s else min(1, len(levels_s) - 1)
    tl = c1.selectbox("Treatment category", levels_s, index=ti)
    cl = c2.selectbox("Comparator category", levels_s, index=ci)
    t.treated_level, t.comparator_level = levels[levels_s.index(tl)], levels[levels_s.index(cl)]
    if isinstance(t.treated_level, np.generic):
        t.treated_level = t.treated_level.item()
    if isinstance(t.comparator_level, np.generic):
        t.comparator_level = t.comparator_level.item()
    t.treated_label = c1.text_input("Label of the treatment strategy", t.treated_label or tl)
    t.comparator_label = c2.text_input("Label of the comparator strategy", t.comparator_label or cl)
    t.description = c1.text_area("Treatment strategy (dose, duration, rules)", t.description)
    t.comparator_description = c2.text_area("Comparator strategy", t.comparator_description)
    core = run_core(ss.df, cfg(), stop_at="design")
    a = core.cohort.data.get("ttf_treat", pd.Series(dtype=float))
    n1, n0 = int((a == 1).sum()), int((a == 0).sum())
    m = st.columns(3)
    metric(m[0], f"N {t.treated_label}", n1, f"{100 * n1 / max(n1 + n0, 1):.1f}% of the comparison")
    metric(m[1], f"N {t.comparator_label}", n0, f"{100 * n0 / max(n1 + n0, 1):.1f}% of the comparison")
    m[2].metric("Ratio", f"{max(n1, n0) / max(min(n1, n0), 1):.1f} : 1")
    show_issues("treatment", core)


def page_outcome():
    header("Step 5 · Outcome, censoring and time horizon", "The software builds ttf_time (from time zero to event or censoring) "
                                                           "and ttf_event. Negative follow-up is never accepted silently.")
    if ss.df is None:
        st.info("Load data first.")
        return
    o, c, h = cfg().outcome, cfg().censoring, cfg().horizon
    c1, c2, c3 = st.columns(3)
    o.type = c1.selectbox("Outcome type", ["time_to_event", "binary", "continuous"], index=["time_to_event", "binary", "continuous"].index(o.type))
    o.name = c2.text_input("Outcome name", o.name)
    o.description = c3.text_input("Definition of the event", o.description)
    allc = list(ss.df.columns)
    dates = columns(("date",))
    if o.type == "time_to_event":
        o.input_mode = st.radio("Follow-up time is", ["dates", "precomputed"], index=["dates", "precomputed"].index(o.input_mode),
                                format_func={"dates": "computed from dates (recommended)", "precomputed": "an existing time variable"}.get,
                                horizontal=True)
        c1, c2, c3 = st.columns(3)
        if o.input_mode == "dates":
            opts, i = opt(dates, o.event_date_variable)
            o.event_date_variable = c1.selectbox("Event date", opts, index=i, format_func=fmt_none)
        else:
            opts, i = opt(columns(("continuous",)), o.time_variable)
            o.time_variable = c1.selectbox("Follow-up time variable", opts, index=i, format_func=fmt_none)
            o.time_variable_unit = c1.selectbox("Unit of that variable", list(TIME_UNITS), index=list(TIME_UNITS).index(o.time_variable_unit))
        opts, i = opt(allc, o.event_indicator_variable)
        o.event_indicator_variable = c2.selectbox("Event indicator (optional with dates)", opts, index=i, format_func=fmt_none)
        if o.event_indicator_variable:
            lv = [str(v) for v in ss.df[o.event_indicator_variable].dropna().unique().tolist()]
            vi = lv.index(str(o.event_indicator_value)) if str(o.event_indicator_value) in lv else 0
            raw = ss.df[o.event_indicator_variable].dropna().unique().tolist()
            sel = c2.selectbox("Value indicating the event", lv, index=vi)
            o.event_indicator_value = raw[lv.index(sel)].item() if isinstance(raw[lv.index(sel)], np.generic) else raw[lv.index(sel)]
        o.time_unit = c3.selectbox("Analysis time unit", list(TIME_UNITS), index=list(TIME_UNITS).index(o.time_unit))
        o.negative_time_handling = c3.selectbox("Negative follow-up", ["block", "exclude"], index=["block", "exclude"].index(o.negative_time_handling),
                                                format_func={"block": "block the analysis (default)", "exclude": "exclude and report"}.get)
        if o.input_mode == "dates":
            st.markdown("#### Censoring")
            c1, c2, c3 = st.columns(3)
            opts, i = opt(dates, c.last_followup_variable)
            c.last_followup_variable = c1.selectbox("Date of last follow-up", opts, index=i, format_func=fmt_none)
            opts, i = opt(dates, c.loss_to_followup_variable)
            c.loss_to_followup_variable = c2.selectbox("Date of loss to follow-up", opts, index=i, format_func=fmt_none)
            ad = c3.text_input("Administrative end of study (YYYY-MM-DD)", c.administrative_end_date or "")
            c.administrative_end_date = ad or None
            rules = pd.DataFrame([{"variable": r.variable, "label": r.label} for r in c.other_rules], columns=["variable", "label"])
            ed = st.data_editor(rules, num_rows="dynamic", hide_index=True, width="stretch", key="cens_rules",
                                column_config={"variable": st.column_config.SelectboxColumn("other censoring date", options=dates)})
            newr = [CensoringRule(r["variable"], r.get("label") or r["variable"]) for _, r in ed.iterrows() if r.get("variable")]
            if [x.__dict__ for x in newr] != [x.__dict__ for x in c.other_rules]:
                c.other_rules = newr
                st.rerun()
        st.markdown("#### Time horizon")
        c1, c2 = st.columns(2)
        mf = c1.number_input(f"Maximum follow-up ({o.time_unit}); 0 = no truncation", 0.0, 1e5, float(h.max_followup or 0.0))
        h.max_followup = mf or None
        tp = c2.text_input("Time points for survival probabilities (comma separated)", ", ".join(f"{x:g}" for x in h.time_points))
        try:
            h.time_points = [float(x) for x in tp.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error("Time points must be numbers.")
    else:
        opts, i = opt(allc, o.variable)
        o.variable = st.selectbox("Outcome variable", opts, index=i, format_func=fmt_none)
        if o.type == "binary" and o.variable:
            lv = [str(v) for v in ss.df[o.variable].dropna().unique()]
            o.binary_event_value = st.selectbox("Value indicating the outcome", lv, index=lv.index(str(o.binary_event_value)) if str(o.binary_event_value) in lv else 0)
    core = core_result()
    if core is not None and o.type == "time_to_event" and "ttf_time" in core.cohort.data:
        d = core.cohort.data
        lt = cfg().treatment.treated_label or "Treatment"
        lc = cfg().treatment.comparator_label or "Comparator"
        st.markdown("#### Constructed follow-up")
        m = st.columns(4)
        m[0].metric("Events", int(d["ttf_event"].sum()))
        m[1].metric("Censored", int((d["ttf_event"] == 0).sum()))
        m[2].metric(f"Median follow-up ({o.time_unit})", f"{d['ttf_time'].median():.1f}")
        m[3].metric("Negative times", int((d["ttf_time"] < 0).sum()))
        if "ttf_treat" in d:
            from ttf.design.outcome import censoring_table
            st.dataframe(censoring_table(d["ttf_time"], d["ttf_event"], d["ttf_end_reason"], d["ttf_treat"], (lt, lc)),
                         hide_index=True, width="stretch")
    show_issues("outcome")


def page_covariates():
    header("Step 6 · Baseline covariates", "Covariates of the propensity score. Only variables measured at or before time zero; "
                                           "never mediators, outcomes or post-treatment variables. Do not select covariates by p values.")
    if ss.df is None:
        st.info("Load data first.")
        return
    from ttf.design.time_zero import POST_BASELINE_PATTERN, reserved_variables

    covs = cfg().covariates.covariates
    reserved = reserved_variables(cfg())
    vt = variable_types(ss.df, cfg().data.variable_types)
    available = [c for c in ss.df.columns if c not in reserved and vt.get(c) not in ("identifier", "text")]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Available variables**")
        st.dataframe(pd.DataFrame({"variable": [a for a in available if a not in [c.name for c in covs]],
                                   "type": [vt[a] for a in available if a not in [c.name for c in covs]],
                                   "flag": ["name suggests post-baseline" if POST_BASELINE_PATTERN.search(a) else ""
                                            for a in available if a not in [c.name for c in covs]]}),
                     hide_index=True, width="stretch", height=300)
    with c2:
        sel = st.multiselect("Selected baseline covariates", available, default=[c.name for c in covs if c.name in available])
    old = {c.name: c for c in covs}
    new = []
    for name in sel:
        if name in old:
            new.append(old[name])
        else:
            t = vt.get(name)
            t = t if t in COVARIATE_TYPES else "categorical"
            new.append(CovariateSpec(name=name, type=t, timing="unknown", description=cfg().data.descriptions.get(name, "")))
    if [c.name for c in new] != [c.name for c in covs]:
        cfg().covariates.covariates = new
        st.rerun()
    if new:
        st.markdown("**Classification and timing** (edit if needed)")
        tab = pd.DataFrame([{"name": c.name, "type": c.type, "timing": c.timing,
                             "reference_level": "" if c.reference_level is None else str(c.reference_level),
                             "ordinal_coding": c.ordinal_coding, "measurement_date_variable": c.measurement_date_variable or "",
                             "rationale": c.rationale, "description": c.description} for c in new])
        ed = st.data_editor(tab, hide_index=True, width="stretch", key="cov_editor", disabled=["name"],
                            column_config={
                                "type": st.column_config.SelectboxColumn("type", options=list(COVARIATE_TYPES), required=True),
                                "timing": st.column_config.SelectboxColumn("timing", options=list(COVARIATE_TIMING), required=True,
                                                                           help="Confirm 'baseline' only after checking the measurement window."),
                                "ordinal_coding": st.column_config.SelectboxColumn("ordinal coding", options=["categorical", "linear"]),
                                "measurement_date_variable": st.column_config.SelectboxColumn("measurement date", options=[""] + columns(("date",))),
                                "rationale": st.column_config.TextColumn("why a confounder?"),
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
        if st.button("Confirm all as measured at or before time zero (baseline)"):
            for c in new:
                c.timing = "baseline" if c.timing == "unknown" else c.timing
            st.rerun()
    show_issues("covariates")


def page_ps():
    header("Step 7 · Propensity score", "P(Treatment = 1 | X) estimated by logistic regression. Coefficients are shown for "
                                        "transparency; p values are not a criterion to include or exclude covariates.")
    if ss.df is None:
        return
    p = cfg().propensity_score
    c1, c2 = st.columns(2)
    p.method = c1.selectbox("Estimation method", ["logistic"], format_func=lambda x: "Logistic regression",
                            help="Super Learner, GBM and random forest are planned for future versions.")
    c1.caption("Planned: Super Learner · GBM · random forest")
    p.missing_data = c2.selectbox("Missing covariate data", ["complete_case", "missing_indicator"],
                                  index=["complete_case", "missing_indicator"].index(p.missing_data),
                                  format_func={"complete_case": "Complete-case analysis",
                                               "missing_indicator": "Missing category for categorical covariates"}.get)
    core = core_result()
    if core is None or core.adjustment is None or core.adjustment.ps_model is None:
        show_issues("propensity_score")
        show_issues("covariates")
        st.info("Complete the previous steps without critical problems to estimate the propensity score.")
        return
    pm = core.adjustment.ps_model
    m = st.columns(4)
    m[0].metric("n", pm.n)
    m[1].metric("Parameters", pm.n_parameters)
    m[2].metric("C statistic", f"{pm.c_statistic:.3f}")
    m[3].metric("Converged", "yes" if pm.converged else "no")
    st.dataframe(T.ps_model_table(pm), hide_index=True, width="stretch")
    adj = core.adjustment
    lt = cfg().treatment.treated_label
    lc = cfg().treatment.comparator_label
    fig(F.ps_distribution(adj.data["ttf_ps"].to_numpy(), adj.treat, (lt, lc)))
    st.dataframe(adj.ps_summary.round(3), hide_index=True, width="stretch")
    show_issues("propensity_score")


def page_weighting():
    header("Step 8 · Confounding adjustment", "Select the estimand, the weighting method and, explicitly, any truncation or trimming.")
    if ss.df is None:
        return
    w = cfg().weighting
    c1, c2 = st.columns(2)
    w.estimand = c1.selectbox("Estimand", list(ESTIMANDS), index=list(ESTIMANDS).index(w.estimand))
    c1.info(ESTIMAND_HELP[w.estimand])
    methods = ["iptw", "stabilized_iptw", "overlap", "att", "none", "matching", "ipwra", "aipw"]
    w.method = c2.selectbox("Method", methods, index=methods.index(w.method), format_func=WEIGHTING_METHOD_LABELS.get)
    implied = METHOD_ESTIMAND.get(w.method)
    if implied and implied != w.estimand:
        c2.error(f"This method targets the {implied}. Change the estimand or the method.")
    st.markdown("#### Weight truncation")
    tlabels = {"none": "No truncation", "p1_99": "Percentiles 1 and 99", "p2.5_97.5": "Percentiles 2.5 and 97.5",
               "p5_95": "Percentiles 5 and 95", "custom": "Custom percentiles"}
    c1, c2, c3 = st.columns(3)
    w.truncation = c1.radio("Truncation", list(TRUNCATION_OPTIONS), index=list(TRUNCATION_OPTIONS).index(w.truncation), format_func=tlabels.get)
    if w.truncation == "custom":
        w.truncation_lower = c2.number_input("Lower percentile", 0.0, 49.0, float(w.truncation_lower or 1.0))
        w.truncation_upper = c3.number_input("Upper percentile", 51.0, 100.0, float(w.truncation_upper or 99.0))
    st.markdown("#### Trimming by propensity score (changes the target population)")
    c1, c2, c3 = st.columns(3)
    w.ps_trimming = c1.radio("Trimming", ["none", "symmetric", "custom"], index=["none", "symmetric", "custom"].index(w.ps_trimming),
                             format_func={"none": "No trimming", "symmetric": "Symmetric [a, 1 − a]", "custom": "Custom bounds"}.get)
    if w.ps_trimming != "none":
        w.ps_trim_lower = c2.number_input("Lower bound a", 0.0, 0.49, float(w.ps_trim_lower or 0.1))
        if w.ps_trimming == "custom":
            w.ps_trim_upper = c3.number_input("Upper bound", 0.51, 1.0, float(w.ps_trim_upper or 0.9))
    core = core_result()
    if core is not None and core.adjustment is not None and not core.adjustment.weights_summary.empty:
        adj = core.adjustment
        st.dataframe(adj.weights_summary.round(3), hide_index=True, width="stretch")
        if w.method != "none":
            fig(F.weight_distribution(adj.weights, adj.treat, (cfg().treatment.treated_label, cfg().treatment.comparator_label)))
    show_issues("weighting")


def page_diagnostics():
    header("Step 9 · Diagnostics", "Analysis validation check, covariate balance (SMD) and positivity.")
    if ss.df is None:
        return
    core = core_result()
    rep = make_report(core.issues, core.evaluated, cfg())
    n = rep.counts()
    m = st.columns(3)
    m[0].metric("Critical", n[CRITICAL])
    m[1].metric("Warnings", n[WARNING])
    m[2].metric("Information", n[INFORMATION])
    st.markdown("#### Analysis validation check")
    st.dataframe(rep.checklist, hide_index=True, width="stretch")
    adj = core.adjustment
    if adj is not None and not adj.balance.empty:
        c1, c2 = st.columns([1, 1])
        with c1:
            fig(F.love_plot(adj.balance, cfg().thresholds.smd_threshold))
        with c2:
            b = adj.balance_summary
            st.metric("Maximum |SMD| before → after", f"{b['max_smd_before']:.3f} → {b['max_smd_after']:.3f}")
            pos = adj.positivity
            metric(st, "Common support", f"[{pos['common_support_lower']:.3f}, {pos['common_support_upper']:.3f}]",
                   f"{pos['n_outside_common_support']} participants outside")
            st.metric("Effective sample size (treatment / comparator)", f"{pos['ess_treated']:.0f} / {pos['ess_comparator']:.0f}")
            st.metric("Maximum weight", f"{pos['max_weight']:.2f}")
        st.dataframe(T.balance_display(adj.balance), hide_index=True, width="stretch")
        a = adj.treat
        fig(F.ps_distribution(adj.data["ttf_ps"].to_numpy(), a, (cfg().treatment.treated_label, cfg().treatment.comparator_label),
                              adj.weights if cfg().weighting.method != "none" else None))
    with st.expander("All validation messages"):
        st.dataframe(issues_frame(rep.issues), hide_index=True, width="stretch")


def page_survival():
    header("Step 10 · Outcome analysis", "Kaplan-Meier (unweighted and weighted), weighted Cox model with robust variance, "
                                         "proportional hazards diagnostics and RMST.")
    if ss.df is None:
        return
    s, h = cfg().survival, cfg().horizon
    c1, c2, c3, c4 = st.columns(4)
    s.ties = c1.selectbox("Ties", ["efron", "breslow"], index=["efron", "breslow"].index(s.ties))
    s.km_conf_type = c2.selectbox("KM confidence interval", ["log-log", "log", "plain"], index=["log-log", "log", "plain"].index(s.km_conf_type))
    s.ph_transform = c3.selectbox("PH test time transform", list(PH_TRANSFORMS), index=list(PH_TRANSFORMS).index(s.ph_transform))
    s.stratify_by_center = c4.checkbox("Cox stratified by center", s.stratify_by_center, disabled=not cfg().center.variable)
    s.cluster_by_center = c4.checkbox("SE clustered by center", s.cluster_by_center, disabled=not cfg().center.variable,
                                      help="Cluster-robust variance for the hazard ratio and the RMST difference. "
                                           "Unreliable with few centers (a warning is shown below 30).")
    c1, c2, c3 = st.columns(3)
    s.variance = c1.radio("Confidence intervals", ["robust", "bootstrap"], index=["robust", "bootstrap"].index(s.variance),
                          format_func={"robust": "Robust (sandwich / influence function)", "bootstrap": "Robust + bootstrap re-estimating the PS"}.get)
    if s.variance == "bootstrap":
        s.n_bootstrap = c2.number_input("Bootstrap replicates", 50, 5000, int(s.n_bootstrap), step=50)
        s.bootstrap_seed = c3.number_input("Seed", 0, 2 ** 31 - 1, int(s.bootstrap_seed))
    taus = st.text_input(f"RMST horizons τ ({cfg().outcome.time_unit}, comma separated)", ", ".join(f"{x:g}" for x in h.rmst_tau))
    try:
        h.rmst_tau = [float(x) for x in taus.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.error("τ must be numeric.")
    if h.rmst_tau:
        pi = h.rmst_tau.index(h.primary_tau) if h.primary_tau in h.rmst_tau else 0
        h.primary_tau = st.selectbox("Primary τ", h.rmst_tau, index=pi)
    core = core_result()
    if core is None or core.survival is None:
        show_issues("survival", core)
        if core is not None and core.blocked:
            st.error("The analysis is blocked by critical problems. Review the Diagnostics step.")
        return
    sv = core.survival
    lt, lc = cfg().treatment.treated_label, cfg().treatment.comparator_label
    pts = h.time_points or sorted(sv.survival_at["time"].unique().tolist())
    from ttf.reporting.report import _risk_table
    risk = _risk_table(sv.km, pts)
    hr = sv.hr()
    m = st.columns(4)
    metric(m[0], "Hazard ratio", f"{hr['HR']:.2f}", f"95% CI {hr['lower']:.2f} to {hr['upper']:.2f}")
    rm = sv.primary_rmst(h.primary_tau)
    if rm:
        metric(m[1], f"RMST difference (τ = {rm.tau:g})", f"{rm.difference:.2f}", f"95% CI {rm.lower:.2f} to {rm.upper:.2f}")
    if sv.ph:
        m[2].metric("PH test (global p)", T.fmt_p(sv.ph.global_p))
    m[3].metric("Events", f"{sv.cox.n_events} / {sv.cox.n}")
    c1, c2 = st.columns(2)
    with c1:
        fig(F.km_plot(sv.km, cfg().outcome.time_unit, None, risk, pts, h.max_followup))
    with c2:
        if sv.km_weighted:
            fig(F.km_plot(sv.km_weighted, cfg().outcome.time_unit, None, risk, pts, h.max_followup, weighted=True))
    st.dataframe(T.survival_display(sv.survival_at), hide_index=True, width="stretch")
    st.markdown("#### Cox model")
    st.dataframe(pd.concat([sv.cox.summary().assign(model="weighted" if sv.weighted else "unweighted"),
                            sv.cox_unweighted.summary().assign(model="unweighted")]).round(4), hide_index=True, width="stretch")
    if sv.ph:
        st.markdown("#### Proportional hazards")
        c1, c2 = st.columns(2)
        with c1:
            fig(F.schoenfeld_plot(sv.ph, float(sv.cox.coef[0])))
        with c2:
            fig(F.loglog_plot(sv.km_weighted or sv.km, cfg().outcome.time_unit))
        st.dataframe(sv.ph.table.round(4), hide_index=True)
        if sv.ph.note:
            st.caption(sv.ph.note)
    if sv.rmst:
        st.markdown("#### Restricted mean survival time")
        st.caption("Interpretation: average difference in event-free time within the horizon τ.")
        st.dataframe(pd.DataFrame([r.to_dict() for r in sv.rmst]).round(3), hide_index=True, width="stretch")
    st.dataframe(sv.events.round(3), hide_index=True, width="stretch")
    if cfg().center.variable and core.adjustment is not None:
        render_centers(core)
    show_issues("survival", core)


def render_centers(core):
    from ttf.outcome.centers import center_curves, center_effects

    st.markdown("### By center (exploratory)")
    data = core.adjustment.data
    cc = center_curves(data, cfg())
    ce = center_effects(data, cfg())
    if cc is None or ce is None:
        st.info("Center analyses need a time-to-event outcome and a center variable (Step 11).")
        return
    c1, c2 = st.columns(2)
    kind = c1.radio("Curves", ["km", "na"], horizontal=True,
                    format_func={"km": "Kaplan-Meier", "na": "Nelson-Aalen cumulative hazard"}.get, key="center_kind")
    weighted = c2.checkbox("Weighted", value=cfg().weighting.method != "none", disabled=cfg().weighting.method == "none",
                           key="center_weighted")
    fig(F.center_curves_plot(cc, kind, weighted, cfg().outcome.time_unit, "en", cfg().horizon.max_followup))
    if ce.n_estimable:
        fig(F.center_forest(ce))
    h, it = ce.heterogeneity, ce.interaction
    m = st.columns(4)
    if ce.stratified:
        metric(m[0], "HR stratified by center", f"{ce.stratified['HR']:.2f}",
               f"95% CI {ce.stratified['lower']:.2f} to {ce.stratified['upper']:.2f}")
    if h.get("k", 0) >= 2:
        metric(m[1], "Cochran Q (p)", f"{h['Q']:.2f}", f"df {h['df']}, p = {T.fmt_p(h['p_value'])}")
        m[2].metric("I²", f"{h['I2']:.0f}%")
        metric(m[3], "Treatment × center interaction", T.fmt_p(it.get("p_value")), f"Wald χ² = {it.get('chisq', float('nan')):.2f}")
    st.dataframe(ce.table.round(3), hide_index=True, width="stretch")
    st.caption(ce.clustered_note + " Few centers imply low power: a non-significant heterogeneity test does not demonstrate homogeneity.")
    for i in ce.issues:
        (st.warning if i.severity == WARNING else st.info)(i.message)


SENS_LABELS = {
    "unadjusted": "Unadjusted (crude) analysis", "weighting_method": "Another weighting method", "truncation": "Weight truncation",
    "ps_trimming": "Propensity score trimming", "ps_covariates": "Alternative PS specification (remove covariates)",
    "horizon": "Different time horizon", "subgroup": "Subgroup analysis (exploratory)", "exclude_level": "Exclude a category",
    "restrict_centers": "Restrict to centers", "leave_one_center_out": "Leave one center out", "restrict": "Restrict to a clinical characteristic",
    "stratify_center": "Cox stratified by center", "missing_strategy": "Missing indicator for categorical covariates",
}


def page_sensitivity():
    header("Step 11 · Sensitivity and subgroup analyses", "Each analysis repeats the whole adjustment process. No analysis is "
                                                         "selected automatically as the best one.")
    if ss.df is None:
        return
    ctr = cfg().center
    c1, c2, c3 = st.columns(3)
    opts, i = opt(columns(("categorical", "binary", "ordinal")), ctr.variable)
    ctr.variable = c1.selectbox("Center variable", opts, index=i, format_func=fmt_none)
    ctr.min_participants = c2.number_input("Minimum participants per center", 1, 10000, ctr.min_participants)
    ctr.min_events = c3.number_input("Minimum events per center", 1, 10000, ctr.min_events)
    lst = cfg().sensitivity.analyses
    st.markdown("#### Planned analyses")
    for k, s in enumerate(lst):
        cc = st.columns([6, 1])
        cc[0].write(f"**{s.label}** · {SENS_LABELS.get(s.type, s.type)} · `{json.dumps(s.params)}`" + (" · exploratory" if s.exploratory else ""))
        if cc[1].button("Remove", key=f"rm_{k}"):
            lst.pop(k)
            st.rerun()
    with st.expander("Add an analysis", expanded=not lst):
        t = st.selectbox("Type", list(SENS_LABELS), format_func=SENS_LABELS.get)
        params = {}
        cols = list(ss.df.columns)
        if t == "weighting_method":
            params["method"] = st.selectbox("Method", ["iptw", "stabilized_iptw", "overlap", "att"], format_func=WEIGHTING_METHOD_LABELS.get)
        elif t == "truncation":
            params["truncation"] = st.selectbox("Truncation", ["p1_99", "p2.5_97.5", "p5_95"])
        elif t == "ps_trimming":
            params["ps_trimming"] = "symmetric"
            params["lower"] = st.number_input("a (keep a ≤ PS ≤ 1 − a)", 0.01, 0.49, 0.1)
        elif t == "ps_covariates":
            params["remove"] = st.multiselect("Covariates to remove", cfg().covariates.names)
        elif t == "horizon":
            params["max_followup"] = st.number_input(f"Maximum follow-up ({cfg().outcome.time_unit})", 1.0, 1e5, 36.0)
        elif t in ("subgroup", "exclude_level"):
            v = st.selectbox("Variable", cols)
            lv = sorted(ss.df[v].dropna().astype(str).unique().tolist())
            if t == "subgroup":
                params = {"variable": v, "levels": st.multiselect("Levels (one analysis per level)", lv, default=lv[:2])}
            else:
                params = {"variable": v, "level": st.selectbox("Level to exclude", lv)}
        elif t == "restrict_centers" and ctr.variable:
            params["centers"] = st.multiselect("Centers", sorted(ss.df[ctr.variable].dropna().astype(str).unique()))
        elif t == "restrict":
            v = st.selectbox("Variable", cols)
            op = st.selectbox("Operator", list(CRITERION_OPERATORS))
            val = st.text_input("Value")
            params["criterion"] = {"variable": v, "operator": op, "value": val, "kind": "inclusion", "label": f"{v} {op} {val}"}
        elif t == "missing_strategy":
            params["missing_data"] = "missing_indicator"
        label = st.text_input("Label", SENS_LABELS[t])
        if st.button("Add"):
            lst.append(SensitivitySpec(label, t, params, t == "subgroup"))
            st.rerun()
    if any(s.type == "subgroup" for s in lst):
        st.warning("Subgroup analyses are exploratory. Several subgroups imply multiple comparisons; no correction is applied "
                   "and differences between subgroups may arise by chance.", icon="⚠")
    if st.button("Run sensitivity analyses", type="primary"):
        from ttf.sensitivity import run_sensitivity_analyses
        core = core_result()
        if core.blocked:
            st.error("The primary analysis has critical problems.")
        else:
            with st.spinner("Running..."):
                ss.sens = run_sensitivity_analyses(ss.df, cfg(), core)
    if ss.get("sens") is not None:
        tab, iss = ss.sens
        st.dataframe(T.sensitivity_display(tab, cfg().outcome.time_unit), hide_index=True, width="stretch")
        if tab["HR"].notna().sum() > 1:
            fig(F.forest_plot(tab))
        for i in iss:
            (st.warning if i.severity == WARNING else st.info)(i.message)
    if ctr.variable:
        core = core_result()
        if core and core.adjustment is not None:
            from ttf.pipeline import center_table
            st.markdown("#### Description by center")
            st.dataframe(center_table(core, cfg()).round(2), hide_index=True, width="stretch")


def _mv_key() -> str:
    c = cfg().copy()
    c.multiverse.enabled = True
    c.created_at = ""
    c.report = type(c.report)()
    c.sensitivity.analyses = []
    return c.to_json() + str(c.data.sha256)


def page_multiverse():
    header("Step 11b · Multiverse of target trials (optional)",
           "Vary defensible methodological decisions jointly and display every estimate as a specification curve. "
           "It describes how much the effect depends on analytical choices; it is not a hypothesis test and must not be used "
           "to pick a preferred specification.")
    if ss.df is None:
        return
    mv = cfg().multiverse
    mv.enabled = st.toggle("Include the multiverse in the final analysis and report", mv.enabled)
    st.caption("An empty selection keeps a decision fixed at the value of the primary analysis; the primary analysis is always included.")
    c1, c2 = st.columns(2)
    wl = {k: v for k, v in WEIGHTING_METHOD_LABELS.items() if k in ("iptw", "stabilized_iptw", "overlap", "att", "none")}
    mv.weighting_methods = c1.multiselect("Weighting methods (changing the method may change the estimand)", list(wl),
                                          default=[x for x in mv.weighting_methods if x in wl], format_func=wl.get)
    tl = {"none": "No truncation", "p1_99": "Percentiles 1 and 99", "p2.5_97.5": "Percentiles 2.5 and 97.5", "p5_95": "Percentiles 5 and 95"}
    mv.truncations = c2.multiselect("Weight truncation", list(tl), default=[x for x in mv.truncations if x in tl], format_func=tl.get)
    trim_opts = [0.0, 0.01, 0.025, 0.05, 0.1]
    mv.trimming_levels = c1.multiselect("Symmetric PS trimming a (keep a ≤ PS ≤ 1 − a; 0 = none)", trim_opts,
                                        default=[x for x in mv.trimming_levels if x in trim_opts])
    ml = {"complete_case": "Complete-case", "missing_indicator": "Missing category"}
    mv.missing_strategies = c2.multiselect("Missing covariate data", list(ml), default=[x for x in mv.missing_strategies if x in ml],
                                           format_func=ml.get)
    mv.optional_covariates = c1.multiselect("Optional covariates (included / excluded)", cfg().covariates.names,
                                            default=[x for x in mv.optional_covariates if x in cfg().covariates.names])
    crit = cfg().population.criteria
    labels = {i: (c.label or f"{c.kind}: {c.variable} {c.operator} {c.value}") for i, c in enumerate(crit)}
    mv.optional_criteria = c2.multiselect("Optional eligibility criteria (applied / not applied)", list(labels),
                                          default=[i for i in mv.optional_criteria if i in labels], format_func=labels.get)
    hz = c1.text_input(f"Alternative time horizons ({cfg().outcome.time_unit}, comma separated; 0 = full follow-up)",
                       ", ".join(f"{x:g}" for x in mv.horizons))
    try:
        mv.horizons = [float(x) for x in hz.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        c1.error("Horizons must be numeric.")
    if cfg().center.variable:
        mv.stratify_center = [True, False] if c2.checkbox("Cox stratified and not stratified by center", bool(mv.stratify_center)) else []
    mv.max_specifications = int(c2.number_input("Maximum number of specifications (random sample above it)", 10, 5000,
                                                int(mv.max_specifications), step=10))
    from ttf.multiverse import dimensions, n_specifications, run_multiverse
    n = n_specifications(cfg())
    run_n = min(n, mv.max_specifications)
    st.info(f"{len(dimensions(cfg()))} decisions vary; {n} possible specifications; {run_n} will be analysed "
            f"(about {max(1, round(run_n * 0.3 / 60))} min).")
    if cfg().outcome.type != "time_to_event":
        st.warning("The multiverse is available for time-to-event outcomes.")
        return
    if st.button("Run multiverse", type="primary", disabled=n <= 1):
        core = core_result()
        if core is None or core.blocked:
            st.error("The primary analysis has critical problems; resolve them first.")
        else:
            bar = st.progress(0.0, "Running specifications")
            ss.multiverse_result = run_multiverse(ss.df, cfg(), progress=lambda f: bar.progress(min(f, 1.0), "Running specifications"))
            ss.multiverse_key = _mv_key()
            bar.empty()
    r = ss.get("multiverse_result")
    if r is None:
        return
    s = r.summary
    m = st.columns(4)
    m[0].metric("Specifications (estimable)", f"{s['n_specifications']} ({s['n_estimable']})")
    if s.get("n_estimable"):
        metric(m[1], "Median HR", f"{s['hr_median']:.2f}", f"IQR {s['hr_q1']:.2f} to {s['hr_q3']:.2f}; range {s['hr_min']:.2f} to {s['hr_max']:.2f}")
        metric(m[2], "CI entirely below 1", f"{s['pct_ci_below_1']:.0f}%", f"includes 1: {s['pct_ci_includes_1']:.0f}%; above 1: {s['pct_ci_above_1']:.0f}%")
        if "variance_ratio" in s:
            metric(m[3], "Specification / sampling variance", f"{s['variance_ratio']:.2f}",
                   "variance of log HR across specifications relative to the mean sampling variance")
        fig(F.specification_curve(r))
    for note in r.notes:
        st.caption(note)
    if len(r.influence):
        st.markdown("#### Influence of each decision (descriptive)")
        fig(F.decision_influence_plot(r.influence))
        st.dataframe(r.influence.round(3), hide_index=True, width="stretch")
    st.markdown("#### All specifications")
    st.dataframe(r.table.round(4), hide_index=True, width="stretch")
    st.download_button("Specifications (CSV)", r.table.to_csv(index=False), "ttf_multiverse.csv", "text/csv")


def page_report():
    header("Step 12 · Report and reproducibility", "Final analysis, automated report and reproducible scripts.")
    if ss.df is None:
        return
    r = cfg().report
    c1, c2 = st.columns(2)
    r.language = c1.selectbox("Report language", ["es", "en"], index=["es", "en"].index(r.language),
                              format_func={"es": "Español", "en": "English"}.get)
    r.title = c2.text_input("Title", r.title or cfg().title)
    r.investigators = st.text_input("Investigators / affiliation", r.investigators)
    r.data_source_description = st.text_area("Data source (purpose, type, location, setting, period, linkage)", r.data_source_description)
    r.target_trial_rationale = st.text_area("Rationale for emulating a target trial with these data", r.target_trial_rationale)
    core = core_result()
    rep = make_report(core.issues, core.evaluated, cfg())
    if rep.blocked:
        st.error("The final analysis cannot run: there are critical problems.")
        st.dataframe(issues_frame([i for i in rep.issues if i.severity == CRITICAL]), hide_index=True, width="stretch")
        return
    if rep.counts()[WARNING]:
        st.warning(f"{rep.counts()[WARNING]} warnings will be reported and considered in the interpretation.", icon="⚠")
    if st.button("Run final analysis", type="primary"):
        bar = st.progress(0.0, "Running")
        reuse = ss.get("multiverse_result") if ss.get("multiverse_key") == _mv_key() else None
        ss.result = run_analysis(ss.df, cfg().stamp(), progress=lambda stage, f: bar.progress(min(f, 1.0), stage),
                                 multiverse_result=reuse)
        bar.empty()
    res = ss.result
    if res is None:
        return
    from ttf.reporting.report import build_report, figure_set
    with st.spinner("Building report"):
        figs = figure_set(res, r.language)
        html_report = build_report(res, r.language, figs)
    st.success("Final analysis completed.")
    c = st.columns(4)
    c[0].download_button("Report (HTML)", html_report, "ttf_report.html", "text/html", width="stretch")
    c[1].download_button("Configuration (JSON)", res.config.to_json(), "ttf_config.json", "application/json", width="stretch")
    c[2].download_button("Results (JSON)", json.dumps(res.to_dict(), indent=2, default=str, ensure_ascii=False), "ttf_results.json",
                         "application/json", width="stretch")
    data = res.adjustment.data if res.adjustment is not None else res.cohort.data
    c[3].download_button("Analysis data set (CSV)", data.to_csv(index=False), "ttf_analysis_dataset.csv", "text/csv", width="stretch")
    try:
        from ttf.export import scripts
        c = st.columns(3)
        c[0].download_button("Python script", scripts.python_script(res.config), "ttf_analysis.py", width="stretch")
        c[1].download_button("R script", scripts.r_script(res.config), "ttf_analysis.R", width="stretch")
        c[2].download_button("Stata do-file", scripts.stata_script(res.config), "ttf_analysis.do", width="stretch")
    except ImportError:
        st.caption("Script export module not available in this build.")
    st.markdown("#### Processing log")
    st.dataframe(res.log.to_frame(), hide_index=True, width="stretch")
    with st.expander("Preview of the report"):
        st.components.v1.html(html_report, height=900, scrolling=True)


def page_dashboard():
    header("Dashboard", "Summary of the final analysis.")
    res = ss.result
    if res is None:
        st.info("Run the final analysis in Step 12.")
        return
    d = res.dashboard()
    u = cfg().outcome.time_unit
    st.markdown("#### Cohort")
    c = st.columns(3)
    c[0].metric("N total", d["cohort"]["n_total"])
    c[1].metric(f"N {cfg().treatment.treated_label}", d["cohort"]["n_treated"])
    c[2].metric(f"N {cfg().treatment.comparator_label}", d["cohort"]["n_comparator"])
    if d.get("follow_up"):
        f = d["follow_up"]
        st.markdown("#### Follow-up")
        c = st.columns(4)
        c[0].metric(f"Median follow-up ({u})", f"{f['median']:.1f}")
        c[1].metric("IQR", f"{f['q1']:.1f} to {f['q3']:.1f}")
        c[2].metric("Events", f["events"])
        c[3].metric("Censored", f["censored"])
    if d.get("balance"):
        b = d["balance"]
        st.markdown("#### Balance")
        c = st.columns(3)
        c[0].metric("Maximum SMD before", f"{b['max_smd_before']:.3f}")
        c[1].metric("Maximum SMD after", f"{b['max_smd_after']:.3f}")
        c[2].metric("Effective sample size", f"{b['ess_treated']:.0f} / {b['ess_comparator']:.0f}")
    if d.get("survival"):
        s = d["survival"]
        st.markdown("#### Survival")
        c = st.columns(4)
        c[0].metric(f"Median survival ({u})", f"{T.fmt(s['median_treated'], 1)} vs {T.fmt(s['median_comparator'], 1)}")
        metric(c[1], "HR (95% CI)", f"{s['hr']:.2f}", f"{s['hr_lower']:.2f} to {s['hr_upper']:.2f}")
        if s.get("rmst_difference") is not None:
            metric(c[2], f"RMST difference (τ = {s['rmst_tau']:g})", f"{s['rmst_difference']:.2f}",
                   f"95% CI {s['rmst_lower']:.2f} to {s['rmst_upper']:.2f}")
        if s.get("hr_boot_lower") is not None:
            c[3].metric("HR bootstrap CI", f"{s['hr_boot_lower']:.2f} to {s['hr_boot_upper']:.2f}")
    dg = d.get("diagnostics", {})
    st.markdown("#### Diagnostics")
    c = st.columns(4)
    if dg.get("common_support"):
        c[0].metric("Outside common support", dg.get("n_outside_common_support"))
        c[1].metric("Maximum weight", f"{dg.get('max_weight'):.2f}")
    if dg.get("ph_global_p") is not None:
        c[2].metric("Proportional hazards (p)", T.fmt_p(dg["ph_global_p"]))
    v = d["validation"]
    c[3].metric("Critical / warnings / info", f"{v['Critical']} / {v['Warning']} / {v['Information']}")
    if res.multiverse is not None and res.multiverse.summary.get("n_estimable"):
        sm = res.multiverse.summary
        st.markdown("#### Multiverse")
        c = st.columns(3)
        c[0].metric("Specifications", sm["n_estimable"])
        metric(c[1], "HR range", f"{sm['hr_min']:.2f} to {sm['hr_max']:.2f}", f"median {sm['hr_median']:.2f}")
        metric(c[2], "CI excludes 1", f"{sm['pct_ci_below_1'] + sm['pct_ci_above_1']:.0f}%")
    if res.survival is not None and res.survival.km_weighted:
        fig(F.km_plot(res.survival.km_weighted, u, None, None, None, cfg().horizon.max_followup, weighted=True))


PAGES = {
    "data": page_data, "population": page_population, "time_zero": page_time_zero, "treatment": page_treatment,
    "outcome": page_outcome, "covariates": page_covariates, "propensity_score": page_ps, "weighting": page_weighting,
    "diagnostics": page_diagnostics, "survival": page_survival, "sensitivity": page_sensitivity, "multiverse": page_multiverse, "report": page_report,
    "dashboard": page_dashboard,
}

PAGES[ss.step]()
st.divider()
nav_buttons()
