"""Automated report (self-contained HTML).

The report collects the protocol specification, methods, results, figures,
diagnostics, interpretation, the TARGET checklist and a reproducibility
appendix (configuration, processing log, software versions and data
fingerprint). Figures are embedded as PNG so the file can be shared or printed
to PDF without external resources.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
from typing import Optional

import numpy as np
import pandas as pd
from jinja2 import Environment

from ttf import branding
from ttf.design.outcome import censoring_table
from ttf.reporting import figures as F
from ttf.reporting import tables as T
from ttf.i18n import CHECKS_ES, HEADERS_ES, LOG_ACTIONS_ES, STAGES_ES, STATUS_ES, loc  # noqa: F401
from ttf.reporting.references import Citer
from ttf.reporting.target_checklist import checklist
from ttf.reporting.text import interpretation, methods, results, results_extra, UNITS


CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#8b8a85;--line:#e6e5e1;--soft:#f5f4f1;--accent:#0d366b;--blue:#2a78d6;
--crit:#b3261e;--warn:#9a6700;--info:#1c5cab;--ok:#1a7f37}
*{box-sizing:border-box}
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:#fff;margin:0;line-height:1.55;font-size:15px}
main{max-width:1040px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;gap:18px;align-items:center;border-bottom:1px solid var(--line);padding-bottom:14px;margin-bottom:18px}
header svg{width:64px;height:64px;flex:none}
h1{font-size:1.45rem;margin:0 0 2px;color:var(--accent)} h2{font-size:1.2rem;margin:34px 0 8px;color:var(--accent);border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:1.02rem;margin:22px 0 6px}
.meta{color:var(--ink2);font-size:.86rem}
p{margin:6px 0 10px;text-align:justify}
table{border-collapse:collapse;width:100%;font-size:.82rem;margin:8px 0 16px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}
.tw{overflow-x:auto}
figure{margin:10px 0 18px} figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px}
figcaption{font-size:.84rem;color:var(--ink2);margin-top:4px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:10px 0 18px}
.tile{border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.tile .k{font-size:.78rem;color:var(--ink2)} .tile .v{font-size:1.25rem;font-weight:600}
.tile .s{font-size:.78rem;color:var(--muted)}
.sev-Critical{color:var(--crit);font-weight:600}.sev-Warning{color:var(--warn);font-weight:600}.sev-Information{color:var(--info)}
.sev-Pass{color:var(--ok);font-weight:600}
.note{background:var(--soft);border-left:3px solid var(--accent);padding:8px 12px;border-radius:4px;font-size:.88rem}
pre{background:var(--soft);padding:10px;border-radius:6px;overflow-x:auto;font-size:.75rem}
ol.refs li{font-size:.86rem;margin-bottom:4px}
.print{margin-left:auto;flex:none;border:1px solid var(--accent);background:#fff;color:var(--accent);border-radius:6px;padding:6px 12px;
font:600 .85rem inherit;cursor:pointer} .print:hover{background:var(--accent);color:#fff}
@media print{main{max-width:none}h2{page-break-after:avoid}figure,table{page-break-inside:avoid}.print{display:none}}
"""

TEMPLATE = """<!doctype html>
<html lang="{{ lang }}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><style>{{ css }}</style></head>
<body><main>
<header>{{ icon }}<div><h1>{{ title }}</h1>
<div class="meta">Target Trial Facilitator (TTF) {{ meta.app_version_label or ('v' ~ meta.app_version) }} · {{ L.generated }} {{ meta.analysis_datetime }} ·
{{ L.data }}: {{ config.data.filename }} (SHA-256 {{ (config.data.sha256 or '')[:16] }})</div>
{% if config.report.investigators %}<div class="meta">{{ config.report.investigators }}</div>{% endif %}</div>
<button class="print" type="button" onclick="window.print()" title="{{ L.print_hint }}">{{ L.print }}</button></header>

<div class="note">{{ L.disclaimer }}</div>

<h2>{{ L.dashboard }}</h2>
<div class="tiles">
{% for t in tiles %}<div class="tile"><div class="k">{{ t[0] }}</div><div class="v">{{ t[1] }}</div><div class="s">{{ t[2] }}</div></div>{% endfor %}
</div>

<h2>{{ L.validation }}</h2>
<p>{{ L.validation_text }}</p>
{{ checklist_html }}

<h2>{{ L.protocol }}</h2>
{{ protocol_html }}

<h2>{{ L.methods }}</h2>
{% for h, ps in methods %}<h3>{{ h }}</h3>{% for p in ps %}<p>{{ p }}</p>{% endfor %}{% endfor %}

<h2>{{ L.results }}</h2>
{% for h, ps in results %}<h3>{{ h }}</h3>{% for p in ps %}<p>{{ p }}</p>{% endfor %}{% endfor %}

{% for block in blocks %}
<h3>{{ block.title }}</h3>
{% if block.text %}<p>{{ block.text }}</p>{% endif %}
{% if block.img %}<figure><img alt="{{ block.title }}" src="data:image/png;base64,{{ block.img }}"><figcaption>{{ block.caption }}</figcaption></figure>{% endif %}
{% if block.table %}<div class="tw">{{ block.table }}</div>{% endif %}
{% endfor %}

{% if cea_html %}<h2>{{ L.cea }}</h2>
<div class="note">{{ L.cea_note }}</div>
{{ cea_html }}{% endif %}

<h2>{{ L.interpretation }}</h2>
{% for p in interp %}<p>{{ p }}</p>{% endfor %}

<h2>{{ L.target }}</h2>
<p>{{ L.target_text }}</p>
<div class="tw">{{ target_html }}</div>

<h2>{{ L.references }}</h2>
<ol class="refs">{% for r in refs %}<li>{{ r }}</li>{% endfor %}</ol>

<h2>{{ L.appendix }}</h2>
<h3>{{ L.issues }}</h3><div class="tw">{{ issues_html }}</div>
<h3>{{ L.log }}</h3><div class="tw">{{ log_html }}</div>
<h3>{{ L.software }}</h3><pre>{{ software }}</pre>
<h3>{{ L.config }}</h3><pre>{{ config_json }}</pre>
</main></body></html>
"""

LABELS = {
    "es": dict(cea="Análisis de costo-efectividad (opcional)",
               cea_note="Evaluación económica realizada a partir de los resultados de la emulación. Los resultados dependen de los datos "
                        "clínicos, económicos y de los supuestos introducidos por el usuario, y no determinan qué intervención debe "
                        "seleccionarse. El informe completo de costo-efectividad, con la lista CHEERS 2022, se descarga por separado.",
               print="Guardar como PDF", print_hint="Use «Guardar como PDF» como destino en el cuadro de impresión.", generated="generado el", data="datos", dashboard="Resumen de resultados", validation="Validación del análisis",
               validation_text="Comprobaciones automáticas realizadas antes de ejecutar el análisis final. Los problemas críticos impiden el análisis; "
                               "las advertencias se muestran y se consideran en la interpretación.",
               protocol="Especificación y emulación del ensayo objetivo", methods="Métodos", results="Resultados",
               interpretation="Interpretación", target="Lista de chequeo TARGET",
               target_text="Diseño identificado: estudio observacional que emula un ensayo objetivo pragmático de grupos paralelos con ajuste "
                           "por confusores basales. La guía de reporte correspondiente es TARGET (Cashin et al., 2025; 21 ítems), publicada "
                           "simultáneamente en varias revistas y vigente a la fecha de esta versión. La tabla indica qué ítems quedan cubiertos por "
                           "este informe y qué modificaciones concretas debe realizar el equipo investigador en el manuscrito.",
               references="Referencias", appendix="Anexo de reproducibilidad", issues="Registro completo de validación",
               log="Registro de procesamiento de datos", software="Software y metadatos", config="Configuración completa del análisis (JSON)",
               disclaimer="Este informe se generó automáticamente a partir de decisiones registradas por el equipo investigador. Describe los "
                          "resultados de forma prudente y no sustituye el juicio epidemiológico ni la revisión crítica del análisis."),
    "en": dict(cea="Cost-effectiveness analysis (optional)",
               cea_note="Economic evaluation based on the results of the emulation. The results depend on the clinical and economic data "
                        "and on the assumptions entered by the user, and do not determine which intervention should be selected. The complete "
                        "cost-effectiveness report, with the CHEERS 2022 checklist, is downloaded separately.",
               print="Save as PDF", print_hint="Choose “Save as PDF” as the destination in the print dialog.", generated="generated on", data="data", dashboard="Results summary", validation="Analysis validation",
               validation_text="Automatic checks run before the final analysis. Critical problems block the analysis; warnings are displayed and "
                               "considered in the interpretation.",
               protocol="Target trial specification and emulation", methods="Methods", results="Results",
               interpretation="Interpretation", target="TARGET checklist",
               target_text="Design identified: observational study emulating a pragmatic parallel-group target trial with adjustment for baseline "
                           "confounders. The corresponding reporting guideline is TARGET (Cashin et al., 2025; 21 items), published simultaneously "
                           "in several journals and current at the time of this version. The table shows which items are covered by this report and "
                           "which specific changes the investigators must make in the manuscript.",
               references="References", appendix="Reproducibility appendix", issues="Full validation log",
               log="Data processing log", software="Software and metadata", config="Complete analysis configuration (JSON)",
               disclaimer="This report was generated automatically from decisions recorded by the investigators. It describes the results "
                          "prudently and does not replace epidemiological judgement or critical review of the analysis."),
}


def _table(df: Optional[pd.DataFrame], lang: str, classes: str = "") -> str:
    if df is None or len(df) == 0:
        return ""
    d = df.copy()
    if lang == "es":
        d = d.rename(columns={c: HEADERS_ES.get(c, c) for c in d.columns})
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:,.3f}".rstrip("0").rstrip(".")))
    out = d.to_html(index=False, escape=True, border=0, na_rep="", classes=classes)
    for sev in ("Critical", "Warning", "Information", "Pass"):
        out = out.replace(f"<td>{sev}</td>", f'<td class="sev-{sev}">{sev}</td>')
    return out




def _checklist_frame(res, lang: str) -> pd.DataFrame:
    df = res.validation.checklist.copy()
    if lang == "es":
        df["description"] = df["check"].map(CHECKS_ES).fillna(df["description"])
        df["messages"] = res.validation.checklist_frame("es")["Mensajes"].to_numpy()
    return df


def _issues_frame(issues, lang: str) -> pd.DataFrame:
    """Validation log; severities stay in English here so that _localize_status can colour and translate them."""
    rows = []
    for i in issues:
        d = i.to_dict()
        for k in ("message", "detail", "recommendation"):
            d[k] = loc(getattr(i, k), lang)
        if lang == "es":
            d["step"] = STAGES_ES.get(d["step"], d["step"])
        rows.append(d)
    return pd.DataFrame(rows)


def _log_frame(res, lang: str) -> pd.DataFrame:
    df = res.log.to_frame(lang)
    if lang == "es" and not df.empty:
        df["stage"] = df["stage"].map(lambda v: STAGES_ES.get(v, v))
        df["action"] = df["action"].map(lambda v: LOG_ACTIONS_ES.get(v, v))
        df["detail"] = df["detail"].map(lambda v: LOG_ACTIONS_ES.get(v, v))
    return df


def _localize_status(html_str: str, lang: str) -> str:
    if lang != "es":
        return html_str
    for en, es_ in STATUS_ES.items():
        html_str = html_str.replace(f'">{en}</td>', f'">{es_}</td>').replace(f"<td>{en}</td>", f"<td>{es_}</td>")
    return html_str


def _multiverse_notes(mv, lang: str) -> str:
    es = lang == "es"
    notes = []
    if mv.sampled:
        notes.append(f"Se analizaron {len(mv.table)} de {mv.n_total} especificaciones (muestra aleatoria que siempre incluye el "
                     "análisis principal)." if es else
                     f"{len(mv.table)} of {mv.n_total} specifications were analysed (random sample always including the primary analysis).")
    if len(mv.table) and mv.table["estimand"].nunique() > 1:
        ests = ", ".join(sorted(mv.table["estimand"].unique()))
        notes.append(f"El multiverso combina estimandos distintos ({ests}), que responden a preguntas causales diferentes." if es else
                     f"The multiverse combines different estimands ({ests}), which answer different causal questions.")
    return " ".join(notes)


def labels_of(cfg) -> tuple[str, str]:
    t = cfg.treatment
    return (t.treated_label or str(t.treated_level)), (t.comparator_label or str(t.comparator_level))


def dag_names(cfg) -> tuple[str, str]:
    """Names of the treatment and outcome nodes of the covariate DAG."""
    o = cfg.outcome
    return (cfg.treatment.variable or "A"), (o.name or o.event_indicator_variable or o.variable or "Y")


def subgroup_result(res):
    """Kaplan-Meier curves by the subgroup variable chosen in the survival step, if any."""
    sv = res.config.survival
    adj = res.core.adjustment
    if not sv.km_subgroup_variable or adj is None or res.core.survival is None:
        return None
    from ttf.outcome.centers import subgroup_curves

    return subgroup_curves(adj.data, res.config, sv.km_subgroup_variable, sv.km_subgroup_cutpoints, sv.km_subgroup_groups)


def figure_set(res, lang: Optional[str] = None, fmt: str = "png", dpi: int = 160) -> dict[str, bytes]:
    """All figures as bytes in ``fmt`` at ``dpi`` (shared by the UI, the figure export and the report)."""
    cfg = res.config
    lang = lang or cfg.report.language or "en"
    png = lambda fig: F.to_bytes(fig, fmt, dpi)  # noqa: E731
    core = res.core
    lt, lc = labels_of(cfg)
    out: dict[str, bytes] = {}
    flow = core.flow
    adj = core.adjustment
    data = adj.data if adj is not None else core.cohort.data
    a = data["ttf_treat"].to_numpy()
    out["flow"] = png(F.flow_diagram(flow, core.cohort.n_initial, int((a == 1).sum()), int((a == 0).sum()), (lt, lc), lang))
    cv = cfg.covariates
    if cv.covariates or cv.excluded:
        out["dag"] = png(F.dag_plot(*dag_names(cfg), cv.names, [(e.name, e.reason) for e in cv.excluded], lang))
    if adj is not None and adj.ps_model is not None:
        w = adj.weights if cfg.weighting.method != "none" else None
        matched = cfg.weighting.method == "matching"
        out["ps"] = png(F.ps_distribution(data["ttf_ps"].to_numpy(), a, (lt, lc), w, lang, matched=matched))
        out["ps_overlap"] = png(F.ps_overlap(data["ttf_ps"].to_numpy(), a, (lt, lc), w, lang, matched=matched))
        if cfg.weighting.method != "none" and not (matched and not cfg.weighting.matching_replacement):
            out["weights"] = png(F.weight_distribution(adj.weights, a, (lt, lc), lang))
        if not adj.balance.empty:
            out["love"] = png(F.love_plot(adj.balance, cfg.thresholds.smd_threshold, lang, matched=matched))
    s = core.survival
    if s is not None:
        unit = cfg.outcome.time_unit
        xmax = cfg.horizon.max_followup
        pts = cfg.horizon.time_points or sorted(s.survival_at["time"].unique().tolist())
        risk_u = _risk_table(s.km, pts)
        out["km"] = png(F.km_plot(s.km, unit, None, risk_u, pts, xmax, lang=lang))
        if s.km_weighted:
            psm = cfg.weighting.method == "matching"
            risk_w = _risk_table(s.km_weighted, pts) if psm else risk_u
            out["km_weighted"] = png(F.km_plot(s.km_weighted, unit, None, risk_w, pts, xmax, weighted=True, lang=lang, matched=psm))
        if s.ph is not None:
            out["schoenfeld"] = png(F.schoenfeld_plot(s.ph, float(s.cox.coef[0]), lang=lang))
            out["loglog"] = png(F.loglog_plot(s.km_weighted or s.km, unit, lang))
        sg = subgroup_result(res)
        if sg is not None:
            out["km_subgroup"] = png(F.subgroup_km_plot(sg, cfg.survival.km_subgroup_variable,
                                                        cfg.weighting.method != "none", unit, lang, xmax))
    if res.sensitivity is not None and "HR" in res.sensitivity and res.sensitivity["HR"].notna().sum() > 1:
        out["forest"] = png(F.forest_plot(res.sensitivity, lang=lang))
    cc = getattr(res, "center_curves", None)
    if cc is not None:
        weighted = cfg.weighting.method != "none"
        xmax = cfg.horizon.max_followup
        out["center_km"] = png(F.center_curves_plot(cc, "km", weighted, cfg.outcome.time_unit, lang, xmax))
        out["center_na"] = png(F.center_curves_plot(cc, "na", weighted, cfg.outcome.time_unit, lang, xmax))
    ce = getattr(res, "center_effects", None)
    if ce is not None and ce.n_estimable >= 1:
        out["center_forest"] = png(F.center_forest(ce, lang))
    mv = getattr(res, "multiverse", None)
    if mv is not None and mv.summary.get("n_estimable"):
        out["spec_curve"] = png(F.specification_curve(mv, lang))
        if len(mv.influence):
            out["decision_influence"] = png(F.decision_influence_plot(mv.influence, lang))
    return out


def _risk_table(km: dict, points) -> pd.DataFrame:
    rows = []
    for arm, k in km.items():
        for tp in [0.0] + list(points):
            r = k.at(tp)
            rows.append({"strategy": arm, "time": tp, "n_at_risk": r["n_risk"]})
    return pd.DataFrame(rows)


def _tiles(res, lang: str) -> list[tuple[str, str, str]]:
    d = res.dashboard()
    es = lang == "es"
    u = UNITS[lang][res.config.outcome.time_unit]
    c = d["cohort"]
    tiles = [("N total" if es else "Total N", (f"{c['n_total']}" if es else f"{c['n_total']:,}"), f"{c['n_treated']} vs {c['n_comparator']}")]
    fu = d.get("follow_up") or {}
    if fu:
        tiles.append(("Mediana de seguimiento" if es else "Median follow-up", f"{fu['median']:.1f} {u}",
                      f"RIC {fu['q1']:.1f} a {fu['q3']:.1f}" if es else f"IQR {fu['q1']:.1f} to {fu['q3']:.1f}"))
        tiles.append(("Eventos / censuras" if es else "Events / censored", f"{fu['events']} / {fu['censored']}", ""))
    b = d.get("balance") or {}
    if b:
        tiles.append(("SMD máxima antes / después" if es else "Max SMD before / after", f"{b['max_smd_before']:.3f} / {b['max_smd_after']:.3f}",
                      (f"Tamaño efectivo {b['ess_treated']:.0f} / {b['ess_comparator']:.0f}" if es else
                       f"ESS {b['ess_treated']:.0f} / {b['ess_comparator']:.0f}")))
    s = d.get("survival") or {}
    if s and s.get("hr") is not None:
        tiles.append(("Hazard ratio (IC 95%)" if es else "Hazard ratio (95% CI)", f"{s['hr']:.2f}", f"{s['hr_lower']:.2f} a {s['hr_upper']:.2f}" if es else f"{s['hr_lower']:.2f} to {s['hr_upper']:.2f}"))
        mt, mc = s["median_treated"], s["median_comparator"]
        tiles.append(("Mediana de supervivencia" if es else "Median survival", f"{T.fmt(mt, 1)} vs {T.fmt(mc, 1)}", u))
    if s and s.get("rmst_difference") is not None:
        tiles.append((f"Diferencia de RMST (τ = {s['rmst_tau']:g})" if es else f"RMST difference (τ = {s['rmst_tau']:g})",
                      f"{s['rmst_difference']:.2f} {u}", f"{s['rmst_lower']:.2f} a {s['rmst_upper']:.2f}" if es else f"{s['rmst_lower']:.2f} to {s['rmst_upper']:.2f}"))
    dg = d.get("diagnostics") or {}
    if dg.get("ph_global_p") is not None:
        tiles.append(("Riesgos proporcionales (p)" if es else "Proportional hazards (p)", T.fmt_p(dg["ph_global_p"]), "Grambsch-Therneau"))
    v = d.get("validation", {})
    tiles.append(("Validación" if es else "Validation", f"{v.get('Critical', 0)} / {v.get('Warning', 0)} / {v.get('Information', 0)}",
                  "críticos / advertencias / información" if es else "critical / warnings / information"))
    return tiles


def build_report(res, lang: Optional[str] = None, figures: Optional[dict[str, bytes]] = None, economics=None) -> str:
    """HTML report; ``economics`` (a ``ttf.economics.uncertainty.CEAResult``) adds the cost-effectiveness chapter."""
    import base64

    cfg = res.config
    lang = lang or cfg.report.language or "es"
    L = LABELS[lang]
    es = lang == "es"
    core = res.core
    lt, lc = labels_of(cfg)
    cite = Citer()
    meth = methods(res, lang, cite)
    resu = results(res, lang) + results_extra(res, lang)
    interp = interpretation(res, lang)
    figs = figures if figures is not None else figure_set(res, lang)
    b64 = {k: base64.b64encode(v).decode("ascii") for k, v in figs.items()}
    adj = core.adjustment
    s = core.survival
    blocks = []

    def add(title, img=None, caption="", table=None, text=""):
        blocks.append({"title": title, "img": b64.get(img) if img else None, "caption": caption, "table": table, "text": text})

    add("Diagrama de flujo de participantes" if es else "Participant flow diagram", "flow",
        "Exclusiones secuenciales desde la fuente de datos hasta la muestra analítica." if es else
        "Sequential exclusions from the data source to the analytic sample.",
        _table(pd.DataFrame([{**f.to_dict(), "label": F.flow_label(f.label, lang)} for f in core.flow]), lang))
    data = adj.data if adj is not None else core.cohort.data
    a = data["ttf_treat"].to_numpy()
    w = adj.weights if (adj is not None and cfg.weighting.method != "none") else None
    add("Tabla 1. Características basales por estrategia" if es else "Table 1. Baseline characteristics by strategy",
        table=_table(T.table1(data, cfg, a, w, adj.balance if adj is not None else None, (lt, lc)), lang),
        text=(("Valores de la muestra emparejada (ponderados por los pesos del emparejamiento). SMD: diferencia de medias estandarizada."
               if es else "Values of the matched sample (weighted by the matching weights). SMD: standardized mean difference.")
              if cfg.weighting.method == "matching" else
              ("Valores ponderados en la pseudopoblación creada por los pesos. SMD: diferencia de medias estandarizada." if es else
               "Weighted values refer to the pseudo-population created by the weights. SMD: standardized mean difference.")))
    add("Datos faltantes por estrategia" if es else "Missing data by strategy",
        table=_table(T.missing_table(core.cohort.data, cfg, (lt, lc)), lang))
    cv = cfg.covariates
    if cv.covariates or cv.excluded:
        from ttf.i18n import reason_label

        rows = [{("Variable"): c.name, ("Rol" if es else "Role"): "Ajuste (propensity score)" if es else "Adjustment (propensity score)",
                 ("Justificación" if es else "Justification"): "", ("Nota" if es else "Note"): ""} for c in cv.covariates]
        rows += [{"Variable": e.name, ("Rol" if es else "Role"): "No utilizada en el ajuste" if es else "Not used in the adjustment",
                  ("Justificación" if es else "Justification"): reason_label(e.reason, lang), ("Nota" if es else "Note"): e.note}
                 for e in cv.excluded]
        tn, on = dag_names(cfg)
        add("Clasificación causal de las variables (DAG declarado)" if es else "Causal classification of variables (declared DAG)", "dag",
            (f"Tratamiento ({tn}) y desenlace ({on}) excluidos del propensity score. Verde: variables de ajuste; rojo: variables que no "
             "deben ajustarse (instrumentos, mediadores, colisionadores, variables posteriores al tratamiento); gris: otras variables no "
             "utilizadas." if es else
             f"Treatment ({tn}) and outcome ({on}) excluded from the propensity score. Green: adjustment variables; red: variables that "
             "should not be adjusted for (instruments, mediators, colliders, post-treatment variables); grey: other variables not used."),
            _table(pd.DataFrame(rows), lang),
            text=("El diagrama representa los supuestos causales declarados por el equipo investigador al clasificar cada variable; no se "
                  "estimó a partir de los datos y constituye un registro reproducible de las decisiones de ajuste." if es else
                  "The diagram represents the causal assumptions declared by the investigators when classifying each variable; it was not "
                  "estimated from the data and serves as a reproducible record of the adjustment decisions."))
    if adj is not None and adj.ps_model is not None:
        pm = adj.ps_model
        add("Modelo del propensity score" if es else "Propensity score model",
            table=_table(T.ps_model_table(pm), lang),
            text=(f"Regresión logística; n = {pm.n}; {pm.n_parameters} parámetros; estadístico C = {pm.c_statistic:.3f}. Los valores p se "
                  "muestran solo con fines descriptivos y no se utilizaron para seleccionar covariables. Un estadístico C elevado indica "
                  "separación entre grupos, no un mejor control de la confusión." if es else
                  f"Logistic regression; n = {pm.n}; {pm.n_parameters} parameters; C statistic = {pm.c_statistic:.3f}. P values are shown "
                  "for description only and were not used to select covariates. A high C statistic indicates separation between groups, "
                  "not better confounding control."))
        add("Distribución del propensity score" if es else "Propensity score distribution", "ps",
            (("Histogramas especulares por estrategia; la línea negra muestra la muestra emparejada." if es else
              "Mirrored histograms by strategy; the black line shows the matched sample.") if cfg.weighting.method == "matching" else
             ("Histogramas especulares por estrategia; la línea negra muestra la pseudopoblación ponderada." if es else
              "Mirrored histograms by strategy; the black line shows the weighted pseudo-population.")),
            _table(adj.ps_summary.round(4), lang))
        add("Solapamiento del propensity score" if es else "Propensity score overlap", "ps_overlap",
            ("Densidades kernel del propensity score por estrategia antes y después del ajuste. Un solapamiento amplio es compatible con "
             "el supuesto de positividad; zonas sin solapamiento indican participantes sin comparadores similares." if es else
             "Kernel densities of the propensity score by strategy before and after adjustment. Wide overlap is compatible with the "
             "positivity assumption; regions without overlap indicate participants without similar comparators."))
        if adj.matching is not None:
            mt = adj.matching
            rows = [(("Tratados emparejados" if es else "Matched treated"), f"{mt.n_treated_matched} / {mt.n_treated}"),
                    (("Comparadores emparejados (distintos)" if es else "Matched comparators (distinct)"), f"{mt.n_comparator_matched} / {mt.n_comparator}"),
                    (("Razón" if es else "Ratio"), f"1:{mt.ratio}"),
                    (("Caliper (logit del PS)" if es else "Caliper (logit PS)"),
                     ("ninguno" if es else "none") if mt.caliper_width is None else
                     f"{cfg.weighting.matching_caliper:g} × {mt.sd_logit:.3f} = {mt.caliper_width:.4f}"),
                    (("Reemplazo" if es else "Replacement"), ("sí" if es else "yes") if mt.replace else "no"),
                    (("Orden" if es else "Order"), {"largest": "PS decreciente" if es else "descending PS",
                                                    "smallest": "PS creciente" if es else "ascending PS",
                                                    "data": "orden de los datos" if es else "data order"}[mt.order])]
            add("Emparejamiento por propensity score" if es else "Propensity score matching",
                table=_table(pd.DataFrame(rows, columns=["Característica" if es else "Characteristic", "Valor" if es else "Value"]), lang),
                text=("Vecino más cercano voraz sobre el logit del propensity score. Los participantes no emparejados permanecen en la "
                      "descripción previa al ajuste y en el análisis sin ajustar, con peso 0 en el análisis emparejado." if es else
                      "Greedy nearest-neighbour matching on the logit of the propensity score. Unmatched participants remain in the "
                      "pre-adjustment description and in the crude analysis, with weight 0 in the matched analysis."))
        pos = adj.positivity
        add("Diagnóstico de positividad y pesos" if es else "Positivity and weight diagnostics", "weights",
            "Distribución de los pesos por estrategia (línea vertical: mediana)." if es else "Distribution of weights by strategy (vertical line: median).",
            _table(adj.weights_summary.round(4), lang),
            text=(f"Soporte común [{pos['common_support_lower']:.3f}, {pos['common_support_upper']:.3f}]; fuera del soporte: "
                  f"{pos['n_outside_common_support']}; PS < 0.01: {pos['n_ps_below_0.01']}; PS > 0.99: {pos['n_ps_above_0.99']}; "
                  f"truncamiento: {cfg.weighting.truncation.replace('none', 'ninguno')}; trimming: {cfg.weighting.ps_trimming.replace('none', 'ninguno')}." if es else
                  f"Common support [{pos['common_support_lower']:.3f}, {pos['common_support_upper']:.3f}]; outside support: "
                  f"{pos['n_outside_common_support']}; PS < 0.01: {pos['n_ps_below_0.01']}; PS > 0.99: {pos['n_ps_above_0.99']}; "
                  f"truncation: {cfg.weighting.truncation}; trimming: {cfg.weighting.ps_trimming}."))
        if not adj.balance.empty:
            add("Balance de covariables" if es else "Covariate balance", "love",
                (f"Love plot: SMD sin ajustar (círculos vacíos) y ponderadas (círculos llenos); líneas de referencia en ±{cfg.thresholds.smd_threshold:g}." if es else
                 f"Love plot: unadjusted (open circles) and weighted (filled circles) SMD; reference lines at ±{cfg.thresholds.smd_threshold:g}."),
                _table(T.balance_display(adj.balance), lang),
                text=("El balance estadístico no demuestra que el conjunto de ajuste sea causalmente correcto: indica que las covariables "
                      "seleccionadas tienen distribuciones más comparables entre estrategias, pero no valida la especificación causal." if es else
                      "Statistical balance does not show that the adjustment set is causally correct: it indicates that the selected "
                      "covariates have more comparable distributions between strategies, but it does not validate the causal specification."))
    if s is not None:
        add("Mecanismos de fin de seguimiento" if es else "End of follow-up mechanisms",
            table=_table(censoring_table(data["ttf_time"], data["ttf_event"], data["ttf_end_reason"], data["ttf_treat"], (lt, lc)), lang))
        add("Curvas de Kaplan-Meier sin ponderar" if es else "Unweighted Kaplan-Meier curves", "km",
            "Bandas: IC 95%. Marcas verticales: censuras. Tabla inferior: número en riesgo." if es else
            "Bands: 95% CI. Tick marks: censored observations. Lower table: number at risk.")
        if s.km_weighted:
            if cfg.weighting.method == "matching":
                add("Curvas de Kaplan-Meier en la muestra emparejada" if es else "Kaplan-Meier curves in the matched sample", "km_weighted",
                    "Curvas ponderadas por los pesos del emparejamiento; IC 95% con varianza robusta. El número en riesgo corresponde a los "
                    "participantes distintos de la muestra emparejada." if es else
                    "Curves weighted by the matching weights; 95% CI with robust variance. The number at risk refers to the distinct "
                    "participants of the matched sample.")
            else:
                add("Curvas de Kaplan-Meier ponderadas" if es else "Weighted Kaplan-Meier curves", "km_weighted",
                    "Curvas en la pseudopoblación ponderada; IC 95% con varianza robusta. El número en riesgo mostrado es el observado (sin ponderar)." if es else
                    "Curves in the weighted pseudo-population; 95% CI with robust variance. The number at risk shown is observed (unweighted).")
        if "km_subgroup" in b64:
            v = cfg.survival.km_subgroup_variable
            add(f"Curvas de Kaplan-Meier por subgrupos de {v}" if es else f"Kaplan-Meier curves by subgroups of {v}", "km_subgroup",
                ("Análisis descriptivo. Las curvas ajustadas usan los pesos del análisis principal; el propensity score no se reestimó "
                 "dentro de cada subgrupo, por lo que el balance dentro de los subgrupos no está garantizado." if es else
                 "Descriptive analysis. Adjusted curves use the weights of the primary analysis; the propensity score was not re-estimated "
                 "within each subgroup, so balance within subgroups is not guaranteed.")
                if cfg.weighting.method != "none" else ("Análisis descriptivo sin ajuste." if es else "Descriptive, unadjusted analysis."))
        add("Probabilidades de supervivencia" if es else "Survival probabilities", table=_table(T.survival_display(s.survival_at), lang))
        ev = s.events.copy()
        add("Eventos, tasas y medianas" if es else "Events, rates and medians", table=_table(ev.round(3), lang))
        if s.cox is not None:
            ct = pd.concat([s.cox.summary().assign(model="weighted" if s.weighted else "unweighted"),
                            s.cox_unweighted.summary().assign(model="unweighted")]).drop_duplicates()
            add("Modelo de Cox" if es else "Cox model", table=_table(ct.round(4), lang),
                text=(f"N = {s.cox.n}; eventos = {s.cox.n_events}; empates: {s.cox.ties}; se_robust: varianza sándwich." if es else
                      f"N = {s.cox.n}; events = {s.cox.n_events}; ties: {s.cox.ties}; se_robust: sandwich variance."))
        if s.ph is not None:
            add("Supuesto de riesgos proporcionales" if es else "Proportional hazards assumption", "schoenfeld",
                ("Residuos de Schoenfeld escalados frente al tiempo con suavizado lowess; una línea aproximadamente horizontal es compatible con riesgos proporcionales." if es else
                 "Scaled Schoenfeld residuals against time with a lowess smoother; an approximately horizontal line is compatible with proportional hazards."),
                _table(s.ph.table.round(4), lang),
                text=(("Los pesos se tratan como fijos; con pesos de probabilidad inversa la prueba es aproximada." if es else s.ph.note)
                      if s.ph.note else ""))
            add("Gráfico log(−log)" if es else "Log(−log) plot", "loglog",
                "Curvas aproximadamente paralelas son compatibles con riesgos proporcionales." if es else
                "Approximately parallel curves are compatible with proportional hazards.")
        if s.rmst:
            rt = pd.DataFrame([r.to_dict() for r in s.rmst]).round(3)
            add("Tiempo medio restringido de supervivencia (RMST)" if es else "Restricted mean survival time (RMST)", table=_table(rt, lang))
    if core.point is not None:
        add("Estimaciones del efecto" if es else "Effect estimates",
            table=_table(pd.DataFrame([core.point.weighted.to_dict(), core.point.unweighted.to_dict()], index=["weighted", "unweighted"]).reset_index().round(4), lang))
    if res.bootstrap is not None:
        add("Bootstrap" if es else "Bootstrap", table=_table(res.bootstrap.summary.round(4), lang),
            text=(f"{res.bootstrap.n_successful} réplicas válidas de {res.bootstrap.n_requested}; semilla {res.bootstrap.seed}." if es else
                  f"{res.bootstrap.n_successful} valid replicates of {res.bootstrap.n_requested}; seed {res.bootstrap.seed}."))
    if res.sensitivity is not None:
        add("Análisis de sensibilidad" if es else "Sensitivity analyses", "forest",
            ("Hazard ratios con IC 95%; el primer análisis (azul) es el principal. Ningún análisis se selecciona como preferente." if es else
             "Hazard ratios with 95% CI; the first analysis (blue) is the primary one. No analysis is selected as preferred."),
            _table(T.sensitivity_display(res.sensitivity, UNITS[lang][cfg.outcome.time_unit]), lang))
    cc = getattr(res, "center_curves", None)
    if cc is not None:
        add("Curvas de Kaplan-Meier por centro" if es else "Kaplan-Meier curves by center", "center_km",
            ("Curvas por centro y estrategia, ponderadas con los pesos del modelo principal de propensity score." if es else
             "Curves by center and strategy, weighted with the weights of the primary propensity score model."))
        add("Hazard acumulado de Nelson-Aalen por centro" if es else "Nelson-Aalen cumulative hazard by center", "center_na",
            ("Pendientes paralelas indican un hazard ratio constante; los saltos finales reflejan pocos participantes en riesgo." if es else
             "Parallel slopes indicate a constant hazard ratio; final jumps reflect few participants at risk."))
    ce = getattr(res, "center_effects", None)
    if ce is not None:
        tab = ce.table[["center", "n", "n_treated", "n_comparator", "events_treated", "events_comparator", "HR", "lower", "upper",
                        "p_value", "note"]].copy()
        add("Hazard ratio por centro (exploratorio)" if es else "Hazard ratio by center (exploratory)", "center_forest",
            ("Tamaño del cuadrado proporcional a la precisión. Los rombos muestran el HR combinado por varianza inversa y el HR del "
             "modelo estratificado por centro." if es else
             "Square size proportional to precision. Diamonds show the inverse-variance pooled HR and the HR of the model stratified "
             "by center."),
            _table(tab.round(3), lang))
    mv = getattr(res, "multiverse", None)
    if mv is not None:
        from ttf.multiverse import localize
        summ = pd.DataFrame([{"statistic": k, "value": v} for k, v in mv.summary.items()])
        add("Multiverso de ensayos objetivo: curva de especificación" if es else "Multiverse of target trials: specification curve",
            "spec_curve",
            ("Panel superior: hazard ratio e IC 95% de cada especificación, ordenados de menor a mayor; el círculo naranja marca el "
             "análisis principal y el símbolo indica el estimando. Panel inferior: decisiones de cada especificación (negro: opción del "
             "análisis principal)." if es else
             "Top: hazard ratio and 95% CI of each specification, ranked; the orange circle marks the primary analysis and the symbol "
             "indicates the estimand. Bottom: choices of each specification (black: option of the primary analysis)."),
            _table(summ.round(4), lang), text=_multiverse_notes(mv, lang))
        if len(mv.influence):
            infl = mv.influence.copy()
            for col in ("decision", "option", "reference"):
                infl[col] = infl[col].map(lambda v: localize(v, lang))
            add("Influencia de cada decisión (descriptiva)" if es else "Influence of each decision (descriptive)",
                "decision_influence",
                ("Puntos a la izquierda de 1: la opción reduce en promedio el hazard ratio respecto de la opción del análisis "
                 "principal; a la derecha: lo aumenta." if es else
                 "Points left of 1: the option lowers the hazard ratio on average relative to the option of the primary "
                 "analysis; right of 1: it raises it."),
                table=_table(infl.round(3), lang),
                text=("Cambio promedio del log hazard ratio respecto de la opción del análisis principal, estimado con un modelo lineal "
                      "sobre todas las especificaciones; ratio_of_HR es su exponencial. Es una descripción, no una inferencia." if es else
                      "Average change in the log hazard ratio relative to the option of the primary analysis, from a linear model over "
                      "all specifications; ratio_of_HR is its exponential. It is a description, not an inference."))
    if res.centers is not None:
        add("Descripción por centro" if es else "Description by center", table=_table(res.centers.round(2), lang))
    env = Environment(autoescape=True)
    from markupsafe import Markup
    cea_html = ""
    if economics is not None and not economics.blocked:
        from ttf.economics.report import blocks_to_html, cea_blocks, cea_figures

        eb64 = {k: base64.b64encode(v).decode("ascii") for k, v in cea_figures(economics, lang).items()}
        cea_html = Markup(blocks_to_html(cea_blocks(economics, lang, cite, eb64)))
    tmpl = env.from_string(TEMPLATE)
    blocks = [{**b, "table": Markup(b["table"]) if b["table"] else None} for b in blocks]
    title = cfg.report.title or cfg.title or ("Emulación de un ensayo objetivo" if es else "Target trial emulation")
    return tmpl.render(
        lang=lang, title=title, css=Markup(CSS), icon=Markup(branding.svg(64)), meta=res.metadata, config=cfg, L=L,
        tiles=_tiles(res, lang), checklist_html=Markup(_localize_status(_table(_checklist_frame(res, lang), lang), lang)),
        protocol_html=Markup(_table(T.protocol_table(cfg, lang), lang)), methods=meth, results=resu, blocks=blocks,
        interp=interp, cea_html=cea_html, target_html=Markup(_table(checklist(res, lang), lang)), refs=cite.bibliography(),
        issues_html=Markup(_localize_status(_table(_issues_frame(res.validation.issues + res.sensitivity_issues, lang), lang), lang)),
        log_html=Markup(_table(_log_frame(res, lang), lang)),
        software=json.dumps(res.metadata, indent=2, ensure_ascii=False), config_json=cfg.to_json(),
    )
