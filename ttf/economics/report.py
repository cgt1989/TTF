"""Automated report of the cost-effectiveness analysis (standalone HTML and chapter of the main report).

The report follows the structure requested for version 1.0.1 (objective to limitations) and closes with the
CHEERS 2022 checklist (Husereau et al., 2022), the traceability of every result, the analysis specification and
the references. It describes results; it never states which strategy should be adopted.
"""

from __future__ import annotations

import base64
import dataclasses
import html
import json

import numpy as np
import pandas as pd

from ttf import branding
from ttf.economics import analysis as AN
from ttf.economics import figures as EFG
from ttf.economics.config import PERSPECTIVE_CATEGORIES
from ttf.economics.extrapolation import MODEL_LABELS
from ttf.economics.labels import (
    CATEGORY,
    DISTRIBUTION,
    DOMINANCE,
    HORIZON,
    MEASURE,
    MODE,
    PERSPECTIVE,
    effect_unit,
    lab,
)
from ttf.reporting.references import Citer
from ttf.version import VERSION_LABEL

UNIT_NAMES = {"en": {"days": "days", "weeks": "weeks", "months": "months", "years": "years"},
              "es": {"days": "días", "weeks": "semanas", "months": "meses", "years": "años"}}


def _es(lang):
    return lang == "es"


def _t(lang, es, en):
    return es if lang == "es" else en


def currency_label(res) -> str:
    s = res.inputs.eco.analysis_settings
    return s.currency_code


def units(res, lang) -> tuple[str, str]:
    e = res.inputs.eco.effectiveness
    return effect_unit(res.base.measure, res.inputs.unit, lang, e.custom_label, e.custom_higher_is_better,
                       res.base.effect_horizon if res.base.measure == "rmst" else None)


def money(x, res=None, digits=0) -> str:
    return EFG.fmt_money(x, currency_label(res) if res is not None else "", digits)


def money_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Monetary columns as text without decimals (narrow-space thousands separator)."""
    d = df.copy()
    for c in cols:
        if c in d:
            d[c] = d[c].map(lambda v: "" if (v is None or (isinstance(v, float) and not np.isfinite(v))) else EFG.fmt_money(float(v)))
    return d


def num(x, digits=3) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:,.{digits}f}".replace(",", " ")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def cea_figure_keys(res) -> list[str]:
    """Names of the figures that ``cea_figures`` produces for this result."""
    if res is None or res.blocked:
        return []
    keys = ["cea_costs", "cea_plane"] + (["cea_ceac"] if res.ceac is not None else []) + (["cea_tornado"] if len(res.one_way) else [])
    keys += ["cea_twoway"] if res.two_way is not None else []
    keys += [f"cea_extrapolation_{ep}" for ep in ("os", "pfs") if (ep, 1) in res.fits]
    return keys


def cea_figures(res, lang: str = "en", fmt: str = "png", dpi: int = 160) -> dict:
    from ttf.economics.effectiveness import km_curve
    from ttf.reporting.figures import to_bytes

    out = {}
    if res.blocked:
        return out
    b, inp = res.base, res.inputs
    cur = currency_label(res)
    unit_e, per = units(res, lang)
    s = inp.eco.analysis_settings
    out["cea_costs"] = to_bytes(EFG.cost_breakdown(AN.category_table(b, lang), inp.labels, cur, lang), fmt, dpi)
    out["cea_plane"] = to_bytes(EFG.ce_plane(b.d_effect, b.d_cost, res.psa, res.sampling.cov if res.sampling else None,
                                             s.wtp_thresholds, cur, unit_e, lang), fmt, dpi)
    if res.ceac is not None:
        out["cea_ceac"] = to_bytes(EFG.ceac_plot(res.ceac, inp.labels, s.wtp_thresholds, cur, per, lang), fmt, dpi)
    if len(res.one_way):
        outcome = "icer" if res.one_way[["icer_low", "icer_high"]].notna().all().all() and np.isfinite(b.icer) else "inmb"
        base_v = b.icer if outcome == "icer" else ((b.d_effect * s.wtp_thresholds[0] - b.d_cost) if s.wtp_thresholds else np.nan)
        if np.isfinite(base_v):
            out["cea_tornado"] = to_bytes(EFG.tornado(res.one_way, base_v, outcome, cur, lang), fmt, dpi)
    if res.two_way is not None:
        out["cea_twoway"] = to_bytes(EFG.two_way_plot(res.two_way, cur, lang), fmt, dpi)
    if res.fits:
        ml = {m: v[1 if lang == "es" else 0] for m, v in MODEL_LABELS.items()}
        for ep in ("os", "pfs"):
            if (ep, 1) not in res.fits:
                continue
            km = {a: km_curve(*inp.endpoint_data(ep, a), inp.arms[a].w) for a in (1, 0)}
            fu = {a: inp.max_followup(ep, a) for a in (1, 0)}
            hz = max(b.horizon, max(fu.values()))
            tu = UNIT_NAMES.get(lang, UNIT_NAMES["en"]).get(inp.unit, inp.unit)
            fig = EFG.extrapolation_plot(None, km, {a: res.fits[(ep, a)] for a in (1, 0)}, b.model, hz, fu, inp.labels, tu, lang, ml)
            out[f"cea_extrapolation_{ep}"] = to_bytes(fig, fmt, dpi)
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def parameter_table(res, lang: str) -> pd.DataFrame:
    rows = []
    for p in res.inputs.eco.cost_parameters:
        src = "; ".join(x for x in (p.source, p.publication, p.author, str(p.year or ""), p.doi, p.url, p.country) if x)
        rows.append({_t(lang, "Parámetro", "Parameter"): p.name, _t(lang, "Valor", "Value"): p.value,
                     _t(lang, "Unidad", "Unit"): p.unit, _t(lang, "Moneda", "Currency"): p.currency,
                     _t(lang, "Año de precios", "Price year"): p.price_year or "",
                     _t(lang, "Distribución (PSA)", "Distribution (PSA)"): lab(DISTRIBUTION, p.distribution or "fixed", lang) if p.se else
                     _t(lang, "Fijo", "Fixed"),
                     _t(lang, "EE", "SE"): p.se, _t(lang, "Fuente", "Source"): src,
                     _t(lang, "Sintético", "Synthetic"): _t(lang, "sí", "yes") if p.synthetic else "no"})
    return money_cols(pd.DataFrame(rows), [_t(lang, "Valor", "Value"), _t(lang, "EE", "SE")])


def resource_table(res, lang: str) -> pd.DataFrame:
    inp = res.inputs
    rows = []
    for it in inp.eco.cost_items:
        if it.mode not in ("patient_value", "unit_x_quantity") or not it.variable:
            continue
        r = {_t(lang, "Recurso", "Resource"): it.name, _t(lang, "Variable", "Variable"): it.variable}
        for arm in (1, 0):
            A = inp.arms[arm]
            x = A.values.get(it.variable)
            applies = it.arm == "both" or (it.arm == "treated") == (arm == 1)
            r[A.label] = float(np.sum(A.w * x) / np.sum(A.w)) if (x is not None and applies and not np.isnan(x).any()) else np.nan
        r[_t(lang, "Tipo", "Type")] = _t(lang, "costo por paciente", "cost per patient") if it.mode == "patient_value" else \
            _t(lang, "cantidad por paciente", "quantity per patient")
        rows.append(r)
    return pd.DataFrame(rows)


def incremental_table(res, lang: str) -> pd.DataFrame:
    b = res.base
    unit_e, _ = units(res, lang)
    cur = currency_label(res)
    rows = [{_t(lang, "Estrategia", "Strategy"): b.arms[a].label, f"{_t(lang, 'Costo', 'Cost')} ({cur})": b.arms[a].cost,
             f"{_t(lang, 'Efectividad', 'Effectiveness')} ({unit_e})": b.arms[a].effect} for a in (1, 0)]
    rows.append({_t(lang, "Estrategia", "Strategy"): _t(lang, "Incremental", "Incremental"), f"{_t(lang, 'Costo', 'Cost')} ({cur})": b.d_cost,
                 f"{_t(lang, 'Efectividad', 'Effectiveness')} ({unit_e})": b.d_effect})
    return money_cols(pd.DataFrame(rows), [f"{_t(lang, 'Costo', 'Cost')} ({cur})"])


def nmb_table(res, lang: str) -> pd.DataFrame:
    b = res.base
    ci = {r["wtp"]: r for r in (res.sampling.inmb_ci if res.sampling else [])}
    rows = []
    for r in b.nmb:
        c = ci.get(r["wtp"], {})
        rows.append({"WTP" if lang != "es" else "DAP": EFG.fmt_money(r["wtp"], currency_label(res)),
                     f"NMB {b.arms[1].label}": r["nmb_treated"], f"NMB {b.arms[0].label}": r["nmb_comparator"],
                     "INMB" if lang != "es" else "BMNI": r["inmb"],
                     _t(lang, "IC 95% (muestral)", "95% CI (sampling)"): f"{num(c.get('lower'), 0)} a {num(c.get('upper'), 0)}" if lang == "es"
                     else f"{num(c.get('lower'), 0)} to {num(c.get('upper'), 0)}"})
    df = pd.DataFrame(rows)
    return money_cols(df, [c for c in df.columns if c.startswith("NMB") or c in ("INMB", "BMNI")])


def psa_summary(res, lang: str) -> pd.DataFrame:
    p = res.psa
    if p is None:
        return pd.DataFrame()
    dE, dC = p["incremental_effect"], p["incremental_cost"]
    quad = {"NE": ((dE > 0) & (dC > 0)).mean(), "SE": ((dE > 0) & (dC <= 0)).mean(), "NW": ((dE <= 0) & (dC > 0)).mean(),
            "SW": ((dE <= 0) & (dC <= 0)).mean()}
    rows = [{_t(lang, "Resultado", "Result"): _t(lang, "Costo incremental", "Incremental cost"), _t(lang, "Media", "Mean"): dC.mean(),
             "P2.5": dC.quantile(.025), "P97.5": dC.quantile(.975)},
            {_t(lang, "Resultado", "Result"): _t(lang, "Efectividad incremental", "Incremental effectiveness"),
             _t(lang, "Media", "Mean"): dE.mean(), "P2.5": dE.quantile(.025), "P97.5": dE.quantile(.975)}]
    for k, v in quad.items():
        from ttf.economics.labels import QUADRANT
        rows.append({_t(lang, "Resultado", "Result"): _t(lang, "Proporción: ", "Proportion: ") + lab(QUADRANT, k, lang),
                     _t(lang, "Media", "Mean"): v, "P2.5": np.nan, "P97.5": np.nan})
    for j, lam in enumerate(res.inputs.eco.analysis_settings.wtp_thresholds):
        col = "inmb" if j == 0 else f"inmb_{j + 1}"
        rows.append({_t(lang, "Resultado", "Result"): _t(lang, f"P(BMNI > 0) con DAP {money(lam, res)}", f"P(INMB > 0) at WTP {money(lam, res)}"),
                     _t(lang, "Media", "Mean"): float((p[col] > 0).mean()), "P2.5": np.nan, "P97.5": np.nan})
    df = pd.DataFrame(rows)
    fmt = [EFG.fmt_money] + [lambda v: num(v, 3)] * (len(df) - 1)
    for c in df.columns[1:]:
        df[c] = [("" if (v is None or not np.isfinite(v)) else f(v)) for f, v in zip(fmt, df[c])]
    return df


def one_way_display(res, lang: str) -> pd.DataFrame:
    d = res.one_way
    if not len(d):
        return d
    return pd.DataFrame({_t(lang, "Parámetro", "Parameter"): d["parameter"], _t(lang, "Valor bajo", "Low value"): d["low"],
                         _t(lang, "Valor alto", "High value"): d["high"], _t(lang, "ICER (bajo)", "ICER (low)"): d["icer_low"],
                         _t(lang, "ICER (alto)", "ICER (high)"): d["icer_high"],
                         _t(lang, "BMNI (bajo)", "INMB (low)"): d["inmb_low"], _t(lang, "BMNI (alto)", "INMB (high)"): d["inmb_high"]}).pipe(
        money_cols, [_t(lang, "ICER (bajo)", "ICER (low)"), _t(lang, "ICER (alto)", "ICER (high)"), _t(lang, "BMNI (bajo)", "INMB (low)"),
                     _t(lang, "BMNI (alto)", "INMB (high)")])


def scenario_display(res, lang: str) -> pd.DataFrame:
    d = res.scenarios
    if not len(d):
        return d
    return pd.DataFrame({_t(lang, "Escenario", "Scenario"): d["scenario"], _t(lang, "Descripción", "Description"): d["description"],
                         _t(lang, "Horizonte (años)", "Horizon (years)"): d["horizon_years"],
                         _t(lang, "Modelo", "Model"): d["model"], _t(lang, "Costo I", "Cost I"): d["cost_treated"],
                         _t(lang, "Costo C", "Cost C"): d["cost_comparator"], _t(lang, "Efect. I", "Effect I"): d["effect_treated"],
                         _t(lang, "Efect. C", "Effect C"): d["effect_comparator"], "ΔC": d["incremental_cost"],
                         "ΔE": d["incremental_effect"], "ICER": d["icer"], _t(lang, "Problemas", "Problems"): d["problems"]}).pipe(
        money_cols, [_t(lang, "Costo I", "Cost I"), _t(lang, "Costo C", "Cost C"), "ΔC", "ICER"])


def fit_display(res, lang: str) -> pd.DataFrame:
    rows = []
    for (ep, arm), fits in res.fits.items():
        for m, f in fits.items():
            rows.append({_t(lang, "Desenlace", "Endpoint"): {"os": _t(lang, "SG", "OS"), "pfs": _t(lang, "SLP", "PFS")}[ep],
                         _t(lang, "Estrategia", "Strategy"): res.inputs.arms[arm].label,
                         _t(lang, "Modelo", "Model"): MODEL_LABELS[m][1 if lang == "es" else 0] + (" ✓" if m == res.base.model else ""),
                         "k": f.k, "log-L": f.loglik, "AIC": f.aic, "BIC": f.bic})
    return pd.DataFrame(rows)


def cheers_checklist(res, lang: str) -> pd.DataFrame:
    """CHEERS 2022 (28 items): what the automated report covers and what the manuscript must add."""
    es = _es(lang)
    C, P, N, NA = (("Cumple", "Cumple parcialmente", "No cumple", "No aplica") if es else
                   ("Met", "Partially met", "Not met", "Not applicable"))
    s = res.inputs.eco.analysis_settings
    items = [
        (1, "Title", "Título", N, "Identify the study as an economic evaluation and name the interventions compared.",
         "Identificar el estudio como evaluación económica de costo-efectividad y nombrar las intervenciones comparadas."),
        (2, "Abstract", "Resumen", N, "Write a structured abstract with context, methods, key results and uncertainty analyses.",
         "Redactar un resumen estructurado con contexto, métodos, resultados principales y análisis de incertidumbre."),
        (3, "Background and objectives", "Antecedentes y objetivos", P if s.objective else N,
         "Add the context, the decision problem and its relevance.", "Añadir el contexto, el problema de decisión y su relevancia."),
        (4, "Health economic analysis plan", "Plan de análisis económico", P,
         "The exported JSON specification documents the analysis; state whether a plan was prepared in advance and where it is available.",
         "La especificación JSON exportada documenta el análisis; indicar si existió un plan previo y dónde está disponible."),
        (5, "Study population", "Población del estudio", C, "", ""),
        (6, "Setting and location", "Contexto y lugar", P, "Describe the setting and location relevant to the decision.",
         "Describir el contexto y lugar pertinentes para la decisión."),
        (7, "Comparators", "Comparadores", C, "", ""),
        (8, "Perspective", "Perspectiva", C, "Justify the perspective chosen.", "Justificar la perspectiva elegida."),
        (9, "Time horizon", "Horizonte temporal", C, "Justify why the horizon is appropriate.", "Justificar por qué el horizonte es adecuado."),
        (10, "Discount rate", "Tasa de descuento", C, "Justify the rates chosen.", "Justificar las tasas elegidas."),
        (11, "Selection of outcomes", "Selección de desenlaces", C, "Justify the effectiveness measure.", "Justificar la medida de efectividad."),
        (12, "Measurement of outcomes", "Medición de desenlaces", C, "", ""),
        (13, "Valuation of outcomes", "Valoración de desenlaces", NA,
         "Clinical outcomes were not valued (no utilities); state this explicitly.",
         "Los desenlaces clínicos no se valoraron (sin utilidades); declararlo explícitamente."),
        (14, "Measurement and valuation of resources and costs", "Medición y valoración de recursos y costos", C, "", ""),
        (15, "Currency, price date and conversion", "Moneda, fecha de precios y conversión", C, "", ""),
        (16, "Rationale and description of model", "Justificación y descripción del modelo", P,
         "No decision model was used: the analysis uses patient-level data of the emulated trial, with parametric extrapolation when "
         "selected; justify this approach.",
         "No se usó un modelo de decisión: el análisis usa datos individuales del ensayo emulado, con extrapolación paramétrica cuando "
         "se seleccionó; justificar este enfoque."),
        (17, "Analytics and assumptions", "Análisis y supuestos", C, "", ""),
        (18, "Characterising heterogeneity", "Caracterización de la heterogeneidad", N,
         "Consider subgroup analyses or explain why heterogeneity was not explored.",
         "Considerar análisis por subgrupos o explicar por qué no se exploró la heterogeneidad."),
        (19, "Characterising distributional effects", "Caracterización de efectos distributivos", N,
         "Report distributional effects or state that they were not assessed.",
         "Informar efectos distributivos o declarar que no se evaluaron."),
        (20, "Characterising uncertainty", "Caracterización de la incertidumbre", C if res.psa is not None else P,
         "" if res.psa is not None else "Add a probabilistic sensitivity analysis.", "" if res.psa is not None else
         "Añadir un análisis de sensibilidad probabilístico."),
        (21, "Approach to engagement with patients and others", "Participación de pacientes y otros actores", N,
         "Describe any engagement or state that there was none.", "Describir la participación o declarar que no la hubo."),
        (22, "Study parameters", "Parámetros del estudio", C, "", ""),
        (23, "Summary of main results", "Resumen de los resultados principales", C, "", ""),
        (24, "Effect of uncertainty", "Efecto de la incertidumbre", C if res.psa is not None else P, "", ""),
        (25, "Effect of engagement with patients and others", "Efecto de la participación de pacientes y otros", N,
         "Report the effect of engagement, if any.", "Informar el efecto de la participación, si la hubo."),
        (26, "Study findings, limitations, generalisability and current knowledge",
         "Hallazgos, limitaciones, generalización y conocimiento actual", P,
         "Discuss the findings in the context of the literature and the decision problem.",
         "Discutir los hallazgos en el contexto de la literatura y del problema de decisión."),
        (27, "Source of funding", "Fuente de financiamiento", N, "Report the funding.", "Informar el financiamiento."),
        (28, "Conflicts of interest", "Conflictos de interés", N, "Report conflicts of interest.", "Informar los conflictos de interés."),
    ]
    return pd.DataFrame([{_t(lang, "Ítem", "Item"): i, _t(lang, "Tema", "Topic"): (tes if es else ten),
                          _t(lang, "Estado en este informe", "Status in this report"): st,
                          _t(lang, "Acción recomendada en el manuscrito", "Action recommended in the manuscript"): (aes if es else aen)}
                         for i, ten, tes, st, aen, aes in items])


def trace_html(node: dict, lang: str) -> str:
    """Nested list: result, formula, inputs, source and assumptions."""
    def fmt(v):
        if isinstance(v, dict):
            return "; ".join(f"{k}: {fmt(x)}" for k, x in v.items())
        if isinstance(v, (float, int)) and not isinstance(v, bool):
            return num(float(v), 0 if (abs(v) >= 100 or v == 0) else 3)
        return html.escape(str(v)) if v is not None else "NA"

    parts = [f"<b>{html.escape(str(node.get('label', '')))}</b>"]
    if node.get("value") is not None:
        parts.append(f" = {fmt(node['value'])}")
    if node.get("unit"):
        parts.append(f" <span class='meta'>({html.escape(str(node['unit']))})</span>")
    extra = []
    if node.get("formula"):
        extra.append(f"<li>{_t(lang, 'Fórmula', 'Formula')}: <code>{html.escape(node['formula'])}</code></li>")
    if node.get("source"):
        extra.append(f"<li>{_t(lang, 'Fuente de datos', 'Data source')}: {html.escape(str(node['source']))}</li>")
    if node.get("assumptions"):
        extra.append(f"<li>{_t(lang, 'Supuestos', 'Assumptions')}: {html.escape(str(node['assumptions']))}</li>")
    kids = "".join(f"<li>{trace_html(k, lang)}</li>" for k in node.get("inputs", []))
    if kids:
        extra.append(f"<li>{_t(lang, 'Insumos', 'Inputs')}:<ul>{kids}</ul></li>")
    return "".join(parts) + (f"<ul>{''.join(extra)}</ul>" if extra else "")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def cea_blocks(res, lang: str, cite: Citer, b64: dict) -> list[dict]:
    """The 20 sections of the cost-effectiveness report as blocks (title, paragraphs, figure, table)."""
    from ttf.reporting.report import _table

    es = _es(lang)
    inp, b = res.inputs, res.base
    eco, s = inp.eco, inp.eco.analysis_settings
    cfg = inp.config
    lt, lc = inp.labels
    cur = currency_label(res)
    unit_e, per = units(res, lang)
    tu = UNIT_NAMES["es" if es else "en"].get(inp.unit, inp.unit)
    blocks: list[dict] = []

    def add(title, paras=(), img=None, caption="", table=None):
        blocks.append({"title": title, "paras": [p for p in paras if p], "img": b64.get(img) if img else None, "caption": caption,
                       "table": table})

    obj = (s.objective.rstrip(". ") + ".") if s.objective else _t(lang, f"Estimar el costo incremental {per} de {lt} frente a {lc}, a partir de una emulación de ensayo objetivo.",
                            f"To estimate the incremental cost {per} of {lt} compared with {lc}, based on a target trial emulation.")
    add(_t(lang, "1. Objetivo", "1. Objective"), [obj + " " + _t(
        lang, f"El análisis es un análisis de costo-efectividad basado en datos individuales del ensayo emulado "
              f"{cite('ramsey2015', 'kreif2013')}, con efectividad expresada mediante un desenlace clínico observable; no se utilizaron "
              "años de vida ajustados por calidad ni utilidades.",
        f"The analysis is a cost-effectiveness analysis based on patient-level data of the emulated trial {cite('ramsey2015', 'kreif2013')}, "
        "with effectiveness expressed as an observable clinical outcome; quality-adjusted life years and utilities were not used.")])
    tte = inp.inherited
    from ttf.reporting.text import METHOD_LABELS
    wlab = METHOD_LABELS["es" if es else "en"].get(tte["weighting"], tte["weighting"])
    add(_t(lang, "2. Población objetivo", "2. Target population"), [
        (s.population_description or cfg.population.description or "") + (". " if (s.population_description or cfg.population.description) else "") +
        _t(lang, f"La población proviene de la emulación del ensayo objetivo: {tte['n']} participantes ({tte['n_treated']} con {lt} y "
                 f"{tte['n_comparator']} con {lc}). Costos y efectos se estimaron con los pesos del análisis principal "
                 f"({wlab}{', estimando ' + tte['estimand'] if tte['estimand'] else ''}), por lo que se refieren a la misma "
                 "población objetivo que el análisis clínico.",
           f"The population comes from the target trial emulation: {tte['n']} participants ({tte['n_treated']} with {lt} and "
           f"{tte['n_comparator']} with {lc}). Costs and effects were estimated with the weights of the primary analysis "
           f"({wlab}{', estimand ' + tte['estimand'] if tte['estimand'] else ''}), so they refer to the same target population "
           "as the clinical analysis.")])
    add(_t(lang, "3. Intervención", "3. Intervention"), [f"{lt}. {cfg.treatment.description}".strip()])
    add(_t(lang, "4. Comparador", "4. Comparator"), [f"{lc}. {cfg.treatment.comparator_description}".strip()])
    cats = ", ".join(lab(CATEGORY, c, lang) for c in PERSPECTIVE_CATEGORIES.get(s.perspective, ()))
    add(_t(lang, "5. Perspectiva económica", "5. Economic perspective"), [_t(
        lang, f"Perspectiva: {lab(PERSPECTIVE, s.perspective, lang).lower()}. Categorías de costo admitidas bajo esta perspectiva: {cats}. "
              "TTF no evalúa qué perspectiva es la adecuada; la elección corresponde al equipo investigador.",
        f"Perspective: {lab(PERSPECTIVE, s.perspective, lang).lower()}. Cost categories admitted under this perspective: {cats}. TTF does "
        "not assess which perspective is appropriate; the choice belongs to the investigators.")])
    fu = min(inp.max_followup("os", 1), inp.max_followup("os", 0))
    hz = [_t(lang, f"Horizonte: {lab(HORIZON, s.horizon, lang).lower()} ({num(b.horizon_years, 2)} años; {num(b.horizon, 1)} {tu}). "
                   f"Seguimiento máximo observado: {num(fu, 1)} {tu}.",
             f"Horizon: {lab(HORIZON, s.horizon, lang).lower()} ({num(b.horizon_years, 2)} years; {num(b.horizon, 1)} {tu}). Maximum observed "
             f"follow-up: {num(fu, 1)} {tu}.")]
    if b.model:
        hz.append(_t(lang, f"Más allá del seguimiento observado, la supervivencia se extrapoló con un modelo {MODEL_LABELS[b.model][1].lower()} "
                           f"elegido por el equipo investigador tras comparar los ajustes {cite('latimer2013')}.",
                     f"Beyond the observed follow-up, survival was extrapolated with a {MODEL_LABELS[b.model][0].lower()} model chosen by the "
                     f"investigators after comparing the fits {cite('latimer2013')}."))
    if s.horizon == "lifetime":
        hz.append(_t(lang, "El análisis de toda la vida puede requerir extrapolación más allá del periodo de seguimiento observado.",
                     "Lifetime analysis may require extrapolation beyond the observed follow-up period."))
    add(_t(lang, "6. Horizonte temporal", "6. Time horizon"), hz)
    conv = "; ".join(f"1 {c.currency} = {c.rate} {cur}" + (f" ({c.source})" if c.source else "") for c in s.conversions if c.rate)
    infl = "; ".join(f"{i.price_year} → {s.price_year}: × {i.factor}" + (f" ({i.source})" if i.source else "") for i in s.inflation if i.factor)
    add(_t(lang, "7. Moneda y año de precios", "7. Currency and price year"), [
        _t(lang, f"Los costos se expresan en {cur} de {s.price_year}.", f"Costs are expressed in {cur} of {s.price_year}."),
        _t(lang, f"Conversión de moneda: {conv}.", f"Currency conversion: {conv}.") if conv else "",
        _t(lang, f"Ajuste por inflación: {infl}.", f"Inflation adjustment: {infl}.") if infl else "",
        _t(lang, f"Los costos se descontaron a {num(b.cost_rate, 1)}% anual.", f"Costs were discounted at {num(b.cost_rate, 1)}% annually."),
        _t(lang, f"Los efectos se descontaron a {num(b.effect_rate, 1)}% anual.", f"Effects were discounted at {num(b.effect_rate, 1)}% annually.")])
    hr = inp.hr or {}
    d1 = b.arms[1].details
    clin = pd.DataFrame([{_t(lang, "Estrategia", "Strategy"): b.arms[a].label,
                          _t(lang, f"Mediana de SG ({tu})", f"Median OS ({inp.unit})"): b.arms[a].details.get("median_os"),
                          _t(lang, f"RMST de SG ({tu})", f"OS RMST ({inp.unit})"): b.arms[a].details.get("rmst_os"),
                          _t(lang, "Años de vida (RMST)", "Life years (RMST)"): b.arms[a].details.get("life_years_os"),
                          _t(lang, f"Mediana de SLP ({tu})", f"Median PFS ({inp.unit})"): b.arms[a].details.get("median_pfs")}
                         for a in (1, 0)]).dropna(axis=1, how="all")
    add(_t(lang, "8. Efectividad clínica", "8. Clinical effectiveness"), [
        _t(lang, f"En la emulación, el hazard ratio ajustado fue {num(hr.get('HR'), 2)} (IC 95% {num(hr.get('lower'), 2)} a "
                 f"{num(hr.get('upper'), 2)}). Los hazard ratios describen diferencias relativas en las tasas de eventos y no deben usarse "
                 "directamente como efectividad incremental en un análisis de costo-efectividad; por eso la supervivencia se transformó "
                 f"en medidas absolutas, como el tiempo medio de supervivencia restringido {cite('royston2013')}.",
           f"In the emulation, the adjusted hazard ratio was {num(hr.get('HR'), 2)} (95% CI {num(hr.get('lower'), 2)} to "
           f"{num(hr.get('upper'), 2)}). Hazard ratios describe relative differences in event rates and should not be directly used as "
           "incremental effectiveness in a cost-effectiveness analysis; survival was therefore transformed into absolute measures such "
           f"as the restricted mean survival time {cite('royston2013')}.") if hr else "",
        _t(lang, f"El RMST se calculó hasta {num(d1.get('rmst_os_tau'), 1)} {tu} (sin descuento).",
           f"RMST was computed up to {num(d1.get('rmst_os_tau'), 1)} {inp.unit} (undiscounted).")], table=_table(clin, lang))
    add(_t(lang, "9. Utilización de recursos", "9. Resource utilization"), [
        _t(lang, "Cantidad media ponderada por paciente de cada recurso, según estrategia.",
           "Weighted mean quantity per patient of each resource, by strategy.")], table=_table(resource_table(res, lang), lang))
    items_desc = "; ".join(f"{it.name} ({lab(MODE, it.mode, lang).lower()})" for it in eco.cost_items)
    csum = money_cols(AN.cost_summary(b, lang), ["mean", "median", "sd", "lower", "upper"])
    csum = csum.rename(columns={"strategy": _t(lang, "Estrategia", "Strategy"), "mean": _t(lang, "Media", "Mean"),
                                "median": _t(lang, "Mediana", "Median"), "sd": _t(lang, "DE", "SD"),
                                "lower": _t(lang, "IC 95% inf.", "95% CI lower"), "upper": _t(lang, "IC 95% sup.", "95% CI upper")})
    add(_t(lang, "10. Costos", "10. Costs"), [
        _t(lang, f"Ítems de costo: {items_desc}. Los datos económicos faltantes no se imputaron.",
           f"Cost items: {items_desc}. Missing economic data were not imputed."),
        _t(lang, "Parámetros económicos y sus fuentes:", "Economic parameters and their sources:")],
        table=_table(parameter_table(res, lang), lang))
    add(_t(lang, "Costo por paciente según estrategia", "Cost per patient by strategy"),
        [_t(lang, "Media, mediana y desviación estándar ponderadas; IC 95% de la media con varianza robusta.",
            "Weighted mean, median and standard deviation; 95% CI of the mean with robust variance.")], table=_table(csum, lang))
    cat = AN.category_table(b, lang).rename(columns={"category": _t(lang, "Categoría", "Category"), "treated": lt, "comparator": lc,
                                                     "difference": _t(lang, "Diferencia", "Difference")})
    cat = money_cols(cat, [lt, lc, _t(lang, "Diferencia", "Difference")])
    add(_t(lang, "Descomposición del costo por categoría", "Cost breakdown by category"), [], "cea_costs",
        _t(lang, f"Costo medio por paciente ({cur}).", f"Mean cost per patient ({cur})."), _table(cat, lang))
    eff = [_t(lang, f"Medida de efectividad: {lab(MEASURE, b.measure, lang).lower()}. Efectividad = {unit_e}.",
              f"Effectiveness measure: {lab(MEASURE, b.measure, lang).lower()}. Effectiveness = {unit_e}.")]
    if b.measure in ("overall_survival", "life_years", "rmst", "pfs", "pf_life_years"):
        eff.append(_t(lang, "Se calculó como el área (descontada) bajo la curva de Kaplan-Meier ponderada hasta el horizonte"
                            + (", completada con el modelo paramétrico seleccionado." if b.model else "."),
                      "It was computed as the (discounted) area under the weighted Kaplan-Meier curve up to the horizon"
                      + (", completed with the selected parametric model." if b.model else ".")))
    if res.fits:
        eff.append(_t(lang, f"Se ajustaron seis modelos paramétricos por máxima verosimilitud ponderada {cite('cox2007')}; AIC y BIC son "
                            "descriptivos porque la verosimilitud ponderada es una pseudoverosimilitud.",
                      f"Six parametric models were fitted by weighted maximum likelihood {cite('cox2007')}; AIC and BIC are descriptive because "
                      "the weighted likelihood is a pseudo-likelihood."))
    add(_t(lang, "11. Efectividad", "11. Effectiveness"), eff, table=_table(fit_display(res, lang), lang) if res.fits else None)
    for ep in ("os", "pfs"):
        if f"cea_extrapolation_{ep}" in b64:
            add(_t(lang, "Supervivencia observada y extrapolada", "Observed and extrapolated survival") + (
                f" ({_t(lang, 'SLP', 'PFS')})" if ep == "pfs" else ""), [], f"cea_extrapolation_{ep}",
                _t(lang, "La zona sombreada corresponde al periodo extrapolado. La marca ✓ indica el modelo seleccionado.",
                   "The shaded area is the extrapolated period. The ✓ mark indicates the selected model."))
    samp = res.sampling
    ci_txt = ""
    if samp:
        ci_txt = _t(lang, f"IC 95% muestral: costo incremental {money(samp.d_cost_ci[0], res)} a {money(samp.d_cost_ci[1], res)}; "
                          f"efectividad incremental {num(samp.d_effect_ci[0])} a {num(samp.d_effect_ci[1])} {unit_e}.",
                    f"Sampling 95% CI: incremental cost {money(samp.d_cost_ci[0], res)} to {money(samp.d_cost_ci[1], res)}; incremental "
                    f"effectiveness {num(samp.d_effect_ci[0])} to {num(samp.d_effect_ci[1])} {unit_e}.")
    add(_t(lang, "12. Análisis incremental", "12. Incremental analysis"), [
        _t(lang, f"ΔC = C({lt}) − C({lc}) = {money(b.d_cost, res)}; ΔE = E({lt}) − E({lc}) = {num(b.d_effect)} {unit_e}.",
           f"ΔC = C({lt}) − C({lc}) = {money(b.d_cost, res)}; ΔE = E({lt}) − E({lc}) = {num(b.d_effect)} {unit_e}."), ci_txt],
        table=_table(incremental_table(res, lang), lang))
    icer_txt = _t(lang, f"ICER = {money(b.icer, res)} {per}.", f"ICER = {money(b.icer, res)} {per}.") if np.isfinite(b.icer) else \
        _t(lang, "El ICER no está definido porque la efectividad incremental es cero.", "The ICER is not defined because the incremental "
           "effectiveness is zero.")
    add(_t(lang, "13. ICER", "13. ICER"), [
        icer_txt, lab(DOMINANCE, b.situation, lang) if b.situation in DOMINANCE else "",
        _t(lang, f"El beneficio monetario neto (BMN = E × λ − C) se calculó para los umbrales de disposición a pagar introducidos por el "
                 f"equipo investigador {cite('stinnett1998')}; TTF no fija un umbral universal.",
           f"The net monetary benefit (NMB = E × λ − C) was computed for the willingness-to-pay thresholds entered by the investigators "
           f"{cite('stinnett1998')}; TTF does not set a universal threshold.") if b.nmb else
        _t(lang, "No se introdujeron umbrales de disposición a pagar.", "No willingness-to-pay thresholds were entered.")],
        table=_table(nmb_table(res, lang), lang) if b.nmb else None)
    sens = [_t(lang, "Análisis univariado: cada parámetro se varió entre su valor bajo y alto manteniendo los demás en el caso base.",
               "One-way analysis: each parameter was varied between its low and high values with the others at the base case.")]
    add(_t(lang, "14. Análisis de sensibilidad", "14. Sensitivity analysis"), sens, "cea_tornado",
        _t(lang, "Parámetros ordenados según su influencia sobre el resultado.", "Parameters ordered by their influence on the result."),
        _table(one_way_display(res, lang), lang) if len(res.one_way) else None)
    if res.two_way is not None:
        add(_t(lang, "Análisis de sensibilidad de dos vías", "Two-way sensitivity analysis"), [], "cea_twoway",
            _t(lang, "Cada celda muestra el ICER para la combinación de valores de ambos parámetros.",
               "Each cell shows the ICER for the combination of values of both parameters."))
    if len(res.scenarios):
        add(_t(lang, "Análisis de escenarios (incertidumbre estructural)", "Scenario analysis (structural uncertainty)"), [
            _t(lang, "Los escenarios exploran la incertidumbre estructural (modelo de supervivencia, horizonte, estructura de costos) y se "
                     "informan por separado.", "Scenarios explore structural uncertainty (survival model, horizon, cost structure) and are "
                     "reported separately.")], table=_table(scenario_display(res, lang), lang))
    if res.psa is not None:
        ss = eco.sensitivity
        add(_t(lang, "15. Análisis de sensibilidad probabilístico", "15. Probabilistic sensitivity analysis"), [
            _t(lang, f"Se realizaron {ss.psa_simulations} simulaciones (semilla {ss.psa_seed}) {cite('briggs2012')}. Los costos unitarios se "
                     "muestrearon de distribuciones gamma, las probabilidades de distribuciones beta y las demás cantidades de distribuciones "
                     "normales o log-normales, según lo asignado a cada parámetro. "
                     + ("La incertidumbre muestral de los datos clínicos y de uso de recursos se incorporó mediante una distribución normal "
                        "multivariante basada en las contribuciones individuales, que conserva la correlación entre costos y efectos; la "
                        "supervivencia extrapolada se muestreó de la distribución asintótica de los parámetros del modelo."
                        if ss.psa_sampling else "La incertidumbre muestral de los datos clínicos no se incluyó."),
               f"{ss.psa_simulations} simulations were run (seed {ss.psa_seed}) {cite('briggs2012')}. Unit costs were drawn from gamma "
               "distributions, probabilities from beta distributions and other quantities from normal or log-normal distributions, as "
               "assigned to each parameter. " + ("Sampling uncertainty of the clinical and resource-use data was included through a "
                                                  "multivariate normal distribution based on the individual contributions, which preserves "
                                                  "the correlation between costs and effects; extrapolated survival was drawn from the "
                                                  "asymptotic distribution of the model parameters." if ss.psa_sampling else
                                                  "Sampling uncertainty of the clinical data was not included."))],
            table=_table(psa_summary(res, lang), lang))
    add(_t(lang, "16. Plano de costo-efectividad", "16. Cost-effectiveness plane"), [], "cea_plane",
        _t(lang, "Eje X: efectividad incremental; eje Y: costo incremental. Los cuadrantes se identifican con etiquetas. La elipse representa "
                 "la incertidumbre muestral del caso base; los puntos, las simulaciones del análisis probabilístico.",
           "X axis: incremental effectiveness; Y axis: incremental cost. Quadrants are labelled. The ellipse represents the sampling "
           "uncertainty of the base case; the points, the probabilistic simulations."))
    if res.ceac is not None:
        add(_t(lang, "17. Curva de aceptabilidad de costo-efectividad", "17. Cost-effectiveness acceptability curve"), [
            _t(lang, f"Probabilidad de que cada estrategia tenga el mayor beneficio monetario neto para cada disposición a pagar "
                     f"{cite('fenwick2001')}. La curva describe la incertidumbre de la decisión; no indica qué estrategia debe adoptarse.",
               f"Probability that each strategy has the highest net monetary benefit for each willingness to pay {cite('fenwick2001')}. The "
               "curve describes decision uncertainty; it does not indicate which strategy should be adopted.")], "cea_ceac")
    assumptions = [
        _t(lang, "Costos y efectos se estimaron en la población objetivo del ensayo emulado con los pesos del análisis principal, "
                 "tratados como fijos.", "Costs and effects were estimated in the target population of the emulated trial with the weights "
                 "of the primary analysis, treated as fixed."),
        _t(lang, "La validez de la comparación depende de los supuestos de identificación de la emulación (intercambiabilidad "
                 "condicional, positividad y consistencia).", "The validity of the comparison depends on the identification assumptions of "
                 "the emulation (conditional exchangeability, positivity and consistency)."),
        _t(lang, "Los costos individuales observados cubren el seguimiento observado; los costos repartidos en el seguimiento se "
                 "descontaron y se truncaron en el horizonte, y no se extrapolaron más allá del seguimiento.",
           "Observed patient-level costs cover the observed follow-up; costs spread over follow-up were discounted and cut at the horizon, "
           "and were not extrapolated beyond follow-up."),
        _t(lang, "La razón de riesgos no se usó como medida de efectividad.", "The hazard ratio was not used as a measure of effectiveness."),
        _t(lang, "Los datos económicos faltantes no se imputaron.", "Missing economic data were not imputed."),
    ]
    add(_t(lang, "18. Supuestos", "18. Assumptions"), assumptions)
    sha = f" (SHA-256 {eco.cost_data.linked_sha256[:16]})" if eco.cost_data.linked_sha256 else ""
    add(_t(lang, "19. Fuentes de datos", "19. Data sources"), [
        _t(lang, f"Datos clínicos: {cfg.data.filename} (SHA-256 {(cfg.data.sha256 or '')[:16]}).",
           f"Clinical data: {cfg.data.filename} (SHA-256 {(cfg.data.sha256 or '')[:16]})."),
        _t(lang, f"Datos de uso de recursos y costos vinculados: {eco.cost_data.linked_filename}{sha}.",
           f"Linked resource-use and cost data: {eco.cost_data.linked_filename}{sha}.")
        if eco.cost_data.linked_filename else "",
        _t(lang, "Las fuentes de cada parámetro se detallan en la sección de costos.", "The sources of each parameter are detailed in the "
           "costs section.")])
    lim = [
        _t(lang, "Los resultados dependen de los datos clínicos, económicos y de los supuestos introducidos por el usuario.",
           "The results depend on the clinical and economic data and on the assumptions entered by the user."),
        _t(lang, "Al tratarse de datos observacionales, puede persistir confusión residual o no medida.",
           "Because the data are observational, residual or unmeasured confounding may persist."),
        _t(lang, "La efectividad se expresó con un desenlace clínico; el análisis no incorpora calidad de vida.",
           "Effectiveness was expressed as a clinical outcome; the analysis does not incorporate quality of life."),
    ]
    if b.model:
        lim.append(_t(lang, "La extrapolación de la supervivencia agrega incertidumbre estructural, que se exploró con escenarios.",
                      "Survival extrapolation adds structural uncertainty, explored with scenarios."))
    if any(p.synthetic for p in eco.cost_parameters):
        lim.append(_t(lang, "Hay parámetros con valores sintéticos de demostración: los resultados son solo ilustrativos.",
                      "Some parameters have synthetic demonstration values: the results are illustrative only."))
    add(_t(lang, "20. Limitaciones", "20. Limitations"), lim)
    return blocks


# ---------------------------------------------------------------------------
# Standalone report
# ---------------------------------------------------------------------------

_TEMPLATE = """<!doctype html>
<html lang="{{ lang }}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><style>{{ css }}</style></head>
<body><main>
<header>{{ icon }}<div><h1>{{ title }}</h1>
<div class="meta">Target Trial Facilitator (TTF) {{ version }} · {{ subtitle }}</div></div>
<button class="print" type="button" onclick="window.print()">{{ print }}</button></header>
<div class="note">{{ disclaimer }}</div>
{% if issues %}<h2>{{ issues_title }}</h2><ul>{% for i in issues %}<li class="sev-{{ i.severity }}">{{ i.message }}</li>{% endfor %}</ul>{% endif %}
<h2>{{ report_title }}</h2>
{{ blocks_html }}
<h2>{{ cheers_title }}</h2>
<p>{{ cheers_text }}</p>
<div class="tw">{{ cheers_html }}</div>
<h2>{{ trace_title }}</h2>
<div>{{ trace_html }}</div>
<h2>{{ refs_title }}</h2>
<ol class="refs">{% for r in refs %}<li>{{ r }}</li>{% endfor %}</ol>
<h2>{{ spec_title }}</h2>
<pre>{{ spec }}</pre>
</main></body></html>"""


def blocks_to_html(blocks: list[dict]) -> str:
    out = []
    for bl in blocks:
        out.append(f"<h3>{html.escape(bl['title'])}</h3>")
        for p in bl["paras"]:
            out.append(f"<p>{html.escape(p)}</p>")
        if bl.get("img"):
            out.append(f'<figure><img alt="{html.escape(bl["title"])}" src="data:image/png;base64,{bl["img"]}">'
                       f"<figcaption>{html.escape(bl.get('caption') or '')}</figcaption></figure>")
        if bl.get("table"):
            out.append(f'<div class="tw">{bl["table"]}</div>')
    return "\n".join(out)


def specification(res) -> dict:
    """Analysis specification: everything needed to reproduce the economic evaluation."""
    cfg = res.inputs.config
    return {"ttf_version": VERSION_LABEL, "intervention": res.inputs.labels[0], "comparator": res.inputs.labels[1],
            "clinical_data": {"filename": cfg.data.filename, "sha256": cfg.data.sha256},
            "economics": dataclasses.asdict(cfg.economics),
            "survival_model": res.base.model, "random_seed": cfg.economics.sensitivity.psa_seed}


def build_cea_report(res, lang: str = "es", figures: dict | None = None) -> str:
    from jinja2 import Environment
    from markupsafe import Markup

    from ttf.reporting.report import CSS, _table

    es = _es(lang)
    cite = Citer()
    cite("husereau2022")
    figs = figures if figures is not None else cea_figures(res, lang)
    b64 = {k: base64.b64encode(v).decode("ascii") for k, v in figs.items()}
    blocks = [] if res.blocked else cea_blocks(res, lang, cite, b64)
    issues = [i for i in res.base.issues if i.severity in ("Critical", "Warning")]
    tmpl = Environment(autoescape=True).from_string(_TEMPLATE)
    title = _t(lang, "Análisis de costo-efectividad", "Cost-effectiveness analysis") + (
        f": {res.inputs.labels[0]} {_t(lang, 'frente a', 'versus')} {res.inputs.labels[1]}" if res.inputs.labels else "")
    return tmpl.render(
        lang=lang, title=title, css=Markup(CSS), icon=Markup(branding.svg(64)), version=VERSION_LABEL,
        subtitle=_t(lang, "Informe de análisis de costo-efectividad", "Cost-effectiveness analysis report"),
        print=_t(lang, "Guardar como PDF", "Save as PDF"),
        disclaimer=_t(lang, "Este informe se generó automáticamente. Los resultados dependen de los datos clínicos, económicos y de los "
                            "supuestos introducidos por el usuario. Describe resultados y su incertidumbre; no determina qué intervención "
                            "debe seleccionarse.",
                      "This report was generated automatically. The results depend on the clinical and economic data and on the assumptions "
                      "entered by the user. It describes results and their uncertainty; it does not determine which intervention should "
                      "be selected."),
        issues_title=_t(lang, "Problemas y advertencias", "Problems and warnings"),
        issues=[{"severity": i.severity, "message": (i.message.es if es and hasattr(i.message, "es") else str(i.message))} for i in issues],
        report_title=_t(lang, "Informe de análisis de costo-efectividad", "Cost Effectiveness Analysis Report"),
        blocks_html=Markup(blocks_to_html(blocks)),
        cheers_title=_t(lang, "Lista de chequeo CHEERS 2022", "CHEERS 2022 checklist"),
        cheers_text=_t(lang, f"Guía de reporte correspondiente a evaluaciones económicas en salud: CHEERS 2022 (28 ítems) {cite('husereau2022')}. "
                             "La tabla indica qué ítems cubre este informe y qué debe completar el equipo investigador en el manuscrito.",
                       f"Reporting guideline for health economic evaluations: CHEERS 2022 (28 items) {cite('husereau2022')}. The table shows "
                       "which items this report covers and what the investigators must complete in the manuscript."),
        cheers_html=Markup(_table(cheers_checklist(res, lang), lang)),
        trace_title=_t(lang, "¿Cómo se calculó? Trazabilidad de los resultados", "How was this calculated? Traceability of the results"),
        trace_html=Markup(trace_html(res.base.trace, lang)) if res.base.trace else "",
        refs_title=_t(lang, "Referencias", "References"), refs=cite.bibliography(),
        spec_title=_t(lang, "Especificación del análisis", "Analysis specification"),
        spec=json.dumps(specification(res), indent=2, ensure_ascii=False, default=str),
    )
