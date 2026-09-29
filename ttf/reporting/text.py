"""Narrative text of the automated report (Spanish and English).

The text is descriptive and prudent. Causal language is conditioned on the
identifying assumptions, which are always stated, and statistical findings are
never presented as proof of causation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ttf.config import METHOD_ESTIMAND, TRUNCATION_PERCENTILES
from ttf.design.population import criterion_text
from ttf.reporting.references import Citer
from ttf.reporting.tables import fmt, fmt_p
from ttf.i18n import tr

UNITS = {
    "es": {"days": "días", "weeks": "semanas", "months": "meses", "years": "años"},
    "en": {"days": "days", "weeks": "weeks", "months": "months", "years": "years"},
}

T0_LABELS = {
    "es": {"treatment_start": "la fecha de inicio del tratamiento", "diagnosis": "la fecha de diagnóstico",
           "eligibility": "la fecha en que se cumplieron los criterios de elegibilidad", "intervention": "la fecha de la intervención",
           "custom": "una fecha definida por los investigadores"},
    "en": {"treatment_start": "the date of treatment initiation", "diagnosis": "the date of diagnosis",
           "eligibility": "the date on which eligibility criteria were met", "intervention": "the date of the intervention",
           "custom": "a date defined by the investigators"},
}

METHOD_LABELS = {
    "es": {"iptw": "ponderación por el inverso de la probabilidad de tratamiento (IPTW)",
           "stabilized_iptw": "IPTW estabilizada", "overlap": "ponderación por solapamiento (overlap weighting)",
           "att": "ponderación para el efecto en los tratados (pesos ATT)", "matching": "emparejamiento por propensity score",
           "none": "sin ponderación"},
    "en": {"iptw": "inverse probability of treatment weighting (IPTW)", "stabilized_iptw": "stabilized IPTW",
           "overlap": "overlap weighting", "att": "weighting for the average treatment effect in the treated (ATT weights)",
           "matching": "propensity score matching", "none": "no weighting"},
}

ESTIMAND_TEXT = {
    "es": {
        "ATE": "el efecto promedio del tratamiento (ATE), es decir, la diferencia esperada si toda la población elegible "
               "hubiera seguido la estrategia de tratamiento frente a si toda ella hubiera seguido la estrategia comparadora",
        "ATT": "el efecto promedio en los tratados (ATT), es decir, el efecto en la población con las características "
               "de quienes efectivamente iniciaron la estrategia de tratamiento",
        "ATO": "el efecto promedio en la población de solapamiento (ATO), una población definida por los pesos que da mayor "
               "importancia a los individuos con probabilidades similares de recibir cualquiera de las dos estrategias; "
               "no coincide necesariamente con la población elegible completa",
    },
    "en": {
        "ATE": "the average treatment effect (ATE), that is, the expected difference if the whole eligible population had "
               "followed the treatment strategy versus if all of it had followed the comparator strategy",
        "ATT": "the average treatment effect in the treated (ATT), that is, the effect in a population with the "
               "characteristics of those who actually initiated the treatment strategy",
        "ATO": "the average treatment effect in the overlap population (ATO), a population defined by the weights that "
               "emphasises individuals with similar probabilities of receiving either strategy; it does not necessarily "
               "coincide with the whole eligible population",
    },
}

COV_TYPES = {"es": {"continuous": "continua", "binary": "binaria", "categorical": "categórica", "ordinal": "ordinal"},
             "en": {"continuous": "continuous", "binary": "binary", "categorical": "categorical", "ordinal": "ordinal"}}


def p_text(p) -> str:
    v = fmt_p(p)
    return f"p {v[0]} {v[1:]}" if v.startswith("<") else f"p = {v}"


def _ttf_version(sw: dict) -> str:
    """TTF version as cited in the methods, e.g. 'v1.0.1 (September Release)'."""
    v = f"v{sw.get('ttf')}"
    return f"{v} ({sw['ttf_release']})" if sw.get("ttf_release") else v


def _t(lang: str, es: str, en: str) -> str:
    return es if lang == "es" else en


def _num(x, d=2, lang="es") -> str:
    return fmt(x, d)


def _ci(lang: str, est, lo, hi, d=2) -> str:
    return _t(lang, f"{fmt(est, d)} (IC 95%: {fmt(lo, d)} a {fmt(hi, d)})", f"{fmt(est, d)} (95% CI {fmt(lo, d)} to {fmt(hi, d)})")


def _labels(cfg) -> tuple[str, str]:
    t = cfg.treatment
    return (t.treated_label or str(t.treated_level)), (t.comparator_label or str(t.comparator_level))


def _matching_methods(cfg, res, lang: str, cite: Citer, lt: str, lc: str) -> list[str]:
    """Methods paragraphs for propensity score matching."""
    wc = cfg.weighting
    k = int(wc.matching_ratio)
    rep = bool(wc.matching_replacement)
    order = {"largest": _t(lang, "en orden decreciente del propensity score", "in descending order of the propensity score"),
             "smallest": _t(lang, "en orden creciente del propensity score", "in ascending order of the propensity score"),
             "data": _t(lang, "en el orden de la base de datos", "in the order of the data set")}.get(wc.matching_order, wc.matching_order)
    n_ctrl = _t(lang, f"{k} participantes" if k > 1 else "un participante", f"{k} participants" if k > 1 else "one participant")
    cal = (_t(lang, f"dentro de un caliper de {fmt(wc.matching_caliper, 2)} desviaciones estándar combinadas del logit del propensity "
                    f"score {cite('austin2011cal')}",
              f"within a caliper of {fmt(wc.matching_caliper, 2)} pooled standard deviations of the logit of the propensity score "
              f"{cite('austin2011cal')}")
           if wc.matching_caliper else _t(lang, "sin caliper", "without a caliper"))
    p = [_t(lang,
            f"El ajuste por confusión se realizó mediante emparejamiento por propensity score {cite('austin2011intro', 'stuart2010')}. "
            f"Cada participante que inició {lt} se emparejó con {n_ctrl} que inici{'aron' if k > 1 else 'ó'} {lc} mediante el algoritmo "
            f"voraz del vecino más cercano sobre el logit del propensity score, {'con' if rep else 'sin'} reemplazo y {cal}. Los "
            f"participantes tratados se procesaron {order}, con los empates resueltos según el orden de las filas, lo que hace "
            "reproducible el emparejamiento. En la muestra emparejada, cada tratado recibió peso 1 y cada comparador un peso igual a la "
            "suma de 1/k en los conjuntos a los que fue asignado, siendo k el número de comparadores del conjunto; los participantes no "
            "emparejados recibieron peso 0. El estimando corresponde al efecto promedio en los tratados emparejados, que coincide con el "
            "efecto en los tratados solo cuando todos ellos encuentran un comparador.",
            f"Confounding adjustment used propensity score matching {cite('austin2011intro', 'stuart2010')}. Each participant who "
            f"initiated {lt} was matched to {n_ctrl} who initiated {lc} with greedy nearest-neighbour matching on the logit of the "
            f"propensity score, {'with' if rep else 'without'} replacement and {cal}. Treated participants were processed {order}, "
            "with ties resolved by row order, which makes the matching reproducible. In the matched sample each treated participant "
            "received weight 1 and each comparator a weight equal to the sum of 1/k over the sets to which it was assigned, k being the "
            "number of comparators in the set; unmatched participants received weight 0. The estimand is the average effect in the "
            "matched treated participants, which equals the effect in the treated only when every treated participant finds a match.")]
    if rep:
        boot = cfg.survival.variance == "bootstrap" or res.bootstrap is not None
        p.append(_t(lang,
                    "Como un mismo comparador puede formar parte de varios conjuntos, la varianza robusta individual no considera su uso "
                    f"repetido {cite('austin2020')}; " + ("por ello, la inferencia se basó también en intervalos bootstrap que repiten el "
                                                          "emparejamiento en cada réplica." if boot else
                                                          "se recomienda complementar la inferencia con intervalos bootstrap."),
                    "Because a comparator may belong to several sets, the individual robust variance does not account for its repeated "
                    f"use {cite('austin2020')}; " + ("inference was therefore also based on bootstrap intervals that repeat the matching in "
                                                     "each replicate." if boot else "bootstrap intervals are recommended as a complement.")))
    return p


def methods(res, lang: str, cite: Citer) -> list[tuple[str, list[str]]]:
    cfg = res.config
    lt, lc = _labels(cfg)
    u = UNITS[lang][cfg.outcome.time_unit]
    sections: list[tuple[str, list[str]]] = []
    # Design
    p = [_t(lang,
            f"Se emuló un ensayo objetivo (target trial) pragmático, de grupos paralelos y con asignación individual, utilizando datos "
            f"observacionales {cite('hernan2016')}. Se especificaron primero los componentes del protocolo del ensayo objetivo y luego "
            f"la forma en que cada uno se operacionalizó con los datos disponibles, siguiendo las recomendaciones de la declaración "
            f"TARGET {cite('target2025')}.",
            f"We emulated a pragmatic, parallel-group, individually randomized target trial using observational data "
            f"{cite('hernan2016')}. The components of the target trial protocol were specified first, followed by the way each one was "
            f"operationalized with the available data, in line with the TARGET statement {cite('target2025')}.")]
    src = cfg.report.data_source_description
    p.append(_t(lang,
                f"Los datos se obtuvieron del archivo {cfg.data.filename or 'no especificado'} "
                f"({res.metadata.get('n_rows_source', 'NA')} registros; huella SHA-256 {str(cfg.data.sha256)[:16] or 'no registrada'}). "
                + (src + " " if src else "")
                + "Los datos originales no se modificaron; todas las variables derivadas se generaron como variables nuevas y se registraron "
                  "en el registro de procesamiento (anexo).",
                f"Data were obtained from the file {cfg.data.filename or 'not specified'} "
                f"({res.metadata.get('n_rows_source', 'NA')} records; SHA-256 fingerprint {str(cfg.data.sha256)[:16] or 'not recorded'}). "
                + (src + " " if src else "")
                + "The original data were not modified; every derived variable was created as a new variable and recorded in the "
                  "processing log (appendix)."))
    sections.append((_t(lang, "Diseño y fuente de datos", "Design and data source"), p))
    # Eligibility
    inc = [criterion_text(c) for c in cfg.population.criteria if c.kind == "inclusion"]
    exc = [criterion_text(c) for c in cfg.population.criteria if c.kind == "exclusion"]
    crit = inc + exc
    if crit:
        crit_txt = ". ".join(x for x in (
            (_t(lang, "Criterios de inclusión: ", "Inclusion criteria: ") + "; ".join(inc)) if inc else "",
            (_t(lang, "criterios de exclusión: ", "exclusion criteria: ") + "; ".join(exc)) if exc else "") if x)
        p = [_t(lang, f"La población elegible se definió mediante criterios aplicados de forma secuencial. {crit_txt}. "
                      "Los participantes con información faltante en una variable de inclusión no cumplieron ese criterio; en los criterios "
                      "de exclusión, los valores faltantes no permitieron evaluar la condición y los participantes se mantuvieron, lo que se "
                      "informa en el diagrama de flujo.",
                f"The eligible population was defined by criteria applied sequentially. {crit_txt}. Participants with "
                "missing information on an inclusion variable did not meet that criterion; for exclusion criteria, missing values did not "
                "allow the condition to be evaluated and participants were retained, as reported in the flow diagram.")]
    else:
        p = [_t(lang, "No se aplicaron criterios de elegibilidad adicionales a la definición de las estrategias.",
                "No eligibility criteria were applied beyond the definition of the treatment strategies.")]
    if cfg.population.description:
        p.append(cfg.population.description)
    sections.append((_t(lang, "Criterios de elegibilidad", "Eligibility criteria"), p))
    # Treatment strategies and assignment
    t = cfg.treatment
    p = [_t(lang,
            f"Se compararon dos estrategias: {lt}{' (' + t.description + ')' if t.description else ''} y "
            f"{lc}{' (' + t.comparator_description + ')' if t.comparator_description else ''}. En el ensayo objetivo, los individuos "
            f"elegibles serían asignados aleatoriamente a una de las estrategias y conocerían la estrategia asignada. En la emulación, "
            f"cada individuo se clasificó según la estrategia iniciada en el tiempo cero, registrada en la variable {t.variable} "
            f"({t.variable} = {t.treated_level} frente a {t.variable} = {t.comparator_level}); la asignación aleatoria se aproximó "
            f"mediante el ajuste por covariables basales descrito más abajo.",
            f"Two strategies were compared: {lt}{' (' + t.description + ')' if t.description else ''} and "
            f"{lc}{' (' + t.comparator_description + ')' if t.comparator_description else ''}. In the target trial, eligible individuals "
            f"would be randomly assigned to one of the strategies and would be aware of their assignment. In the emulation, each "
            f"individual was classified according to the strategy initiated at time zero, recorded in the variable {t.variable} "
            f"({t.variable} = {t.treated_level} versus {t.variable} = {t.comparator_level}); random assignment was approximated by "
            f"adjustment for the baseline covariates described below.")]
    sections.append((_t(lang, "Estrategias de tratamiento y asignación", "Treatment strategies and assignment"), p))
    # Time zero and follow-up
    tz = cfg.time_zero
    tzl = T0_LABELS[lang].get(tz.definition, tz.definition)
    p = [_t(lang,
            f"El seguimiento comenzó en el tiempo cero, definido como {tzl}"
            f"{' (variable ' + tz.date_variable + ')' if tz.date_variable else ''}"
            f"{', ' + tz.description if tz.description else ''}. "
            + ("La misma definición se aplicó a ambas estrategias, de modo que la elegibilidad, la clasificación del tratamiento y el "
               "inicio del seguimiento coincidieron, lo que evita el tiempo inmortal por diseño "
               if tz.common_to_all_strategies else
               "La definición del tiempo cero no fue idéntica en ambas estrategias, lo que puede introducir sesgo de tiempo inmortal ")
            + f"{cite('hernan2016b')}.",
            f"Follow-up started at time zero, defined as {tzl}"
            f"{' (variable ' + tz.date_variable + ')' if tz.date_variable else ''}"
            f"{', ' + tz.description if tz.description else ''}. "
            + ("The same definition applied to both strategies, so that eligibility, treatment classification and the start of "
               "follow-up coincided, which avoids immortal time by design "
               if tz.common_to_all_strategies else
               "The definition of time zero was not identical for both strategies, which may introduce immortal time bias ")
            + f"{cite('hernan2016b')}.")]
    o, c = cfg.outcome, cfg.censoring
    if o.type == "time_to_event":
        reasons = []
        if c.last_followup_variable:
            reasons.append(_t(lang, f"la fecha de último seguimiento ({c.last_followup_variable})", f"the date of last follow-up ({c.last_followup_variable})"))
        if c.loss_to_followup_variable:
            reasons.append(_t(lang, f"la pérdida de seguimiento ({c.loss_to_followup_variable})", f"loss to follow-up ({c.loss_to_followup_variable})"))
        if c.administrative_end_date:
            reasons.append(_t(lang, f"el fin administrativo del estudio ({c.administrative_end_date})", f"the administrative end of the study ({c.administrative_end_date})"))
        for r in c.other_rules:
            reasons.append(f"{r.label or r.variable}")
        if cfg.horizon.max_followup:
            reasons.append(_t(lang, f"el final del horizonte temporal de {cfg.horizon.max_followup:g} {u}",
                              f"the end of the time horizon of {cfg.horizon.max_followup:g} {u}"))
        if o.input_mode == "precomputed":
            p.append(_t(lang, f"El tiempo de seguimiento se tomó de la variable {o.time_variable}, que según los investigadores se mide desde el "
                              f"tiempo cero, y se expresó en {u}.",
                        f"Follow-up time was taken from the variable {o.time_variable}, which according to the investigators is measured "
                        f"from time zero, and was expressed in {u}."))
        else:
            p.append(_t(lang, f"El seguimiento de cada participante terminó en la fecha del evento o en la censura, lo que ocurriera primero. "
                              f"Los participantes sin el evento se censuraron en la primera de las siguientes fechas: {'; '.join(reasons) or 'no definidas'}. "
                              f"Los eventos posteriores a una fecha de censura no se contabilizaron. El tiempo se expresó en {u}.",
                        f"Follow-up of each participant ended at the event date or at censoring, whichever occurred first. Participants "
                        f"without the event were censored at the earliest of: {'; '.join(reasons) or 'not defined'}. Events occurring after "
                        f"a censoring date were not counted. Time was expressed in {u}."))
    sections.append((_t(lang, "Tiempo cero y seguimiento", "Time zero and follow-up"), p))
    # Outcome
    if o.type == "time_to_event":
        ev = " y ".join(v for v in (o.event_date_variable, o.event_indicator_variable, o.time_variable) if v) if lang == "es" else \
            " and ".join(v for v in (o.event_date_variable, o.event_indicator_variable, o.time_variable) if v)
        p = [_t(lang, f"El desenlace fue {o.name or 'el evento de interés'}{' (' + o.description + ')' if o.description else ''}, "
                      f"analizado como tiempo hasta el evento a partir de las variables {ev}.",
                f"The outcome was {o.name or 'the event of interest'}{' (' + o.description + ')' if o.description else ''}, analysed "
                f"as time to event based on the variables {ev}.")]
    else:
        kind = _t(lang, "binario" if o.type == "binary" else "continuo", o.type)
        p = [_t(lang, f"El desenlace fue {o.name or o.variable} ({kind}), definido a partir de la variable {o.variable}.",
                f"The outcome was {o.name or o.variable} ({kind}), defined from the variable {o.variable}.")]
    sections.append((_t(lang, "Desenlace", "Outcome"), p))
    # Causal contrast and estimand
    m = cfg.weighting.method
    est = METHOD_ESTIMAND.get(m) or cfg.weighting.estimand
    p = [_t(lang,
            "El contraste causal de interés fue el análogo observacional del efecto de la asignación (intención de tratar): los "
            "participantes se analizaron según la estrategia iniciada en el tiempo cero, con independencia de la adherencia posterior. "
            f"El estimando fue {ESTIMAND_TEXT[lang].get(est, est)}. Las medidas de efecto fueron "
            + ("el hazard ratio (medida relativa) y la diferencia en el tiempo medio restringido de supervivencia (RMST, medida absoluta), "
               "junto con las probabilidades de supervivencia en tiempos prefijados."
               if o.type == "time_to_event" else
               ("la diferencia de riesgos, la razón de riesgos y la odds ratio." if o.type == "binary" else "la diferencia de medias.")),
            "The causal contrast of interest was the observational analogue of the effect of assignment (intention to treat): "
            "participants were analysed according to the strategy initiated at time zero, irrespective of subsequent adherence. "
            f"The estimand was {ESTIMAND_TEXT[lang].get(est, est)}. Effect measures were "
            + ("the hazard ratio (relative measure) and the difference in restricted mean survival time (RMST, absolute measure), "
               "together with survival probabilities at pre-specified times."
               if o.type == "time_to_event" else
               ("the risk difference, risk ratio and odds ratio." if o.type == "binary" else "the difference in means.")))]
    p.append(_t(lang,
                "La identificación de este estimando requiere los supuestos de intercambiabilidad condicional (ausencia de confusión "
                "no medida dadas las covariables basales), positividad, consistencia, especificación correcta del modelo del propensity "
                "score y censura no informativa condicional a la estrategia. Estos supuestos no pueden verificarse completamente con los datos.",
                "Identification of this estimand requires conditional exchangeability (no unmeasured confounding given the baseline "
                "covariates), positivity, consistency, correct specification of the propensity score model and non-informative "
                "censoring conditional on the strategy. These assumptions cannot be fully verified with the data."))
    sections.append((_t(lang, "Contraste causal, estimando y supuestos", "Causal contrast, estimand and assumptions"), p))
    # Covariates and propensity score
    covs = cfg.covariates.covariates
    if covs:
        items = []
        for cv in covs:
            ty = COV_TYPES[lang].get(cv.type, cv.type)
            if cv.type == "ordinal":
                ty += _t(lang, ", codificación lineal" if cv.ordinal_coding == "linear" else ", codificación con indicadores",
                         ", linear coding" if cv.ordinal_coding == "linear" else ", indicator coding")
            ref = ""
            if cv.type != "continuous" and not (cv.type == "ordinal" and cv.ordinal_coding == "linear") and cv.reference_level not in (None, ""):
                ref = _t(lang, f", referencia {cv.reference_level}", f", reference {cv.reference_level}")
            items.append(f"{cv.name} ({ty}{ref})")
        miss = cfg.propensity_score.missing_data
        miss_txt = _t(lang,
                      "Los participantes con datos faltantes en alguna covariable se excluyeron (análisis de casos completos)."
                      if miss == "complete_case" else
                      "Los valores faltantes de las covariables categóricas se codificaron como una categoría adicional (indicador de "
                      "dato faltante); los participantes con datos faltantes en covariables continuas se excluyeron.",
                      "Participants with missing data on any covariate were excluded (complete-case analysis)."
                      if miss == "complete_case" else
                      "Missing values of categorical covariates were coded as an additional category (missing indicator); participants "
                      "with missing continuous covariates were excluded.")
        p = [_t(lang,
                f"El propensity score, definido como la probabilidad de iniciar {lt} condicional a las covariables basales, se estimó "
                f"mediante regresión logística con las siguientes covariables medidas en el tiempo cero o antes: {'; '.join(items)}. "
                "Las covariables continuas se incluyeron de forma lineal y las categóricas mediante variables indicadoras respecto de "
                "la categoría de referencia. La selección de covariables se basó en el conocimiento sustantivo sobre factores de "
                f"confusión y no en la significación estadística. {miss_txt}",
                f"The propensity score, defined as the probability of initiating {lt} conditional on baseline covariates, was estimated "
                f"by logistic regression with the following covariates measured at or before time zero: {'; '.join(items)}. Continuous "
                "covariates entered linearly and categorical covariates as indicator variables relative to the reference category. "
                "Covariates were selected on substantive knowledge about confounding and not on statistical significance. " + miss_txt)]
    else:
        p = [_t(lang, "No se incluyeron covariables de ajuste.", "No adjustment covariates were included.")]
    exc = cfg.covariates.excluded
    if exc:
        from ttf.i18n import reason_label

        counts: dict[str, int] = {}
        for e in exc:
            counts[e.reason] = counts.get(e.reason, 0) + 1
        low = lambda t: t[:1].lower() + t[1:]  # noqa: E731
        why = "; ".join(f"{low(reason_label(k, lang))} (n = {v})" for k, v in counts.items())
        p.append(_t(lang,
                    f"Cada variable disponible en la base de datos se clasificó explícitamente según un diagrama acíclico dirigido (DAG) "
                    f"declarado por el equipo investigador {cite('vanderweele2019', 'tennant2021')}. Además de las {len(covs)} covariables de ajuste, {len(exc)} variables se "
                    f"clasificaron como no utilizadas en el ajuste: {why}. El tratamiento y el desenlace no formaron parte del modelo del "
                    "propensity score.",
                    f"Every variable available in the data set was explicitly classified according to a directed acyclic graph (DAG) "
                    f"declared by the investigators {cite('vanderweele2019', 'tennant2021')}. Besides the {len(covs)} adjustment covariates, {len(exc)} variables were classified "
                    f"as not used in the adjustment: {why}. Treatment and outcome were not part of the propensity score model."))
    sections.append((_t(lang, "Covariables basales y propensity score", "Baseline covariates and propensity score"), p))
    # Weighting
    wc = cfg.weighting
    ml = METHOD_LABELS[lang].get(m, m)
    formulas = {
        "iptw": _t(lang, "1/e para los tratados y 1/(1 − e) para los comparadores, donde e es el propensity score",
                   "1/e for treated and 1/(1 − e) for comparator participants, where e is the propensity score"),
        "stabilized_iptw": _t(lang, "P(A = 1)/e para los tratados y P(A = 0)/(1 − e) para los comparadores, donde e es el propensity score",
                              "P(A = 1)/e for treated and P(A = 0)/(1 − e) for comparator participants, where e is the propensity score"),
        "overlap": _t(lang, "1 − e para los tratados y e para los comparadores", "1 − e for treated and e for comparator participants"),
        "att": _t(lang, "1 para los tratados y e/(1 − e) para los comparadores", "1 for treated and e/(1 − e) for comparator participants"),
    }
    refs = {"iptw": cite("austin2015"), "stabilized_iptw": cite("austin2015", "cole2008"),
            "overlap": cite("li2018", "thomas2020"), "att": cite("austin2015")}
    if m == "matching":
        p = _matching_methods(cfg, res, lang, cite, lt, lc)
    elif m != "none":
        p = [_t(lang, f"El ajuste por confusión se realizó mediante {ml} {refs.get(m, '')}; los pesos fueron {formulas.get(m, '')}.",
                f"Confounding adjustment used {ml} {refs.get(m, '')}; weights were {formulas.get(m, '')}.")]
    else:
        p = [_t(lang, "El análisis principal no se ajustó por confusión.", "The primary analysis was not adjusted for confounding.")]
    pct = TRUNCATION_PERCENTILES.get(wc.truncation) if wc.truncation != "custom" else (wc.truncation_lower, wc.truncation_upper)
    if m == "matching":
        pass
    elif wc.truncation != "none" and pct:
        p.append(_t(lang, f"Los pesos se truncaron en los percentiles {pct[0]:g} y {pct[1]:g} de su distribución {cite('cole2008')}; "
                          "esta decisión fue explícita y se evaluó en los análisis de sensibilidad.",
                    f"Weights were truncated at the {pct[0]:g}th and {pct[1]:g}th percentiles of their distribution {cite('cole2008')}; "
                    "this was an explicit decision assessed in sensitivity analyses."))
    else:
        p.append(_t(lang, "Los pesos no se truncaron.", "Weights were not truncated."))
    if wc.ps_trimming != "none":
        from ttf.adjustment.weighting import ps_trim_bounds
        b = ps_trim_bounds(wc)
        p.append(_t(lang, f"Se excluyeron los participantes con propensity score fuera del intervalo [{b[0]:g}, {b[1]:g}] (trimming), "
                          "lo que modifica la población objetivo; el propensity score no se reestimó tras la exclusión.",
                    f"Participants with propensity scores outside [{b[0]:g}, {b[1]:g}] were excluded (trimming), which changes the "
                    "target population; the propensity score was not re-estimated after exclusion."))
    sections.append((_t(lang, "Emparejamiento por propensity score", "Propensity score matching") if m == "matching" else
                     _t(lang, "Método de ponderación", "Weighting method"), p))
    # Diagnostics
    th = cfg.thresholds
    if m == "matching":
        p = [_t(lang,
                f"El balance de covariables se evaluó mediante diferencias de medias estandarizadas (SMD) antes y después del "
                f"emparejamiento {cite('austin2009')}. Para las variables categóricas se calculó la SMD de cada categoría como proporción. "
                "El denominador fue la desviación estándar del grupo tratado en la muestra antes del emparejamiento y fue el mismo antes y "
                f"después del ajuste. Se utilizó |SMD| < {th.smd_threshold:g} como referencia de balance adecuado; no se utilizaron pruebas "
                "de hipótesis para evaluar el balance. La positividad se examinó mediante la distribución del propensity score por grupo, "
                "la región de soporte común, el número de tratados sin comparador dentro del caliper y, con reemplazo, la reutilización de "
                "los comparadores.",
                f"Covariate balance was assessed with standardized mean differences (SMD) before and after matching {cite('austin2009')}. "
                "For categorical variables the SMD of each category was computed as a proportion. The denominator was the standard "
                "deviation of the treated group in the sample before matching and was the same before and after adjustment. "
                f"|SMD| < {th.smd_threshold:g} was used as the reference for adequate balance; hypothesis tests were not used to assess "
                "balance. Positivity was examined through the distribution of the propensity score by group, the region of common "
                "support, the number of treated participants without a comparator within the caliper and, with replacement, the reuse "
                "of comparators.")]
        sections.append((_t(lang, "Diagnóstico de balance y positividad", "Balance and positivity diagnostics"), p))
    else:
        p = [_t(lang,
                f"El balance de covariables se evaluó mediante diferencias de medias estandarizadas (SMD) antes y después de la ponderación "
                f"{cite('austin2009', 'austin2015')}. Para las variables categóricas se calculó la SMD de cada categoría como proporción. "
                "El denominador se calculó en la muestra no ponderada (desviación estándar combinada de ambos grupos, o la del grupo tratado "
                f"para el ATT) y fue el mismo antes y después del ajuste. Se utilizó |SMD| < {th.smd_threshold:g} como referencia de balance "
                "adecuado; no se utilizaron pruebas de hipótesis para evaluar el balance. La positividad se examinó mediante la distribución "
                "del propensity score por grupo, la región de soporte común, la distribución de los pesos y el tamaño muestral efectivo de Kish.",
                f"Covariate balance was assessed with standardized mean differences (SMD) before and after weighting "
                f"{cite('austin2009', 'austin2015')}. For categorical variables the SMD of each category was computed as a proportion. The "
                "denominator was computed in the unweighted sample (pooled standard deviation of both groups, or that of the treated group "
                f"for the ATT) and was the same before and after adjustment. |SMD| < {th.smd_threshold:g} was used as the reference for "
                "adequate balance; hypothesis tests were not used to assess balance. Positivity was examined through the distribution of the "
                "propensity score by group, the region of common support, the distribution of weights and Kish's effective sample size.")]
        sections.append((_t(lang, "Diagnóstico de balance y positividad", "Balance and positivity diagnostics"), p))
    # Outcome analysis
    sc = cfg.survival
    if o.type == "time_to_event":
        ties = _t(lang, "el método de Efron" if sc.ties == "efron" else "el método de Breslow", "Efron's method" if sc.ties == "efron" else "Breslow's method")
        conf = {"log-log": "log(−log)", "log": "log", "plain": _t(lang, "lineal", "linear")}[sc.km_conf_type]
        psm = cfg.weighting.method == "matching"
        p = [_t(lang,
                f"Se estimaron curvas de Kaplan-Meier por estrategia, sin ponderar y ponderadas {cite('xie2005')}, con intervalos de confianza "
                f"del {100 * sc.confidence_level:g}% en escala {conf}. La varianza se estimó con la fórmula de Greenwood para las curvas sin "
                "ponderar y con el jackknife infinitesimal (varianza robusta que trata los pesos como fijos) para las curvas ponderadas. "
                "La mediana de supervivencia y su intervalo de confianza se obtuvieron a partir de las curvas y de sus bandas de confianza.",
                f"Kaplan-Meier curves were estimated by strategy, unweighted and weighted {cite('xie2005')}, with {100 * sc.confidence_level:g}% "
                f"confidence intervals on the {conf} scale. The variance was estimated with Greenwood's formula for unweighted curves and with "
                "the infinitesimal jackknife (robust variance treating weights as fixed) for weighted curves. Median survival and its "
                "confidence interval were obtained from the curves and their confidence bands.")]
        strat = _t(lang, ", estratificado por centro", ", stratified by center") if sc.stratify_by_center else ""
        if psm:
            clus = (_t(lang, "agrupada por centro", "clustered by center") if (sc.cluster_by_center and cfg.center.variable) else
                    _t(lang, "individual", "at the individual level") if cfg.weighting.matching_replacement else
                    _t(lang, "agrupada por conjunto emparejado", "clustered by matched set"))
            p.append(_t(lang,
                        f"Las curvas ponderadas corresponden a la muestra emparejada. El hazard ratio marginal se estimó con un modelo de "
                        f"riesgos proporcionales de Cox en la muestra emparejada{strat} {cite('austin2014')}, con la estrategia como única "
                        f"covariable, los pesos del emparejamiento, {ties} para los empates y varianza robusta de tipo sándwich {clus} "
                        f"{cite('linwei1989')}. El supuesto de riesgos proporcionales se evaluó con la prueba de Grambsch y Therneau basada "
                        f"en los residuos de Schoenfeld escalados (transformación del tiempo: {sc.ph_transform}) y mediante inspección "
                        f"gráfica {cite('grambsch1994')}. Dado que el hazard ratio resume un efecto que puede variar en el tiempo "
                        f"{cite('hernan2010')}, se estimó además la diferencia en el RMST {cite('royston2013')} como área bajo las curvas de "
                        f"Kaplan-Meier de la muestra emparejada hasta τ = {', '.join(f'{x:g}' for x in cfg.horizon.rmst_tau) or 'no definido'} "
                        f"{u}; esta diferencia se interpreta como la diferencia promedio en el tiempo libre del evento dentro de ese horizonte.",
                        f"Weighted curves correspond to the matched sample. The marginal hazard ratio was estimated with a Cox proportional "
                        f"hazards model in the matched sample{strat} {cite('austin2014')}, with the strategy as the only covariate, the "
                        f"matching weights, {ties} for ties and a robust sandwich variance {clus} {cite('linwei1989')}. The proportional "
                        f"hazards assumption was assessed with the Grambsch and Therneau test based on scaled Schoenfeld residuals (time "
                        f"transform: {sc.ph_transform}) and graphically {cite('grambsch1994')}. Because the hazard ratio summarises an "
                        f"effect that may change over time {cite('hernan2010')}, the difference in RMST {cite('royston2013')} was also "
                        f"estimated as the area under the Kaplan-Meier curves of the matched sample up to τ = "
                        f"{', '.join(f'{x:g}' for x in cfg.horizon.rmst_tau) or 'not defined'} {u}; it is interpreted as the average "
                        "difference in event-free time within that horizon."))
        else:
            p.append(_t(lang,
                        f"El hazard ratio marginal se estimó con un modelo de riesgos proporcionales de Cox ponderado{strat}, con la estrategia "
                        f"como única covariable, {ties} para los empates y varianza robusta de tipo sándwich {cite('linwei1989')}. El supuesto de "
                        f"riesgos proporcionales se evaluó con la prueba de Grambsch y Therneau basada en los residuos de Schoenfeld escalados "
                        f"(transformación del tiempo: {sc.ph_transform}) y mediante inspección gráfica {cite('grambsch1994')}. Dado que el hazard "
                        f"ratio resume un efecto que puede variar en el tiempo {cite('hernan2010')}, se estimó además la diferencia en el RMST "
                        f"{cite('royston2013')} como área bajo las curvas de Kaplan-Meier hasta τ = "
                        f"{', '.join(f'{x:g}' for x in cfg.horizon.rmst_tau) or 'no definido'} {u}; esta diferencia se interpreta como la "
                        "diferencia promedio en el tiempo libre del evento dentro de ese horizonte.",
                        f"The marginal hazard ratio was estimated with a weighted Cox proportional hazards model{strat}, with the strategy as the "
                        f"only covariate, {ties} for ties and a robust sandwich variance {cite('linwei1989')}. The proportional hazards assumption "
                        f"was assessed with the Grambsch and Therneau test based on scaled Schoenfeld residuals (time transform: {sc.ph_transform}) "
                        f"and graphically {cite('grambsch1994')}. Because the hazard ratio summarises an effect that may change over time "
                        f"{cite('hernan2010')}, the difference in RMST {cite('royston2013')} was also estimated as the area under the Kaplan-Meier "
                        f"curves up to τ = {', '.join(f'{x:g}' for x in cfg.horizon.rmst_tau) or 'not defined'} {u}; it is interpreted as the "
                        "average difference in event-free time within that horizon."))
    else:
        p = [_t(lang, "Las medidas de efecto se estimaron como diferencias (y razones) de medias ponderadas por estrategia, con errores "
                      "estándar basados en la función de influencia, que tratan los pesos como fijos.",
                "Effect measures were estimated as differences (and ratios) of weighted means by strategy, with influence-function "
                "standard errors that treat the weights as fixed.")]
    if sc.variance == "bootstrap" or res.bootstrap is not None:
        nb = res.bootstrap.n_requested if res.bootstrap else sc.n_bootstrap
        p.append(_t(lang,
                    f"Se construyeron además intervalos de confianza bootstrap por percentiles ({nb} réplicas, semilla {sc.bootstrap_seed}) "
                    + ("que reestiman el propensity score y repiten el emparejamiento en cada réplica." if cfg.weighting.method == "matching" else
                       f"que reestiman el propensity score y los pesos en cada réplica {cite('austin2016')}."),
                    f"Percentile bootstrap confidence intervals ({nb} replicates, seed {sc.bootstrap_seed}) that re-estimate the propensity "
                    + ("score and repeat the matching in every replicate were also computed." if cfg.weighting.method == "matching" else
                       f"score and the weights in every replicate were also computed {cite('austin2016')}.")))
    elif cfg.weighting.method == "matching":
        p.append(_t(lang, "La varianza robusta no incorpora la incertidumbre de la estimación del propensity score ni la del emparejamiento.",
                    "The robust variance does not incorporate the uncertainty of the estimated propensity score or of the matching."))
    else:
        p.append(_t(lang,
                    "La varianza robusta no incorpora la incertidumbre de la estimación del propensity score; en ponderaciones para el ATE "
                    f"suele ser conservadora, y el bootstrap que reestima los pesos es una alternativa recomendable {cite('austin2016')}.",
                    "The robust variance does not incorporate the uncertainty of the estimated propensity score; for ATE weights it tends "
                    f"to be conservative, and a bootstrap that re-estimates the weights is a recommended alternative {cite('austin2016')}."))
    if sc.cluster_by_center and cfg.center.variable and o.type == "time_to_event":
        p.append(_t(lang,
                    "Los errores estándar del hazard ratio y de la diferencia de RMST se calcularon agrupando por centro (varianza robusta "
                    "por conglomerados), para considerar la correlación de los desenlaces dentro de cada centro. Con pocos centros este "
                    "estimador puede subestimar la varianza.",
                    "Standard errors of the hazard ratio and of the RMST difference were clustered by center (cluster-robust variance) "
                    "to account for the correlation of outcomes within centers. With few centers this estimator may underestimate the "
                    "variance."))
    sections.append((_t(lang, "Análisis del desenlace", "Outcome analysis"), p))
    # Sensitivity
    if cfg.sensitivity.analyses:
        labs = "; ".join(s.label or s.type for s in cfg.sensitivity.analyses)
        p = [_t(lang, f"Se realizaron los siguientes análisis de sensibilidad y de subgrupos, repitiendo todo el proceso de ajuste en cada "
                      f"uno: {labs}. Los análisis de subgrupos se consideraron exploratorios y no se corrigieron por comparaciones múltiples.",
                f"The following sensitivity and subgroup analyses were performed, repeating the whole adjustment process in each one: "
                f"{labs}. Subgroup analyses were considered exploratory and were not corrected for multiple comparisons.")]
        sections.append((_t(lang, "Análisis de sensibilidad", "Sensitivity analyses"), p))
    ce = getattr(res, "center_effects", None)
    if ce is not None:
        p = [_t(lang,
                f"Con datos de {len(ce.table)} centros ({cfg.center.variable}) se describieron las curvas de Kaplan-Meier y de hazard "
                "acumulado de Nelson-Aalen por centro y estrategia, sin ponderar y ponderadas con los pesos del modelo principal de "
                "propensity score. En cada centro con ambas estrategias y eventos en ambas se estimó un hazard ratio con un modelo de Cox "
                "ponderado y varianza robusta. La heterogeneidad entre centros se cuantificó con la Q de Cochran y el estadístico I² "
                f"{cite('higgins2002')}, y se contrastó la interacción tratamiento × centro en un modelo de Cox estratificado por centro. "
                "Estos análisis se consideraron exploratorios, dado el tamaño reducido de algunos centros y la baja potencia de las "
                "pruebas de heterogeneidad.",
                f"With data from {len(ce.table)} centers ({cfg.center.variable}), Kaplan-Meier and Nelson-Aalen cumulative hazard curves "
                "were described by center and strategy, unweighted and weighted with the weights of the primary propensity score model. "
                "In each center with both strategies and events in both, a hazard ratio was estimated with a weighted Cox model and a "
                f"robust variance. Heterogeneity between centers was quantified with Cochran's Q and the I² statistic {cite('higgins2002')}, "
                "and the treatment by center interaction was tested in a Cox model stratified by center. These analyses were considered "
                "exploratory, given the small size of some centers and the low power of heterogeneity tests.")]
        sections.append((_t(lang, "Análisis por centro", "Analyses by center"), p))
    mv = getattr(res, "multiverse", None)
    if mv is not None:
        from ttf.multiverse import localize
        decisions = "; ".join(f"{localize(d.label, lang)} ({', '.join(localize(d.option_label(x), lang) for x in d.options)})"
                              for d in mv.dimensions)
        samp = (_t(lang, f" Se analizó una muestra aleatoria de {len(mv.table)} de las {mv.n_total} combinaciones posibles "
                         f"(semilla {cfg.multiverse.seed}), que siempre incluyó el análisis principal.",
                   f" A random sample of {len(mv.table)} of the {mv.n_total} possible combinations was analysed "
                   f"(seed {cfg.multiverse.seed}), always including the primary analysis.") if mv.sampled else "")
        p = [_t(lang,
                "Como análisis complementario se construyó un multiverso de ensayos objetivo "
                f"{cite('steegen2016', 'ferguson2025')}: se variaron conjuntamente decisiones metodológicas defendibles que el "
                f"protocolo no fija de forma unívoca, a saber: {decisions}. Cada combinación se analizó con el mismo procedimiento "
                f"completo que el análisis principal y los resultados se presentan como una curva de especificación {cite('simonsohn2020')}."
                + samp + " Se resumió la distribución de los hazard ratios, la proporción de especificaciones cuyo intervalo de "
                "confianza excluyó el valor nulo, el cociente entre la varianza de los log hazard ratios atribuible a las especificaciones "
                "y la varianza muestral promedio, y el cambio promedio del log hazard ratio asociado a cada decisión, obtenido de un modelo "
                "lineal descriptivo. El multiverso no constituye una prueba de hipótesis, sus especificaciones no son independientes y no "
                "se utilizó para seleccionar una especificación preferida.",
                f"As a complementary analysis, a multiverse of target trials was built {cite('steegen2016', 'ferguson2025')}: defensible "
                f"methodological decisions not uniquely fixed by the protocol were varied jointly, namely: {decisions}. Each combination was "
                "analysed with the same complete procedure as the primary analysis, and results are shown as a specification curve "
                f"{cite('simonsohn2020')}." + samp + " We summarised the distribution of hazard ratios, the proportion of specifications "
                "whose confidence interval excluded the null value, the ratio of the variance of log hazard ratios due to specifications to "
                "the average sampling variance, and the average change in the log hazard ratio associated with each decision, from a "
                "descriptive linear model. The multiverse is not a hypothesis test, its specifications are not independent, and it was not "
                "used to select a preferred specification.")]
        if len(mv.table) and mv.table["estimand"].nunique() > 1:
            ests = ", ".join(sorted(mv.table["estimand"].unique()))
            p.append(_t(lang, f"Las especificaciones que cambian el método de ponderación cambian también el estimando ({ests}) y, por "
                              "lo tanto, la pregunta causal; se identifican con símbolos distintos en la figura.",
                        f"Specifications that change the weighting method also change the estimand ({ests}) and therefore the "
                        "causal question; they are identified with different symbols in the figure."))
        sections.append((_t(lang, "Multiverso de ensayos objetivo", "Multiverse of target trials"), p))
    sw = res.metadata.get("software", {})
    p = [_t(lang,
            f"Los análisis se realizaron con Target Trial Facilitator (TTF) {_ttf_version(sw)} (Python {sw.get('python')}, "
            f"numpy {sw.get('numpy')}, pandas {sw.get('pandas')}, scipy {sw.get('scipy')}, statsmodels {sw.get('statsmodels')}). "
            "La configuración completa del análisis y los scripts de reproducción en Python, R y Stata se incluyen como material suplementario.",
            f"Analyses were performed with Target Trial Facilitator (TTF) {_ttf_version(sw)} (Python {sw.get('python')}, "
            f"numpy {sw.get('numpy')}, pandas {sw.get('pandas')}, scipy {sw.get('scipy')}, statsmodels {sw.get('statsmodels')}). "
            "The complete analysis configuration and reproduction scripts for Python, R and Stata are provided as supplementary material.")]
    sections.append((_t(lang, "Software y reproducibilidad", "Software and reproducibility"), p))
    return sections


def results(res, lang: str) -> list[tuple[str, list[str]]]:
    cfg = res.config
    core = res.core
    lt, lc = _labels(cfg)
    u = UNITS[lang][cfg.outcome.time_unit]
    adj = core.adjustment
    s = core.survival
    out = []
    data = adj.data if adj is not None else core.cohort.data
    a = data["ttf_treat"]
    n1, n0 = int((a == 1).sum()), int((a == 0).sum())
    p = [_t(lang,
            f"De {core.cohort.n_initial} registros de la fuente de datos, {len(data)} participantes se incluyeron en el análisis: "
            f"{n1} iniciaron {lt} y {n0} iniciaron {lc}. El diagrama de flujo detalla el número de exclusiones en cada etapa.",
            f"Of {core.cohort.n_initial} records in the data source, {len(data)} participants were included in the analysis: "
            f"{n1} initiated {lt} and {n0} initiated {lc}. The flow diagram details the number excluded at each step.")]
    out.append((_t(lang, "Participantes", "Participants"), p))
    if adj is not None and adj.balance_summary:
        b = adj.balance_summary
        pos = adj.positivity
        psm = adj.matching is not None
        p = []
        if psm:
            mt = adj.matching
            p.append(_t(lang,
                        f"Se emparejaron {mt.n_treated_matched} de los {mt.n_treated} participantes que iniciaron {lt} "
                        f"({fmt(100 * mt.n_treated_matched / max(mt.n_treated, 1), 1)}%) con {mt.n_comparator_matched} participantes "
                        f"distintos que iniciaron {lc}" + (" (con reemplazo)." if mt.replace else ".")
                        + (f" {mt.n_treated_unmatched} tratados no tuvieron un comparador dentro del caliper y quedaron fuera del análisis "
                           "emparejado." if mt.n_treated_unmatched else ""),
                        f"{mt.n_treated_matched} of the {mt.n_treated} participants who initiated {lt} "
                        f"({fmt(100 * mt.n_treated_matched / max(mt.n_treated, 1), 1)}%) were matched to {mt.n_comparator_matched} distinct "
                        f"participants who initiated {lc}" + (" (with replacement)." if mt.replace else ".")
                        + (f" {mt.n_treated_unmatched} treated participants had no comparator within the caliper and were excluded from "
                           "the matched analysis." if mt.n_treated_unmatched else "")))
        after_es, after_en = ("Después del emparejamiento", "After matching") if psm else ("Después de la ponderación", "After weighting")
        p += [_t(lang,
                f"Antes del ajuste, la SMD absoluta máxima fue {fmt(b['max_smd_before'], 3)} y {b['n_imbalanced_before']} de "
                f"{b['n_items']} términos superaban {b['threshold']:g}. {after_es}, la SMD absoluta máxima fue "
                f"{fmt(b['max_smd_after'], 3)} y " + (f"{b['n_imbalanced_after']} términos superaban el umbral" if b['n_imbalanced_after'] else "ningún término superó el umbral")
                + (f" ({', '.join(b.get('imbalanced_after', []))})." if b['n_imbalanced_after'] else "."),
                f"Before adjustment, the maximum absolute SMD was {fmt(b['max_smd_before'], 3)} and {b['n_imbalanced_before']} of "
                f"{b['n_items']} terms exceeded {b['threshold']:g}. {after_en}, the maximum absolute SMD was {fmt(b['max_smd_after'], 3)} "
                + ("and " + (f"{b['n_imbalanced_after']} terms exceeded the threshold" if b['n_imbalanced_after'] else "no term exceeded the threshold"))
                + (f" ({', '.join(b.get('imbalanced_after', []))})." if b['n_imbalanced_after'] else "."))]
        wtxt = ("" if psm and not adj.matching.replace else
                (_t(lang, f" El peso máximo de un comparador fue {pos['max_weight']:g}.", f" The maximum weight of a comparator was "
                          f"{pos['max_weight']:g}.") if psm else None))
        if wtxt is not None:
            p.append(_t(lang,
                        f"La región de soporte común del propensity score fue [{fmt(pos['common_support_lower'], 3)}, "
                        f"{fmt(pos['common_support_upper'], 3)}] y {pos['n_outside_common_support']} participantes quedaron fuera de ella."
                        + wtxt,
                        f"The region of common support of the propensity score was [{fmt(pos['common_support_lower'], 3)}, "
                        f"{fmt(pos['common_support_upper'], 3)}] and {pos['n_outside_common_support']} participants fell outside it."
                        + wtxt))
        else:
            p.append(_t(lang,
                        f"La región de soporte común del propensity score fue [{fmt(pos['common_support_lower'], 3)}, "
                        f"{fmt(pos['common_support_upper'], 3)}] y {pos['n_outside_common_support']} participantes quedaron fuera de ella. "
                        f"El peso máximo fue {fmt(pos['max_weight'], 2)} y el tamaño muestral efectivo fue {fmt(pos['ess_treated'], 1)} en el "
                        f"grupo {lt} y {fmt(pos['ess_comparator'], 1)} en el grupo {lc}.",
                        f"The region of common support of the propensity score was [{fmt(pos['common_support_lower'], 3)}, "
                        f"{fmt(pos['common_support_upper'], 3)}] and {pos['n_outside_common_support']} participants fell outside it. The "
                        f"maximum weight was {fmt(pos['max_weight'], 2)} and the effective sample size was {fmt(pos['ess_treated'], 1)} in the "
                        f"{lt} group and {fmt(pos['ess_comparator'], 1)} in the {lc} group."))
        out.append((_t(lang, "Balance y positividad", "Balance and positivity"), p))
    if s is not None:
        fo = s.followup["Overall"]
        ev = s.events.set_index("strategy")
        p = [_t(lang,
                f"La mediana de seguimiento observado fue {fmt(fo['median_observed'], 1)} {u} (RIC {fmt(fo['q1_observed'], 1)} a "
                f"{fmt(fo['q3_observed'], 1)}) y la mediana de seguimiento potencial estimada por Kaplan-Meier inverso fue "
                f"{fmt(fo['reverse_km_median'], 1)} {u}. Se observaron {int(ev.loc[lt, 'events'])} eventos en el grupo {lt} y "
                f"{int(ev.loc[lc, 'events'])} en el grupo {lc}.",
                f"Median observed follow-up was {fmt(fo['median_observed'], 1)} {u} (IQR {fmt(fo['q1_observed'], 1)} to "
                f"{fmt(fo['q3_observed'], 1)}) and median potential follow-up estimated by reverse Kaplan-Meier was "
                f"{fmt(fo['reverse_km_median'], 1)} {u}. There were {int(ev.loc[lt, 'events'])} events in the {lt} group and "
                f"{int(ev.loc[lc, 'events'])} in the {lc} group.")]
        col = "median_survival_weighted" if s.weighted else "median_survival"
        lo_col = "median_weighted_lower" if s.weighted else "median_lower"
        hi_col = "median_weighted_upper" if s.weighted else "median_upper"
        w_txt = _t(lang, "ponderada " if s.weighted else "", "weighted " if s.weighted else "")
        if cfg.weighting.method == "matching":
            w_txt = _t(lang, "en la muestra emparejada ", "matched-sample ")
        p.append(_t(lang,
                    f"La mediana de supervivencia {w_txt}fue {_ci(lang, ev.loc[lt, col], ev.loc[lt, lo_col], ev.loc[lt, hi_col], 1)} {u} con "
                    f"{lt} y {_ci(lang, ev.loc[lc, col], ev.loc[lc, lo_col], ev.loc[lc, hi_col], 1)} {u} con {lc}. "
                    "Un valor NA indica que la curva o su banda de confianza no alcanzó el 50%.",
                    f"The {w_txt}median survival was {_ci(lang, ev.loc[lt, col], ev.loc[lt, lo_col], ev.loc[lt, hi_col], 1)} {u} with "
                    f"{lt} and {_ci(lang, ev.loc[lc, col], ev.loc[lc, lo_col], ev.loc[lc, hi_col], 1)} {u} with {lc}. "
                    "NA indicates that the curve or its confidence band did not reach 50%."))
        hr = s.hr()
        if hr:
            hu = s.cox_unweighted.hr("treatment")
            method = METHOD_LABELS[lang].get(cfg.weighting.method)
            txt = _t(lang,
                     f"Después del ajuste mediante {method}, el hazard ratio para {lt} frente a {lc} fue "
                     f"{_ci(lang, hr['HR'], hr['lower'], hr['upper'])}, {p_text(hr['p_value'])}; la estimación sin ajustar fue "
                     f"{_ci(lang, hu['HR'], hu['lower'], hu['upper'])}.",
                     f"After adjustment by {method}, the hazard ratio for {lt} versus {lc} was "
                     f"{_ci(lang, hr['HR'], hr['lower'], hr['upper'])}, {p_text(hr['p_value'])}; the unadjusted estimate was "
                     f"{_ci(lang, hu['HR'], hu['lower'], hu['upper'])}.")
            if res.bootstrap is not None:
                bc = res.bootstrap.ci("log_hr")
                if bc:
                    txt += _t(lang, f" El intervalo bootstrap por percentiles fue {fmt(bc['exp_lower'])} a {fmt(bc['exp_upper'])} "
                                    f"({res.bootstrap.n_successful} réplicas válidas de {res.bootstrap.n_requested}).",
                              f" The percentile bootstrap interval was {fmt(bc['exp_lower'])} to {fmt(bc['exp_upper'])} "
                              f"({res.bootstrap.n_successful} valid replicates of {res.bootstrap.n_requested}).")
            p.append(txt)
        if s.ph is not None:
            p.append(_t(lang,
                        f"La prueba de Grambsch y Therneau para el supuesto de riesgos proporcionales tuvo un valor global de {p_text(s.ph.global_p)}"
                        + ("; los residuos sugieren que el hazard ratio varió durante el seguimiento." if s.ph.global_p < cfg.thresholds.ph_alpha
                           else "; no se observó evidencia clara en contra del supuesto, lo que no demuestra que se cumpla."),
                        f"The Grambsch and Therneau test for proportional hazards had a global {p_text(s.ph.global_p)}"
                        + ("; the residuals suggest that the hazard ratio changed during follow-up." if s.ph.global_p < cfg.thresholds.ph_alpha
                           else "; there was no clear evidence against the assumption, which does not demonstrate that it holds.")))
        for r in s.rmst:
            txt = _t(lang,
                     f"Hasta τ = {r.tau:g} {u}, el RMST fue {_ci(lang, r.rmst_treated.rmst, r.rmst_treated.lower, r.rmst_treated.upper)} {u} "
                     f"con {lt} y {_ci(lang, r.rmst_comparator.rmst, r.rmst_comparator.lower, r.rmst_comparator.upper)} {u} con {lc}; "
                     f"la diferencia fue {_ci(lang, r.difference, r.lower, r.upper)} {u}.",
                     f"Up to τ = {r.tau:g} {u}, the RMST was {_ci(lang, r.rmst_treated.rmst, r.rmst_treated.lower, r.rmst_treated.upper)} {u} "
                     f"with {lt} and {_ci(lang, r.rmst_comparator.rmst, r.rmst_comparator.lower, r.rmst_comparator.upper)} {u} with {lc}; "
                     f"the difference was {_ci(lang, r.difference, r.lower, r.upper)} {u}.")
            if res.bootstrap is not None:
                bc = res.bootstrap.ci(f"rmst_diff_{r.tau:g}")
                if bc:
                    txt += _t(lang, f" Intervalo bootstrap: {fmt(bc['lower'])} a {fmt(bc['upper'])}.",
                              f" Bootstrap interval: {fmt(bc['lower'])} to {fmt(bc['upper'])}.")
            p.append(txt)
        out.append((_t(lang, "Desenlace", "Outcome"), p))
    if core.point is not None:
        e = core.point.weighted
        if core.point.kind == "binary":
            p = [_t(lang,
                    f"El riesgo ponderado fue {fmt(100 * e.risk_treated, 1)}% con {lt} y {fmt(100 * e.risk_comparator, 1)}% con {lc}; "
                    f"diferencia de riesgos {_ci(lang, e.rd * 100, e.rd_lower * 100, e.rd_upper * 100, 1)} puntos porcentuales, "
                    f"razón de riesgos {_ci(lang, e.rr, e.rr_lower, e.rr_upper)} y odds ratio {_ci(lang, e.or_, e.or_lower, e.or_upper)}.",
                    f"The weighted risk was {fmt(100 * e.risk_treated, 1)}% with {lt} and {fmt(100 * e.risk_comparator, 1)}% with {lc}; "
                    f"risk difference {_ci(lang, e.rd * 100, e.rd_lower * 100, e.rd_upper * 100, 1)} percentage points, risk ratio "
                    f"{_ci(lang, e.rr, e.rr_lower, e.rr_upper)} and odds ratio {_ci(lang, e.or_, e.or_lower, e.or_upper)}.")]
        else:
            p = [_t(lang, f"La media ponderada fue {fmt(e.mean_treated)} con {lt} y {fmt(e.mean_comparator)} con {lc}; diferencia "
                          f"{_ci(lang, e.difference, e.lower, e.upper)}.",
                    f"The weighted mean was {fmt(e.mean_treated)} with {lt} and {fmt(e.mean_comparator)} with {lc}; difference "
                    f"{_ci(lang, e.difference, e.lower, e.upper)}.")]
        out.append((_t(lang, "Desenlace", "Outcome"), p))
    if res.sensitivity is not None and "HR" in res.sensitivity:
        sens = res.sensitivity[res.sensitivity["type"] != "primary"]
        main = sens[~sens["exploratory"].fillna(False).astype(bool)]
        hrs = main["HR"].dropna()
        if len(hrs):
            p = [_t(lang,
                    f"En los {len(hrs)} análisis de sensibilidad no exploratorios, los hazard ratios oscilaron entre {fmt(hrs.min())} y "
                    f"{fmt(hrs.max())}. Los análisis de subgrupos se presentan como exploratorios en la tabla correspondiente.",
                    f"Across the {len(hrs)} non-exploratory sensitivity analyses, hazard ratios ranged from {fmt(hrs.min())} to "
                    f"{fmt(hrs.max())}. Subgroup analyses are presented as exploratory in the corresponding table.")]
            out.append((_t(lang, "Análisis de sensibilidad", "Sensitivity analyses"), p))
    return out


def results_extra(res, lang: str) -> list[tuple[str, list[str]]]:
    """Results of the center analyses and of the multiverse."""
    out = []
    ce = getattr(res, "center_effects", None)
    if ce is not None and len(ce.table):
        est = ce.table[ce.table["estimable"]]
        p = []
        if len(est):
            p.append(_t(lang,
                        f"El hazard ratio pudo estimarse en {len(est)} de {len(ce.table)} centros y osciló entre {fmt(est['HR'].min())} y "
                        f"{fmt(est['HR'].max())}.",
                        f"The hazard ratio could be estimated in {len(est)} of {len(ce.table)} centers and ranged from "
                        f"{fmt(est['HR'].min())} to {fmt(est['HR'].max())}."))
        if ce.stratified:
            s = ce.stratified
            p.append(_t(lang, f"El hazard ratio del modelo de Cox estratificado por centro fue {_ci(lang, s['HR'], s['lower'], s['upper'])}.",
                        f"The hazard ratio from the Cox model stratified by center was {_ci(lang, s['HR'], s['lower'], s['upper'])}."))
        h, it = ce.heterogeneity, ce.interaction
        if h.get("k", 0) >= 2:
            p.append(_t(lang,
                        f"La heterogeneidad entre centros fue Q = {fmt(h['Q'])} ({h['df']} grados de libertad; {p_text(h['p_value'])}) "
                        f"con I² = {fmt(h['I2'], 0)}%; la prueba de interacción tratamiento × centro tuvo {p_text(it.get('p_value'))}. "
                        "Con pocos centros estas pruebas tienen baja potencia, por lo que la ausencia de significación no demuestra "
                        "homogeneidad.",
                        f"Heterogeneity between centers was Q = {fmt(h['Q'])} ({h['df']} degrees of freedom; {p_text(h['p_value'])}) with "
                        f"I² = {fmt(h['I2'], 0)}%; the treatment by center interaction test had {p_text(it.get('p_value'))}. With few "
                        "centers these tests have low power, so a non-significant result does not demonstrate homogeneity."))
        if p:
            out.append((_t(lang, "Análisis por centro", "Analyses by center"), p))
    mv = getattr(res, "multiverse", None)
    if mv is not None and mv.summary.get("n_estimable"):
        s = mv.summary
        p = [_t(lang,
                f"Se analizaron {s['n_specifications']} especificaciones, de las cuales {s['n_estimable']} fueron estimables. La mediana "
                f"del hazard ratio fue {fmt(s['hr_median'])} (rango intercuartílico {fmt(s['hr_q1'])} a {fmt(s['hr_q3'])}; rango "
                f"{fmt(s['hr_min'])} a {fmt(s['hr_max'])}). El hazard ratio fue menor que 1 en el {fmt(s['pct_hr_below_1'], 0)}% de las "
                f"especificaciones; el intervalo de confianza quedó completamente por debajo de 1 en el {fmt(s['pct_ci_below_1'], 0)}%, "
                f"por encima de 1 en el {fmt(s['pct_ci_above_1'], 0)}% e incluyó el 1 en el {fmt(s['pct_ci_includes_1'], 0)}%.",
                f"{s['n_specifications']} specifications were analysed, of which {s['n_estimable']} were estimable. The median hazard ratio "
                f"was {fmt(s['hr_median'])} (interquartile range {fmt(s['hr_q1'])} to {fmt(s['hr_q3'])}; range {fmt(s['hr_min'])} to "
                f"{fmt(s['hr_max'])}). The hazard ratio was below 1 in {fmt(s['pct_hr_below_1'], 0)}% of specifications; the confidence "
                f"interval lay entirely below 1 in {fmt(s['pct_ci_below_1'], 0)}%, above 1 in {fmt(s['pct_ci_above_1'], 0)}% and "
                f"included 1 in {fmt(s['pct_ci_includes_1'], 0)}%.")]
        if "variance_ratio" in s:
            p.append(_t(lang,
                        f"La varianza de los log hazard ratios atribuible a las decisiones de especificación fue {fmt(s['variance_ratio'])} "
                        "veces la varianza muestral promedio de cada estimación.",
                        f"The variance of log hazard ratios due to specification choices was {fmt(s['variance_ratio'])} times the average "
                        "sampling variance of each estimate."))
        if "primary_percentile" in s:
            p.append(_t(lang, f"El análisis principal se ubicó en el percentil {fmt(s['primary_percentile'], 0)} de la curva de especificación.",
                        f"The primary analysis was at the {fmt(s['primary_percentile'], 0)}th percentile of the specification curve."))
        out.append((_t(lang, "Multiverso de ensayos objetivo", "Multiverse of target trials"), p))
    return out


def interpretation(res, lang: str) -> list[str]:
    cfg = res.config
    core = res.core
    lt, lc = _labels(cfg)
    u = UNITS[lang][cfg.outcome.time_unit]
    method = METHOD_LABELS[lang].get(cfg.weighting.method)
    paras = []
    s = core.survival
    issues = res.validation.issues
    codes = {i.code for i in issues}
    if s is not None and s.cox is not None:
        hr = s.hr()
        includes_null = hr["lower"] <= 1 <= hr["upper"]
        outcome = cfg.outcome.description or cfg.outcome.name or _t(lang, "desenlace", "outcome")
        if includes_null:
            paras.append(_t(lang,
                            f"Después del ajuste mediante {method}, la estimación del hazard ratio para {lt} frente a {lc} fue "
                            f"{fmt(hr['HR'])} (IC 95%: {fmt(hr['lower'])} a {fmt(hr['upper'])}), un intervalo que incluyó el valor nulo. "
                            f"Los datos son compatibles con efectos que van desde una reducción del {fmt(100 * (1 - hr['lower']), 0)}% hasta "
                            f"un aumento del {fmt(100 * (hr['upper'] - 1), 0)}% del hazard, por lo que no permiten concluir una diferencia "
                            "entre las estrategias; esto tampoco demuestra que sean equivalentes.",
                            f"After adjustment by {method}, the estimated hazard ratio for {lt} versus {lc} was {fmt(hr['HR'])} "
                            f"(95% CI {fmt(hr['lower'])} to {fmt(hr['upper'])}), an interval that included the null value. The data are "
                            f"compatible with effects ranging from a {fmt(100 * (1 - hr['lower']), 0)}% reduction to a "
                            f"{fmt(100 * (hr['upper'] - 1), 0)}% increase in the hazard, so they do not allow a difference between strategies "
                            "to be concluded; nor do they show that the strategies are equivalent."))
        else:
            direction = _t(lang, "menor" if hr["HR"] < 1 else "mayor", "lower" if hr["HR"] < 1 else "higher")
            paras.append(_t(lang,
                            f"Después del ajuste mediante {method}, la estimación del efecto fue un hazard ratio de {fmt(hr['HR'])} "
                            f"(IC 95%: {fmt(hr['lower'])} a {fmt(hr['upper'])}) para {lt} frente a {lc}, compatible con un {direction} "
                            f"hazard del evento ({outcome}) en el grupo {lt} durante el seguimiento.",
                            f"After adjustment by {method}, the effect estimate was a hazard ratio of {fmt(hr['HR'])} "
                            f"(95% CI {fmt(hr['lower'])} to {fmt(hr['upper'])}) for {lt} versus {lc}, compatible with a {direction} hazard "
                            f"of the event ({outcome}) in the {lt} group during follow-up."))
        rm = s.primary_rmst(cfg.horizon.primary_tau)
        if rm is not None:
            sign = _t(lang, "más" if rm.difference > 0 else "menos", "more" if rm.difference > 0 else "less")
            paras.append(_t(lang,
                            f"En términos absolutos, la diferencia de RMST indica que, dentro de los primeros {rm.tau:g} {u}, los "
                            f"participantes de la estrategia {lt} permanecieron en promedio {fmt(abs(rm.difference))} {u} {sign} libres del "
                            f"evento que los de la estrategia {lc} (IC 95%: {fmt(rm.lower)} a {fmt(rm.upper)}).",
                            f"In absolute terms, the RMST difference indicates that, within the first {rm.tau:g} {u}, participants in the "
                            f"{lt} strategy remained on average {fmt(abs(rm.difference))} {u} {sign} event-free than those in the {lc} "
                            f"strategy (95% CI {fmt(rm.lower)} to {fmt(rm.upper)})."))
            if rm.lower <= 0 <= rm.upper:
                paras[-1] += _t(lang, " El intervalo incluyó la ausencia de diferencia.", " The interval included no difference.")
        if "PH_VIOLATION" in codes:
            paras.append(_t(lang,
                            "Hubo evidencia de riesgos no proporcionales; el hazard ratio debe entenderse como un promedio ponderado de "
                            "efectos que cambian en el tiempo, y las curvas de supervivencia y el RMST ofrecen una descripción más directa "
                            "del contraste.",
                            "There was evidence of non-proportional hazards; the hazard ratio should be read as a weighted average of effects "
                            "that change over time, and the survival curves and RMST provide a more direct description of the contrast."))
    if core.point is not None:
        e = core.point.weighted
        if core.point.kind == "binary":
            paras.append(_t(lang, f"Después del ajuste mediante {method}, la diferencia de riesgos fue {fmt(100 * e.rd, 1)} puntos porcentuales "
                                  f"(IC 95%: {fmt(100 * e.rd_lower, 1)} a {fmt(100 * e.rd_upper, 1)}).",
                            f"After adjustment by {method}, the risk difference was {fmt(100 * e.rd, 1)} percentage points "
                            f"(95% CI {fmt(100 * e.rd_lower, 1)} to {fmt(100 * e.rd_upper, 1)})."))
        else:
            paras.append(_t(lang, f"Después del ajuste mediante {method}, la diferencia de medias fue {_ci(lang, e.difference, e.lower, e.upper)}.",
                            f"After adjustment by {method}, the difference in means was {_ci(lang, e.difference, e.lower, e.upper)}."))
    mv = getattr(res, "multiverse", None)
    if mv is not None and mv.summary.get("n_estimable"):
        sm = mv.summary
        consistent = max(sm["pct_ci_below_1"], sm["pct_ci_above_1"]) >= 95
        all_null = sm["pct_ci_includes_1"] >= 95
        shared = _t(lang, " Esta estabilidad se refiere solo a las decisiones incluidas en el multiverso y no protege frente a sesgos "
                          "compartidos por todas ellas, como la confusión no medida.",
                    " This stability refers only to the decisions included in the multiverse and does not protect against biases shared "
                    "by all of them, such as unmeasured confounding.")
        if consistent:
            tail = _t(lang, ", con intervalos de confianza que excluyeron el valor nulo en el mismo sentido en prácticamente todas las "
                            "especificaciones evaluadas." + shared,
                      ", with confidence intervals excluding the null value in the same direction in practically all the specifications "
                      "evaluated." + shared)
        elif all_null:
            tail = _t(lang, ", y el intervalo de confianza incluyó el valor nulo en prácticamente todas las especificaciones, de modo que "
                            "ninguna de las decisiones evaluadas permitió concluir una diferencia entre las estrategias.",
                      ", and the confidence interval included the null value in practically all specifications, so none of the decisions "
                      "evaluated allowed a difference between strategies to be concluded.")
        else:
            tail = _t(lang, ", y la conclusión dependió de decisiones metodológicas defendibles, por lo que el resultado del análisis "
                            "principal debe interpretarse con cautela adicional.",
                      ", and the conclusion depended on defensible methodological decisions, so the primary result should be "
                      "interpreted with additional caution.")
        paras.append(_t(lang, f"En el multiverso de ensayos objetivo, los hazard ratios variaron entre {fmt(sm['hr_min'])} y "
                              f"{fmt(sm['hr_max'])}", f"In the multiverse of target trials, hazard ratios ranged from {fmt(sm['hr_min'])} "
                              f"to {fmt(sm['hr_max'])}") + tail)
    caveats = []
    if "CENTER_HETEROGENEITY" in {i.code for i in getattr(res, "sensitivity_issues", [])}:
        caveats.append(_t(lang, "hubo indicios de heterogeneidad del efecto entre centros",
                          "there were signs of heterogeneity of the effect between centers"))
    if "BAL_INSUFFICIENT" in codes:
        caveats.append(_t(lang, "persistió desbalance en algunas covariables después del ajuste",
                          "some covariates remained imbalanced after adjustment"))
    if "PSM_REUSED_COMPARATORS" in codes:
        caveats.append(_t(lang, "con el emparejamiento con reemplazo, unos pocos comparadores representaron a muchos tratados",
                          "with matching with replacement, a few comparators represented many treated participants"))
    if "PSM_UNMATCHED_TREATED" in codes:
        caveats.append(_t(lang, "no todos los tratados encontraron un comparador, por lo que la estimación se refiere a los tratados "
                                "emparejados", "not every treated participant found a comparator, so the estimate refers to the matched "
                                "treated participants"))
    adj = core.adjustment
    if "POS_NO_COMMON_SUPPORT" in codes and adj is not None:
        k = adj.positivity.get("n_outside_common_support", 0)
        caveats.append(_t(lang, f"{k} participantes quedaron fuera de la región de soporte común del propensity score",
                          f"{k} participants fell outside the region of common support of the propensity score"))
    if "POS_PS_NEAR_0_1" in codes:
        caveats.append(_t(lang, "algunos propensity scores fueron cercanos a 0 o a 1, lo que sugiere problemas de positividad",
                          "some propensity scores were close to 0 or 1, suggesting positivity problems"))
    if codes & {"POS_EXTREME_WEIGHTS", "POS_LOW_ESS"}:
        caveats.append(_t(lang, "algunos pesos fueron influyentes y redujeron el tamaño muestral efectivo",
                          "some weights were influential and reduced the effective sample size"))
    if "PS_COMPLETE_CASE" in codes:
        caveats.append(_t(lang, "el análisis se restringió a casos completos", "the analysis was restricted to complete cases"))
    if caveats:
        paras.append(_t(lang, "Estas estimaciones deben interpretarse considerando que " + "; ".join(caveats) + ".",
                        "These estimates should be interpreted considering that " + "; ".join(caveats) + "."))
    paras.append(_t(lang,
                    "La interpretación causal de los resultados depende de que se cumplan los supuestos de intercambiabilidad condicional, "
                    "positividad, consistencia, especificación correcta del modelo y censura no informativa. Al tratarse de datos "
                    "observacionales, no puede descartarse la confusión residual por variables no medidas o medidas con error, por lo que "
                    "las estimaciones deben entenderse como la mejor aproximación disponible al efecto del ensayo objetivo bajo dichos supuestos "
                    "y no como una demostración de causalidad.",
                    "A causal interpretation of the results depends on conditional exchangeability, positivity, consistency, correct model "
                    "specification and non-informative censoring. Because the data are observational, residual confounding by unmeasured or "
                    "mismeasured variables cannot be ruled out, so the estimates should be understood as the best available approximation to "
                    "the effect in the target trial under those assumptions, not as a demonstration of causation."))
    return paras
