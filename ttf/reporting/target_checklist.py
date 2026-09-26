"""TARGET reporting checklist (Cashin et al., JAMA 2025;334(12):1084-93).

TARGET (TrAnsparent ReportinG of observational studies Emulating a Target
trial) is the reporting guideline for observational studies that explicitly
emulate a parallel-group, individually randomized target trial with
adjustment for baseline confounders, which is the design implemented by TTF.
The checklist has 21 items (with sub-items) in six sections.

For each item the automated report states whether it is fulfilled by the
generated material, partially fulfilled, or not fulfilled because it requires
information that only the investigators can provide, together with the
specific change needed.
"""

from __future__ import annotations

import pandas as pd

YES = {"es": "Cumple", "en": "Fulfilled"}
PARTIAL = {"es": "Cumple parcialmente", "en": "Partially fulfilled"}
NO = {"es": "No cumple", "en": "Not fulfilled"}
NA = {"es": "No aplica", "en": "Not applicable"}

# (id, section, item text as worded in the TARGET statement)
ITEMS = [
    ("1a", "Abstract", "Identify that the study attempts to emulate a target trial using observational data. State the study objectives and briefly summarize the specified target trial."),
    ("1b", "Abstract", "Report the data sources used for emulation."),
    ("1c", "Abstract", "Summarize key assumptions, statistical methods, findings and conclusions."),
    ("2", "Introduction", "Describe the scientific background of the study and the gap in knowledge."),
    ("3", "Introduction", "Summarize the causal question."),
    ("4", "Introduction", "Describe the rationale for emulating a target trial with the available data. Cite randomized trials informing the design of the target trial if applicable."),
    ("5", "Methods", "Cite the data sources used for the analyses and for each one describe the following: original purpose, type, the geographic locations, setting and time-period. If relevant, describe how the data were linked or pooled."),
    ("6a", "Methods: target trial specification", "Describe the eligibility criteria."),
    ("6b", "Methods: target trial specification", "Describe the treatment strategies that would be compared."),
    ("6c", "Methods: target trial specification", "Report that eligible individuals would be randomly assigned to treatment strategies and may be aware of their treatment allocation."),
    ("6d", "Methods: target trial specification", "Clarify that follow-up would start at time of assignment to the treatment strategies. Specify when follow-up would end."),
    ("6e", "Methods: target trial specification", "Describe the outcomes."),
    ("6f", "Methods: target trial specification", "Describe the causal contrasts of interest, including effect measures."),
    ("6g", "Methods: target trial specification", "Describe assumptions that would be made to identify each causal estimand. Describe the variables, if any, related to these assumptions."),
    ("6h", "Methods: target trial specification", "For each causal estimand, describe the data analysis procedures and any associated statistical modelling assumptions, including approaches for handling missing data."),
    ("7a", "Methods: target trial emulation", "Describe how the eligibility criteria were operationalized with the data."),
    ("7b", "Methods: target trial emulation", "Describe how the treatment strategies were operationalized with the data."),
    ("7c", "Methods: target trial emulation", "Describe how assignment to treatment strategies was operationalized with the data."),
    ("7d", "Methods: target trial emulation", "Clarify that follow-up starts at the time individuals were assigned to the treatment strategies. Describe how the end of follow-up was operationalized with the data."),
    ("7e", "Methods: target trial emulation", "Describe how the outcomes were operationalized with the data."),
    ("7f", "Methods: target trial emulation", "Describe how the causal contrasts were operationalized with the data, including effect measures."),
    ("7g(i)", "Methods: target trial emulation", "For each causal estimand, describe assumptions made to identify it, including assumptions regarding baseline confounding due to lack of randomization."),
    ("7g(ii)", "Methods: target trial emulation", "Describe how the variables related to these assumptions were operationalized with the data."),
    ("7h(i)", "Methods: target trial emulation", "For each causal estimand, describe the data analysis procedures and any associated statistical modelling assumptions, including approaches for handling missing data."),
    ("7h(ii)", "Methods: target trial emulation", "For each causal estimand, describe any additional analyses conducted to assess the sensitivity of the results to the choice of operationalizations, assumptions and analysis."),
    ("8", "Results", "Report numbers of individuals assessed for eligibility, eligible, and assigned to each treatment strategy. A flow diagram is strongly recommended."),
    ("9", "Results", "Describe the distribution of characteristics of individuals at baseline, by treatment strategy."),
    ("10", "Results", "Summarize length of follow-up and describe reasons for end of follow-up for each treatment strategy and causal contrast."),
    ("11", "Results", "Describe the frequency of missing data in all variables, by treatment strategy when applicable."),
    ("12", "Results", "Describe the frequency or distribution of each outcome, by treatment strategy."),
    ("13", "Results", "Report the effect estimates for each causal contrast with corresponding measures of precision, including both absolute and relative measures of effect when applicable."),
    ("14", "Results", "Report results of all analyses to assess the sensitivity of the estimates to choices in operationalization, assumptions and analysis."),
    ("15", "Discussion", "Provide an interpretation of the key findings."),
    ("16", "Discussion", "Discuss the limitations of the study considering differences between the target trial and its emulation and the plausibility of assumptions, including assumptions regarding baseline confounding due to lack of randomization."),
    ("17", "Other information", "Ethical approval."),
    ("18", "Other information", "Study registration."),
    ("19", "Other information", "Sharing of study data, analytic code and other materials."),
    ("20", "Other information", "Funding sources."),
    ("21", "Other information", "Conflicts of interest."),
]


def _t(lang, es, en):
    return es if lang == "es" else en


def checklist(res, lang: str = "es") -> pd.DataFrame:
    cfg = res.config
    s = res.core.survival
    has_sens = res.sensitivity is not None and len(res.sensitivity) > 1
    covs = cfg.covariates.covariates
    all_rationale = bool(covs) and all(c.rationale for c in covs)
    trt_detail = bool(cfg.treatment.description and cfg.treatment.comparator_description)
    rows = []

    def add(item_id, status, where, action):
        sec, text = next((s_, t_) for i_, s_, t_ in ITEMS if i_ == item_id)
        rows.append({"Item": item_id, "Section": sec, "Recommendation (TARGET)": text,
                     _t(lang, "Estado", "Status"): status[lang],
                     _t(lang, "Ubicación en el informe", "Location in the report"): where,
                     _t(lang, "Modificación necesaria", "Required change"): action})

    add("1a", PARTIAL, _t(lang, "Resumen del protocolo", "Protocol summary"),
        _t(lang, "Redactar el resumen indicando que se trata de una emulación de un ensayo objetivo con datos observacionales, sin usar "
                 "expresiones como 'ensayo emulado', e incluir un resumen del protocolo (tabla de especificación y emulación).",
           "Write the abstract stating that the study emulates a target trial with observational data, avoiding terms such as "
           "'emulated trial', and summarize the protocol (specification and emulation table)."))
    add("1b", PARTIAL if cfg.report.data_source_description else NO, _t(lang, "Métodos: diseño y fuente de datos", "Methods: design and data source"),
        _t(lang, "Indicar en el resumen la fuente de datos y que la asignación no fue aleatoria.",
           "State the data source in the abstract and that allocation was not random."))
    add("1c", PARTIAL, _t(lang, "Métodos, resultados e interpretación", "Methods, results and interpretation"),
        _t(lang, "Sintetizar en el resumen los supuestos de identificación, el método de ajuste, las estimaciones con su precisión y la conclusión.",
           "Summarize in the abstract the identifying assumptions, adjustment method, estimates with precision and conclusion."))
    add("2", NO, "-", _t(lang, "Redactar los antecedentes y la brecha de conocimiento con referencias pertinentes.",
                          "Write the background and knowledge gap with relevant references."))
    add("3", YES, _t(lang, "Tabla de especificación y emulación del protocolo", "Protocol specification and emulation table"),
        _t(lang, "Ninguna; reproducir la pregunta causal en la introducción.", "None; restate the causal question in the introduction."))
    add("4", PARTIAL if cfg.report.target_trial_rationale else NO, "-",
        _t(lang, "Justificar por qué la pregunta puede abordarse emulando un ensayo objetivo con estos datos y citar los ensayos aleatorizados que informaron el diseño.",
           "Justify why the question can be addressed by emulating a target trial with these data and cite randomized trials that informed the design."))
    add("5", PARTIAL if cfg.report.data_source_description else NO, _t(lang, "Métodos: diseño y fuente de datos", "Methods: design and data source"),
        _t(lang, "Describir el propósito original, el tipo de fuente, la ubicación geográfica, el ámbito asistencial, el periodo y la eventual vinculación de bases.",
           "Describe the original purpose, type, geographic location, setting, time period and any linkage of the data sources."))
    add("6a", YES, _t(lang, "Métodos: criterios de elegibilidad", "Methods: eligibility criteria"), _t(lang, "Ninguna.", "None."))
    add("6b", YES if trt_detail else PARTIAL, _t(lang, "Métodos: estrategias de tratamiento", "Methods: treatment strategies"),
        _t(lang, "Detallar dosis, vía, duración, reglas de inicio y suspensión, tratamientos concomitantes permitidos y qué constituye la estrategia comparadora.",
           "Detail dose, route, duration, initiation and discontinuation rules, allowed concomitant treatments and what constitutes the comparator strategy."))
    add("6c", YES, _t(lang, "Métodos: estrategias de tratamiento y asignación", "Methods: treatment strategies and assignment"), _t(lang, "Ninguna.", "None."))
    add("6d", YES, _t(lang, "Métodos: tiempo cero y seguimiento", "Methods: time zero and follow-up"), _t(lang, "Ninguna.", "None."))
    add("6e", YES if cfg.outcome.description else PARTIAL, _t(lang, "Métodos: desenlace", "Methods: outcome"),
        _t(lang, "Describir cómo y cuándo se mediría el desenlace en el ensayo objetivo.", "Describe how and when the outcome would be measured in the target trial."))
    add("6f", YES, _t(lang, "Métodos: contraste causal y estimando", "Methods: causal contrast and estimand"),
        _t(lang, "Si existen eventos competitivos, indicar cómo se incorporan al contraste.", "If competing events exist, state how they are incorporated into the contrast."))
    add("6g", YES, _t(lang, "Métodos: contraste causal, estimando y supuestos", "Methods: causal contrast, estimand and assumptions"), _t(lang, "Ninguna.", "None."))
    add("6h", YES, _t(lang, "Métodos: análisis del desenlace", "Methods: outcome analysis"), _t(lang, "Ninguna.", "None."))
    add("7a", PARTIAL, _t(lang, "Métodos: criterios de elegibilidad; diagrama de flujo", "Methods: eligibility criteria; flow diagram"),
        _t(lang, "Indicar los códigos, algoritmos o fuentes con que se determinó cada criterio y las discrepancias con el ensayo objetivo.",
           "Report the codes, algorithms or sources used to ascertain each criterion and discrepancies with the target trial."))
    add("7b", PARTIAL, _t(lang, "Métodos: estrategias de tratamiento", "Methods: treatment strategies"),
        _t(lang, "Especificar cómo se identificó el tratamiento en los datos (códigos, diccionarios, registros de dispensación).",
           "Specify how treatment was identified in the data (codes, dictionaries, dispensing records)."))
    add("7c", YES, _t(lang, "Métodos: estrategias de tratamiento y asignación", "Methods: treatment strategies and assignment"), _t(lang, "Ninguna.", "None."))
    add("7d", YES, _t(lang, "Métodos: tiempo cero y seguimiento; tabla de censura", "Methods: time zero and follow-up; censoring table"),
        _t(lang, "Describir cómo se verificaron las fuentes de fin de seguimiento (por ejemplo, registro de defunciones).",
           "Describe how end-of-follow-up sources were ascertained (for example, death registry)."))
    add("7e", PARTIAL, _t(lang, "Métodos: desenlace", "Methods: outcome"),
        _t(lang, "Describir los códigos o algoritmos y cualquier validación del desenlace.", "Describe codes or algorithms and any validation of the outcome."))
    add("7f", YES, _t(lang, "Métodos: contraste causal y estimando", "Methods: causal contrast and estimand"), _t(lang, "Ninguna.", "None."))
    add("7g(i)", YES if all_rationale else PARTIAL, _t(lang, "Métodos: covariables basales", "Methods: baseline covariates"),
        _t(lang, "Justificar la elección de cada covariable como factor de confusión (por ejemplo, mediante un diagrama causal).",
           "Justify the choice of each covariate as a confounder (for example, with a causal diagram)."))
    add("7g(ii)", PARTIAL, _t(lang, "Métodos: covariables basales; tabla 1", "Methods: baseline covariates; table 1"),
        _t(lang, "Describir la definición y la ventana de medición de cada covariable en los datos.",
           "Describe the definition and measurement window of each covariate in the data."))
    add("7h(i)", YES, _t(lang, "Métodos: ponderación, diagnóstico y análisis; software", "Methods: weighting, diagnostics and analysis; software"),
        _t(lang, "Ninguna.", "None."))
    has_mv = getattr(res, "multiverse", None) is not None
    has_sens = has_sens or has_mv
    mv_loc = _t(lang, "; multiverso de ensayos objetivo", "; multiverse of target trials") if has_mv else ""
    add("7h(ii)", YES if has_sens else NO, _t(lang, "Métodos: análisis de sensibilidad", "Methods: sensitivity analyses") + mv_loc,
        _t(lang, "Ninguna." if has_sens else "Definir y ejecutar análisis de sensibilidad (módulo Sensitivity analyses).",
           "None." if has_sens else "Define and run sensitivity analyses (Sensitivity analyses module)."))
    add("8", YES, _t(lang, "Resultados: participantes; diagrama de flujo", "Results: participants; flow diagram"), _t(lang, "Ninguna.", "None."))
    add("9", YES, _t(lang, "Tabla 1 (sin ponderar y ponderada)", "Table 1 (unweighted and weighted)"), _t(lang, "Ninguna.", "None."))
    add("10", YES if s is not None else NA, _t(lang, "Resultados: seguimiento; tabla de censura", "Results: follow-up; censoring table"), _t(lang, "Ninguna.", "None."))
    add("11", YES, _t(lang, "Tabla de datos faltantes", "Missing data table"), _t(lang, "Ninguna.", "None."))
    add("12", YES, _t(lang, "Resultados: desenlace; curvas de Kaplan-Meier; probabilidades de supervivencia", "Results: outcome; Kaplan-Meier curves; survival probabilities"),
        _t(lang, "Ninguna.", "None."))
    add("13", YES, _t(lang, "Resultados: hazard ratio y diferencia de RMST", "Results: hazard ratio and RMST difference"), _t(lang, "Ninguna.", "None."))
    add("14", YES if has_sens else NO, _t(lang, "Tabla y figura de sensibilidad", "Sensitivity table and figure")
        + (_t(lang, "; curva de especificación", "; specification curve") if has_mv else ""),
        _t(lang, "Ninguna." if has_sens else "Informar los resultados de los análisis de sensibilidad.", "None." if has_sens else "Report sensitivity analysis results."))
    add("15", PARTIAL, _t(lang, "Interpretación", "Interpretation"),
        _t(lang, "Contextualizar los hallazgos con la evidencia previa y su relevancia clínica.", "Place the findings in the context of prior evidence and clinical relevance."))
    add("16", PARTIAL, _t(lang, "Interpretación; validación del análisis", "Interpretation; analysis validation"),
        _t(lang, "Discutir las diferencias entre el ensayo objetivo y su emulación, la plausibilidad de ausencia de confusión no medida y las fuentes de sesgo de medición y selección.",
           "Discuss differences between the target trial and its emulation, the plausibility of no unmeasured confounding and sources of measurement and selection bias."))
    add("17", NO, "-", _t(lang, "Informar la aprobación ética y la exención de consentimiento, si corresponde.", "Report ethical approval and waiver of consent, if applicable."))
    add("18", NO, "-", _t(lang, "Informar el registro del protocolo (por ejemplo, OSF, ClinicalTrials.gov, EU PAS).", "Report protocol registration (for example OSF, ClinicalTrials.gov, EU PAS)."))
    add("19", PARTIAL, _t(lang, "Anexo de reproducibilidad; scripts exportados", "Reproducibility appendix; exported scripts"),
        _t(lang, "Declarar la disponibilidad de los datos y del código (los scripts de R, Python y Stata generados pueden compartirse).",
           "State data and code availability (the generated R, Python and Stata scripts can be shared)."))
    add("20", NO, "-", _t(lang, "Declarar las fuentes de financiamiento.", "Declare funding sources."))
    add("21", NO, "-", _t(lang, "Declarar los conflictos de interés.", "Declare conflicts of interest."))
    return pd.DataFrame(rows)
