"""Bilingual text (English / Spanish) for messages produced by the analysis engine and shown by the interface.

Engine messages are English strings that carry their Spanish translation (:class:`Text`). Code that
compares or logs them keeps working with plain strings, and the interface or the report choose the
language when the text is displayed (:func:`loc`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

LANGUAGES = {"es": "Español", "en": "English"}
DEFAULT_LANGUAGE = "es"


class Text(str):
    """An English string that carries its Spanish translation in ``.es``."""

    es: str

    def __new__(cls, en: str, es: str | None = None) -> Text:
        obj = super().__new__(cls, en)
        obj.es = en if es is None else str(es)
        return obj

    def __reduce__(self):
        return (Text, (str(self), self.es))

    def get(self, lang: str) -> str:
        return self.es if lang == "es" else str(self)


def tr(en: str, es: str) -> Text:
    """English text with its Spanish translation."""
    return Text(en, es)


def loc(value: Any, lang: str) -> Any:
    """The text in ``lang`` (plain strings and other values are returned unchanged)."""
    if isinstance(value, Text):
        return value.get(lang)
    return value


def join(sep: str, parts: Iterable[Any]) -> Text:
    """Join texts keeping both languages."""
    parts = list(parts)
    return Text(sep.join(str(p) for p in parts), sep.join(p.es if isinstance(p, Text) else str(p) for p in parts))


# Severity and status labels
SEVERITY_ES = {"Critical": "Crítico", "Warning": "Advertencia", "Information": "Información"}
STATUS_ES = {"Pass": "Correcto", "Critical": "Crítico", "Warning": "Advertencia", "Information": "Información",
             "Not evaluated": "No evaluado", "Not applicable": "No aplica"}

#: Spanish names of the 15 checks of the analysis validation.
CHECKS_ES = {
    1: "Tratamiento y comparador definidos y presentes", 2: "Tiempo cero definido", 3: "Ausencia de tiempos de seguimiento negativos",
    4: "Existencia de eventos", 5: "Existencia de censuras", 6: "Covariables disponibles en el tiempo cero", 7: "Valores faltantes",
    8: "Categorías con frecuencia muy baja", 9: "Positividad", 10: "Pesos extremos", 11: "Balance de covariables después del ajuste",
    12: "Supuesto de riesgos proporcionales", 13: "Eventos y tamaño muestral suficientes para los modelos",
    14: "Ausencia de participantes duplicados", 15: "Fechas consistentes",
}

#: Spanish column headers of the tables produced by the engine.
HEADERS_ES = {
    "label": "Criterio", "n_before": "N antes", "n_excluded": "Excluidos", "pct_excluded": "% excluido", "n_after": "N después",
    "n_missing": "Faltantes", "kind": "Etapa", "group": "Grupo", "n": "n", "mean": "Media", "sd": "DE", "min": "Mín.",
    "median": "Mediana", "max": "Máx.", "ess": "Tamaño efectivo", "ess_pct": "Tamaño efectivo (%)", "sum": "Suma",
    "top1pct_share": "Peso del 1% mayor", "Characteristic": "Característica", "Covariate": "Covariable", "Term": "Término",
    "Coefficient": "Coeficiente", "p value": "Valor p", "Time": "Tiempo", "Strategy": "Estrategia",
    "Survival (95% CI)": "Supervivencia (IC 95%)", "At risk": "En riesgo", "Cumulative events": "Eventos acumulados",
    "Analysis": "Análisis", "Events": "Eventos", "Estimand": "Estimando", "Method": "Método", "95% CI": "IC 95%",
    "Exploratory": "Exploratorio", "Note": "Nota", "Variable": "Variable", "Overall": "Total", "End of follow-up": "Fin del seguimiento",
    "check": "N.º", "description": "Comprobación", "status": "Estado", "messages": "Mensajes", "severity": "Gravedad",
    "code": "Código", "step": "Etapa", "message": "Mensaje", "recommendation": "Recomendación", "stage": "Etapa",
    "action": "Acción", "detail": "Detalle", "n_affected": "n afectados", "new_variable": "Variable nueva", "timestamp": "Hora",
    "center": "Centro", "n_treated": "n tratamiento", "n_comparator": "n comparador", "pct_treated": "% tratamiento",
    "events": "Eventos", "median_followup": "Mediana de seguimiento", "flags": "Alertas", "term": "Término",
    "chisq": "Chi-cuadrado", "df": "gl", "p_value": "Valor p", "Treatment (unweighted)": "Tratamiento (sin ponderar)",
    "Comparator (unweighted)": "Comparador (sin ponderar)", "SMD before": "SMD antes", "Treatment (weighted)": "Tratamiento (ponderado)",
    "Comparator (weighted)": "Comparador (ponderado)", "SMD after": "SMD después", "Variance ratio after": "Razón de varianzas después",
    "variable": "Variable", "type": "Tipo", "flag": "Alerta", "name": "Nombre", "n_missing_pct": "% faltante",
    "strategy": "Estrategia", "time": "Tiempo", "survival": "Supervivencia", "lower": "Límite inferior", "upper": "Límite superior",
    "n_risk": "En riesgo", "n_events": "Eventos", "HR": "HR", "coef": "Coeficiente", "se": "EE", "se_robust": "EE robusto",
    "z": "z", "model": "Modelo", "tau": "τ", "rmst_treated": "RMST tratamiento", "rmst_comparator": "RMST comparador",
    "difference": "Diferencia", "ratio": "Razón", "decision": "Decisión", "option": "Opción", "reference": "Referencia",
    "n_specs": "N.º especificaciones", "median_HR": "HR mediano", "change_log_hr": "Cambio en log HR", "ratio_of_HR": "Cociente de HR",
    "spec": "Especificación", "is_primary": "Principal", "weighting": "Ponderación", "horizon": "Horizonte",
    "estimand": "Estimando", "N": "N", "n_warnings": "Advertencias", "log_hr": "log HR", "rmst_diff": "Diferencia de RMST",
    "rmst_lower": "RMST límite inferior", "rmst_upper": "RMST límite superior", "error": "Error", "person_time": "Persona-tiempo",
    "rate": "Tasa", "censored": "Censuras", "Censored": "Censuras", "Reason": "Motivo", "reason": "Motivo", "value": "Valor",
    "statistic": "Estadístico", "chisq_df": "gl", "ess_treated": "Tamaño efectivo tratamiento",
    "ess_comparator": "Tamaño efectivo comparador", "odds_ratio": "OR", "OR": "OR", "OR (95% CI)": "OR (IC 95%)",
    "n_distinct": "Valores distintos", "pct_missing": "% faltante", "missing": "Faltantes", "example": "Ejemplo",
    "suggested_identifier": "Posible identificador", "constant": "Constante", "inferred_type": "Tipo inferido",
    "Percentile": "Percentil", "Weights": "Pesos", "storage": "Almacenamiento", "n_unique": "Valores únicos",
    "n_categories": "Categorías", "se_model": "EE modelo", "rmst_treated_lower": "RMST tratamiento (inf.)",
    "rmst_treated_upper": "RMST tratamiento (sup.)", "rmst_comparator_lower": "RMST comparador (inf.)",
    "rmst_comparator_upper": "RMST comparador (sup.)", "ratio_lower": "Razón (inf.)", "ratio_upper": "Razón (sup.)",
    "method": "Método", "rate_per_100": "Tasa por 100", "median_survival": "Mediana de supervivencia",
    "median_lower": "Mediana (inf.)", "median_upper": "Mediana (sup.)", "median_survival_weighted": "Mediana ponderada",
    "median_weighted_lower": "Mediana ponderada (inf.)", "median_weighted_upper": "Mediana ponderada (sup.)",
    "n_at_risk": "En riesgo", "n_at_risk_weighted": "En riesgo (ponderado)", "cumulative_events": "Eventos acumulados",
    "events_treated": "Eventos tratamiento", "events_comparator": "Eventos comparador", "estimable": "Estimable",
    "note": "Nota", "SE": "EE", "p1": "p1", "p2.5": "p2,5", "p5": "p5", "p25": "p25", "p75": "p75", "p95": "p95",
    "p97.5": "p97,5", "p99": "p99", "status_code": "Estado", "RMST_difference": "Diferencia de RMST", "analysis": "Análisis",
    "HR_lower": "HR (inf.)", "HR_upper": "HR (sup.)", "RMST_lower": "RMST (inf.)", "RMST_upper": "RMST (sup.)",
    "RMST_tau": "τ RMST", "n_matched": "n emparejados", "events_matched": "Eventos (emparejados)", "exploratory": "Exploratorio", "rmst_difference": "Diferencia de RMST",
}

#: Spanish rendering of frequent cell values of engine tables (exact matches only).
VALUES_ES = {
    "Treatment": "Tratamiento", "Comparator": "Comparador", "Overall": "Total", "Total": "Total", "Event": "Evento",
    "last follow-up": "último seguimiento", "loss to follow-up": "pérdida de seguimiento",
    "administrative end of study": "fin administrativo del estudio", "end of time horizon": "fin del horizonte temporal",
    "censored": "censurado", "weighted": "ponderado", "unweighted": "sin ponderar", "treatment": "tratamiento",
    "GLOBAL": "GLOBAL", "inclusion": "inclusión", "exclusion": "exclusión", "adjustment": "ajuste", "outcome": "desenlace",
    "treatment_strategy": "estrategia", "constant": "constante", "possible identifier": "posible identificador",
    "high missingness": "muchos faltantes", "few participants": "pocos participantes", "few events": "pocos eventos",
    "single strategy": "una sola estrategia", "yes": "sí", "no": "no", "True": "Sí", "False": "No",
    "continuous": "continua", "binary": "binaria", "categorical": "categórica", "ordinal": "ordinal", "date": "fecha",
    "identifier": "identificador", "text": "texto", "baseline": "basal", "unknown": "desconocida",
    "post_baseline": "posterior al tiempo cero", "robust": "robusta", "bootstrap": "bootstrap",
    "PS matching": "Emparejamiento por PS", "Stabilized IPTW": "IPTW estabilizada", "Overlap weighting": "Ponderación por solapamiento",
    "ATT weighting": "Pesos ATT", "Unadjusted": "Sin ajustar", "None (crude)": "Ninguno (crudo)",
}


def localize_frame(df, lang: str):
    """Copy of a data frame with Spanish headers and bilingual cell texts resolved in ``lang``."""
    if lang != "es" or df is None:
        return df
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(lambda v: _value_es(loc(v, lang)))
            if isinstance(c, str) and ("95%" in c or c in ("OR (95% CI)",)):
                out[c] = out[c].map(lambda v: v.replace(" to ", " a ") if isinstance(v, str) else v)
        elif pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].map(lambda v: "Sí" if v else "No")
    if "severity" in out.columns:
        out["severity"] = out["severity"].map(lambda v: SEVERITY_ES.get(v, v))
    if "status" in out.columns:
        out["status"] = out["status"].map(lambda v: STATUS_ES.get(v, v))
    if "check" in out.columns and "description" in out.columns:
        out["description"] = out["check"].map(CHECKS_ES).fillna(out["description"])
    return out.rename(columns={c: _header_es(c) for c in out.columns if isinstance(c, str)})


def _value_es(v):
    if isinstance(v, str):
        if v in VALUES_ES:
            return VALUES_ES[v]
        if ", " in v and all(p in VALUES_ES for p in v.split(", ")):
            return ", ".join(VALUES_ES[p] for p in v.split(", "))
    return v


def _header_es(c: str) -> str:
    if c in HEADERS_ES:
        return HEADERS_ES[c]
    if c.startswith("RMST difference, "):
        unit = c[len("RMST difference, "):].replace(" (95% CI)", "")
        return f"Diferencia de RMST, {UNITS_ES.get(unit, unit)} (IC 95%)"
    return c


UNITS_ES = {"days": "días", "weeks": "semanas", "months": "meses", "years": "años"}


#: Spanish names of the processing-log actions and of the wizard stages.
LOG_ACTIONS_ES = {
    "Initial data set": "Base de datos inicial", "Eligibility criterion applied": "Criterio de elegibilidad aplicado",
    "Row identifier created": "Identificador de fila creado", "Treatment indicator derived": "Indicador de tratamiento derivado",
    "Time zero date parsed": "Fecha del tiempo cero interpretada", "Center variable": "Variable de centro",
    "Event indicator derived from the presence of an event date": "Indicador de evento derivado de la presencia de una fecha de evento",
    "Follow-up time derived": "Tiempo de seguimiento derivado", "Event indicator derived": "Indicador de evento derivado",
    "Follow-up time taken from precomputed variable": "Tiempo de seguimiento tomado de una variable precalculada",
    "Event indicator": "Indicador de evento", "Participants with negative follow-up excluded": "Participantes con seguimiento negativo excluidos",
    "Administrative censoring at the time horizon": "Censura administrativa en el horizonte temporal",
    "Binary outcome derived": "Desenlace binario derivado", "Continuous outcome": "Desenlace continuo",
    "Complete-case restriction for propensity score covariates": "Restricción a casos completos en las covariables del propensity score",
    "Propensity score estimated": "Propensity score estimado", "Propensity score trimming": "Trimming por propensity score",
    "Weights computed": "Pesos calculados", "Weight truncation": "Truncamiento de pesos", "No weight truncation": "Sin truncamiento de pesos",
    "explicit user decision": "decisión explícita del usuario",
}
STAGES_ES = {
    "data": "Datos", "population": "Población", "time_zero": "Tiempo cero", "treatment": "Tratamiento", "outcome": "Desenlace",
    "covariates": "Covariables", "propensity_score": "Propensity score", "weighting": "Ponderación", "adjustment": "Ajuste",
    "diagnostics": "Diagnóstico", "survival": "Supervivencia", "sensitivity": "Sensibilidad", "report": "Informe", "center": "Centro",
}


def localize_log(df, lang: str):
    """Processing log (``ProcessingLog.to_frame()``) in ``lang``."""
    if lang != "es" or df is None or df.empty:
        return localize_frame(df, lang)
    out = df.copy()
    out["stage"] = out["stage"].map(lambda v: STAGES_ES.get(v, v))
    out["action"] = out["action"].map(lambda v: LOG_ACTIONS_ES.get(v, v))
    out["detail"] = out["detail"].map(lambda v: LOG_ACTIONS_ES.get(v, v))
    return localize_frame(out, lang)


def localize_issues(issues, lang: str) -> list[dict]:
    """Issue records with texts, severities and stages in ``lang``."""
    rows = []
    for i in issues:
        d = {k: loc(getattr(i, k), lang) for k in ("severity", "code", "step", "message", "detail", "recommendation", "n_affected")}
        if lang == "es":
            d["severity"] = SEVERITY_ES.get(d["severity"], d["severity"])
            d["step"] = STAGES_ES.get(d["step"], d["step"])
        rows.append(d)
    return rows


#: Labels of the reasons for not adjusting for a variable.
EXCLUSION_REASON_LABELS = {
    "not_confounder": ("Not a confounder according to the DAG", "No es un confusor según el DAG"),
    "mediator": ("Causal mediator", "Mediador causal"),
    "collider": ("Collider", "Variable colisionadora"),
    "post_treatment": ("Post-treatment variable", "Variable posterior al tratamiento"),
    "instrument": ("Instrumental variable (related only to treatment)", "Variable instrumental (relacionada solo con el tratamiento)"),
    "redundant": ("Redundant or represented by another variable", "Redundante o representada por otra variable"),
    "insufficient_information": ("Insufficient information to establish its causal role",
                                 "Información insuficiente para establecer su relación causal"),
    "not_baseline": ("Not a baseline variable", "No corresponde a una variable basal"),
    "other": ("Other reason", "Otra razón"),
    "": ("No justification recorded", "Sin justificación registrada"),
}


def reason_label(code: str, lang: str) -> str:
    en, es = EXCLUSION_REASON_LABELS.get(code or "", (code, code))
    return es if lang == "es" else en
