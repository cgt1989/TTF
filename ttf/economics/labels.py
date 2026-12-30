"""Bilingual labels of the cost-effectiveness module (English, Spanish)."""

from __future__ import annotations

PERSPECTIVE = {
    "healthcare_system": ("Healthcare system", "Sistema de salud"),
    "healthcare_provider": ("Healthcare provider", "Prestador de salud"),
    "payer": ("Payer", "Pagador"),
    "societal": ("Societal", "Social"),
    "patient": ("Patient", "Paciente"),
}
HORIZON = {
    "1y": ("1 year", "1 año"), "3y": ("3 years", "3 años"), "5y": ("5 years", "5 años"), "10y": ("10 years", "10 años"),
    "lifetime": ("Lifetime", "Toda la vida"), "custom": ("Custom", "Personalizado"),
    "observed": ("Observed follow-up", "Seguimiento observado"),
}
CURRENCY = {
    "USD": ("US dollar (USD)", "Dólar estadounidense (USD)"), "CLP": ("Chilean peso (CLP)", "Peso chileno (CLP)"),
    "EUR": ("Euro (EUR)", "Euro (EUR)"), "GBP": ("Pound sterling (GBP)", "Libra esterlina (GBP)"),
    "custom": ("Other currency", "Otra moneda"),
}
CATEGORY = {
    "treatment": ("Treatment", "Tratamiento"), "monitoring": ("Follow-up and monitoring", "Seguimiento y monitorización"),
    "hospitalization": ("Hospitalization", "Hospitalización"), "adverse_events": ("Adverse events", "Eventos adversos"),
    "progression": ("Disease progression", "Progresión de la enfermedad"), "other_medical": ("Other medical costs", "Otros costos médicos"),
    "out_of_pocket": ("Out-of-pocket costs", "Gasto de bolsillo"), "travel": ("Travel and time", "Traslados y tiempo"),
    "productivity": ("Productivity losses", "Pérdidas de productividad"), "informal_care": ("Informal care", "Cuidado informal"),
    "custom": ("Other (custom)", "Otra (personalizada)"),
}
MODE = {
    "patient_value": ("Observed cost per patient (data variable)", "Costo observado por paciente (variable de la base)"),
    "unit_x_quantity": ("Unit cost x quantity per patient (data variable)", "Costo unitario x cantidad por paciente (variable de la base)"),
    "per_patient": ("Unit cost x fixed quantity per patient", "Costo unitario x cantidad fija por paciente"),
    "per_time_alive": ("Cost per time unit alive", "Costo por unidad de tiempo con vida"),
    "per_time_progression_free": ("Cost per time unit progression-free", "Costo por unidad de tiempo libre de progresión"),
    "per_time_post_progression": ("Cost per time unit after progression", "Costo por unidad de tiempo tras la progresión"),
}
ARM = {"both": ("Both strategies", "Ambas estrategias"), "treated": ("Intervention only", "Solo intervención"),
       "comparator": ("Comparator only", "Solo comparador")}
TIMING = {"time_zero": ("At time zero (not discounted)", "En el tiempo cero (sin descuento)"),
          "spread": ("Spread over each patient's follow-up", "Repartido en el seguimiento de cada paciente")}
KIND = {"cost": ("Cost", "Costo"), "probability": ("Probability", "Probabilidad"), "quantity": ("Quantity", "Cantidad"),
        "relative_effect": ("Relative effect", "Efecto relativo"), "other": ("Other", "Otro")}
DISTRIBUTION = {"fixed": ("Fixed (no uncertainty)", "Fijo (sin incertidumbre)"), "gamma": ("Gamma", "Gamma"),
                "beta": ("Beta", "Beta"), "normal": ("Normal", "Normal"), "lognormal": ("Log-normal", "Log-normal")}
MEASURE = {
    "overall_survival": ("Overall survival (mean survival time)", "Supervivencia global (tiempo medio de supervivencia)"),
    "life_years": ("Life years gained", "Años de vida ganados"),
    "rmst": ("Restricted mean survival time", "Tiempo medio de supervivencia restringido (RMST)"),
    "pfs": ("Progression-free survival (mean time)", "Supervivencia libre de progresión (tiempo medio)"),
    "pf_life_years": ("Progression-free life years", "Años de vida libres de progresión"),
    "deaths_avoided": ("Deaths avoided", "Muertes evitadas"),
    "progressions_avoided": ("Progressions (or deaths) avoided", "Progresiones (o muertes) evitadas"),
    "hospitalizations_avoided": ("Hospitalizations avoided", "Hospitalizaciones evitadas"),
    "adverse_events_avoided": ("Adverse events avoided", "Eventos adversos evitados"),
    "custom": ("Custom outcome", "Desenlace personalizado"),
}
MEASURE_GROUP = {
    "survival": (("Survival based", "Basadas en supervivencia"), ("overall_survival", "life_years", "rmst")),
    "progression": (("Disease progression", "Progresión de la enfermedad"), ("pfs", "pf_life_years")),
    "events": (("Event based", "Basadas en eventos"), ("deaths_avoided", "progressions_avoided", "hospitalizations_avoided",
                                                       "adverse_events_avoided")),
    "custom": (("Custom outcome", "Desenlace personalizado"), ("custom",)),
}
UNITS = {"en": {"days": "days", "weeks": "weeks", "months": "months", "years": "years"},
         "es": {"days": "días", "weeks": "semanas", "months": "meses", "years": "años"}}
UNIT_SINGULAR = {"en": {"days": "day", "weeks": "week", "months": "month", "years": "year"},
                 "es": {"days": "día", "weeks": "semana", "months": "mes", "years": "año"}}
QUADRANT = {
    "NE": ("More effective, more costly", "Más efectiva, más costosa"),
    "SE": ("More effective, less costly", "Más efectiva, menos costosa"),
    "NW": ("Less effective, more costly", "Menos efectiva, más costosa"),
    "SW": ("Less effective, less costly", "Menos efectiva, menos costosa"),
}
DOMINANCE = {
    "dominant": ("The intervention was less costly and more effective than the comparator (dominant strategy).",
                 "La intervención fue menos costosa y más efectiva que el comparador (estrategia dominante)."),
    "dominated": ("The intervention was more costly and less effective than the comparator (strictly dominated).",
                  "La intervención fue más costosa y menos efectiva que el comparador (estrictamente dominada)."),
    "NE": ("The intervention was more costly and more effective than the comparator; the ICER is the additional cost per "
           "additional unit of effectiveness.",
           "La intervención fue más costosa y más efectiva que el comparador; el ICER es el costo adicional por unidad adicional "
           "de efectividad."),
    "SW": ("The intervention was less costly and less effective than the comparator; the ICER is the saving per unit of "
           "effectiveness forgone.",
           "La intervención fue menos costosa y menos efectiva que el comparador; el ICER es el ahorro por unidad de efectividad "
           "perdida."),
    "equal_effect": ("The strategies had the same effectiveness; the ICER is not defined and the comparison rests on costs.",
                     "Las estrategias tuvieron la misma efectividad; el ICER no está definido y la comparación depende de los costos."),
}


def lab(table: dict, key: str, lang: str) -> str:
    en, es = table.get(key, (key, key))
    return es if lang == "es" else en


def effect_unit(measure: str, time_unit: str, lang: str, custom_label: str = "", higher_is_better: bool = True,
                tau: float | None = None) -> tuple[str, str]:
    """Unit of the effectiveness measure and of the ICER denominator, e.g. ('life years', 'per life year gained')."""
    es = lang == "es"
    u, u1 = UNITS[lang][time_unit], UNIT_SINGULAR[lang][time_unit]
    if measure == "overall_survival":
        return (f"{u} de supervivencia", f"por {u1} de supervivencia ganado") if es else (f"{u} of survival", f"per {u1} of survival gained")
    if measure == "life_years":
        return ("años de vida", "por año de vida ganado") if es else ("life years", "per life year gained")
    if measure == "rmst":
        t = f" (τ = {tau:g} {u})" if tau else ""
        return (f"{u} de RMST{t}", f"por {u1} de RMST ganado") if es else (f"{u} of RMST{t}", f"per {u1} of RMST gained")
    if measure == "pfs":
        return (f"{u} libres de progresión", f"por {u1} libre de progresión ganado") if es else \
            (f"progression-free {u}", f"per progression-free {u1} gained")
    if measure == "pf_life_years":
        return ("años de vida libres de progresión", "por año de vida libre de progresión ganado") if es else \
            ("progression-free life years", "per progression-free life year gained")
    if measure == "deaths_avoided":
        return ("muertes evitadas por paciente", "por muerte evitada") if es else ("deaths avoided per patient", "per death avoided")
    if measure == "progressions_avoided":
        return ("progresiones o muertes evitadas por paciente", "por progresión (o muerte) evitada") if es else \
            ("progressions or deaths avoided per patient", "per progression (or death) avoided")
    if measure == "hospitalizations_avoided":
        return ("hospitalizaciones evitadas por paciente", "por hospitalización evitada") if es else \
            ("hospitalizations avoided per patient", "per hospitalization avoided")
    if measure == "adverse_events_avoided":
        return ("eventos adversos evitados por paciente", "por evento adverso evitado") if es else \
            ("adverse events avoided per patient", "per adverse event avoided")
    name = custom_label or ("desenlace" if es else "outcome")
    if higher_is_better:
        return (f"{name} por paciente", f"por unidad de {name} ganada") if es else (f"{name} per patient", f"per unit of {name} gained")
    return (f"{name} evitado por paciente", f"por unidad de {name} evitada") if es else \
        (f"{name} avoided per patient", f"per unit of {name} avoided")
