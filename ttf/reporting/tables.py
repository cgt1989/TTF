"""Formatted tables for the interface and the report."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ttf.adjustment.propensity import level_series
from ttf.config import StudyConfig


def fmt(x, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{d}f}"


def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "NA"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_ci(est, lo, hi, d: int = 2, sep: str = " to ") -> str:
    return f"{fmt(est, d)} ({fmt(lo, d)}{sep}{fmt(hi, d)})"


def _wstats(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    m = np.sum(w * x) / np.sum(w)
    sw = np.sum(w)
    denom = sw - np.sum(w ** 2) / sw
    v = np.sum(w * (x - m) ** 2) / denom if denom > 0 else np.nan
    return float(m), float(np.sqrt(v))


def table1(df: pd.DataFrame, config: StudyConfig, a: np.ndarray, w: Optional[np.ndarray], balance: Optional[pd.DataFrame],
           labels: tuple[str, str]) -> pd.DataFrame:
    """Baseline characteristics by strategy, unweighted and (if available) weighted, with SMD."""
    a = np.asarray(a, float)
    t, c = a == 1, a == 0
    rows = [{"Characteristic": "N", labels[0]: f"{int(t.sum())}", labels[1]: f"{int(c.sum())}", "SMD": "",
             f"{labels[0]} (weighted)": f"{np.sum(w[t]):.1f}" if w is not None else "",
             f"{labels[1]} (weighted)": f"{np.sum(w[c]):.1f}" if w is not None else "", "SMD (weighted)": ""}]
    smd = {}
    if balance is not None and not balance.empty:
        for _, r in balance.iterrows():
            smd[(r["covariate"], r["level"])] = (r["smd_unweighted"], r["smd_weighted"])
    for cov in config.covariates.covariates:
        if cov.name not in df:
            continue
        s = df[cov.name]
        linear = cov.type == "continuous" or (cov.type == "ordinal" and cov.ordinal_coding == "linear")
        if linear:
            x = pd.to_numeric(s, errors="coerce").to_numpy(float)
            ok = np.isfinite(x)
            row = {"Characteristic": f"{cov.name}, mean (SD)"}
            for lab, m in ((labels[0], t), (labels[1], c)):
                xx = x[m & ok]
                row[lab] = f"{xx.mean():.1f} ({xx.std(ddof=1):.1f})" if xx.size > 1 else "NA"
                if w is not None:
                    mm, sd = _wstats(xx, w[m & ok])
                    row[f"{lab} (weighted)"] = f"{mm:.1f} ({sd:.1f})"
            su, sw_ = smd.get((cov.name, None), (np.nan, np.nan))
            row["SMD"], row["SMD (weighted)"] = fmt(su, 3), fmt(sw_, 3) if w is not None else ""
            rows.append(row)
            row2 = {"Characteristic": f"{cov.name}, median [IQR]"}
            for lab, m in ((labels[0], t), (labels[1], c)):
                xx = x[m & ok]
                q = np.percentile(xx, [25, 50, 75]) if xx.size else [np.nan] * 3
                row2[lab] = f"{q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}]"
            rows.append(row2)
        else:
            lv = level_series(s)
            levels = sorted(lv.dropna().unique().tolist(), key=lambda v: (str(v)))
            rows.append({"Characteristic": f"{cov.name}, n (%)"})
            for level in levels:
                row = {"Characteristic": f"    {level}"}
                for lab, m in ((labels[0], t), (labels[1], c)):
                    k = int(((lv == level).to_numpy() & m).sum())
                    row[lab] = f"{k} ({100 * k / max(m.sum(), 1):.1f})"
                    if w is not None:
                        wk = float(np.sum(w[(lv == level).to_numpy() & m]))
                        row[f"{lab} (weighted)"] = f"{100 * wk / np.sum(w[m]):.1f}%"
                su, sw_ = smd.get((cov.name, level), (np.nan, np.nan))
                row["SMD"] = fmt(su, 3) if np.isfinite(su) else ""
                row["SMD (weighted)"] = fmt(sw_, 3) if (w is not None and np.isfinite(sw_)) else ""
                rows.append(row)
        n_miss = int(s.isna().sum())
        if n_miss:
            rows.append({"Characteristic": f"    Missing ({cov.name})",
                         labels[0]: str(int(s[t].isna().sum())), labels[1]: str(int(s[c].isna().sum()))})
    out = pd.DataFrame(rows).fillna("")
    if w is None:
        out = out.drop(columns=[col for col in out.columns if "weighted" in col], errors="ignore")
    return out


def ps_model_table(ps_model) -> pd.DataFrame:
    t = ps_model.table
    return pd.DataFrame({
        "Term": t["term"],
        "Coefficient": t["coef"].map(lambda v: fmt(v, 3)),
        "SE": t["se"].map(lambda v: fmt(v, 3)),
        "OR (95% CI)": [fmt_ci(o, lo, hi) for o, lo, hi in zip(t["OR"], t["lower"], t["upper"])],
        "p value": t["p_value"].map(fmt_p),
    })


def balance_display(bal: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Covariate": bal["label"],
        "Treatment (unweighted)": bal["treated_unweighted"].map(lambda v: fmt(v, 3)),
        "Comparator (unweighted)": bal["comparator_unweighted"].map(lambda v: fmt(v, 3)),
        "SMD before": bal["smd_unweighted"].map(lambda v: fmt(v, 3)),
        "Treatment (weighted)": bal["treated_weighted"].map(lambda v: fmt(v, 3)),
        "Comparator (weighted)": bal["comparator_weighted"].map(lambda v: fmt(v, 3)),
        "SMD after": bal["smd_weighted"].map(lambda v: fmt(v, 3)),
        "Variance ratio after": bal["variance_ratio_weighted"].map(lambda v: fmt(v, 2) if np.isfinite(v) else ""),
    })


def survival_display(surv_at: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Time": surv_at["time"].map(lambda v: f"{v:g}"),
        "Strategy": surv_at["strategy"],
        "Survival (95% CI)": [fmt_ci(s, lo, hi, 3) for s, lo, hi in zip(surv_at["survival"], surv_at["lower"], surv_at["upper"])],
        "At risk": surv_at["n_at_risk"],
        "Cumulative events": surv_at["cumulative_events"],
    })


def sensitivity_display(t: pd.DataFrame, time_unit: str) -> pd.DataFrame:
    rows = []
    for _, r in t.iterrows():
        hr = fmt(r.get("HR"), 2) if pd.notna(r.get("HR")) else "NA"
        ci = f"{fmt(r.get('HR_lower'))} to {fmt(r.get('HR_upper'))}" if pd.notna(r.get("HR")) else ""
        rm = ""
        if pd.notna(r.get("RMST_difference")):
            rm = f"{fmt(r['RMST_difference'])} ({fmt(r['RMST_lower'])} to {fmt(r['RMST_upper'])}), τ = {r['RMST_tau']:g}"
        rows.append({"Analysis": r.get("analysis"), "N": r.get("N"), "Events": r.get("events"), "Estimand": r.get("estimand"),
                     "Method": r.get("method"), "HR": hr, "95% CI": ci, f"RMST difference, {time_unit} (95% CI)": rm,
                     "Exploratory": "yes" if r.get("exploratory") else "", "Note": r.get("note") or ""})
    return pd.DataFrame(rows)


def missing_table(cohort_df: pd.DataFrame, config: StudyConfig, labels: tuple[str, str]) -> pd.DataFrame:
    """Missing data in every variable used to operationalize the protocol, by strategy (TARGET item 11)."""
    from ttf.design.time_zero import reserved_variables

    a = cohort_df["ttf_treat"]
    variables = list(dict.fromkeys(list(reserved_variables(config).keys()) + config.covariates.names))
    if config.center.variable:
        variables.append(config.center.variable)
    rows = []
    for v in variables:
        if v not in cohort_df or v == config.data.id_variable:
            continue
        s = cohort_df[v]
        row = {"Variable": v}
        for lab, m in ((labels[0], a == 1), (labels[1], a == 0), ("Overall", pd.Series(True, index=a.index))):
            k = int(s[m].isna().sum())
            n = int(m.sum())
            row[lab] = f"{k} ({100 * k / n:.1f}%)" if n else "0"
        rows.append(row)
    return pd.DataFrame(rows)


def protocol_table(config: StudyConfig, lang: str = "es") -> pd.DataFrame:
    """Target trial specification and its emulation (TARGET items 6 and 7)."""
    from ttf.config import METHOD_ESTIMAND
    from ttf.design.population import criterion_text

    es = lang == "es"
    t, o, tz, c = config.treatment, config.outcome, config.time_zero, config.censoring
    lt = t.treated_label or str(t.treated_level)
    lc = t.comparator_label or str(t.comparator_level)
    crit = "; ".join(criterion_text(k) for k in config.population.criteria) or ("Sin criterios adicionales" if es else "No additional criteria")
    est = METHOD_ESTIMAND.get(config.weighting.method) or config.weighting.estimand
    unit = config.outcome.time_unit
    end_reasons = [x for x in (c.last_followup_variable, c.loss_to_followup_variable,
                               f"admin. {c.administrative_end_date}" if c.administrative_end_date else None) if x]
    end_reasons += [r.label or r.variable for r in c.other_rules]
    if config.horizon.max_followup:
        end_reasons.append(f"{config.horizon.max_followup:g} {unit}")
    rows = [
        ("Criterios de elegibilidad" if es else "Eligibility criteria",
         config.population.description or crit, crit),
        ("Estrategias de tratamiento" if es else "Treatment strategies",
         f"{lt}: {t.description or lt}. {lc}: {t.comparator_description or lc}.",
         f"{t.variable} = {t.treated_level} vs {t.variable} = {t.comparator_level}"),
        ("Asignación" if es else "Assignment",
         "Aleatoria, sin enmascaramiento" if es else "Random, open label",
         ("Clasificación según la estrategia iniciada en el tiempo cero; aleatorización emulada mediante ajuste por covariables basales"
          if es else "Classification by strategy initiated at time zero; randomization emulated by adjustment for baseline covariates")),
        ("Inicio del seguimiento" if es else "Start of follow-up",
         "Momento de la asignación" if es else "Time of assignment",
         f"{tz.definition} ({tz.date_variable or 'NA'})"),
        ("Fin del seguimiento" if es else "End of follow-up",
         "Evento, pérdida de seguimiento, fin del estudio u horizonte" if es else "Event, loss to follow-up, end of study or horizon",
         "; ".join(end_reasons) or "NA"),
        ("Desenlace" if es else "Outcome", o.description or o.name or "NA",
         (o.event_date_variable or o.time_variable or o.variable or "NA") + (f" / {o.event_indicator_variable}" if o.event_indicator_variable else "")),
        ("Contraste causal" if es else "Causal contrast",
         "Efecto de la asignación (intención de tratar)" if es else "Effect of assignment (intention to treat)",
         "Análogo observacional del efecto por intención de tratar" if es else "Observational analogue of the intention-to-treat effect"),
        ("Estimando" if es else "Estimand", est, f"{est}; {config.weighting.method}"),
        ("Análisis" if es else "Analysis",
         ("Kaplan-Meier, Cox, RMST" if o.type == "time_to_event" else "Diferencia de medias o riesgos" if es else "Difference in means or risks"),
         ("Regresión logística para el PS; pesos; Kaplan-Meier y Cox ponderados; RMST" if es else
          "Logistic PS model; weights; weighted Kaplan-Meier and Cox; RMST") if o.type == "time_to_event" else
         ("PS logístico; pesos; diferencias ponderadas" if es else "Logistic PS; weights; weighted differences")),
    ]
    cols = ["Componente", "Ensayo objetivo (especificación)", "Emulación con datos observacionales"] if es else \
        ["Component", "Target trial (specification)", "Emulation with observational data"]
    return pd.DataFrame(rows, columns=cols)
