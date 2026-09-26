"""Multiverse of target trials and specification curve (optional analysis).

Methodological decisions that are defensible but not dictated by the target trial protocol
(weighting method, truncation, trimming, covariate set, handling of missing data, optional
eligibility criteria, time horizon, stratification by center) are varied jointly. Every
combination (specification) is analysed with the complete TTF pipeline and the estimates are
displayed as a specification curve (Steegen et al., 2016; Simonsohn et al., 2020), as done
within an emulated trial framework by Ferguson et al. (Eur J Epidemiol 2025).

The multiverse describes how much the estimate depends on analytical choices. It is not a
hypothesis test, the specifications are not independent, and it must never be used to select a
preferred specification. Specifications with different estimands answer different causal
questions and are identified as such.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ttf.config import METHOD_ESTIMAND, StudyConfig
from ttf.i18n import tr

DIMENSION_LABELS = {
    "weighting": "Weighting method",
    "truncation": "Weight truncation",
    "trimming": "PS trimming",
    "missing": "Missing covariate data",
    "horizon": "Time horizon",
    "stratify_center": "Cox stratified by center",
}

OPTION_LABELS = {
    "iptw": "IPTW", "stabilized_iptw": "Stabilized IPTW", "overlap": "Overlap", "att": "ATT weights", "matching": "PS matching",
    "none": "Unadjusted",
    "p1_99": "1st/99th pct", "p2.5_97.5": "2.5/97.5 pct", "p5_95": "5th/95th pct",
    "complete_case": "Complete case", "missing_indicator": "Missing category",
}


_ES = {
    "Weighting method": "Método de ponderación", "Weight truncation": "Truncamiento de pesos", "PS trimming": "Trimming del PS",
    "Missing covariate data": "Datos faltantes en covariables", "Time horizon": "Horizonte temporal",
    "Cox stratified by center": "Cox estratificado por centro", "Covariate": "Covariable", "Criterion": "Criterio",
    "None": "Ninguno", "Included": "Incluida", "Excluded": "Excluida", "Applied": "Aplicado", "Not applied": "No aplicado",
    "Yes": "Sí", "No": "No", "Full follow-up": "Seguimiento completo", "Complete case": "Casos completos",
    "Missing category": "Categoría de faltantes", "Stabilized IPTW": "IPTW estabilizada", "Overlap": "Solapamiento",
    "ATT weights": "Pesos ATT", "PS matching": "Emparejamiento por PS", "Unadjusted": "Sin ajustar", "1st/99th pct": "pct 1 y 99", "2.5/97.5 pct": "pct 2,5 y 97,5",
    "5th/95th pct": "pct 5 y 95", "days": "días", "weeks": "semanas", "months": "meses", "years": "años",
}


def localize(text: str, lang: str) -> str:
    """Spanish rendering of decision and option labels (used by figures and the report)."""
    if lang != "es" or not isinstance(text, str):
        return text
    out = text
    for en in sorted(_ES, key=len, reverse=True):
        out = out.replace(en, _ES[en]) if (en in out and (en not in ("No", "Yes") or out == en)) else out
    return out


@dataclass
class Dimension:
    key: str
    label: str
    options: list
    primary: object

    def option_label(self, v) -> str:
        if self.key == "truncation" and v == "none":
            return "None"
        if self.key == "trimming":
            return "None" if not v else f"[{v:g}, {1 - v:g}]"
        if self.key == "horizon":
            return "Full follow-up" if not v else f"{v:g}"
        if self.key in ("stratify_center",) or self.key.startswith(("cov:", "crit:")):
            return {"cov": {True: "Included", False: "Excluded"}, "crit": {True: "Applied", False: "Not applied"}}.get(
                self.key.split(":")[0], {True: "Yes", False: "No"}).get(bool(v), str(v))
        return OPTION_LABELS.get(v, str(v))


def dimensions(config: StudyConfig) -> list[Dimension]:
    """Decision dimensions of the multiverse; the primary value is always an option."""
    mv = config.multiverse
    w = config.weighting
    dims: list[Dimension] = []

    def add(key, label, options, primary):
        opts = [primary] + [o for o in options if o != primary]
        seen, uniq = set(), []
        for o in opts:
            k = repr(o)
            if k not in seen:
                seen.add(k)
                uniq.append(o)
        if len(uniq) > 1:
            dims.append(Dimension(key, label, uniq, primary))

    add("weighting", DIMENSION_LABELS["weighting"], list(mv.weighting_methods), w.method)
    add("truncation", DIMENSION_LABELS["truncation"], list(mv.truncations), w.truncation if w.truncation != "custom" else "none")
    primary_trim = float(w.ps_trim_lower or 0.1) if w.ps_trimming == "symmetric" else 0.0
    add("trimming", DIMENSION_LABELS["trimming"], [float(x) for x in mv.trimming_levels], primary_trim)
    for name in mv.optional_covariates:
        if name in config.covariates.names:
            add(f"cov:{name}", f"Covariate: {name}", [False], True)
    for idx in mv.optional_criteria:
        if 0 <= idx < len(config.population.criteria):
            c = config.population.criteria[idx]
            add(f"crit:{idx}", f"Criterion: {c.label or c.variable}", [False], True)
    add("missing", DIMENSION_LABELS["missing"], list(mv.missing_strategies), config.propensity_score.missing_data)
    add("horizon", f"{DIMENSION_LABELS['horizon']} ({config.outcome.time_unit})", [float(x) for x in mv.horizons],
        float(config.horizon.max_followup or 0.0))
    if config.center.variable:
        add("stratify_center", DIMENSION_LABELS["stratify_center"], [bool(x) for x in mv.stratify_center],
            bool(config.survival.stratify_by_center))
    return dims


def n_specifications(config: StudyConfig) -> int:
    n = 1
    for d in dimensions(config):
        n *= len(d.options)
    return n


def apply_choices(config: StudyConfig, choices: dict) -> StudyConfig:
    c = config.copy()
    c.sensitivity.analyses = []
    c.multiverse.enabled = False
    c.survival.variance = "robust"
    drop_cov, drop_crit = set(), set()
    for key, v in choices.items():
        if key == "weighting":
            c.weighting.method = v
            c.weighting.estimand = METHOD_ESTIMAND.get(v) or c.weighting.estimand
            if v == "none":
                c.weighting.truncation = "none"
        elif key == "truncation":
            if c.weighting.method != "none":
                c.weighting.truncation = v
        elif key == "trimming":
            if v:
                c.weighting.ps_trimming = "symmetric"
                c.weighting.ps_trim_lower = float(v)
            else:
                c.weighting.ps_trimming = "none"
        elif key.startswith("cov:") and not v:
            drop_cov.add(key[4:])
        elif key.startswith("crit:") and not v:
            drop_crit.add(int(key[5:]))
        elif key == "missing":
            c.propensity_score.missing_data = v
        elif key == "horizon":
            c.horizon.max_followup = float(v) if v else None
            if v:
                c.horizon.rmst_tau = [t for t in c.horizon.rmst_tau if t <= v]
        elif key == "stratify_center":
            c.survival.stratify_by_center = bool(v)
    if drop_cov:
        c.covariates.covariates = [cv for cv in c.covariates.covariates if cv.name not in drop_cov]
    if drop_crit:
        c.population.criteria = [cr for i, cr in enumerate(c.population.criteria) if i not in drop_crit]
    return c


@dataclass
class MultiverseResult:
    dimensions: list[Dimension]
    table: pd.DataFrame
    summary: dict
    influence: pd.DataFrame
    n_total: int
    sampled: bool
    primary_tau: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"summary": self.summary, "n_total": self.n_total, "sampled": self.sampled,
                "dimensions": [{"key": d.key, "label": d.label, "options": [d.option_label(o) for o in d.options],
                                "primary": d.option_label(d.primary)} for d in self.dimensions],
                "table": self.table.replace({np.nan: None}).to_dict(orient="records"),
                "influence": self.influence.replace({np.nan: None}).to_dict(orient="records")}


def _grid(dims: list[Dimension], max_specs: int, seed: int) -> tuple[list[dict], int, bool]:
    combos = list(itertools.product(*[d.options for d in dims])) if dims else [()]
    total = len(combos)
    primary = tuple(d.primary for d in dims)
    sampled = False
    if total > max_specs:
        rng = np.random.default_rng(seed)
        others = [c for c in combos if c != primary]
        idx = rng.choice(len(others), size=max_specs - 1, replace=False)
        combos = [primary] + [others[i] for i in sorted(idx)]
        sampled = True
    return [dict(zip([d.key for d in dims], c)) for c in combos], total, sampled


def run_multiverse(df: pd.DataFrame, config: StudyConfig, progress: Optional[Callable[[float], None]] = None) -> MultiverseResult:
    from ttf.pipeline import run_core

    dims = dimensions(config)
    mv = config.multiverse
    specs, total, sampled = _grid(dims, max(int(mv.max_specifications), 1), mv.seed)
    primary = {d.key: d.primary for d in dims}
    tau = config.horizon.primary_tau or (config.horizon.rmst_tau[0] if config.horizon.rmst_tau else None)
    rows = []
    for k, choices in enumerate(specs):
        cfg = apply_choices(config, choices)
        row = {"spec": k + 1, "is_primary": choices == primary}
        for d in dims:
            row[d.key] = d.option_label(choices[d.key])
        row["estimand"] = METHOD_ESTIMAND.get(cfg.weighting.method) or "None (crude)"
        try:
            core = run_core(df, cfg)
            data = core.adjustment.data if core.adjustment is not None else core.cohort.data
            row["N"] = int(len(data))
            row["events"] = int(data["ttf_event"].sum()) if "ttf_event" in data else None
            crit = [i.message for i in core.issues if i.severity == "Critical"]
            row["n_warnings"] = sum(1 for i in core.issues if i.severity == "Warning")
            if core.blocked or core.survival is None or core.survival.cox is None:
                row["status"] = "not estimable"
                row["note"] = "; ".join(crit[:2])
            else:
                hr = core.survival.hr()
                row.update({"status": "ok", "HR": hr["HR"], "lower": hr["lower"], "upper": hr["upper"],
                            "log_hr": hr["coef"], "se": hr["se"], "p_value": hr["p_value"]})
                rm = core.survival.primary_rmst(tau) if tau else None
                if rm is not None and abs(rm.tau - tau) < 1e-9:
                    row.update({"RMST_difference": rm.difference, "RMST_lower": rm.lower, "RMST_upper": rm.upper})
                if core.adjustment is not None and core.adjustment.balance_summary:
                    row["max_smd_after"] = core.adjustment.balance_summary.get("max_smd_after")
                    row["ess_treated"] = core.adjustment.positivity.get("ess_treated")
                    row["ess_comparator"] = core.adjustment.positivity.get("ess_comparator")
                if core.survival.ph is not None:
                    row["ph_p"] = core.survival.ph.global_p
        except Exception as exc:  # a failing specification is reported, never hidden
            row["status"] = "failed"
            row["note"] = str(exc)[:200]
        rows.append(row)
        if progress:
            progress((k + 1) / len(specs))
    table = pd.DataFrame(rows)
    summary, influence = _summaries(table, dims)
    notes = []
    if sampled:
        notes.append(tr(f"{len(specs)} of {total} specifications were analysed (random sample with seed {mv.seed}, "
                        "always including the primary analysis).",
                        f"Se analizaron {len(specs)} de {total} especificaciones (muestra aleatoria con semilla {mv.seed} "
                        "que siempre incluye el análisis principal)."))
    if table["estimand"].nunique() > 1:
        notes.append(tr(f"The multiverse mixes estimands ({', '.join(sorted(table['estimand'].unique()))}); "
                        "they answer different causal questions.",
                        f"El multiverso combina estimandos ({', '.join(sorted(table['estimand'].unique()))}), "
                        "que responden a preguntas causales distintas."))
    return MultiverseResult(dims, table, summary, influence, total, sampled, tau, notes)


def _summaries(table: pd.DataFrame, dims: list[Dimension]) -> tuple[dict, pd.DataFrame]:
    ok = table[table.get("status", pd.Series(dtype=str)) == "ok"] if "status" in table else table.iloc[0:0]
    s: dict = {"n_specifications": int(len(table)), "n_estimable": int(len(ok)),
               "n_not_estimable": int(len(table) - len(ok))}
    if len(ok):
        hr = ok["HR"].to_numpy()
        lo, hi = ok["lower"].to_numpy(), ok["upper"].to_numpy()
        s.update({
            "hr_median": float(np.median(hr)), "hr_q1": float(np.percentile(hr, 25)), "hr_q3": float(np.percentile(hr, 75)),
            "hr_min": float(hr.min()), "hr_max": float(hr.max()),
            "pct_hr_below_1": float(100 * np.mean(hr < 1)),
            "pct_ci_below_1": float(100 * np.mean(hi < 1)),
            "pct_ci_above_1": float(100 * np.mean(lo > 1)),
            "pct_ci_includes_1": float(100 * np.mean((lo <= 1) & (hi >= 1))),
        })
        prim = ok[ok["is_primary"]]
        if len(prim):
            s["primary_hr"] = float(prim["HR"].iloc[0])
            s["primary_percentile"] = float(100 * np.mean(hr <= prim["HR"].iloc[0]))
        # Ratio of the variance due to specification choices to the average sampling variance
        # (Ferguson et al., 2025)
        if len(ok) > 1:
            s["var_between_specs"] = float(np.var(ok["log_hr"], ddof=1))
            s["mean_sampling_var"] = float(np.mean(ok["se"] ** 2))
            s["variance_ratio"] = s["var_between_specs"] / s["mean_sampling_var"] if s["mean_sampling_var"] > 0 else np.nan
        if "RMST_difference" in ok and ok["RMST_difference"].notna().any():
            r = ok["RMST_difference"].dropna()
            s.update({"rmst_median": float(r.median()), "rmst_min": float(r.min()), "rmst_max": float(r.max())})
    # Descriptive influence of each decision: average change in log HR relative to the primary option,
    # from a linear model of log HR on indicator variables of the choices.
    infl_rows = []
    if len(ok) > 1 and dims:
        cols, names = [], []
        for d in dims:
            prim_label = d.option_label(d.primary)
            for o in d.options:
                lab = d.option_label(o)
                if lab == prim_label:
                    continue
                cols.append((ok[d.key] == lab).astype(float).to_numpy())
                names.append((d.label, lab, prim_label))
        if cols:
            X = np.column_stack([np.ones(len(ok))] + cols)
            y = ok["log_hr"].to_numpy()
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            for (dl, lab, pl), b, col in zip(names, beta[1:], cols):
                sub = ok[col == 1]
                infl_rows.append({"decision": dl, "option": lab, "reference": pl, "n_specs": int(col.sum()),
                                  "median_HR": float(sub["HR"].median()) if len(sub) else np.nan,
                                  "change_log_hr": float(b), "ratio_of_HR": float(np.exp(b))})
    return s, pd.DataFrame(infl_rows)
