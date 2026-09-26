"""Confounding adjustment layer: analytic sample, propensity score, weights, diagnostics."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.adjustment.matching import MatchResult, match_on_ps
from ttf.adjustment.balance import balance_summary, balance_table
from ttf.adjustment.positivity import positivity_diagnostics, ps_summary
from ttf.adjustment.propensity import CovariateCoding, DesignMatrix, PSModel, build_design, fit_logistic_ps
from ttf.adjustment.weighting import (compute_weights, ps_trim_bounds, ps_trim_mask, truncate_weights,
                                      weight_summary, TruncationResult)
from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue, ProcessingLog
from ttf.i18n import tr
from ttf.config import METHOD_ESTIMAND, StudyConfig
from ttf.design.cohort import TREAT
from ttf.design.population import FlowStep

PS = "ttf_ps"
W_RAW = "ttf_weight_untruncated"
W = "ttf_weight"
MATCH_SET = "ttf_match_set"


@dataclass
class AdjustmentResult:
    data: pd.DataFrame
    ps_model: Optional[PSModel]
    truncation: Optional[TruncationResult]
    weights_summary: pd.DataFrame
    ps_summary: pd.DataFrame
    balance: pd.DataFrame
    balance_summary: dict
    positivity: dict
    method: str
    estimand: Optional[str]
    flow: list[FlowStep] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    log: ProcessingLog = field(default_factory=ProcessingLog)
    n_before_complete_case: int = 0
    matching: Optional[MatchResult] = None

    @property
    def weights(self) -> np.ndarray:
        return self.data[W].to_numpy(float)

    @property
    def treat(self) -> np.ndarray:
        return self.data[TREAT].to_numpy(float)


def check_estimand(config: StudyConfig) -> list[Issue]:
    m, est = config.weighting.method, config.weighting.estimand
    implied = METHOD_ESTIMAND.get(m)
    if m in ("ipwra", "aipw"):
        return [Issue(CRITICAL, "ADJ_NOT_IMPLEMENTED", "weighting", tr(f"The '{m}' method is planned for a future version.",
                                                                           f"El método '{m}' está previsto para una versión futura."))]
    if implied is not None and implied != est:
        return [Issue(CRITICAL, "ADJ_ESTIMAND_MISMATCH", "weighting",
                      tr(f"The '{m}' method targets the {implied}, but the selected estimand is the {est}.",
                         f"El método '{m}' estima el {implied}, pero el estimando seleccionado es el {est}."),
                      recommendation=tr(f"Select the {implied} as estimand or choose a method that targets the {est}.",
                                        f"Seleccione el {implied} como estimando o elija un método que estime el {est}."))]
    return []


def adjust(cohort_df: pd.DataFrame, config: StudyConfig, codings: Optional[list[CovariateCoding]] = None,
           compute_diagnostics: bool = True) -> AdjustmentResult:
    th = config.thresholds
    wcfg = config.weighting
    issues: list[Issue] = list(check_estimand(config))
    log = ProcessingLog()
    flow: list[FlowStep] = []
    specs = config.covariates.covariates
    df = cohort_df.copy()
    n0 = len(df)
    if not specs and wcfg.method != "none":
        issues.append(Issue(CRITICAL, "PS_NO_COVARIATES", "covariates",
                            tr("No baseline covariates were selected for the propensity score.",
                               "No se seleccionaron covariables basales para el propensity score.")))
    design = build_design(df, specs, config.propensity_score.missing_data, codings)
    incomplete = ~design.complete
    if incomplete.any():
        n_inc = int(incomplete.sum())
        flow.append(FlowStep("Missing baseline covariate data (complete-case analysis)", n0, n_inc, n0 - n_inc, kind="adjustment"))
        log.add("adjustment", "Complete-case restriction for propensity score covariates",
                tr("; ".join(f"{k}: {v} missing" for k, v in design.n_missing_by_covariate.items() if v),
                   "; ".join(f"{k}: {v} faltantes" for k, v in design.n_missing_by_covariate.items() if v)), n_inc)
        issues.append(Issue(WARNING if n_inc / max(n0, 1) > 0.05 else INFORMATION, "PS_COMPLETE_CASE", "covariates",
                            tr(f"{n_inc} participants ({100 * n_inc / max(n0, 1):.1f}%) were excluded because of missing covariate data.",
                               f"{n_inc} participantes ({100 * n_inc / max(n0, 1):.1f}%) fueron excluidos por datos faltantes en las covariables."),
                            recommendation=tr("Complete-case analysis assumes that missingness is unrelated to the outcome given the covariates; "
                                              "multiple imputation is planned for a future version.",
                                              "El análisis de casos completos supone que la ausencia de datos no se relaciona con el desenlace dadas "
                                              "las covariables; la imputación múltiple está prevista para una versión futura."),
                            n_affected=n_inc))
    df = df.loc[design.complete].copy()
    X = design.X.loc[design.complete]
    a = df[TREAT].astype(float)
    if a.nunique() < 2:
        issues.append(Issue(CRITICAL, "ADJ_ONE_GROUP", "weighting", tr("Only one treatment group remains in the analytic sample.",
                                                                          "Solo queda un grupo de tratamiento en la muestra analítica.")))
        return _empty(df, issues, log, flow, config, n0)
    ps_model = None
    if specs:
        n_params = X.shape[1] + 1
        n_min = int(min((a == 1).sum(), (a == 0).sum()))
        if n_min / n_params < th.ps_parameters_per_subject:
            issues.append(Issue(WARNING, "PS_FEW_SUBJECTS_PER_PARAMETER", "propensity_score",
                                tr(f"The propensity score model has {n_params} parameters for {n_min} participants in the smallest group "
                                   f"({n_min / n_params:.1f} per parameter).",
                                   f"El modelo de propensity score tiene {n_params} parámetros para {n_min} participantes en el grupo más "
                                   f"pequeño ({n_min / n_params:.1f} por parámetro)."),
                                recommendation=tr("Overfitting and separation are likely; simplify the coding of covariates if justified.",
                                                  "Es probable el sobreajuste y la separación; simplifique la codificación de las covariables si está justificado.")))
        try:
            sub = DesignMatrix(X, design.codings, design.complete.loc[design.complete], design.n_missing_by_covariate)
            ps_model = fit_logistic_ps(a, sub, config.survival.confidence_level, config.propensity_score.max_iter)
        except RuntimeError as exc:
            issues.append(Issue(CRITICAL, "PS_FIT_FAILED", "propensity_score", str(exc)))
            return _empty(df, issues, log, flow, config, n0)
        for w in ps_model.warnings:
            sev = CRITICAL if "did not converge" in w else WARNING
            issues.append(Issue(sev, "PS_MODEL_WARNING", "propensity_score", w))
        df[PS] = ps_model.ps
        log.add("propensity_score", "Propensity score estimated", tr(f"logistic regression, {ps_model.n_parameters} parameters",
                                                                   f"regresión logística, {ps_model.n_parameters} parámetros"), len(df), PS)
    else:
        df[PS] = float(a.mean())
    # Trimming by propensity score (explicit decision only)
    bounds = ps_trim_bounds(wcfg)
    if bounds is not None:
        keep = ps_trim_mask(df[PS], wcfg)
        n_out = int((~keep).sum())
        flow.append(FlowStep(f"Propensity score outside [{bounds[0]:g}, {bounds[1]:g}] (trimming)", len(df), n_out, len(df) - n_out,
                             kind="adjustment"))
        log.add("weighting", "Propensity score trimming", tr(f"kept {bounds[0]:g} <= PS <= {bounds[1]:g}; PS not re-estimated",
                                                              f"se conservó {bounds[0]:g} <= PS <= {bounds[1]:g}; PS no reestimado"), n_out)
        issues.append(Issue(INFORMATION, "ADJ_TRIMMING", "weighting",
                            tr(f"Trimming excluded {n_out} participants; the estimate refers to the population with PS in [{bounds[0]:g}, {bounds[1]:g}].",
                               f"El trimming excluyó a {n_out} participantes; la estimación se refiere a la población con PS en [{bounds[0]:g}, {bounds[1]:g}]."),
                            n_affected=n_out))
        df = df.loc[keep].copy()
        a = df[TREAT].astype(float)
        if a.nunique() < 2:
            issues.append(Issue(CRITICAL, "ADJ_ONE_GROUP", "weighting", tr("Only one treatment group remains after trimming.",
                                                                              "Solo queda un grupo de tratamiento después del trimming.")))
            return _empty(df, issues, log, flow, config, n0)
    method = wcfg.method
    mres = None
    if method == "matching":
        try:
            mres = match_on_ps(df[PS].to_numpy(), a.to_numpy(), wcfg.matching_ratio, wcfg.matching_caliper,
                               wcfg.matching_replacement, wcfg.matching_order)
        except ValueError as exc:
            issues.append(Issue(CRITICAL, "PSM_INVALID", "weighting", str(exc)))
            return _empty(df, issues, log, flow, config, n0)
        w_raw = mres.weights
        df[MATCH_SET] = np.where(mres.matched_set >= 0, mres.matched_set, np.nan)
        issues.extend(_matching_issues(mres, wcfg))
        cal = ("none" if mres.caliper_width is None else
               f"{wcfg.matching_caliper:g} SD of logit(PS) = {mres.caliper_width:.4f}")
        cal_es = ("sin caliper" if mres.caliper_width is None else
                  f"{wcfg.matching_caliper:g} DE del logit(PS) = {mres.caliper_width:.4f}")
        log.add("weighting", "Propensity score matching",
                tr(f"greedy nearest neighbour 1:{mres.ratio} on logit(PS), caliper {cal}, "
                   f"{'with' if mres.replace else 'without'} replacement, order '{mres.order}'; "
                   f"{mres.n_treated_matched} of {mres.n_treated} treated and {mres.n_comparator_matched} of {mres.n_comparator} comparators matched",
                   f"vecino más cercano 1:{mres.ratio} sobre el logit(PS), caliper {cal_es}, "
                   f"{'con' if mres.replace else 'sin'} reemplazo, orden '{mres.order}'; "
                   f"emparejados {mres.n_treated_matched} de {mres.n_treated} tratados y {mres.n_comparator_matched} de {mres.n_comparator} comparadores"),
                int((w_raw > 0).sum()), W_RAW)
    else:
        try:
            w_raw = compute_weights(a.to_numpy(), df[PS].to_numpy(), method)
        except NotImplementedError as exc:
            issues.append(Issue(CRITICAL, "ADJ_NOT_IMPLEMENTED", "weighting", str(exc)))
            return _empty(df, issues, log, flow, config, n0)
    df[W_RAW] = w_raw
    log.add("weighting", "Weights computed", f"method = {method}", len(df), W_RAW)
    if method == "matching" and wcfg.truncation != "none":
        issues.append(Issue(INFORMATION, "PSM_NO_TRUNCATION", "weighting",
                            tr("Weight truncation does not apply to matching and was not used.",
                               "El truncamiento de pesos no se aplica al emparejamiento y no se usó.")))
        wcfg = copy.copy(wcfg)
        wcfg.truncation = "none"
    trunc = truncate_weights(w_raw, wcfg)
    df[W] = trunc.weights
    if trunc.percentiles is not None:
        log.add("weighting", "Weight truncation",
                tr(f"percentiles {trunc.percentiles[0]:g} and {trunc.percentiles[1]:g}: bounds [{trunc.lower_bound:.4g}, {trunc.upper_bound:.4g}]",
                   f"percentiles {trunc.percentiles[0]:g} y {trunc.percentiles[1]:g}: límites [{trunc.lower_bound:.4g}, {trunc.upper_bound:.4g}]"),
                trunc.n_truncated_lower + trunc.n_truncated_upper, W)
        issues.append(Issue(INFORMATION, "ADJ_TRUNCATION", "weighting",
                            tr(f"Weights truncated at percentiles {trunc.percentiles[0]:g} and {trunc.percentiles[1]:g} "
                               f"({trunc.n_truncated_lower + trunc.n_truncated_upper} weights modified).",
                               f"Pesos truncados en los percentiles {trunc.percentiles[0]:g} y {trunc.percentiles[1]:g} "
                               f"({trunc.n_truncated_lower + trunc.n_truncated_upper} pesos modificados).")))
    else:
        log.add("weighting", "No weight truncation", tr("explicit user decision", "decisión explícita del usuario"), 0, W)
    if not compute_diagnostics:
        return AdjustmentResult(df, ps_model, trunc, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}, {}, method,
                                METHOD_ESTIMAND.get(method), flow, issues, log, n0)
    a_np = a.to_numpy()
    wsum = weight_summary(df[W].to_numpy(), a_np)
    pss = ps_summary(df[PS].to_numpy(), a_np)
    estimand = METHOD_ESTIMAND.get(method) or wcfg.estimand
    codings_used = ps_model.codings if ps_model else design.codings
    bal = balance_table(df, codings_used, a_np, df[W].to_numpy(), estimand)
    bsum = balance_summary(bal, th.smd_threshold)
    if method != "none" and bsum["n_items"] and bsum["max_smd_after"] > th.smd_threshold:
        issues.append(Issue(WARNING, "BAL_INSUFFICIENT", "diagnostics",
                            tr(f"Residual imbalance after weighting: {bsum['n_imbalanced_after']} items with |SMD| > {th.smd_threshold:g} "
                               f"(maximum {bsum['max_smd_after']:.3f}).",
                               f"Desbalance residual después de la ponderación: {bsum['n_imbalanced_after']} términos con |SMD| > {th.smd_threshold:g} "
                               f"(máximo {bsum['max_smd_after']:.3f})."),
                            detail=", ".join(bsum.get("imbalanced_after", [])),
                            recommendation=tr("Revise the functional form of the propensity score model (for example splines or interactions) "
                                              "or consider another weighting method; do not select covariates by p values.",
                                              "Revise la forma funcional del modelo de propensity score (por ejemplo, splines o interacciones) "
                                              "o considere otro método de ponderación; no seleccione covariables por valores p.")))
    pos, pos_issues = positivity_diagnostics(df[PS].to_numpy(), a_np, df[W].to_numpy(), method, th)
    issues.extend(pos_issues)
    return AdjustmentResult(df, ps_model, trunc, wsum, pss, bal, bsum, pos, method, METHOD_ESTIMAND.get(method),
                            flow, issues, log, n0, mres)


def _matching_issues(m: MatchResult, wcfg) -> list[Issue]:
    out: list[Issue] = []
    if m.n_treated_matched == 0:
        out.append(Issue(CRITICAL, "PSM_NO_MATCHES", "weighting",
                         tr("No treated participant could be matched within the caliper.",
                            "Ningún participante tratado pudo emparejarse dentro del caliper."),
                         recommendation=tr("Widen the caliper, review the propensity score model or use weighting.",
                                           "Amplíe el caliper, revise el modelo de propensity score o use ponderación.")))
        return out
    if m.n_treated_unmatched:
        frac = m.n_treated_unmatched / max(m.n_treated, 1)
        out.append(Issue(WARNING if frac > 0.05 else INFORMATION, "PSM_UNMATCHED_TREATED", "weighting",
                         tr(f"{m.n_treated_unmatched} treated participants ({100 * frac:.1f}%) had no comparator within the caliper and "
                            "were excluded from the matched analysis.",
                            f"{m.n_treated_unmatched} participantes tratados ({100 * frac:.1f}%) no tuvieron un comparador dentro del caliper "
                            "y quedaron fuera del análisis emparejado."),
                         detail=tr("The estimate refers to the matched treated participants, not to all treated participants "
                                   "(bias due to incomplete matching is possible).",
                                   "La estimación se refiere a los tratados emparejados, no a todos los tratados (es posible un sesgo por "
                                   "emparejamiento incompleto)."),
                         recommendation=tr("Describe the unmatched treated participants and compare the result with a weighting method.",
                                           "Describa a los tratados no emparejados y compare el resultado con un método de ponderación."),
                         n_affected=m.n_treated_unmatched))
    if m.ratio > 1 and m.n_sets_complete < m.n_treated_matched:
        out.append(Issue(INFORMATION, "PSM_INCOMPLETE_SETS", "weighting",
                         tr(f"{m.n_treated_matched - m.n_sets_complete} matched sets have fewer than {m.ratio} comparators; "
                            "comparators are weighted 1/k within each set.",
                            f"{m.n_treated_matched - m.n_sets_complete} conjuntos emparejados tienen menos de {m.ratio} comparadores; "
                            "los comparadores se ponderan por 1/k dentro de cada conjunto.")))
    if m.replace:
        top = float(np.max(m.weights[m.weights > 0])) if (m.weights > 0).any() else 0.0
        if top >= 5:
            out.append(Issue(WARNING, "PSM_REUSED_COMPARATORS", "weighting",
                             tr(f"With replacement, some comparators represent many treated participants (maximum weight {top:.1f}).",
                                f"Con reemplazo, algunos comparadores representan a muchos tratados (peso máximo {top:.1f})."),
                             recommendation=tr("Few comparators then drive the comparison; examine them and compare with matching "
                                               "without replacement or with weighting.",
                                               "Unos pocos comparadores determinan entonces la comparación; examínelos y compare con el "
                                               "emparejamiento sin reemplazo o con la ponderación.")))
        out.append(Issue(WARNING, "PSM_REPLACEMENT_VARIANCE", "weighting",
                         tr("Matching with replacement: the robust variance does not account for the repeated use of comparators.",
                            "Emparejamiento con reemplazo: la varianza robusta no considera el uso repetido de los comparadores."),
                         recommendation=tr("Use the bootstrap confidence interval for inference.",
                                           "Use el intervalo de confianza bootstrap para la inferencia.")))
    return out


def _empty(df, issues, log, flow, config, n0) -> AdjustmentResult:
    df = df.copy()
    df[W] = 1.0
    return AdjustmentResult(df, None, None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}, {},
                            config.weighting.method, METHOD_ESTIMAND.get(config.weighting.method), flow, issues, log, n0)
