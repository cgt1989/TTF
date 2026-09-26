"""Confounding adjustment layer: analytic sample, propensity score, weights, diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.adjustment.balance import balance_summary, balance_table
from ttf.adjustment.positivity import positivity_diagnostics, ps_summary
from ttf.adjustment.propensity import CovariateCoding, DesignMatrix, PSModel, build_design, fit_logistic_ps
from ttf.adjustment.weighting import (compute_weights, ps_trim_bounds, ps_trim_mask, truncate_weights,
                                      weight_summary, TruncationResult)
from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue, ProcessingLog
from ttf.config import METHOD_ESTIMAND, StudyConfig
from ttf.design.cohort import TREAT
from ttf.design.population import FlowStep

PS = "ttf_ps"
W_RAW = "ttf_weight_untruncated"
W = "ttf_weight"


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

    @property
    def weights(self) -> np.ndarray:
        return self.data[W].to_numpy(float)

    @property
    def treat(self) -> np.ndarray:
        return self.data[TREAT].to_numpy(float)


def check_estimand(config: StudyConfig) -> list[Issue]:
    m, est = config.weighting.method, config.weighting.estimand
    implied = METHOD_ESTIMAND.get(m)
    if m in ("matching", "ipwra", "aipw"):
        return [Issue(CRITICAL, "ADJ_NOT_IMPLEMENTED", "weighting", f"The '{m}' method is planned for a future version.")]
    if implied is not None and implied != est:
        return [Issue(CRITICAL, "ADJ_ESTIMAND_MISMATCH", "weighting",
                      f"The '{m}' method targets the {implied}, but the selected estimand is the {est}.",
                      recommendation=f"Select the {implied} as estimand or choose a method that targets the {est}.")]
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
                            "No baseline covariates were selected for the propensity score."))
    design = build_design(df, specs, config.propensity_score.missing_data, codings)
    incomplete = ~design.complete
    if incomplete.any():
        n_inc = int(incomplete.sum())
        flow.append(FlowStep("Missing baseline covariate data (complete-case analysis)", n0, n_inc, n0 - n_inc, kind="adjustment"))
        log.add("adjustment", "Complete-case restriction for propensity score covariates",
                "; ".join(f"{k}: {v} missing" for k, v in design.n_missing_by_covariate.items() if v), n_inc)
        issues.append(Issue(WARNING if n_inc / max(n0, 1) > 0.05 else INFORMATION, "PS_COMPLETE_CASE", "covariates",
                            f"{n_inc} participants ({100 * n_inc / max(n0, 1):.1f}%) were excluded because of missing covariate data.",
                            recommendation="Complete-case analysis assumes that missingness is unrelated to the outcome given the covariates; "
                                           "multiple imputation is planned for a future version.",
                            n_affected=n_inc))
    df = df.loc[design.complete].copy()
    X = design.X.loc[design.complete]
    a = df[TREAT].astype(float)
    if a.nunique() < 2:
        issues.append(Issue(CRITICAL, "ADJ_ONE_GROUP", "weighting", "Only one treatment group remains in the analytic sample."))
        return _empty(df, issues, log, flow, config, n0)
    ps_model = None
    if specs:
        n_params = X.shape[1] + 1
        n_min = int(min((a == 1).sum(), (a == 0).sum()))
        if n_min / n_params < th.ps_parameters_per_subject:
            issues.append(Issue(WARNING, "PS_FEW_SUBJECTS_PER_PARAMETER", "propensity_score",
                                f"The propensity score model has {n_params} parameters for {n_min} participants in the smallest group "
                                f"({n_min / n_params:.1f} per parameter).",
                                recommendation="Overfitting and separation are likely; simplify the coding of covariates if justified."))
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
        log.add("propensity_score", "Propensity score estimated", f"logistic regression, {ps_model.n_parameters} parameters", len(df), PS)
    else:
        df[PS] = float(a.mean())
    # Trimming by propensity score (explicit decision only)
    bounds = ps_trim_bounds(wcfg)
    if bounds is not None:
        keep = ps_trim_mask(df[PS], wcfg)
        n_out = int((~keep).sum())
        flow.append(FlowStep(f"Propensity score outside [{bounds[0]:g}, {bounds[1]:g}] (trimming)", len(df), n_out, len(df) - n_out,
                             kind="adjustment"))
        log.add("weighting", "Propensity score trimming", f"kept {bounds[0]:g} <= PS <= {bounds[1]:g}; PS not re-estimated", n_out)
        issues.append(Issue(INFORMATION, "ADJ_TRIMMING", "weighting",
                            f"Trimming excluded {n_out} participants; the estimate refers to the population with PS in [{bounds[0]:g}, {bounds[1]:g}].",
                            n_affected=n_out))
        df = df.loc[keep].copy()
        a = df[TREAT].astype(float)
        if a.nunique() < 2:
            issues.append(Issue(CRITICAL, "ADJ_ONE_GROUP", "weighting", "Only one treatment group remains after trimming."))
            return _empty(df, issues, log, flow, config, n0)
    method = wcfg.method
    try:
        w_raw = compute_weights(a.to_numpy(), df[PS].to_numpy(), method)
    except NotImplementedError as exc:
        issues.append(Issue(CRITICAL, "ADJ_NOT_IMPLEMENTED", "weighting", str(exc)))
        return _empty(df, issues, log, flow, config, n0)
    df[W_RAW] = w_raw
    log.add("weighting", "Weights computed", f"method = {method}", len(df), W_RAW)
    trunc = truncate_weights(w_raw, wcfg)
    df[W] = trunc.weights
    if trunc.percentiles is not None:
        log.add("weighting", "Weight truncation",
                f"percentiles {trunc.percentiles[0]:g} and {trunc.percentiles[1]:g}: bounds [{trunc.lower_bound:.4g}, {trunc.upper_bound:.4g}]",
                trunc.n_truncated_lower + trunc.n_truncated_upper, W)
        issues.append(Issue(INFORMATION, "ADJ_TRUNCATION", "weighting",
                            f"Weights truncated at percentiles {trunc.percentiles[0]:g} and {trunc.percentiles[1]:g} "
                            f"({trunc.n_truncated_lower + trunc.n_truncated_upper} weights modified)."))
    else:
        log.add("weighting", "No weight truncation", "explicit user decision", 0, W)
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
                            f"Residual imbalance after weighting: {bsum['n_imbalanced_after']} items with |SMD| > {th.smd_threshold:g} "
                            f"(maximum {bsum['max_smd_after']:.3f}).",
                            detail=", ".join(bsum.get("imbalanced_after", [])),
                            recommendation="Revise the functional form of the propensity score model (for example splines or interactions) "
                                           "or consider another weighting method; do not select covariates by p values."))
    pos, pos_issues = positivity_diagnostics(df[PS].to_numpy(), a_np, df[W].to_numpy(), method, th)
    issues.extend(pos_issues)
    return AdjustmentResult(df, ps_model, trunc, wsum, pss, bal, bsum, pos, method, METHOD_ESTIMAND.get(method),
                            flow, issues, log, n0)


def _empty(df, issues, log, flow, config, n0) -> AdjustmentResult:
    df = df.copy()
    df[W] = 1.0
    return AdjustmentResult(df, None, None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}, {},
                            config.weighting.method, METHOD_ESTIMAND.get(config.weighting.method), flow, issues, log, n0)
