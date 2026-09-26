"""Positivity diagnostics based on the propensity score and the weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, INFORMATION, WARNING, Issue
from ttf.i18n import tr
from ttf.adjustment.weighting import effective_sample_size
from ttf.config import ValidationThresholds


def ps_summary(ps: np.ndarray, a: np.ndarray) -> pd.DataFrame:
    rows = []
    for label, m in (("Treatment", a == 1), ("Comparator", a == 0), ("Overall", np.ones_like(a, bool))):
        x = np.asarray(ps)[m]
        if x.size == 0:
            continue
        q = np.percentile(x, [1, 2.5, 5, 25, 50, 75, 95, 97.5, 99])
        rows.append({"group": label, "n": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
                     "min": float(x.min()), "p1": q[0], "p2.5": q[1], "p5": q[2], "p25": q[3], "median": q[4], "p75": q[5],
                     "p95": q[6], "p97.5": q[7], "p99": q[8], "max": float(x.max())})
    return pd.DataFrame(rows)


def positivity_diagnostics(ps: np.ndarray, a: np.ndarray, w: np.ndarray, method: str,
                           th: ValidationThresholds = ValidationThresholds()) -> tuple[dict, list[Issue]]:
    ps = np.asarray(ps, float)
    a = np.asarray(a, float)
    w = np.asarray(w, float)
    issues: list[Issue] = []
    t, c = a == 1, a == 0
    lo_cs = max(ps[t].min(), ps[c].min())
    hi_cs = min(ps[t].max(), ps[c].max())
    outside = (ps < lo_cs) | (ps > hi_cs)
    n_low = int((ps < th.ps_extreme_low).sum())
    n_high = int((ps > th.ps_extreme_high).sum())
    n_low_01 = int((ps < 0.01).sum())
    n_high_99 = int((ps > 0.99).sum())
    ess_t, ess_c = effective_sample_size(w[t]), effective_sample_size(w[c])
    diag = {
        "common_support_lower": float(lo_cs),
        "common_support_upper": float(hi_cs),
        "n_outside_common_support": int(outside.sum()),
        "n_outside_common_support_treated": int((outside & t).sum()),
        "n_outside_common_support_comparator": int((outside & c).sum()),
        "n_ps_below_low": n_low,
        "n_ps_above_high": n_high,
        "ps_low_threshold": th.ps_extreme_low,
        "ps_high_threshold": th.ps_extreme_high,
        "n_ps_below_0.01": n_low_01,
        "n_ps_above_0.99": n_high_99,
        "max_weight": float(w.max()),
        "ess_treated": ess_t,
        "ess_comparator": ess_c,
        "ess_total": effective_sample_size(w),
        "ess_fraction_treated": ess_t / max(int(t.sum()), 1),
        "ess_fraction_comparator": ess_c / max(int(c.sum()), 1),
    }
    if outside.any():
        frac = outside.mean()
        issues.append(Issue(WARNING if frac < 0.10 else CRITICAL, "POS_NO_COMMON_SUPPORT", "diagnostics",
                            tr(f"{int(outside.sum())} participants ({100 * frac:.1f}%) have propensity scores outside the region of common support "
                               f"[{lo_cs:.3f}, {hi_cs:.3f}].",
                               f"{int(outside.sum())} participantes ({100 * frac:.1f}%) tienen propensity scores fuera de la región de soporte común "
                               f"[{lo_cs:.3f}, {hi_cs:.3f}]."),
                            recommendation=tr("Inspect the propensity score distributions; consider restricting the population or trimming, "
                                              "and report how the target population changes.",
                                              "Revise las distribuciones del propensity score; considere restringir la población o aplicar trimming "
                                              "e informe cómo cambia la población objetivo."),
                            n_affected=int(outside.sum())))
    if n_low_01 or n_high_99:
        issues.append(Issue(WARNING, "POS_PS_NEAR_0_1", "diagnostics",
                            tr(f"Propensity scores very close to 0 or 1 (<0.01: {n_low_01}; >0.99: {n_high_99}).",
                               f"Propensity scores muy cercanos a 0 o 1 (<0,01: {n_low_01}; >0,99: {n_high_99})."),
                            detail=tr("These individuals are almost deterministically treated or untreated given their covariates.",
                                      "Dadas sus covariables, estos individuos reciben o no el tratamiento de forma casi determinista."),
                            recommendation=tr("Review eligibility criteria and the propensity score specification (possible structural positivity violation).",
                                              "Revise los criterios de elegibilidad y la especificación del propensity score (posible violación estructural de la positividad).")))
    elif n_low or n_high:
        issues.append(Issue(INFORMATION, "POS_PS_EXTREME", "diagnostics",
                            tr(f"Propensity scores below {th.ps_extreme_low} ({n_low}) or above {th.ps_extreme_high} ({n_high}).",
                               f"Propensity scores menores que {th.ps_extreme_low} ({n_low}) o mayores que {th.ps_extreme_high} ({n_high}).")))
    if method in ("iptw", "stabilized_iptw", "att"):
        if w.max() > th.max_weight_warning:
            issues.append(Issue(WARNING, "POS_EXTREME_WEIGHTS", "diagnostics",
                                tr(f"Maximum weight {w.max():.1f} exceeds {th.max_weight_warning:g}.",
                                   f"El peso máximo, {w.max():.1f}, supera {th.max_weight_warning:g}."),
                                recommendation=tr("Consider weight truncation as a sensitivity analysis, overlap weights, "
                                                  "or a revised target population. Report the decision.",
                                                  "Considere el truncamiento de pesos como análisis de sensibilidad, la ponderación por solapamiento "
                                                  "o una población objetivo revisada. Informe la decisión."),
                                n_affected=int((w > th.max_weight_warning).sum())))
    for label, frac in (("treatment", diag["ess_fraction_treated"]), ("comparator", diag["ess_fraction_comparator"])):
        if method not in ("none", "matching") and frac < th.ess_fraction_warning:
            issues.append(Issue(WARNING, "POS_LOW_ESS", "diagnostics",
                                tr(f"The effective sample size of the {label} group is {100 * frac:.0f}% of its actual size.",
                                   f"El tamaño muestral efectivo del grupo {'tratamiento' if label == 'treatment' else 'comparador'} es el "
                                   f"{100 * frac:.0f}% de su tamaño real."),
                                recommendation=tr("Large loss of effective sample size indicates influential weights and reduced precision.",
                                                  "Una gran pérdida de tamaño muestral efectivo indica pesos influyentes y menor precisión.")))
    return diag, issues
