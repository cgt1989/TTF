"""Figures of the cost-effectiveness analysis (same visual style as the clinical report)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ttf.reporting.figures import C_COMP, C_TREAT, GRID, INK, MUTED, plt
from ttf.economics.labels import QUADRANT, lab

INK2 = "#52514e"
C_OK = "#2a78d6"
C_NO = "#eb6834"

_T = {
    "en": {"plane": "Cost-effectiveness plane", "dE": "Incremental effectiveness", "dC": "Incremental cost", "psa": "PSA simulations",
           "est": "Base case", "ell": "95% confidence ellipse (sampling)", "wtp": "WTP", "ceac": "Cost-effectiveness acceptability curve",
           "p": "Probability of the highest net monetary benefit", "tornado": "One-way sensitivity analysis (tornado diagram)",
           "low": "Low value", "high": "High value", "base": "Base case", "twoway": "Two-way sensitivity analysis",
           "extrap": "Observed and extrapolated survival", "obs": "Observed period", "ext": "Extrapolated period", "km": "Kaplan-Meier",
           "surv": "Survival probability", "time": "Time", "costs": "Mean cost per patient by category", "m": "millions",
           "icer": "ICER", "inmb": "Incremental net monetary benefit", "below": "INMB > 0 (ICER ≤ WTP if more effective and more costly)", "above": "INMB ≤ 0"},
    "es": {"plane": "Plano de costo-efectividad", "dE": "Efectividad incremental", "dC": "Costo incremental",
           "psa": "Simulaciones del PSA", "est": "Caso base", "ell": "Elipse de confianza del 95% (muestral)", "wtp": "DAP",
           "ceac": "Curva de aceptabilidad de costo-efectividad", "p": "Probabilidad del mayor beneficio monetario neto",
           "tornado": "Análisis de sensibilidad univariado (diagrama de tornado)", "low": "Valor bajo", "high": "Valor alto",
           "base": "Caso base", "twoway": "Análisis de sensibilidad de dos vías", "extrap": "Supervivencia observada y extrapolada",
           "obs": "Periodo observado", "ext": "Periodo extrapolado", "km": "Kaplan-Meier", "surv": "Probabilidad de supervivencia",
           "time": "Tiempo", "costs": "Costo medio por paciente según categoría", "m": "millones", "icer": "ICER",
           "inmb": "Beneficio monetario neto incremental", "below": "BMNI > 0 (ICER ≤ DAP si es más efectiva y más costosa)", "above": "BMNI ≤ 0"},
}


def _t(lang: str) -> dict:
    return _T.get(lang, _T["en"])


def money_scale(values) -> tuple[float, str]:
    v = np.nanmax(np.abs(np.asarray(values, float))) if np.size(values) else 0.0
    if v >= 1e9:
        return 1e9, "×10⁹"
    if v >= 1e6:
        return 1e6, "×10⁶"
    if v >= 1e3:
        return 1e3, "×10³"
    return 1.0, ""


def fmt_money(x: float, currency: str = "", digits: int = 0) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    s = f"{x:,.{digits}f}".replace(",", "\u202f")   # narrow space as thousands separator (valid in English and Spanish)
    return f"{s} {currency}".strip()


def _num(v: float) -> str:
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def ce_plane(d_effect: float, d_cost: float, psa: Optional[pd.DataFrame] = None, cov: Optional[np.ndarray] = None,
             wtp: Optional[list] = None, currency: str = "", effect_label: str = "", lang: str = "en"):
    T = _t(lang)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    xs = [d_effect] + (list(psa["incremental_effect"]) if psa is not None else [])
    ys = [d_cost] + (list(psa["incremental_cost"]) if psa is not None else [])
    div, suf = money_scale(ys)
    if psa is not None:
        ax.scatter(psa["incremental_effect"], psa["incremental_cost"] / div, s=5, color=C_TREAT, alpha=0.18, lw=0, label=T["psa"])
    if cov is not None and np.all(np.isfinite(cov)):
        vals, vecs = np.linalg.eigh(cov)
        ang = np.linspace(0, 2 * np.pi, 200)
        r = np.sqrt(5.991)  # chi-square(2) 95%
        pts = (vecs @ (np.sqrt(np.clip(vals, 0, None))[:, None] * np.vstack([np.cos(ang), np.sin(ang)]))) * r
        ax.plot(d_effect + pts[0], (d_cost + pts[1]) / div, color=INK, lw=1.2, ls="--", label=T["ell"])
        xs += list(d_effect + pts[0])
        ys += list(d_cost + pts[1])
    ax.scatter([d_effect], [d_cost / div], s=70, color=C_COMP, edgecolor=INK, zorder=5, label=T["est"])
    x0, x1 = np.nanmin(xs + [0]), np.nanmax(xs + [0])
    y0, y1 = np.nanmin(ys + [0]) / div, np.nanmax(ys + [0]) / div
    px, py = (x1 - x0) * 0.12 or 1.0, (y1 - y0) * 0.12 or 1.0
    ax.set_xlim(x0 - px, x1 + px)
    ax.set_ylim(y0 - py, y1 + py)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.axvline(0, color=INK2, lw=0.9)
    for j, lam in enumerate(wtp or []):
        xx = np.array(ax.get_xlim())
        ax.plot(xx, lam * xx / div, color=MUTED, lw=1, ls=(0, (4, 3)) if j else "-", label=f"{T['wtp']} = {fmt_money(lam, currency)}")
    ax.set_xlim(x0 - px, x1 + px)
    ax.set_ylim(y0 - py, y1 + py)
    # quadrant labels (text in addition to position)
    for key, (hx, hy, ha, va) in {"NE": (0.98, 0.98, "right", "top"), "NW": (0.02, 0.98, "left", "top"),
                                  "SE": (0.98, 0.02, "right", "bottom"), "SW": (0.02, 0.02, "left", "bottom")}.items():
        ax.text(hx, hy, lab(QUADRANT, key, lang), transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color=INK2,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f5f4f1", ec=GRID))
    ax.set_xlabel(f"{T['dE']} ({effect_label})" if effect_label else T["dE"])
    ax.set_ylabel(f"{T['dC']} ({currency} {suf})".replace("  ", " ").replace("( ", "(").replace(" )", ")"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8.5)
    ax.set_title(T["plane"], loc="left")
    fig.tight_layout()
    return fig


def ceac_plot(ceac: pd.DataFrame, labels: tuple, wtp: Optional[list] = None, currency: str = "", unit_label: str = "", lang: str = "en"):
    T = _t(lang)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    div, suf = money_scale(ceac["wtp"])
    ax.plot(ceac["wtp"] / div, ceac["p_treated"], color=C_TREAT, lw=2, label=labels[0])
    ax.plot(ceac["wtp"] / div, ceac["p_comparator"], color=C_COMP, lw=2, label=labels[1])
    for lam in wtp or []:
        ax.axvline(lam / div, color=MUTED, lw=1, ls="--")
        ax.text(lam / div, 0.5, f" {T['wtp']} {fmt_money(lam, currency)}", rotation=90, fontsize=8, color=INK2, ha="left",
                va="center")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(0, ceac["wtp"].max() / div)
    ax.set_ylabel(T["p"])
    ax.set_xlabel(f"{T['wtp']} ({currency} {suf} {unit_label})".replace("  ", " "))
    ax.legend(frameon=False, loc="center right")
    ax.set_title(T["ceac"], loc="left")
    fig.tight_layout()
    return fig


def tornado(owsa: pd.DataFrame, base_value: float, outcome: str = "icer", currency: str = "", lang: str = "en"):
    T = _t(lang)
    col_l, col_h = f"{outcome}_low", f"{outcome}_high"
    df = owsa[np.isfinite(owsa[col_l]) & np.isfinite(owsa[col_h])].copy()
    df["span"] = (df[col_h] - df[col_l]).abs()
    df = df.sort_values("span", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * max(len(df), 3) + 1.4))
    div, suf = money_scale(list(df[col_l]) + list(df[col_h]) + [base_value])
    y = np.arange(len(df))
    for i, (_, r) in enumerate(df.iterrows()):
        lo, hi = r[col_l] / div, r[col_h] / div
        b = base_value / div
        ax.barh(i, lo - b, left=b, color=C_TREAT, height=0.6, label=T["low"] if i == 0 else None)
        ax.barh(i, hi - b, left=b, color=C_COMP, height=0.6, label=T["high"] if i == 0 else None)
    ax.axvline(base_value / div, color=INK, lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([str(p) for p in df["parameter"]], fontsize=8.5)
    ax.set_xlabel(f"{T[outcome]} ({currency} {suf})".replace("  ", " "))
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_title(T["tornado"], loc="left")
    fig.tight_layout()
    return fig


def two_way_plot(tw: dict, currency: str = "", lang: str = "en"):
    T = _t(lang)
    icers = tw["icer"]
    k1, k2 = icers.shape
    fig, ax = plt.subplots(figsize=(1.25 * k2 + 3.0, 0.62 * k1 + 1.8))
    lam = tw.get("wtp")
    color = np.zeros((k1, k2, 3))
    for i in range(k1):
        for j in range(k2):
            sit = tw["situation"][i, j]
            ok = (sit == "dominant") or (lam is not None and sit == "NE" and icers[i, j] <= lam) or \
                 (lam is not None and sit == "SW" and icers[i, j] >= lam)
            color[i, j] = (0.80, 0.88, 0.97) if ok else (0.99, 0.87, 0.80)
    ax.imshow(color, aspect="auto")
    div, suf = money_scale(icers[np.isfinite(icers)]) if np.isfinite(icers).any() else (1.0, "")
    for i in range(k1):
        for j in range(k2):
            v = icers[i, j]
            ax.text(j, i, "NA" if not np.isfinite(v) else f"{v / div:,.1f}", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(k2))
    ax.set_xticklabels([_num(v) for v in tw["b_values"]], fontsize=8)
    ax.set_yticks(range(k1))
    ax.set_yticklabels([_num(v) for v in tw["a_values"]], fontsize=8)
    ax.set_xlabel(tw["b"])
    ax.set_ylabel(tw["a"])
    ax.set_title(f"{T['twoway']}: ICER ({currency} {suf})".replace("  ", " "), loc="left", fontsize=10.5)
    ax.grid(False)
    if lam is not None:
        note = f"{T['wtp']} = {fmt_money(lam, currency)}. " + (f"Azul: {T['below']}. Naranja: {T['above']}." if lang == "es"
                                                                  else f"Blue: {T['below']}. Orange: {T['above']}.")
        fig.text(0.01, 0.01, note, fontsize=8, color=INK2, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    return fig


def extrapolation_plot(curves: list, km: list, fits: dict, chosen: Optional[str], horizon: float, followup: list, labels: tuple,
                       time_unit: str = "months", lang: str = "en", model_labels: Optional[dict] = None):
    """Kaplan-Meier and fitted curves by strategy; the extrapolated period is shaded and labelled."""
    T = _t(lang)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
    palette = ["#16324f", "#2a78d6", "#1a7f37", "#9a6700", "#b3261e", "#7b61a8"]
    grid = np.linspace(0, horizon, 400)
    for ax, arm, lbl in zip(axes, (1, 0), labels):
        kt, ks = km[arm]
        fu = followup[arm]
        ax.axvspan(fu, horizon, color="#f1f0ec", zorder=0)
        ax.text(fu / 2, 1.03, T["obs"], ha="center", fontsize=8, color=INK2)
        if horizon > fu:
            ax.text((fu + horizon) / 2, 1.03, T["ext"], ha="center", fontsize=8, color=INK2)
        ax.axvline(fu, color=MUTED, lw=0.9, ls=":")
        ax.step(np.r_[0, kt], np.r_[1, ks], where="post", color=INK, lw=1.8, label=T["km"])
        for c, (m, f) in zip(palette, fits.get(arm, {}).items()):
            is_c = m == chosen
            ax.plot(grid, f.survival(grid), color=c, lw=2.2 if is_c else 1.0, alpha=1 if is_c else 0.75,
                    label=(model_labels or {}).get(m, m) + (" ✓" if is_c else ""))
        ax.set_xlim(0, horizon)
        ax.set_ylim(0, 1.08)
        ax.set_title(lbl, loc="left", fontsize=10)
        ax.set_xlabel(f"{T['time']} ({time_unit})")
    axes[0].set_ylabel(T["surv"])
    h, lbls = axes[1].get_legend_handles_labels()
    fig.legend(h, lbls, frameon=False, fontsize=8.5, loc="lower center", ncol=min(len(lbls), 7))
    fig.suptitle(T["extrap"], x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


def cost_breakdown(table: pd.DataFrame, labels: tuple, currency: str = "", lang: str = "en"):
    T = _t(lang)
    df = table[table["category"] != "Total"]
    div, suf = money_scale(list(df["treated"]) + list(df["comparator"]))
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * max(len(df), 3) + 1.3))
    ax.barh(y - 0.2, df["treated"] / div, height=0.38, color=C_TREAT, label=labels[0])
    ax.barh(y + 0.2, df["comparator"] / div, height=0.38, color=C_COMP, label=labels[1])
    ax.set_yticks(y)
    ax.set_yticklabels(df["category"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"{currency} {suf}".strip())
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(T["costs"], loc="left")
    fig.tight_layout()
    return fig
