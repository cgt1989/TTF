"""Static figures (matplotlib) shared by the user interface and the report.

Visual conventions: treatment strategy in blue, comparator in orange (a
validated colour-blind-safe pair), recessive hairline grids, 1.5 pt lines,
confidence bands as light washes, a legend for every figure with two or more
series, and text always in neutral ink.
"""

from __future__ import annotations

import base64
import io
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8b8a85"
GRID = "#e6e5e1"
C_TREAT = "#2a78d6"
C_COMP = "#eb6834"
C_BEFORE = "#8b8a85"
C_AFTER = "#2a78d6"
C_REF = "#b5b3ad"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlecolor": INK, "text.color": INK, "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
    "font.family": "DejaVu Sans",
})


def to_png(fig, dpi: int = 160) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def to_base64(fig, dpi: int = 160) -> str:
    return base64.b64encode(to_png(fig, dpi)).decode("ascii")


TXT = {
    "en": {
        "flow": "Participant flow", "source": "Records in the source data", "excluded": "Excluded", "not_meeting": "Not meeting",
        "ps_title": "Propensity score distribution", "ps": "Propensity score", "count": "Count", "unweighted": "unweighted",
        "pseudo": "Weighted pseudo-population", "w_title": "Distribution of weights", "weight": "Weight", "median": "median",
        "max": "max", "love": "Covariate balance (Love plot)", "unadj": "Unadjusted", "weighted": "Weighted",
        "smd": "Standardized mean difference (reference lines at ±{t:g})", "surv": "Survival probability",
        "time": "Time since time zero ({u})", "at_risk": "Number at risk", "km_u": "Kaplan-Meier (unweighted)",
        "km_w": "Kaplan-Meier (weighted)", "km_m": "Kaplan-Meier (matched sample)", "sch": "Scaled Schoenfeld residuals", "smooth": "Smoothed β(t)",
        "cox": "Cox estimate (β = {b:.3f})", "null": "No effect (β = 0)", "beta": "β(t) for {t} (log hazard ratio)",
        "gt": "Grambsch-Therneau test ({tr} transform): p = {p:.3g}", "loglog": "Log-minus-log survival", "logt": "log(time, {u})",
        "forest": "Sensitivity analyses", "hr": "Hazard ratio (95% CI)", "timeaxis": "Time", "matched": "Matched",
        "matched_sample": "Matched sample",
        "units": {"days": "days", "weeks": "weeks", "months": "months", "years": "years"},
    },
    "es": {
        "flow": "Flujo de participantes", "source": "Registros en la fuente de datos", "excluded": "Excluidos", "not_meeting": "No cumplen",
        "ps_title": "Distribución del propensity score", "ps": "Propensity score", "count": "Frecuencia", "unweighted": "sin ponderar",
        "pseudo": "Pseudopoblación ponderada", "w_title": "Distribución de los pesos", "weight": "Peso", "median": "mediana",
        "max": "máx.", "love": "Balance de covariables (Love plot)", "unadj": "Sin ajustar", "weighted": "Ponderado",
        "smd": "Diferencia de medias estandarizada (líneas de referencia en ±{t:g})", "surv": "Probabilidad de supervivencia",
        "time": "Tiempo desde el tiempo cero ({u})", "at_risk": "Número en riesgo", "km_u": "Kaplan-Meier (sin ponderar)",
        "km_w": "Kaplan-Meier (ponderado)", "km_m": "Kaplan-Meier (muestra emparejada)", "sch": "Residuos de Schoenfeld escalados", "smooth": "β(t) suavizado",
        "cox": "Estimación de Cox (β = {b:.3f})", "null": "Sin efecto (β = 0)", "beta": "β(t) para {t} (log hazard ratio)",
        "gt": "Prueba de Grambsch-Therneau (transformación {tr}): p = {p:.3g}", "loglog": "Supervivencia log(−log)",
        "logt": "log(tiempo, {u})", "forest": "Análisis de sensibilidad", "hr": "Hazard ratio (IC 95%)", "timeaxis": "Tiempo",
        "matched": "Emparejado", "matched_sample": "Muestra emparejada",
        "units": {"days": "días", "weeks": "semanas", "months": "meses", "years": "años"},
    },
}


FLOW_ES = {
    "Not assigned to either treatment strategy": "No asignados a ninguna de las estrategias comparadas",
    "Missing baseline covariate data (complete-case analysis)": "Datos faltantes en covariables basales (análisis de casos completos)",
    "Missing outcome (complete-case analysis)": "Desenlace faltante (análisis de casos completos)",
    "Negative follow-up time (excluded by explicit decision)": "Seguimiento negativo (excluidos por decisión explícita)",
}


def _tx(lang: str) -> dict:
    return TXT.get(lang, TXT["en"])


def _n(n: int, lang: str) -> str:
    return f"{n}" if lang == "es" else f"{n:,}"


def flow_label(label: str, lang: str) -> str:
    if lang == "es":
        if label in FLOW_ES:
            return FLOW_ES[label]
        if label.startswith("Propensity score outside"):
            return label.replace("Propensity score outside", "Propensity score fuera de")
        for en, es in (("Include if ", "Incluir si "), ("Exclude if ", "Excluir si ")):
            if label.startswith(en):
                out = es + label[len(en):]
                for a, b in ((" is missing", " ausente"), (" is not missing", " disponible"), (" not in ", " no en "), (" in ", " en ")):
                    out = out.replace(a, b)
                return out
    return label


# ---------------------------------------------------------------------------
# Participant flow
# ---------------------------------------------------------------------------


def flow_diagram(flow: list, n_initial: int, n_treated: int, n_comparator: int, labels: tuple[str, str], lang: str = "en"):
    import textwrap

    tx = _tx(lang)
    n_rows = len(flow) + 2
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 0.82 * n_rows))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n_rows + 0.4)
    box = dict(boxstyle="round,pad=0.45", fc="#f5f4f1", ec=GRID, lw=1)
    exc = dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=GRID, lw=1)
    y = n_rows - 0.2
    ax.text(3.0, y, f"{tx['source']}\nn = {_n(n_initial, lang)}", ha="center", va="center", bbox=box, fontsize=9.5)
    for f in flow:
        d = f.to_dict() if hasattr(f, "to_dict") else f
        y_next = y - 1
        ax.annotate("", xy=(3.0, y_next + 0.28), xytext=(3.0, y - 0.28), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
        prefix = tx["not_meeting"] if d.get("kind") == "inclusion" else tx["excluded"]
        label = "\n".join(textwrap.wrap(f"{prefix}: {flow_label(d['label'], lang)}", 46))
        ax.annotate("", xy=(5.5, y - 0.5), xytext=(3.0, y - 0.5), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))
        ax.text(5.6, y - 0.5, f"{label}\nn = {_n(d['n_excluded'], lang)} ({d['pct_excluded']:.1f}%)", ha="left", va="center",
                bbox=exc, fontsize=8.2, color=INK_2)
        ax.text(3.0, y_next, f"n = {_n(d['n_after'], lang)}", ha="center", va="center", bbox=box, fontsize=9.5)
        y = y_next
    y_arm = y - 1
    for x, lab, n, col in ((1.6, labels[0], n_treated, C_TREAT), (4.4, labels[1], n_comparator, C_COMP)):
        ax.annotate("", xy=(x, y_arm + 0.3), xytext=(3.0, y - 0.28), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
        ax.text(x, y_arm, f"{lab}\nn = {_n(n, lang)}", ha="center", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.45", fc=SURFACE, ec=col, lw=1.6))
    ax.set_title(tx["flow"])
    return fig


# ---------------------------------------------------------------------------
# Propensity score and weights
# ---------------------------------------------------------------------------


def ps_distribution(ps: np.ndarray, a: np.ndarray, labels: tuple[str, str], w: Optional[np.ndarray] = None, lang: str = "en",
                    matched: bool = False):
    tx = _tx(lang)
    ps, a = np.asarray(ps), np.asarray(a)
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    h1, _ = np.histogram(ps[a == 1], bins=bins)
    h0, _ = np.histogram(ps[a == 0], bins=bins)
    width = (bins[1] - bins[0]) * 0.86
    centers = (bins[:-1] + bins[1:]) / 2
    ax.bar(centers, h1, width=width, color=C_TREAT, alpha=0.85, label=f"{labels[0]} ({tx['unweighted']})")
    ax.bar(centers, -h0, width=width, color=C_COMP, alpha=0.85, label=f"{labels[1]} ({tx['unweighted']})")
    if w is not None:
        w = np.asarray(w)
        wh1, _ = np.histogram(ps[a == 1], bins=bins, weights=w[a == 1])
        wh0, _ = np.histogram(ps[a == 0], bins=bins, weights=w[a == 0])
        ax.step(bins, np.append(wh1, wh1[-1]), where="post", color=INK, lw=1.0, label=tx["matched_sample"] if matched else tx["pseudo"])
        ax.step(bins, -np.append(wh0, wh0[-1]), where="post", color=INK, lw=1.0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(0, 1)
    yt = ax.get_yticks()
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{abs(int(v))}" for v in yt])
    ax.set_xlabel(tx["ps"])
    ax.set_ylabel(f"{tx['count']}  (↑ {labels[0]} · ↓ {labels[1]})")
    ax.legend(loc="upper left")
    ax.set_title(tx["ps_title"])
    return fig


def weight_distribution(w: np.ndarray, a: np.ndarray, labels: tuple[str, str], lang: str = "en"):
    tx = _tx(lang)
    w, a = np.asarray(w), np.asarray(a)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for ax, m, lab, col in ((axes[0], a == 1, labels[0], C_TREAT), (axes[1], a == 0, labels[1], C_COMP)):
        x = w[m]
        ax.hist(x, bins=40, color=col, alpha=0.85, rwidth=0.9)
        ax.axvline(np.median(x), color=INK, lw=1)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel(tx["weight"])
        ax.text(0.98, 0.95, f"{tx['median']} {np.median(x):.2f}\n{tx['max']} {x.max():.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=INK_2)
    axes[0].set_ylabel(tx["count"])
    fig.suptitle(tx["w_title"], x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def love_plot(balance: pd.DataFrame, threshold: float = 0.10, lang: str = "en", matched: bool = False):
    tx = _tx(lang)
    b = balance.iloc[::-1]
    n = len(b)
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.28 * n + 1.2)))
    y = np.arange(n)
    ax.axvline(0, color=MUTED, lw=0.8)
    for t in (-threshold, threshold):
        ax.axvline(t, color=C_REF, lw=0.9)
    ax.scatter(b["smd_unweighted"], y, s=34, facecolors=SURFACE, edgecolors=C_BEFORE, linewidths=1.4, label=tx["unadj"], zorder=3)
    ax.scatter(b["smd_weighted"], y, s=34, color=C_AFTER, edgecolors=SURFACE, linewidths=1.0, label=tx["matched"] if matched else tx["weighted"], zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(b["label"], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    vals = np.abs(b[["smd_unweighted", "smd_weighted"]].to_numpy(float))
    lim = max(0.25, float(np.nanmax(vals[np.isfinite(vals)])) * 1.1 if np.isfinite(vals).any() else 0.25)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(tx["smd"].format(t=threshold))
    ax.legend(loc="lower right")
    ax.set_title(tx["love"])
    return fig


# ---------------------------------------------------------------------------
# Survival
# ---------------------------------------------------------------------------


def km_plot(curves: dict, time_unit: str, title: Optional[str] = None, risk_table: Optional[pd.DataFrame] = None,
            time_points: Optional[list[float]] = None, x_max: Optional[float] = None, show_ci: bool = True,
            weighted: bool = False, lang: str = "en", matched: bool = False):
    tx = _tx(lang)
    unit = tx["units"].get(time_unit, time_unit)
    colors = [C_TREAT, C_COMP]
    has_table = risk_table is not None and bool(time_points)
    fig = plt.figure(figsize=(7.6, 5.6 if has_table else 4.4))
    if has_table:
        gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.42)
        ax = fig.add_subplot(gs[0])
        axt = fig.add_subplot(gs[1], sharex=ax)
    else:
        ax = fig.add_subplot(111)
        axt = None
    for (label, km), col in zip(curves.items(), colors):
        t = np.concatenate(([0.0], km.time))
        s = np.concatenate(([1.0], km.surv))
        ax.step(t, s, where="post", color=col, lw=1.8, label=label)
        if show_ci:
            lo = np.concatenate(([1.0], km.lower))
            hi = np.concatenate(([1.0], km.upper))
            ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.12, lw=0)
        cens = km.n_censor > 0
        ax.plot(km.time[cens], km.surv[cens], "|", color=col, ms=5, mew=0.9, alpha=0.8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(tx["surv"])
    ax.set_xlim(0, x_max) if x_max else ax.set_xlim(left=0)
    ax.set_xlabel(tx["time"].format(u=unit))
    ax.legend(loc="upper right")
    ax.set_title(title or (tx["km_m"] if matched else tx["km_w"] if weighted else tx["km_u"]))
    if axt is not None:
        axt.set_axis_off()
        for i, lab in enumerate(curves.keys()):
            yy = 0.72 - i * 0.5
            axt.text(-0.04, yy, lab, transform=axt.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=INK_2)
            for tp in [0.0] + list(time_points):
                if x_max and tp > x_max:
                    continue
                row = risk_table[(risk_table["strategy"] == lab) & (np.isclose(risk_table["time"], tp))]
                if not row.empty:
                    axt.text(tp, yy, f"{int(row['n_at_risk'].iloc[0])}", ha="center", va="center", fontsize=8.5, color=INK)
        axt.text(0.0, 1.12, tx["at_risk"], transform=axt.transAxes, fontsize=8.5, color=INK_2, ha="left")
        axt.set_ylim(0, 1)
    return fig


def schoenfeld_plot(ph, beta: Optional[float] = None, term: str = "treatment", lang: str = "en"):
    from statsmodels.nonparametric.smoothers_lowess import lowess

    tx = _tx(lang)
    r = ph.residuals
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.scatter(r["time"], r[term], s=9, color=MUTED, alpha=0.45, lw=0)
    sm = lowess(r[term], r["time"], frac=0.4, return_sorted=True)
    ax.plot(sm[:, 0], sm[:, 1], color=C_TREAT, lw=2, label=tx["smooth"])
    if beta is not None:
        ax.axhline(beta, color=INK_2, lw=1.0, label=tx["cox"].format(b=beta))
    ax.axhline(0, color=C_REF, lw=0.9, label=tx["null"])
    ax.set_xlabel(tx["timeaxis"])
    ax.set_ylabel(tx["beta"].format(t=term))
    lo, hi = np.percentile(r[term], [2, 98])
    pad = 0.3 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.legend(loc="upper right")
    ax.set_title(tx["sch"])
    ax.text(0.01, 0.02, tx["gt"].format(tr=ph.transform, p=ph.global_p), transform=ax.transAxes, fontsize=8.5, color=INK_2)
    return fig


def loglog_plot(curves: dict, time_unit: str, lang: str = "en"):
    tx = _tx(lang)
    colors = [C_TREAT, C_COMP]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for (label, km), col in zip(curves.items(), colors):
        ok = (km.surv > 0) & (km.surv < 1) & (km.time > 0) & (km.n_event > 0)
        ax.step(np.log(km.time[ok]), np.log(-np.log(km.surv[ok])), where="post", color=col, label=label)
    ax.set_xlabel(tx["logt"].format(u=tx["units"].get(time_unit, time_unit)))
    ax.set_ylabel("log(−log S(t))")
    ax.legend(loc="lower right")
    ax.set_title(tx["loglog"])
    return fig


def forest_plot(table: pd.DataFrame, estimate: str = "HR", lower: str = "HR_lower", upper: str = "HR_upper",
                label: str = "analysis", log: bool = True, null: float = 1.0, lang: str = "en", title: Optional[str] = None,
                xlabel: Optional[str] = None):
    tx = _tx(lang)
    t = table.dropna(subset=[estimate]).iloc[::-1]
    n = len(t)
    fig, ax = plt.subplots(figsize=(7.6, max(2.4, 0.42 * n + 1.1)))
    ax.axvline(null, color=MUTED, lw=0.9)
    for i, (_, r) in enumerate(t.iterrows()):
        col = C_TREAT if r.get("type") == "primary" else INK_2
        ax.plot([r[lower], r[upper]], [i, i], color=col, lw=1.6)
        ax.plot(r[estimate], i, "o", color=col, ms=6.5, mec=SURFACE, mew=1.2)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(t[label], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    if log:
        from matplotlib.ticker import FuncFormatter, LogLocator

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(0.25, 0.5, 0.75, 1.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel(xlabel or tx["hr"])
    ax.set_title(title or tx["forest"])
    return fig


# ---------------------------------------------------------------------------
# Multicenter analyses
# ---------------------------------------------------------------------------

_CTX = {
    "en": {"km_by": "Kaplan-Meier by {v}", "km": "Kaplan-Meier by center", "na": "Nelson-Aalen cumulative hazard by center", "w": "weighted", "u": "unweighted",
           "cumhaz": "Cumulative hazard", "surv": "Survival probability", "center": "Center", "forest": "Hazard ratio by center",
           "strat": "Stratified by center (all)", "pooled": "Inverse-variance pooled", "hr": "Hazard ratio (95% CI)",
           "het": "Cochran Q = {q:.2f} (df {df}), p = {p:.3g}; I² = {i2:.0f}%; interaction p = {pi:.3g}",
           "spec": "Specification curve (multiverse of target trials)", "spec_hr": "Hazard ratio (95% CI)",
           "rank": "Specifications ranked by hazard ratio", "primary": "Primary analysis", "excl": "95% CI excludes 1",
           "incl": "95% CI includes 1"},
    "es": {"km_by": "Kaplan-Meier por {v}", "km": "Kaplan-Meier por centro", "na": "Hazard acumulado de Nelson-Aalen por centro", "w": "ponderado", "u": "sin ponderar",
           "cumhaz": "Hazard acumulado", "surv": "Probabilidad de supervivencia", "center": "Centro", "forest": "Hazard ratio por centro",
           "strat": "Estratificado por centro (todos)", "pooled": "Combinado por varianza inversa", "hr": "Hazard ratio (IC 95%)",
           "het": "Q de Cochran = {q:.2f} (gl {df}), p = {p:.3g}; I² = {i2:.0f}%; p de interacción = {pi:.3g}",
           "spec": "Curva de especificación (multiverso de ensayos objetivo)", "spec_hr": "Hazard ratio (IC 95%)",
           "rank": "Especificaciones ordenadas por hazard ratio", "primary": "Análisis principal", "excl": "IC 95% excluye 1",
           "incl": "IC 95% incluye 1"},
}


def center_curves_plot(curves, kind: str = "km", weighted: bool = False, time_unit: str = "months", lang: str = "en",
                       x_max: Optional[float] = None, title: Optional[str] = None):
    tx = _CTX.get(lang, _CTX["en"])
    units = _tx(lang)["units"]
    data = (curves.km_weighted if weighted else curves.km) if kind == "km" else (curves.na_weighted if weighted else curves.na)
    if data is None:
        data = curves.km if kind == "km" else curves.na
        weighted = False
    centers = curves.centers
    ncol = min(3, len(centers))
    nrow = int(np.ceil(len(centers) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol + 0.6, 2.5 * nrow + 0.9), sharex=True, sharey=True, squeeze=False)
    colors = [C_TREAT, C_COMP]
    arms = None
    for k, c in enumerate(centers):
        ax = axes[k // ncol][k % ncol]
        cnt = curves.counts[curves.counts["center"] == c]
        n = int(cnt["n"].sum())
        ax.set_title(f"{c} (n = {n})", fontsize=9.5)
        for (arm, res), col in zip(data[c].items(), colors if len(data[c]) == 2 else [C_TREAT if a == list(cnt['strategy'])[0] else C_COMP for a in data[c]]):
            y = res.surv if kind == "km" else res.cumhaz
            t = np.concatenate(([0.0], res.time))
            y = np.concatenate(([1.0 if kind == "km" else 0.0], y))
            ax.step(t, y, where="post", color=col, lw=1.5, label=arm)
        arms = arms or list(curves.counts["strategy"].unique())
        if x_max:
            ax.set_xlim(0, x_max)
        if kind == "km":
            ax.set_ylim(0, 1.02)
    for k in range(len(centers), nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    for r in range(nrow):
        axes[r][0].set_ylabel(tx["surv"] if kind == "km" else tx["cumhaz"])
    for cidx in range(ncol):
        axes[-1][cidx].set_xlabel(units.get(time_unit, time_unit))
    handles = [plt.Line2D([0], [0], color=col, lw=2) for col in colors]
    fig.legend(handles, arms[:2], loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"{title or tx[kind]} ({tx['w'] if weighted else tx['u']})", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def center_forest(effects, lang: str = "en"):
    tx = _CTX.get(lang, _CTX["en"])
    t = effects.table[effects.table["estimable"]].copy()
    rows = [(f"{r.center} (n = {r.n})", r.HR, r.lower, r.upper, "center", r.se) for r in t.itertuples()]
    if effects.pooled_fixed:
        p = effects.pooled_fixed
        rows.append((tx["pooled"], p["HR"], p["lower"], p["upper"], "summary", None))
    if effects.stratified:
        p = effects.stratified
        rows.append((tx["strat"], p["HR"], p["lower"], p["upper"], "summary", None))
    rows = rows[::-1]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.42 * n + 1.4)))
    ax.axvline(1.0, color=MUTED, lw=0.9)
    se_all = [r[5] for r in rows if r[5]]
    for i, (lab, hr, lo, hi, kind, se) in enumerate(rows):
        if kind == "summary":
            ax.fill([lo, hr, hi, hr], [i, i + 0.28, i, i - 0.28], color=C_TREAT, lw=0)
        else:
            size = 5 + 7 * ((1 / se ** 2) / max(1 / s ** 2 for s in se_all)) ** 0.5 if se else 6
            ax.plot([lo, hi], [i, i], color=INK_2, lw=1.4)
            ax.plot(hr, i, "s", color=INK_2, ms=size, mec=SURFACE, mew=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(0.25, 0.5, 0.75, 1.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel(tx["hr"])
    ax.set_title(tx["forest"])
    h, it = effects.heterogeneity, effects.interaction
    if h.get("k", 0) >= 2:
        ax.text(0.0, -0.2 - 0.02 * max(0, 8 - n), tx["het"].format(q=h["Q"], df=h["df"], p=h["p_value"], i2=h["I2"],
                                                                pi=it.get("p_value", np.nan)),
                transform=ax.transAxes, fontsize=8.5, color=INK_2, va="top")
    fig.tight_layout()
    return fig


def specification_curve(result, lang: str = "en"):
    """Specification curve: ranked estimates (top) and the choices of each specification (bottom)."""
    tx = _CTX.get(lang, _CTX["en"])
    t = result.table[result.table["status"] == "ok"].sort_values("HR").reset_index(drop=True)
    dims = result.dimensions
    rows = [(d, o) for d in dims for o in d.options]
    n = len(t)
    fig = plt.figure(figsize=(9.0, 3.6 + 0.24 * len(rows) + 0.25 * len(dims)))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.4, 0.24 * len(rows) + 0.25 * len(dims) + 0.2], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    axd = fig.add_subplot(gs[1], sharex=ax)
    x = np.arange(n)
    excl = (t["upper"] < 1) | (t["lower"] > 1)
    ax.vlines(x, t["lower"], t["upper"], color=np.where(excl, "#9ec5f4", "#d9d8d4"), lw=1.0)
    markers = {"ATE": "o", "ATO": "s", "ATT": "^"}
    for est, mk in markers.items():
        m = t["estimand"] == est
        for flag, col, lab in ((True, C_TREAT, tx["excl"]), (False, MUTED, tx["incl"])):
            mm = m & (excl == flag)
            if mm.any():
                ax.scatter(x[mm], t.loc[mm, "HR"], s=14, marker=mk, color=col, zorder=3, lw=0,
                           label=f"{lab} ({est})")
    other = ~t["estimand"].isin(list(markers))
    if other.any():
        ax.scatter(x[other], t.loc[other, "HR"], s=14, marker="D", color=MUTED, zorder=3, lw=0, label="None (crude)")
    prim = t.index[t["is_primary"]]
    if len(prim):
        i = int(prim[0])
        ax.scatter([i], [t.loc[i, "HR"]], s=90, facecolors="none", edgecolors=C_COMP, linewidths=2, zorder=4,
                   label=tx["primary"])
    ax.axhline(1.0, color=INK_2, lw=0.9)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo_y = min(float(t["lower"].min()), 1.0) if n else 0.5
    hi_y = max(float(t["upper"].max()), 1.0) if n else 1.5
    nice = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]
    ticks = [v for v in nice if lo_y * 0.97 <= v <= hi_y * 1.03] or [1.0]
    if len(ticks) > 8:
        ticks = ticks[::2] + ([1.0] if 1.0 not in ticks[::2] else [])
    ax.set_ylim(lo_y * 0.95, hi_y * 1.05)
    ax.yaxis.set_major_locator(FixedLocator(sorted(set(ticks))))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel(tx["spec_hr"])
    ax.set_title(tx["spec"], pad=20)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, ncol=3, frameon=False, borderaxespad=0.2)
    ax.tick_params(labelbottom=False)
    ax.grid(axis="x", visible=False)
    # indicator panel
    yticks, ylabels, y = [], [], 0
    for d in dims[::-1]:
        for o in d.options[::-1]:
            lab = d.option_label(o)
            mask = (t[d.key] == lab).to_numpy()
            size = float(np.clip(1600 / max(n, 1), 3, 36))
            axd.scatter(x[mask], np.full(mask.sum(), y), s=size, marker="s", lw=0,
                        color=INK if lab == d.option_label(d.primary) else C_TREAT)
            yticks.append(y)
            from ttf.multiverse import localize
            ylabels.append(f"{localize(d.label, lang)}: {localize(lab, lang)}")
            y += 1
        y += 0.6
    axd.set_yticks(yticks)
    axd.set_yticklabels(ylabels, fontsize=7.5)
    axd.set_ylim(-0.8, y - 0.2)
    axd.grid(axis="y", visible=False)
    axd.set_xlabel(tx["rank"])
    axd.set_xlim(-0.6, n - 0.4)
    from matplotlib.ticker import MaxNLocator
    axd.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axd.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v) + 1}" if v >= 0 else ""))
    return fig


def decision_influence_plot(influence: pd.DataFrame, lang: str = "en"):
    """Average change in the hazard ratio associated with each decision option (relative to the primary option)."""
    from ttf.multiverse import localize

    es = lang == "es"
    t = influence.copy()
    t["label"] = [f"{localize(d, lang)}: {localize(o, lang)}" for d, o in zip(t["decision"], t["option"])]
    t = t.iloc[::-1].reset_index(drop=True)
    n = len(t)
    fig, ax = plt.subplots(figsize=(7.6, max(2.4, 0.36 * n + 1.3)))
    ax.axvline(1.0, color=INK_2, lw=0.9)
    y = np.arange(n)
    ax.hlines(y, 1.0, t["ratio_of_HR"], color=C_REF, lw=1.2)
    ax.scatter(t["ratio_of_HR"], y, s=36, color=C_TREAT, zorder=3, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels(t["label"], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    span = max(0.02, float(np.nanmax(np.abs(np.log(t["ratio_of_HR"])))) * 1.25)
    ax.set_xscale("log")
    ax.set_xlim(np.exp(-span), np.exp(span))
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = np.exp(-span), np.exp(span)
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if (hi - lo) / s <= 10)
    ticks = np.arange(np.ceil(lo / step) * step, hi + 1e-12, step)
    ticks = np.unique(np.round(np.append(ticks[ticks > 0], 1.0), 6))
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    ax.set_xlabel("Cociente de hazard ratios frente a la opción del análisis principal" if es else
                  "Ratio of hazard ratios relative to the option of the primary analysis")
    ax.set_title("Influencia de cada decisión (descriptiva)" if es else "Influence of each decision (descriptive)")
    return fig


# ---------------------------------------------------------------------------
# Causal diagram (DAG) of the declared adjustment set
# ---------------------------------------------------------------------------

_DAG = {
    "en": {"title": "Causal diagram (DAG) of the declared adjustment set", "I": "Intervention", "O": "Outcome",
           "adj": "Variable to adjust for", "no": "Variable to not adjust for:", "Z": "Z: instrumental variable",
           "C": "C: collider", "M": "M: mediator", "P": "P: post-treatment", "other": "Not used (other reasons)",
           "more": "and {k} more not used"},
    "es": {"title": "Diagrama causal (DAG) del conjunto de ajuste declarado", "I": "Intervención", "O": "Desenlace",
           "adj": "Variable para ajustar", "no": "Variable que no se ajusta:", "Z": "Z: variable instrumental",
           "C": "C: colisionadora", "M": "M: mediadora", "P": "P: posterior al tratamiento", "other": "No usada (otros motivos)",
           "more": "y {k} más no usadas"},
}
_DAG_STYLE = {
    "io": dict(fc=SURFACE, ec="#16324f", lw=2.0, text="#16324f"),
    "adj": dict(fc="#cfe8cf", ec="#2e7d32", lw=1.6, text="#1b4d1e", arrow="#2e7d32"),
    "red": dict(fc="#f8d7d2", ec="#c9695c", lw=1.3, text="#8e3b30", arrow="#d59a91"),
    "grey": dict(fc="#ecebe8", ec="#bdbbb5", lw=1.0, text="#6d6b66"),
}


def dag_plot(treatment: str, outcome: str, adjust: list, excluded: list, lang: str = "en"):
    """Diagram of the causal structure implied by the covariate classification.

    ``excluded`` is a list of (name, reason). Adjustment variables are drawn as common causes of treatment and
    outcome, mediators between them, colliders as common effects, instruments as causes of treatment only and
    post-treatment variables as effects of treatment. The figure represents declared assumptions, not
    relationships estimated from the data.
    """
    tx = _DAG.get(lang, _DAG["en"])
    short = lambda s, n=18: (str(s) if len(str(s)) <= n else str(s)[: n - 1] + "…")  # noqa: E731
    groups = {"Z": [], "M": [], "C": [], "P": [], "other": []}
    for name, reason in excluded:
        key = {"instrument": "Z", "mediator": "M", "collider": "C", "post_treatment": "P"}.get(reason, "other")
        groups[key].append(name)
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.set_xlim(-0.6, 16.2)
    ax.set_ylim(-3.6, 8.4)
    ax.set_axis_off()
    nodes, edges = {}, []

    def node(key, x, y, label, style, fs=8.5, tag=None):
        s_ = _DAG_STYLE[style]
        txt = f"{tag}  {label}" if tag else label
        nodes[key] = (ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=s_["text"], zorder=4,
                              fontweight="bold" if style == "io" else "normal",
                              bbox=dict(boxstyle="ellipse,pad=0.45" if style == "io" else "round,pad=0.45,rounding_size=0.8",
                                        fc=s_["fc"], ec=s_["ec"], lw=s_["lw"])), style)

    node("I", 1.5, 2.6, f"I  {short(treatment, 20)}", "io", fs=10)
    node("O", 10.5, 2.6, f"O  {short(outcome, 20)}", "io", fs=10)
    edges.append(("I", "O", "#16324f", 2.0, 1.0))
    n = len(adjust)
    # adjustment nodes in up to three rows; labels are shortened until every row fits without overlap
    width, x0 = 8.4, 1.8
    for maxlen in (16, 12, 9):
        chars = max([len(short(v, maxlen)) for v in adjust] or [1])
        per_max = max(1, int(width / (0.09 * chars + 0.7)))
        rows = int(np.ceil(n / per_max)) if n else 1
        if rows <= 3:
            break
    per_row = int(np.ceil(n / rows)) if n else 1
    step = width / per_row
    if rows > 3:
        ax.set_ylim(-3.6, 5.0 + 1.25 * (rows - 1) + 1.0)
        fig.set_size_inches(11.5, 6.6 + 0.7 * (rows - 3))
    ac = _DAG_STYLE["adj"]["arrow"]
    for k, name in enumerate(adjust):
        r, j = divmod(k, per_row)
        x = x0 + (j + 0.5) * step + (0.25 * step if r % 2 else 0)
        node(f"a{k}", x, 5.0 + 1.25 * r, short(name, maxlen), "adj", fs=8)
        edges += [(f"a{k}", "I", ac, 1.0, 0.75), (f"a{k}", "O", ac, 1.0, 0.75)]
    rc = _DAG_STYLE["red"]["arrow"]
    for k, name in enumerate(groups["Z"][:3]):
        node(f"z{k}", 0.4 + 1.8 * k, -0.4, short(name, 14), "red", fs=8, tag="Z")
        edges.append((f"z{k}", "I", rc, 1.1, 1.0))
    for k, name in enumerate(groups["M"][:3]):
        node(f"m{k}", 5.2 + 2.2 * k, 1.45, short(name, 14), "red", fs=8, tag="M")
        edges += [("I", f"m{k}", rc, 1.1, 1.0), (f"m{k}", "O", rc, 1.1, 1.0)]
    for k, name in enumerate(groups["P"][:3]):
        node(f"p{k}", 3.6 + 2.1 * k, -1.0, short(name, 14), "red", fs=8, tag="P")
        edges.append(("I", f"p{k}", rc, 1.1, 1.0))
    for k, name in enumerate(groups["C"][:3]):
        node(f"c{k}", 9.8 + 1.8 * k, -1.5, short(name, 14), "red", fs=8, tag="C")
        edges += [("I", f"c{k}", rc, 1.1, 1.0), ("O", f"c{k}", rc, 1.1, 1.0)]
    hidden = sum(max(len(groups[g]) - 3, 0) for g in ("Z", "M", "P", "C"))
    others = groups["other"]
    shown = others[:8]
    for k, name in enumerate(shown):
        node(f"o{k}", 0.9 + 1.7 * k, -2.95, short(name, 12), "grey", fs=7.2)
    extra = len(others) - len(shown) + hidden
    if extra > 0:
        ax.text(14.0, -2.95, tx["more"].format(k=extra), fontsize=8, color=INK_2, va="center")
    # arrows clipped at the border of each node
    fig.canvas.draw()
    inv = ax.transData.inverted()
    boxes = {}
    for key, (t, style) in nodes.items():
        bb = t.get_bbox_patch().get_window_extent()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        boxes[key] = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, style)

    def border(key, dx, dy):
        cx, cy, hw, hh, style = boxes[key]
        if style == "io":
            f = 1.0 / np.sqrt((dx / hw) ** 2 + (dy / hh) ** 2)
        else:
            f = min(hw / abs(dx) if dx else np.inf, hh / abs(dy) if dy else np.inf)
        return cx + f * dx, cy + f * dy

    for a_, b_, col, lw, alpha in edges:
        (ax_, ay_), (bx_, by_) = boxes[a_][:2], boxes[b_][:2]
        dx, dy = bx_ - ax_, by_ - ay_
        start = border(a_, dx, dy)
        end = border(b_, -dx, -dy)
        ax.annotate("", xy=end, xytext=start, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, alpha=alpha, shrinkA=1, shrinkB=2, mutation_scale=11))
    # legend
    lx, ly = 12.8, 7.2
    items = [("io", "I", tx["I"]), ("io", "O", tx["O"]), ("adj", "", tx["adj"]), ("red", "", tx["no"]),
             (None, "", tx["Z"]), (None, "", tx["C"]), (None, "", tx["M"]), (None, "", tx["P"]), ("grey", "", tx["other"])]
    for k, (style, tag, label) in enumerate(items):
        y = ly - 0.75 * k
        if style:
            s_ = _DAG_STYLE[style]
            ax.text(lx, y, tag or "   ", ha="center", va="center", fontsize=9, color=s_["text"], fontweight="bold",
                    bbox=dict(boxstyle="ellipse,pad=0.35", fc=s_["fc"], ec=s_["ec"], lw=s_["lw"]))
            ax.text(lx + 0.55, y, label, va="center", fontsize=8.8, color=INK)
        else:
            ax.text(lx + 0.55, y, label, va="center", fontsize=8.3, color=INK_2)
    ax.set_title(tx["title"], loc="left")
    return fig


# ---------------------------------------------------------------------------
# Propensity score overlap (densities before and after adjustment)
# ---------------------------------------------------------------------------

_OVL = {"en": {"title": "Propensity score overlap", "u": "Unadjusted sample", "a": "Adjusted sample", "m": "Matched sample",
               "d": "Density", "x": "Propensity score"},
        "es": {"title": "Solapamiento del propensity score", "u": "Muestra sin ajustar", "a": "Muestra ajustada",
               "m": "Muestra emparejada", "d": "Densidad", "x": "Propensity score"}}


def _wkde(x: np.ndarray, w: Optional[np.ndarray], grid: np.ndarray) -> np.ndarray:
    from scipy.stats import gaussian_kde

    keep = np.ones_like(x, bool) if w is None else (w > 0)
    x = x[keep]
    if x.size < 2 or np.ptp(x) == 0:
        return np.zeros_like(grid)
    kde = gaussian_kde(x, weights=None if w is None else w[keep])
    return kde(grid)


def ps_overlap(ps: np.ndarray, a: np.ndarray, labels: tuple[str, str], w: Optional[np.ndarray] = None, lang: str = "en",
               matched: bool = False):
    """Kernel densities of the propensity score by strategy, before and (if weights are given) after adjustment."""
    tx = _OVL.get(lang, _OVL["en"])
    ps, a = np.asarray(ps, float), np.asarray(a, float)
    panels = [(tx["u"], None)] + ([(tx["m"] if matched else tx["a"], np.asarray(w, float))] if w is not None else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 0.6, 3.6), sharey=True, squeeze=False)
    grid = np.linspace(0, 1, 400)
    for ax, (title, ww) in zip(axes[0], panels):
        for v, col, lab in ((1.0, C_TREAT, labels[0]), (0.0, C_COMP, labels[1])):
            m = a == v
            dens = _wkde(ps[m], None if ww is None else ww[m], grid)
            ax.fill_between(grid, dens, color=col, alpha=0.35, lw=0)
            ax.plot(grid, dens, color=col, lw=1.4, label=lab)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(tx["x"])
    axes[0][0].set_ylabel(tx["d"])
    axes[0][-1].legend(frameon=False, fontsize=8.5)
    fig.suptitle(tx["title"], x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def to_bytes(fig, fmt: str = "png", dpi: int = 300) -> bytes:
    """Figure in the requested format (png, pdf, svg, tiff, jpeg) and resolution."""
    buf = io.BytesIO()
    kw = {"format": fmt, "dpi": dpi, "bbox_inches": "tight"}
    if fmt in ("jpeg", "jpg"):
        kw["pil_kwargs"] = {"quality": 95}
    if fmt in ("tiff", "tif"):
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(buf, **kw)
    plt.close(fig)
    return buf.getvalue()


def subgroup_km_plot(curves, variable: str, weighted: bool = False, time_unit: str = "months", lang: str = "en",
                     x_max: Optional[float] = None):
    """Kaplan-Meier curves by strategy within each subgroup of ``variable`` (descriptive)."""
    tx = _CTX.get(lang, _CTX["en"])
    return center_curves_plot(curves, "km", weighted, time_unit, lang, x_max, title=tx["km_by"].format(v=variable))
