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
        "km_w": "Kaplan-Meier (weighted)", "sch": "Scaled Schoenfeld residuals", "smooth": "Smoothed β(t)",
        "cox": "Cox estimate (β = {b:.3f})", "null": "No effect (β = 0)", "beta": "β(t) for {t} (log hazard ratio)",
        "gt": "Grambsch-Therneau test ({tr} transform): p = {p:.3g}", "loglog": "Log-minus-log survival", "logt": "log(time, {u})",
        "forest": "Sensitivity analyses", "hr": "Hazard ratio (95% CI)", "timeaxis": "Time",
        "units": {"days": "days", "weeks": "weeks", "months": "months", "years": "years"},
    },
    "es": {
        "flow": "Flujo de participantes", "source": "Registros en la fuente de datos", "excluded": "Excluidos", "not_meeting": "No cumplen",
        "ps_title": "Distribución del propensity score", "ps": "Propensity score", "count": "Frecuencia", "unweighted": "sin ponderar",
        "pseudo": "Pseudopoblación ponderada", "w_title": "Distribución de los pesos", "weight": "Peso", "median": "mediana",
        "max": "máx.", "love": "Balance de covariables (Love plot)", "unadj": "Sin ajustar", "weighted": "Ponderado",
        "smd": "Diferencia de medias estandarizada (líneas de referencia en ±{t:g})", "surv": "Probabilidad de supervivencia",
        "time": "Tiempo desde el tiempo cero ({u})", "at_risk": "Número en riesgo", "km_u": "Kaplan-Meier (sin ponderar)",
        "km_w": "Kaplan-Meier (ponderado)", "sch": "Residuos de Schoenfeld escalados", "smooth": "β(t) suavizado",
        "cox": "Estimación de Cox (β = {b:.3f})", "null": "Sin efecto (β = 0)", "beta": "β(t) para {t} (log hazard ratio)",
        "gt": "Prueba de Grambsch-Therneau (transformación {tr}): p = {p:.3g}", "loglog": "Supervivencia log(−log)",
        "logt": "log(tiempo, {u})", "forest": "Análisis de sensibilidad", "hr": "Hazard ratio (IC 95%)", "timeaxis": "Tiempo",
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


def ps_distribution(ps: np.ndarray, a: np.ndarray, labels: tuple[str, str], w: Optional[np.ndarray] = None, lang: str = "en"):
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
        ax.step(bins, np.append(wh1, wh1[-1]), where="post", color=INK, lw=1.0, label=tx["pseudo"])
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


def love_plot(balance: pd.DataFrame, threshold: float = 0.10, lang: str = "en"):
    tx = _tx(lang)
    b = balance.iloc[::-1]
    n = len(b)
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.28 * n + 1.2)))
    y = np.arange(n)
    ax.axvline(0, color=MUTED, lw=0.8)
    for t in (-threshold, threshold):
        ax.axvline(t, color=C_REF, lw=0.9)
    ax.scatter(b["smd_unweighted"], y, s=34, facecolors=SURFACE, edgecolors=C_BEFORE, linewidths=1.4, label=tx["unadj"], zorder=3)
    ax.scatter(b["smd_weighted"], y, s=34, color=C_AFTER, edgecolors=SURFACE, linewidths=1.0, label=tx["weighted"], zorder=4)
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
            weighted: bool = False, lang: str = "en"):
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
    ax.set_title(title or (tx["km_w"] if weighted else tx["km_u"]))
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
