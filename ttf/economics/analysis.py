"""Base case of the cost-effectiveness analysis: costs, effectiveness, increments, ICER, dominance and net benefit.

The analysis starts from the result of the emulated trial (participants, strategy, follow-up, events and the weights
of the primary analysis) and never modifies it. Costs and effects are weighted means (or weighted Kaplan-Meier
areas) in the target population of the clinical analysis, consistent with its estimand (Kreif et al., 2013).

Every quantity is kept as a *component* (a cost item or the effect of one strategy) with its point value, the
per-participant influence contributions that describe its sampling uncertainty, the economic parameters that
scale it and, when survival is extrapolated, a function that recomputes it for parameter draws. The deterministic
and probabilistic analyses reuse these components.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ttf.audit import CRITICAL, WARNING, Issue
from ttf.config import DAYS_PER_UNIT, StudyConfig
from ttf.economics import effectiveness as EF
from ttf.economics import extrapolation as X
from ttf.economics.config import (COUNT_MEASURES, PFS_MEASURES, PH_MODELS, PERSPECTIVE_CATEGORIES, EconomicsConfig)
from ttf.economics.labels import CATEGORY, DOMINANCE, MEASURE, UNITS, effect_unit, lab
from ttf.i18n import tr

STEP = "economics"
TIME, EVENT, TREAT, T0, W, MATCH = "ttf_time", "ttf_event", "ttf_treat", "ttf_t0", "ttf_weight", "ttf_match_set"


# ---------------------------------------------------------------------------
# Inputs inherited from the emulated trial
# ---------------------------------------------------------------------------


@dataclass
class ArmData:
    arm: int
    label: str
    ids: np.ndarray
    w: np.ndarray
    time: np.ndarray
    event: np.ndarray
    pfs_time: Optional[np.ndarray] = None
    pfs_event: Optional[np.ndarray] = None
    values: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.w.size)


@dataclass
class CEAInputs:
    config: StudyConfig
    unit: str
    upy: float
    labels: tuple
    arms: dict
    hr: Optional[dict]
    clinical_data: pd.DataFrame
    issues: list = field(default_factory=list)
    inherited: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)

    @property
    def eco(self) -> EconomicsConfig:
        return self.config.economics

    def endpoint_data(self, endpoint: str, arm: int):
        a = self.arms[arm]
        return (a.time, a.event) if endpoint == "os" else (a.pfs_time, a.pfs_event)

    def max_followup(self, endpoint: str, arm: int) -> float:
        t, _ = self.endpoint_data(endpoint, arm)
        return float(np.max(t)) if t is not None and t.size else 0.0

    def fit(self, endpoint: str, arm: int, model: str) -> Optional[X.ParametricFit]:
        key = (endpoint, arm, model)
        if key not in self.fits:
            t, e = self.endpoint_data(endpoint, arm)
            try:
                self.fits[key] = X.fit(model, t, e, self.arms[arm].w) if t is not None else None
            except Exception:
                self.fits[key] = None
        return self.fits[key]

    def fits_for(self, endpoint: str, arm: int) -> dict:
        return {m: f for m in X.SURVIVAL_MODELS if (f := self.fit(endpoint, arm, m)) is not None}


def _issue(sev, code, en, es, rec_en="", rec_es="", n=None) -> Issue:
    return Issue(sev, code, STEP, tr(en, es), recommendation=tr(rec_en, rec_es) if rec_en else "", n_affected=n)


def needed_variables(eco: EconomicsConfig) -> list[str]:
    out = [i.variable for i in eco.cost_items if i.mode in ("patient_value", "unit_x_quantity") and i.variable]
    e = eco.effectiveness
    if e.measure in COUNT_MEASURES and e.count_variable:
        out.append(e.count_variable)
    if e.measure == "custom" and e.custom_variable:
        out.append(e.custom_variable)
    return list(dict.fromkeys(out))


def needs_pfs(eco: EconomicsConfig) -> bool:
    return eco.effectiveness.measure in PFS_MEASURES or any(
        i.mode in ("per_time_progression_free", "per_time_post_progression") for i in eco.cost_items)


def build_inputs(core, config: StudyConfig, linked: Optional[pd.DataFrame] = None) -> CEAInputs:
    """Participants, strategies, follow-up, weights and economic variables inherited from the emulated trial."""
    from ttf.data.profiling import parse_dates

    eco = config.economics
    adj = core.adjustment
    issues: list[Issue] = []
    unit = config.outcome.time_unit
    lt = config.treatment.treated_label or str(config.treatment.treated_level)
    lc = config.treatment.comparator_label or str(config.treatment.comparator_level)
    if adj is None or TIME not in adj.data or config.outcome.type != "time_to_event":
        issues.append(_issue(CRITICAL, "ECON_NO_TTE", "The cost-effectiveness analysis needs a completed time-to-event emulation.",
                             "El análisis de costo-efectividad requiere una emulación completa con desenlace de tiempo hasta el evento."))
        return CEAInputs(config, unit, EF.units_per_year(unit), (lt, lc), {}, None, pd.DataFrame(), issues)
    data = adj.data
    weighted = config.weighting.method != "none" and W in data
    w_all = data[W].to_numpy(float) if weighted else np.ones(len(data))
    data = data[w_all > 0].copy()
    w_all = w_all[w_all > 0]
    idv = config.data.id_variable
    ids = data[idv].astype(str).to_numpy() if idv and idv in data else data["ttf_row"].astype(str).to_numpy()
    # variables from the analysis data set or from a linked file (joined by the participant identifier)
    link_id = eco.cost_data.linked_id_variable or idv
    lk = None
    if linked is not None:
        if not link_id or link_id not in linked:
            issues.append(_issue(CRITICAL, "ECON_LINK_ID", f"The linked cost file has no identifier column '{link_id}'.",
                                 f"El archivo de costos vinculado no tiene la columna identificadora '{link_id}'."))
        else:
            dup = int(linked[link_id].astype(str).duplicated().sum())
            if dup:
                issues.append(_issue(CRITICAL, "ECON_LINK_DUPLICATES", f"The linked cost file has {dup} duplicated identifiers.",
                                     f"El archivo de costos vinculado tiene {dup} identificadores duplicados.", n=dup))
            lk = linked.assign(_ttf_key=linked[link_id].astype(str)).drop_duplicates("_ttf_key").set_index("_ttf_key")

    def column(name: str):
        if name in data:
            return data[name].reset_index(drop=True)
        if lk is not None and name in lk:
            return pd.Series(lk[name].reindex(ids).to_numpy())
        return None

    values = {}
    for v in needed_variables(eco):
        col = column(v)
        if col is None:
            issues.append(_issue(CRITICAL, "ECON_MISSING_VARIABLE", f"Missing cost parameter: variable '{v}' was not found.",
                                 f"Falta un parámetro de costo: no se encontró la variable '{v}'."))
            continue
        num = pd.to_numeric(col, errors="coerce")
        values[v] = num.to_numpy(float)
    pfs_t = pfs_e = None
    cd = eco.cost_data
    if needs_pfs(eco):
        if not cd.progression_date_variable:
            issues.append(_issue(CRITICAL, "ECON_NO_PROGRESSION", "Missing effectiveness parameter: progression-free survival needs "
                                 "a progression date variable.", "Falta un parámetro de efectividad: la supervivencia libre de "
                                 "progresión requiere una variable con la fecha de progresión."))
        else:
            col = column(cd.progression_date_variable)
            if col is None:
                issues.append(_issue(CRITICAL, "ECON_NO_PROGRESSION", f"Missing effectiveness parameter: variable "
                                     f"'{cd.progression_date_variable}' was not found.", f"Falta un parámetro de efectividad: no se "
                                     f"encontró la variable '{cd.progression_date_variable}'."))
            elif T0 not in data:
                issues.append(_issue(CRITICAL, "ECON_NO_T0", "Progression-free survival needs follow-up defined from dates.",
                                     "La supervivencia libre de progresión requiere un seguimiento definido a partir de fechas."))
            else:
                fmt = config.data.date_formats.get(cd.progression_date_variable)
                pdates = parse_dates(col, fmt)
                ind = None
                if cd.progression_indicator_variable:
                    ic = column(cd.progression_indicator_variable)
                    ind = None if ic is None else ic.astype(str).str.strip().eq(str(cd.progression_indicator_value)).to_numpy()
                pfs_t, pfs_e, nneg = EF.pfs_data(data[TIME].to_numpy(float), data[EVENT].to_numpy(float),
                                                  data[T0].reset_index(drop=True), pdates, DAYS_PER_UNIT[unit], ind)
                if nneg:
                    issues.append(_issue(WARNING, "ECON_PROGRESSION_BEFORE_T0", f"{nneg} progression dates precede time zero and were "
                                         "ignored.", f"{nneg} fechas de progresión son anteriores al tiempo cero y se ignoraron.", n=nneg))
    treat = data[TREAT].to_numpy(float)
    arms = {}
    for arm, label in ((1, lt), (0, lc)):
        m = treat == arm
        arms[arm] = ArmData(arm, label, ids[m], w_all[m], data[TIME].to_numpy(float)[m], data[EVENT].to_numpy(float)[m],
                            None if pfs_t is None else pfs_t[m], None if pfs_e is None else pfs_e[m],
                            {k: v[m] for k, v in values.items()})
    hr = core.survival.hr() if core.survival is not None else None
    clinical = pd.DataFrame({"id": ids, "strategy": np.where(treat == 1, lt, lc), "weight": w_all,
                             "time": data[TIME].to_numpy(float), "event": data[EVENT].to_numpy(float)})
    if pfs_t is not None:
        clinical["pfs_time"], clinical["pfs_event"] = pfs_t, pfs_e
    inherited = {
        "intervention": lt, "comparator": lc, "outcome": config.outcome.name or config.outcome.event_indicator_variable or "",
        "time_unit": unit, "n": int(len(data)), "n_treated": int(arms[1].n), "n_comparator": int(arms[0].n),
        "events": int(data[EVENT].sum()), "max_followup": float(data[TIME].max()),
        "median_followup": float(np.median(data[TIME])), "weighting": config.weighting.method,
        "estimand": config.weighting.estimand if config.weighting.method != "none" else "",
        "id_variable": idv or "", "center": config.center.variable or "", "population": eco.analysis_settings.population_description,
        "title": config.title or config.report.title, "hr": hr,
    }
    return CEAInputs(config, unit, EF.units_per_year(unit), (lt, lc), arms, hr, clinical, issues, inherited)


# ---------------------------------------------------------------------------
# Components and results
# ---------------------------------------------------------------------------


@dataclass
class Component:
    """A cost item or the effect of one strategy, per patient."""
    arm: int
    key: str
    base: float
    contrib: Optional[np.ndarray] = None
    params: list = field(default_factory=list)
    draw: Optional[Callable] = None
    category: str = ""


@dataclass
class Overrides:
    horizon_years: Optional[float] = None
    horizon: Optional[str] = None
    model: Optional[str] = None
    approach: Optional[str] = None
    cost_rate: Optional[float] = None
    effect_rate: Optional[float] = None
    param_values: dict = field(default_factory=dict)
    item_multipliers: dict = field(default_factory=dict)
    effect_values: dict = field(default_factory=dict)


@dataclass
class ArmResult:
    arm: int
    label: str
    n: int
    cost: float
    effect: float
    items: dict
    categories: dict
    details: dict


@dataclass
class BaseCase:
    horizon: float
    horizon_years: float
    effect_horizon: float
    measure: str
    arms: dict
    d_cost: float
    d_effect: float
    icer: float
    situation: str
    nmb: list
    components: list
    parametric_keys: set
    issues: list
    extrapolated: bool
    trace: dict
    patient_costs: pd.DataFrame
    cost_rate: float
    effect_rate: float
    model: Optional[str] = None

    @property
    def blocked(self) -> bool:
        return any(i.severity == CRITICAL for i in self.issues)

    def to_dict(self) -> dict:
        return {"horizon": self.horizon, "horizon_years": self.horizon_years, "measure": self.measure,
                "cost_treated": self.arms[1].cost, "cost_comparator": self.arms[0].cost,
                "effect_treated": self.arms[1].effect, "effect_comparator": self.arms[0].effect,
                "incremental_cost": self.d_cost, "incremental_effect": self.d_effect, "icer": self.icer,
                "situation": self.situation, "nmb": self.nmb, "extrapolated": self.extrapolated}


def situation(d_cost: float, d_effect: float, tol: float = 1e-12) -> str:
    """Position on the cost-effectiveness plane (descriptive)."""
    if not (np.isfinite(d_cost) and np.isfinite(d_effect)):
        return "undefined"
    if abs(d_effect) <= tol:
        return "equal_effect"
    if d_effect > 0 and d_cost <= 0:
        return "dominant"
    if d_effect < 0 and d_cost >= 0:
        return "dominated"
    return "NE" if d_effect > 0 else "SW"


def icer(d_cost: float, d_effect: float, tol: float = 1e-12) -> float:
    return d_cost / d_effect if np.isfinite(d_effect) and abs(d_effect) > tol else float("nan")


def nmb(effect: float, cost: float, wtp: float) -> float:
    return effect * wtp - cost


# ---------------------------------------------------------------------------
# Currency, price year and parameters
# ---------------------------------------------------------------------------


def money_factor(eco: EconomicsConfig, currency: str, price_year: Optional[int], issues: list, what: str) -> float:
    """Factor that converts an amount in ``currency`` of ``price_year`` to the analysis currency and price year."""
    s = eco.analysis_settings
    f = 1.0
    if currency and currency not in (s.currency_code, s.currency):
        conv = next((c for c in s.conversions if c.currency == currency), None)
        if conv is None or conv.rate is None:
            issues.append(_issue(CRITICAL, "ECON_NO_CONVERSION", f"Missing cost parameter: no conversion rate from {currency} for {what}.",
                                 f"Falta un parámetro de costo: no hay tipo de cambio desde {currency} para {what}."))
            f = float("nan")
        else:
            f *= conv.rate
    if price_year and s.price_year and int(price_year) != int(s.price_year):
        inf = next((i for i in s.inflation if i.price_year and int(i.price_year) == int(price_year)), None)
        if inf is None or inf.factor is None:
            issues.append(_issue(CRITICAL, "ECON_NO_INFLATION", f"Missing cost parameter: no inflation adjustment from {price_year} "
                                 f"to {s.price_year} for {what}.", f"Falta un parámetro de costo: no hay ajuste por inflación desde "
                                 f"{price_year} a {s.price_year} para {what}."))
            return float("nan")
        f *= inf.factor
    return f


def parameter_value(eco: EconomicsConfig, name: Optional[str], ov: Overrides, issues: list, what: str,
                    money: bool = True) -> float:
    if not name:
        return 1.0
    p = eco.parameter(name)
    if p is None:
        issues.append(_issue(CRITICAL, "ECON_MISSING_PARAMETER", f"Missing cost parameter: '{name}' ({what}) is not defined.",
                             f"Falta un parámetro de costo: '{name}' ({what}) no está definido."))
        return float("nan")
    v = ov.param_values.get(name, p.value)
    if v is None or not np.isfinite(float(v)):
        issues.append(_issue(CRITICAL, "ECON_MISSING_PARAMETER", f"Missing cost parameter: '{name}' has no value.",
                             f"Falta un parámetro de costo: '{name}' no tiene valor."))
        return float("nan")
    f = money_factor(eco, p.currency, p.price_year, issues, name) if (money and p.kind == "cost") else 1.0
    return float(v) * f


# ---------------------------------------------------------------------------
# Survival areas (Kaplan-Meier or extrapolated)
# ---------------------------------------------------------------------------


@dataclass
class _Spec:
    enabled: bool
    model: Optional[str]
    approach: str
    treated_curve: str


def _spec(eco: EconomicsConfig, ov: Overrides) -> _Spec:
    x = eco.effectiveness.extrapolation
    model = ov.model or x.model
    return _Spec(bool((x.enabled or ov.model) and model), model, ov.approach or x.approach, x.treated_curve)


def _curve_fn(inp: CEAInputs, endpoint: str, arm: int, spec: _Spec):
    """S(t) for the base case and a function of parameter draws, or (None, None) if the fit is unavailable."""
    if arm == 1 and spec.treated_curve == "comparator_hr" and spec.model in PH_MODELS and inp.hr:
        fc = inp.fit(endpoint, 0, spec.model)
        if fc is None:
            return None, None, set()
        hr = inp.hr["HR"]

        def base(t):
            return fc.survival(t) ** hr

        def draws(t, D):
            return X.survival(spec.model, t, D[(endpoint, 0)]) ** D[("hr",)][:, None]
        return base, draws, {(endpoint, 0), ("hr",)}
    f = inp.fit(endpoint, arm, spec.model)
    if f is None:
        return None, None, set()

    def draws(t, D):
        return X.survival(spec.model, t, D[(endpoint, arm)])
    return f.survival, draws, {(endpoint, arm)}


def _area(inp: CEAInputs, endpoint: str, arm: int, h: float, k: float, spec: _Spec, issues: list, n_grid: int = 801):
    """Discounted mean time in the state (alive or progression-free) up to ``h``.

    Returns (value, contributions or None, draw function or None, parametric keys, extrapolated flag)."""
    t, e = inp.endpoint_data(endpoint, arm)
    w = inp.arms[arm].w
    fu = inp.max_followup(endpoint, arm)
    if not spec.enabled:
        if h > fu * (1 + 1e-9) and not _km_reaches_zero(t, e, w):
            issues.append(_issue(CRITICAL, "ECON_EXTRAPOLATION_REQUIRED",
                                 f"Missing effectiveness parameter: the horizon ({h:.1f} {inp.unit}) exceeds the observed follow-up of "
                                 f"{inp.arms[arm].label} ({fu:.1f} {inp.unit}); select a survival extrapolation model.",
                                 f"Falta un parámetro de efectividad: el horizonte ({h:.1f} {UNITS['es'][inp.unit]}) supera el seguimiento observado de "
                                 f"{inp.arms[arm].label} ({fu:.1f} {UNITS['es'][inp.unit]}); seleccione un modelo de extrapolación de la "
                                 "supervivencia."))
            return float("nan"), None, None, set(), False
        est = EF.km_area(t, e, h, w, k)
        return est.value, est.contrib, None, set(), False
    base, draws, keys = _curve_fn(inp, endpoint, arm, spec)
    if base is None:
        issues.append(_issue(CRITICAL, "ECON_FIT_FAILED", f"The {spec.model} model could not be fitted ({endpoint}, {inp.arms[arm].label}).",
                             f"No fue posible ajustar el modelo {spec.model} ({endpoint}, {inp.arms[arm].label})."))
        return float("nan"), None, None, set(), False
    from scipy.integrate import simpson

    if spec.approach == "km_then_parametric" and not (arm == 1 and spec.treated_curve == "comparator_hr"):
        cut = min(fu, h)
        km = EF.km_area(t, e, cut, w, k)
        s_cut = EF.km_survival_at(t, e, cut, w).value
        if h <= cut:
            return km.value, km.contrib, None, set(), False
        grid = np.linspace(cut, h, n_grid)
        disc = np.exp(-k * grid)
        p0 = max(float(base(np.array([cut]))[0]), 1e-300)
        tail = s_cut * simpson(base(grid) / p0 * disc, x=grid)

        def dfn(D):
            s = draws(grid, D)
            return km.value + s_cut * simpson(s / np.maximum(s[:, :1], 1e-300) * disc, x=grid, axis=-1)
        return km.value + tail, None, dfn, keys, True
    grid = np.linspace(0.0, h, n_grid)
    disc = np.exp(-k * grid)
    val = float(simpson(base(grid) * disc, x=grid))

    def dfn(D):
        return simpson(draws(grid, D) * disc, x=grid, axis=-1)
    return val, None, dfn, keys, h > fu * (1 + 1e-9)


def _km_reaches_zero(t, e, w) -> bool:
    """The Kaplan-Meier curve is known beyond the last time when it has reached zero."""
    if t is None or not len(t):
        return False
    return EF.km_survival_at(t, e, float(np.max(t)), w).value <= 1e-12


def _surv_at(inp: CEAInputs, endpoint: str, arm: int, h: float, spec: _Spec, issues: list):
    t, e = inp.endpoint_data(endpoint, arm)
    w = inp.arms[arm].w
    fu = inp.max_followup(endpoint, arm)
    if not spec.enabled:
        if h > fu * (1 + 1e-9) and not _km_reaches_zero(t, e, w):
            issues.append(_issue(CRITICAL, "ECON_EXTRAPOLATION_REQUIRED",
                                 f"Missing effectiveness parameter: the horizon ({h:.1f} {inp.unit}) exceeds the observed follow-up of "
                                 f"{inp.arms[arm].label} ({fu:.1f} {inp.unit}); select a survival extrapolation model.",
                                 f"Falta un parámetro de efectividad: el horizonte ({h:.1f} {UNITS['es'][inp.unit]}) supera el seguimiento observado de "
                                 f"{inp.arms[arm].label} ({fu:.1f} {UNITS['es'][inp.unit]}); seleccione un modelo de extrapolación de la "
                                 "supervivencia."))
            return float("nan"), None, None, set()
        est = EF.km_survival_at(t, e, h, w)
        return est.value, est.contrib, None, set()
    base, draws, keys = _curve_fn(inp, endpoint, arm, spec)
    if base is None:
        return float("nan"), None, None, set()
    if spec.approach == "km_then_parametric" and not (arm == 1 and spec.treated_curve == "comparator_hr") and h > fu:
        s_cut = EF.km_survival_at(t, e, fu, w).value
        p0 = max(float(base(np.array([fu]))[0]), 1e-300)
        val = s_cut * float(base(np.array([h]))[0]) / p0

        def dfn(D):
            s = draws(np.array([fu, h]), D)
            return s_cut * s[:, 1] / np.maximum(s[:, 0], 1e-300)
        return val, None, dfn, keys
    if spec.approach == "km_then_parametric" and h <= fu:
        est = EF.km_survival_at(t, e, h, w)
        return est.value, est.contrib, None, set()
    val = float(base(np.array([h]))[0])

    def dfn(D):
        return draws(np.array([h]), D)[:, 0]
    return val, None, dfn, keys


# ---------------------------------------------------------------------------
# Base case
# ---------------------------------------------------------------------------


def horizon_units(inp: CEAInputs, ov: Overrides) -> tuple[float, float]:
    s = inp.eco.analysis_settings
    if ov.horizon_years is not None:
        years = ov.horizon_years
    else:
        hz = ov.horizon or s.horizon
        s2 = dataclasses.replace(s, horizon=hz)
        years = s2.horizon_years()
    if years is None:   # observed follow-up: the shortest maximum follow-up of the strategies and endpoints used
        eps = ["os"] + (["pfs"] if needs_pfs(inp.eco) and inp.arms[1].pfs_time is not None else [])
        h = min(inp.max_followup(e, a) for e in eps for a in (1, 0))
        return h, h / inp.upy
    return years * inp.upy, years


def evaluate(inp: CEAInputs, ov: Optional[Overrides] = None, lang: str = "en") -> BaseCase:
    ov = ov or Overrides()
    eco = inp.eco
    s = eco.analysis_settings
    issues: list[Issue] = list(inp.issues)
    if not inp.arms:
        return _empty(issues)
    h, hy = horizon_units(inp, ov)
    c_rate = ov.cost_rate if ov.cost_rate is not None else s.cost_discount_rate
    e_rate = ov.effect_rate if ov.effect_rate is not None else s.effect_discount_rate
    if s.cost_discount_rate is None or s.effect_discount_rate is None:
        issues.append(_issue(CRITICAL, "ECON_NO_DISCOUNT", "Missing economic parameter: specify the annual discount rates of costs "
                             "and effects (0% is a valid choice).", "Falta un parámetro económico: especifique las tasas anuales de "
                             "descuento de costos y de efectos (0% es una opción válida)."))
    if not s.price_year:
        issues.append(_issue(CRITICAL, "ECON_NO_PRICE_YEAR", "Missing cost parameter: specify the price year of the analysis.",
                             "Falta un parámetro de costo: especifique el año de precios del análisis."))
    if s.horizon == "lifetime" and not _spec(eco, ov).enabled:
        issues.append(_issue(WARNING, "ECON_LIFETIME", "Lifetime analysis may require extrapolation beyond the observed follow-up "
                             "period.", "El análisis de toda la vida puede requerir extrapolación más allá del periodo de "
                             "seguimiento observado."))
    k_c = EF.continuous_rate(c_rate, inp.unit)
    k_e = EF.continuous_rate(e_rate, inp.unit)
    spec = _spec(eco, ov)
    meas = eco.effectiveness.measure
    tau = eco.effectiveness.rmst_tau if (meas == "rmst" and eco.effectiveness.rmst_tau) else None
    h_eff = tau if tau else h
    comps: list[Component] = []
    pkeys: set = set()
    extrapolated = False
    arm_results = {}
    allowed = PERSPECTIVE_CATEGORIES.get(s.perspective, ())
    if not eco.cost_items:
        issues.append(_issue(CRITICAL, "ECON_NO_COSTS", "Missing cost parameter: no cost items were defined.",
                             "Falta un parámetro de costo: no se definió ningún ítem de costo."))
    pc_frames = []
    for arm in (1, 0):
        A = inp.arms[arm]
        # -- effectiveness -------------------------------------------------
        details = {}
        e_val, e_con, e_draw, keys = _effect(inp, A, meas, h_eff, k_e, spec, issues)
        pkeys |= keys
        extrapolated |= bool(e_draw is not None)
        if arm in ov.effect_values:
            e_val, e_con, e_draw = ov.effect_values[arm], None, None
        comps.append(Component(arm, "effect", e_val, e_con, [], e_draw))
        details.update(_effect_details(inp, A, h, spec))
        # -- costs ---------------------------------------------------------
        items, cats = {}, {}
        pc = pd.DataFrame({"id": A.ids, "strategy": A.label, "weight": A.w})
        for it in eco.cost_items:
            if it.category not in allowed and it.category != "custom":
                issues.append(_issue(WARNING, "ECON_CATEGORY_PERSPECTIVE", f"Cost item '{it.name}' ({it.category}) is outside the "
                                     f"categories of the {s.perspective} perspective and was not included.",
                                     f"El ítem de costo '{it.name}' ({it.category}) no corresponde a las categorías de la "
                                     f"perspectiva {s.perspective} y no se incluyó."))
                continue
            if it.arm == "treated" and arm == 0 or it.arm == "comparator" and arm == 1:
                items[it.name] = 0.0
                comps.append(Component(arm, it.name, 0.0, np.zeros(A.n), [], None, it.category))
                continue
            mult = float(ov.item_multipliers.get(it.name, 1.0))
            comp, per_patient, k2, extra = _cost_item(inp, A, it, h, k_c, spec, ov, issues, mult)
            pkeys |= k2
            extrapolated |= extra
            comps.append(comp)
            items[it.name] = comp.base
            cats[it.category if it.category != "custom" else it.name] = cats.get(it.category if it.category != "custom" else it.name, 0.0) + comp.base
            pc[it.name] = per_patient
        cost = float(sum(items.values())) if items else float("nan")
        pc["total"] = pc[[c for c in pc.columns if c not in ("id", "strategy", "weight")]].sum(axis=1) if items else np.nan
        pc_frames.append(pc)
        arm_results[arm] = ArmResult(arm, A.label, A.n, cost, e_val, items, cats, details)
    dC = arm_results[1].cost - arm_results[0].cost
    dE = arm_results[1].effect - arm_results[0].effect
    ratio = icer(dC, dE)
    sit = situation(dC, dE)
    nmbs = [{"wtp": lam, "nmb_treated": nmb(arm_results[1].effect, arm_results[1].cost, lam),
             "nmb_comparator": nmb(arm_results[0].effect, arm_results[0].cost, lam), "inmb": dE * lam - dC}
            for lam in s.wtp_thresholds]
    if any(p.synthetic for p in eco.cost_parameters):
        issues.append(_issue(WARNING, "ECON_SYNTHETIC", "Synthetic (demonstration) parameter values are present: the results are "
                             "illustrative only.", "Hay valores sintéticos (de demostración) en los parámetros: los resultados son "
                             "solo ilustrativos."))
    base = BaseCase(h, hy, h_eff, meas, arm_results, dC, dE, ratio, sit, nmbs, comps, pkeys, _dedup(issues), extrapolated, {},
                    pd.concat(pc_frames, ignore_index=True), c_rate or 0.0, e_rate or 0.0, spec.model if spec.enabled else None)
    base.trace = trace(inp, base, lang)
    return base


def _dedup(issues: list) -> list:
    seen, out = set(), []
    for i in issues:
        key = (i.code, i.message)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def _empty(issues) -> BaseCase:
    nan = float("nan")
    return BaseCase(nan, nan, nan, "", {}, nan, nan, nan, "undefined", [], [], set(), issues, False, {}, pd.DataFrame(), 0.0, 0.0)


def _effect(inp: CEAInputs, A: ArmData, meas: str, h: float, k: float, spec: _Spec, issues: list):
    eco = inp.eco
    if meas in ("overall_survival", "life_years", "rmst"):
        v, c, d, keys, _ = _area(inp, "os", A.arm, h, k, spec, issues)
        scale = 1.0 / inp.upy if meas == "life_years" else 1.0
    elif meas in ("pfs", "pf_life_years"):
        if A.pfs_time is None:
            return float("nan"), None, None, set()
        v, c, d, keys, _ = _area(inp, "pfs", A.arm, h, k, spec, issues)
        scale = 1.0 / inp.upy if meas == "pf_life_years" else 1.0
    elif meas in ("deaths_avoided", "progressions_avoided"):
        ep = "os" if meas == "deaths_avoided" else "pfs"
        if ep == "pfs" and A.pfs_time is None:
            return float("nan"), None, None, set()
        v, c, d, keys = _surv_at(inp, ep, A.arm, h, spec, issues)
        v = v - 1.0
        dd = (lambda D, f=d: f(D) - 1.0) if d is not None else None
        return v, c, dd, keys
    else:
        var = eco.effectiveness.count_variable if meas in COUNT_MEASURES else eco.effectiveness.custom_variable
        if not var or var not in A.values:
            issues.append(_issue(CRITICAL, "ECON_MISSING_EFFECT", "Missing effectiveness parameter: select the outcome variable.",
                                 "Falta un parámetro de efectividad: seleccione la variable del desenlace."))
            return float("nan"), None, None, set()
        x = A.values[var]
        miss = int(np.isnan(x).sum())
        if miss:
            issues.append(_issue(CRITICAL, "ECON_MISSING_EFFECT", f"Missing effectiveness parameter: '{var}' has {miss} missing values "
                                 f"in {A.label}; economic data are not imputed.", f"Falta un parámetro de efectividad: '{var}' tiene "
                                 f"{miss} valores faltantes en {A.label}; los datos económicos no se imputan.", n=miss))
            return float("nan"), None, None, set()
        est = EF.weighted_mean(x, A.w)
        sign = -1.0 if (meas in COUNT_MEASURES or not eco.effectiveness.custom_higher_is_better) else 1.0
        return sign * est.value, sign * est.contrib, None, set()
    dd = (lambda D, f=d: f(D) * scale) if d is not None else None
    return v * scale, None if c is None else c * scale, dd, keys


def _effect_details(inp: CEAInputs, A: ArmData, h: float, spec: _Spec) -> dict:
    """Descriptive clinical quantities (undiscounted) for the effectiveness step."""
    from ttf.outcome.survival import kaplan_meier

    out = {}
    km = kaplan_meier(A.time, A.event, A.w)
    out["median_os"] = _median(km.time, km.surv)
    fu = inp.max_followup("os", A.arm)
    tau = min(h, fu)
    out["rmst_os"] = EF.km_area(A.time, A.event, tau, A.w).value
    out["rmst_os_tau"] = tau
    out["life_years_os"] = out["rmst_os"] / inp.upy
    out["events"] = float(np.sum(A.w * A.event) / np.sum(A.w))
    if A.pfs_time is not None:
        kp = kaplan_meier(A.pfs_time, A.pfs_event, A.w)
        out["median_pfs"] = _median(kp.time, kp.surv)
        out["rmst_pfs"] = EF.km_area(A.pfs_time, A.pfs_event, min(h, inp.max_followup("pfs", A.arm)), A.w).value
    return out


def _median(time, surv) -> float:
    idx = np.flatnonzero(surv <= 0.5)
    return float(time[idx[0]]) if idx.size else float("nan")


def _cost_item(inp: CEAInputs, A: ArmData, it, h: float, k: float, spec: _Spec, ov: Overrides, issues: list, mult: float):
    """Mean cost per patient of one item in one arm, its component and the per-patient costs."""
    eco = inp.eco
    n = A.n
    params = [p for p in (it.parameter, it.quantity_parameter) if p]
    if it.mode in ("patient_value", "unit_x_quantity"):
        if not it.variable or it.variable not in A.values:
            issues.append(_issue(CRITICAL, "ECON_MISSING_COST", f"Missing cost parameter: item '{it.name}' has no data variable.",
                                 f"Falta un parámetro de costo: el ítem '{it.name}' no tiene variable de datos."))
            return Component(A.arm, it.name, float("nan"), None, params, None, it.category), np.full(n, np.nan), set(), False
        x = A.values[it.variable]
        miss = int(np.isnan(x).sum())
        if miss:
            issues.append(_issue(CRITICAL, "ECON_MISSING_COST", f"Missing cost parameter: '{it.variable}' ({it.name}) has {miss} missing "
                                 f"values in {A.label}; economic data are not imputed. Record zero explicitly when no resource was used.",
                                 f"Falta un parámetro de costo: '{it.variable}' ({it.name}) tiene {miss} valores faltantes en {A.label}; "
                                 "los datos económicos no se imputan. Registre explícitamente cero cuando no se usó el recurso.", n=miss))
            return Component(A.arm, it.name, float("nan"), None, params, None, it.category), np.full(n, np.nan), set(), False
        if it.mode == "patient_value":
            unit = money_factor(eco, it.currency, it.price_year, issues, it.name)
            params = []
        else:
            unit = parameter_value(eco, it.parameter, ov, issues, it.name)
        # timing: at time zero, or spread uniformly over each patient's follow-up (discounted and cut at the horizon)
        if it.timing == "spread":
            T = np.maximum(A.time, 0.0)
            Ts = np.minimum(T, h)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(T > 0, (EF.discount_integral(0.0, Ts, k)) / T, 1.0)
        else:
            f = np.ones(n)
        per = x * unit * mult * f
        est = EF.weighted_mean(per, A.w)
        return Component(A.arm, it.name, est.value, est.contrib, params, None, it.category), per, set(), False
    unit = parameter_value(eco, it.parameter, ov, issues, it.name)
    if it.mode == "per_patient":
        q = parameter_value(eco, it.quantity_parameter, ov, issues, it.name, money=False) if it.quantity_parameter else 1.0
        v = unit * q * mult
        return Component(A.arm, it.name, v, np.zeros(n), params, None, it.category), np.full(n, v), set(), False
    # cost per time unit spent in a state, from the (discounted) area under the curves
    if it.mode == "per_time_alive":
        a, c, d, keys, ext = _area(inp, "os", A.arm, h, k, spec, issues)
    elif A.pfs_time is None:
        return Component(A.arm, it.name, float("nan"), None, params, None, it.category), np.full(n, np.nan), set(), False
    elif it.mode == "per_time_progression_free":
        a, c, d, keys, ext = _area(inp, "pfs", A.arm, h, k, spec, issues)
    else:
        a1, c1, d1, k1, e1 = _area(inp, "os", A.arm, h, k, spec, issues)
        a2, c2, d2, k2, e2 = _area(inp, "pfs", A.arm, h, k, spec, issues)
        a = a1 - a2
        c = None if (c1 is None or c2 is None) else c1 - c2
        d = None if (d1 is None and d2 is None) else _diff_draw(d1, d2, a1, a2)
        keys, ext = k1 | k2, e1 or e2
    rate = unit * mult
    dd = (lambda D, f=d: f(D) * rate) if d is not None else None
    return Component(A.arm, it.name, a * rate, None if c is None else c * rate, params, dd, it.category), \
        np.full(n, a * rate), keys, ext


def _diff_draw(d1, d2, a1, a2):
    def f(D):
        x1 = d1(D) if d1 is not None else a1
        x2 = d2(D) if d2 is not None else a2
        return x1 - x2
    return f


# ---------------------------------------------------------------------------
# Summaries and traceability
# ---------------------------------------------------------------------------


def cost_summary(base: BaseCase, lang: str = "en") -> pd.DataFrame:
    """Mean, median, standard deviation and 95% CI of the cost per patient by strategy (weighted)."""
    rows = []
    for arm in (1, 0):
        r = base.arms[arm]
        pc = base.patient_costs[base.patient_costs["strategy"] == r.label]
        arm_level = sum(c.base for c in base.components if c.arm == arm and c.key != "effect" and c.key not in pc.columns)
        tot = pc["total"].to_numpy(float) + arm_level if "total" in pc else np.full(len(pc), arm_level)
        w = pc["weight"].to_numpy(float)
        cov_se = _total_se(base, arm)
        m = float(np.sum(w * tot) / np.sum(w)) if len(tot) else float("nan")
        sd = float(np.sqrt(np.sum(w * (tot - m) ** 2) / np.sum(w))) if len(tot) else float("nan")
        rows.append({"strategy": r.label, "n": r.n, "mean": r.cost, "median": _wmedian(tot, w), "sd": sd,
                     "lower": r.cost - 1.959964 * cov_se, "upper": r.cost + 1.959964 * cov_se})
    return pd.DataFrame(rows)


def _total_se(base: BaseCase, arm: int) -> float:
    cs = [c.contrib for c in base.components if c.arm == arm and c.key != "effect" and c.contrib is not None]
    if not cs:
        return 0.0
    return float(np.sqrt(np.sum(np.sum(cs, axis=0) ** 2)))


def effect_se(base: BaseCase, arm: int) -> float:
    c = next((c for c in base.components if c.arm == arm and c.key == "effect"), None)
    return float(np.sqrt(np.sum(c.contrib ** 2))) if c is not None and c.contrib is not None else float("nan")


def _wmedian(x, w) -> float:
    if len(x) == 0:
        return float("nan")
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][np.searchsorted(cw, 0.5)])


def category_table(base: BaseCase, lang: str = "en") -> pd.DataFrame:
    cats = list(dict.fromkeys(list(base.arms[1].categories) + list(base.arms[0].categories)))
    rows = []
    for c in cats:
        t, k = base.arms[1].categories.get(c, 0.0), base.arms[0].categories.get(c, 0.0)
        rows.append({"category": lab(CATEGORY, c, lang), "treated": t, "comparator": k, "difference": t - k})
    rows.append({"category": "Total", "treated": base.arms[1].cost, "comparator": base.arms[0].cost, "difference": base.d_cost})
    return pd.DataFrame(rows)


def item_table(inp: CEAInputs, base: BaseCase, lang: str = "en") -> pd.DataFrame:
    rows = []
    for it in inp.eco.cost_items:
        t, k = base.arms[1].items.get(it.name), base.arms[0].items.get(it.name)
        if t is None and k is None:
            continue
        rows.append({"item": it.name, "category": lab(CATEGORY, it.category, lang), "treated": t or 0.0, "comparator": k or 0.0,
                     "difference": (t or 0.0) - (k or 0.0)})
    return pd.DataFrame(rows)


def trace(inp: CEAInputs, base: BaseCase, lang: str = "en") -> dict:
    """How each result was calculated: formula, inputs, data source and assumptions."""
    es = lang == "es"
    eco = inp.eco
    s = eco.analysis_settings
    cur = f"{s.currency_code} {s.price_year or ''}".strip()
    unit_e, per = effect_unit(base.measure, inp.unit, lang, eco.effectiveness.custom_label, eco.effectiveness.custom_higher_is_better,
                              base.effect_horizon if base.measure == "rmst" else None)
    lt, lc = inp.labels

    def param_node(name):
        p = eco.parameter(name)
        if p is None:
            return {"label": name, "value": None}
        src = "; ".join(x for x in (p.source, p.publication, p.author, str(p.year or ""), p.doi, p.url, p.country) if x)
        return {"label": name, "value": p.value, "unit": f"{p.currency} {p.unit} ({p.price_year or ''})".strip(),
                "source": src or ("sin fuente registrada" if es else "no source recorded"),
                "assumptions": ("valor sintético de demostración" if es else "synthetic demonstration value") if p.synthetic else p.notes}

    item_nodes = []
    for it in eco.cost_items:
        vals = {lt: base.arms[1].items.get(it.name), lc: base.arms[0].items.get(it.name)}
        formula = {
            "patient_value": "mean_i(w_i · c_i · f_i)" if not es else "media_i(w_i · c_i · f_i)",
            "unit_x_quantity": "unit cost × mean_i(w_i · q_i · f_i)" if not es else "costo unitario × media_i(w_i · q_i · f_i)",
            "per_patient": "unit cost × quantity" if not es else "costo unitario × cantidad",
            "per_time_alive": "rate × ∫ S(t) e^(-kt) dt", "per_time_progression_free": "rate × ∫ PFS(t) e^(-kt) dt",
            "per_time_post_progression": "rate × ∫ [S(t) - PFS(t)] e^(-kt) dt"}[it.mode]
        item_nodes.append({"label": it.name, "value": vals, "formula": formula,
                           "inputs": [param_node(p) for p in (it.parameter, it.quantity_parameter) if p] +
                           ([{"label": it.variable, "source": ("variable de la base de datos" if es else "data set variable")}]
                            if it.variable else []),
                           "assumptions": lab({"time_zero": ("costs at time zero", "costos en el tiempo cero"),
                                               "spread": ("costs spread over follow-up", "costos repartidos en el seguimiento")},
                                              it.timing, lang) if it.mode in ("patient_value", "unit_x_quantity") else ""})
    hr_note = ("La razón de riesgos no se usa como medida de efectividad; la supervivencia se transformó en una medida absoluta."
               if es else "The hazard ratio is not used as a measure of effectiveness; survival was transformed into an absolute measure.")
    tte = inp.inherited
    effect_node = {
        "label": ("Efectividad incremental" if es else "Incremental effectiveness"), "value": base.d_effect,
        "formula": "ΔE = E_I − E_C", "unit": unit_e,
        "inputs": [{"label": lab(MEASURE, base.measure, lang), "value": {lt: base.arms[1].effect, lc: base.arms[0].effect},
                    "source": (f"Emulación del ensayo objetivo: N = {tte.get('n')}, eventos = {tte.get('events')}, "
                               f"ponderación {tte.get('weighting')}" if es else
                               f"Target trial emulation: N = {tte.get('n')}, events = {tte.get('events')}, weighting {tte.get('weighting')}"),
                    "formula": ("∫ S(t) e^(-kt) dt (Kaplan-Meier ponderado o modelo extrapolado)" if es else
                                "∫ S(t) e^(-kt) dt (weighted Kaplan-Meier or extrapolated model)")
                    if base.measure not in ("deaths_avoided", "progressions_avoided", "hospitalizations_avoided",
                                            "adverse_events_avoided", "custom") else None}],
        "assumptions": hr_note + (" " + (f"Horizonte {base.effect_horizon:g} {inp.unit}; descuento {base.effect_rate:g}% anual."
                                         if es else f"Horizon {base.effect_horizon:g} {inp.unit}; discount {base.effect_rate:g}% per year.")),
    }
    cost_node = {"label": ("Costo incremental" if es else "Incremental cost"), "value": base.d_cost, "formula": "ΔC = C_I − C_C",
                 "unit": cur, "inputs": item_nodes,
                 "assumptions": (f"Descuento de costos {base.cost_rate:g}% anual; costos en {cur}." if es else
                                 f"Costs discounted at {base.cost_rate:g}% per year; costs in {cur}.")}
    return {"label": "ICER", "value": base.icer, "formula": "ICER = ΔC / ΔE", "unit": f"{cur} {per}",
            "inputs": [cost_node, effect_node],
            "assumptions": lab(DOMINANCE, base.situation, lang) if base.situation in DOMINANCE else ""}
