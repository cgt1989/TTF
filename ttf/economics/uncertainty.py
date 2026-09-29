"""Uncertainty in the cost-effectiveness analysis.

Three sources of uncertainty are kept apart (Briggs et al., 2012):

* **Sampling uncertainty** of the clinical and resource-use data of the emulated trial. Costs and effects of each
  strategy are drawn from a multivariate normal distribution whose covariance is the sum of products of the
  per-participant influence contributions (so the correlation between costs and effects of the same participants is
  preserved); extrapolated survival is drawn from the asymptotic distribution of the model parameters.
* **Parameter uncertainty** of unit costs and other economic parameters, drawn from their assigned distributions
  (gamma for costs, beta for probabilities, normal or log-normal for other quantities).
* **Structural uncertainty** (survival model, time horizon, cost structure, effectiveness definition), explored
  with scenario analyses, which are reported separately and never combined into a single estimate.

The cost-effectiveness acceptability curve (Fenwick et al., 2001) and the net monetary benefit (Stinnett and
Mullahy, 1998) summarise the probabilistic results for willingness-to-pay values entered by the user.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ttf.economics import analysis as AN
from ttf.economics.config import DEFAULT_DISTRIBUTION, SensitivityParameter

Z95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Draws
# ---------------------------------------------------------------------------


def draw_parameter(value: float, se: Optional[float], dist: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draws of an economic parameter with mean ``value`` and standard error ``se``."""
    if value is None or not se or se <= 0 or dist == "fixed":
        return np.full(n, float(value if value is not None else np.nan))
    v, se = float(value), float(se)
    if dist == "gamma" and v > 0:
        k = (v / se) ** 2
        return rng.gamma(k, se ** 2 / v, n)
    if dist == "beta" and 0 < v < 1 and se ** 2 < v * (1 - v):
        c = v * (1 - v) / se ** 2 - 1
        return rng.beta(v * c, (1 - v) * c, n)
    if dist == "lognormal" and v > 0:
        s2 = np.log1p(se ** 2 / v ** 2)
        return rng.lognormal(np.log(v) - s2 / 2, np.sqrt(s2), n)
    return rng.normal(v, se, n)


def _mvn(rng: np.random.Generator, mean: np.ndarray, cov: np.ndarray, n: int) -> np.ndarray:
    """Multivariate normal draws for a positive semidefinite covariance (eigenvalues clipped at zero)."""
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    L = vecs * np.sqrt(np.clip(vals, 0.0, None))
    return mean + rng.standard_normal((n, mean.size)) @ L.T


def parametric_draws(inp: AN.CEAInputs, base: AN.BaseCase, n: int, rng: np.random.Generator, sampling: bool) -> dict:
    D = {}
    for key in base.parametric_keys:
        if key == ("hr",):
            hr = inp.hr or {}
            lhr = np.log(hr.get("HR", 1.0))
            se = (np.log(hr["upper"]) - np.log(hr["lower"])) / (2 * Z95) if hr.get("upper") else 0.0
            D[key] = np.exp(rng.normal(lhr, se, n)) if sampling else np.full(n, np.exp(lhr))
            continue
        f = inp.fit(key[0], key[1], base.model)
        D[key] = f.draw(n, rng) if sampling else np.tile(f.theta, (n, 1))
    return D


def simulate(inp: AN.CEAInputs, base: AN.BaseCase, n: int, seed: int, sampling: bool = True, parameters: bool = True,
             wtp: Optional[list] = None) -> pd.DataFrame:
    """Probabilistic draws of costs and effects of both strategies."""
    rng = np.random.default_rng(seed)
    eco = inp.eco
    D = parametric_draws(inp, base, n, rng, sampling)
    # parameter ratios (draw / point value)
    ratios = {}
    for p in eco.cost_parameters:
        if not any(p.name in c.params for c in base.components):
            continue
        if parameters and p.value:
            dist = p.distribution or DEFAULT_DISTRIBUTION.get(p.kind, "normal")
            ratios[p.name] = draw_parameter(p.value, p.se, dist, n, rng) / float(p.value)
        else:
            ratios[p.name] = np.ones(n)
    vals = {}
    for arm in (1, 0):
        comps = [c for c in base.components if c.arm == arm]
        lin = [c for c in comps if c.contrib is not None and c.draw is None]
        x = {c.key: np.full(n, c.base) for c in comps}
        if sampling and lin:
            M = np.column_stack([c.contrib for c in lin])
            cov = M.T @ M
            mean = np.array([c.base for c in lin])
            z = _mvn(rng, mean, cov, n)
            for j, c in enumerate(lin):
                x[c.key] = z[:, j]
        for c in comps:
            if c.draw is not None:
                x[c.key] = np.asarray(c.draw(D), float)
            for p in c.params:
                if p in ratios:
                    x[c.key] = x[c.key] * ratios[p]
        vals[arm] = x
    out = pd.DataFrame({
        "cost_treated": sum(v for k, v in vals[1].items() if k != "effect"),
        "cost_comparator": sum(v for k, v in vals[0].items() if k != "effect"),
        "effect_treated": vals[1]["effect"], "effect_comparator": vals[0]["effect"],
    })
    out["incremental_cost"] = out["cost_treated"] - out["cost_comparator"]
    out["incremental_effect"] = out["effect_treated"] - out["effect_comparator"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["icer"] = np.where(np.abs(out["incremental_effect"]) > 1e-12, out["incremental_cost"] / out["incremental_effect"], np.nan)
    for j, lam in enumerate(wtp if wtp is not None else eco.analysis_settings.wtp_thresholds):
        sfx = "" if j == 0 else f"_{j + 1}"
        out[f"nmb_treated{sfx}"] = out["effect_treated"] * lam - out["cost_treated"]
        out[f"nmb_comparator{sfx}"] = out["effect_comparator"] * lam - out["cost_comparator"]
        out[f"inmb{sfx}"] = out[f"nmb_treated{sfx}"] - out[f"nmb_comparator{sfx}"]
    return out


@dataclass
class SamplingSummary:
    """Sampling uncertainty of the base case (economic parameters fixed)."""
    cov: np.ndarray                     # covariance of (incremental effect, incremental cost)
    se_cost: dict
    se_effect: dict
    d_cost_ci: tuple
    d_effect_ci: tuple
    inmb_ci: list


def sampling_summary(inp: AN.CEAInputs, base: AN.BaseCase, n: int = 4000, seed: int = 1) -> SamplingSummary:
    sims = simulate(inp, base, n, seed, sampling=True, parameters=False, wtp=[])
    X = sims[["incremental_effect", "incremental_cost"]].to_numpy()
    cov = np.cov(X, rowvar=False)
    se_de, se_dc = np.sqrt(np.diag(cov))
    inmb = []
    for lam in inp.eco.analysis_settings.wtp_thresholds:
        v = base.d_effect * lam - base.d_cost
        se = np.sqrt(lam ** 2 * cov[0, 0] + cov[1, 1] - 2 * lam * cov[0, 1])
        inmb.append({"wtp": lam, "inmb": v, "lower": v - Z95 * se, "upper": v + Z95 * se})
    return SamplingSummary(cov,
                           {1: float(sims["cost_treated"].std()), 0: float(sims["cost_comparator"].std())},
                           {1: float(sims["effect_treated"].std()), 0: float(sims["effect_comparator"].std())},
                           (base.d_cost - Z95 * se_dc, base.d_cost + Z95 * se_dc),
                           (base.d_effect - Z95 * se_de, base.d_effect + Z95 * se_de), inmb)


def ceac(sims: pd.DataFrame, lambdas) -> pd.DataFrame:
    """Probability that each strategy has the highest net monetary benefit for each willingness to pay."""
    dE = sims["incremental_effect"].to_numpy()[:, None]
    dC = sims["incremental_cost"].to_numpy()[:, None]
    lam = np.asarray(lambdas, float)[None, :]
    p = np.mean(dE * lam - dC > 0, axis=0)
    return pd.DataFrame({"wtp": np.asarray(lambdas, float), "p_treated": p, "p_comparator": 1 - p})


def ceac_grid(base: AN.BaseCase, eco, n: int = 101) -> np.ndarray:
    mx = eco.sensitivity.ceac_max_wtp
    if not mx:
        cands = [abs(base.icer) * 3 if np.isfinite(base.icer) else 0.0] + [2 * w for w in eco.analysis_settings.wtp_thresholds]
        mx = max(cands) or (abs(base.d_cost) / max(abs(base.d_effect), 1e-9) * 3 if np.isfinite(base.d_cost) else 1.0)
    return np.linspace(0.0, float(mx), n)


# ---------------------------------------------------------------------------
# Deterministic sensitivity analyses
# ---------------------------------------------------------------------------


def _override(sp: SensitivityParameter, value: float) -> AN.Overrides:
    ov = AN.Overrides()
    t = sp.target
    if t == "cost_parameter":
        ov.param_values = {sp.reference: value}
    elif t == "item_quantity":
        ov.item_multipliers = {sp.reference: value}
    elif t == "cost_discount":
        ov.cost_rate = value
    elif t == "effect_discount":
        ov.effect_rate = value
    elif t == "effect_treated":
        ov.effect_values = {1: value}
    elif t == "effect_comparator":
        ov.effect_values = {0: value}
    elif t == "horizon_years":
        ov.horizon_years = value
    return ov


def _merge(a: AN.Overrides, b: AN.Overrides) -> AN.Overrides:
    out = dataclasses.replace(a)
    for f in dataclasses.fields(b):
        v = getattr(b, f.name)
        if isinstance(v, dict):
            setattr(out, f.name, {**getattr(a, f.name), **v})
        elif v is not None:
            setattr(out, f.name, v)
    return out


def default_range(inp: AN.CEAInputs, base: AN.BaseCase, sp: SensitivityParameter, samp: Optional[SamplingSummary]) -> tuple:
    """Low and high values; the 95% CI of the effect of each strategy when not given."""
    if sp.low is not None and sp.high is not None:
        return sp.low, sp.high
    if sp.target in ("effect_treated", "effect_comparator") and samp is not None:
        arm = 1 if sp.target == "effect_treated" else 0
        e, se = base.arms[arm].effect, samp.se_effect[arm]
        return e - Z95 * se, e + Z95 * se
    if sp.target == "cost_parameter":
        p = inp.eco.parameter(sp.reference)
        if p is not None and p.low is not None and p.high is not None:
            return p.low, p.high
    return sp.low, sp.high


def one_way(inp: AN.CEAInputs, base: AN.BaseCase, samp: Optional[SamplingSummary] = None, lang: str = "en") -> pd.DataFrame:
    s = inp.eco.analysis_settings
    lam = s.wtp_thresholds[0] if s.wtp_thresholds else None
    rows = []
    for sp in inp.eco.sensitivity.one_way:
        lo, hi = default_range(inp, base, sp, samp)
        if lo is None or hi is None:
            continue
        r = {"parameter": sp.label or sp.reference, "target": sp.target, "low": lo, "high": hi}
        for tag, v in (("low", lo), ("high", hi)):
            b = AN.evaluate(inp, _override(sp, v), lang)
            r[f"icer_{tag}"] = b.icer
            r[f"d_cost_{tag}"] = b.d_cost
            r[f"d_effect_{tag}"] = b.d_effect
            r[f"situation_{tag}"] = b.situation
            r[f"inmb_{tag}"] = (b.d_effect * lam - b.d_cost) if lam is not None else np.nan
        r["icer_range"] = abs(r["icer_high"] - r["icer_low"]) if np.isfinite(r["icer_high"]) and np.isfinite(r["icer_low"]) else np.nan
        r["inmb_range"] = abs(r["inmb_high"] - r["inmb_low"])
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        key = "icer_range" if df["icer_range"].notna().all() else "inmb_range"
        df = df.sort_values(key, ascending=False, na_position="last").reset_index(drop=True)
    return df


def two_way(inp: AN.CEAInputs, base: AN.BaseCase, samp: Optional[SamplingSummary] = None, lang: str = "en") -> Optional[dict]:
    sens = inp.eco.sensitivity
    if len(sens.two_way) != 2:
        return None
    sps = [next((p for p in sens.one_way if (p.label or p.reference) == name), None) for name in sens.two_way]
    if any(p is None for p in sps):
        return None
    ranges = [default_range(inp, base, p, samp) for p in sps]
    if any(r[0] is None or r[1] is None for r in ranges):
        return None
    k = max(int(sens.two_way_steps), 2)
    a_vals, b_vals = [np.linspace(r[0], r[1], k) for r in ranges]
    lam = inp.eco.analysis_settings.wtp_thresholds[0] if inp.eco.analysis_settings.wtp_thresholds else None
    icers = np.full((k, k), np.nan)
    inmb = np.full((k, k), np.nan)
    sit = np.empty((k, k), dtype=object)
    for i, a in enumerate(a_vals):
        for j, bv in enumerate(b_vals):
            b = AN.evaluate(inp, _merge(_override(sps[0], a), _override(sps[1], bv)), lang)
            icers[i, j] = b.icer
            sit[i, j] = b.situation
            if lam is not None:
                inmb[i, j] = b.d_effect * lam - b.d_cost
    return {"a": sps[0].label or sps[0].reference, "b": sps[1].label or sps[1].reference, "a_values": a_vals, "b_values": b_vals,
            "icer": icers, "inmb": inmb, "situation": sit, "wtp": lam}


def scenarios(inp: AN.CEAInputs, lang: str = "en") -> pd.DataFrame:
    rows = []
    for sc in inp.eco.sensitivity.scenarios:
        ov = AN.Overrides(horizon=sc.horizon, model=sc.extrapolation_model, approach=sc.extrapolation_approach,
                          cost_rate=sc.cost_discount_rate, effect_rate=sc.effect_discount_rate,
                          item_multipliers=dict(sc.item_multipliers or {}), param_values=dict(sc.parameter_values or {}))
        if sc.horizon == "custom" and sc.horizon_custom_years:
            ov.horizon_years = sc.horizon_custom_years
        b = AN.evaluate(inp, ov, lang)
        crit = [i.message for i in b.issues if i.severity == AN.CRITICAL]
        rows.append({"scenario": sc.name, "description": sc.description, "horizon_years": b.horizon_years,
                     "model": b.model or "", "cost_treated": b.arms[1].cost, "cost_comparator": b.arms[0].cost,
                     "effect_treated": b.arms[1].effect, "effect_comparator": b.arms[0].effect,
                     "incremental_cost": b.d_cost, "incremental_effect": b.d_effect, "icer": b.icer, "situation": b.situation,
                     "problems": "; ".join(crit)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Complete analysis
# ---------------------------------------------------------------------------


@dataclass
class CEAResult:
    inputs: AN.CEAInputs
    base: AN.BaseCase
    sampling: Optional[SamplingSummary] = None
    one_way: pd.DataFrame = field(default_factory=pd.DataFrame)
    two_way: Optional[dict] = None
    psa: Optional[pd.DataFrame] = None
    ceac: Optional[pd.DataFrame] = None
    scenarios: pd.DataFrame = field(default_factory=pd.DataFrame)
    fits: dict = field(default_factory=dict)
    lang: str = "en"

    @property
    def blocked(self) -> bool:
        return self.base.blocked

    # -- separate data structures (clinical, costs, parameters, settings, simulations, results) --
    @property
    def clinical_data(self) -> pd.DataFrame:
        return self.inputs.clinical_data

    @property
    def cost_data(self) -> pd.DataFrame:
        return self.base.patient_costs

    @property
    def cost_parameters(self) -> pd.DataFrame:
        return pd.DataFrame([dataclasses.asdict(p) for p in self.inputs.eco.cost_parameters])

    @property
    def effectiveness_parameters(self) -> dict:
        return {"measure": self.base.measure, "effect_horizon": self.base.effect_horizon, "model": self.base.model,
                **{f"arm_{a}": r.details for a, r in self.base.arms.items()}}

    @property
    def analysis_settings(self) -> dict:
        return dataclasses.asdict(self.inputs.eco.analysis_settings)

    @property
    def sensitivity_parameters(self) -> dict:
        return dataclasses.asdict(self.inputs.eco.sensitivity)

    @property
    def simulation_results(self) -> Optional[pd.DataFrame]:
        return self.psa

    @property
    def economic_results(self) -> dict:
        out = self.base.to_dict()
        if self.sampling is not None:
            out["incremental_cost_ci"] = list(self.sampling.d_cost_ci)
            out["incremental_effect_ci"] = list(self.sampling.d_effect_ci)
            out["inmb_ci"] = self.sampling.inmb_ci
        return out

    def to_dict(self) -> dict:
        return {"economic_results": self.economic_results, "analysis_settings": self.analysis_settings,
                "effectiveness_parameters": self.effectiveness_parameters,
                "one_way": self.one_way.to_dict(orient="records") if len(self.one_way) else [],
                "scenarios": self.scenarios.to_dict(orient="records") if len(self.scenarios) else [],
                "psa_summary": None if self.psa is None else self.psa.describe().to_dict()}


def run_cea(core, config, linked: Optional[pd.DataFrame] = None, lang: str = "en", progress=None) -> CEAResult:
    """Base case, sampling uncertainty, deterministic, probabilistic and scenario analyses."""
    step = (lambda name, f: progress(name, f)) if progress else (lambda name, f: None)
    inp = AN.build_inputs(core, config, linked)
    base = AN.evaluate(inp, lang=lang)
    res = CEAResult(inp, base, lang=lang)
    if base.blocked:
        return res
    step("sampling", 0.1)
    res.sampling = sampling_summary(inp, base)
    step("one_way", 0.25)
    res.one_way = one_way(inp, base, res.sampling, lang)
    step("two_way", 0.4)
    res.two_way = two_way(inp, base, res.sampling, lang)
    sens = inp.eco.sensitivity
    if sens.psa_enabled:
        step("psa", 0.55)
        res.psa = simulate(inp, base, int(sens.psa_simulations), int(sens.psa_seed), sampling=sens.psa_sampling, parameters=True)
        res.ceac = ceac(res.psa, ceac_grid(base, inp.eco))
    step("scenarios", 0.8)
    res.scenarios = scenarios(inp, lang)
    if base.model or inp.eco.effectiveness.extrapolation.enabled:
        res.fits = {(ep, a): inp.fits_for(ep, a) for ep in (["os"] + (["pfs"] if AN.needs_pfs(inp.eco) else [])) for a in (1, 0)}
    step("done", 1.0)
    return res
