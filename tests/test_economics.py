"""Cost-effectiveness analysis (Step 12): estimators, parametric models, base case, uncertainty and reports."""

import copy
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from ttf.economics import analysis as AN
from ttf.economics import effectiveness as EF
from ttf.economics import extrapolation as X
from ttf.economics import uncertainty as UN
from ttf.economics.config import (
    CURRENCIES,
    SURVIVAL_MODELS,
    AnalysisSettings,
    CostItem,
    CostParameter,
    CurrencyConversion,
    InflationAdjustment,
)
from ttf.pipeline import run_core


@pytest.fixture(scope="module")
def cea(demo):
    from ttf.data.io import load_data
    from ttf.demo import demo_cea_config, simulate_nsclc
    from ttf.economics.demo import simulate_resources

    df, cfg0, path = demo
    cfg = demo_cea_config()
    cfg.data = copy.deepcopy(cfg0.data)
    buf = simulate_resources(simulate_nsclc()).to_csv(index=False).encode()
    linked, meta = load_data(buf, filename="demo_nsclc_resources.csv")
    cfg.economics.cost_data.linked_sha256 = meta["sha256"]
    core = run_core(df, cfg)
    return df, cfg, core, linked


def _run(cea, mutate=None, **kw):
    df, cfg, core, linked = cea
    c = cfg.copy()
    if mutate:
        mutate(c)
    inp = AN.build_inputs(core, c, linked)
    return inp, AN.evaluate(inp, **kw)


def _codes(base):
    return {i.code for i in base.issues}


# -- estimators -------------------------------------------------------------------------------


def test_km_area_and_survival_reproduce_existing_estimators(ref_data):
    from ttf.outcome.survival import kaplan_meier, rmst

    d = ref_data
    a = EF.km_area(d.time, d.ev, 20, d.w)
    r = rmst(d.time, d.ev, 20, d.w)
    assert a.value == pytest.approx(r.rmst) and a.se == pytest.approx(r.se)
    km = kaplan_meier(d.time, d.ev, d.w)
    i = np.searchsorted(km.time, 12, side="right") - 1
    s = EF.km_survival_at(d.time, d.ev, 12, d.w)
    assert s.value == pytest.approx(km.surv[i])
    assert s.se == pytest.approx(km.surv[i] * km.se_log[i], rel=1e-10)


def test_discounted_area_closed_forms():
    k = EF.continuous_rate(3.0, "months")
    assert k == pytest.approx(np.log(1.03) / 12)
    t = np.array([100.0, 120.0])                       # no event before the horizon: S(t) = 1
    a = EF.km_area(t, np.zeros(2), 60, None, k)
    assert a.value == pytest.approx((1 - np.exp(-k * 60)) / k)
    lam = 0.05
    got = X.restricted_mean("exponential", [np.log(lam)], 60, k, n_grid=2001)
    assert got == pytest.approx((1 - np.exp(-(lam + k) * 60)) / (lam + k), rel=1e-6)


def test_weighted_mean_influence():
    x, w = np.array([1.0, 2.0, 6.0]), np.array([1.0, 2.0, 1.0])
    e = EF.weighted_mean(x, w)
    assert e.value == pytest.approx(11 / 4)
    assert np.sum(e.contrib) == pytest.approx(0.0)


# -- parametric models ------------------------------------------------------------------------


def _surv_data(seed=3, n=400):
    rng = np.random.default_rng(seed)
    t = rng.weibull(1.3, n) * 20
    c = rng.uniform(5, 40, n)
    return np.minimum(t, c), (t <= c).astype(int), rng.uniform(0.4, 2.5, n)


def test_generalized_gamma_nests_weibull_and_lognormal():
    time, ev, w = _surv_data()
    fits = X.fit_all(time, ev, w)
    assert set(fits) == set(SURVIVAL_MODELS)
    assert fits["gengamma"].loglik >= max(fits["weibull"].loglik, fits["lognormal"].loglik) - 1e-6
    th = fits["weibull"].theta
    grid = np.linspace(0.5, 60, 50)
    np.testing.assert_allclose(X.survival("gengamma", grid, np.r_[th, 1.0]), X.survival("weibull", grid, th), rtol=1e-8)
    np.testing.assert_allclose(X.survival("gengamma", grid, np.r_[th, 1e-7]), X.survival("lognormal", grid, th), rtol=1e-5)
    assert X.best_by(fits, "aic") in SURVIVAL_MODELS


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_parametric_fits_match_r_survreg(tmp_path):
    time, ev, w = _surv_data()
    pd.DataFrame(dict(time=time, ev=ev, w=w)).to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "s.R").write_text(
        'library(survival); d <- read.csv("d.csv"); out <- NULL\n'
        'for (m in c("exponential", "weibull", "lognormal", "loglogistic")) {\n'
        '  f <- survreg(Surv(time, ev) ~ 1, data = d, weights = w, dist = m)\n'
        '  r <- as.matrix(residuals(f, type = "dfbeta")); v <- t(d$w * r) %*% (d$w * r)\n'
        '  th <- c(coef(f), if (m != "exponential") log(f$scale))\n'
        '  out <- rbind(out, data.frame(model = m, j = seq_along(th), theta = th, se = sqrt(diag(v)), loglik = f$loglik[1]))\n'
        '}\nwrite.csv(out, "r.csv", row.names = FALSE)\n')
    res = subprocess.run(["Rscript", "s.R"], cwd=tmp_path, capture_output=True, text=True)
    if "there is no package called" in res.stderr:
        pytest.skip("R package 'survival' not available")
    assert res.returncode == 0, res.stderr
    r = pd.read_csv(tmp_path / "r.csv")
    for m, g in r.groupby("model"):
        f = X.fit(m, time, ev, w)
        th = f.theta.copy()
        if m == "exponential":           # survreg: log T = mu + W, lambda = exp(-mu)
            th = -th
        np.testing.assert_allclose(th, g["theta"], rtol=1e-4, atol=1e-5)
        assert f.loglik == pytest.approx(g["loglik"].iloc[0], rel=1e-7)
        np.testing.assert_allclose(np.sqrt(np.diag(f.vcov)), g["se"], rtol=2e-3)


# -- base case --------------------------------------------------------------------------------


def test_base_case_icer_and_nmb(cea):
    inp, b = _run(cea)
    assert not b.blocked, [i.message for i in b.issues]
    assert b.d_cost == pytest.approx(b.arms[1].cost - b.arms[0].cost)
    assert b.d_effect == pytest.approx(b.arms[1].effect - b.arms[0].effect)
    assert b.icer == pytest.approx(b.d_cost / b.d_effect)
    lam = inp.eco.analysis_settings.wtp_thresholds[0]
    assert b.nmb[0]["inmb"] == pytest.approx(b.d_effect * lam - b.d_cost)
    assert b.nmb[0]["nmb_treated"] == pytest.approx(b.arms[1].effect * lam - b.arms[1].cost)
    assert "ECON_SYNTHETIC" in _codes(b)
    assert sum(b.arms[1].categories.values()) == pytest.approx(b.arms[1].cost)
    # life years are the discounted restricted mean survival time in years
    A = inp.arms[1]
    k = EF.continuous_rate(3.0, "months")
    assert b.arms[1].effect == pytest.approx(EF.km_area(A.time, A.event, 36, A.w, k).value / 12)


def test_clinical_analysis_is_unchanged(cea):
    df, cfg, core, _ = cea
    c = cfg.copy()
    c.economics.analysis_settings.enabled = False
    other = run_core(df, c)
    assert other.survival.hr()["HR"] == pytest.approx(core.survival.hr()["HR"])
    np.testing.assert_allclose(other.adjustment.weights, core.adjustment.weights)


@pytest.mark.parametrize("dc,de,expected", [(-1, 1, "dominant"), (1, -1, "dominated"), (1, 1, "NE"), (-1, -1, "SW"), (1, 0, "equal_effect")])
def test_situation(dc, de, expected):
    assert AN.situation(dc, de) == expected
    assert np.isnan(AN.icer(1.0, 0.0))


def test_missing_economic_data_are_not_imputed(cea):
    df, cfg, core, linked = cea
    lk = linked.copy()
    lk.loc[lk.index[:5], "ward_days"] = np.nan
    b = AN.evaluate(AN.build_inputs(core, cfg, lk))
    assert "ECON_MISSING_COST" in _codes(b) and b.blocked
    msg = next(i for i in b.issues if i.code == "ECON_MISSING_COST").message
    assert "Missing cost parameter" in msg and "no se imputan" in msg.es

    def no_rate(c):
        c.economics.analysis_settings.cost_discount_rate = None
    assert "ECON_NO_DISCOUNT" in _codes(_run(cea, no_rate)[1])

    def no_value(c):
        c.economics.cost_parameters[0].value = None
    assert "ECON_MISSING_PARAMETER" in _codes(_run(cea, no_value)[1])


def test_horizon_beyond_follow_up_requires_a_chosen_model(cea):
    def lifetime(c):
        c.economics.analysis_settings.horizon = "lifetime"
    _, b = _run(cea, lifetime)
    assert "ECON_EXTRAPOLATION_REQUIRED" in _codes(b) and "ECON_LIFETIME" in _codes(b) and b.blocked

    def chosen(c):
        lifetime(c)
        c.economics.effectiveness.extrapolation.enabled = True
        c.economics.effectiveness.extrapolation.model = "weibull"
    inp, b2 = _run(cea, chosen)
    assert not b2.blocked and b2.extrapolated and b2.model == "weibull"
    assert b2.horizon == pytest.approx(30 * 12)
    # the comparator curve times the hazard ratio only for proportional hazards models
    def ph(c):
        chosen(c)
        c.economics.effectiveness.extrapolation.treated_curve = "comparator_hr"
    _, b3 = _run(cea, ph)
    assert ("hr",) in b3.parametric_keys and not b3.blocked


def test_currency_conversion_and_inflation(cea):
    def clp(c):
        p = c.economics.cost_parameters[0]
        p.currency, p.value, p.price_year = "CLP", 3_000_000.0, 2024
    _, b = _run(cea, clp)
    assert {"ECON_NO_CONVERSION", "ECON_NO_INFLATION"} <= _codes(b)

    def clp_ok(c):
        clp(c)
        s = c.economics.analysis_settings
        s.conversions = [CurrencyConversion("CLP", 0.001)]
        s.inflation = [InflationAdjustment(2024, 1.1)]
    _, b2 = _run(cea, clp_ok)
    _, b0 = _run(cea)
    assert not b2.blocked
    ratio = b2.arms[1].items["Afatinib"] / b0.arms[1].items["Afatinib"]
    assert ratio == pytest.approx(3_000_000 * 0.001 * 1.1 / 2_800)


def test_currency_defaults_to_us_dollars_and_can_be_changed(cea):
    assert CURRENCIES[0] == AnalysisSettings().currency == "USD"
    assert "CLP" in CURRENCIES
    _, b0 = _run(cea)

    def to_clp(c):
        c.economics.analysis_settings.currency = "CLP"
        assert c.economics.unconverted_currencies() == ["USD"]
        c.economics.analysis_settings.conversions = [CurrencyConversion("USD", 1000.0)]   # arbitrary rate for the test
        assert c.economics.unconverted_currencies() == []
    _, b = _run(cea, to_clp)
    assert not b.blocked
    assert b.icer == pytest.approx(1000 * b0.icer)


def test_cost_item_modes(cea):
    def simple(c):
        e = c.economics
        e.cost_parameters = [CostParameter("fixed", 1000.0, kind="cost", currency="USD", price_year=2026),
                             CostParameter("doses", 3.0, kind="quantity"),
                             CostParameter("monthly", 10.0, kind="cost", currency="USD", price_year=2026)]
        e.cost_items = [CostItem("A", "treatment", "per_patient", parameter="fixed", quantity_parameter="doses", arm="treated"),
                        CostItem("B", "monitoring", "per_time_alive", parameter="monthly")]
        e.analysis_settings.cost_discount_rate = 0.0
    inp, b = _run(cea, simple)
    assert b.arms[1].items["A"] == pytest.approx(3000.0) and b.arms[0].items["A"] == 0.0
    A = inp.arms[0]
    assert b.arms[0].items["B"] == pytest.approx(10.0 * EF.km_area(A.time, A.event, 36, A.w).value)


def test_effect_measures_and_units(cea):
    from ttf.economics.labels import effect_unit

    def deaths(c):
        c.economics.effectiveness.measure = "deaths_avoided"
    inp, b = _run(cea, deaths)
    s1 = EF.km_survival_at(inp.arms[1].time, inp.arms[1].event, 36, inp.arms[1].w).value
    s0 = EF.km_survival_at(inp.arms[0].time, inp.arms[0].event, 36, inp.arms[0].w).value
    assert b.d_effect == pytest.approx(s1 - s0)
    assert effect_unit("deaths_avoided", "months", "es")[1] == "por muerte evitada"
    assert effect_unit("life_years", "months", "en")[1] == "per life year gained"

    def pfs(c):
        c.economics.effectiveness.measure = "pf_life_years"
    _, bp = _run(cea, pfs)
    assert not bp.blocked and 0 < bp.arms[1].effect < b.arms[1].effect + 5

    def hosp(c):
        c.economics.effectiveness.measure = "hospitalizations_avoided"
        c.economics.effectiveness.count_variable = "hospital_admissions"
    inp2, bh = _run(cea, hosp)
    A = inp2.arms[0]
    assert bh.arms[0].effect == pytest.approx(-np.sum(A.w * A.values["hospital_admissions"]) / A.w.sum())


# -- uncertainty ------------------------------------------------------------------------------


def test_probabilistic_analysis(cea):
    inp, b = _run(cea)
    s1 = UN.simulate(inp, b, 3000, 7)
    s2 = UN.simulate(inp, b, 3000, 7)
    pd.testing.assert_frame_equal(s1, s2)
    assert s1["incremental_cost"].mean() == pytest.approx(b.d_cost, rel=0.03)
    assert s1["incremental_effect"].mean() == pytest.approx(b.d_effect, rel=0.05)
    fixed = UN.simulate(inp, b, 50, 1, sampling=False, parameters=False)
    np.testing.assert_allclose(fixed["incremental_cost"], b.d_cost)
    ce = UN.ceac(s1, [0.0, 1e12])
    assert ce["p_treated"].iloc[0] == pytest.approx((s1["incremental_cost"] < 0).mean())
    assert ce["p_treated"].iloc[1] == pytest.approx((s1["incremental_effect"] > 0).mean(), abs=1e-3)
    g = UN.draw_parameter(100.0, 10.0, "gamma", 200000, np.random.default_rng(0))
    assert g.mean() == pytest.approx(100, rel=0.01) and g.std() == pytest.approx(10, rel=0.02)
    bt = UN.draw_parameter(0.3, 0.05, "beta", 200000, np.random.default_rng(0))
    assert bt.mean() == pytest.approx(0.3, rel=0.01) and (bt > 0).all() and (bt < 1).all()


def test_deterministic_analyses(cea):
    inp, b = _run(cea)
    samp = UN.sampling_summary(inp, b, 2000)
    ow = UN.one_way(inp, b, samp)
    row = ow[ow["parameter"] == "Afatinib, 28-day supply"].iloc[0]
    ref = AN.evaluate(inp, AN.Overrides(param_values={"Afatinib, 28-day supply": row["low"]}))
    assert row["icer_low"] == pytest.approx(ref.icer)
    tw = UN.two_way(inp, b, samp)
    assert tw["icer"].shape == (5, 5)
    mid = tw["icer"][2, 2]
    assert mid == pytest.approx(b.icer, rel=1e-6)       # both parameters at their base values in the middle cell
    sc = UN.scenarios(inp)
    assert list(sc["scenario"].str[0]) == ["A", "B", "C"] and (sc["problems"] == "").all()
    assert sc.iloc[0]["icer"] == pytest.approx(b.icer)


# -- reports and reproducibility ------------------------------------------------------------


@pytest.mark.parametrize("lang,words", [
    ("es", ["1. Objetivo", "20. Limitaciones", "Lista de chequeo CHEERS 2022", "¿Cómo se calculó?", "no deben usarse",
            "Los costos se descontaron a 3.0% anual.", "Los efectos se descontaron a 3.0% anual.", "Husereau D"]),
    ("en", ["1. Objective", "20. Limitations", "CHEERS 2022 checklist", "How was this calculated?", "should not be directly used",
            "Costs were discounted at 3.0% annually.", "Effects were discounted at 3.0% annually.", "Stinnett AA"])])
def test_cea_report(cea, lang, words):
    from ttf.economics.report import build_cea_report

    df, cfg, core, linked = cea
    res = UN.run_cea(core, cfg, linked, lang)
    html = build_cea_report(res, lang)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    for w in words:
        assert w in text, w
    assert "—" not in text
    for bad in ("best treatment", "recommended treatment", "mejor tratamiento", "tratamiento recomendado"):
        assert bad not in text.lower()
    assert len(re.findall(r"<h3>\d+\. ", html)) == 20 - (0 if res.ceac is not None else 1)


def test_main_report_includes_cea_chapter(cea):
    from ttf.pipeline import run_analysis
    from ttf.reporting.report import build_report

    df, cfg, core, linked = cea
    c = cfg.copy()
    c.sensitivity.analyses = []
    res = run_analysis(df, c)
    html = build_report(res, "es", economics=UN.run_cea(res.core, c, linked, "es"))
    assert "Análisis de costo-efectividad (opcional)" in html and "13. ICER" in html


def test_configuration_round_trip_and_script(cea):
    from ttf.config import StudyConfig
    from ttf.export.live import step_code
    from ttf.export.scripts import python_script

    _, cfg, _, _ = cea
    back = StudyConfig.from_json(cfg.to_json())
    assert back.economics == cfg.economics
    compile(python_script(cfg), "<script>", "exec")
    assert "run_cea" in python_script(cfg) and "demo_nsclc_resources.csv" in python_script(cfg)
    code = step_code(cfg, "economics", "python")
    compile(code, "<panel>", "exec")
    assert "run_cea(core, cfg, costs)" in code
