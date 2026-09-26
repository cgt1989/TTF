"""Kaplan-Meier, Cox and proportional hazards test against R survival 3.5-8 reference values."""

import numpy as np
import pytest

from ttf.outcome.cox import fit_cox
from ttf.outcome.ph import ph_test
from ttf.outcome.survival import kaplan_meier, rmst

R = {
    "efron": dict(coef=[0.4379568, -0.2075674], se_rob=[0.145192, 0.07006361], se_naive=[0.1022481, 0.05481105],
                  loglik=[-2108.727, -2093.172], zph_km=[0.0102905, 0.0780925, 0.08349921],
                  zph_id=[0.08445167, 1.296817, 1.540706], strat_coef=[0.4465911, -0.1986005],
                  strat_se=[0.1424936, 0.06959235], strat_zph=[0.05187535, 0.001744237, 0.05584468],
                  unw_km=[0.1030882, 0.007422475, 0.1064363], unw_rank=[0.08212236, 0.004788473, 0.08408471]),
    "breslow": dict(coef=[0.4116951, -0.1959622], se_rob=[0.1364738, 0.06583176], se_naive=[0.1022784, 0.05484654],
                    loglik=[-2131.176, -2117.383], zph_km=[0.005842875, 0.09121223, 0.09335856],
                    zph_id=[0.06284552, 1.051744, 1.242922], strat_coef=[0.4233789, -0.1866286],
                    strat_se=[0.1347356, 0.06536649], strat_zph=[0.03848603, 0.0002439051, 0.03963586],
                    unw_km=[0.07524916, 0.01474052, 0.08472532], unw_rank=[0.05886864, 0.01101157, 0.06590336]),
}


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_weighted_cox_matches_r(ref_data, ties):
    d = ref_data
    X = d[["x1", "x2"]].to_numpy()
    r = R[ties]
    f = fit_cox(d.time, d.ev, X, weights=d.w, ties=ties, names=["x1", "x2"])
    np.testing.assert_allclose(f.coef, r["coef"], rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.diag(f.var_robust)), r["se_rob"], rtol=1e-5)
    np.testing.assert_allclose(f.se_model, r["se_naive"], rtol=1e-5)
    np.testing.assert_allclose([f.loglik_null, f.loglik], r["loglik"], rtol=1e-6)
    np.testing.assert_allclose(ph_test(f, "km").table.chisq, r["zph_km"], rtol=1e-4)
    np.testing.assert_allclose(ph_test(f, "identity").table.chisq, r["zph_id"], rtol=1e-4)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_stratified_cox_matches_r(ref_data, ties):
    d = ref_data
    r = R[ties]
    f = fit_cox(d.time, d.ev, d[["x1", "x2"]].to_numpy(), weights=d.w, strata=d.st, ties=ties, names=["x1", "x2"])
    np.testing.assert_allclose(f.coef, r["strat_coef"], rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.diag(f.var_robust)), r["strat_se"], rtol=1e-5)
    np.testing.assert_allclose(ph_test(f, "km").table.chisq, r["strat_zph"], rtol=1e-4)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_unweighted_ph_transforms_match_r(ref_data, ties):
    d = ref_data
    r = R[ties]
    f = fit_cox(d.time, d.ev, d[["x1", "x2"]].to_numpy(), ties=ties, names=["x1", "x2"])
    np.testing.assert_allclose(ph_test(f, "km").table.chisq, r["unw_km"], rtol=1e-4)
    np.testing.assert_allclose(ph_test(f, "rank").table.chisq, r["unw_rank"], rtol=1e-4)


def test_kaplan_meier_matches_r(ref_data):
    s = ref_data[ref_data.x1 == 1]
    exp_w = dict(surv=[0.42352584, 0.21646361, 0.04779993], se=[0.05010771, 0.04252159, 0.02480479],
                 lower=[0.32454367, 0.13972130, 0.01428453], upper=[0.5189676, 0.3042409, 0.1134642])
    exp_u = dict(surv=[0.43061623, 0.22872740, 0.06222867], se=[0.04556212, 0.03996092, 0.02705796],
                 lower=[0.34038899, 0.15557107, 0.02295082], upper=[0.5175181, 0.3104798, 0.1296292])
    for w, exp in ((s.w, exp_w), (None, exp_u)):
        k = kaplan_meier(s.time, s.ev, w, conf_type="log-log")
        got = [k.at(t) for t in (5, 10, 20)]
        for key in exp:
            np.testing.assert_allclose([g[key] for g in got], exp[key], rtol=1e-5)
        assert (k.median, k.median_lower, k.median_upper) == (5.0, 4.0, 6.0)


def test_unweighted_km_variance_is_greenwood():
    t = np.array([1, 2, 2, 3, 4, 4, 5, 6, 7, 8], float)
    e = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1], float)
    k = kaplan_meier(t, e)
    n = k.n_risk
    d = k.n_event
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(np.where(n - d > 0, d / (n * (n - d)), 0))
    ok = np.isfinite(k.se_log)
    np.testing.assert_allclose(k.se_log[ok] ** 2, gw[ok], rtol=1e-12)


def test_rmst_unweighted_variance_equals_survrm2_formula(ref_data):
    s = ref_data[ref_data.x1 == 0]
    tau = 15.0
    r = rmst(s.time, s.ev, tau)
    k = kaplan_meier(s.time, s.ev)
    idx = k.time <= tau
    wk_t = np.sort(np.concatenate([k.time[idx], [tau]]))
    areas = np.diff(np.concatenate([[0], wk_t])) * np.concatenate([[1], k.surv[idx]])
    assert r.rmst == pytest.approx(areas.sum(), rel=1e-12)
    nr, ne = k.n_risk[idx], k.n_event[idx]
    wv = np.where(nr - ne == 0, 0, ne / (nr * (nr - ne)))
    var = np.sum(np.cumsum(areas[1:][::-1]) ** 2 * wv[::-1])
    assert r.se == pytest.approx(np.sqrt(var), rel=1e-10)


def test_integer_weights_equal_replication(ref_data):
    d = ref_data.copy()
    d["iw"] = (np.arange(len(d)) % 3) + 1
    rep = d.loc[d.index.repeat(d.iw)]
    a = kaplan_meier(d.time, d.ev, d.iw)
    b = kaplan_meier(rep.time, rep.ev)
    np.testing.assert_allclose(a.surv, b.surv)
    # With Breslow ties, frequency weights are equivalent to replication. (Efron's approximation treats
    # a weighted tied death differently from replicated deaths, as coxph in R does.)
    f1 = fit_cox(d.time, d.ev, d.x1, weights=d.iw, ties="breslow")
    f2 = fit_cox(rep.time, rep.ev, rep.x1, ties="breslow")
    np.testing.assert_allclose(f1.coef, f2.coef, rtol=1e-8)
    assert rmst(d.time, d.ev, 12, d.iw).rmst == pytest.approx(rmst(rep.time, rep.ev, 12).rmst)


def test_cox_matches_statsmodels_unweighted(ref_data):
    from statsmodels.duration.hazard_regression import PHReg

    d = ref_data
    for ties in ("breslow", "efron"):
        sm = PHReg(d.time, d[["x1", "x2"]].to_numpy(), status=d.ev, ties=ties).fit()
        f = fit_cox(d.time, d.ev, d[["x1", "x2"]].to_numpy(), ties=ties)
        np.testing.assert_allclose(f.coef, sm.params, rtol=1e-5)
        np.testing.assert_allclose(f.se_model, sm.bse, rtol=1e-4)
