"""Parametric survival models for extrapolation beyond the observed follow-up.

Six standard distributions are fitted by (weighted) maximum likelihood to the survival data of each arm of the
emulated trial. The weights of the primary analysis make the fitted curves refer to the same target population as
the clinical analysis; with weights, the log-likelihood is a pseudo-likelihood, AIC and BIC are descriptive and the
variance of the parameters is the robust (sandwich) variance. TTF never selects the model: the user compares the
fits (AIC, BIC and the observed versus fitted curves) and chooses one, following Latimer (2013).

Parameterisations (log T = mu + sigma W for the accelerated failure time families, as in R ``survreg``):

* exponential   theta = (log lambda)                    S(t) = exp(-lambda t)
* weibull       theta = (mu, log sigma)                 S(t) = exp(-exp(z)),        z = (log t - mu) / sigma
* gompertz      theta = (a, log b)                      h(t) = b exp(a t)
* lognormal     theta = (mu, log sigma)                 S(t) = 1 - Phi(z)
* loglogistic   theta = (mu, log sigma)                 S(t) = 1 / (1 + exp(z))
* gengamma      theta = (mu, log sigma, Q)              generalized gamma of Prentice (Cox et al., 2007)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import optimize, special, stats

from ttf.economics.config import SURVIVAL_MODELS

N_PARAMS = {"exponential": 1, "weibull": 2, "gompertz": 2, "lognormal": 2, "loglogistic": 2, "gengamma": 3}
MODEL_LABELS = {
    "exponential": ("Exponential", "Exponencial"), "weibull": ("Weibull", "Weibull"), "gompertz": ("Gompertz", "Gompertz"),
    "lognormal": ("Log-normal", "Log-normal"), "loglogistic": ("Log-logistic", "Log-logística"),
    "gengamma": ("Generalized gamma", "Gamma generalizada"),
}
_T_MIN = 1e-4
_Q_ZERO = 1e-5


def _logS_logf(model: str, t: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log S(t) and log f(t); ``th`` has the parameters along the last axis and broadcasts with ``t``."""
    lt = np.log(t)
    if model == "exponential":
        lam = np.exp(th[..., 0])
        logS = -lam * t
        return logS, np.log(lam) + logS
    if model == "gompertz":
        a, b = th[..., 0], np.exp(th[..., 1])
        small = np.abs(a) < 1e-9
        a_safe = np.where(small, 1.0, a)
        H = np.where(small, b * t, b / a_safe * np.expm1(a_safe * t))
        return -H, np.log(b) + a * t - H
    mu, sig = th[..., 0], np.exp(th[..., 1])
    z = (lt - mu) / sig
    if model == "weibull":
        ez = np.exp(np.clip(z, -700, 700))
        return -ez, z - ez - np.log(sig) - lt
    if model == "lognormal":
        return stats.norm.logsf(z), stats.norm.logpdf(z) - np.log(sig) - lt
    if model == "loglogistic":
        l1p = np.logaddexp(0.0, z)
        return -l1p, z - 2.0 * l1p - np.log(sig) - lt
    if model == "gengamma":
        q = th[..., 2]
        zero = np.abs(q) < _Q_ZERO
        qs = np.where(zero, _Q_ZERO, q)
        g = qs ** -2
        u = g * np.exp(np.clip(qs * z, -700, 700))
        logf = (np.log(np.abs(qs)) + g * np.log(g) - special.gammaln(g) + g * (qs * z) - u - np.log(sig) - lt)
        upper = special.gammaincc(g, u)
        lower = special.gammainc(g, u)
        S = np.where(qs > 0, upper, lower)
        logS = np.log(np.clip(S, 1e-300, None))
        ln_logS, ln_logf = stats.norm.logsf(z), stats.norm.logpdf(z) - np.log(sig) - lt
        return np.where(zero, ln_logS, logS), np.where(zero, ln_logf, logf)
    raise ValueError(f"unknown survival model: {model}")


def survival(model: str, t, theta) -> np.ndarray:
    """S(t) for one parameter vector (shape (k,)) or many (shape (n, k), giving an (n, len(t)) array)."""
    t = np.maximum(np.asarray(t, float), 0.0)
    th = np.asarray(theta, float)
    if th.ndim == 2:
        th = th[:, None, :]
    pos = np.maximum(t, 1e-12)
    logS, _ = _logS_logf(model, pos, th)
    return np.where(t > 0, np.exp(logS), 1.0)


def _start(model: str, t: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    rate = max(np.sum(w * d), 1e-3) / max(np.sum(w * t), 1e-9)
    mu = float(np.log(1.0 / rate))
    return {"exponential": [np.log(rate)], "weibull": [mu, 0.0], "gompertz": [0.0, np.log(rate)],
            "lognormal": [mu - 0.3, 0.2], "loglogistic": [mu - 0.3, -0.3], "gengamma": [mu, 0.0, 1.0]}[model]


@dataclass
class ParametricFit:
    model: str
    theta: np.ndarray
    vcov: np.ndarray
    loglik: float
    n: int
    events: float
    converged: bool
    message: str = ""
    weighted: bool = False

    @property
    def k(self) -> int:
        return N_PARAMS[self.model]

    @property
    def aic(self) -> float:
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * np.log(max(self.n, 1)) - 2 * self.loglik

    def survival(self, t) -> np.ndarray:
        return survival(self.model, t, self.theta)

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Parameter vectors from the asymptotic normal distribution (probabilistic analysis)."""
        cov = self.vcov if np.all(np.isfinite(self.vcov)) else np.zeros_like(self.vcov)
        return rng.multivariate_normal(self.theta, cov, size=n, method="eigh")

    def to_dict(self) -> dict:
        return {"model": self.model, "theta": self.theta.tolist(), "loglik": self.loglik, "aic": self.aic, "bic": self.bic,
                "n": self.n, "events": self.events, "converged": self.converged}


def _per_subject_loglik(model: str, th: np.ndarray, t: np.ndarray, d: np.ndarray) -> np.ndarray:
    logS, logf = _logS_logf(model, t, th)
    return np.where(d > 0, logf, logS)


def fit(model: str, time, event, weights=None) -> ParametricFit:
    """Weighted maximum likelihood fit with robust (sandwich) variance of the parameters."""
    if model not in SURVIVAL_MODELS:
        raise ValueError(model)
    t = np.maximum(np.asarray(time, float), _T_MIN)
    d = np.asarray(event, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)
    keep = w > 0
    t, d, w = t[keep], d[keep], w[keep]

    def nll(th):
        v = -np.sum(w * _per_subject_loglik(model, th, t, d))
        return v if np.isfinite(v) else 1e300

    starts = [np.asarray(_start(model, t, d, w), float)]
    if model == "gengamma":
        wb = fit("weibull", t, d, w)
        ln = fit("lognormal", t, d, w)
        starts = [np.r_[wb.theta, 1.0], np.r_[ln.theta, 0.01], np.r_[ln.theta, -0.5], starts[0]]
    best = None
    for x0 in starts:
        r = optimize.minimize(nll, x0, method="BFGS", options={"gtol": 1e-7, "maxiter": 2000})
        if not r.success:
            r2 = optimize.minimize(nll, r.x, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 20000})
            r = r2 if r2.fun <= r.fun else r
        if best is None or r.fun < best.fun:
            best = r
    th = np.asarray(best.x, float)
    k = th.size
    # numerical Hessian of the weighted negative log-likelihood and per-subject scores (sandwich variance)
    eps = 1e-4 * np.maximum(1.0, np.abs(th))
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * eps[i], np.eye(k)[j] * eps[j]
            H[i, j] = H[j, i] = (nll(th + e_i + e_j) - nll(th + e_i - e_j) - nll(th - e_i + e_j) + nll(th - e_i - e_j)) / (4 * eps[i] * eps[j])
    U = np.zeros((t.size, k))
    for i in range(k):
        e = np.eye(k)[i] * eps[i]
        U[:, i] = w * (_per_subject_loglik(model, th + e, t, d) - _per_subject_loglik(model, th - e, t, d)) / (2 * eps[i])
    try:
        Hinv = np.linalg.inv(H)
        V = Hinv @ (U.T @ U) @ Hinv
    except np.linalg.LinAlgError:
        V = np.full((k, k), np.nan)
    weighted = not np.allclose(w, 1.0)
    return ParametricFit(model, th, V, float(-best.fun), int(t.size), float(np.sum(w * d)), bool(best.success or np.isfinite(best.fun)),
                         str(best.message), weighted)


def fit_all(time, event, weights=None, models=SURVIVAL_MODELS) -> dict[str, ParametricFit]:
    out = {}
    for m in models:
        try:
            out[m] = fit(m, time, event, weights)
        except Exception:  # a failed fit is reported as missing, never replaced silently
            continue
    return out


def restricted_mean(model: str, theta, horizon: float, rate_per_unit: float = 0.0, n_grid: int = 801,
                    start: float = 0.0) -> np.ndarray:
    """Discounted area under S(t) from ``start`` to ``horizon`` (Simpson rule).

    ``rate_per_unit`` is the continuous discount rate per time unit (log(1 + r) / units per year)."""
    grid = np.linspace(start, horizon, n_grid)
    s = survival(model, grid, theta)
    disc = np.exp(-rate_per_unit * grid)
    from scipy.integrate import simpson

    return simpson(s * disc, x=grid, axis=-1)


@dataclass
class FitTable:
    fits: dict = field(default_factory=dict)

    def frame(self, lang: str = "en"):
        import pandas as pd

        rows = []
        for m, f in self.fits.items():
            rows.append({"model": MODEL_LABELS[m][1 if lang == "es" else 0], "k": f.k, "loglik": f.loglik, "AIC": f.aic,
                         "BIC": f.bic})
        return pd.DataFrame(rows)


def best_by(fits: dict, criterion: str = "aic") -> Optional[str]:
    """Model with the lowest criterion; shown for information only, never applied automatically."""
    if not fits:
        return None
    return min(fits, key=lambda m: getattr(fits[m], criterion))
