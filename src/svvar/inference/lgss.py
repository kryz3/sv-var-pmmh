"""Linear Gaussian benchmark for the PMMH engine (person B).

    x_1 ~ N(0, sigma^2 / (1 - phi^2)),  x_t = phi x_{t-1} + sigma eta_t
    y_t = x_t + tau eps_t

The Kalman filter gives the exact log-likelihood, so PMMH run with a particle
filter (or with artificially noised Kalman log-likelihoods) can be checked
against an exact Metropolis-Hastings reference."""
import math

import numpy as np

from .priors import Param, ParamSpace, inv_gamma_on_sd, uniform

LGSS_TRUE = dict(phi=0.9, sigma=0.5, tau=0.8)


def lgss_space():
    return ParamSpace([
        Param("phi", "tanh", uniform(-1.0, 1.0)),
        Param("sigma", "log", inv_gamma_on_sd(2.5, 0.5)),
        Param("tau", "log", inv_gamma_on_sd(2.5, 0.5)),
    ])


def simulate(theta, T, rng):
    phi, sigma, tau = theta
    x = np.empty(T)
    x[0] = rng.normal(0.0, sigma / math.sqrt(1.0 - phi**2))
    for t in range(1, T):
        x[t] = phi * x[t - 1] + sigma * rng.standard_normal()
    return x, x + tau * rng.standard_normal(T)


def kalman_loglik(theta, y):
    phi, sigma, tau = (float(v) for v in theta)
    if not (abs(phi) < 1 and sigma > 0 and tau > 0):
        return -math.inf
    s2, t2 = sigma * sigma, tau * tau
    m, P = 0.0, s2 / (1.0 - phi * phi)
    ll = 0.0
    log2pi = math.log(2.0 * math.pi)
    for yt in y:
        S = P + t2
        e = yt - m
        ll -= 0.5 * (log2pi + math.log(S) + e * e / S)
        K = P / S
        m, P = m + K * e, P * (1.0 - K)
        m, P = phi * m, phi * phi * P + s2
    return ll


def systematic_resample(w, rng):
    n = len(w)
    u = (rng.uniform() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), u)
    return np.minimum(idx, n - 1)


def bootstrap_loglik(theta, y, N, rng):
    phi, sigma, tau = theta
    x = rng.normal(0.0, sigma / math.sqrt(1.0 - phi**2), N)
    ll = 0.0
    c = -0.5 * math.log(2.0 * math.pi * tau**2)
    for t, yt in enumerate(y):
        if t > 0:
            x = phi * x + sigma * rng.standard_normal(N)
        logw = c - 0.5 * ((yt - x) / tau) ** 2
        m = logw.max()
        w = np.exp(logw - m)
        sw = w.sum()
        ll += m + math.log(sw / N)
        x = x[systematic_resample(w / sw, rng)]
    return ll


def noisy_kalman_loglik(theta, y, s, rng):
    """Exact log-likelihood plus N(-s^2/2, s^2) noise: exp(.) is unbiased, the
    standard idealised model of a particle filter with Var(log L_hat) = s^2."""
    ll = kalman_loglik(theta, y)
    return ll + s * rng.standard_normal() - 0.5 * s * s
