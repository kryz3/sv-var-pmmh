"""Priors of the paper (Section 4) and reparametrisation to R^d - person B.

The chain moves on z in R^d; theta = g(z) componentwise:
    log   for standard deviations (sigma_J, sigma_eta, sigma_zeta),
    logit for parameters in (0, 1) (lam, phi, beta),
    tanh  for rho in (-1, 1),
    identity for theta and alpha.
The log-density on the z scale includes log |g'(z)| (Jacobian).

Paper priors: theta ~ N(0, 10), phi ~ Beta(25, 2), sigma_eta^2 ~ IG(2.5, 0.1), rho ~ U(-1, 1),
alpha ~ N(0, 4), beta ~ Beta(25, 2), sigma_zeta^2 ~ IG(2.5, 0.1), lam ~ Beta(2, 40),
sigma_J^2 ~ IG(2.5, 0.05). N(m, v) is read as a variance. IG(a, b) has density
proportional to x^(-a-1) exp(-b/x); its mean b/(a-1) is 0.033 for sigma_J^2, far from the
simulation value sigma_J^2 = 4: use `paper_prior(sigma_J_prior=...)` to test another choice.
"""
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats
from scipy.special import expit, logit

from svvar.model.svjl import PARAM_NAMES

TRANSFORMS = ("id", "log", "logit", "tanh")


def to_natural(kind, z):
    if kind == "id":
        return z
    if kind == "log":
        return np.exp(z)
    if kind == "logit":
        return expit(z)
    if kind == "tanh":
        return np.tanh(z)
    raise ValueError(kind)


def to_unconstrained(kind, x):
    if kind == "id":
        return x
    if kind == "log":
        return np.log(x)
    if kind == "logit":
        return logit(x)
    if kind == "tanh":
        return np.arctanh(x)
    raise ValueError(kind)


def log_jacobian(kind, z):
    """log |dx/dz| for x = to_natural(kind, z)."""
    if kind == "id":
        return 0.0 * z
    if kind == "log":
        return z
    if kind == "logit":
        return -np.logaddexp(0.0, -z) - np.logaddexp(0.0, z)
    if kind == "tanh":
        return np.log(4.0) - 2.0 * np.logaddexp(z, -z)
    raise ValueError(kind)


class _Prior:
    def __init__(self, dist, *args):
        self.dist, self.args = dist, args

    def __call__(self, x):
        return self.dist.logpdf(x)

    def __repr__(self):
        return f"{type(self).__name__}{self.args}"


class normal(_Prior):
    """N(mean, var), parametrised by the variance as in the paper."""

    def __init__(self, mean, var):
        super().__init__(stats.norm(mean, np.sqrt(var)), mean, var)


class beta(_Prior):
    def __init__(self, a, b):
        super().__init__(stats.beta(a, b), a, b)


class uniform(_Prior):
    def __init__(self, lo, hi):
        super().__init__(stats.uniform(lo, hi - lo), lo, hi)


class inv_gamma_on_sd(_Prior):
    """Prior on a standard deviation s such that s^2 ~ IG(shape, scale)."""

    def __init__(self, shape, scale):
        super().__init__(stats.invgamma(shape, scale=scale), shape, scale)

    def __call__(self, s):
        if s <= 0:
            return -np.inf
        return self.dist.logpdf(s * s) + np.log(2.0 * s)


@dataclass(frozen=True)
class Param:
    name: str
    transform: str
    log_prior: Callable[[float], float]

    def __post_init__(self):
        if self.transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {self.transform!r}")


class ParamSpace:
    """Ordered parameter vector: priors on the natural scale + bijection to R^d."""

    def __init__(self, params: Sequence[Param]):
        self.params = tuple(params)
        self.names = tuple(p.name for p in self.params)
        self.dim = len(self.params)

    def to_natural(self, z):
        z = np.asarray(z, dtype=float)
        return np.array([to_natural(p.transform, z[..., i]) for i, p in enumerate(self.params)]).T

    def to_unconstrained(self, theta):
        theta = np.asarray(theta, dtype=float)
        return np.array([to_unconstrained(p.transform, theta[..., i]) for i, p in enumerate(self.params)]).T

    def log_prior(self, theta):
        lp = 0.0
        for p, x in zip(self.params, theta):
            lp += p.log_prior(x)
            if not np.isfinite(lp):
                return -np.inf
        return float(lp)

    def log_prior_z(self, z):
        lj = sum(log_jacobian(p.transform, zi) for p, zi in zip(self.params, z))
        return self.log_prior(self.to_natural(z)) + float(lj)

    def as_dict(self, theta):
        return dict(zip(self.names, np.asarray(theta, dtype=float)))

    def from_dict(self, d):
        return np.array([d[n] for n in self.names], dtype=float)


def paper_prior(sigma_J_prior=(2.5, 0.05)):
    """Prior of Section 4, in PARAM_NAMES order (lam, sigma_J, theta, phi, sigma_eta,
    rho, alpha, beta, sigma_zeta)."""
    space = ParamSpace([
        Param("lam", "logit", beta(2.0, 40.0)),
        Param("sigma_J", "log", inv_gamma_on_sd(*sigma_J_prior)),
        Param("theta", "id", normal(0.0, 10.0)),
        Param("phi", "logit", beta(25.0, 2.0)),
        Param("sigma_eta", "log", inv_gamma_on_sd(2.5, 0.1)),
        Param("rho", "tanh", uniform(-1.0, 1.0)),
        Param("alpha", "id", normal(0.0, 4.0)),
        Param("beta", "logit", beta(25.0, 2.0)),
        Param("sigma_zeta", "log", inv_gamma_on_sd(2.5, 0.1)),
    ])
    assert space.names == PARAM_NAMES
    return space
