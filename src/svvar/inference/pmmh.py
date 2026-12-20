"""Generic Metropolis-Hastings / PMMH engine (Algorithm 2) - person B.

    pmmh(loglik_fn, prior, theta0, n_iter, proposal, rng) -> PMMHResult

loglik_fn(theta, rng) -> float : estimate of log p(y | theta), theta on the natural scale,
                                 in PARAM_NAMES order; exp(.) must be unbiased.
prior    : ParamSpace (svvar.inference.priors), e.g. paper_prior().
proposal : object with sample(z, rng) -> z_new and update(z), both on the unconstrained
           scale. update is called after every iteration with the current state:
           nothing for RandomWalk (B), adaptation for the adaptive proposal (C).

The log-likelihood estimate of the current state is stored and never recomputed:
this is what makes the chain target the exact posterior (pseudo-marginal argument).
"""
import time
from dataclasses import dataclass, field

import numpy as np

from svvar.model.svjl import loglik as _pf_loglik


class RandomWalk:
    """Gaussian random walk on the unconstrained scale (non-adaptive)."""

    def __init__(self, cov):
        self.cov = np.atleast_2d(np.asarray(cov, dtype=float))
        self.chol = np.linalg.cholesky(self.cov)

    def sample(self, z, rng):
        return z + self.chol @ rng.standard_normal(z.size)

    def update(self, z):
        pass


class FilterLoglik:
    """log L_hat(theta) from person A's bootstrap filter, as loglik_fn(theta, rng)."""

    def __init__(self, y, N, **filter_kw):
        self.y, self.N, self.filter_kw = np.asarray(y, dtype=float), N, filter_kw

    def __call__(self, theta, rng):
        return _pf_loglik(theta, self.y, N=self.N, rng=rng, **self.filter_kw)


def scaled_cov(samples, scale=None):
    """2.38^2 / d * Cov(samples) (Roberts & Rosenthal 2001)."""
    samples = np.atleast_2d(samples)
    d = samples.shape[1]
    scale = 2.38**2 / d if scale is None else scale
    return scale * np.atleast_2d(np.cov(samples, rowvar=False)) + 1e-10 * np.eye(d)


@dataclass
class PMMHResult:
    prior: object
    z: np.ndarray
    loglik: np.ndarray
    log_prior: np.ndarray
    accepted: np.ndarray
    elapsed: float
    info: dict = field(default_factory=dict)

    @property
    def space(self):
        return self.prior

    @property
    def theta(self):
        return self.prior.to_natural(self.z)

    @property
    def acc_rate(self):
        return float(self.accepted[1:].mean())

    @property
    def n_iter(self):
        return len(self.z) - 1

    def samples(self, burn=0, natural=True):
        x = self.theta if natural else self.z
        return x[burn:]


def pmmh(loglik_fn, prior, theta0, n_iter, proposal, rng, verbose=0):
    z = prior.to_unconstrained(np.asarray(theta0, dtype=float))
    lp = prior.log_prior_z(z)
    if not np.isfinite(lp):
        raise ValueError("theta0 has zero prior density")
    ll = loglik_fn(prior.to_natural(z), rng)
    if not np.isfinite(ll):
        raise ValueError("log-likelihood estimate at theta0 is not finite")

    zs = np.empty((n_iter + 1, prior.dim))
    lls = np.empty(n_iter + 1)
    lps = np.empty(n_iter + 1)
    acc = np.zeros(n_iter + 1, dtype=bool)
    zs[0], lls[0], lps[0], acc[0] = z, ll, lp, True

    t0 = time.perf_counter()
    for n in range(1, n_iter + 1):
        z_new = proposal.sample(z, rng)
        lp_new = prior.log_prior_z(z_new)
        if np.isfinite(lp_new):
            ll_new = loglik_fn(prior.to_natural(z_new), rng)
            if np.log(rng.uniform()) < ll_new + lp_new - ll - lp:
                z, ll, lp = z_new, ll_new, lp_new
                acc[n] = True
        zs[n], lls[n], lps[n] = z, ll, lp
        proposal.update(z)
        if verbose and n % verbose == 0:
            print(f"iter {n:6d}  acc {acc[1:n + 1].mean():.3f}  loglik {ll:.2f}", flush=True)

    return PMMHResult(prior, zs, lls, lps, acc, time.perf_counter() - t0)


def tuned_pmmh(loglik_fn, prior, theta0, n_pilot, n_iter, rng, init_scale=0.1, verbose=0):
    """Non-adaptive two-stage scheme: pilot run with an isotropic random walk, then a
    fixed random walk with covariance 2.38^2/d * Cov(second half of the pilot)."""
    pilot = pmmh(loglik_fn, prior, theta0, n_pilot,
                 RandomWalk(init_scale**2 * np.eye(prior.dim)), rng, verbose)
    cov = scaled_cov(pilot.z[n_pilot // 2:])
    run = pmmh(loglik_fn, prior, pilot.theta[-1], n_iter, RandomWalk(cov), rng, verbose)
    run.info.update(pilot=pilot, cov=cov)
    return run
