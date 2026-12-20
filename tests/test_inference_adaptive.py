"""Unit tests for AdaptiveProposal (part C)."""
import numpy as np
import pytest

from svvar.inference.adaptive import AdaptiveProposal
from svvar.inference.pmmh import RandomWalk


D = 5


def make_rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_is_random_walk_subclass():
    assert issubclass(AdaptiveProposal, RandomWalk)


def test_sample_returns_correct_shape():
    prop = AdaptiveProposal(D)
    z = np.zeros(D)
    z_new = prop.sample(z, make_rng())
    assert z_new.shape == (D,)


def test_warmup_uses_isotropic_proposal():
    """During warmup (n < i0) the step variance should equal kappa1."""
    prop = AdaptiveProposal(D, i0=1000)
    z = np.zeros(D)
    rng = make_rng(42)
    # no update() calls -> always in warmup
    samples = np.array([prop.sample(z, rng) for _ in range(500)])
    var = samples.var(axis=0)
    np.testing.assert_allclose(var, prop.kappa1, rtol=0.3)


def test_update_increments_counter():
    prop = AdaptiveProposal(D)
    for i in range(10):
        prop.update(np.ones(D) * i)
    assert prop.n_updates == 10


def test_empirical_cov_converges():
    """After enough updates the empirical cov should approach I."""
    prop = AdaptiveProposal(D)
    rng = make_rng(0)
    for _ in range(5000):
        prop.update(rng.standard_normal(D))
    cov = prop.empirical_cov
    off_diag = cov - np.diag(np.diag(cov))
    assert np.abs(off_diag).max() < 0.15
    assert np.abs(np.diag(cov) - 1.0).max() < 0.15


def test_post_warmup_acceptance_rate_reasonable():
    """On an isotropic Gaussian target the acceptance rate should be > 10%."""
    d = D
    rng = make_rng(7)

    def log_pi(z):
        return -0.5 * float(z @ z)

    prop = AdaptiveProposal(d, i0=200)
    z = np.zeros(d)
    log_pz = log_pi(z)
    n_iter, n_accept = 3000, 0
    for _ in range(n_iter):
        z_prop = prop.sample(z, rng)
        log_pz_prop = log_pi(z_prop)
        if np.log(rng.random()) < log_pz_prop - log_pz:
            z, log_pz = z_prop, log_pz_prop
            n_accept += 1
        prop.update(z)

    assert n_accept / n_iter > 0.10, f"acceptance rate too low: {n_accept/n_iter:.3f}"


def test_cholesky_fallback():
    """sample() must not raise even right after warmup with minimal data."""
    prop = AdaptiveProposal(D, i0=1)
    rng = make_rng(0)
    prop.update(np.zeros(D))
    z_new = prop.sample(np.zeros(D), rng)
    assert z_new.shape == (D,)
