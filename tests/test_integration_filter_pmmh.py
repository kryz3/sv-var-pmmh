"""Intégration A -> B : filtre particulaire de A dans le moteur PMMH de B (données simulées)."""
import numpy as np
import pytest

svjl = pytest.importorskip("svvar.model.svjl")

from svvar.inference import FilterLoglik, RandomWalk, paper_prior, pmmh, summary


def test_pmmh_runs_on_svjl_filter():
    y = svjl.simulate(svjl.PAPER_PARAMS, 200, rng=1)["y"]
    prior = paper_prior()
    loglik = FilterLoglik(y, N=100)
    res = pmmh(loglik, prior, svjl.PAPER_PARAMS.to_array(), 40,
               RandomWalk(0.02**2 * np.eye(prior.dim)), np.random.default_rng(2))
    assert res.theta.shape == (41, 9)
    assert np.all(np.isfinite(res.loglik))
    assert 0 < res.acc_rate <= 1
    assert list(summary(res).index) == list(svjl.PARAM_NAMES)


def test_filter_loglik_matches_svjl_loglik():
    y = svjl.simulate(svjl.PAPER_PARAMS, 100, rng=3)["y"]
    theta = svjl.PAPER_PARAMS.to_array()
    a = FilterLoglik(y, N=200)(theta, np.random.default_rng(7))
    b = svjl.loglik(theta, y, N=200, rng=np.random.default_rng(7))
    assert a == b
