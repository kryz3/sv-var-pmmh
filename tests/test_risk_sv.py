"""VaR bayésienne du modèle SV (mélange sur tirages a posteriori) : cohérence quantile / PIT."""

import numpy as np
import pandas as pd
import pytest

svjl = pytest.importorskip("svvar.model.svjl")

from svvar.risk.sv import sv_pit_posterior, sv_var_posterior


@pytest.fixture(scope="module")
def setup():
    truth = svjl.PAPER_PARAMS.to_array()
    y = pd.Series(svjl.simulate(svjl.as_params(truth), 400, rng=3)["y"])
    other = truth.copy()
    other[4] *= 1.5
    other[1] *= 0.5
    return y, np.vstack([truth, other])


def test_exceptions_match_mixture_pit(setup):
    y, thetas = setup
    var = sv_var_posterior(y, thetas, taus=(0.05, 0.2), N=200, rng=7)
    pit = sv_pit_posterior(y.to_numpy(), thetas, N=200, rng=7)
    yv = y.to_numpy()
    for tau in (0.05, 0.2):
        v = var[tau].to_numpy()
        far = np.abs(yv - v) > 1e-4  # nuages en float32 : on ignore les cas à la limite
        np.testing.assert_array_equal((yv < v)[far], (pit < tau)[far])
        assert far.mean() > 0.99


def test_var_bracket_and_tau_validation(setup):
    y, thetas = setup
    var = sv_var_posterior(y.iloc[:30], thetas, taus=(0.5, 0.9), N=100, rng=1)
    assert (var[0.9] > var[0.5]).all()
    with pytest.raises(ValueError):
        sv_var_posterior(y.iloc[:30], thetas, taus=(1.0,), N=100, rng=1)


def test_single_draw_matches_filter_var(setup):
    from svvar.risk import sv_var_from_filter
    y, thetas = setup
    p = svjl.as_params(thetas[0])
    o = svjl.bootstrap_filter(y.to_numpy(), p, N=200, rng=5, store_predictive=True)
    ref = sv_var_from_filter(o, y.index, 0.05, lam=p.lam, sigma_J=p.sigma_J)
    var = sv_var_posterior(y, thetas[:1], taus=(0.05,), N=200, start=10, rng=5)[0.05]
    assert var.iloc[:10].isna().all()
    np.testing.assert_allclose(var.iloc[10:], ref.iloc[10:], atol=1e-5)
