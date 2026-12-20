"""Intégration A -> D : filtre particulaire de A + VaR de D, sur données simulées avec les vrais paramètres."""

import numpy as np
import pandas as pd
import pytest

svjl = pytest.importorskip("svvar.model.svjl")

from svvar.risk import backtest, sv_var_from_filter


@pytest.fixture(scope="module")
def run():
    p = svjl.as_params(svjl.PAPER_PARAMS)
    y = pd.Series(svjl.simulate(p, 2000, rng=1)["y"])
    o = svjl.bootstrap_filter(y.to_numpy(), p, N=500, rng=11, store_predictive=True)
    return p, y, o


@pytest.mark.parametrize("tau", [0.05, 0.01])
def test_sv_var_calibrated_with_true_params(run, tau):
    p, y, o = run
    var = sv_var_from_filter(o, y.index, tau, lam=p.lam, sigma_J=p.sigma_J)
    res = backtest(y, var, tau)
    assert res["T"] == len(y)
    assert res["p_value"] > 0.01, res


def test_exceptions_match_filter_pit(run):
    # Recoupement indépendant : y_t < VaR_tau,t  <=>  PIT_t = P(Y_t <= y_t | passé) < tau
    p, y, o = run
    var = sv_var_from_filter(o, y.index, 0.05, lam=p.lam, sigma_J=p.sigma_J)
    np.testing.assert_array_equal(y.to_numpy() < var.to_numpy(), o.pit < 0.05)
