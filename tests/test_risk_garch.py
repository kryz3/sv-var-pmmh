"""Validation du pipeline GARCH sur données simulées (où l'on connaît le vrai modèle)."""

import numpy as np
import pandas as pd
import pytest

from svvar.risk import backtest, garch_var_insample, garch_var_rolling, hday_returns, static_hday_var


def simulate_garch(T, mu=0.03, omega=0.02, alpha=0.08, beta=0.9, seed=0):
    rng = np.random.default_rng(seed)
    y, s2 = np.empty(T), np.empty(T)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(T):
        if t > 0:
            s2[t] = omega + alpha * (y[t - 1] - mu) ** 2 + beta * s2[t - 1]
        y[t] = mu + np.sqrt(s2[t]) * rng.standard_normal()
    idx = pd.bdate_range("2000-01-03", periods=T)
    return pd.Series(y, index=idx), pd.Series(np.sqrt(s2), index=idx)


@pytest.fixture(scope="module")
def sim():
    return simulate_garch(4000, seed=1)


def test_insample_exception_rate(sim):
    y, _ = sim
    var = garch_var_insample(y, taus=(0.05, 0.01))
    for tau in (0.05, 0.01):
        res = backtest(y, var[tau], tau)
        assert res["p_value"] > 0.01, res
        assert abs(res["N/T"] - tau) < 0.5 * tau


def test_insample_tracks_true_volatility(sim):
    y, sigma = sim
    var = garch_var_insample(y, taus=(0.05,))
    sigma_hat = (var[0.05] - y.mean()) / -1.6449
    assert np.corrcoef(sigma_hat.iloc[100:], sigma.iloc[100:])[0, 1] > 0.95


def test_rolling_is_out_of_sample_and_calibrated(sim):
    y, _ = sim
    var = garch_var_rolling(y, taus=(0.05, 0.01), window=1000, refit_every=50)
    assert var.iloc[:1000].isna().all().all() and var.iloc[1000:].notna().all().all()
    for tau in (0.05, 0.01):
        res = backtest(y, var[tau], tau)
        assert res["T"] == 3000
        assert res["p_value"] > 0.01, res


def test_rolling_does_not_look_ahead(sim):
    # Modifier les rendements après la date t ne doit pas changer la VaR jusqu'à t.
    y, _ = sim
    y2 = y.copy()
    y2.iloc[1600:] *= 5
    v1 = garch_var_rolling(y.iloc[:2000], taus=(0.05,), window=1000, refit_every=100)
    v2 = garch_var_rolling(y2.iloc[:2000], taus=(0.05,), window=1000, refit_every=100)
    pd.testing.assert_series_equal(v1[0.05].iloc[:1601], v2[0.05].iloc[:1601])


def test_hday_returns_and_static_rule():
    y = pd.Series(np.arange(1.0, 13.0), index=pd.bdate_range("2020-01-01", periods=12))
    r10 = hday_returns(y, 10)
    assert len(r10) == 3 and r10.iloc[0] == sum(range(1, 11))
    assert static_hday_var(pd.Series([-2.0]), 10).iloc[0] == pytest.approx(-2 * np.sqrt(10))
