import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from svvar.risk import backtest, kupiec_test


@pytest.mark.parametrize("N,T,tau", [(10, 250, 0.01), (3, 250, 0.01), (130, 2115, 0.05), (7, 500, 0.05)])
def test_kupiec_matches_binomial_likelihood_ratio(N, T, tau):
    # Formulation indépendante : LR = -2 log[ Bin(N; T, tau) / Bin(N; T, N/T) ]
    expected = -2 * (stats.binom.logpmf(N, T, tau) - stats.binom.logpmf(N, T, N / T))
    res = kupiec_test(N, T, tau)
    assert res["LR"] == pytest.approx(expected, rel=1e-10)
    assert res["p_value"] == pytest.approx(stats.chi2.sf(expected, 1), rel=1e-8)


def test_kupiec_hand_value():
    # T=250, N=10, tau=0.01 : calcul à la main
    lr = -2 * (240 * math.log(0.99) + 10 * math.log(0.01)) + 2 * (240 * math.log(0.96) + 10 * math.log(0.04))
    assert kupiec_test(10, 250, 0.01)["LR"] == pytest.approx(lr)
    assert lr == pytest.approx(12.955, abs=1e-3)


def test_kupiec_exact_rate_gives_zero():
    res = kupiec_test(5, 100, 0.05)
    assert res["LR"] == pytest.approx(0.0, abs=1e-12)
    assert res["p_value"] == pytest.approx(1.0)


def test_kupiec_edge_cases():
    T, tau = 300, 0.01
    assert kupiec_test(0, T, tau)["LR"] == pytest.approx(-2 * T * math.log(1 - tau))
    assert kupiec_test(T, T, tau)["LR"] == pytest.approx(-2 * T * math.log(tau))
    with pytest.raises(ValueError):
        kupiec_test(5, 3, 0.05)


def test_backtest_aligns_and_counts():
    idx = pd.date_range("2020-01-01", periods=5)
    y = pd.Series([-3.0, 0.5, -1.0, -2.5, 1.0], index=idx)
    var = pd.Series([-2.0, -2.0, -2.0, -2.0, np.nan], index=idx)  # dernière date ignorée
    res = backtest(y, var, 0.05)
    assert res["T"] == 4 and res["N"] == 2


def test_christoffersen_independent_hits_not_rejected():
    rng = np.random.default_rng(0)
    from svvar.risk import christoffersen_test
    res = christoffersen_test(rng.random(5000) < 0.05, 0.05)
    assert res["p_ind"] > 0.01 and res["p_cc"] > 0.01


def test_christoffersen_detects_clusters():
    from svvar.risk import christoffersen_test
    h = np.zeros(2000, dtype=bool)
    for start in range(0, 2000, 200):
        h[start:start + 10] = True
    res = christoffersen_test(h, 0.05)
    assert kupiec_test(int(h.sum()), len(h), 0.05)["p_value"] > 0.05
    assert res["p_ind"] < 1e-6


def test_christoffersen_matches_hand_counts():
    from svvar.risk import christoffersen_test
    h = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    n00, n01, n10, n11 = 4, 2, 2, 1
    p01, p11, p = n01 / 6, n11 / 3, 3 / 9
    ll1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
    ll0 = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)
    assert christoffersen_test(h, 0.05)["LR_ind"] == pytest.approx(-2 * (ll0 - ll1))


def test_christoffersen_single_date_and_gaps():
    from svvar.risk import christoffersen_test
    assert np.isnan(christoffersen_test([True], 0.05)["LR_ind"])
    idx = pd.date_range("2020-01-01", periods=3)
    res = backtest(pd.Series([-3.0, 0.0, -3.0], index=idx), pd.Series([-2.0, np.nan, -2.0], index=idx), 0.05)
    assert res["T"] == 2 and res["N"] == 2 and res["n11"] == 0  # pas de transition 1 -> 1 à travers le trou
    one = backtest(pd.Series([-3.0], index=idx[:1]), pd.Series([-2.0], index=idx[:1]), 0.05)
    assert one["T"] == 1 and np.isnan(one["p_cc"])
