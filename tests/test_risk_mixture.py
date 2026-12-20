import numpy as np
import pytest
from scipy import stats

from svvar.risk import mixture_cdf, mixture_quantile, sv_jump_predictive_components, sv_jump_var


@pytest.mark.parametrize("tau", [0.01, 0.05, 0.5, 0.95])
def test_single_component_is_normal_quantile(tau):
    q = mixture_quantile(tau, [1.0], [0.3], [1.7])
    assert q == pytest.approx(stats.norm.ppf(tau, loc=0.3, scale=1.7), abs=1e-9)


@pytest.mark.parametrize("tau", [0.001, 0.01, 0.05])
def test_cdf_at_quantile_equals_tau(tau):
    w, m, s = [0.99, 0.01], [0.05, 0.05], [1.0, np.sqrt(1 + 4.0)]
    q = mixture_quantile(tau, w, m, s)
    assert mixture_cdf(q, w, m, s) == pytest.approx(tau, abs=1e-9)


def test_quantile_matches_monte_carlo():
    rng = np.random.default_rng(0)
    w, m, s = np.array([0.6, 0.3, 0.1]), np.array([0.0, -1.0, 2.0]), np.array([1.0, 0.5, 3.0])
    n = 2_000_000
    comp = rng.choice(3, size=n, p=w)
    x = rng.normal(m[comp], s[comp])
    for tau in (0.01, 0.05):
        assert mixture_quantile(tau, w, m, s) == pytest.approx(np.quantile(x, tau), abs=0.02)


def test_unnormalised_weights_and_zero_weight_component():
    q1 = mixture_quantile(0.05, [2.0, 2.0, 0.0], [0.0, 1.0, 50.0], [1.0, 1.0, 1.0])
    q2 = mixture_quantile(0.05, [0.5, 0.5], [0.0, 1.0], [1.0, 1.0])
    assert q1 == pytest.approx(q2)


def test_sv_jump_without_jump_is_gaussian():
    # lambda = 0 et une seule particule : N(mu, e^h)
    q = sv_jump_var(0.01, h=[0.08], mu=[0.001], lam=0.0, sigma_J=2.0)
    assert q == pytest.approx(stats.norm.ppf(0.01, 0.001, np.exp(0.04)), abs=1e-9)


def test_sv_jump_components_and_tail():
    w, m, s = sv_jump_predictive_components(h=[0.0, 0.5], mu=[0.0, 0.1], lam=0.01, sigma_J=2.0)
    assert len(w) == 4 and w.sum() == pytest.approx(1.0)
    assert s[2] == pytest.approx(np.sqrt(1 + 4))
    # Les sauts épaississent la queue gauche
    q_jump = sv_jump_var(0.01, [0.0], [0.0], lam=0.05, sigma_J=2.0)
    q_none = sv_jump_var(0.01, [0.0], [0.0], lam=0.0, sigma_J=2.0)
    assert q_jump < q_none
