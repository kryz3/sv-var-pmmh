import numpy as np
import pytest
from scipy import stats

from svvar.inference import Param, ParamSpace, RandomWalk, pmmh, iact
from svvar.inference.priors import inv_gamma_on_sd
from svvar.inference.lgss import LGSS_TRUE, simulate, kalman_loglik, bootstrap_loglik


def test_kalman_matches_dense_gaussian():
    rng = np.random.default_rng(0)
    phi, sigma, tau = LGSS_TRUE.values()
    _, y = simulate((phi, sigma, tau), 40, rng)
    lags = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    cov = sigma**2 / (1 - phi**2) * phi**lags + tau**2 * np.eye(40)
    exact = stats.multivariate_normal(np.zeros(40), cov).logpdf(y)
    assert kalman_loglik((phi, sigma, tau), y) == pytest.approx(exact, abs=1e-8)


def test_lgss_bootstrap_filter_is_close_to_kalman():
    rng = np.random.default_rng(1)
    theta = tuple(LGSS_TRUE.values())
    _, y = simulate(theta, 100, rng)
    draws = [bootstrap_loglik(theta, y, 2000, rng) for _ in range(20)]
    assert np.mean(draws) == pytest.approx(kalman_loglik(theta, y), abs=0.1)


def _conjugate_problem(rng, n=50, a=3.0, b=2.0):
    """y_i ~ N(0, s^2), s^2 ~ IG(a, b): s^2 | y ~ IG(a + n/2, b + sum y^2 / 2).
    MCMC on log s exercises the Jacobian of the transform."""
    y = rng.normal(0.0, 1.5, n)
    space = ParamSpace([Param("s", "log", inv_gamma_on_sd(a, b))])
    post = stats.invgamma(a + n / 2, scale=b + 0.5 * np.sum(y**2))
    sum_y2 = np.sum(y**2)

    def loglik(theta):
        s = theta[0]
        return -n * np.log(s) - 0.5 * sum_y2 / s**2 - 0.5 * n * np.log(2 * np.pi)

    return space, loglik, post


@pytest.mark.parametrize("noise_sd", [0.0, 1.0])
def test_pseudo_marginal_targets_exact_posterior(noise_sd):
    rng = np.random.default_rng(2)
    space, loglik, post = _conjugate_problem(rng)

    def loglik_hat(theta, rng):
        return loglik(theta) + noise_sd * rng.standard_normal() - 0.5 * noise_sd**2

    res = pmmh(loglik_hat, space, [1.0], 40_000, RandomWalk([[0.15**2]]), rng)
    s2 = res.samples(2_000)[:, 0] ** 2
    mc_se = s2.std() * np.sqrt(iact(s2) / len(s2))
    assert abs(s2.mean() - post.mean()) < 4 * mc_se
    assert s2.std() == pytest.approx(post.std(), rel=0.1)


def test_current_loglik_is_never_recomputed():
    calls = []
    space = ParamSpace([Param("s", "log", inv_gamma_on_sd(3.0, 2.0))])

    def loglik_hat(theta, rng):
        calls.append(theta[0])
        return 0.0

    pmmh(loglik_hat, space, [1.0], 50, RandomWalk([[0.1]]), np.random.default_rng(3))
    assert len(calls) == 51


class _CountingWalk(RandomWalk):
    def __init__(self, cov):
        super().__init__(cov)
        self.seen = []

    def update(self, z):
        self.seen.append(z.copy())


def test_proposal_update_receives_current_state():
    space = ParamSpace([Param("s", "log", inv_gamma_on_sd(3.0, 2.0))])
    prop = _CountingWalk([[0.1]])
    res = pmmh(lambda th, rng: 0.0, space, [1.0], 30, prop, np.random.default_rng(4))
    assert np.allclose(np.array(prop.seen), res.z[1:])
