"""
Stochastic volatility model with leverage, jumps and latent AR(1) conditional mean
(Yang, Chatpatanasiri & Sattayatham, 2017, eq. 2.1-2.9).

Timing convention used throughout the code (t = 1..T):

    y_t     = mu_t + eps_t * exp(h_t / 2) + J_t * Delta_t
    h_{t+1} = theta + phi (h_t - theta) + sigma_eta (rho eps_t + sqrt(1 - rho^2) xi_t)
    mu_{t+1}= alpha + beta (mu_t - alpha) + sigma_zeta zeta_t

    eps_t, xi_t, zeta_t ~ iid N(0,1),  J_t ~ Bernoulli(lam),  Delta_t ~ N(0, sigma_J^2)
    h_1 ~ N(theta, sigma_eta^2 / (1 - phi^2)),  mu_1 ~ N(alpha, sigma_zeta^2 / (1 - beta^2))

Note: sigma_J is a *standard deviation* (the paper writes N(0, sigma_J) in (2.5) but
N(0, sigma_J^2) in (2.9); we follow (2.9)).

Parameter vector, in the order of the paper (Section 3):
    Theta = (lam, sigma_J, theta, phi, sigma_eta, rho, alpha, beta, sigma_zeta)
"""
from dataclasses import dataclass, astuple, fields
import numpy as np

PARAM_NAMES = ("lam", "sigma_J", "theta", "phi", "sigma_eta",
               "rho", "alpha", "beta", "sigma_zeta")

LOG2PI = np.log(2.0 * np.pi)


@dataclass(frozen=True)
class SVParams:
    lam: float = 0.01        # jump intensity
    sigma_J: float = 2.0     # jump size std
    theta: float = 0.08      # long-run mean of log-vol
    phi: float = 0.975       # persistence of log-vol
    sigma_eta: float = 0.2   # vol of log-vol
    rho: float = -0.3        # leverage correlation
    alpha: float = 0.001     # long-run mean of the conditional mean
    beta: float = 0.95       # persistence of the conditional mean
    sigma_zeta: float = 0.1  # vol of the conditional mean

    def to_array(self):
        return np.array(astuple(self), dtype=float)

    @classmethod
    def from_array(cls, x):
        x = np.asarray(x, dtype=float)
        return cls(*[float(v) for v in x])

    def is_valid(self):
        """Support of the parameters (prior support used by PMMH)."""
        return (0.0 <= self.lam < 1.0 and self.sigma_J > 0 and abs(self.phi) < 1
                and self.sigma_eta > 0 and abs(self.rho) < 1 and abs(self.beta) < 1
                and self.sigma_zeta > 0)


# Parameters of the simulation study of the paper (Section 4)
PAPER_PARAMS = SVParams()


def as_params(theta):
    """Accept an SVParams, a dict or an array (in PARAM_NAMES order)."""
    if isinstance(theta, SVParams):
        return theta
    if isinstance(theta, dict):
        return SVParams(**theta)
    return SVParams.from_array(theta)


def simulate(params, T, rng=None):
    """Simulate (y, h, mu, J) of length T from the model.

    Returns a dict with arrays y, h, mu, J (bool), eps, Delta.
    """
    p = as_params(params)
    rng = np.random.default_rng(rng)
    h = np.empty(T); mu = np.empty(T); y = np.empty(T)
    eps = rng.standard_normal(T)
    xi = rng.standard_normal(T)
    zeta = rng.standard_normal(T)
    J = rng.random(T) < p.lam
    Delta = p.sigma_J * rng.standard_normal(T)

    h[0] = p.theta + p.sigma_eta / np.sqrt(1 - p.phi**2) * rng.standard_normal()
    mu[0] = p.alpha + p.sigma_zeta / np.sqrt(1 - p.beta**2) * rng.standard_normal()
    sq = np.sqrt(1 - p.rho**2)
    for t in range(T):
        y[t] = mu[t] + eps[t] * np.exp(h[t] / 2) + J[t] * Delta[t]
        if t + 1 < T:
            h[t + 1] = p.theta + p.phi * (h[t] - p.theta) + p.sigma_eta * (p.rho * eps[t] + sq * xi[t])
            mu[t + 1] = p.alpha + p.beta * (mu[t] - p.alpha) + p.sigma_zeta * zeta[t]
    return dict(y=y, h=h, mu=mu, J=J, eps=eps, Delta=Delta)


# ---------------------------------------------------------------------------
# Building blocks shared by the filter (and usable by the VaR code)
# ---------------------------------------------------------------------------

def log_obs_density(y, h, mu, p):
    """log f(y_t | h_t, mu_t) = log[(1-lam) N(y; mu, e^h) + lam N(y; mu, e^h + sJ^2)]  (eq. 3.8).

    Vectorised in (h, mu). Returns (log density, posterior jump prob p_t of eq. 3.2).
    """
    r2 = (y - mu) ** 2
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        l0 = -0.5 * (LOG2PI + h + r2 * np.exp(-h))            # no jump
        if p.lam > 0:
            v1 = np.exp(h) + p.sigma_J ** 2
            l1 = -0.5 * (LOG2PI + np.log(v1) + r2 / v1)       # jump
            a0 = np.log1p(-p.lam) + l0
            a1 = np.log(p.lam) + l1
            logf = np.logaddexp(a0, a1)
            pjump = np.exp(a1 - logf)
            pjump = np.where(np.isfinite(pjump), pjump, 1.0)
        else:
            logf = l0
            pjump = np.zeros_like(l0)
    return logf, pjump


def obs_cdf(y, h, mu, p):
    """P(Y_t <= y | h_t, mu_t): CDF of the two-component Gaussian mixture."""
    from scipy.special import ndtr
    s0 = np.exp(h / 2)
    s1 = np.sqrt(np.exp(h) + p.sigma_J ** 2)
    return (1 - p.lam) * ndtr((y - mu) / s0) + p.lam * ndtr((y - mu) / s1)


def sample_eps_given_y(y, h, mu, pjump, p, rng):
    """Draw eps_t ~ f(eps_t | h_t, mu_t, y_t)   (mixture 3.7).

    J_t = 0 (prob 1 - p_t): eps_t = (y_t - mu_t) e^{-h_t/2}  (Dirac mass)
    J_t = 1 (prob p_t)    : eps_t ~ N(v, s^2), v = (y-mu) e^{h/2}/(e^h+sJ^2), s^2 = sJ^2/(e^h+sJ^2)
    Returns eps and the simulated jump indicators.
    """
    n = h.shape[0]
    jump = rng.random(n) < pjump
    with np.errstate(over="ignore", invalid="ignore"):
        eps0 = (y - mu) * np.exp(-h / 2)
        eh = np.exp(h)
        d = eh + p.sigma_J ** 2
        v = (y - mu) * np.exp(h / 2) / d
        s = np.sqrt(p.sigma_J ** 2 / d)
    eps1 = v + s * rng.standard_normal(n)
    return np.where(jump, eps1, eps0), jump


def propagate(h, mu, eps, p, rng):
    """Draw (h_{t+1}, mu_{t+1}) given (h_t, mu_t, eps_t)   (eq. 2.7 and 2.3)."""
    n = h.shape[0]
    hn = p.theta + p.phi * (h - p.theta) + p.sigma_eta * (
        p.rho * eps + np.sqrt(1 - p.rho ** 2) * rng.standard_normal(n))
    mun = p.alpha + p.beta * (mu - p.alpha) + p.sigma_zeta * rng.standard_normal(n)
    return hn, mun


def sample_initial(p, N, rng):
    h = p.theta + p.sigma_eta / np.sqrt(1 - p.phi ** 2) * rng.standard_normal(N)
    mu = p.alpha + p.sigma_zeta / np.sqrt(1 - p.beta ** 2) * rng.standard_normal(N)
    return h, mu
