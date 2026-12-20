"""
Bootstrap (SIR) particle filter for the SV model with leverage, jumps and latent mean.

Why is this a *bootstrap* filter even though eps_t is drawn "given y_t"?
-------------------------------------------------------------------------
With leverage, h_{t+1} depends on eps_t, and eps_t is (almost) a deterministic function of
(y_t, h_t, mu_t). The model is therefore a state-space model whose transition depends on the
past observation. The joint density factorises as

    p(y_t, h_{t+1}, mu_{t+1} | h_t, mu_t) = f(y_t | h_t, mu_t) * p(h_{t+1}, mu_{t+1} | h_t, mu_t, y_t)

where f(y_t | .) is the two-component mixture (3.8) and p(h_{t+1} | h_t, mu_t, y_t) is obtained by
drawing eps_t from (3.7) and then plugging it into (2.7). The bootstrap filter uses exactly this
"transition given y_t" as proposal and f(y_t | .) as weight, which is Algorithm 1 of the paper.

One step t (particles x_t^n = (h_t^n, mu_t^n) ~ p(x_t | y_{1:t-1}) with weights W_{t-1}^n):
    1. weight      : G_t^n = f(y_t | h_t^n, mu_t^n)      ;  log p(y_t|y_{1:t-1}) ~= log sum_n W_{t-1}^n G_t^n
    2. resample    : if ESS < ess_min * N (systematic resampling)
    3. propagate   : eps_t^n ~ f(eps | h_t^n, mu_t^n, y_t), then h_{t+1}^n, mu_{t+1}^n from (2.7), (2.3)

The log-likelihood estimate is unbiased on the natural scale (E[L_hat] = L), which is what PMMH needs.
"""
import numpy as np
from .model import (as_params, log_obs_density, obs_cdf, sample_eps_given_y,
                    propagate, sample_initial)


def systematic_resampling(W, rng):
    """Systematic resampling: returns N ancestor indices."""
    N = W.shape[0]
    u = (rng.random() + np.arange(N)) / N
    cs = np.cumsum(W)
    cs[-1] = 1.0
    return np.searchsorted(cs, u)


def multinomial_resampling(W, rng):
    N = W.shape[0]
    return rng.choice(N, size=N, p=W)


RESAMPLERS = {"systematic": systematic_resampling, "multinomial": multinomial_resampling}


class FilterOutput(dict):
    """dict with attribute access."""
    __getattr__ = dict.__getitem__


def bootstrap_filter(y, params, N=1000, rng=None, ess_min=0.5, resampling="systematic",
                     store=True, store_predictive=False, quantiles=(0.05, 0.95)):
    """Run the bootstrap filter.

    Parameters
    ----------
    y : array (T,) observed log-returns
    params : SVParams | dict | array (PARAM_NAMES order)
    N : number of particles
    rng : seed or np.random.Generator
    ess_min : resample when ESS < ess_min * N  (ess_min=1 -> resample at every step, as in the paper)
    store : keep filtering summaries (means, quantiles of h_t and mu_t | y_{1:t}, jump probs, PIT, ESS)
    store_predictive : keep the predictive particle cloud (h_{t+1}^n, mu_{t+1}^n, W_t^n) for t = 0..T
                       -> needed for one-step-ahead VaR (person D). Arrays of shape (T+1, N).

    Returns
    -------
    FilterOutput with keys
        loglik            : float, log L_hat(theta)
        loglik_incr       : (T,) log p_hat(y_t | y_{1:t-1})
        h_mean, h_q       : (T,), (T, len(quantiles)) filtering mean / quantiles of h_t | y_{1:t}
        mu_mean, mu_q     : idem for mu_t
        vol_mean          : (T,) E[exp(h_t/2) | y_{1:t}]
        h_pred_mean       : (T,) E[h_t | y_{1:t-1}]
        jump_prob         : (T,) P(J_t = 1 | y_{1:t})
        pit               : (T,) P(Y_t <= y_t | y_{1:t-1})   (uniform iid under the true model)
        ess               : (T,) ESS after reweighting
        n_resampling      : number of resampling steps
        pred_h, pred_mu, pred_W : (T+1, N) predictive cloud (if store_predictive);
                                  row t is p(x_{t+1} | y_{1:t}) in 0-based indexing:
                                  row 0 = prior of x_1, row t = cloud used to predict y_{t+1}
    """
    p = as_params(params)
    rng = np.random.default_rng(rng)
    y = np.asarray(y, dtype=float)
    T = y.shape[0]
    resample = RESAMPLERS[resampling]
    if not p.is_valid():
        return FilterOutput(loglik=-np.inf)

    h, mu = sample_initial(p, N, rng)
    logW = np.full(N, -np.log(N))          # normalised log-weights W_{t-1}
    incr = np.empty(T)
    out = FilterOutput()
    if store:
        nq = len(quantiles)
        h_mean = np.empty(T); mu_mean = np.empty(T); vol_mean = np.empty(T)
        h_pred_mean = np.empty(T); jump_prob = np.empty(T); pit = np.empty(T); ess_arr = np.empty(T)
        h_q = np.empty((T, nq)); mu_q = np.empty((T, nq))
    if store_predictive:
        pred_h = np.empty((T + 1, N)); pred_mu = np.empty((T + 1, N)); pred_W = np.empty((T + 1, N))
    n_resampling = 0

    for t in range(T):
        Wprev = np.exp(logW)
        if store_predictive:
            pred_h[t] = h; pred_mu[t] = mu; pred_W[t] = Wprev
        if store:
            h_pred_mean[t] = Wprev @ h
            pit[t] = Wprev @ obs_cdf(y[t], h, mu, p)

        # 1. reweight
        logG, pjump = log_obs_density(y[t], h, mu, p)
        a = logW + logG
        m = np.max(a)
        if not np.isfinite(m):
            out.update(loglik=-np.inf, loglik_incr=incr)
            return out
        sa = np.exp(a - m)
        S = sa.sum()
        incr[t] = m + np.log(S)
        W = sa / S
        # log-weights computed directly in log-space: a particle with G_t^n = 0 gets logW = -inf
        # without going through np.log(0) (which raised "divide by zero encountered in log")
        logW = a - m - np.log(S)
        ess = 1.0 / np.sum(W ** 2)

        if store:
            ess_arr[t] = ess
            h_mean[t] = W @ h
            mu_mean[t] = W @ mu
            vol_mean[t] = W @ np.exp(h / 2)
            jump_prob[t] = W @ pjump
            h_q[t] = weighted_quantiles(h, W, quantiles)
            mu_q[t] = weighted_quantiles(mu, W, quantiles)

        # 2. resample (if needed)
        if ess < ess_min * N:
            idx = resample(W, rng)
            h, mu, pjump = h[idx], mu[idx], pjump[idx]
            logW = np.full(N, -np.log(N))
            n_resampling += 1

        # 3. propagate with the y_t-dependent transition (leverage + jump)
        eps, _ = sample_eps_given_y(y[t], h, mu, pjump, p, rng)
        h, mu = propagate(h, mu, eps, p, rng)

    if store_predictive:
        pred_h[T] = h; pred_mu[T] = mu; pred_W[T] = np.exp(logW)
        out.update(pred_h=pred_h, pred_mu=pred_mu, pred_W=pred_W)
    out.update(loglik=float(incr.sum()), loglik_incr=incr, n_resampling=n_resampling)
    if store:
        out.update(h_mean=h_mean, h_q=h_q, mu_mean=mu_mean, mu_q=mu_q, vol_mean=vol_mean,
                   h_pred_mean=h_pred_mean, jump_prob=jump_prob, pit=pit, ess=ess_arr)
    return out


def loglik(params, y, N=1000, rng=None, **kw):
    """Fast entry point for PMMH (person B): returns log L_hat(theta) only."""
    return bootstrap_filter(y, params, N=N, rng=rng, store=False, **kw)["loglik"]


def weighted_quantiles(x, W, qs):
    order = np.argsort(x)
    cw = np.cumsum(W[order])
    idx = np.searchsorted(cw, np.asarray(qs) * cw[-1])
    idx = np.minimum(idx, x.shape[0] - 1)
    return x[order][idx]
