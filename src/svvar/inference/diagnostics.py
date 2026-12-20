"""Diagnostics MCMC - person B: IACT, ESS, summaries, variability across runs, traces."""
import numpy as np
import pandas as pd


def autocorr(x, max_lag=None):
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return np.ones(1 if max_lag is None else max_lag + 1)
    acf = acf / acf[0]
    return acf if max_lag is None else acf[: max_lag + 1]


def iact(x):
    """Integrated autocorrelation time, Geyer's initial monotone sequence estimator."""
    rho = autocorr(x)
    n_pairs = len(rho) // 2
    gamma = rho[: 2 * n_pairs : 2] + rho[1 : 2 * n_pairs : 2]
    stop = np.argmax(gamma <= 0) if np.any(gamma <= 0) else n_pairs
    gamma = np.minimum.accumulate(gamma[:stop])
    return max(1.0, -1.0 + 2.0 * gamma.sum())


def ess(chain):
    chain = np.atleast_2d(np.asarray(chain, dtype=float).T).T
    return np.array([len(chain) / iact(chain[:, j]) for j in range(chain.shape[1])])


def summary(result, burn=0, truth=None):
    x = result.samples(burn)
    names = result.space.names
    e = ess(x)
    df = pd.DataFrame({
        "mean": x.mean(0),
        "sd": x.std(0, ddof=1),
        "q05": np.quantile(x, 0.05, axis=0),
        "q50": np.quantile(x, 0.50, axis=0),
        "q95": np.quantile(x, 0.95, axis=0),
        "iact": len(x) / e,
        "ess": e,
        "ess_per_s": e * (len(x) / result.n_iter) / result.elapsed,
    }, index=list(names))
    if truth is not None:
        df.insert(0, "true", result.space.from_dict(truth) if isinstance(truth, dict) else truth)
    df.attrs["acc_rate"] = result.acc_rate
    return df


def across_runs(results, burn=0):
    """Variability of posterior means across independent runs: the Monte Carlo
    error that a single run cannot reveal."""
    names = results[0].space.names
    means = np.array([r.samples(burn).mean(0) for r in results])
    sds = np.array([r.samples(burn).std(0, ddof=1) for r in results])
    iacts = np.array([[iact(c) for c in r.samples(burn).T] for r in results])
    return pd.DataFrame({
        "mean_of_means": means.mean(0),
        "sd_of_means": means.std(0, ddof=1),
        "mean_post_sd": sds.mean(0),
        "median_iact": np.median(iacts, axis=0),
    }, index=list(names)).assign(
        acc_rate=np.mean([r.acc_rate for r in results]),
        sec_per_run=np.mean([r.elapsed for r in results]),
    )


def loglik_variance(loglik_fn, theta, n_rep, rng):
    """Draws of the log-likelihood estimator at a fixed theta, to choose the
    number of particles: aim for Var(log L_hat) around 1-2 near the mode."""
    draws = np.array([loglik_fn(theta, rng) for _ in range(n_rep)])
    return draws.var(ddof=1), draws


def plot_traces(result, burn=0, truth=None, axes=None):
    import matplotlib.pyplot as plt
    x = result.theta
    d = result.space.dim
    if axes is None:
        _, axes = plt.subplots(d, 1, figsize=(8, 1.6 * d), sharex=True, squeeze=False)
        axes = axes[:, 0]
    for j, (ax, name) in enumerate(zip(axes, result.space.names)):
        ax.plot(x[:, j], lw=0.6)
        ax.axvspan(0, burn, color="0.9", zorder=0)
        if truth is not None:
            ax.axhline(truth[name] if isinstance(truth, dict) else truth[j], color="k", ls="--", lw=1)
        ax.set_ylabel(name)
    axes[-1].set_xlabel("iteration")
    return axes
