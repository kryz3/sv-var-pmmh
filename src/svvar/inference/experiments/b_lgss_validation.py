"""Validation of the PMMH engine on a linear Gaussian model (person B).

1. Exact MH reference (Kalman likelihood).
2. Synthetic noise sweep: Kalman log-likelihood + N(-s^2/2, s^2), s in a grid.
3. Var(log L_hat) of the bootstrap filter as a function of N.
4. PMMH with a real bootstrap filter, 10 runs per N, compared with the reference.
5. Counter-example: re-estimating the current log-likelihood at each iteration.

Usage: python src/svvar/inference/experiments/b_lgss_validation.py  (-> results/b_lgss.pkl)"""
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from svvar.inference import RandomWalk, pmmh, tuned_pmmh, loglik_variance
from svvar.inference.lgss import (LGSS_TRUE, lgss_space, simulate, kalman_loglik,
                         bootstrap_loglik, noisy_kalman_loglik)

T = 300
THETA0 = np.array([0.5, 1.0, 0.3])
N_RUNS = 10
S_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
N_GRID_VAR = [25, 50, 100, 200, 400, 800, 1600]
N_GRID_PMMH = [50, 200, 400]
ITER_NOISE = 10_000
ITER_PF = 4_000
ITER_REF = 50_000


class Exact:
    def __init__(self, y):
        self.y = y

    def __call__(self, theta, rng):
        return kalman_loglik(theta, self.y)


class Noisy:
    def __init__(self, y, s):
        self.y, self.s = y, s

    def __call__(self, theta, rng):
        return noisy_kalman_loglik(theta, self.y, self.s, rng)


class PF:
    def __init__(self, y, N):
        self.y, self.N = y, N

    def __call__(self, theta, rng):
        return bootstrap_loglik(theta, self.y, self.N, rng)


def mcwm(loglik_fn, space, theta0, n_iter, proposal, rng):
    """WRONG on purpose: re-estimates log L at the current state at every
    iteration (Monte Carlo within Metropolis). Not exact; kept as a foil."""
    z = space.to_unconstrained(theta0)
    lp = space.log_prior_z(z)
    out = np.empty((n_iter + 1, space.dim))
    out[0] = z
    for n in range(1, n_iter + 1):
        z_new = proposal.sample(z, rng)
        lp_new = space.log_prior_z(z_new)
        if np.isfinite(lp_new):
            ll = loglik_fn(space.to_natural(z), rng)
            ll_new = loglik_fn(space.to_natural(z_new), rng)
            if np.log(rng.uniform()) < ll_new + lp_new - ll - lp:
                z, lp = z_new, lp_new
        out[n] = z
    return space.to_natural(out)


def _run(job):
    kind, arg, y, cov, n_iter, seed = job
    rng = np.random.default_rng(seed)
    space = lgss_space()
    lik = {"noise": Noisy, "pf": PF}[kind](y, arg)
    res = pmmh(lik, space, THETA0, n_iter, RandomWalk(cov), rng)
    return kind, arg, res


def main():
    ss = np.random.SeedSequence(20261115)
    seeds = iter(ss.spawn(1000))
    rng = np.random.default_rng(next(seeds))
    space = lgss_space()
    theta_true = space.from_dict(LGSS_TRUE)
    x, y = simulate(theta_true, T, rng)

    print("reference run (exact Kalman MH)")
    ref = tuned_pmmh(Exact(y), space, THETA0, 5_000, ITER_REF, np.random.default_rng(next(seeds)))
    cov = ref.info["cov"]
    theta_hat = ref.samples(5_000).mean(0)
    print(f"  acc {ref.acc_rate:.3f}  post. mean {theta_hat.round(3)}")

    print("Var(log L_hat) vs N at the posterior mean")
    var_rng = np.random.default_rng(next(seeds))
    var_by_n = {}
    for N in N_GRID_VAR:
        v, draws = loglik_variance(PF(y, N), theta_hat, 100, var_rng)
        var_by_n[N] = dict(var=v, draws=draws)
        print(f"  N={N:5d}  var={v:.2f}")

    jobs = [("noise", s, y, cov, ITER_NOISE, next(seeds)) for s in S_GRID for _ in range(N_RUNS)]
    jobs += [("pf", N, y, cov, ITER_PF, next(seeds)) for N in N_GRID_PMMH for _ in range(N_RUNS)]
    with Pool(2) as pool:
        out = pool.map(_run, jobs, chunksize=1)
    noise_runs = {s: [r for k, a, r in out if k == "noise" and a == s] for s in S_GRID}
    pf_runs = {N: [r for k, a, r in out if k == "pf" and a == N] for N in N_GRID_PMMH}

    print("MCWM counter-example (s = 1.5)")
    s_bad = 1.5
    mcwm_chain = mcwm(Noisy(y, s_bad), space, theta_hat, 40_000, RandomWalk(cov),
                      np.random.default_rng(next(seeds)))
    pm_chain = pmmh(Noisy(y, s_bad), space, theta_hat, 40_000, RandomWalk(cov),
                    np.random.default_rng(next(seeds))).theta

    results = dict(y=y, x=x, theta_true=theta_true, names=space.names, ref=ref,
                   var_by_n=var_by_n, noise_runs=noise_runs, pf_runs=pf_runs,
                   mcwm=dict(s=s_bad, mcwm=mcwm_chain, pmmh=pm_chain))
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "b_lgss.pkl", "wb") as f:
        pickle.dump(results, f)
    print("saved results/b_lgss.pkl")


if __name__ == "__main__":
    main()
