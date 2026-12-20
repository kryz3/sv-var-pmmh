"""Phase 3 (B): non-adaptive PMMH on real returns (100 x log-returns, 2005-07-21 to 2014-12-31).

Each run: pilot (isotropic random walk) then fixed random walk 2.38^2/d * Cov(pilot),
started from a random perturbation of a pilot estimate of the posterior mode (`--mode`,
a pickle with key theta_mode), or of the paper's simulation values if not given.
Two priors on sigma_J^2: the paper's IG(2.5, 0.05) and a vague IG(2, 1).

--train n: estimate on the first n returns only (for out-of-sample VaR).
--adaptive: C's adaptive proposal (eq. 3.14, i0 = PILOT) for PILOT + ITER iterations, same seed and
starting point as the non-adaptive run k, written to results/svjl_real_adaptive/. Same budget and
same retained sample: discard PILOT + burn iterations instead of burn after the pilot.

Usage:
    python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --runs 5 --N 1000 \
        --pilot 1000 --iter 4000 --mode path/to/pilot.pkl
Writes one pickle per run to src/svvar/inference/results/svjl_real/ (resumable).
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from svvar.inference import FilterLoglik, paper_prior, pmmh, tuned_pmmh
from svvar.inference.adaptive import AdaptiveProposal
from svvar.model import svjl
from svvar.risk.data import load_returns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "svjl_real"
OUT_ADAPT = ROOT / "results" / "svjl_real_adaptive"
PRIORS = {"paper": (2.5, 0.05), "vague": (2.0, 1.0)}
SEED = 20261122


def start_point(prior, center, rng, scale=0.3):
    z0 = prior.to_unconstrained(center)
    while True:
        z = z0 + scale * rng.standard_normal(prior.dim)
        if np.isfinite(prior.log_prior_z(z)):
            return prior.to_natural(z)


def run_one(job):
    series, prior_name, k, N, n_pilot, n_iter, center, seed, train, adaptive = job
    tag = series if train is None else f"{series}_train{train}"
    path = (OUT_ADAPT if adaptive else OUT) / f"{tag}_{prior_name}_N{N}_run{k:02d}.pkl"
    if path.exists():
        return str(path)
    rng = np.random.default_rng(seed)
    y = load_returns(series).to_numpy()[:train]
    prior = paper_prior(sigma_J_prior=PRIORS[prior_name])
    theta0 = start_point(prior, center, rng)
    if adaptive:
        res = pmmh(FilterLoglik(y, N), prior, theta0, n_pilot + n_iter, AdaptiveProposal(prior.dim, i0=n_pilot), rng)
        res.info.update(series=series, train=train, theta0=theta0, prior_name=prior_name, N=N, seed=seed,
                        method="adaptive", i0=n_pilot, pilot_elapsed=0.0)
    else:
        res = tuned_pmmh(FilterLoglik(y, N), prior, theta0, n_pilot, n_iter, rng)
        pilot = res.info.pop("pilot")
        res.info.update(series=series, train=train, theta0=theta0, prior_name=prior_name, N=N, seed=seed,
                        pilot_theta=pilot.theta, pilot_acc=pilot.acc_rate, pilot_elapsed=pilot.elapsed)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    print(f"done {path.name}: acc {res.acc_rate:.3f}, {(res.elapsed + res.info['pilot_elapsed']) / 60:.0f} min", flush=True)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="SP500")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--pilot", type=int, default=1000)
    ap.add_argument("--iter", type=int, default=4000)
    ap.add_argument("--priors", nargs="+", default=list(PRIORS))
    ap.add_argument("--mode", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--train", type=int, default=None, help="use only the first TRAIN returns")
    ap.add_argument("--adaptive", action="store_true")
    a = ap.parse_args()
    if a.train is not None:
        T = len(load_returns(a.series))
        if not 0 < a.train < T:
            ap.error(f"--train doit être dans ]0, {T}[ (série {a.series} de longueur {T})")
    (OUT_ADAPT if a.adaptive else OUT).mkdir(parents=True, exist_ok=True)
    center = (pickle.load(open(a.mode, "rb"))["theta_mode"] if a.mode
              else svjl.PAPER_PARAMS.to_array())
    seeds = np.random.SeedSequence([SEED, sum(map(ord, a.series))]).generate_state(100)
    jobs = [(a.series, p, k, a.N, a.pilot, a.iter, center, int(seeds[20 * i + k]), a.train, a.adaptive)
            for i, p in enumerate(PRIORS) if p in a.priors for k in range(a.runs)]
    jobs.sort(key=lambda j: (j[2], j[1]))
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_one, jobs):
            pass


if __name__ == "__main__":
    main()
