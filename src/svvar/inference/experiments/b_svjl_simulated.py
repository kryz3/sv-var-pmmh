"""Phase 2 (A + B): non-adaptive PMMH with A's bootstrap filter on A's simulated data.

T = 1000 (src/svvar/model/results/simulated_data.npz), true parameters = PAPER_PARAMS.
Each run: pilot (isotropic random walk) then fixed random walk 2.38^2/d * Cov(pilot),
started from a different random perturbation of the truth. Two priors on sigma_J^2:
the paper's IG(2.5, 0.05) and a vague IG(2, 1).

Usage:
    python src/svvar/inference/experiments/b_svjl_simulated.py [--runs 10] [--N 500]
Writes one pickle per run to src/svvar/inference/results/svjl_sim/ (resumable).
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from svvar.inference import FilterLoglik, paper_prior, tuned_pmmh
from svvar.model import svjl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "model" / "results" / "simulated_data.npz"
OUT = ROOT / "results" / "svjl_sim"
PRIORS = {"paper": (2.5, 0.05), "vague": (2.0, 1.0)}
SEED = 20261121


def start_point(prior, rng, scale=0.3):
    z0 = prior.to_unconstrained(svjl.PAPER_PARAMS.to_array())
    while True:
        z = z0 + scale * rng.standard_normal(prior.dim)
        if np.isfinite(prior.log_prior_z(z)):
            return prior.to_natural(z)


def run_one(job):
    prior_name, k, N, n_pilot, n_iter, seed = job
    path = OUT / f"{prior_name}_N{N}_run{k:02d}.pkl"
    if path.exists():
        return str(path)
    rng = np.random.default_rng(seed)
    y = np.load(DATA)["y"]
    prior = paper_prior(sigma_J_prior=PRIORS[prior_name])
    theta0 = start_point(prior, rng)
    res = tuned_pmmh(FilterLoglik(y, N), prior, theta0, n_pilot, n_iter, rng)
    pilot = res.info.pop("pilot")
    res.info.update(theta0=theta0, prior_name=prior_name, N=N, seed=seed,
                    pilot_theta=pilot.theta, pilot_acc=pilot.acc_rate, pilot_elapsed=pilot.elapsed)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    print(f"done {path.name}: acc {res.acc_rate:.3f}, {res.elapsed + pilot.elapsed:.0f}s", flush=True)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--pilot", type=int, default=1000)
    ap.add_argument("--iter", type=int, default=3000)
    ap.add_argument("--priors", nargs="+", default=list(PRIORS))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(SEED).generate_state(100)
    jobs = [(p, k, a.N, a.pilot, a.iter, int(seeds[10 * i + k]))
            for i, p in enumerate(PRIORS) if p in a.priors for k in range(a.runs)]
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_one, jobs):
            pass


if __name__ == "__main__":
    main()
