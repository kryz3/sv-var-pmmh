"""Part C – adaptive vs non-adaptive PMMH on simulated SV data.

Runs 10 adaptive chains (AdaptiveProposal, eq. 3.14) and 10 non-adaptive chains
(tuned_pmmh, B's method) with the same starting points, for a direct comparison.

Settings match B's b_svjl_simulated.py:
  T = 1000, N = 500 particles, paper prior on sigma_J.
  Total budget per run: 4000 iterations
    adaptive   : 4000 iterations with i0=1000 warmup
    non-adaptive: 1000 pilot + 3000 main (tuned_pmmh)
  Seeds:  np.random.SeedSequence(20261121).generate_state(100)
    adaptive run k   : seeds[k]      (same as B's paper-prior run k)
    non-adaptive run k: seeds[k+50]  (independent, same starting point)

Usage:
    PYTHONPATH=src python src/svvar/inference/experiments/c_svjl_simulated.py [--runs 10] [--N 500]
Writes one pickle per run to src/svvar/inference/results/svjl_sim_adaptive/ (resumable).
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from svvar.inference import FilterLoglik, paper_prior, pmmh, tuned_pmmh
from svvar.inference.adaptive import AdaptiveProposal
from svvar.model import svjl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "model" / "results" / "simulated_data.npz"
OUT = ROOT / "results" / "svjl_sim_adaptive"
SEED = 20261121
N_ITER_ADAPT = 4000
N_PILOT = 1000
N_ITER_FIXED = 3000


def start_point(prior, rng, scale=0.3):
    """Random perturbation of true parameters, same as b_svjl_simulated.py."""
    z0 = prior.to_unconstrained(svjl.PAPER_PARAMS.to_array())
    while True:
        z = z0 + scale * rng.standard_normal(prior.dim)
        if np.isfinite(prior.log_prior_z(z)):
            return prior.to_natural(z)


def run_one(job):
    method, k, N, seed_adapt, seed_fixed = job
    path = OUT / f"{method}_N{N}_run{k:02d}.pkl"
    if path.exists():
        print(f"skip {path.name} (exists)", flush=True)
        return str(path)

    y = np.load(DATA)["y"]
    prior = paper_prior()
    loglik_fn = FilterLoglik(y, N)

    # starting point: same rng seed as adaptive run -> same theta0 as B
    rng_start = np.random.default_rng(seed_adapt)
    theta0 = start_point(prior, rng_start)

    if method == "adaptive":
        rng = np.random.default_rng(seed_adapt)
        _ = start_point(prior, rng)          # advance rng past start_point to match B
        proposal = AdaptiveProposal(prior.dim, i0=N_PILOT)
        res = pmmh(loglik_fn, prior, theta0, N_ITER_ADAPT, proposal, rng)
        res.info.update(method="adaptive", k=k, N=N, seed=seed_adapt, theta0=theta0)
    else:
        rng = np.random.default_rng(seed_fixed)
        res = tuned_pmmh(loglik_fn, prior, theta0, N_PILOT, N_ITER_FIXED, rng)
        pilot = res.info.pop("pilot")
        res.info.update(method="nonadaptive", k=k, N=N, seed=seed_fixed, theta0=theta0,
                        pilot_acc=pilot.acc_rate, pilot_elapsed=pilot.elapsed)

    with open(path, "wb") as f:
        pickle.dump(res, f)
    print(f"done {path.name}  acc={res.acc_rate:.3f}  {res.elapsed:.0f}s", flush=True)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs",    type=int, default=10)
    ap.add_argument("--N",       type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(SEED).generate_state(100)

    jobs = []
    for k in range(a.runs):
        jobs.append(("adaptive",    k, a.N, int(seeds[k]),      int(seeds[k])))
        jobs.append(("nonadaptive", k, a.N, int(seeds[k]),      int(seeds[k + 50])))

    print(f"Launching {len(jobs)} jobs ({a.workers} workers)…")
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_one, jobs):
            pass


if __name__ == "__main__":
    main()
