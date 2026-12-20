"""Part C – 10 adaptive PMMH runs on simulated data (T=1000, true params from paper).

Uses B's pmmh() engine and paper_prior() directly.

Run:
    PYTHONPATH=src python scripts/run_pmmh_adaptive.py [--n-iter 3000] [--n-runs 10] [--n-particles 500]

Results saved to src/svvar/inference/results/adaptive_runs.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from svvar.inference.adaptive import AdaptiveProposal
from svvar.inference.pmmh import FilterLoglik, pmmh
from svvar.inference.priors import paper_prior
from svvar.model.svjl import PAPER_PARAMS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter",      type=int, default=3000)
    parser.add_argument("--n-runs",      type=int, default=10)
    parser.add_argument("--n-particles", type=int, default=500)
    parser.add_argument("--i0",          type=int, default=1000)
    parser.add_argument("--verbose",     type=int, default=500)
    args = parser.parse_args()

    data = np.load("src/svvar/model/results/simulated_data.npz")
    y = data["y"]
    prior = paper_prior()
    loglik_fn = FilterLoglik(y, N=args.n_particles)
    theta0 = PAPER_PARAMS.to_array()

    print(f"T={len(y)}, N={args.n_particles}, n_iter={args.n_iter}, n_runs={args.n_runs}")

    results = []
    for run in range(args.n_runs):
        rng = np.random.default_rng(run)
        proposal = AdaptiveProposal(prior.dim, i0=args.i0)
        res = pmmh(loglik_fn, prior, theta0, args.n_iter, proposal, rng,
                   verbose=args.verbose)
        results.append(res)
        print(f"run {run+1:2d}/{args.n_runs}  acc={res.acc_rate:.3f}  "
              f"time={res.elapsed:.0f}s")

    out_dir = Path("src/svvar/inference/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "adaptive_runs.npz"
    np.savez(
        out_path,
        chains=np.stack([r.z for r in results]),          # (n_runs, n_iter+1, d)
        log_liks=np.stack([r.loglik for r in results]),
        acc_rates=np.array([r.acc_rate for r in results]),
        times=np.array([r.elapsed for r in results]),
        param_names=np.array(prior.names),
        true_params=theta0,
    )
    print(f"\nSaved {args.n_runs} chains -> {out_path}")
    print(f"Mean acc rate : {np.mean([r.acc_rate for r in results]):.3f}")
    print(f"Total time    : {sum(r.elapsed for r in results)/60:.1f} min")


if __name__ == "__main__":
    main()
