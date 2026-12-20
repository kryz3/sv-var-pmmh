"""Validation of AdaptiveProposal on a 9D ill-conditioned Gaussian (part C).

Target: N(0, Sigma), dim=9, cond(Sigma) ~ 100.
Compares AdaptiveProposal (eq. 3.14) vs a fixed random walk (tuned_pmmh baseline).

Usage: PYTHONPATH=src python src/svvar/inference/experiments/c_adaptive_gaussian9d.py
Figures saved to src/svvar/inference/figures/
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from svvar.inference.adaptive import AdaptiveProposal
from svvar.inference.pmmh import RandomWalk
from svvar.inference.diagnostics import ess

# ------------------------------------------------------------------
# Target: N(0, Sigma), dim=9, ill-conditioned
# ------------------------------------------------------------------

D = 9
_rng0 = np.random.default_rng(0)
_eigvals = np.array([1., 2., 3., 5., 10., 20., 40., 70., 100.])
_Q, _ = np.linalg.qr(_rng0.standard_normal((D, D)))
SIGMA = _Q @ np.diag(_eigvals) @ _Q.T
SIGMA_INV = np.linalg.inv(SIGMA)
LOG_DET = np.linalg.slogdet(SIGMA)[1]


def log_target(z):
    return float(-0.5 * (z @ SIGMA_INV @ z + LOG_DET + D * np.log(2 * np.pi)))


# ------------------------------------------------------------------
# Minimal MH loop (target is known, no particle filter needed)
# ------------------------------------------------------------------

def run_mh(proposal, n_iter, seed):
    rng = np.random.default_rng(seed)
    z = np.zeros(D)
    log_pz = log_target(z)
    chain = np.empty((n_iter, D))
    n_accept = 0
    t0 = time.perf_counter()
    for i in range(n_iter):
        z_prop = proposal.sample(z, rng)
        log_pz_prop = log_target(z_prop)
        if np.log(rng.random()) < log_pz_prop - log_pz:
            z, log_pz = z_prop, log_pz_prop
            n_accept += 1
        proposal.update(z)
        chain[i] = z
    return chain, n_accept / n_iter, time.perf_counter() - t0


# ------------------------------------------------------------------
# Experiment
# ------------------------------------------------------------------

N_ITER = 4_000
BURNIN = 1_500
N_RUNS = 5


def main():
    print(f"Target: N(0,Sigma), d={D}, cond={np.linalg.cond(SIGMA):.0f}")

    # --- fixed random walk (sigma = 2.38/sqrt(d), optimal for N(0,I_d)) ---
    sigma_fixed = 2.38 / np.sqrt(D)
    fixed_chains, fixed_acc, fixed_times = [], [], []
    for s in range(N_RUNS):
        prop = RandomWalk(sigma_fixed**2 * np.eye(D))
        ch, acc, t = run_mh(prop, N_ITER, seed=s)
        fixed_chains.append(ch); fixed_acc.append(acc); fixed_times.append(t)

    # --- adaptive proposal (eq. 3.14) ---
    adapt_chains, adapt_acc, adapt_times = [], [], []
    for s in range(N_RUNS):
        prop = AdaptiveProposal(D, i0=1000)
        ch, acc, t = run_mh(prop, N_ITER, seed=s)
        adapt_chains.append(ch); adapt_acc.append(acc); adapt_times.append(t)

    # --- metrics ---
    def mean_ess(chains):
        return np.mean([ess(ch[BURNIN:]).mean() for ch in chains])

    def mean_time(times):
        return np.mean(times)

    ess_fixed = mean_ess(fixed_chains)
    ess_adapt = mean_ess(adapt_chains)
    t_fixed = mean_time(fixed_times)
    t_adapt = mean_time(adapt_times)

    print(f"\n{'':28s}  {'fixed':>10s}  {'adaptive':>10s}")
    print(f"{'Acceptance rate':28s}  {np.mean(fixed_acc):10.3f}  {np.mean(adapt_acc):10.3f}")
    print(f"{'Mean ESS':28s}  {ess_fixed:10.1f}  {ess_adapt:10.1f}")
    print(f"{'Mean time (s)':28s}  {t_fixed:10.2f}  {t_adapt:10.2f}")
    print(f"{'ESS/s':28s}  {ess_fixed/t_fixed:10.1f}  {ess_adapt/t_adapt:10.1f}")

    # --- trace plot (run 0) ---
    fig, axes = plt.subplots(3, 3, figsize=(12, 8))
    fig.suptitle(f"Traces — 9D ill-conditioned Gaussian (cond≈100)", fontsize=12)
    for j, ax in enumerate(axes.flat):
        ax.plot(fixed_chains[0][:, j], lw=0.3, alpha=0.6, label="fixed RW")
        ax.plot(adapt_chains[0][:, j], lw=0.3, alpha=0.6, label="adaptive")
        ax.set_title(f"dim {j+1}", fontsize=9)
        if j == 0:
            ax.legend(fontsize=7)
    plt.tight_layout()
    out = ROOT / "figures" / "c1_traces_gaussian9d.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"\nFigure saved: {out}")

    # --- ESS histogram across runs ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, chains, label, color in zip(
        axes,
        [fixed_chains, adapt_chains],
        ["Fixed random walk", "Adaptive (eq. 3.14)"],
        ["steelblue", "darkorange"],
    ):
        all_ess = np.concatenate([ess(ch[BURNIN:]) for ch in chains])
        ax.hist(all_ess, bins=20, color=color, alpha=0.8)
        ax.axvline(all_ess.mean(), color="k", ls="--", lw=1.5,
                   label=f"mean={all_ess.mean():.0f}")
        ax.set_title(label)
        ax.set_xlabel("ESS")
        ax.legend()
    plt.suptitle(f"ESS distribution over {N_RUNS} runs × {D} dimensions", fontsize=11)
    plt.tight_layout()
    out2 = ROOT / "figures" / "c2_ess_gaussian9d.png"
    plt.savefig(out2, dpi=120)
    print(f"Figure saved: {out2}")


if __name__ == "__main__":
    main()
