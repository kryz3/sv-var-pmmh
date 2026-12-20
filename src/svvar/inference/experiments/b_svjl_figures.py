"""Figures and tables for b_svjl_simulated.py -> src/svvar/inference/figures/b6_* to b8_*,
src/svvar/inference/results/svjl_sim_summary.csv."""
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from svvar.inference import across_runs, iact, paper_prior
from svvar.model import svjl

EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if EN else ""


def tr(fr, en):
    return en if EN else fr


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "svjl_sim"
FIG = ROOT / "figures"
BURN = 500
PRIOR_ARGS = {"paper": (2.5, 0.05), "vague": (2.0, 1.0)}
COLORS = {"paper": "#2a78d6", "vague": "#eb6834"}
LABEL = {"paper": tr("prior article", "paper prior") + r"  $\sigma_J^2\sim IG(2.5,\,0.05)$",
         "vague": tr("prior vague", "vague prior") + r"  $\sigma_J^2\sim IG(2,\,1)$"}
INK, MUTED = "#1f1f1e", "#6b6a64"
TEX = dict(lam=r"$\lambda$", sigma_J=r"$\sigma_J$", theta=r"$\theta$", phi=r"$\phi$",
           sigma_eta=r"$\sigma_\eta$", rho=r"$\rho$", alpha=r"$\alpha$", beta=r"$\beta$",
           sigma_zeta=r"$\sigma_\zeta$")
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "lines.linewidth": 1.8, "font.size": 9, "legend.frameon": False,
})

TRUTH = svjl.PAPER_PARAMS.to_array()
NAMES = svjl.PARAM_NAMES


def load():
    runs = {}
    for name in PRIOR_ARGS:
        files = sorted(RES.glob(f"{name}_N*_run*.pkl"))
        if files:
            runs[name] = [pickle.load(open(f, "rb")) for f in files]
    return runs


def fig_traces(r, name):
    fig, axes = plt.subplots(5, 2, figsize=(10, 9), sharex=True)
    axes = axes.T.ravel()
    x = np.vstack([r.info["pilot_theta"], r.theta[1:]])
    n_pilot = len(r.info["pilot_theta"])
    for j, ax in enumerate(axes[:9]):
        ax.plot(x[:, j], color=COLORS[name], lw=0.6)
        ax.axhline(TRUTH[j], color=INK, ls="--", lw=1)
        ax.axvspan(0, n_pilot + BURN, color="0.92", zorder=0, lw=0)
        ax.set_ylabel(TEX[NAMES[j]])
    ll = np.concatenate([np.full(n_pilot, np.nan), r.loglik])
    axes[9].plot(ll, color=MUTED, lw=0.6)
    axes[9].set_ylabel(r"$\log\hat L$")
    axes[9].set_ylim(np.nanquantile(ll, 0.01) - 5, np.nanmax(ll) + 3)
    for ax in (axes[4], axes[9]):
        ax.set_xlabel("itération")
    fig.suptitle(f"PMMH non adaptatif, N = {r.info['N']} particules ({LABEL[name]}).\n"
                 "Gris : pilote + burn-in (écartés) ; tirets : vraie valeur. "
                 "La trace de log L̂ ne commence qu'après le pilote.", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"b6_svjl_traces_{name}.png")
    plt.close(fig)


def fig_posteriors(runs):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for j, ax in enumerate(axes.ravel()):
        lo, hi = [], []
        for name, rs in runs.items():
            pooled = np.concatenate([r.samples(BURN)[:, j] for r in rs])
            q = np.quantile(pooled, [0.002, 0.998])
            lo.append(q[0]); hi.append(q[1])
        lo, hi = min(lo + [TRUTH[j]]), max(hi + [TRUTH[j]])
        pad = 0.1 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 400)
        for name, rs in runs.items():
            pooled = np.concatenate([r.samples(BURN)[:, j] for r in rs])
            ax.plot(grid, gaussian_kde(pooled)(grid), color=COLORS[name], label=LABEL[name] + tr(" — postérieure", " — posterior"))
            prior = paper_prior(PRIOR_ARGS[name]).params[j].log_prior
            dens = np.exp([prior(g) for g in grid])
            ax.plot(grid, dens, color=COLORS[name], ls=":", lw=1.2, label=LABEL[name] + " — prior")
        ax.axvline(TRUTH[j], color=INK, ls="--", lw=1)
        ax.set_xlabel(TEX[NAMES[j]])
        ax.set_yticks([])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(tr("Postérieures (10 runs poolés, burn-in écarté) vs prior (pointillés) et vraie valeur (tirets), T = 1000",
                    "Posteriors (10 pooled runs, burn-in removed) vs prior (dotted) and true value (dashed), T = 1000"),
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b7_svjl_posteriors{SUFFIX}.png")
    plt.close(fig)


def fig_run_means(runs):
    fig, axes = plt.subplots(3, 3, figsize=(11, 7))
    for j, ax in enumerate(axes.ravel()):
        for k, (name, rs) in enumerate(runs.items()):
            m = np.array([r.samples(BURN)[:, j].mean() for r in rs])
            sd = np.array([r.samples(BURN)[:, j].std() for r in rs])
            xs = k + np.linspace(-0.25, 0.25, len(m))
            ax.errorbar(xs, m, yerr=sd, fmt="o", ms=4, color=COLORS[name], elinewidth=0.8, alpha=0.9)
        ax.axhline(TRUTH[j], color=INK, ls="--", lw=1)
        ax.set_xticks(range(len(runs)), [n for n in runs])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylabel(TEX[NAMES[j]])
    fig.suptitle("Moyenne a posteriori de chaque run (point) ± écart-type a posteriori (barre). "
                 "Dispersion des points = erreur Monte Carlo.", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "b8_svjl_run_means.png")
    plt.close(fig)


def table(runs):
    rows = []
    for name, rs in runs.items():
        df = across_runs(rs, BURN)
        df.insert(0, "true", TRUTH)
        df.insert(0, "prior", name)
        x = np.concatenate([r.samples(BURN) for r in rs])
        df["q05_pooled"] = np.quantile(x, 0.05, axis=0)
        df["q95_pooled"] = np.quantile(x, 0.95, axis=0)
        df["in_90ci"] = (df["q05_pooled"] <= TRUTH) & (TRUTH <= df["q95_pooled"])
        ess_s = []
        for r in rs:
            s = r.samples(BURN)
            ess_s.append([len(s) / iact(c) / (r.elapsed * len(s) / r.n_iter) for c in s.T])
        df["ess_per_s"] = np.median(ess_s, axis=0)
        rows.append(df)
    out = pd.concat(rows)
    out.round(4).to_csv(ROOT / "results" / "svjl_sim_summary.csv")
    return out


def main():
    runs = load()
    FIG.mkdir(exist_ok=True)
    for name, rs in runs.items():
        fig_traces(rs[0], name)
    fig_posteriors(runs)
    fig_run_means(runs)
    t = table(runs)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.round(4))
    for name, rs in runs.items():
        print(name, "runs:", len(rs), "acc:", np.round([r.acc_rate for r in rs], 3),
              "pilot acc:", np.round([r.info["pilot_acc"] for r in rs], 3),
              "min/run:", round(np.mean([r.elapsed + r.info["pilot_elapsed"] for r in rs]) / 60, 1))


if __name__ == "__main__":
    main()
