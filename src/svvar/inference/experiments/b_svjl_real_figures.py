"""Figures and table for b_svjl_real.py -> src/svvar/inference/figures/b9_* to b11_*,
src/svvar/inference/results/svjl_real_<series>_summary.csv.

Usage: python src/svvar/inference/experiments/b_svjl_real_figures.py [--series SP500] [--burn 1000]
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "svjl_real"
FIG = ROOT / "figures"
PRIOR_ARGS = {"paper": (2.5, 0.05), "vague": (2.0, 1.0)}
COLORS = {"paper": "#2a78d6", "vague": "#eb6834"}
LABEL = {"paper": r"prior article  $\sigma_J^2\sim IG(2.5,\,0.05)$",
         "vague": r"prior vague  $\sigma_J^2\sim IG(2,\,1)$"}
INK, MUTED = "#1f1f1e", "#6b6a64"
TEX = dict(lam=r"$\lambda$", sigma_J=r"$\sigma_J$", theta=r"$\theta$", phi=r"$\phi$",
           sigma_eta=r"$\sigma_\eta$", rho=r"$\rho$", alpha=r"$\alpha$", beta=r"$\beta$",
           sigma_zeta=r"$\sigma_\zeta$")
NAMES = svjl.PARAM_NAMES
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "lines.linewidth": 1.8, "font.size": 9, "legend.frameon": False,
})


def load(series):
    runs = {}
    for name in PRIOR_ARGS:
        files = sorted(RES.glob(f"{series}_{name}_N*_run*.pkl"))
        if files:
            runs[name] = [pickle.load(open(f, "rb")) for f in files]
    return runs


def fig_traces(runs, series, burn):
    fig, axes = plt.subplots(5, 2, figsize=(10, 9), sharex=True)
    axes = axes.T.ravel()
    for name, rs in runs.items():
        r = rs[0]
        for j, ax in enumerate(axes[:9]):
            ax.plot(r.theta[:, j], color=COLORS[name], lw=0.6)
            ax.set_ylabel(TEX[NAMES[j]])
        axes[9].plot(r.loglik, color=COLORS[name], lw=0.6)
    for ax in axes:
        ax.axvspan(0, burn, color="0.92", zorder=0, lw=0)
    axes[9].set_ylabel(r"$\log\hat L$")
    lo = min(np.quantile(rs[0].loglik, 0.01) for rs in runs.values())
    hi = max(rs[0].loglik.max() for rs in runs.values())
    axes[9].set_ylim(lo - 5, hi + 3)
    for ax in (axes[4], axes[9]):
        ax.set_xlabel("itération (après le pilote)")
    fig.suptitle(f"{series} : premier run de chaque prior (bleu : article, orange : vague). "
                 f"Gris : burn-in écarté.", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b9_real_{series}_traces.png")
    plt.close(fig)


def fig_posteriors(runs, series, burn):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for j, ax in enumerate(axes.ravel()):
        pooled = {n: np.concatenate([r.samples(burn)[:, j] for r in rs]) for n, rs in runs.items()}
        lo = min(np.quantile(x, 0.002) for x in pooled.values())
        hi = max(np.quantile(x, 0.998) for x in pooled.values())
        pad = 0.1 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 400)
        for name, x in pooled.items():
            ax.plot(grid, gaussian_kde(x)(grid), color=COLORS[name], label=LABEL[name] + " : postérieure")
            prior = paper_prior(PRIOR_ARGS[name]).params[j].log_prior
            dens = np.exp([prior(g) for g in grid])
            if np.any(np.isfinite(dens) & (dens > 0)):
                ax.plot(grid, dens, color=COLORS[name], ls=":", lw=1.2, label=LABEL[name] + " : prior")
        ax.set_xlabel(TEX[NAMES[j]])
        ax.set_yticks([])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    n = {k: len(v) for k, v in runs.items()}
    pooled_n = ", ".join(f"{v} runs {k}" for k, v in n.items())
    fig.suptitle(f"{series} 2005–2014 : postérieures ({pooled_n} poolés) et priors (pointillés)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b10_real_{series}_posteriors.png")
    plt.close(fig)


def fig_run_means(runs, series, burn):
    fig, axes = plt.subplots(3, 3, figsize=(11, 7))
    for j, ax in enumerate(axes.ravel()):
        for k, (name, rs) in enumerate(runs.items()):
            m = np.array([r.samples(burn)[:, j].mean() for r in rs])
            sd = np.array([r.samples(burn)[:, j].std() for r in rs])
            xs = k + np.linspace(-0.2, 0.2, len(m))
            ax.errorbar(xs, m, yerr=sd, fmt="o", ms=4, color=COLORS[name], elinewidth=0.8)
        ax.set_xticks(range(len(runs)), list(runs))
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylabel(TEX[NAMES[j]])
    fig.suptitle(f"{series} : moyenne a posteriori de chaque run ± écart-type a posteriori. "
                 "Dispersion des points = erreur Monte Carlo.", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b11_real_{series}_run_means.png")
    plt.close(fig)


def table(runs, series, burn):
    rows = []
    for name, rs in runs.items():
        df = across_runs(rs, burn)
        df.insert(0, "prior", name)
        x = np.concatenate([r.samples(burn) for r in rs])
        df["q05_pooled"] = np.quantile(x, 0.05, axis=0)
        df["q50_pooled"] = np.quantile(x, 0.50, axis=0)
        df["q95_pooled"] = np.quantile(x, 0.95, axis=0)
        ess = [[len(r.samples(burn)) / iact(c) for c in r.samples(burn).T] for r in rs]
        df["ess_per_run"] = np.median(ess, axis=0)
        rows.append(df)
    out = pd.concat(rows)
    out.round(4).to_csv(ROOT / "results" / f"svjl_real_{series}_summary.csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="SP500")
    ap.add_argument("--burn", type=int, default=1000)
    a = ap.parse_args()
    runs = load(a.series)
    FIG.mkdir(exist_ok=True)
    fig_traces(runs, a.series, a.burn)
    fig_posteriors(runs, a.series, a.burn)
    fig_run_means(runs, a.series, a.burn)
    t = table(runs, a.series, a.burn)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.round(4))
    for name, rs in runs.items():
        print(name, "runs:", len(rs), "acc:", np.round([r.acc_rate for r in rs], 3),
              "min/run:", round(np.mean([r.elapsed + r.info["pilot_elapsed"] for r in rs]) / 60, 1))


if __name__ == "__main__":
    main()
