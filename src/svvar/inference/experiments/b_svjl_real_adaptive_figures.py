"""Adaptive (C, eq. 3.14) vs non-adaptive (B) PMMH on real returns, same budget, seeds and starting points.

Non-adaptive: 1000-iteration pilot + 5000 iterations, burn-in 1000 after the pilot.
Adaptive: 6000 iterations (i0 = 1000), burn-in 2000. Both keep the last 4000 draws of a 6000-iteration run.
Same number of filter calls, so efficiency is compared by ESS (per run), not ESS per second: the two sets of
runs were made on different machines (wall time is reported but not comparable).

-> src/svvar/inference/figures/b12_real_<series>_adaptive_efficiency.png, b13_real_<series>_adaptive_jumps.png,
   src/svvar/inference/results/svjl_real_<series>_adaptive_summary.csv

Usage: python src/svvar/inference/experiments/b_svjl_real_adaptive_figures.py [--series SP500]
"""
import argparse
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svvar.inference import iact
from svvar.model import svjl

EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if EN else ""
METHOD_EN = {"non adaptatif": "non-adaptive", "adaptatif": "adaptive"}


def tr(fr, en):
    return en if EN else fr


def mlabel(method):
    return METHOD_EN[method] if EN else method


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DIRS = {"non adaptatif": ROOT / "results" / "svjl_real", "adaptatif": ROOT / "results" / "svjl_real_adaptive"}
BURN = {"non adaptatif": 1000, "adaptatif": 2000}
PRIORS = ("vague", "paper")
COLORS = {"non adaptatif": "#eb6834", "adaptatif": "#2a78d6"}
INK, MUTED = "#1f1f1e", "#6b6a64"
TEX = dict(lam=r"$\lambda$", sigma_J=r"$\sigma_J$", theta=r"$\theta$", phi=r"$\phi$",
           sigma_eta=r"$\sigma_\eta$", rho=r"$\rho$", alpha=r"$\alpha$", beta=r"$\beta$",
           sigma_zeta=r"$\sigma_\zeta$")
NAMES = svjl.PARAM_NAMES
RARE = 0.03
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "font.size": 9, "legend.frameon": False,
})


def load(series):
    runs = {}
    for method, d in DIRS.items():
        for prior in PRIORS:
            files = sorted(d.glob(f"{series}_{prior}_N*_run*.pkl"))
            runs[method, prior] = [pickle.load(open(f, "rb")) for f in files]
    return runs


def minutes(r):
    return (r.elapsed + r.info.get("pilot_elapsed", 0.0)) / 60


def per_run(runs):
    rows = []
    for (method, prior), rs in runs.items():
        for k, r in enumerate(rs):
            s = r.samples(BURN[method])
            for j, name in enumerate(NAMES):
                tau = iact(s[:, j])
                rows.append({"method": method, "prior": prior, "run": k, "param": name,
                             "mean": s[:, j].mean(), "iact": tau, "ess": len(s) / tau,
                             "acc": r.acc_rate,
                             "minutes": minutes(r), "rare_jump_mode": s[:, 0].mean() < RARE})
    return pd.DataFrame(rows)


def summary(df):
    g = df.groupby(["prior", "method", "param"], sort=False)
    out = g.agg(mean_of_means=("mean", "mean"), sd_of_means=("mean", "std"), median_iact=("iact", "median"),
                median_ess=("ess", "median"), acc=("acc", "mean"),
                minutes=("minutes", "mean"), runs_rare_jump_mode=("rare_jump_mode", "sum"))
    return out.reset_index()


def fig_efficiency(df, series):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, prior in zip(axes, PRIORS):
        d = df[df["prior"] == prior]
        for i, method in enumerate(DIRS):
            m = d[d["method"] == method]
            x = np.array([NAMES.index(p) for p in m["param"]]) + (i - 0.5) * 0.3
            ax.scatter(x, m["ess"], s=12, color=COLORS[method], alpha=0.6, lw=0)
            med = m.groupby("param", sort=False)["ess"].median().reindex(NAMES)
            ax.scatter(np.arange(9) + (i - 0.5) * 0.3, med, s=60, marker="_", lw=2.5,
                       color=COLORS[method], label=f"{mlabel(method)} " + tr("(médiane)", "(median)"))
        ax.set_yscale("log")
        ax.set_xticks(range(9), [TEX[n] for n in NAMES])
        ax.set_title(tr(f"prior {'article' if prior == 'paper' else 'vague'} sur $\\sigma_J$",
                        f"{'paper' if prior == 'paper' else 'vague'} prior on $\\sigma_J$"), loc="left", fontsize=9)
    axes[0].set_ylabel(tr("ESS sur les 4000 tirages conservés (échelle log)", "ESS over the 4000 kept draws (log scale)"))
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(series + tr(" : efficacité du PMMH adaptatif vs non adaptatif, même budget (6000 itérations, N = 500). "
                             "Points : runs ; traits : médianes.",
                             ": adaptive vs non-adaptive PMMH efficiency, same budget (6000 iterations, N = 500). "
                             "Dots: runs; bars: medians."), x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b12_real_{series}_adaptive_efficiency{SUFFIX}.png")
    plt.close(fig)


def fig_jumps(runs, series):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True, sharey="row")
    for col, method in enumerate(DIRS):
        for prior in PRIORS:
            for r in runs[method, prior]:
                off = 0 if method == "adaptatif" else 1000
                x = np.arange(len(r.theta)) + off
                for row, j in enumerate((0, 1)):
                    axes[row, col].plot(x, r.theta[:, j], lw=0.5, alpha=0.8,
                                        color=COLORS[method] if prior == "vague" else MUTED)
        for row, j in enumerate((0, 1)):
            ax = axes[row, col]
            ax.axvspan(0, 2000, color="0.93", zorder=0, lw=0)
            ax.set_ylabel(TEX[NAMES[j]])
        axes[0, col].axhline(RARE, color=INK, ls=":", lw=0.8)
        axes[0, col].set_title(mlabel(method) + tr(" (couleur : prior vague, gris : prior article)",
                                                    " (colour: vague prior, grey: paper prior)"), loc="left", fontsize=9)
        axes[1, col].set_xlabel(tr("itération (pilote compris)", "iteration (pilot included)"))
    fig.suptitle(series + tr(f" : paramètres de saut, tous les runs. Gris clair : itérations écartées. "
                             f"Pointillés : λ = {RARE} (sous ce seuil, mode « sauts rares »).",
                             f": jump parameters, all runs. Light grey: discarded iterations. "
                             f"Dotted: λ = {RARE} (below: 'rare jumps' mode)."), x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"b13_real_{series}_adaptive_jumps{SUFFIX}.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="SP500")
    a = ap.parse_args()
    runs = load(a.series)
    print({f"{m}/{p}": len(v) for (m, p), v in runs.items()})
    df = per_run(runs)
    out = summary(df)
    out.round(4).to_csv(ROOT / "results" / f"svjl_real_{a.series}_adaptive_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 60):
        print(out.round(3).to_string(index=False))
        ratio = (out.pivot_table(index=["prior", "param"], columns="method", values="median_ess", sort=False))
        print((ratio["adaptatif"] / ratio["non adaptatif"]).round(2).unstack(0))
    FIG.mkdir(exist_ok=True)
    fig_efficiency(df, a.series)
    fig_jumps(runs, a.series)


if __name__ == "__main__":
    main()
