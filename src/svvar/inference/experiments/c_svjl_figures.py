"""Part C – comparison figure: adaptive vs non-adaptive PMMH on simulated data.

Loads results from c_svjl_simulated.py and produces one figure (c3_compare.png)
reporting IACT, ESS/s, acceptance rate, and dispersion across runs (across_runs()).

Usage:
    PYTHONPATH=src python src/svvar/inference/experiments/c_svjl_figures.py
"""
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svvar.inference import across_runs, iact, paper_prior
from svvar.model import svjl

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

ROOT = Path(__file__).resolve().parents[1]
RES  = ROOT / "results" / "svjl_sim_adaptive"
FIG  = ROOT / "figures"

BURN  = 1500
TRUTH = svjl.PAPER_PARAMS.to_array()
NAMES = svjl.PARAM_NAMES
TEX   = dict(lam=r"$\lambda$", sigma_J=r"$\sigma_J$", theta=r"$\theta$",
             phi=r"$\phi$", sigma_eta=r"$\sigma_\eta$", rho=r"$\rho$",
             alpha=r"$\alpha$", beta=r"$\beta$", sigma_zeta=r"$\sigma_\zeta$")
COLORS = {"adaptive": "#e07b39", "nonadaptive": "#2a78d6"}
LABELS = {"adaptive": tr("Adaptive (C, éq. 3.14)", "Adaptive (C, eq. 3.14)"), "nonadaptive": "Non-adaptive (B, tuned RW)"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "font.size": 9, "legend.frameon": False,
})


def load():
    runs = {}
    for method in ("adaptive", "nonadaptive"):
        files = sorted(RES.glob(f"{method}_N*_run*.pkl"))
        if not files:
            raise FileNotFoundError(f"No results for {method} in {RES}. Run c_svjl_simulated.py first.")
        runs[method] = [pickle.load(open(f, "rb")) for f in files]
    return runs


def per_run_stats(results, burn):
    """IACT and ESS/s for each run × parameter."""
    iacts, ess_s = [], []
    for r in results:
        s = r.samples(burn)
        n = len(s)
        t = r.elapsed * n / r.n_iter      # time spent on these n samples
        row_iact = [iact(s[:, j]) for j in range(s.shape[1])]
        row_ess_s = [n / row_iact[j] / t for j in range(s.shape[1])]
        iacts.append(row_iact)
        ess_s.append(row_ess_s)
    return np.array(iacts), np.array(ess_s)   # (n_runs, d)


def main():
    runs = load()
    FIG.mkdir(exist_ok=True)

    stats = {m: per_run_stats(rs, BURN) for m, rs in runs.items()}
    ar    = {m: across_runs(rs, BURN) for m, rs in runs.items()}

    for m, df in ar.items():
        df.insert(0, "true", TRUTH)
        print(f"\n=== {LABELS[m]} ===")
        print(df.round(4).to_string())

    # ------------------------------------------------------------------ #
    # One figure, 4 panels                                                #
    # ------------------------------------------------------------------ #
    d = len(NAMES)
    xs = np.arange(d)
    w  = 0.35
    fig = plt.figure(figsize=(14, 10))
    gs  = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32)
    ax_iact  = fig.add_subplot(gs[0, 0])
    ax_ess   = fig.add_subplot(gs[0, 1])
    ax_disp  = fig.add_subplot(gs[1, 0])
    ax_acc   = fig.add_subplot(gs[1, 1])

    methods = ["adaptive", "nonadaptive"]

    # --- IACT (lower is better) ---
    for i, m in enumerate(methods):
        med  = np.median(stats[m][0], axis=0)
        q25  = np.quantile(stats[m][0], 0.25, axis=0)
        q75  = np.quantile(stats[m][0], 0.75, axis=0)
        pos  = xs + (i - 0.5) * w
        ax_iact.bar(pos, med, w * 0.9, color=COLORS[m], alpha=0.85, label=LABELS[m])
        ax_iact.vlines(pos, q25, q75, color="k", lw=1.2, zorder=5)
    ax_iact.set_xticks(xs); ax_iact.set_xticklabels([TEX[n] for n in NAMES])
    ax_iact.set_ylabel(tr("IACT (médiane ± IQR, 10 runs)", "IACT (median ± IQR, 10 runs)"))
    ax_iact.set_title(tr("Temps d'autocorrélation intégré  ↓ better", "Integrated autocorrelation time  ↓ better"))
    ax_iact.legend()

    # --- ESS/s (higher is better) ---
    for i, m in enumerate(methods):
        med  = np.median(stats[m][1], axis=0)
        q25  = np.quantile(stats[m][1], 0.25, axis=0)
        q75  = np.quantile(stats[m][1], 0.75, axis=0)
        pos  = xs + (i - 0.5) * w
        ax_ess.bar(pos, med, w * 0.9, color=COLORS[m], alpha=0.85, label=LABELS[m])
        ax_ess.vlines(pos, q25, q75, color="k", lw=1.2, zorder=5)
    ax_ess.set_xticks(xs); ax_ess.set_xticklabels([TEX[n] for n in NAMES])
    ax_ess.set_ylabel(tr("ESS/s (médiane ± IQR, 10 runs)", "ESS/s (median ± IQR, 10 runs)"))
    ax_ess.set_title(tr("Échantillons effectifs par seconde  ↑ better", "Effective samples per second  ↑ better"))
    ax_ess.legend()

    # --- Dispersion across runs: sd_of_means (lower is better) ---
    for i, m in enumerate(methods):
        pos = xs + (i - 0.5) * w
        ax_disp.bar(pos, ar[m]["sd_of_means"].values, w * 0.9, color=COLORS[m], alpha=0.85,
                    label=LABELS[m])
    ax_disp.set_xticks(xs); ax_disp.set_xticklabels([TEX[n] for n in NAMES])
    ax_disp.set_ylabel(tr("Écart-type des moyennes a posteriori", "Std. dev. of posterior means"))
    ax_disp.set_title(tr("Dispersion entre runs (erreur Monte Carlo)  ↓ better", "Spread across runs (Monte Carlo error)  ↓ better"))
    ax_disp.legend()

    # --- Acceptance rate ---
    acc = {m: np.mean([r.acc_rate for r in rs]) for m, rs in runs.items()}
    acc_std = {m: np.std([r.acc_rate for r in rs]) for m, rs in runs.items()}
    ax_acc.bar([0, 1], [acc[m] for m in methods], 0.5,
               color=[COLORS[m] for m in methods], alpha=0.85)
    ax_acc.errorbar([0, 1], [acc[m] for m in methods],
                    yerr=[acc_std[m] for m in methods], fmt="none", color="k", lw=1.5)
    ax_acc.set_xticks([0, 1]); ax_acc.set_xticklabels([LABELS[m] for m in methods], fontsize=8)
    ax_acc.set_ylabel(tr("Taux d'acceptation moyen", "Mean acceptance rate"))
    ax_acc.set_title(tr("Taux d'acceptation (cible ≈ 0.23)", "Acceptance rate (target ≈ 0.23)"))
    ax_acc.axhline(0.23, color="k", ls="--", lw=1, label=tr("cible 0.23", "target 0.23"))
    ax_acc.legend()

    # timing annotation
    for m, rs in runs.items():
        t = np.mean([r.elapsed for r in rs])
        print(f"{LABELS[m]}: {t:.0f}s/run, acc={acc[m]:.3f}")

    fig.suptitle(
        tr("Comparaison adaptatif (C, éq. 3.14) vs non-adaptatif (B, tuned RW)\n", "Adaptive (C, eq. 3.14) vs non-adaptive (B, tuned RW)\n") +
        tr("10 runs indépendants, T=1000, N=500 particules, prior article, burn-in=1500", "10 independent runs, T=1000, N=500 particles, paper prior, burn-in=1500"),
        x=0.01, ha="left", fontsize=10,
    )
    out = FIG / f"c3_compare_adaptive_nonadaptive{SUFFIX}.png"
    fig.savefig(out)
    print(f"\nFigure saved: {out}")

    # --- CSV summary ---
    rows = []
    for m in methods:
        df = ar[m].copy()
        df.insert(0, "method", m)
        iacts_all, ess_s_all = stats[m]
        df["median_ess_per_s"] = np.median(ess_s_all, axis=0)
        rows.append(df)
    out_csv = ROOT / "results" / "svjl_sim_adaptive_summary.csv"
    pd.concat(rows).round(4).to_csv(out_csv)
    print(f"Summary saved: {out_csv}")


if __name__ == "__main__":
    main()
