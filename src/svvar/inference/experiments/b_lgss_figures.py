import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]

from svvar.inference import iact, plot_traces, across_runs

BURN = 1_000
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED = "#1f1f1e", "#6b6a64"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})
LABELS = {"phi": r"$\phi$", "sigma": r"$\sigma$", "tau": r"$\tau$"}

EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if EN else ""


def tr(fr, en):
    return en if EN else fr

with open(ROOT / "results" / "b_lgss.pkl", "rb") as f:
    R = pickle.load(f)
names, truth = R["names"], R["theta_true"]
ref = R["ref"].samples(5_000)
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def density(ax, x, color, label, ls="-"):
    grid = np.linspace(*np.quantile(x, [0.001, 0.999]), 300)
    ax.plot(grid, gaussian_kde(x)(grid), color=color, label=label, ls=ls)


run = R["pf_runs"][400][0]
axes = plot_traces(run, burn=BURN, truth=dict(zip(names, truth)))
for ax in axes:
    for line in ax.get_lines()[:1]:
        line.set_color(BLUE)
    ax.set_ylabel(LABELS[ax.get_ylabel()])
axes[0].set_title("PMMH, bootstrap filter N = 400 (shaded: burn-in; dashed: true value)", loc="left")
plt.savefig(FIG / "b1_traces.png")
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(11, 6))
pooled = np.vstack([r.samples(BURN) for r in R["pf_runs"][400]])
for j, n in enumerate(names):
    ax = axes[0, j]
    density(ax, ref[:, j], BLUE, "exact MH (Kalman)")
    density(ax, pooled[:, j], ORANGE, "PMMH, N = 400 (10 runs pooled)", ls="--")
    ax.axvline(truth[j], color=INK, lw=1, ls=":")
    ax.set_xlabel(LABELS[n])
    ax.set_yticks([])
    ax = axes[1, j]
    for k, (N, runs) in enumerate(R["pf_runs"].items()):
        m = np.array([r.samples(BURN)[:, j].mean() for r in runs])
        ax.scatter(np.full(len(m), k) + np.linspace(-0.12, 0.12, len(m)), m, s=22, color=BLUE, alpha=0.8)
    ax.axhline(ref[:, j].mean(), color=INK, lw=1)
    ax.set_xticks(range(len(R["pf_runs"])), [f"N={N}" for N in R["pf_runs"]])
    ax.set_ylabel(f"posterior mean of {LABELS[n]}")
axes[0, 0].legend(loc="upper left", fontsize=8)
axes[1, 0].set_title("10 independent runs per N (line: exact posterior mean)", loc="left", fontsize=10)
fig.tight_layout()
plt.savefig(FIG / "b2_posteriors_vs_exact.png")
plt.close()

s_grid = list(R["noise_runs"])
acc = np.array([[r.acc_rate for r in R["noise_runs"][s]] for s in s_grid])
tau_int = np.array([[max(iact(c) for c in r.samples(BURN).T) for r in R["noise_runs"][s]] for s in s_grid])
cost = np.array([1.0 / max(s, 0.25) ** 2 for s in s_grid])
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].plot(s_grid, np.median(acc, 1), "o-", color=BLUE)
axes[0].set_ylabel("acceptance rate")
axes[1].plot(s_grid, np.median(tau_int, 1), "o-", color=BLUE)
axes[1].fill_between(s_grid, tau_int.min(1), tau_int.max(1), color=BLUE, alpha=0.15, lw=0)
axes[1].set_yscale("log")
axes[1].set_ylabel("max IACT over parameters")
ineff = np.median(tau_int, 1) * cost
ok = np.array(s_grid) > 0
axes[2].plot(np.array(s_grid)[ok], (ineff / ineff[ok].min())[ok], "o-", color=BLUE)
axes[2].axvspan(1.0, 1.7, color=AQUA, alpha=0.15, lw=0)
axes[2].set_ylabel("relative cost  (IACT / s²)")
axes[2].text(1.05, 0.95, "Doucet et al. (2015)\noptimum ≈ 1.0–1.7", transform=axes[2].get_xaxis_transform(),
             va="top", fontsize=8, color=MUTED)
for ax in axes:
    ax.set_xlabel(r"$s = \mathrm{sd}(\log \hat L)$")
fig.suptitle("Synthetic pseudo-marginal noise on the exact likelihood (10 runs per s)", x=0.01, ha="left")
fig.tight_layout()
plt.savefig(FIG / "b3_noise_sweep.png")
plt.close()

Ns = np.array(list(R["var_by_n"]))
v = np.array([R["var_by_n"][N]["var"] for N in Ns])
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.loglog(Ns, v, "o-", color=BLUE, label=r"bootstrap filter, $T=300$")
ax.loglog(Ns, v[2] * Ns[2] / Ns, color=MUTED, lw=1, ls="--", label=r"slope $-1$")
ax.axhspan(1.0, 2.0, color=AQUA, alpha=0.15, lw=0)
ax.set_xlabel("number of particles N")
ax.set_ylabel(r"Var$(\log\hat L)$ at posterior mean")
ax.legend(fontsize=8)
plt.savefig(FIG / "b4_var_loglik_vs_N.png")
plt.close()

M = R["mcwm"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for j, n in enumerate(names):
    ax = axes[j]
    density(ax, ref[:, j], BLUE, tr("MH exact (Kalman)", "exact MH (Kalman)"))
    density(ax, M["pmmh"][5_000:, j], ORANGE, tr("PMMH (estimation stockée)", "PMMH (stored estimate)"), ls="--")
    density(ax, M["mcwm"][5_000:, j], YELLOW, tr("recalculée à chaque itération (faux)", "recomputed at every iteration (wrong)"))
    ax.set_xlabel(LABELS[n])
    ax.set_yticks([])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(1.0, 1.0))
fig.suptitle(tr("Pourquoi stocker l'estimation courante", "Why the current estimate must be stored") + f" (s = {M['s']})", x=0.01, ha="left")
fig.tight_layout()
plt.savefig(FIG / f"b5_stored_vs_recomputed{SUFFIX}.png")
plt.close()

summary_rows = []
for N, runs in R["pf_runs"].items():
    df = across_runs(runs, BURN)
    df.insert(0, "N", N)
    summary_rows.append(df)

table = pd.concat(summary_rows)
table["exact_mean"] = np.tile(ref.mean(0), len(R["pf_runs"]))
table["true"] = np.tile(truth, len(R["pf_runs"]))
table.round(4).to_csv(ROOT / "results" / "b_pf_runs_summary.csv")
print(table.round(4).to_string())
print("\nnoise sweep: s, median acc, median max-IACT")
for s, a, t in zip(s_grid, np.median(acc, 1), np.median(tau_int, 1)):
    print(f"  {s:.1f}  {a:.3f}  {t:7.1f}")
