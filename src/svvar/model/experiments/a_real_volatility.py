"""A: filtered volatility on real data (S&P 500 by default), with the PMMH output of B.

Two modes, chosen automatically:
  * posterior mode (preferred): if B's pickles exist in src/svvar/inference/results/svjl_real/,
    take M thinned post-burn-in draws theta^(m) (pooled over runs, for each prior), run one bootstrap
    filter per draw and average:  E[exp(h_t/2) | y_{1:t}] ~= (1/M) sum_m E_theta^(m)[exp(h_t/2) | y_{1:t}].
    This integrates parameter uncertainty (the band then mixes MC, filtering and parameter uncertainty).
  * plug-in mode (fallback): theta = pooled posterior medians from svjl_real_<SERIES>_summary.csv,
    R independent filter runs to show the Monte Carlo variability.

Output: src/svvar/model/figures/A_real_<SERIES>_volatility.png and results/A_real_<SERIES>_volatility.csv

Usage: python src/svvar/model/experiments/a_real_volatility.py [--series SP500] [--N 2000] [--draws 50] [--burn 1500]
"""
import argparse
import glob
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from svvar.model.svjl import bootstrap_filter, SVParams
from svvar.model.svjl.model import PARAM_NAMES
from svvar.risk.data import load_returns

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

ROOT = Path(__file__).resolve().parents[1]                       # src/svvar/model
INF = ROOT.parent / "inference"
FIG, RES = ROOT / "figures", ROOT / "results"

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
EVENTS = {"2008-09-15": "Lehman", "2010-05-06": "Flash crash", "2011-08-08": tr("Dette US / zone euro", "US debt / euro crisis")}


def theta_sets(series, n_draws, burn, rng):
    """{prior_name: array (M, 9) of theta}, and the mode used."""
    pk = sorted(glob.glob(str(INF / "results" / "svjl_real" / f"{series}_*_run*.pkl")))
    if pk:
        by_prior = {}
        for p in pk:
            r = pickle.load(open(p, "rb"))
            if r.info.get("train") is not None:     # out-of-sample runs (D) estimated on a sub-sample: skip
                continue
            by_prior.setdefault(r.info["prior_name"], []).append(r.samples(burn))
        out = {}
        for name, chains in by_prior.items():
            pooled = np.concatenate(chains)
            idx = rng.choice(len(pooled), size=min(n_draws, len(pooled)), replace=False)
            out[name] = pooled[idx]
        return out, "posterior"
    summ = pd.read_csv(INF / "results" / f"svjl_real_{series}_summary.csv", index_col=0)
    out = {}
    for name, g in summ.groupby("prior"):
        out[name] = g.loc[list(PARAM_NAMES), "q50_pooled"].to_numpy()[None, :]
    return out, "plug-in"


def filter_many(y, thetas, N, R, seed):
    """Average filtering summaries over theta draws (or over R MC replicates if a single theta)."""
    jobs = [(th, seed + k) for k, th in enumerate(thetas)] if len(thetas) > 1 else \
           [(thetas[0], seed + k) for k in range(R)]
    vols, lo, hi, jp, ll = [], [], [], [], []
    for th, s in jobs:
        o = bootstrap_filter(y, SVParams.from_array(th), N=N, rng=s, quantiles=(0.05, 0.95))
        vols.append(o["vol_mean"]); lo.append(np.exp(o["h_q"][:, 0] / 2)); hi.append(np.exp(o["h_q"][:, 1] / 2))
        jp.append(o["jump_prob"]); ll.append(o["loglik"])
    vols = np.array(vols)
    return dict(vol=vols.mean(0), vol_runs=vols, lo=np.mean(lo, 0), hi=np.mean(hi, 0),
                jump=np.mean(jp, 0), loglik=np.array(ll))


def garch_vol(y):
    from arch import arch_model
    return arch_model(y, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off").conditional_volatility


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="SP500")
    ap.add_argument("--N", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--runs", type=int, default=10, help="MC replicates in plug-in mode")
    ap.add_argument("--burn", type=int, default=1500)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

    ret = load_returns(a.series); y = ret.to_numpy(); dates = ret.index
    sets, mode = theta_sets(a.series, a.draws, a.burn, np.random.default_rng(0))
    out = {name: filter_many(y, th, a.N, a.runs, 1000) for name, th in sets.items()}
    gv = np.asarray(garch_vol(ret))
    main_prior = "paper" if "paper" in out else list(out)[0]
    o = out[main_prior]

    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 2, 1.3]))
    ax[0].plot(dates, np.abs(y), color="#c9c8c2", lw=0.6, label=r"$|y_t|$")
    ax[0].fill_between(dates, o["lo"], o["hi"], color=BLUE, alpha=0.2, lw=0, label=tr("IC filtrant 90 %", "90% filtering interval"))
    ax[0].plot(dates, o["vol"], color=BLUE, lw=1.1, label=r"$E[e^{h_t/2}\mid y_{1:t}]$ (SVJL)")
    for d, lab in EVENTS.items():
        ax[0].axvline(pd.Timestamp(d), color=INK2, lw=0.6, ls=":")
        ax[0].text(pd.Timestamp(d), 7.5, " " + lab, fontsize=8, color=INK2, va="top")
    sub = (tr(f"{len(sets[main_prior])} tirages a posteriori de θ", f"{len(sets[main_prior])} posterior draws of θ") if mode == "posterior"
           else tr(f"θ = médianes a posteriori (plug-in), moyenne de {a.runs} runs", f"θ = posterior medians (plug-in), mean of {a.runs} runs"))
    ax[0].set_title(tr(f"{a.series} : volatilité journalière filtrée (%), prior {main_prior}, N = {a.N}", f"{a.series}: filtered daily volatility (%), {main_prior} prior, N = {a.N}"))
    fig.text(0.01, 1.0, sub, fontsize=8.5, color=INK2, ha="left", va="bottom")
    ax[0].legend(loc="upper left", ncol=1)

    ax[1].plot(dates, gv, color=ORANGE, lw=1.0, label=tr("GARCH(1,1) (MV)", "GARCH(1,1) (ML)"))
    for name, col, ls in zip(out, (BLUE, AQUA), ("-", "--")):
        ax[1].plot(dates, out[name]["vol"], color=col, lw=1.0, ls=ls, label=tr(f"SVJL, prior {name}", f"SVJL, {name} prior"))
    ax[1].set_yscale("log"); ax[1].set_yticks([0.3, 0.5, 1, 2, 4]); ax[1].set_yticklabels(["0.3", "0.5", "1", "2", "4"])
    ax[1].minorticks_off(); ax[1].set_title(tr("Comparaison des volatilités conditionnelles (échelle log)", "Conditional volatilities compared (log scale)"))
    ax[1].legend(loc="upper right", ncol=3)

    ax[2].vlines(dates, 0, o["jump"], color=VIOLET, lw=0.8)
    top = np.argsort(o["jump"])[-3:]
    for i in top:
        ax[2].text(dates[i], o["jump"][i], dates[i].strftime(" %d/%m/%y"), fontsize=7.5, color=INK2, va="bottom")
    ax[2].set_ylim(0, 1.05); ax[2].set_title(tr(r"Probabilité filtrée de saut $P(J_t=1\mid y_{1:t})$", r"Filtered jump probability $P(J_t=1\mid y_{1:t})$"))
    fig.tight_layout()
    fig.savefig(FIG / f"A_real_{a.series}_volatility{SUFFIX}.png", bbox_inches="tight"); plt.close(fig)

    df = pd.DataFrame({"y": y, "garch_vol": gv}, index=dates)
    for name, r in out.items():
        df[f"vol_{name}"] = r["vol"]; df[f"vol_lo_{name}"] = r["lo"]; df[f"vol_hi_{name}"] = r["hi"]
        df[f"jump_prob_{name}"] = r["jump"]
    df.to_csv(RES / f"A_real_{a.series}_volatility.csv")

    print(f"mode: {mode}, T = {len(y)}")
    for name, r in out.items():
        mc_sd = r["vol_runs"].std(0).mean() if len(r["vol_runs"]) > 1 else np.nan
        print(f"  prior {name}: loglik mean {r['loglik'].mean():.1f} sd {r['loglik'].std(ddof=1):.2f}; "
              f"mean sd of vol across runs/draws {mc_sd:.4f}; corr(SVJL, GARCH) {np.corrcoef(r['vol'], gv)[0, 1]:.3f}; "
              f"max P(jump) {r['jump'].max():.2f} on {dates[np.argmax(r['jump'])].date()}")
    print(f"  corr(|y|, SVJL vol) {np.corrcoef(np.abs(y), out[main_prior]['vol'])[0,1]:.3f}, "
          f"corr(|y|, GARCH) {np.corrcoef(np.abs(y), gv)[0,1]:.3f}")


if __name__ == "__main__":
    main()
