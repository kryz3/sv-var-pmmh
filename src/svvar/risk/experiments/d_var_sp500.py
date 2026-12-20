"""VaR à un jour sur le S&P 500 : modèle SV à sauts (PMMH de B) contre GARCH(1,1), backtests Kupiec et Christoffersen.

Entrées : runs PMMH de src/svvar/inference/results/svjl_real/ :
    SP500_{vague,paper}_N500_run*.pkl          (b_svjl_real.py, échantillon complet)
    SP500_train1000_vague_N300_run*.pkl        (b_svjl_real.py --train 1000)

1. Dans l'échantillon (comme l'article) : paramètres estimés sur les 2378 rendements, VaR sur les mêmes dates.
2. Hors échantillon : paramètres estimés sur les 1000 premiers rendements (07/2005 - 07/2009),
   VaR sur les 1378 suivants. GARCH figé (même information que le SV) et GARCH réestimé tous les 20 jours.
3. Variabilité Monte Carlo : backtest refait avec les tirages de chaque run PMMH séparément.

Sorties : src/svvar/risk/results/d_var_sp500_*.csv, src/svvar/risk/figures/d1_* à d3_*.
Usage : python src/svvar/risk/experiments/d_var_sp500.py
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from svvar.risk import christoffersen_test, garch_var_insample, garch_var_rolling, kupiec_test, load_returns
from svvar.risk.sv import posterior_draws, sv_pit_posterior, sv_var_posterior
from svvar.model import svjl

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "inference" / "results" / "svjl_real"
RES, FIG = ROOT / "results", ROOT / "figures"
TAUS = (0.05, 0.01)
BURN, TRAIN, SEED = 1000, 1000, 20261123
M, N, N_PLUGIN = 40, 1000, 5000
M_RUN, N_RUN = 20, 500

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"
C_SV, C_SV2, C_GN, C_GT = "#2a78d6", "#7fb2ec", "#eb6834", "#a8559a"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "font.size": 9, "legend.frameon": False,
})


def load_runs(pattern):
    return [pickle.load(open(f, "rb")) for f in sorted(RUNS.glob(pattern))]


def hit_stats(hits, tau):
    hits = np.asarray(hits, dtype=bool)
    out = kupiec_test(int(hits.sum()), len(hits), tau)
    out.update(christoffersen_test(hits, tau))
    return out


def table(hits_by_method, label):
    rows = []
    for method, hits in hits_by_method.items():
        for tau in TAUS:
            rows.append({"échantillon": label, "méthode": method, "tau": tau, **hit_stats(hits[tau], tau)})
    return pd.DataFrame(rows)


def hits_from_var(y, var, start=0):
    return {tau: (y.to_numpy() < var[tau].to_numpy())[start:] for tau in TAUS}


def hits_from_pit(pit, start=0):
    return {tau: pit[start:] < tau for tau in TAUS}


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    y = load_returns("SP500")
    yv = y.to_numpy()
    runs = {"vague": load_runs("SP500_vague_N500_run*.pkl"), "paper": load_runs("SP500_paper_N500_run*.pkl")}
    train_runs = load_runs(f"SP500_train{TRAIN}_vague_N300_run*.pkl")
    print("runs :", {k: len(v) for k, v in runs.items()}, "train :", len(train_runs), flush=True)
    missing = [k for k, v in runs.items() if not v]
    if missing:
        raise SystemExit(f"Aucun run PMMH pour le(s) prior(s) {missing} dans {RUNS} "
                         "(attendu : SP500_{vague,paper}_N500_run*.pkl, produits par b_svjl_real.py)")

    # 1. dans l'échantillon
    draws = posterior_draws(runs["vague"], BURN, M, rng)
    var_sv = sv_var_posterior(y, draws, TAUS, N=N, rng=rng)
    theta_bar = np.concatenate([r.samples(BURN) for r in runs["vague"]]).mean(axis=0)
    var_plug = sv_var_posterior(y, theta_bar[None], TAUS, N=N_PLUGIN, rng=rng)
    pit_paper = sv_pit_posterior(yv, posterior_draws(runs["paper"], BURN, M, rng), N=N, rng=rng)
    var_gn = garch_var_insample(y, TAUS, dist="normal")
    var_gt = garch_var_insample(y, TAUS, dist="t")
    print("dans l'échantillon : fait", flush=True)
    ins = table({
        "SV, prior vague (bayésien)": hits_from_var(y, var_sv),
        "SV, prior vague (moyenne a posteriori)": hits_from_var(y, var_plug),
        "SV, prior article (bayésien)": hits_from_pit(pit_paper),
        "GARCH(1,1) normal": hits_from_var(y, var_gn),
        "GARCH(1,1) Student": hits_from_var(y, var_gt),
    }, "dans l'échantillon")

    # 2. hors échantillon
    oos = None
    if train_runs:
        var_sv_oos = sv_var_posterior(y, posterior_draws(train_runs, BURN, M, rng), TAUS, N=N, start=TRAIN, rng=rng)
        frozen = dict(window=TRAIN, refit_every=10 ** 9)
        var_gn_fix = garch_var_rolling(y, TAUS, dist="normal", **frozen)
        var_gt_fix = garch_var_rolling(y, TAUS, dist="t", **frozen)
        var_gn_roll = garch_var_rolling(y, TAUS, window=TRAIN, refit_every=20, dist="normal")
        var_gt_roll = garch_var_rolling(y, TAUS, window=TRAIN, refit_every=20, dist="t")
        oos = table({
            "SV, prior vague (bayésien), figé": hits_from_var(y, var_sv_oos, TRAIN),
            "GARCH(1,1) normal, figé": hits_from_var(y, var_gn_fix, TRAIN),
            "GARCH(1,1) Student, figé": hits_from_var(y, var_gt_fix, TRAIN),
            "GARCH(1,1) normal, réestimé /20 j": hits_from_var(y, var_gn_roll, TRAIN),
            "GARCH(1,1) Student, réestimé /20 j": hits_from_var(y, var_gt_roll, TRAIN),
        }, "hors échantillon")
        print("hors échantillon : fait", flush=True)

    # 3. variabilité entre runs PMMH
    rows = []
    groups = [("dans l'échantillon", name, rs, 0) for name, rs in runs.items()]
    groups += [("hors échantillon", "vague", train_runs, TRAIN)] if train_runs else []
    for label, name, rs, start in groups:
        for k, r in enumerate(rs):
            pit = sv_pit_posterior(yv, posterior_draws([r], BURN, M_RUN, rng), N=N_RUN, rng=rng)
            for tau in TAUS:
                h = pit[start:] < tau
                rows.append({"échantillon": label, "prior": name, "run": k, "tau": tau,
                             "N": int(h.sum()), "T": len(h), "N/T": h.mean()})
    per_run = pd.DataFrame(rows)
    print("variabilité entre runs : fait", flush=True)

    summary = pd.concat([ins, oos]) if oos is not None else ins
    cols = ["échantillon", "méthode", "tau", "N", "T", "N/T", "LR", "p_value", "n11", "LR_ind", "p_ind", "LR_cc", "p_cc"]
    summary = summary[cols]
    summary.round(4).to_csv(RES / "d_var_sp500_backtest.csv", index=False)
    per_run.round(5).to_csv(RES / "d_var_sp500_runs.csv", index=False)
    series = {"y": y, **{f"SV_{t}": var_sv[t] for t in TAUS}, **{f"SVplug_{t}": var_plug[t] for t in TAUS},
              **{f"GARCHn_{t}": var_gn[t] for t in TAUS}, **{f"GARCHt_{t}": var_gt[t] for t in TAUS}}
    if oos is not None:
        series.update({f"SVoos_{t}": var_sv_oos[t] for t in TAUS})
        series.update({f"GARCHt_roll_{t}": var_gt_roll[t] for t in TAUS})
        series.update({f"GARCHn_roll_{t}": var_gn_roll[t] for t in TAUS})
    pd.DataFrame(series).to_csv(RES / "d_var_sp500_series.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary.round(4).to_string(index=False))
        print(per_run.groupby(["échantillon", "prior", "tau"])["N"].agg(["min", "median", "max"]))

    fig_paths(y, var_sv, var_gn, var_gt)
    fig_rates(summary, per_run)
    if oos is not None:
        fig_oos(y, var_sv_oos, var_gn_roll, var_gt_roll)


def fig_paths(y, var_sv, var_gn, var_gt):
    tau = 0.01
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    ax.scatter(y.index, y, s=2, color="0.65", lw=0, label="rendement journalier (%)")
    ax.plot(var_gn.index, var_gn[tau], color=C_GN, lw=0.8, label="GARCH(1,1) normal")
    ax.plot(var_sv.index, var_sv[tau], color=C_SV, lw=0.8, label="SV à sauts (PMMH, prior vague)")
    # exceptions : GARCH en anneau, SV en point plein par-dessus, pour voir les deux quand elles coïncident
    hit_gn, hit_sv = y < var_gn[tau], y < var_sv[tau]
    ax.scatter(y.index[hit_gn], y[hit_gn], s=28, facecolors="none", edgecolors=C_GN, lw=0.9, zorder=3,
               label=f"exception GARCH ({int(hit_gn.sum())})")
    ax.scatter(y.index[hit_sv], y[hit_sv], s=9, color=C_SV, zorder=4, label=f"exception SV ({int(hit_sv.sum())})")
    ax.set_ylabel("%")
    ax.set_ylim(min(-12.0, float(np.nanmin(var_sv[tau])) - 0.5), 8)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.set_title(f"S&P 500 : VaR à 1 jour, tau = {tau:.0%}, dans l'échantillon.",
                 loc="left", fontsize=9)
    ax = axes[1]
    d = (var_sv[tau] - var_gn[tau])
    ax.fill_between(d.index, 0, d, where=d >= 0, color=C_SV, alpha=0.5, lw=0)
    ax.fill_between(d.index, 0, d, where=d < 0, color=C_GN, alpha=0.5, lw=0)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("VaR SV − VaR GARCH")
    ax.set_title("Écart (> 0 : le SV est moins prudent ; < 0 : plus prudent)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "d1_var_sp500_paths.png")
    plt.close(fig)


def fig_rates(summary, per_run):
    labels = list(dict.fromkeys(summary["échantillon"]))
    fig, axes = plt.subplots(len(TAUS), len(labels), figsize=(5.5 * len(labels), 6.5), squeeze=False)
    for i, tau in enumerate(TAUS):
        for j, lab in enumerate(labels):
            ax = axes[i, j]
            s = summary[(summary["échantillon"] == lab) & (summary["tau"] == tau)].reset_index(drop=True)
            T = int(s["T"].iloc[0])
            lo, hi = stats.binom.ppf([0.025, 0.975], T, tau) / T
            ax.axvspan(100 * lo, 100 * hi, color="0.92", lw=0, zorder=0)
            ax.axvline(100 * tau, color=MUTED, ls="--", lw=0.8)
            ypos = np.arange(len(s))[::-1]
            colors = [C_SV if m.startswith("SV") else (C_GT if "Student" in m else C_GN) for m in s["méthode"]]
            ax.scatter(100 * s["N/T"], ypos, color=colors, s=36, zorder=3)
            for yy, (_, row) in zip(ypos, s.iterrows()):
                mark = "*" if row["p_cc"] < 0.05 else ""
                ax.annotate(f"{row['N']:.0f}{mark}", (100 * row["N/T"], yy), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
            pr = per_run[(per_run["échantillon"] == lab) & (per_run["tau"] == tau)]
            for yy, m in zip(ypos, s["méthode"]):
                if m.startswith("SV") and "moyenne" not in m:
                    prior = "paper" if "article" in m else "vague"
                    x = 100 * pr.loc[pr["prior"] == prior, "N/T"]
                    ax.scatter(x, np.full(len(x), yy - 0.22), s=9, color=C_SV2, zorder=2)
            ax.set_yticks(ypos, s["méthode"])
            ax.set_xlabel("taux d'exceptions (%)")
            ax.set_title(f"{lab}, tau = {tau:.0%} (T = {T})", loc="left", fontsize=9)
            ax.grid(axis="y", visible=False)
    fig.suptitle("Taux d'exceptions. Gris : zone d'acceptation à 95 % (binomiale). Nombre = exceptions ; "
                 "* = couverture conditionnelle rejetée à 5 %.\nPetits points bleus : chaque run PMMH séparément "
                 "(variabilité Monte Carlo).", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "d2_var_sp500_rates.png")
    plt.close(fig)


def fig_oos(y, var_sv, var_gn, var_gt):
    tau = 0.01
    sl = slice(TRAIN, None)
    yy = y.iloc[sl]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(yy.index, yy, s=2, color="0.65", lw=0, label="rendement journalier (%)")
    for v, c, lab in ((var_gn, C_GN, "GARCH normal, réestimé /20 j"), (var_gt, C_GT, "GARCH Student, réestimé /20 j"),
                      (var_sv, C_SV, "SV à sauts, paramètres figés (07/2009)")):
        vv = v[tau].iloc[sl]
        ax.plot(vv.index, vv, color=c, lw=0.8, label=lab)
        hit = yy < vv
        ax.scatter(yy.index[hit], yy[hit], s=10, color=c, zorder=3)
    ax.set_ylabel("%")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    ax.set_title(f"S&P 500 : VaR à 1 jour hors échantillon, tau = {tau:.0%} (estimation sur 07/2005 - 07/2009)",
                 loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "d3_var_sp500_oos.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
