"""VaR à un jour hors échantillon sur le S&P 500 : estimation sur une fenêtre, backtest sur la suite.

Découpage du plan de travail : estimation 2005-2011 (TRAIN = 1624 rendements, jusqu'au 30/12/2011),
backtest 2012-2014 (754 rendements). Fonctionne aussi avec le découpage d'Edgar (--train 1000).

Entrées : src/svvar/inference/results/svjl_real/SP500_train{TRAIN}_vague_N*_run*.pkl, produits par
    python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --train 1624 --priors vague \
        --runs 4 --N 500 --pilot 1000 --iter 5000 --mode <centre.pkl>

Méthodes (toutes ne voient que y_1..y_{t-1} pour prévoir y_t) :
    - SV à sauts, VaR bayésienne, paramètres figés à la fin de la fenêtre (filtre relancé depuis t = 0) ;
    - GARCH(1,1) normal / Student figés (même information que le SV) ;
    - GARCH(1,1) normal / Student réestimés tous les 20 jours sur une fenêtre glissante de TRAIN jours.
Plus : variabilité entre runs PMMH, et forme de la prédictive du SV via z_t = Phi^{-1}(PIT_t)
(écart-type, asymétrie), sur la fenêtre d'estimation et sur la période de test.

Sorties : src/svvar/risk/results/d_var_sp500_oos{TRAIN}_*.csv, src/svvar/risk/figures/d5_var_sp500_oos{TRAIN}.png.
Usage : python src/svvar/risk/experiments/d_var_sp500_oos.py [--train 1624]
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
from scipy import stats
from scipy.special import ndtri

from svvar.risk import christoffersen_test, garch_var_rolling, kupiec_test, load_returns
from svvar.risk.sv import posterior_draws, sv_pit_posterior, sv_var_posterior

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "inference" / "results" / "svjl_real"
RES, FIG = ROOT / "results", ROOT / "figures"
TAUS = (0.05, 0.01)
BURN, M, N, SEED = 1000, 40, 1000, 20261206
M_RUN, N_RUN = 20, 500

# libellés anglais des figures (les CSV gardent les noms français)
EN_LABELS = {"oracle (vrais h, mu)": "oracle (true h, mu)", "SV, vrais paramètres": "SV, true parameters",
      "SV, bayésien (PMMH)": "SV, Bayesian (PMMH)", "GARCH(1,1) normal": "normal GARCH(1,1)",
      "GARCH(1,1) Student": "Student GARCH(1,1)",
      "SV, prior vague (bayésien), figé": "SV, vague prior (Bayesian), frozen",
      "GARCH(1,1) normal, figé": "normal GARCH(1,1), frozen", "GARCH(1,1) Student, figé": "Student GARCH(1,1), frozen",
      "GARCH(1,1) normal, réestimé /20 j": "normal GARCH(1,1), refit every 20 d",
      "GARCH(1,1) Student, réestimé /20 j": "Student GARCH(1,1), refit every 20 d",
      "prior de l'article": "paper prior", "prior vague": "vague prior"}


def en_label(m):
    return EN_LABELS.get(m, m) if FIG_EN else m

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"
C_SV, C_SV2, C_GN, C_GT = "#2a78d6", "#7fb2ec", "#eb6834", "#a8559a"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "font.size": 9, "legend.frameon": False,
})


def hit_stats(hits, tau):
    hits = np.asarray(hits, dtype=bool)
    out = kupiec_test(int(hits.sum()), len(hits), tau)
    out.update(christoffersen_test(hits, tau))
    return out


def pit_shape(pit):
    z = ndtri(np.clip(pit, 1e-12, 1 - 1e-12))
    return {"z_mean": float(z.mean()), "z_sd": float(z.std(ddof=1)), "z_skew": float(stats.skew(z)),
            "z_exkurt": float(stats.kurtosis(z)), "jb_p": float(stats.jarque_bera(z).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1624)
    a = ap.parse_args()
    train = a.train
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    files = sorted(RUNS.glob(f"SP500_train{train}_vague_N*_run*.pkl"))
    if not files:
        raise SystemExit(f"Aucun run SP500_train{train}_vague_N*_run*.pkl dans {RUNS} (voir l'en-tête du script)")
    runs = [pickle.load(open(f, "rb")) for f in files]
    rng = np.random.default_rng(SEED)
    y = load_returns("SP500")
    yv = y.to_numpy()
    T = len(y)
    print(f"{len(runs)} runs ; estimation {y.index[0]:%d/%m/%Y} - {y.index[train - 1]:%d/%m/%Y} ({train}), "
          f"test {y.index[train]:%d/%m/%Y} - {y.index[-1]:%d/%m/%Y} ({T - train})", flush=True)

    draws = posterior_draws(runs, BURN, M, rng)
    var_sv = sv_var_posterior(y, draws, TAUS, N=N, start=train, rng=rng)
    pit_sv = sv_pit_posterior(yv, draws, N=N, rng=rng)
    frozen = dict(window=train, refit_every=10 ** 9)
    garch = {
        "GARCH(1,1) normal, figé": garch_var_rolling(y, TAUS, dist="normal", **frozen),
        "GARCH(1,1) Student, figé": garch_var_rolling(y, TAUS, dist="t", **frozen),
        "GARCH(1,1) normal, réestimé /20 j": garch_var_rolling(y, TAUS, window=train, refit_every=20, dist="normal"),
        "GARCH(1,1) Student, réestimé /20 j": garch_var_rolling(y, TAUS, window=train, refit_every=20, dist="t"),
    }
    hits = {"SV, prior vague (bayésien), figé": {tau: (yv < var_sv[tau].to_numpy())[train:] for tau in TAUS}}
    hits.update({m: {tau: (yv < v[tau].to_numpy())[train:] for tau in TAUS} for m, v in garch.items()})
    rows = [{"méthode": m, "tau": tau, **hit_stats(h[tau], tau)} for m, h in hits.items() for tau in TAUS]
    table = pd.DataFrame(rows)
    cols = ["méthode", "tau", "N", "T", "N/T", "LR", "p_value", "n11", "LR_ind", "p_ind", "LR_cc", "p_cc"]
    table = table[cols]

    shape = pd.DataFrame([
        {"période": "estimation", **pit_shape(pit_sv[:train])},
        {"période": "test", **pit_shape(pit_sv[train:])},
    ])

    per_run = []
    for k, r in enumerate(runs):
        p = sv_pit_posterior(yv, posterior_draws([r], BURN, M_RUN, rng), N=N_RUN, rng=rng)[train:]
        for tau in TAUS:
            per_run.append({"run": k, "tau": tau, "N": int((p < tau).sum()), "T": T - train, "N/T": float((p < tau).mean())})
    per_run = pd.DataFrame(per_run)
    theta_bar = pd.Series(np.concatenate([r.samples(BURN) for r in runs]).mean(axis=0),
                          index=["lam", "sigma_J", "theta", "phi", "sigma_eta", "rho", "alpha", "beta", "sigma_zeta"])

    tag = f"oos{train}"
    table.round(4).to_csv(RES / f"d_var_sp500_{tag}_backtest.csv", index=False)
    shape.round(4).to_csv(RES / f"d_var_sp500_{tag}_pit_shape.csv", index=False)
    per_run.round(5).to_csv(RES / f"d_var_sp500_{tag}_runs.csv", index=False)
    theta_bar.round(4).to_csv(RES / f"d_var_sp500_{tag}_theta_mean.csv", header=["moyenne a posteriori"])
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.round(4).to_string(index=False))
        print(shape.round(3).to_string(index=False))
        print(per_run.groupby("tau")["N"].agg(["min", "median", "max"]))
        print(theta_bar.round(3).to_string())
        print("acceptation :", [round(r.acc_rate, 3) for r in runs])

    # figure
    tau = 0.01
    yy = y.iloc[train:]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    ax.scatter(yy.index, yy, s=3, color="0.65", lw=0, label=tr("rendement journalier (%)", "daily return (%)"))
    for v, c, lab in ((garch["GARCH(1,1) normal, réestimé /20 j"], C_GN, tr("GARCH normal, réestimé /20 j", "normal GARCH, refit every 20 d")),
                      (garch["GARCH(1,1) Student, réestimé /20 j"], C_GT, tr("GARCH Student, réestimé /20 j", "Student GARCH, refit every 20 d")),
                      (var_sv, C_SV, tr(f"SV à sauts, figé ({y.index[train - 1]:%m/%Y})", f"SV with jumps, frozen ({y.index[train - 1]:%m/%Y})"))):
        vv = v[tau].iloc[train:]
        ax.plot(vv.index, vv, color=c, lw=0.8, label=lab)
        hit = yy < vv
        ax.scatter(yy.index[hit], yy[hit], s=12, color=c, zorder=3)
    ax.set_ylabel("%")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))  # place pour la légende
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.set_title(tr(f"S&P 500 : VaR à 1 jour hors échantillon, tau = {tau:.0%} ", f"S&P 500: out-of-sample 1-day VaR, tau = {tau:.0%} ") +
                 tr(f"(estimation {y.index[0]:%m/%Y} - {y.index[train - 1]:%m/%Y})", f"(fitted {y.index[0]:%m/%Y} - {y.index[train - 1]:%m/%Y})"), loc="left", fontsize=9)
    ax = axes[1]
    labels = list(hits)
    ypos = np.arange(len(labels))[::-1]
    for tau_, mk, col in ((0.05, "o", INK), (0.01, "s", C_GN)):
        ss = table[table["tau"] == tau_].set_index("méthode").loc[labels]
        ax.scatter(ss["N/T"] / tau_, ypos, marker=mk, s=30, color=col, label=f"tau = {tau_:.0%}", zorder=3)
        lo, hi = stats.binom.ppf([0.025, 0.975], T - train, tau_) / ((T - train) * tau_)
        ax.axvspan(lo, hi, color="0.9" if tau_ == 0.05 else "0.95", lw=0, zorder=0)
        pr = per_run[per_run["tau"] == tau_]
        ax.scatter(pr["N/T"] / tau_, np.full(len(pr), ypos[0] - 0.2), marker=mk, s=8, color=C_SV2, zorder=2)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_yticks(ypos, [en_label(m) for m in labels])
    ax.set_xlabel(tr("taux d'exceptions / tau (1 = parfait)", "exception rate / tau (1 = perfect)"))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"T = {T - train}. " + tr("Gris : zone d'acceptation 95 %.\nPetits points : runs PMMH séparés",
                                          "Grey: 95% acceptance region.\nSmall dots: individual PMMH runs"),
                 loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"d5_var_sp500_{tag}{SUFFIX}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
