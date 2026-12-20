"""Validation de la VaR bayésienne du modèle SV sur données simulées (vrais paramètres connus).

Entrées : runs PMMH de B sur la série simulée de A (T = 1000, vrais paramètres = PAPER_PARAMS) :
    src/svvar/inference/results/svjl_sim/vague_N500_run*.pkl   (b_svjl_simulated.py --priors vague)

Trois VaR à un jour, toutes jugées par le PIT (exception ⇔ PIT_t < tau) :
    - « oracle »          : vrais h_t et mu_t connus, quantile du mélange à deux gaussiennes de l'éq. 3.18.
                            Calibrée par construction : c'est la référence.
    - « vrais paramètres » : filtre de A au vrai theta (incertitude sur l'état seulement).
    - « bayésienne »      : mélange des prédictives du filtre sur M tirages a posteriori (svvar.risk.sv),
                            comme sur le S&P 500. C'est la chaîne complète A -> B -> D.

1. Dans l'échantillon : sur la série qui a servi à l'estimation (comme sur données réelles).
2. Hors échantillon : sur une nouvelle trajectoire indépendante de longueur T_NEW, simulée au vrai theta,
   avec la postérieure estimée sur la première. T_NEW grand pour que Kupiec ait de la puissance à 1 %.
   GARCH(1,1) normal et Student (estimés sur cette trajectoire) en comparaison.
3. Forme de la prédictive : écart-type et asymétrie de z_t = Phi^{-1}(PIT_t). Sous un modèle bien spécifié,
   z est N(0, 1) : cela sert de référence pour l'asymétrie mesurée sur le S&P 500 (d_var_sp500_oos.py).

Sorties : src/svvar/risk/results/d_var_sim_*.csv, src/svvar/risk/figures/d4_var_sim.png.
Usage : python src/svvar/risk/experiments/d_var_simulated.py   (environ 5 min)
"""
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

from svvar.model import svjl
from svvar.risk import christoffersen_test, garch_var_insample, kupiec_test
from svvar.risk.sv import posterior_draws, sv_pit_posterior, sv_var_posterior

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "inference" / "results" / "svjl_sim"
DATA = ROOT.parent / "model" / "results" / "simulated_data.npz"
RES, FIG = ROOT / "results", ROOT / "figures"
TAUS = (0.05, 0.01)
BURN, M, N = 500, 40, 1000
T_NEW, SEED = 5000, 20261206
N_PLOT = 750  # dates tracées sur la figure (trajectoire neuve)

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
C_SV, C_TRUE, C_OR, C_GN, C_GT = "#2a78d6", "#7fb2ec", "#1f1f1e", "#eb6834", "#a8559a"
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
    return {"z_sd": float(z.std(ddof=1)), "z_skew": float(stats.skew(z)),
            "z_exkurt": float(stats.kurtosis(z)), "jb_p": float(stats.jarque_bera(z).pvalue)}


def oracle_pit(sim, p):
    return svjl.obs_cdf(sim["y"], sim["h"], sim["mu"], p)


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    files = sorted(RUNS.glob("vague_N500_run*.pkl"))
    if not files:
        raise SystemExit(f"Aucun run dans {RUNS} : lancer b_svjl_simulated.py --priors vague")
    runs = [pickle.load(open(f, "rb")) for f in files]
    print(f"{len(runs)} runs PMMH (prior vague)", flush=True)
    rng = np.random.default_rng(SEED)
    truth = svjl.PAPER_PARAMS
    draws = posterior_draws(runs, BURN, M, rng)

    d = np.load(DATA)
    old = {k: d[k] for k in ("y", "h", "mu")}
    new = svjl.simulate(truth, T_NEW, rng=rng)

    rows, shapes, pits = [], [], {}
    for label, sim in (("dans l'échantillon", old), ("trajectoire neuve", new)):
        y = sim["y"]
        p_or = oracle_pit(sim, truth)
        p_true = svjl.bootstrap_filter(y, truth, N=N, rng=rng)["pit"]
        p_bay = sv_pit_posterior(y, draws, N=N, rng=rng)
        methods = {"oracle (vrais h, mu)": p_or, "SV, vrais paramètres": p_true, "SV, bayésien (PMMH)": p_bay}
        hits = {m: {tau: p < tau for tau in TAUS} for m, p in methods.items()}
        if label == "trajectoire neuve":
            ys = pd.Series(y)
            for name, dist in (("GARCH(1,1) normal", "normal"), ("GARCH(1,1) Student", "t")):
                v = garch_var_insample(ys, TAUS, dist=dist)
                hits[name] = {tau: y < v[tau].to_numpy() for tau in TAUS}
        for m, h in hits.items():
            for tau in TAUS:
                rows.append({"série": label, "méthode": m, "tau": tau, **hit_stats(h[tau], tau)})
        for m, p in methods.items():
            shapes.append({"série": label, "méthode": m, **pit_shape(p)})
        pits[label] = methods
        print(f"{label} : fait", flush=True)

    # variabilité Monte Carlo : chaque run PMMH séparément, trajectoire neuve
    per_run = []
    for k, r in enumerate(runs):
        p = sv_pit_posterior(new["y"], posterior_draws([r], BURN, 20, rng), N=500, rng=rng)
        for tau in TAUS:
            per_run.append({"run": k, "tau": tau, "N": int((p < tau).sum()), "T": T_NEW, "N/T": float((p < tau).mean())})

    table = pd.DataFrame(rows)
    cols = ["série", "méthode", "tau", "N", "T", "N/T", "LR", "p_value", "n11", "LR_ind", "p_ind", "LR_cc", "p_cc"]
    table = table[cols]
    shape = pd.DataFrame(shapes)
    per_run = pd.DataFrame(per_run)
    table.round(4).to_csv(RES / "d_var_sim_backtest.csv", index=False)
    shape.round(4).to_csv(RES / "d_var_sim_pit_shape.csv", index=False)
    per_run.round(5).to_csv(RES / "d_var_sim_runs.csv", index=False)
    theta_bar = np.concatenate([r.samples(BURN) for r in runs]).mean(axis=0)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.round(4).to_string(index=False))
        print(shape.round(3).to_string(index=False))
        print(per_run.groupby("tau")["N"].agg(["min", "median", "max"]))
        print(pd.Series(theta_bar, index=svjl.PARAM_NAMES).round(3).to_string())

    # figure : VaR 1 % sur le début de la trajectoire neuve
    tau = 0.01
    ys = pd.Series(new["y"][:N_PLOT])
    var_bay = sv_var_posterior(ys, draws, (tau,), N=N, rng=rng)[tau]
    var_true = sv_var_posterior(ys, truth.to_array()[None], (tau,), N=5 * N, rng=rng)[tau]
    from svvar.risk import mixture_quantile  # quantile exact du mélange au vrai état
    p = truth
    var_or = np.array([mixture_quantile(tau, [1 - p.lam, p.lam], [mu, mu],
                                        [np.exp(h / 2), np.sqrt(np.exp(h) + p.sigma_J ** 2)])
                       for h, mu in zip(new["h"][:N_PLOT], new["mu"][:N_PLOT])])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    t = np.arange(N_PLOT)
    ax.scatter(t, ys, s=2, color="0.65", lw=0, label=tr("rendement simulé", "simulated return"))
    ax.plot(t, var_or, color=C_OR, lw=0.8, label=tr("oracle (vrais h, mu)", "oracle (true h, mu)"))
    ax.plot(t, var_true, color=C_TRUE, lw=0.9, label=tr("filtre, vrais paramètres", "filter, true parameters"))
    ax.plot(t, var_bay, color=C_SV, lw=0.9, ls="--", label=tr("filtre, bayésien (PMMH)", "filter, Bayesian (PMMH)"))
    hit = ys.to_numpy() < var_bay.to_numpy()
    ax.scatter(t[hit], ys[hit], s=12, color=C_SV, zorder=3)
    ax.set_xlabel("t")
    ax.set_ylabel("%")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))  # place pour la légende
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.set_title(tr(f"Trajectoire neuve simulée au vrai theta : VaR à 1 jour, tau = {tau:.0%} ({N_PLOT} premières dates)", f"Fresh path simulated at the true theta: 1-day VaR, tau = {tau:.0%} (first {N_PLOT} dates)"),
                 loc="left", fontsize=9)
    ax = axes[1]
    s = table[table["série"] == "trajectoire neuve"].reset_index(drop=True)
    labels = list(dict.fromkeys(s["méthode"]))
    ypos = np.arange(len(labels))[::-1]
    for tau_, mk in ((0.05, "o"), (0.01, "s")):
        ss = s[s["tau"] == tau_].set_index("méthode").loc[labels]
        ax.scatter(ss["N/T"] / tau_, ypos, marker=mk, s=30, color=INK if tau_ == 0.05 else C_GN,
                   label=f"tau = {tau_:.0%}", zorder=3)
        lo, hi = stats.binom.ppf([0.025, 0.975], T_NEW, tau_) / (T_NEW * tau_)
        ax.axvspan(lo, hi, color="0.9" if tau_ == 0.05 else "0.95", lw=0, zorder=0)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_yticks(ypos, [en_label(m) for m in labels])
    ax.set_xlabel(tr("taux d'exceptions / tau (1 = parfait)", "exception rate / tau (1 = perfect)"))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title(tr(f"T = {T_NEW}. Gris : zone d'acceptation à 95 %", f"T = {T_NEW}. Grey: 95% acceptance region"), loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"d4_var_sim{SUFFIX}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
