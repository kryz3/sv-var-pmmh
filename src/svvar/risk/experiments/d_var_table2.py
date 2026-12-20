"""Notre version du tableau 2 de l'article : VaR à 1 jour sur le S&P 500, A-PMMH / PMMH / GARCH(1,1).

Entrées (hors git, zips du Drive de l'équipe à dézipper dans src/svvar/inference/results/) :
    svjl_real/SP500_{paper,vague}_N500_run*.pkl            PMMH non adaptatif (B, phase 3)
    svjl_real_adaptive/SP500_{paper,vague}_N500_run*.pkl   PMMH adaptatif (B + C, phase 3 bis)
Mêmes graines, points de départ et budget (6000 appels au filtre) ; on garde les 4000 derniers tirages
dans les deux cas (burn-in 1000 après le pilote pour le non adaptatif, 2000 pour l'adaptatif).

VaR bayésienne (svvar.risk.sv) : mélange des prédictives du filtre sur M tirages a posteriori, poids du saut λ.
Exception ⇔ PIT_t < tau. Comme dans l'article : paramètres estimés sur tout l'échantillon, backtest sur les
mêmes dates, test de Kupiec (on ajoute la couverture conditionnelle de Christoffersen).
GARCH(1,1) normal estimé par maximum de vraisemblance, comme dans l'article (Student en complément).

Variabilité Monte Carlo : VaR refaite avec les tirages de chaque run séparément, pour savoir si l'écart
entre A-PMMH et PMMH dépasse le bruit d'un run à l'autre.

Sorties : src/svvar/risk/results/d_var_table2*.csv, src/svvar/risk/figures/d6_var_table2.png.
Usage : python src/svvar/risk/experiments/d_var_table2.py   (environ 5 min)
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

from svvar.risk import christoffersen_test, garch_var_insample, kupiec_test, load_returns
from svvar.risk.sv import posterior_draws, sv_pit_posterior

# Langue des figures (même convention que les scripts de B) : FIG_LANG=en produit des copies *_en.png en anglais.
FIG_EN = os.environ.get("FIG_LANG", "fr") == "en"
SUFFIX = "_en" if FIG_EN else ""


def tr(fr, en):
    return en if FIG_EN else fr

ROOT = Path(__file__).resolve().parents[1]
INF = ROOT.parent / "inference" / "results"
DIRS = {"PMMH": INF / "svjl_real", "A-PMMH": INF / "svjl_real_adaptive"}
BURN = {"PMMH": 1000, "A-PMMH": 2000}
PRIORS = {"paper": "prior de l'article", "vague": "prior vague"}
RES, FIG = ROOT / "results", ROOT / "figures"
TAUS = (0.05, 0.01)
M, N, SEED = 40, 1000, 20261208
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
COLORS = {"A-PMMH": "#2a78d6", "PMMH": "#7fb2ec", "GARCH(1,1) normal": "#eb6834", "GARCH(1,1) Student": "#a8559a"}
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "font.size": 9, "legend.frameon": False,
})


def load_runs(method, prior):
    files = sorted(DIRS[method].glob(f"SP500_{prior}_N*_run*.pkl"))
    return [pickle.load(open(f, "rb")) for f in files]


def row(method, prior, tau, hits):
    hits = np.asarray(hits, dtype=bool)
    out = {"méthode": method, "prior": prior, "tau": tau, **kupiec_test(int(hits.sum()), len(hits), tau)}
    out.update(christoffersen_test(hits, tau))
    return out


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    runs = {(m, p): load_runs(m, p) for m in DIRS for p in PRIORS}
    print("runs :", {f"{m} / {p}": len(v) for (m, p), v in runs.items()}, flush=True)
    missing = [f"{DIRS[m].name}/SP500_{p}_N*_run*.pkl" for (m, p), v in runs.items() if not v]
    if missing:
        raise SystemExit("Runs PMMH manquants (zips du Drive à dézipper dans src/svvar/inference/results/) : "
                         + ", ".join(missing))

    rng = np.random.default_rng(SEED)
    y = load_returns("SP500")
    yv = y.to_numpy()

    rows, per_run = [], []
    for (method, prior), rs in runs.items():
        pit = sv_pit_posterior(yv, posterior_draws(rs, BURN[method], M, rng), N=N, rng=rng)
        rows += [row(method, prior, tau, pit < tau) for tau in TAUS]
        for k, r in enumerate(rs):
            p = sv_pit_posterior(yv, posterior_draws([r], BURN[method], M_RUN, rng), N=N_RUN, rng=rng)
            per_run += [{"méthode": method, "prior": prior, "run": k, "tau": tau, "N": int((p < tau).sum()),
                         "T": len(p), "N/T": float((p < tau).mean())} for tau in TAUS]
        print(f"{method} / {prior} : fait", flush=True)
    for name, dist in (("GARCH(1,1) normal", "normal"), ("GARCH(1,1) Student", "t")):
        v = garch_var_insample(y, TAUS, dist=dist)
        rows += [row(name, "-", tau, yv < v[tau].to_numpy()) for tau in TAUS]

    table = pd.DataFrame(rows)
    cols = ["méthode", "prior", "tau", "N", "T", "N/T", "LR", "p_value", "n11", "LR_ind", "p_ind", "LR_cc", "p_cc"]
    table = table[cols]
    per_run = pd.DataFrame(per_run)
    table.round(4).to_csv(RES / "d_var_table2.csv", index=False)
    per_run.round(5).to_csv(RES / "d_var_table2_runs.csv", index=False)

    # format de l'article : lignes = tau x prior, colonnes = méthode x (N, N/T, LR, p-value)
    wide = []
    for tau in TAUS:
        for prior in PRIORS:
            r = {"tau": tau, "prior": PRIORS[prior]}
            for method in ("A-PMMH", "PMMH", "GARCH(1,1) normal"):
                s = table[(table["méthode"] == method) & (table["tau"] == tau)
                          & (table["prior"] == (prior if method in DIRS else "-"))].iloc[0]
                for k in ("N", "N/T", "LR", "p_value"):
                    r[f"{method} {k}"] = s[k]
            wide.append(r)
    wide = pd.DataFrame(wide)
    wide.round(4).to_csv(RES / "d_var_table2_article_format.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))
        print(per_run.groupby(["méthode", "prior", "tau"])["N"].agg(["min", "median", "max"]))
        print(wide.round(4).to_string(index=False))

    # figure : taux d'exceptions / tau, points = ensemble des runs, petits points = chaque run
    T = len(y)
    labels = [(m, p) for p in PRIORS for m in DIRS] + [("GARCH(1,1) normal", "-"), ("GARCH(1,1) Student", "-")]
    fig, axes = plt.subplots(1, len(TAUS), figsize=(11, 3.8), sharey=True)
    for ax, tau in zip(axes, TAUS):
        lo, hi = stats.binom.ppf([0.025, 0.975], T, tau) / T
        ax.axvspan(100 * lo, 100 * hi, color="0.92", lw=0, zorder=0)
        ax.axvline(100 * tau, color=MUTED, ls="--", lw=0.8)
        ypos = np.arange(len(labels))[::-1]
        for yy, (m, p) in zip(ypos, labels):
            s = table[(table["méthode"] == m) & (table["prior"] == p) & (table["tau"] == tau)].iloc[0]
            ax.scatter(100 * s["N/T"], yy, s=40, color=COLORS[m], zorder=3)
            ax.annotate(f"{s['N']:.0f}", (100 * s["N/T"], yy), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            pr = per_run[(per_run["méthode"] == m) & (per_run["prior"] == p) & (per_run["tau"] == tau)]
            ax.scatter(100 * pr["N/T"], np.full(len(pr), yy - 0.25), s=9, color=COLORS[m], alpha=0.6, zorder=2)
        ax.set_yticks(ypos, [en_label(m) if p == "-" else f"{en_label(m)}, {en_label(PRIORS[p])}" for m, p in labels])
        ax.set_xlabel(tr("taux d'exceptions (%)", "exception rate (%)"))
        ax.set_title(f"tau = {tau:.0%} (T = {T})", loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle(tr(("S&P 500, VaR à 1 jour dans l'échantillon (notre tableau 2). Gris : zone d'acceptation de Kupiec à 95 %. "
                 "Nombre = exceptions ; petits points = chaque run PMMH séparément."), ("S&P 500, in-sample 1-day VaR (our Table 2). Grey: Kupiec 95% acceptance region. "
                 "Number = exceptions; small dots = each PMMH run separately.")), x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"d6_var_table2{SUFFIX}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
