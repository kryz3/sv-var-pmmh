"""Pipeline VaR complet avec le GARCH(1,1), sans attendre le PMMH.

Usage (depuis la racine du projet, après `pip install -e .`) :
    python scripts/run_garch_var.py [--refresh] [--common-dates]

Sorties dans results/ (non versionné, à régénérer) :
    data_summary.csv, garch_backtest_1day.csv, garch_backtest_10day_static.csv,
    var_1day_<série>.csv, var_1day_<série>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from svvar.risk import (
    RETURN_SCALE,
    backtest_table,
    garch_var_insample,
    garch_var_rolling,
    hday_returns,
    load_all_returns,
    static_hday_var,
)
from svvar.risk.data import FX, STOCKS

TAUS = (0.05, 0.01)
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="retélécharger les données")
    ap.add_argument("--common-dates", action="store_true", help="dates communes aux 3 indices")
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--refit-every", type=int, default=20)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", None, "display.precision", 4)

    returns = load_all_returns(refresh=args.refresh, common_stock_dates=args.common_dates)
    summary = pd.DataFrame(
        {n: {"T": len(r), "début": r.index[0].date(), "fin": r.index[-1].date(),
             "moyenne": r.mean(), "écart-type": r.std(), "min": r.min(), "max": r.max()}
         for n, r in returns.items()}
    ).T
    print(f"Rendements x{RETURN_SCALE:g} (en %). Article : T = 2115 (indices), 2372 (change).")
    print(summary, "\n")
    summary.to_csv(RESULTS / "data_summary.csv")

    insample, rolling = {}, {}
    for name, y in returns.items():
        insample[name] = garch_var_insample(y, TAUS)
        rolling[name] = garch_var_rolling(y, TAUS, window=args.window, refit_every=args.refit_every)
        pd.concat({"y": y, "insample": insample[name], "rolling": rolling[name]}, axis=1).to_csv(
            RESULTS / f"var_1day_{name}.csv")
        plot_var(name, y, insample[name], rolling[name])

    # --- VaR à 1 jour (comme la Table 2 de l'article, étendue aux 5 séries) ---
    tables = []
    for tau in TAUS:
        t = backtest_table(
            returns,
            {
                "GARCH in-sample": {n: v[tau] for n, v in insample.items()},
                f"GARCH glissant (fenêtre {args.window})": {n: v[tau] for n, v in rolling.items()},
            },
            tau,
        )
        t.insert(0, ("", "tau"), tau)
        tables.append(t)
        print(f"=== VaR 1 jour, tau = {tau} ===")
        print(t.drop(columns=("", "tau")), "\n")
    pd.concat(tables).to_csv(RESULTS / "garch_backtest_1day.csv")
    print("NB : « in-sample » = paramètres estimés sur tout l'échantillon (comme semble le faire "
          "l'article) ; « glissant » = vraie prévision, backtest sur les dates après la 1re fenêtre.\n")

    # --- VaR à 10 jours, méthode statique (section 5.2), change ---
    tables = []
    for tau in TAUS:
        rets10 = {n: hday_returns(returns[n], 10) for n in FX}
        t = backtest_table(
            rets10,
            {
                "statique sqrt(10) x GARCH in-sample": {n: static_hday_var(insample[n][tau]) for n in FX},
                "statique sqrt(10) x GARCH glissant": {n: static_hday_var(rolling[n][tau]) for n in FX},
            },
            tau,
        )
        t.insert(0, ("", "tau"), tau)
        tables.append(t)
        print(f"=== VaR 10 jours (statique), change, tau = {tau} ===")
        print(t.drop(columns=("", "tau")), "\n")
    pd.concat(tables).to_csv(RESULTS / "garch_backtest_10day_static.csv")
    print("NB : rendements à 10 jours avec chevauchement -> exceptions dépendantes, Kupiec approximatif.")
    print(f"Résultats écrits dans {RESULTS}")


def plot_var(name, y, ins, rol):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(y.index, y, s=2, color="0.5", label="rendement (%)")
    for tau, ls in zip(TAUS, ("-", "--")):
        ax.plot(ins.index, ins[tau], ls, color="C0", lw=0.8, label=f"GARCH in-sample, tau={tau}")
        ax.plot(rol.index, rol[tau], ls, color="C1", lw=0.8, label=f"GARCH glissant, tau={tau}")
    ax.set_title(f"VaR à 1 jour - {name}")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / f"var_1day_{name}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
