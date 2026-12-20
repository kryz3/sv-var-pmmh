"""Backtest de VaR : comptage des exceptions et test de Kupiec (POF).

Statistique de l'article (section 5, d'après Alexander 2009) :
    LR = -2 log[(1-tau)^(T-N) tau^N] + 2 log[(1-N/T)^(T-N) (N/T)^N]  ~  chi2(1) sous H0.
Les cas N = 0 et N = T sont gérés avec la convention 0 * log 0 = 0 (scipy.special.xlogy).

Complément (absent de l'article) : test d'indépendance de Christoffersen (1998). Kupiec ne regarde que
le nombre d'exceptions ; une VaR qui réagit trop lentement aux chocs donne des exceptions groupées,
ce que le test d'indépendance (chaîne de Markov d'ordre 1 sur les exceptions) détecte.
LR_cc = LR_pof + LR_ind ~ chi2(2) (couverture conditionnelle).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


def kupiec_test(n_exceptions: int, n_obs: int, tau: float) -> dict:
    N, T = int(n_exceptions), int(n_obs)
    if not 0 <= N <= T or T <= 0:
        raise ValueError(f"Il faut 0 <= N <= T et T > 0 (N={N}, T={T})")
    if not 0 < tau < 1:
        raise ValueError("tau doit être dans ]0, 1[")
    p_hat = N / T
    ll_h0 = xlogy(T - N, 1 - tau) + xlogy(N, tau)
    ll_h1 = xlogy(T - N, 1 - p_hat) + xlogy(N, p_hat)
    lr = max(0.0, float(-2.0 * (ll_h0 - ll_h1)))  # max() : arrondi numérique autour de 0
    return {"N": N, "T": T, "N/T": p_hat, "LR": lr, "p_value": float(stats.chi2.sf(lr, df=1))}


def christoffersen_test(hits, tau: float) -> dict:
    """Test d'indépendance et de couverture conditionnelle de Christoffersen (1998).

    hits : suite des exceptions, dates consécutives. Une valeur NaN marque une date sans VaR :
    elle est exclue du comptage, et les transitions qui la touchent sont ignorées (pas de faux
    « jours consécutifs » de part et d'autre d'un trou). Moins de 2 dates valides : NaN.
    """
    x = np.asarray(hits, dtype=float)
    ok = ~np.isnan(x)
    h = x == 1.0
    pair = ok[:-1] & ok[1:]
    a, b = h[:-1][pair], h[1:][pair]
    n00, n01 = int(np.sum(~a & ~b)), int(np.sum(~a & b))
    n10, n11 = int(np.sum(a & ~b)), int(np.sum(a & b))
    if n00 + n01 + n10 + n11 == 0:
        nan = float("nan")
        return {"n11": 0, "LR_ind": nan, "p_ind": nan, "LR_cc": nan, "p_cc": nan}
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    lr_ind = max(0.0, float(-2.0 * (ll0 - ll1)))
    lr_cc = kupiec_test(int(h[ok].sum()), int(ok.sum()), tau)["LR"] + lr_ind
    return {"n11": n11, "LR_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "LR_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))}


def backtest(returns: pd.Series, var: pd.Series, tau: float) -> dict:
    """Backtest d'une série de VaR indexée par date (n'importe quelle méthode : GARCH, PMMH...).

    Seules les dates présentes dans les deux séries (et non manquantes) sont utilisées.
    Exception à la date t  <=>  returns[t] < var[t].
    """
    full = pd.concat({"y": returns, "var": var}, axis=1, join="inner")
    valid = full.notna().all(axis=1).to_numpy()
    if not valid.any():
        raise ValueError("Aucune date commune entre rendements et VaR")
    # trous internes conservés en NaN pour que Christoffersen ne relie pas des dates non consécutives
    first, last = np.flatnonzero(valid)[[0, -1]]
    sub = full.iloc[first:last + 1]
    hits = np.where(sub.notna().all(axis=1), (sub["y"] < sub["var"]).astype(float), np.nan)
    ok = ~np.isnan(hits)
    out = kupiec_test(int(hits[ok].sum()), int(ok.sum()), tau)
    out.update(christoffersen_test(hits, tau))
    out["tau"] = tau
    return out


def backtest_table(returns: dict[str, pd.Series], var_by_method: dict[str, dict[str, pd.Series]], tau: float,
                   keys=("N", "T", "N/T", "LR", "p_value")) -> pd.DataFrame:
    """Tableau type « Table 2 » : lignes = séries, colonnes = (méthode, statistique).

    var_by_method[méthode][série] = série de VaR au niveau tau.
    """
    rows = {}
    for series_name, y in returns.items():
        row = {}
        for method, vars_ in var_by_method.items():
            if series_name not in vars_:
                continue
            res = backtest(y, vars_[series_name], tau)
            for k in keys:
                row[(method, k)] = res[k]
        rows[series_name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table
