"""VaR à un jour du modèle SV à sauts à partir des tirages a posteriori du PMMH.

Prédictive bayésienne : p(y_t | y_{1:t-1}) = E_post[ p(y_t | y_{1:t-1}, theta) ], approchée par le
mélange à poids égaux, sur M tirages a posteriori theta_m, des prédictives du filtre de A (chacune
étant elle-même un mélange de 2N gaussiennes, poids du saut = lambda_m).

- sv_pit_posterior : PIT_t = P(Y_t <= y_t | passé) sous ce mélange, soit la moyenne des PIT de chaque
  filtre. Il y a exception à la date t ssi PIT_t < tau, donc le backtest ne demande aucun calcul de quantile.
- sv_var_posterior : la série de VaR elle-même (quantile du mélange), utile pour les figures.

Paramètres figés : on peut passer une plage `start` pour ne prévoir qu'après une fenêtre
d'estimation ; le filtre tourne quand même depuis t = 0 pour que l'état soit à jour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import ndtr

from svvar.model import svjl


def posterior_draws(results, burn: int, m: int, rng) -> np.ndarray:
    """m tirages (sans remise) parmi les itérations post burn-in de plusieurs runs PMMH poolés."""
    x = np.concatenate([r.samples(burn) for r in results])
    return x[rng.choice(len(x), size=m, replace=False)]


def sv_pit_posterior(y, thetas, N: int = 1000, rng=None) -> np.ndarray:
    rng = np.random.default_rng(rng)
    y = np.asarray(y, dtype=float)
    pits = [svjl.bootstrap_filter(y, th, N=N, rng=rng)["pit"] for th in np.atleast_2d(thetas)]
    return np.mean(pits, axis=0)


def _clouds(y, thetas, N, rng):
    out = []
    for th in np.atleast_2d(thetas):
        p = svjl.as_params(th)
        o = svjl.bootstrap_filter(y, p, N=N, rng=rng, store=False, store_predictive=True)
        out.append((p.lam, p.sigma_J, o["pred_h"].astype(np.float32),
                    o["pred_mu"].astype(np.float32), o["pred_W"].astype(np.float32)))
    return out


def _quantiles_at(t, clouds, taus):
    M = len(clouds)
    w, m, s = [], [], []
    for lam, sJ, ph, pm, pw in clouds:
        h, mu, W = ph[t].astype(float), pm[t].astype(float), pw[t].astype(float) / M
        w += [W * (1 - lam), W * lam]
        m += [mu, mu]
        s += [np.exp(h / 2), np.sqrt(np.exp(h) + sJ ** 2)]
    w, m, s = np.concatenate(w), np.concatenate(m), np.concatenate(s)
    w /= w.sum()
    out = []
    for tau in taus:
        f = lambda x: float(w @ ndtr((x - m) / s)) - tau
        lo, hi = float((m - 12 * s).min()), float((m + 12 * s).max())
        out.append(optimize.brentq(f, lo, hi, xtol=1e-8))
    return out


def sv_var_posterior(y: pd.Series, thetas, taus=(0.05, 0.01), N: int = 1000, start: int = 0, rng=None) -> pd.DataFrame:
    """VaR_tau,t pour t >= start (NaN avant), sous la prédictive bayésienne. Colonnes = tau.

    Mémoire : les M nuages prédictifs sont gardés en float32, soit environ 12 * M * N * T octets
    (≈ 1,1 Go pour M = 40, N = 1000, T = 2378). La VaR peut donc différer du quantile exact en
    float64 de l'ordre de 1e-6 ; seules les dates où y_t est à cette distance de la VaR sont concernées.
    """
    taus = tuple(float(t) for t in taus)
    if not all(0.0 < t < 1.0 for t in taus):
        raise ValueError(f"tau doit être dans ]0, 1[ : {taus}")
    rng = np.random.default_rng(rng)
    clouds = _clouds(y.to_numpy(dtype=float), thetas, N, rng)
    out = np.full((len(y), len(taus)), np.nan)
    for t in range(start, len(y)):
        out[t] = _quantiles_at(t, clouds, taus)
    return pd.DataFrame(out, index=y.index, columns=list(taus))
