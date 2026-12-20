"""VaR à un jour par GARCH(1,1) (référence de l'article, estimée par maximum de vraisemblance).

Deux variantes :
- garch_var_insample : paramètres estimés une seule fois sur tout l'échantillon, puis
  volatilité conditionnelle sigma_t | F_{t-1}. C'est ce que semble faire l'article
  (le T du backtest = tout l'échantillon), MAIS les paramètres utilisent des données futures.
- garch_var_rolling : vraie prévision hors échantillon (fenêtre glissante, réestimation
  tous les `refit_every` jours, récursion de la variance avec les paramètres figés).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model


def _fit(y: np.ndarray | pd.Series, dist: str):
    am = arch_model(y, mean="constant", vol="garch", p=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return am.fit(disp="off")


def _std_quantile(res, tau: float) -> float:
    """Quantile d'ordre tau de l'innovation standardisée (variance 1) du modèle ajusté."""
    dist = res.model.distribution
    names = dist.parameter_names()
    params = res.params[names].to_numpy() if names else None
    return float(dist.ppf(tau, params))


def _var_columns(mu, sigma, z_by_tau, index):
    return pd.DataFrame({tau: mu + sigma * z for tau, z in z_by_tau.items()}, index=index)


def garch_var_insample(returns: pd.Series, taus=(0.05, 0.01), dist: str = "normal") -> pd.DataFrame:
    """VaR_tau,t = mu + sigma_t * z_tau, paramètres estimés sur tout l'échantillon.

    Renvoie un DataFrame (index = dates, colonnes = tau).
    """
    res = _fit(returns, dist)
    sigma = np.asarray(res.conditional_volatility)
    z = {tau: _std_quantile(res, tau) for tau in taus}
    return _var_columns(float(res.params["mu"]), sigma, z, returns.index)


def garch_var_rolling(
    returns: pd.Series,
    taus=(0.05, 0.01),
    window: int = 1000,
    refit_every: int = 20,
    dist: str = "normal",
) -> pd.DataFrame:
    """Prévisions hors échantillon de la VaR à un jour.

    Pour chaque bloc [i, i + refit_every) : estimation sur y[i-window : i], puis
    sigma^2_{t+1} = omega + alpha (y_t - mu)^2 + beta sigma^2_t, la récursion
    démarrant au début de la fenêtre avec la variance empirique de la fenêtre.
    La VaR de la date t n'utilise donc que y_1, ..., y_{t-1}. Les `window`
    premières dates n'ont pas de prévision (NaN).
    """
    y = returns.to_numpy(dtype=float)
    T = len(y)
    if T <= window:
        raise ValueError(f"Série trop courte ({T}) pour une fenêtre de {window}")
    out = np.full((T, len(taus)), np.nan)
    for i in range(window, T, refit_every):
        res = _fit(y[i - window : i], dist)
        mu, omega = res.params["mu"], res.params["omega"]
        alpha, beta = res.params["alpha[1]"], res.params["beta[1]"]
        z = np.array([_std_quantile(res, tau) for tau in taus])
        stop = min(i + refit_every, T)
        eps2 = (y[i - window : stop] - mu) ** 2
        s2 = np.empty(stop - (i - window))
        s2[0] = eps2[:window].mean()
        for k in range(1, len(s2)):
            s2[k] = omega + alpha * eps2[k - 1] + beta * s2[k - 1]
        sig = np.sqrt(s2[window:])  # dates i .. stop-1
        out[i:stop] = mu + sig[:, None] * z[None, :]
    return pd.DataFrame(out, index=returns.index, columns=list(taus))
