"""Quantile d'un mélange de gaussiennes (calcul de la VaR pour le modèle SV à sauts).

Pour le modèle de l'article, conditionnellement à (h, mu), y suit
    (1 - w) N(mu, e^h) + w N(mu, e^h + sigma_J^2)
(éq. 3.8 et 3.18). Avec un filtre particulaire, la prédictive à un pas est un
mélange sur les particules, chacune donnant 2 composantes (saut / pas de saut),
d'où une fonction écrite pour K composantes quelconques.

Poids du saut w : l'éq. 3.18 utilise p_t de l'éq. 3.2, qui est calculé à partir
du y que l'on cherche justement à prévoir. Pour une prévision sans information
future, le poids honnête est lambda (probabilité a priori de saut). C'est le
choix par défaut ici, `jump_weight` permet d'en tester un autre.
À DISCUTER EN ÉQUIPE.

sigma_J est traité comme un écart-type (variance du saut = sigma_J^2), comme
dans l'éq. 2.9 et l'éq. 3.8 ; l'éq. 2.5 écrit N(0, sigma_J), probablement une coquille.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def _as_components(weights, means, sds):
    w = np.asarray(weights, dtype=float).ravel()
    m = np.asarray(means, dtype=float).ravel()
    s = np.asarray(sds, dtype=float).ravel()
    if not (w.shape == m.shape == s.shape):
        raise ValueError("weights, means et sds doivent avoir la même taille")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("poids négatifs ou tous nuls")
    if np.any(s <= 0):
        raise ValueError("les écarts-types doivent être > 0")
    keep = w > 0
    return w[keep] / w.sum(), m[keep], s[keep]


def mixture_cdf(x, weights, means, sds):
    """F(x) = sum_k w_k Phi((x - m_k) / s_k). `x` peut être un scalaire ou un tableau."""
    w, m, s = _as_components(weights, means, sds)
    x = np.asarray(x, dtype=float)
    return (w * stats.norm.cdf((x[..., None] - m) / s)).sum(axis=-1)


def mixture_quantile(tau: float, weights, means, sds, xtol: float = 1e-10) -> float:
    """Quantile d'ordre tau du mélange, par recherche de racine (brentq) sur la CDF."""
    if not 0 < tau < 1:
        raise ValueError("tau doit être dans ]0, 1[")
    w, m, s = _as_components(weights, means, sds)
    # Encadrement : le quantile du mélange est entre le plus petit et le plus grand
    # quantile d'ordre tau des composantes.
    q_comp = m + s * stats.norm.ppf(tau)
    lo, hi = q_comp.min(), q_comp.max()
    if hi - lo < 1e-12:
        return float(lo)
    f = lambda x: float((w * stats.norm.cdf((x - m) / s)).sum()) - tau
    return float(optimize.brentq(f, lo, hi, xtol=xtol))


def sv_jump_predictive_components(h, mu, lam: float, sigma_J: float, particle_weights=None, jump_weight=None):
    """Composantes (poids, moyennes, écarts-types) de la prédictive du modèle SV à sauts.

    h, mu : particules (même taille M) pour h_{t+1} et mu_{t+1} ;
    particle_weights : poids normalisés des particules (uniformes par défaut) ;
    jump_weight : poids du saut (lambda par défaut, voir docstring du module).
    Renvoie 2M composantes.
    """
    h = np.atleast_1d(np.asarray(h, dtype=float))
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    if h.shape != mu.shape:
        raise ValueError("h et mu doivent avoir la même taille")
    pw = np.full(h.size, 1.0 / h.size) if particle_weights is None else np.asarray(particle_weights, float)
    pw = pw / pw.sum()
    pj = lam if jump_weight is None else jump_weight
    pj = np.broadcast_to(np.asarray(pj, dtype=float), h.shape)
    var_no_jump = np.exp(h)
    weights = np.concatenate([pw * (1 - pj), pw * pj])
    means = np.concatenate([mu, mu])
    sds = np.sqrt(np.concatenate([var_no_jump, var_no_jump + sigma_J**2]))
    return weights, means, sds


def sv_jump_var(tau: float, h, mu, lam: float, sigma_J: float, particle_weights=None, jump_weight=None) -> float:
    """VaR_tau (quantile des rendements) à partir des particules prédites (h_{t+1}, mu_{t+1})."""
    return mixture_quantile(tau, *sv_jump_predictive_components(h, mu, lam, sigma_J, particle_weights, jump_weight))


def sv_var_from_filter(filter_output, index, tau: float, lam: float, sigma_J: float, jump_weight=None):
    """Série de VaR à un pas à partir de la sortie de `svvar.model.svjl.bootstrap_filter(..., store_predictive=True)`.

    Alignement (indexation Python) : la ligne t de pred_h / pred_mu / pred_W est le nuage
    p(x_t | y_0..y_{t-1}), enregistré AVANT d'utiliser y[t] ; elle sert donc à prévoir y[t].
    La dernière ligne (T) prévoit le jour suivant la fin de l'échantillon et n'est pas utilisée ici.

    index : index des T rendements (dates), pour pouvoir passer directement le résultat à `backtest`.
    """
    import pandas as pd

    T = len(index)
    ph, pm, pw = filter_output["pred_h"], filter_output["pred_mu"], filter_output["pred_W"]
    if ph.shape[0] != T + 1:
        raise ValueError(f"pred_h a {ph.shape[0]} lignes, attendu T+1 = {T + 1}")
    values = [sv_jump_var(tau, ph[t], pm[t], lam, sigma_J, particle_weights=pw[t], jump_weight=jump_weight)
              for t in range(T)]
    return pd.Series(values, index=index, name=f"VaR_{tau}")
