"""VaR à h jours (section 5.2) : méthode « statique » de référence, éq. 5.1.

VaR_h,tau ≈ sqrt(h) * VaR_1,tau (rendements supposés i.i.d. normaux).
Cette règle suppose une moyenne nulle : on l'applique telle quelle, comme l'article.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hday_returns(returns: pd.Series, h: int = 10) -> pd.Series:
    """Rendement cumulé sur h jours, de t à t+h-1, daté en t (fenêtres qui se chevauchent).

    En log-rendements, c'est la somme des h rendements journaliers. Les fenêtres se
    chevauchent : les exceptions ne sont pas indépendantes, donc le test de Kupiec
    est approximatif ici (l'article ne précise pas son choix).
    """
    return returns[::-1].rolling(h).sum()[::-1].dropna()


def static_hday_var(var_1day: pd.Series | pd.DataFrame, h: int = 10):
    """Éq. 5.1 : VaR à h jours = sqrt(h) * VaR à 1 jour (prévue en t pour la période t..t+h-1)."""
    return np.sqrt(h) * var_1day
