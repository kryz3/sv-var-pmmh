"""Proposition adaptative de l'article (éq. 3.14) - partie C.

q(.|Theta) = tau1 N(Theta, kappa1 Sigma1) + tau2 N(Theta, kappa2 Sigma2),
tau1 = 1 si i <= i0 (=1000), puis 0.05 ; kappa1 = 0.01/d, kappa2 = 5.6644/d (= 2.38^2 / d) ;
Sigma1 = identité, Sigma2 = covariance empirique des itérations passées (mise à jour récursive).
À brancher dans svvar.inference.pmmh via l'interface `proposal` : hériter de
svvar.inference.RandomWalk et surcharger sample(z, rng) -> z* et update(z) (z = état courant
sur l'échelle non contrainte, appelé après chaque itération ; tenir son propre compteur i).
"""
from __future__ import annotations

import numpy as np

from svvar.inference.pmmh import RandomWalk


class AdaptiveProposal(RandomWalk):
    """Mélange adaptatif à deux composantes, éq. 3.14 de l'article.

    Paramètres
    ----------
    d  : dimension de l'espace non contraint
    i0 : durée de la chauffe (défaut 1000 itérations)
    eps: régularisation ajoutée à la covariance empirique (défaut 1e-6)
    """

    def __init__(self, d: int, i0: int = 1000, eps: float = 1e-6) -> None:
        # initialise RandomWalk avec la matrice identité (utilisée pendant la chauffe)
        super().__init__(np.eye(d))
        self.d = d
        self.i0 = i0
        self.eps = eps

        # mise à jour récursive de Welford
        self._n = 0
        self._mean = np.zeros(d)
        self._S = np.zeros((d, d))   # somme des produits extérieurs centrés

        # Cholesky de Sigma2, mis en cache
        self._L2: np.ndarray | None = None
        self._dirty = True

        # constantes de mise à l'échelle (Gelman-Roberts-Gilks, 1996)
        self.kappa1 = 0.01 / d
        self.kappa2 = 5.6644 / d   # = 2.38^2 / d

    # ------------------------------------------------------------------
    # mise à jour récursive (Welford)
    # ------------------------------------------------------------------

    def update(self, z: np.ndarray) -> None:
        """Incorporer l'itéré courant z (accepté ou rejeté)."""
        self._n += 1
        old_mean = self._mean.copy()
        self._mean += (z - self._mean) / self._n
        self._S += np.outer(z - old_mean, z - self._mean)
        self._dirty = True

    # ------------------------------------------------------------------
    # interne
    # ------------------------------------------------------------------

    def _sigma2(self) -> np.ndarray:
        if self._n < 2:
            return np.eye(self.d)
        return self._S / (self._n - 1) + self.eps * np.eye(self.d)

    def _chol2(self) -> np.ndarray:
        if self._dirty:
            sigma = self._sigma2()
            try:
                self._L2 = np.linalg.cholesky(sigma)
            except np.linalg.LinAlgError:
                self._L2 = np.linalg.cholesky(sigma + 1e-3 * np.eye(self.d))
            self._dirty = False
        return self._L2  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # échantillonnage (surcharge de RandomWalk.sample)
    # ------------------------------------------------------------------

    def sample(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Proposer un nouveau point depuis z (échelle non contrainte).

        Pendant la chauffe (n < i0) : marche aléatoire isotrope (kappa1 * I).
        Après la chauffe              : mélange 5 % isotrope + 95 % adaptatif.
        """
        w = rng.standard_normal(self.d)

        if self._n < self.i0:
            return z + np.sqrt(self.kappa1) * w

        if rng.random() < 0.05:
            return z + np.sqrt(self.kappa1) * w

        return z + np.sqrt(self.kappa2) * self._chol2() @ rng.standard_normal(self.d)

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------

    @property
    def n_updates(self) -> int:
        return self._n

    @property
    def empirical_cov(self) -> np.ndarray:
        return self._sigma2()
