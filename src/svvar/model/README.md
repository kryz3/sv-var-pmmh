# Phase 1 (personne A) : simulateur et bootstrap filter

Modèle SV avec levier, sauts et moyenne conditionnelle latente (Yang et al., 2017, éq. 2.1 à 2.9).
Code en numpy pur, vectorisé sur les particules. Il ne dépend pas de `particles`, sauf pour le script de recoupement.

```
svjl/model.py        paramètres, simulateur, briques du modèle (densité d'obs., tirage de eps_t | y_t, transition)
svjl/bootstrap.py    bootstrap filter (SIR), estimateur de log-vraisemblance, sorties pour la VaR
experiments/phase1.py              expériences E1 à E5 -> figures/ et results/phase1_summary.json
experiments/crosscheck_particles.py  recoupement avec particles.StochVol (cas réduit)
```

Reproduire : `python experiments/phase1.py` (≈ 4 min sur 2 cœurs).

## Conventions (à partager avec B, C et D)

**Temps** (t = 1..T) :

$$y_t = \mu_t + \varepsilon_t e^{h_t/2} + J_t \Delta_t,\qquad h_{t+1} = \theta + \varphi(h_t-\theta) + \sigma_\eta(\rho\,\varepsilon_t + \sqrt{1-\rho^2}\,\xi_t),\qquad \mu_{t+1} = \alpha + \beta(\mu_t-\alpha) + \sigma_\zeta \zeta_t$$

avec $h_1$ et $\mu_1$ tirés selon leurs lois stationnaires, $J_t \sim \mathcal B(\lambda)$ et $\Delta_t \sim \mathcal N(0,\sigma_J^2)$ ($\sigma_J$ est un **écart-type**).

**Vecteur de paramètres** (ordre de l'article, `PARAM_NAMES`) :
`(lam, sigma_J, theta, phi, sigma_eta, rho, alpha, beta, sigma_zeta)`.
Toutes les fonctions acceptent un `SVParams`, un `dict` ou un `np.array` dans cet ordre.

### Pour B et C (PMMH)
```python
from svjl import loglik, SVParams
ll = loglik(theta_array, y, N=1000, rng=seed)   # log L_hat(theta) ; -inf hors du support
```
* $\hat L$ est sans biais (et non $\log \hat L$). Il faut **garder** la valeur courante de $\log \hat L$ : on ne la ré-estime jamais au point courant.
* Hors du support ($|\varphi|\ge1$, $|\rho|\ge1$, $|\beta|\ge1$, écarts-types $\le 0$, $\lambda\notin[0,1)$), `loglik` renvoie `-inf`, donc la proposition est rejetée automatiquement.
* Coût : ≈ 0,14 s par évaluation pour N=1000 et T=1000 ; ≈ 0,3 s attendu pour T≈2100 (données réelles).

### Pour D (VaR)
```python
o = bootstrap_filter(y, theta, N=2000, store_predictive=True)
o.pred_h[t], o.pred_mu[t], o.pred_W[t]   # nuage prédictif p(h, mu | y_{1:t}) pour prédire y_{t+1} (index 0-based)
o.pit                                     # u_t = P_hat(Y_t <= y_t | y_{1:t-1})
```
La loi prédictive de $y_{t+1}$ est le mélange $\sum_n W^n[(1-\lambda)\,\mathcal N(\mu^n, e^{h^n}) + \lambda\,\mathcal N(\mu^n, e^{h^n}+\sigma_J^2)]$. La VaR est son quantile $\tau$ ; `svjl.obs_cdf` donne la CDF d'une composante.

## Point méthodologique : pourquoi c'est bien un bootstrap filter

Avec le levier, $h_{t+1}$ dépend de $\varepsilon_t$, qui est (presque) une fonction de $(y_t, h_t, \mu_t)$. On factorise donc

$$p(y_t, x_{t+1}\mid x_t) = \underbrace{f(y_t\mid h_t,\mu_t)}_{\text{poids (3.8)}}\;\underbrace{p(x_{t+1}\mid x_t, y_t)}_{\text{tirer }\varepsilon_t\text{ selon (3.7), puis (2.7)}}$$

La transition « sachant $y_t$ » sert de proposition et le mélange gaussien à 2 composantes sert de poids. C'est l'Algorithme 1 de l'article. L'ordre exact est : poids, puis rééchantillonnage, puis propagation.

Choix par défaut : rééchantillonnage **systématique** quand ESS < N/2. L'article rééchantillonne à chaque pas (multinomial).

## Résultats (données simulées, paramètres de la Section 4, T = 1000)

| Test | Résultat |
|---|---|
| Kalman exact (cas $\lambda=0$, $\sigma_\eta\approx0$ : modèle linéaire gaussien) | moyenne de $\log\hat L$ − exact = −0,05 (é.-t. 0,39) ; biais négatif attendu ≈ −Var/2 |
| Recoupement `particles.StochVol` (cas réduit) | −1598,27 contre −1598,37, écart 0,10 < 2 é.-t. (0,16) |
| PIT de la prédictive à un pas (T = 5000, vraie θ) | KS p = 0,66 ; Ljung-Box p = 0,74 ; fréquences $u_t<5\%$ : 5,06 %, $u_t<1\%$ : 1,38 % |
| Couverture de l'IC filtrant 90 % de $h_t$ | 90,5 % (N=1000, 10 runs) |
| RMSE de $E[h_t\mid y_{1:t}]$ | 0,51 contre 1,05 pour la constante $\theta$ ; corrélation de la vol. vraie/filtrée 0,85 |

**Variance de $\log\hat L$ (100 runs) :**

| N | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|---|
| vraie θ | 16,6 | 6,6 | 5,2 | 1,74 | **0,88** | 0,40 | 0,19 |
| θ éloigné | 8,2 | 5,0 | 1,9 | 0,90 | 0,39 | 0,26 | 0,12 |
| temps (s) | 0,06 | 0,06 | 0,08 | 0,10 | 0,14 | 0,23 | 0,45 |

* La décroissance suit bien $1/N$. Avec **N ≈ 1000, on a Var ≈ 1** pour T = 1000, ce qui est la cible usuelle pour PMMH (Doucet et al., 2015). Pour T ≈ 2100 (données réelles), la variance croît à peu près linéairement en T : prévoir **N ≈ 2000**.
* Le log de la moyenne empirique de $\hat L$ ne dérive pas avec N (−1465,4 ± 0,6 de N=200 à 5000). C'est cohérent avec l'absence de biais.
* Schéma de rééchantillonnage (N = 1000) : é.-t. de $\log\hat L$ de 0,87 (systématique, à chaque pas), 0,93 (systématique, ESS<N/2), 1,07 (multinomial, ESS<N/2) et **1,58 (multinomial à chaque pas, comme dans l'article)**. Ce dernier choix multiplie la variance par 3 environ.

**Profils de vraisemblance (E5), message pour B et C :**
$\varphi, \sigma_\eta, \rho, \beta, \sigma_\zeta$ sont bien identifiés, avec des pics nets près de la vraie valeur.
$\theta$ et $\alpha$ le sont moyennement.
**$\lambda$ et $\sigma_J$ sont quasi plats** : il n'y a qu'environ 10 sauts dans T=1000, et avec $\sigma_J=2$ pour une volatilité ≈ 1 ils sont peu visibles. Le filtre ne leur attribue qu'une probabilité de 0,01 à 0,17. Le filtre « sans saut » n'est d'ailleurs pas rejeté par le PIT. Leur postérieure sera donc dominée par les priors (Beta(2,40) et IG(2.5, 0.05)), et le mélange de PMMH sur ces deux paramètres sera lent. Il faut travailler sur l'échelle log ou logit.

**Remarque sur les paramètres de l'article :** avec $\beta=0{,}95$ et $\sigma_\zeta=0{,}1$, l'écart-type stationnaire de $\mu_t$ vaut 0,32 pour des rendements d'écart-type ≈ 1,5. C'est énorme pour une « moyenne conditionnelle » de rendements journaliers (en %). Sur données réelles, on doit s'attendre à un $\sigma_\zeta$ beaucoup plus petit. Il faudra donc vérifier que $y$ est bien en pourcentage (rendements × 100), sinon $\theta \approx 0{,}08$ n'a pas de sens.

## Données réelles : volatilité filtrée du S&P 500

Script : `python src/svvar/model/experiments/a_real_volatility.py --series SP500` (≈ 2 min).
Il prend les tirages PMMH de B (`inference/results/svjl_real/*.pkl`, 50 tirages après burn-in, mélangés entre runs)
s'ils sont présents. Sinon, il utilise les médianes a posteriori de `svjl_real_SP500_summary.csv` en plug-in, avec 10 runs du filtre.

Résultats (50 tirages a posteriori par prior, N = 2000, T = 2378, burn-in 1500 ; les runs `train1000` du hors-échantillon sont exclus) :
* La volatilité filtrée suit bien les crises : faillite de Lehman (sept. 2008, ≈ 5 % par jour), flash crash (mai 2010), dégradation de la dette US (août 2011).
* La corrélation avec le GARCH(1,1) est de 0,94. Le SVJL réagit plus vite et redescend plus bas en période calme. La corrélation avec $|y_t|$ est de 0,65 pour le SVJL, contre 0,55 pour le GARCH.
* Les deux priors sur $\sigma_J$ donnent des volatilités presque identiques.
* **Incertitude sur θ contre bruit Monte Carlo :** l'é.-t. de la volatilité filtrée entre tirages de θ vaut ≈ 0,04 point. C'est environ 7 fois l'é.-t. entre runs du filtre à θ fixé (≈ 0,006), mais cela reste faible devant le niveau de la volatilité (≈ 1 %). L'é.-t. de $\log\hat L$ entre tirages vaut 3 à 4,5, contre 0,32 entre runs à θ fixé.
* La plus forte probabilité de saut tombe le 27/02/2007, jour du krach de Shanghai : une baisse brutale en période de faible volatilité. Elle vaut ≈ 0,67 avec le prior de l'article et ≈ 0,95 avec le prior vague, contre ≈ 0,95 en plug-in. Intégrer l'incertitude sur $\lambda$ et $\sigma_J$ rend le modèle moins catégorique sur les sauts, ce qui est cohérent avec leur faible identifiabilité.

## Figures
* `E1_simulated_data.png` : données simulées
* `E2_filter_tracking.png` : $h_t$ et $\mu_t$ vrais contre filtrés (IC 90 %, 10 runs), détection des sauts
* `E3_loglik_variance.png`, `E3b_resampling_schemes.png` : variance de $\log\hat L$ selon N, temps de calcul, schémas de rééchantillonnage
* `E4_correctness_checks.png` : PIT, QQ-plot, comparaison au Kalman exact
* `E5_loglik_profiles.png` : profils de log-vraisemblance
* `A_real_SP500_volatility.png` : volatilité filtrée du S&P 500, comparaison au GARCH, probabilités de saut

Sources : algorithme d'après Yang et al. (2017, Algorithme 1) ; rééchantillonnage systématique et recoupement d'après `particles` (N. Chopin, https://github.com/nchopin/particles).
