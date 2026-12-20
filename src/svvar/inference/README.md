# Phase 1 (personne B) : moteur PMMH non adaptatif

Moteur Metropolis-Hastings / PMMH générique (Algorithme 2 de l'article), priors de la section 4,
reparamétrisation vers R⁹ et diagnostics. Validé sur un modèle linéaire gaussien où le filtre de
Kalman donne la vraisemblance exacte, puis branché sur le filtre de A.

```
priors.py        ParamSpace, priors de l'article (paper_prior), transformations + jacobiens
pmmh.py          pmmh(), RandomWalk, tuned_pmmh() (pilote puis covariance fixe), FilterLoglik (pont vers A)
diagnostics.py   IACT (Geyer), ESS, ESS/s, summary(), across_runs(), loglik_variance(), plot_traces()
lgss.py          modèle linéaire gaussien de validation : simulateur, Kalman exact, bootstrap filter
experiments/     b_lgss_validation.py (calculs, ≈ 15 min sur 2 cœurs) puis b_lgss_figures.py -> figures/
```

Reproduire : `python src/svvar/inference/experiments/b_lgss_validation.py && python src/svvar/inference/experiments/b_lgss_figures.py`.

## Utilisation (pour A + B en phase 2, et pour C)

```python
import numpy as np
from svvar.model import svjl
from svvar.inference import paper_prior, FilterLoglik, RandomWalk, pmmh, tuned_pmmh, summary

y = svjl.simulate(svjl.PAPER_PARAMS, 1000, rng=1)["y"]
prior = paper_prior()                       # ordre PARAM_NAMES de A
loglik = FilterLoglik(y, N=1000)            # appelle svjl.loglik(theta, y, N, rng)
rng = np.random.default_rng(0)

res = tuned_pmmh(loglik, prior, svjl.PAPER_PARAMS.to_array(), n_pilot=1000, n_iter=3000, rng=rng)
summary(res, burn=500, truth=svjl.PAPER_PARAMS.to_array())
```

**Interface :** `pmmh(loglik_fn, prior, theta0, n_iter, proposal, rng) -> PMMHResult`

* `loglik_fn(theta, rng)` reçoit θ sur l'échelle **naturelle**, dans l'ordre `PARAM_NAMES`, et renvoie
  une estimation de log p(y | θ) dont l'exponentielle est sans biais. Elle peut renvoyer `-inf`.
* `prior` est un `ParamSpace`. La chaîne se déplace sur z ∈ R⁹ et θ = g(z) : logit pour `lam, phi, beta`,
  tanh pour `rho`, log pour les écarts-types, identité pour `theta, alpha`. La densité en z inclut le jacobien.
* `proposal` a deux méthodes, toutes deux sur l'échelle z : `sample(z, rng) -> z*` et `update(z)`.
  `update` est appelée après chaque itération avec l'état courant. **Pour C** : hériter de `RandomWalk`,
  surcharger `sample` et `update` (garder son propre compteur d'itérations). Le moteur ne change pas.
* `PMMHResult` : `.theta` (n_iter+1, 9), `.z`, `.loglik`, `.accepted`, `.acc_rate`, `.elapsed`, `.samples(burn)`.
* La log-vraisemblance estimée de l'état courant est **stockée, jamais recalculée** (testé dans
  `test_current_loglik_is_never_recomputed`).

**Priors.** N(m, v) est lu comme une variance. Le prior IG(2.5, 0.05) sur σ_J² a une moyenne d'environ 0,03,
alors que la valeur de simulation est σ_J² = 4 ; combiné aux profils plats de A pour λ et σ_J, la postérieure
de ces deux paramètres sera dictée par le prior. `paper_prior(sigma_J_prior=(forme, échelle))` permet d'en tester un autre.

## Validation sur modèle linéaire gaussien

x_t = φ x_{t−1} + σ η_t, y_t = x_t + τ ε_t, T = 300, (φ, σ, τ) = (0,9 ; 0,5 ; 0,8).
Référence : MH exact avec la vraisemblance de Kalman (50 000 itérations), moyennes a posteriori (0,889 ; 0,530 ; 0,792).

| N particules | Var(log L̂) | acceptation | IACT médian (φ) | é.-t. des moyennes de φ sur 10 runs |
|---|---|---|---|---|
| 50 | ≈ 6 | 5 % | 178 | 0,011 |
| 200 | ≈ 1,25 | 18 % | 22 | 0,003 |
| 400 | ≈ 0,8 | 23 % | 18 | 0,003 |

* Pour tout N, le PMMH retrouve la postérieure exacte (`b2`). Un petit N ne biaise rien, il dégrade le mélange.
* Var(log L̂) décroît en 1/N (`b4`).
* Avec un bruit synthétique log L̂ = log L + s ξ − s²/2 (Ĺ sans biais), le coût par unité d'ESS
  (≈ IACT / s²) est minimal pour s ≈ 1–1,5 (`b3`), conformément à Doucet et al. (2015).
  Avec les chiffres de A (Var ≈ 1 pour N = 1000 et T = 1000), cela donne **N ≈ 1000 sur simulé, ≈ 2000 sur réel**.
* Ré-estimer la vraisemblance de l'état courant à chaque itération (« MCWM ») donne une postérieure fausse (`b5`).

## Tests

`tests/test_inference_priors.py` : transformations et jacobiens (différences finies), ordre des paramètres = `PARAM_NAMES`.
`tests/test_inference_pmmh.py` : Kalman = densité gaussienne exacte, bootstrap filter ≈ Kalman, PMMH sur un cas
conjugué (postérieure IG connue) sans bruit et avec bruit, log L̂ courant jamais recalculé, hook `update`.
`tests/test_integration_filter_pmmh.py` : PMMH branché sur `svjl.loglik` (A).

## Figures
* `b1_traces.png` : traces du PMMH (N = 400) démarré loin de la postérieure
* `b2_posteriors_vs_exact.png` : postérieure PMMH vs exacte ; dispersion des moyennes sur 10 runs selon N
* `b3_noise_sweep.png` : acceptation, IACT et coût relatif selon s = é.-t.(log L̂)
* `b4_var_loglik_vs_N.png` : Var(log L̂) selon N
* `b5_stored_vs_recomputed.png` : estimation stockée vs ré-estimée

Références : Andrieu, Doucet & Holenstein (2010) ; Andrieu & Roberts (2009) ; Doucet, Pitt, Deligiannidis & Kohn (2015) ;
Roberts & Rosenthal (2001) ; Geyer (1992) pour l'IACT ; Chopin & Papaspiliopoulos (2020).

# Phase 2 (A + B) : PMMH non adaptatif sur données simulées

Données : `src/svvar/model/results/simulated_data.npz` (A), T = 1000, vrais paramètres = `PAPER_PARAMS`.
La série ne contient que **4 sauts**, tous petits (|Δ| ≤ 1,9).
Réglages : N = 500 particules (Var(log L̂) ≈ 0,6–1,7 au vrai θ), pilote de 1000 itérations à marche isotrope,
puis 3000 itérations avec covariance 2,38²/9 × Cov(pilote) ; burn-in de 500 ; 10 runs indépendants par prior,
chacun démarré d'une perturbation aléatoire de la vérité. Environ 8 min par run.
Deux priors sur σ_J² : celui de l'article IG(2,5 ; 0,05) et un prior vague IG(2 ; 1).

```
python src/svvar/inference/experiments/b_svjl_simulated.py --runs 10 --N 500   # reprend là où il s'est arrêté
python src/svvar/inference/experiments/b_svjl_figures.py
```

| paramètre | vrai | moyenne (article) | IC 90 % (article) | moyenne (vague) | IC 90 % (vague) | é.-t. entre runs (vague) | IACT médian |
|---|---|---|---|---|---|---|---|
| λ | 0,010 | 0,039 | [0,002 ; 0,095] | 0,038 | [0,008 ; 0,087] | 0,011 | 190–300 |
| σ_J | 2,0 | **0,18** | [0,10 ; 0,30] | **0,69** | [0,44 ; 1,08] | 0,038 | 80–115 |
| θ | 0,08 | −0,22 | [−0,79 ; 0,30] | −0,25 | [−0,81 ; 0,26] | 0,073 | 115–155 |
| φ | 0,975 | 0,968 | [0,949 ; 0,987] | 0,970 | [0,952 ; 0,984] | 0,003 | 100–140 |
| σ_η | 0,20 | 0,28 | [0,22 ; 0,34] | 0,28 | [0,22 ; 0,34] | 0,009 | 80 |
| ρ | −0,30 | −0,17 | [−0,38 ; 0,05] | −0,18 | [−0,40 ; 0,06] | 0,026 | 60–75 |
| α | 0,001 | 0,077 | [−0,05 ; 0,20] | 0,084 | [−0,04 ; 0,21] | 0,020 | 50–60 |
| β | 0,95 | 0,931 | [0,895 ; 0,960] | 0,930 | [0,892 ; 0,962] | 0,006 | 105–120 |
| σ_ζ | 0,10 | 0,14 | [0,11 ; 0,18] | 0,14 | [0,11 ; 0,18] | 0,006 | 70–75 |

Acceptation : 17–18 % en moyenne (12–22 % selon les runs). Tableau complet : `results/svjl_sim_summary.csv`.

**Conclusions**

1. **Le prior de l'article sur σ_J² détermine la postérieure de σ_J** (`b7`) : elle se superpose au prior,
   autour de 0,18. Avec le prior vague, elle remonte à 0,7 mais n'atteint pas 2 : les 4 sauts réalisés ont une
   taille typique d'environ 1,3, et la série ne contient pas l'information « σ_J = 2 ». Les sauts sont faiblement
   identifiables pour T = 1000 et λ = 0,01. λ est surestimé (≈ 0,04) sous les deux priors : le modèle remplace
   quelques gros sauts par davantage de petits.
2. Les autres paramètres ne dépendent pas du prior sur σ_J. φ, β, ρ, θ et α : vraie valeur dans l'IC 90 %.
3. σ_η et σ_ζ sont surestimés (IC 90 % excluant la vraie valeur). **Ce n'est pas un échec du sampler** :
   les chocs réalisés ont bien des é.-t. de 0,203 et 0,102 (le simulateur est correct), et log L̂ vaut −1461,3
   à la moyenne a posteriori contre −1465,7 aux vrais paramètres (15 répétitions, N = 2000). Les données
   préfèrent cette zone. Un écart d'environ 4,3 est typique avec 9 paramètres (χ²₉/2, moyenne 4,5) : c'est un effet
   de réalisation. Pour trancher, il faudrait mesurer la couverture des IC sur plusieurs jeux simulés.
4. **3000 itérations sont trop peu** (c'est le budget de l'article) : avec des IACT de 50 à 300, un run donne
   10 à 50 tirages effectifs. L'erreur Monte Carlo est visible sur θ (é.-t. entre runs 0,14 avec le prior de
   l'article, contre 0,30 d'é.-t. a posteriori) et sur λ, dont la trace dérive encore lentement (`b6`).
   C'est l'argument pour la proposition adaptative (C) : la comparer sur ces mêmes données, à budget égal.

Figures : `b6_svjl_traces_{paper,vague}.png`, `b7_svjl_posteriors.png`, `b8_svjl_run_means.png`.

# Phase 3 (B) : PMMH non adaptatif sur données réelles (S&P 500)

Données : `svvar.risk.data.load_returns("SP500")` (D), y = 100 × log-rendements, du 21/07/2005 au 31/12/2014,
T = 2378 (moyenne 0,022, é.-t. 1,32, min −9,5, max 11,0).

**Choix de N.** Un pilote (prior vague, N = 500, 1000 itérations) donne une estimation du mode. Var(log L̂) y vaut
1,11 pour N = 500, 0,45 pour N = 1000 et 0,30 pour N = 2000 (respectivement 207, 336 et 491 ms par évaluation).
N = 500 est dans la zone optimale de Doucet et al. (2015), Var ≈ 1–2. Au point de l'article, il faudrait
N = 1000 (Var 2,3 à N = 500), mais ce point est loin de la postérieure.

**Réglages.** Pilote de 1000 itérations à marche isotrope, puis 5000 itérations avec 2,38²/9 × Cov(pilote) ;
burn-in de 1000 ; 5 runs par prior, chacun démarré d'une perturbation aléatoire (0,3 sur l'échelle non contrainte)
du mode pilote. Environ 20 min par run.

```
python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --runs 5 --N 500 --pilot 1000 --iter 5000 --mode <pilote.pkl>
python src/svvar/inference/experiments/b_svjl_real_figures.py --series SP500 --burn 1000
```

| paramètre | moyenne (article) | IC 90 % (article) | moyenne (vague) | IC 90 % (vague) | é.-t. entre runs (vague) | ESS par run (vague) |
|---|---|---|---|---|---|---|
| λ | 0,062 | [0,011 ; 0,123] | 0,053 | [0,012 ; 0,119] | 0,027 | 14 |
| σ_J | 0,73 | [0,17 ; 1,16] | 1,00 | [0,70 ; 1,34] | 0,120 | 32 |
| θ | −0,45 | [−0,84 ; −0,10] | −0,48 | [−0,83 ; −0,14] | 0,065 | 30 |
| φ | 0,978 | [0,971 ; 0,985] | 0,978 | [0,971 ; 0,985] | 0,001 | 22 |
| σ_η | 0,247 | [0,211 ; 0,283] | 0,247 | [0,213 ; 0,279] | 0,007 | 49 |
| ρ | −0,84 | [−0,91 ; −0,76] | −0,85 | [−0,92 ; −0,78] | 0,012 | 30 |
| α | 0,041 | [0,014 ; 0,068] | 0,042 | [0,015 ; 0,068] | 0,002 | 48 |
| β | 0,61 | [0,50 ; 0,71] | 0,62 | [0,53 ; 0,71] | 0,027 | 43 |
| σ_ζ | 0,105 | [0,084 ; 0,132] | 0,105 | [0,083 ; 0,131] | 0,006 | 37 |

Acceptation : 25–35 %. Tableau complet : `results/svjl_real_SP500_summary.csv`.

**Conclusions**

1. **La partie volatilité est bien identifiée et ne dépend pas du prior sur σ_J** (`b10`, `b11`) : φ ≈ 0,978,
   σ_η ≈ 0,25, ρ ≈ −0,85, σ_ζ ≈ 0,10, avec une erreur Monte Carlo petite devant l'é.-t. a posteriori.
   Le levier est très fort (ρ ≈ −0,85, contre −0,3 dans la simulation de l'article) : c'est typique d'un indice actions sur une période
   qui inclut 2008. θ ≈ −0,45 est la moyenne de long terme de h, soit une volatilité journalière typique de
   exp(θ/2) ≈ 0,8 %. La moyenne conditionnelle μ_t est peu persistante (β ≈ 0,6) autour de α ≈ 0,04 % par jour.
2. **Contrairement aux données simulées, les données dominent le prior de l'article sur σ_J** : 4 runs sur 5
   donnent σ_J ≈ 0,8–0,95, loin du mode du prior (≈ 0,13). Les vrais gros chocs de 2008 portent l'information.
3. **Les sauts (λ, σ_J) mélangent mal et la postérieure est bimodale.** Un mode « sauts fréquents et moyens »
   (λ ≈ 0,06–0,08, σ_J ≈ 0,8–1) et un mode « sauts rares » (λ ≈ 0,013–0,018) coexistent. Le run 3 (prior de
   l'article) est resté dans le second, avec σ_J ≈ 0,21 (là où le prior le tire) et log L̂ environ 8 plus bas.
   Le run 1 (vague) y est resté avec σ_J ≈ 1,2. On voit sur `b9` que les chaînes font la transition rarement
   (vers 4500 itérations pour le run 0, prior de l'article). Avec des IACT de 100 à 500, un run fournit 10 à 30 tirages effectifs pour λ et σ_J :
   les moyennes a posteriori de ces deux paramètres sont imprécises, et l'é.-t. entre runs est du même ordre
   que l'é.-t. a posteriori.
4. Conséquences : (a) la proposition adaptative (C) et des runs plus longs sont nécessaires pour λ et σ_J ;
   (b) pour la VaR (D), le prior vague est préférable, car le prior de l'article peut coincer une chaîne dans le
   mode des petits sauts ; (c) poolés, les 10 runs donnent une postérieure raisonnable, mais un run isolé
   n'est pas fiable pour les sauts.

Figures : `b9_real_SP500_traces.png`, `b10_real_SP500_posteriors.png`, `b11_real_SP500_run_means.png`.

# Phase 3 bis (B + C) : PMMH adaptatif contre non adaptatif sur le S&P 500

```
python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --adaptive --runs 5 --N 500 --pilot 1000 --iter 5000 --mode <pilote.pkl>
python src/svvar/inference/experiments/b_svjl_real_adaptive_figures.py --series SP500
```

**Protocole.** Proposition adaptative de C (éq. 3.14, `AdaptiveProposal`, i0 = 1000). Pour chaque run k et chaque prior,
on reprend **la même graine et le même point de départ** que le run non adaptatif k de la phase 3, avec le même budget :
6000 appels au filtre (N = 500). On garde dans les deux cas les 4000 derniers tirages (non adaptatif : pilote de 1000 +
burn-in de 1000 ; adaptatif : burn-in de 2000). Comme le nombre d'appels au filtre est le même, on compare les ESS et non les
ESS par seconde : les deux séries de runs ont tourné sur des machines différentes (environ 20 et 30 min par run).
Fichiers `.pkl` : `results/svjl_real_adaptive/`, hors git (zip joint à la release [`v1.0-soutenance`](https://github.com/kryz3/HMMSMC/releases/tag/v1.0-soutenance)).

| | λ | σ_J | θ | φ | σ_η | ρ | α | β | σ_ζ |
|---|---|---|---|---|---|---|---|---|---|
| ESS adaptatif / non adaptatif, prior vague | 5,8 | 2,5 | 1,7 | 2,3 | 1,3 | 1,6 | 1,9 | 1,7 | 1,7 |
| ESS adaptatif / non adaptatif, prior article | 5,0 | 5,8 | 2,8 | 2,2 | 2,7 | 1,7 | 2,0 | 3,0 | 1,2 |

Rapports des ESS médians sur 5 runs. Tableau complet : `results/svjl_real_SP500_adaptive_summary.csv`.

| | non adaptatif, vague | adaptatif, vague | non adaptatif, article | adaptatif, article |
|---|---|---|---|---|
| moyenne a posteriori de λ (é.-t. entre runs) | 0,053 (0,027) | 0,076 (0,008) | 0,062 (0,025) | 0,091 (0,006) |
| moyenne a posteriori de σ_J (é.-t. entre runs) | 1,00 (0,12) | 0,95 (0,03) | 0,73 (0,30) | 0,86 (0,02) |
| runs coincés dans le mode « sauts rares » (λ < 0,03) | 1 / 5 | 0 / 5 | 1 / 5 | 0 / 5 |
| taux d'acceptation | 30 % | 15 % | 29 % | 14 % |

**Conclusions**

1. **L'adaptatif mélange nettement mieux, à budget égal** (`b12`) : ESS multiplié par 1,2 à 5,8 selon le paramètre,
   et surtout par 5 à 6 pour λ, le paramètre le plus difficile. C'est la conclusion de l'article, retrouvée sur données réelles.
2. **Il règle le problème des sauts de la phase 3** (`b13`) : aucun run adaptatif ne reste dans le mode « sauts rares »,
   et l'erreur Monte Carlo sur λ et σ_J est divisée par 3 à 15. Le mode des sauts rares (log L̂ environ 8 plus bas) était donc
   un piège pour la marche aléatoire à covariance fixe, pas une partie importante de la postérieure.
3. Conséquence : les moyennes a posteriori de λ montent (0,076 et 0,091 au lieu de 0,053 et 0,062), car les runs non adaptatifs
   coincés tiraient la moyenne vers le bas. Avec l'adaptatif, les deux priors sur σ_J donnent des résultats proches.
   La partie volatilité (φ, σ_η, ρ, β, σ_ζ) ne change pas.
4. L'acceptation est plus basse (14-15 %) mais l'efficacité meilleure. Explication probable, non vérifiée : la covariance
   empirique s'adapte pendant tout le run, alors que celle du non adaptatif est figée après un pilote de 1000 itérations
   qui n'a vu qu'une partie de la postérieure.
   Limite visible sur `b13` : la phase isotrope (κ₁ = 0,01/9) ne bouge presque pas, et une partie du burn-in sert à quitter le point de départ.
