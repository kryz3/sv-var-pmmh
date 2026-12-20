# Partie D : données et VaR

## Lancer

```bash
pytest tests/test_risk_*.py
python scripts/run_garch_var.py   # -> results/
```
Options du script : `--refresh` (retélécharger), `--common-dates` (dates communes aux 3 indices),
`--window`, `--refit-every`.

## Contenu de `src/svvar/risk/`

| Fichier | Rôle |
|---|---|
| `data.py` | téléchargement (Yahoo : ^GSPC, ^N225, 000001.SS ; FRED : DEXJPUS, DEXCHUS), cache dans `data/`, log-rendements x `RETURN_SCALE` |
| `backtest.py` | `kupiec_test(N, T, tau)`, `backtest(returns, var, tau)`, `backtest_table(...)` |
| `mixture.py` | `mixture_quantile` (K composantes, brentq), `sv_jump_var` (VaR du modèle SV à sauts à partir des particules) |
| `garch.py` | `garch_var_insample` (paramètres estimés sur tout l'échantillon), `garch_var_rolling` (hors échantillon) |
| `multiperiod.py` | VaR à 10 jours, méthode statique sqrt(h) (éq. 5.1) |

## Brancher le PMMH (A, B, C)

Avec le filtre de A, on donne la sortie de `bootstrap_filter` et les paramètres estimés :

```python
from svvar.model.svjl import bootstrap_filter
from svvar.risk import load_returns, sv_var_from_filter, backtest

y = load_returns("SP500")
o = bootstrap_filter(y.to_numpy(), theta, N=2000, store_predictive=True)
var = sv_var_from_filter(o, y.index, tau=0.01, lam=theta_lam, sigma_J=theta_sigma_J)
backtest(y, var, tau=0.01)
```

Alignement : en indexation Python, la ligne t de `pred_h` prévoit `y[t]`, et `sv_var_from_filter` s'en charge.
Vérification sur données simulées avec les vrais paramètres (`tests/test_integration_filter_var.py`) :
la VaR est bien calibrée, et les exceptions coïncident exactement avec `PIT < tau` calculé par le filtre de A.
Pour un nuage de particules isolé, on peut aussi utiliser `sv_jump_var` directement.

## Remarques sur les données et les résultats GARCH

- Effectifs : 2378 / 2315 / 2294 rendements pour S&P 500 / Nikkei / Shanghai,
  2101 en ne gardant que les dates communes aux trois (l'article annonce 2115) ;
  2373 / 2374 pour JPY / CNY (l'article : 2372). Écart non expliqué, sans doute dû à des sources différentes.
- CNY/USD : 133 rendements exactement nuls (période d'ancrage au dollar). En estimation sur tout
  l'échantillon, on obtient omega ≈ 0, et 3 réestimations glissantes sur 69 n'ont pas convergé. Résultats à prendre avec prudence.
- La version glissante ne backteste que les dates après la première fenêtre (environ 1300 à 1380 dates), elle n'est donc pas
  directement comparable à la version estimée sur tout l'échantillon.
- Les chiffres des Tables 2 et 3 de l'article ont été relus sur le rendu des pages : voir « Comparaison avec l'article » en fin de document.

## VaR du modèle SV sur le S&P 500 (PMMH de B)

```bash
python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --train 1000 --priors vague --runs 4 --N 300 --pilot 1000 --iter 5000 --mode <pilote.pkl>
python src/svvar/risk/experiments/d_var_sp500.py     # environ 5 min
```

**Méthode.** `svvar.risk.sv` : VaR bayésienne = quantile de la prédictive a posteriori, approchée par le mélange
à poids égaux, sur M = 40 tirages a posteriori, des prédictives du filtre (N = 1000 particules chacune).
Le poids du saut est λ. Le backtest passe par le PIT moyen : y_t < VaR_t ⇔ PIT_t < τ (testé dans `tests/test_risk_sv.py`).
Ajout du test d'indépendance de Christoffersen (1998) : Kupiec ne voit pas les exceptions groupées.

- Dans l'échantillon (comme l'article) : paramètres estimés sur les 2378 jours, avec les runs de B (5 par prior, chaque prior traité séparément).
- Hors échantillon : paramètres estimés sur les 1000 premiers jours (07/2005 - 07/2009, crise comprise),
  4 runs PMMH ; VaR sur les 1378 jours suivants. GARCH « figé » (même information que le SV) et GARCH réestimé tous les 20 jours.

| | τ = 5 % (attendu 5 %) | τ = 1 % (attendu 1 %) |
|---|---|---|
| **Dans l'échantillon (T = 2378)** | | |
| SV, prior vague (bayésien) | 6,9 % ✗ | 1,9 % ✗ |
| SV, prior vague (moyenne a posteriori) | 6,9 % ✗ | 1,9 % ✗ |
| SV, prior article (bayésien) | 6,8 % ✗ | 1,9 % ✗ |
| GARCH(1,1) normal | 6,4 % ✗ | 2,5 % ✗ |
| GARCH(1,1) Student | 6,9 % ✗ | 1,6 % ✗ |
| **Hors échantillon (T = 1378)** | | |
| SV, prior vague, figé | 6,7 % ✗ | 2,2 % ✗ |
| GARCH normal, figé | 5,6 % ✓ | 2,0 % ✗ |
| GARCH Student, figé | 6,3 % ✗ | 1,8 % ✗ |
| GARCH normal, réestimé /20 j | 5,3 % ✓ | 2,2 % ✗ |
| GARCH Student, réestimé /20 j | 6,2 % ✗ | 1,5 % ✓ |

✗ = Kupiec rejeté à 5 %. Tableau complet (LR, p-valeurs, Christoffersen) : `results/d_var_sp500_backtest.csv`.
Variabilité Monte Carlo (VaR refaite avec chaque run PMMH séparément, `results/d_var_sp500_runs.csv`) :
44 à 53 exceptions à 1 % dans l'échantillon (44 à 51 avec le prior vague), 27 à 35 hors échantillon. Elle ne change pas les conclusions.

**Conclusions**

1. **Le modèle SV à sauts ne fait pas mieux que le GARCH sur le S&P 500**, ni dans l'échantillon ni hors échantillon avec ce découpage
   (voir plus bas : avec le découpage 2005-2011 / 2012-2014 du plan, la conclusion change).
   Toutes les méthodes sous-estiment le risque (trop d'exceptions) ; seules trois lignes GARCH passent Kupiec (normal figé et normal réestimé à 5 %, Student réestimé à 1 %), chacune à un seul niveau.
   Nous ne retrouvons donc pas la conclusion de l'article.
2. **Cause probable : l'asymétrie.** Avec les paramètres a posteriori, les PIT transformés en N(0,1) ont un écart-type
   de 1,006 (l'échelle est bonne) mais une asymétrie de −0,33 : la queue gauche réelle est plus lourde que celle du modèle.
   (Chiffre d'Edgar, calculé hors script. Reproductible avec `d_var_sp500_oos.py` : −0,35 sur 2005-2011 et −0,28 sur 2012-2014,
   contre |asymétrie| ≤ 0,08 sur données simulées où le modèle est vrai, voir `d_var_simulated.py`.)
   La prédictive à un pas du modèle est à peu près symétrique : chaque composante est centrée en μ_t (sauts de moyenne nulle ; le levier ne joue que sur h_{t+1}), seul le mélange sur les particules (h, μ) peut créer une légère asymétrie,
   donc la VaR, qui ne regarde que la queue gauche, est trop optimiste. Des sauts de moyenne non nulle, ou des
   innovations asymétriques, sont l'extension naturelle.
3. La VaR du SV est plus nerveuse que celle du GARCH (`d1`) : pointes plus profondes au début des chocs,
   mais retour plus rapide, donc moins prudente juste après (fin 2008, 2009). Les exceptions du SV sont un peu groupées à 5 % dans l'échantillon (Christoffersen rejeté).
4. L'incertitude sur les paramètres pèse peu : VaR bayésienne et VaR à la moyenne a posteriori donnent les mêmes exceptions
   à 1 point près. Le prior sur σ_J ne change rien non plus.
5. La comparaison hors échantillon est défavorable au SV sur un point : ses paramètres sont estimés sur une
   fenêtre de crise et ne sont jamais réestimés (φ = 0,990 au lieu de 0,978 sur tout l'échantillon).

Figures : `src/svvar/risk/figures/d1_var_sp500_paths.png` (VaR 1 % dans l'échantillon),
`d2_var_sp500_rates.png` (taux d'exceptions de toutes les méthodes, avec zone d'acceptation et runs individuels),
`d3_var_sp500_oos.png` (hors échantillon).

## Validation sur données simulées (chaîne complète A → B → D)

```bash
python src/svvar/inference/experiments/b_svjl_simulated.py --runs 5 --N 500 --priors vague --workers 4   # ≈ 9 min par run
python src/svvar/risk/experiments/d_var_simulated.py                                                  # ≈ 5 min
```

**Question.** La VaR bayésienne est-elle bien calibrée quand le modèle est vrai, alors que le PMMH estime mal
les sauts (σ_J ≈ 0,69 au lieu de 2, λ ≈ 0,04 au lieu de 0,01, voir la phase 2 de B) ?

**Méthode.** 5 runs PMMH (prior vague, mêmes réglages que B : N = 500, 1000 + 3000 itérations, burn-in 500)
sur la série simulée de A (T = 1000). Trois VaR, comparées au même backtest :
« oracle » (vrais h_t, μ_t : calibrée par construction), filtre aux vrais paramètres, filtre bayésien (M = 40 tirages).
Deux séries de test : la série d'estimation (T = 1000, comme sur données réelles) et une **trajectoire neuve**
indépendante, simulée au vrai θ (T = 5000, pour que Kupiec ait de la puissance à 1 %). GARCH(1,1) en comparaison.

| Trajectoire neuve (T = 5000) | τ = 5 % : exceptions (taux) | p Kupiec | τ = 1 % : exceptions (taux) | p Kupiec | p Christoffersen (ind.) 5 % |
|---|---|---|---|---|---|
| oracle (vrais h, μ) | 235 (4,7 %) | 0,33 | 46 (0,92 %) | 0,56 | 0,74 |
| SV, vrais paramètres | 247 (4,9 %) | 0,85 | 48 (0,96 %) | 0,77 | 0,81 |
| **SV, bayésien (PMMH)** | **265 (5,3 %)** | **0,33** | **49 (0,98 %)** | **0,89** | 0,77 |
| GARCH(1,1) normal | 242 (4,8 %) | 0,60 | 72 (1,44 %) | **0,003** ✗ | **0,010** ✗ |
| GARCH(1,1) Student | 258 (5,2 %) | 0,61 | 55 (1,10 %) | 0,48 | **0,010** ✗ |

Dans l'échantillon (T = 1000) : 56 et 9 exceptions pour la VaR bayésienne (attendu 50 et 10), rien n'est rejeté.
Variabilité entre runs PMMH (20 tirages par run) : 258 à 270 exceptions à 5 %, 48 à 51 à 1 %.
Tableaux : `results/d_var_sim_backtest.csv`, `d_var_sim_runs.csv`, `d_var_sim_pit_shape.csv`.

**Conclusions**

1. **La chaîne A → B → D est validée** : quand le modèle est vrai, la VaR bayésienne est calibrée aux deux niveaux,
   indiscernable de la VaR aux vrais paramètres et de l'oracle (`d4`).
2. **Mal estimer les sauts ne gêne pas la VaR à 1 jour** : avec λ = 0,01, les sauts pèsent peu dans le quantile à 1 %,
   et la postérieure semble compenser σ_J trop petit par λ et σ_η plus grands (0,04 et 0,28 au lieu de 0,01 et 0,20). La VaR dépend surtout de la volatilité filtrée.
3. Sur ces données SV, le GARCH normal sous-estime le risque à 1 % (queues trop fines) et les deux GARCH ont des
   exceptions groupées à 5 % (Christoffersen rejeté) : ils réagissent moins bien aux chocs de volatilité.
4. **Forme de la prédictive** : quand le modèle est vrai, z_t = Φ⁻¹(PIT_t) a un écart-type de 0,98 à 1,00 et
   une asymétrie entre −0,08 et +0,04. L'asymétrie de −0,3 mesurée sur le S&P 500 est donc bien un défaut du modèle
   sur données réelles, pas un artefact du filtre ou du PMMH. Cela confirme l'explication de la conclusion 2 ci-dessus.

## Hors échantillon, découpage du plan : estimation 2005-2011, backtest 2012-2014

```bash
python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --train 1624 --priors vague --runs 4 \
    --N 500 --pilot 1000 --iter 5000 --mode <centre.pkl> --workers 4                       # ≈ 18 min par run
python src/svvar/risk/experiments/d_var_sp500_oos.py --train 1624                          # ≈ 5 min
```

Estimation sur 1624 rendements (22/07/2005 - 30/12/2011), 4 runs PMMH (prior vague, acceptation 21-31 %, burn-in 1000),
VaR sur les 754 rendements de 2012-2014. Point de départ des chaînes : perturbation (0,3) de la médiane a posteriori
de B sur tout l'échantillon. Cela n'utilise le futur que pour l'initialisation, pas pour la postérieure.
Moyennes a posteriori : φ = 0,983, σ_η = 0,22, ρ = −0,85, λ = 0,075, σ_J = 1,01 (proches de l'échantillon complet).

| 2012-2014 (T = 754) | τ = 5 % : exceptions (taux) | p Kupiec | τ = 1 % : exceptions (taux) | p Kupiec | p couv. cond. 1 % |
|---|---|---|---|---|---|
| **SV, prior vague (bayésien), figé** | **39 (5,2 %)** ✓ | 0,83 | **10 (1,3 %)** ✓ | 0,39 | 0,61 |
| GARCH(1,1) normal, figé | 37 (4,9 %) ✓ | 0,91 | 15 (2,0 %) ✗ | 0,016 | 0,041 |
| GARCH(1,1) Student, figé | 43 (5,7 %) ✓ | 0,39 | 12 (1,6 %) ✓ | 0,13 | 0,27 |
| GARCH(1,1) normal, réestimé /20 j | 37 (4,9 %) ✓ | 0,91 | 14 (1,9 %) ✗ | 0,035 | 0,082 |
| GARCH(1,1) Student, réestimé /20 j | 43 (5,7 %) ✓ | 0,39 | 9 (1,2 %) ✓ | 0,60 | 0,78 |

Variabilité entre runs PMMH : 37 à 41 exceptions à 5 %, 7 à 10 à 1 %. Tableaux : `results/d_var_sp500_oos1624_*.csv`.

**Conclusions**

1. **Sur 2012-2014, le SV passe Kupiec aux deux niveaux**, comme le GARCH Student, alors que le GARCH normal échoue à 1 %.
   C'est plus proche de la conclusion de l'article que le découpage d'Edgar (estimation jusqu'à 07/2009, test 2009-2014),
   où le SV échouait.
2. **Le résultat dépend donc du découpage**, et il faut le dire à l'oral. 2012-2014 est une période calme (pas de 2008),
   la fenêtre d'estimation contient toute la crise, et T = 754 donne peu de puissance (7,5 exceptions attendues à 1 % :
   la zone d'acceptation de Kupiec va d'environ 3 à 13). On ne peut pas dire que le SV bat le GARCH Student : ils sont à égalité.
3. À 5 %, le SV n'a aucune paire d'exceptions consécutives sur 39 (n11 = 0), et le test d'indépendance le rejette
   faiblement (p = 0,039). C'est un rejet « trop régulier », pas des exceptions groupées. La couverture conditionnelle
   n'est pas rejetée (p = 0,12).
4. L'asymétrie de z_t reste négative hors échantillon (−0,28) : le défaut du modèle est toujours là, mais il coûte
   moins cher sur une période calme.

Figures : `src/svvar/risk/figures/d4_var_sim.png` (données simulées), `d5_var_sp500_oos1624.png` (2012-2014).

## Comparaison avec l'article (relecture du PDF, tableaux lus sur le rendu des pages)

**Ce qui est conforme.**
- Modèle (éq. 2.1-2.9) : le levier corrèle ε_t et η_t, et ε_t entre dans h_{t+1} (éq. 2.7). C'est ce que code A.
  Sachant (h_t, μ_t), la prédictive à un pas est donc bien un mélange de deux gaussiennes centrées en μ_t (éq. 3.18),
  ce qui appuie l'explication par l'asymétrie.
- Backtest : l'article n'utilise que Kupiec (Alexander 2009, section 5). Notre `kupiec_test` redonne **exactement** les LR et
  p-valeurs des tableaux 2 et 3 avec T = 2114 (tableau 2 : 2115 prix, donc 2114 rendements, dates communes aux trois indices)
  et T = 2362 (tableau 3 : 2372 − 10 rendements à 10 jours). Erreur max sur le LR : 1e-4.
- Paramètres estimés sur tout l'échantillon et backtest sur les mêmes dates (algorithme 3) : pas de hors échantillon
  dans l'article. Nos versions hors échantillon et le test de Christoffersen sont des ajouts.

**Tableau 2 de l'article (1 jour, T = 2114) comparé au nôtre (S&P 500 seul, T = 2378)**

| S&P 500 | article A-PMCMC | article GARCH | nous : SV bayésien | nous : GARCH normal |
|---|---|---|---|---|
| τ = 5 % | 105 (4,97 %), p = 0,94 | 89 (4,21 %), p = 0,087 | 165 (6,9 %) ✗ | 153 (6,4 %) ✗ |
| τ = 1 % | 24 (1,13 %), p = 0,54 | 12 (0,57 %), p = 0,030 | 46 (1,9 %) ✗ | 60 (2,5 %) ✗ |

**L'écart le plus net porte sur le GARCH, pas sur le SV** : dans l'article il est trop prudent (trop *peu* d'exceptions,
« GARCH tends to overestimate the extreme fluctuation »), chez nous il ne l'est pas assez (trop d'exceptions).
Un GARCH(1,1) normal estimé par MV sur le S&P 500 2005-2014 qui sous-estime la queue à 1 % est le résultat attendu
(queues plus épaisses que la normale). Le 0,57 % de l'article est donc difficile à expliquer avec les informations données.
Écart non expliqué : à signaler tel quel à l'oral, sans conclure à une erreur de l'article.

**Nombre d'observations.** Notre S&P 500 a 2379 prix (21/07/2005 - 31/12/2014), soit 2378 rendements. C'est le bon
compte pour le NYSE (environ 2465 jours de semaine moins environ 9 jours fériés par an). Les 2115 observations de l'article
ne peuvent donc pas être le S&P 500 seul : ce sont les dates où **les trois marchés** (S&P, Nikkei, Shanghai) sont ouverts.
Nous en trouvons 2102 (2101 rendements, `load_all_returns(common_stock_dates=True)`). Les 13 dates d'écart
viennent sans doute des sources de données (Yahoo pour Shanghai notamment) ; ce n'est pas vérifiable.
Ce n'est pas la cause de l'écart sur le GARCH : sur les dates communes, le GARCH normal donne encore 131/2101 (6,2 %)
à 5 % et 53/2101 (2,5 %) à 1 %, contre 6,4 % et 2,5 % sur le S&P 500 seul.

**Points qui restent ambigus dans l'article.**
- Poids du saut dans la VaR : l'éq. 3.18 utilise p_t (éq. 3.2), qui dépend de y_t, c'est-à-dire du rendement qu'on prévoit.
  L'étape 2 de l'algorithme 3 calcule cette probabilité « pour prévoir J̃_{t+1} », sans dire avec quelle information.
  Nous prenons λ, qui est le seul choix sans regard vers le futur. *Hypothèse non vérifiable* : si l'article a utilisé p_t
  calculé avec y_t, sa VaR utilise le rendement à prévoir, ce qui améliorerait artificiellement son backtest.
- Éq. 2.5 : Δ_t ~ N(0, σ_J), mais N(0, σ_J²) dans l'éq. 2.9. Nous suivons 2.9 (σ_J écart-type).

**Incohérences internes de l'article** (relevées en relisant, utiles si le jury pose la question) :
- Tableau 3 : la VaR A-PMCMC est **rejetée** pour le RMB à 5 % (145 exceptions, p = 0,014), alors que le texte dit
  « the test of VaR is not rejected for the A-PMCMC method at all risk levels ». Le texte de 5.2 parle aussi
  du « Chinese stock market » pour un taux de change.
- Tableau 2 : p-valeur du GARCH Shanghai à 1 % = 0,00296 pour le même N et le même LR que le S&P 500 (p = 0,0296) : coquille.
- Tableau 1 : quantile à 95 % de λ = 0,150 pour une moyenne de 0,011 et un é.-t. de 0,002 (sans doute 0,015) ;
  quantile à 95 % de β = 1,069 pour le PMCMC, impossible avec |β| < 1 et un prior Beta.
- Tableau 1 : σ_J estimé à 2,037 ± 0,109 avec T = 1000 et λ = 0,01 (une dizaine de sauts) et le prior IG(2,5 ; 0,05)
  sur σ_J², alors que B trouve que la postérieure reste collée au prior (≈ 0,18). Une telle précision paraît peu plausible.
- VaR à 10 jours : les rendements à 10 jours se chevauchent, donc les exceptions sont fortement dépendantes et la loi
  χ²(1) du test de Kupiec n'est plus valable. Les p-valeurs du tableau 3 sont à prendre avec prudence.


## Notre tableau 2 : A-PMMH / PMMH / GARCH(1,1) sur le S&P 500

```bash
# .pkl de la release v1.0-soutenance dézippés dans src/svvar/inference/results/{svjl_real,svjl_real_adaptive}/
python src/svvar/risk/experiments/d_var_table2.py      # ≈ 5 min
```

Même protocole que l'article : paramètres estimés sur tout l'échantillon (T = 2378), backtest sur les mêmes dates, Kupiec.
VaR bayésienne sur M = 40 tirages poolés des 5 runs (4000 derniers tirages de chaque run, pour les deux méthodes).

| | A-PMMH | PMMH | GARCH(1,1) normal |
|---|---|---|---|
| τ = 5 %, prior de l'article | 167 (7,0 %), p < 0,001 | 162 (6,8 %), p < 0,001 | 153 (6,4 %), p = 0,002 |
| τ = 5 %, prior vague | 164 (6,9 %), p < 0,001 | 164 (6,9 %), p < 0,001 | (idem) |
| τ = 1 %, prior de l'article | 45 (1,9 %), p < 0,001 | 45 (1,9 %), p < 0,001 | 60 (2,5 %), p < 0,001 |
| τ = 1 %, prior vague | 45 (1,9 %), p < 0,001 | 47 (2,0 %), p < 0,001 | (idem) |

Attendu : 119 exceptions à 5 %, 24 à 1 % ; Kupiec (5 %) accepte de 99 à 140 et de 15 à 33 exceptions.
GARCH Student en complément : 165 (6,9 %) et 37 (1,6 %).
Variabilité entre runs (20 tirages par run) : A-PMMH 159-167 à 5 % et 39-46 à 1 % ; PMMH 158-167 et 43-55.
Tableaux : `results/d_var_table2.csv` (complet, avec Christoffersen), `d_var_table2_article_format.csv`, `d_var_table2_runs.csv`.

**Conclusions**

1. **L'adaptatif ne change pas la VaR.** Les écarts entre A-PMMH et PMMH (au plus 5 exceptions) sont dans la variabilité
   d'un run à l'autre. Le gain de l'adaptatif est réel sur le mélange des chaînes (ESS × 1,2 à 5,8, phase 3 bis de B),
   mais il porte surtout sur λ et σ_J, qui pèsent peu dans le quantile à un jour (même constat que sur données simulées).
   Seul effet visible : les runs PMMH isolés sont plus dispersés à 1 % (jusqu'à 55, le run coincé dans le mode « sauts rares »).
2. **Aucune méthode ne passe Kupiec dans l'échantillon.** Nous ne reproduisons pas le tableau 2 de l'article (A-PMMH à 4,97 %
   et 1,13 % sur le S&P 500). Le SV fait mieux que le GARCH normal à 1 % (45 contre 60), moins bien que le GARCH Student (37).
3. À présenter à l'oral : ce que nous reproduisons (l'adaptatif mélange mieux), ce que nous ne reproduisons pas (la supériorité
   de l'A-PMMH en VaR), et la cause probable (asymétrie de la queue gauche, voir plus haut ; résultat qui dépend de la période
   hors échantillon).

Figure : `src/svvar/risk/figures/d6_var_table2.png`.
