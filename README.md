# Value-at-Risk under stochastic volatility with adaptive PMMH

Reproduction and critical review of Yang, Chatpatanasiri & Sattayatham (2017),
*Value at risk estimation under stochastic volatility models using adaptive PMCMC methods*,
Communications in Statistics – Simulation and Computation 46(9), DOI 10.1080/03610918.2016.1235188.

Group project for the *Hidden Markov Models & Sequential Monte Carlo* course, ENSAE Paris (M2, 2026).
Authors: **Samatar Aberkane, Edgar Cornillet, Paul-Jean Girault, Margarita Sakoyan**.

The model is a stochastic-volatility model with jumps and leverage (9 parameters). Its likelihood has
no closed form, so it is estimated with a particle filter inside a Metropolis–Hastings sampler
(particle marginal Metropolis–Hastings, PMMH), with the adaptive proposal of the paper. The
posterior predictive distribution then gives a Bayesian one-day VaR, backtested against GARCH(1,1).

Everything is written from scratch in NumPy: bootstrap particle filter, PMMH engine, adaptive
proposal, MCMC diagnostics (IACT, ESS), GARCH VaR and the Kupiec / Christoffersen backtests.

## Main results

| Part | Finding |
|---|---|
| A. Particle filter | Bootstrap filter validated against an exact Kalman filter and the `particles` library; PIT checks. The jump intensity λ and jump size σ_J are almost flat in the likelihood. |
| B. PMMH | Recovers the exact posterior on a linear Gaussian model. On simulated data, the paper's prior pins σ_J (0.18 instead of the true 2). |
| C. Adaptive PMMH | Clear gain on σ_J and λ on simulated data, neutral elsewhere. On the S&P 500: ESS × 1.2 to 5.8 (× 5–6 for λ), and no more runs stuck in the "rare jumps" mode. |
| Real data | Strong leverage (ρ ≈ −0.85); filtered volatility is realistic and 0.94-correlated with GARCH. |
| D. VaR | The Bayesian VaR is well calibrated on simulated data. In sample on the S&P 500, no method passes Kupiec and the adaptive sampler does not change the VaR. Out of sample (2012–2014) the SV model passes. The cause is the asymmetry of the left tail. |

Slides: [`slides/presentation_en.pdf`](slides/presentation_en.pdf) (English) and
[`slides/presentation.pdf`](slides/presentation.pdf) (French). Summary notebook:
[`notebooks/resultats.ipynb`](notebooks/resultats.ipynb). Detailed notes (French) in the READMEs of
`src/svvar/*/` and in [`docs/partie_D_var.md`](docs/partie_D_var.md).

## Layout

```
src/svvar/
  model/       simulator, model densities, bootstrap particle filter (part A)
  inference/   priors, generic PMMH engine, adaptive proposal, MCMC diagnostics (parts B and C)
  risk/        data, GARCH(1,1), Kupiec and Christoffersen tests, Bayesian SV VaR (part D)
tests/         pytest suite, one file per module, plus integration tests filter → PMMH and filter → VaR
scripts/       end-to-end pipelines
notebooks/     summary of the key figures
slides/        Beamer presentation (FR and EN)
data/          cached raw series, versioned so that every run uses the same data
```

How the pieces fit: `svjl.simulate` → `svjl.loglik(theta, y, N, rng)` → `pmmh(loglik, prior, theta0, n_iter, proposal, rng)`
(optionally with `adaptive`) → `svjl.bootstrap_filter(..., store_predictive=True)` → `sv_var_from_filter` + `backtest`.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # pinned versions, tested with Python 3.14
pip install -e .                   # makes the `svvar` package importable
pytest
```

If the pinned versions fail on your Python, use `pip install -e ".[dev]"` instead.

## Reproducing the figures

Figures are versioned in `src/svvar/*/figures/` and tables in `src/svvar/*/results/`. Most scripts run
in a few minutes. PMMH runs on real data take 20 to 30 minutes each; their pickled chains are attached
to the [`v1.0` release](https://github.com/kryz3/sv-var-pmmh/releases/tag/v1.0):

```bash
gh release download v1.0 --repo kryz3/sv-var-pmmh --pattern "*.zip"
unzip -o hmmsmc_pmmh_runs_SP500.zip -d src/svvar/inference/results/
unzip -o hmmsmc_pmmh_runs_SP500_adaptive.zip -d src/svvar/inference/results/
```

| Figures | Command |
|---|---|
| A: `E1`–`E5` | `python src/svvar/model/experiments/phase1.py` |
| A: real-data volatility | `python src/svvar/model/experiments/a_real_volatility.py --series SP500` |
| B: `b1`–`b5` (linear Gaussian check) | `python src/svvar/inference/experiments/b_lgss_validation.py` then `b_lgss_figures.py` |
| B: `b6`–`b8` (simulated SVJL) | `python src/svvar/inference/experiments/b_svjl_simulated.py --runs 10 --N 500` then `b_svjl_figures.py` |
| B + C: `b9`–`b13` (S&P 500) | `python src/svvar/inference/experiments/b_svjl_real.py --series SP500 ...` (see `--help`), with `--adaptive` for C |
| C: `c1`–`c3` | `c_adaptive_gaussian9d.py`, `c_svjl_simulated.py` then `c_svjl_figures.py` |
| D: GARCH backtests | `python scripts/run_garch_var.py` |
| D: `d1`–`d6` | scripts in `src/svvar/risk/experiments/` |

Prefix a command with `FIG_LANG=en` to write English copies of the figures (`*_en.png`).

## Conventions and choices

- Returns in percent: `y_t = 100 (log p_t − log p_{t−1})`. σ_J is a standard deviation.
- Parameters in the paper's order: `(λ, σ_J, θ, φ, σ_η, ρ, α, β, σ_ζ)`.
- Randomness always goes through a `numpy.random.Generator` passed as an argument.
- Jump weight in the VaR: λ, not p_t of eq. 3.18, which depends on the return being forecast.
- Both priors on σ_J are kept everywhere: the paper's IG(2.5, 0.05) on σ_J² and a vague IG(2, 1).
- Sample: 2,378 S&P 500 returns; the paper (T = 2,114) uses the dates common to its three indices.

The paper's PDF is not included (publisher's copyright).
