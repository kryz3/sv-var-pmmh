"""Parties B et C : inférence bayésienne des paramètres par PMMH (section 3.3).

B : PMMH non adaptatif (marche aléatoire), priors, reparamétrisation, diagnostics.
C : proposition adaptative (éq. 3.14), même interface que RandomWalk (sample / update).
Tests : tests/test_inference_*.py
"""
from .priors import Param, ParamSpace, paper_prior
from .pmmh import RandomWalk, FilterLoglik, PMMHResult, pmmh, tuned_pmmh, scaled_cov
from .diagnostics import iact, ess, summary, across_runs, loglik_variance, plot_traces
