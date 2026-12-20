"""Outils de la partie D : données, VaR GARCH(1,1), test de Kupiec, quantile de mélange.

Convention VaR utilisée partout : VaR_tau,t est le quantile d'ordre tau de la loi
prédictive du rendement y_t (donc un nombre négatif en général), et il y a
exception quand y_t < VaR_tau,t.
"""

from .backtest import backtest, backtest_table, christoffersen_test, kupiec_test
from .data import RETURN_SCALE, load_all_returns, load_prices, load_returns, log_returns
from .garch import garch_var_insample, garch_var_rolling
from .mixture import (
    mixture_cdf,
    mixture_quantile,
    sv_jump_predictive_components,
    sv_jump_var,
    sv_var_from_filter,
)
from .multiperiod import hday_returns, static_hday_var

__all__ = [
    "RETURN_SCALE",
    "backtest",
    "backtest_table",
    "christoffersen_test",
    "garch_var_insample",
    "garch_var_rolling",
    "hday_returns",
    "kupiec_test",
    "load_all_returns",
    "load_prices",
    "load_returns",
    "log_returns",
    "mixture_cdf",
    "mixture_quantile",
    "static_hday_var",
    "sv_jump_predictive_components",
    "sv_jump_var",
    "sv_var_from_filter",
]
