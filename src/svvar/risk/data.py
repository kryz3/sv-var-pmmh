"""Téléchargement (avec cache CSV local) et calcul des log-rendements.

Sources :
- indices boursiers : Yahoo Finance via yfinance (^GSPC, ^N225, 000001.SS) ;
- taux de change : FRED (DEXJPUS = JPY pour 1 USD, DEXCHUS = CNY pour 1 USD).

Les données de l'article (Yang et al., 2017) ne sont pas fournies : nos séries
ne sont donc pas forcément identiques aux leurs (source, jours fériés, etc.).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Échelle des rendements : 100 => rendements en %.
# Les valeurs de simulation de l'article (theta = 0.08, sigma_J = 2) n'ont de
# sens qu'en pourcentage, et `arch` préfère aussi cette échelle.
# À FIXER EN ÉQUIPE : tout le monde (A, B, C, D) doit utiliser la même.
RETURN_SCALE = 100.0

START = "2005-07-21"
END = "2014-12-31"

STOCKS = {"SP500": "^GSPC", "NIKKEI225": "^N225", "SHANGHAI": "000001.SS"}
FX = {"JPYUSD": "DEXJPUS", "CNYUSD": "DEXCHUS"}
ALL_SERIES = list(STOCKS) + list(FX)

# racine du projet = 3 niveaux au-dessus de src/svvar/risk/data.py
DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def _download_yahoo(ticker: str) -> pd.Series:
    import yfinance as yf

    end_excl = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=START, end=end_excl, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Téléchargement Yahoo vide pour {ticker}")
    if isinstance(df.columns, pd.MultiIndex):  # yfinance renvoie (champ, ticker)
        df.columns = df.columns.get_level_values(0)
    return df["Close"].astype(float)


def _download_fred(series_id: str) -> pd.Series:
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&cosd={START}&coed={END}"
    )
    df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=[".", ""])
    return df.iloc[:, 0].astype(float)


def load_prices(name: str, refresh: bool = False) -> pd.Series:
    """Prix de clôture de la série `name` (cache dans data/<name>.csv)."""
    if name not in ALL_SERIES:
        raise KeyError(f"Série inconnue {name!r}; choix : {ALL_SERIES}")
    path = DATA_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        s = _download_yahoo(STOCKS[name]) if name in STOCKS else _download_fred(FX[name])
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        s.rename(name).to_csv(path, index_label="date")
    s = s.dropna()
    s = s[s > 0]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.loc[START:END].rename(name)


def log_returns(prices: pd.Series, scale: float = RETURN_SCALE) -> pd.Series:
    """y_t = scale * (log p_t - log p_{t-1})."""
    return (scale * np.log(prices).diff()).dropna()


def load_returns(name: str, refresh: bool = False) -> pd.Series:
    return log_returns(load_prices(name, refresh=refresh))


def load_all_returns(refresh: bool = False, common_stock_dates: bool = False) -> dict[str, pd.Series]:
    """Toutes les séries de rendements.

    common_stock_dates=True : on ne garde, pour les 3 indices, que les dates où
    les trois marchés sont ouverts (les rendements sont alors calculés entre
    dates communes consécutives).
    """
    prices = {n: load_prices(n, refresh=refresh) for n in ALL_SERIES}
    if common_stock_dates:
        common = prices[ALL_SERIES[0]].index
        for n in STOCKS:
            common = common.intersection(prices[n].index)
        for n in STOCKS:
            prices[n] = prices[n].loc[common]
    return {n: log_returns(p) for n, p in prices.items()}
