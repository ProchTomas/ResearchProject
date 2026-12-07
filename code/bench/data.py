"""Data access: dated returns of the 20-stock universe used in the paper, index benchmarks, portfolio sampling."""
import os
import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The 20 least pair-wise correlated stocks among the 100 S&P500 members with the highest 2021 average
# return (see Sec. 4.1 of the paper and legacy_dp_code/main_cluster.py).
UNIVERSE20 = ['MRNA', 'COP', 'MOH', 'AXON', 'WST', 'EQT', 'AZO', 'DXCM', 'DELL', 'EXR',
              'ENPH', 'BG', 'CRWD', 'EPAM', 'OXY', 'TGT', 'TSLA', 'CF', 'ANET', 'TSCO']

UNIVERSE_CSV = os.path.join(CODE_DIR, 'data', 'universe20_returns_dated.csv')
EXT_CSV = os.path.join(CODE_DIR, 'data', 'returns_2018_2026.csv')


def load_universe():
    """Daily simple returns (adjusted close) of UNIVERSE20, 2020-02-04 .. 2025-10-31, as used for the
    paper, with a DatetimeIndex. Built from adjusted closes by data/build_returns_from_csv.py."""
    df = pd.read_csv(UNIVERSE_CSV, index_col=0, parse_dates=True)
    return df[UNIVERSE20]


def load_extended():
    """yfinance re-download (adjusted close returns) 2018-01-03 .. 2026-09-11 for UNIVERSE20 + SPY, ^GSPC, ^VIX.
    Differences to load_universe() on common dates are < 1e-6."""
    df = pd.read_csv(EXT_CSV, index_col=0, parse_dates=True)
    # yfinance emits a few all-NaN rows on US market holidays (e.g. 2026-05-25) because ^VIX has a quote there
    return df[~df[UNIVERSE20].isna().all(axis=1)]


def index_returns(symbol='SPY'):
    return load_extended()[symbol].dropna()


def sample_portfolios(n, seed=0, universe=UNIVERSE20, low=8, high=12):
    """Random portfolios of `low`..`high` distinct tickers (paper: 8 to 12). Deterministic given seed."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(low, high + 1))
        out.append(sorted(rng.choice(universe, size=k, replace=False).tolist()))
    return out


def experiment_window(df, n_total=750, end=None):
    """Last `n_total` trading days (paper: 750 = 125 prior + 125 structure estimation + 500 test),
    optionally ending at a given date (for regime / crisis windows)."""
    if end is not None:
        df = df.loc[:pd.Timestamp(end)]
    return df.iloc[-n_total:]
