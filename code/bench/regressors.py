"""The regressor set of the paper (Sec. 4.2), built causally: X[t] uses returns up to and including t-1.
Reconstructed from the code used for the published experiments (legacy_apr2026/app_indicators_paper_regressors.py):
  * returns of the last p=10 trading days of every asset,
  * three differences of long- and short-term exponential moving averages (periods (5,10), (5,20), (1,30)),
  * sine functions with periods 10, 30 and 90 days,
  * an intercept.
"""
import numpy as np

EMA_PAIRS = ((5, 10), (5, 20), (1, 30))
SIN_PERIODS = (10, 30, 90)


def ema_series(r, period):
    """Recursive EMA along axis 0 (state starts at 0, as in the legacy code)."""
    alpha = 2.0 / (period + 1.0)
    out = np.zeros_like(r)
    s = np.zeros(r.shape[1])
    for j in range(r.shape[0]):
        s = alpha * r[j] + (1.0 - alpha) * s
        out[j] = s
    return out


def build_regressor_matrix(r, p=10, ema_pairs=EMA_PAIRS, sin_periods=SIN_PERIODS, intercept=True):
    """r: (T, N) returns. Returns X of shape (T, rho) with X[t] a function of r[:t] only.
    Rows t < p are zero (not enough history) and must not be used."""
    r = np.asarray(r, dtype=float)
    T, N = r.shape
    periods = sorted({q for pair in ema_pairs for q in pair})
    emas = {q: ema_series(r, q) for q in periods}
    rho = p * N + len(ema_pairs) * N + len(sin_periods) + int(intercept)
    X = np.zeros((T, rho))
    for t in range(p, T):
        parts = [r[t - p:t].flatten()]                       # lags: oldest first, asset-major within a day
        for short, long in ema_pairs:
            parts.append(emas[long][t - 1] - emas[short][t - 1])
        parts.append(np.array([np.sin(2 * np.pi * t / q) for q in sin_periods]))
        if intercept:
            parts.append(np.array([1.0]))
        X[t] = np.concatenate(parts)
    return X


def regressor_names(tickers, p=10, ema_pairs=EMA_PAIRS, sin_periods=SIN_PERIODS, intercept=True):
    names = []
    for lag in range(p, 0, -1):
        names += [f'{tk}_lag{lag}' for tk in tickers]
    for short, long in ema_pairs:
        names += [f'{tk}_ema{long}-{short}' for tk in tickers]
    names += [f'sin{q}' for q in sin_periods]
    if intercept:
        names.append('intercept')
    return names
