"""Classical benchmark strategies and the common wealth simulator.

All rebalanced strategies choose target weights w_t before the return y_t of day t is observed and pay
    cost_t = c * sum_i |w_t,i - w~_{t-1,i}|
where w~_{t-1} are the weights *after* the drift caused by y_{t-1} (the actual trade). Buy-and-hold
therefore pays nothing after the initial allocation; the initial allocation is the uniform portfolio for
every strategy, exactly as for the paper's policy (which starts from uniform weights).
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


# ---------------------------------------------------------------- wealth simulator
def drift(w, r):
    v = w * (1.0 + r)
    s = v.sum()
    return v / s if s > 0 else w


def simulate(W, y, cost=0.002, w_start=None, drift_aware=True):
    """W: (T, N) target weights; y: (T, N) returns. Returns wealth (T+1,), cost fractions (T,), turnover (T,)."""
    W, y = np.asarray(W, dtype=float), np.asarray(y, dtype=float)
    T, N = W.shape
    wealth = np.empty(T + 1)
    wealth[0] = 1.0
    costs, turns = np.empty(T), np.empty(T)
    w_tilde = np.ones(N) / N if w_start is None else np.asarray(w_start, dtype=float)
    for t in range(T):
        w = W[t]
        turn = np.abs(w - w_tilde).sum()
        c = cost * turn
        wealth[t + 1] = wealth[t] * (1.0 + w @ y[t]) * (1.0 - c)
        costs[t], turns[t] = c, turn
        w_tilde = drift(w, y[t]) if drift_aware else w
    return wealth, costs, turns


# ---------------------------------------------------------------- simplex QP
def _solve_simplex(mu, Sigma, gamma, w0=None, cost=None, w_prev=None):
    """max mu^T w - gamma/2 w^T Sigma w [- cost * sum |w - w_prev|]  s.t. w in simplex. SLSQP, analytic gradient."""
    N = len(mu)
    w0 = np.ones(N) / N if w0 is None else w0
    Sigma = 0.5 * (Sigma + Sigma.T)
    scale = max(np.max(np.abs(Sigma)) * gamma, np.max(np.abs(mu)), 1e-12)
    eps = 1e-10

    def f(w):
        val = -(mu @ w) + 0.5 * gamma * w @ Sigma @ w
        if cost is not None:
            val += cost * np.sum(np.sqrt((w - w_prev) ** 2 + eps))
        return val / scale

    def jac(w):
        g = -mu + gamma * Sigma @ w
        if cost is not None:
            g = g + cost * (w - w_prev) / np.sqrt((w - w_prev) ** 2 + eps)
        return g / scale

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(N)},)
    res = minimize(f, w0, jac=jac, bounds=[(0.0, 1.0)] * N, constraints=cons, method='SLSQP',
                   options={'ftol': 1e-14, 'maxiter': 500})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum() if w.sum() > 0 else w0


def _cov(window, shrink=True):
    if shrink:
        return LedoitWolf().fit(window).covariance_
    return np.cov(window, rowvar=False)


# ---------------------------------------------------------------- strategies (target weights)
def ew_rebalanced(y_full, t0, t_end):
    N = y_full.shape[1]
    return np.tile(np.ones(N) / N, (t_end - t0, 1))


def ew_buyhold(y_full, t0, t_end):
    N = y_full.shape[1]
    W = np.empty((t_end - t0, N))
    w = np.ones(N) / N
    for k, t in enumerate(range(t0, t_end)):
        W[k] = w
        w = drift(w, y_full[t])
    return W


def inverse_vol(y_full, t0, t_end, lookback=60):
    W = []
    for t in range(t0, t_end):
        sd = np.std(y_full[t - lookback:t], axis=0, ddof=1)
        w = 1.0 / np.maximum(sd, 1e-8)
        W.append(w / w.sum())
    return np.array(W)


def min_variance(y_full, t0, t_end, lookback=120, shrink=True):
    N = y_full.shape[1]
    W, w = [], np.ones(N) / N
    for t in range(t0, t_end):
        S = _cov(y_full[t - lookback:t], shrink)
        w = _solve_simplex(np.zeros(N), S, 1.0, w0=w)
        W.append(w)
    return np.array(W)


def mean_variance(y_full, t0, t_end, lookback=120, gamma=5.0, shrink=True, cost=None):
    """Classical Markowitz (long-only) on rolling sample mean / shrunk covariance. With `cost` the objective
    additionally penalises the trade from the drifted previous weights (cost-aware Markowitz)."""
    N = y_full.shape[1]
    W, w_tilde = [], np.ones(N) / N
    for t in range(t0, t_end):
        window = y_full[t - lookback:t]
        mu = window.mean(axis=0)
        S = _cov(window, shrink)
        w = _solve_simplex(mu, S, gamma, w0=w_tilde, cost=cost, w_prev=w_tilde)
        W.append(w)
        w_tilde = drift(w, y_full[t])
    return np.array(W)


def conditional_mean_variance(y_full, X_full, t0, t_end, lookback=120, gamma=5.0, ridge=1e-2, shrink=True):
    """Same information as the paper's policy (regressors X) but a classical estimator/optimiser:
    rolling ridge regression y ~ X, forecast mu_t = x_t beta, residual covariance, long-only Markowitz."""
    N = y_full.shape[1]
    W, w = [], np.ones(N) / N
    for t in range(t0, t_end):
        Xw, yw = X_full[t - lookback:t], y_full[t - lookback:t]
        XtX = Xw.T @ Xw + ridge * np.trace(Xw.T @ Xw) / max(Xw.shape[1], 1) * np.eye(Xw.shape[1])
        beta = np.linalg.solve(XtX, Xw.T @ yw)
        mu = X_full[t] @ beta
        resid = yw - Xw @ beta
        S = _cov(resid, shrink) + 1e-10 * np.eye(N)
        w = _solve_simplex(mu, S, gamma, w0=w)
        W.append(w)
    return np.array(W)


CLASSICAL = {
    'ew_rebalanced': lambda y, t0, t1: ew_rebalanced(y, t0, t1),
    'ew_buyhold': lambda y, t0, t1: ew_buyhold(y, t0, t1),
    'inverse_vol60': lambda y, t0, t1: inverse_vol(y, t0, t1, 60),
    'minvar120': lambda y, t0, t1: min_variance(y, t0, t1, 120),
    'minvar250': lambda y, t0, t1: min_variance(y, t0, t1, 250),
    'markowitz120': lambda y, t0, t1: mean_variance(y, t0, t1, 120, 5.0),
    'markowitz250': lambda y, t0, t1: mean_variance(y, t0, t1, 250, 5.0),
    'markowitz120_costaware': lambda y, t0, t1: mean_variance(y, t0, t1, 120, 5.0, cost=0.002),
}


def index_buyhold_wealth(index_ret):
    """Wealth of holding the index (SPY) over the given return series."""
    return np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(index_ret, dtype=float))])
