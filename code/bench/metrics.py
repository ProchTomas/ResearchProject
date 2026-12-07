"""Performance metrics and paired statistical tests across portfolios."""
import numpy as np
from scipy import stats

TRADING_DAYS = 252


def summarize(wealth, cost_series=None, turnover_series=None):
    w = np.asarray(wealth, dtype=float)
    r = np.diff(w) / w[:-1]
    n = len(r)
    mean, var = float(np.mean(r)), float(np.var(r, ddof=1))
    std = np.sqrt(var)
    run_max = np.maximum.accumulate(w)
    mdd = float(np.min((w - run_max) / run_max))
    total = float(w[-1] / w[0])
    ann_ret = total ** (TRADING_DAYS / n) - 1.0
    out = {
        'total_return': total,
        'max_drawdown': mdd,
        'mean_daily': mean,
        'var_daily': var,
        'sharpe_daily': mean / std if std > 0 else np.nan,
        'sharpe_annual': (mean / std) * np.sqrt(TRADING_DAYS) if std > 0 else np.nan,
        'ann_return': ann_ret,
        'ann_vol': std * np.sqrt(TRADING_DAYS),
        'calmar': ann_ret / abs(mdd) if mdd < 0 else np.nan,
        'n_days': n,
    }
    if cost_series is not None:
        out['cost_total'] = float(np.sum(cost_series))          # sum of daily cost fractions
    if turnover_series is not None:
        out['turnover_daily'] = float(np.mean(turnover_series))  # mean of sum_i |w_t,i - w~_{t-1,i}|
    return out


def bootstrap_ci(x, n_boot=5000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_stats(a, b, higher_is_better=True):
    """Paired comparison of metric `a` (candidate) vs `b` (benchmark) across portfolios."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b if higher_is_better else b - a
    n = len(d)
    res = {'n': n, 'mean_diff': float(np.mean(d)), 'median_diff': float(np.median(d)),
           'win_rate': float(np.mean(d > 0))}
    if n >= 2 and np.std(d) > 0:
        res['t_p'] = float(stats.ttest_rel(a, b).pvalue)
        try:
            res['wilcoxon_p'] = float(stats.wilcoxon(d).pvalue)
        except ValueError:
            res['wilcoxon_p'] = np.nan
        lo, hi = bootstrap_ci(d)
        res['ci_lo'], res['ci_hi'] = lo, hi
    else:
        res.update({'t_p': np.nan, 'wilcoxon_p': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan})
    return res
