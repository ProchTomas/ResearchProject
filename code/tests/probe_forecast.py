# -*- coding: utf-8 -*-
"""One canonical measurement of the raw ARX forecast's quality, so the paper and the complementary
material quote the same figures. Parallel over portfolios."""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from bench import data, policy
from bench.run_benchmarks import BASE, prepare


def one(job):
    pid, tickers = job
    y, X, dates = prepare(tickers, BASE)
    V0, G0, delta0 = policy.optimal_prior(y, X, BASE['t_bar'], BASE['mu'])
    mask, _ = policy.structure_estimation(y, X, V0, delta0, BASE['t_bar'], BASE['T'], BASE['mu'],
                                          seed=1000 + pid, **BASE['ga'])
    V0r, G0r = policy.reduce_prior(V0, y.shape[1], mask)
    T, nd = BASE['T'], 500
    res = policy.run_policy(y, X[:, mask], T, T + nd, G0r, delta0,
                            cfg=dict(omega_rule='scalar_simplex', ideal_barrier=False,
                                     ideal_vol='hyperplane', cost_rule='l1', cost=BASE['cost']),
                            seed=2000 + pid)
    yh = np.asarray(res['predictions'], float).ravel()
    yy = y[T:T + nd].ravel()
    k = float(np.cov(yy, yh)[0, 1] / np.var(yh))
    return (k, float(np.mean((yy - yh) ** 2)), float(np.mean((yy - k * yh) ** 2)), float(np.mean(yy ** 2)),
            float(np.corrcoef(yy, yh)[0, 1]), float(np.mean(np.sign(yy) == np.sign(yh))),
            float(np.std(yy)), float(np.std(yh)))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    jobs = list(enumerate(data.sample_portfolios(n, seed=0)))
    from multiprocessing import Pool
    with Pool(20) as pool:
        a = np.array(pool.map(one, jobs))
    print('raw ARX forecast, %d portfolios x 500 test days' % n)
    print('  std of realised returns           %.4f' % a[:, 6].mean())
    print('  std of the forecast               %.4f' % a[:, 7].mean())
    print('  correlation(y, yhat)              %+.4f' % a[:, 4].mean())
    print('  sign accuracy                     %.2f%%' % (100 * a[:, 5].mean()))
    print('  optimal rescaling kappa*          %+.4f' % a[:, 0].mean())
    print('  MSE(forecast) / MSE(zero)         %.3f' % (a[:, 1].mean() / a[:, 3].mean()))
    print('  MSE(kappa* forecast) / MSE(zero)  %.6f' % (a[:, 2].mean() / a[:, 3].mean()))
