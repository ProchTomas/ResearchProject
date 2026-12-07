"""Synthetic stress test of the data-based forgetting (Sec. 2.3): outliers ("black swans") and an abrupt
parameter change on ARX data with known parameters.

    python bench/stress_synthetic.py            -> tex/Images/stress_synthetic.pdf, results/stress_synthetic.csv

Three learners see identical data: optimal forgetting (paper), no forgetting (plain Bayesian update) and
fixed exponential forgetting 0.99. Reported: parameter estimation error ||P_hat - P_true||_F over time, the
forgetting weights (alpha, beta, gamma) around the events, and one-step-ahead prediction error.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
import func  # noqa: E402
from bench import policy  # noqa: E402

TEX_IMG = os.path.join(os.path.dirname(CODE_DIR), 'article', 'Images')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e3', 'grid.linewidth': 0.5, 'legend.frameon': False, 'font.family': 'serif'})


def make_data(T=700, N=4, rho=6, seed=0, jumps=(300, 450), change_at=550, jump_size=0.12, noise=0.01):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, rho)) * 0.01
    X[:, -1] = 1.0                                   # intercept
    P1 = rng.normal(size=(N, rho)) * 0.3
    P1[:, -1] = 0.0005
    P2 = -P1.copy()                                  # abrupt change: coefficients flip sign
    P2[:, -1] = 0.0005
    Sigma = noise ** 2 * (0.5 * np.eye(N) + 0.5)
    e = rng.multivariate_normal(np.zeros(N), Sigma, size=T)
    y = np.empty((T, N))
    P_true = np.empty((T, N, rho))
    for t in range(T):
        P = P1 if t < change_at else P2
        P_true[t] = P
        y[t] = P @ X[t] + e[t]
    for j in jumps:                                   # black-swan outliers: one-day crash on every asset
        y[j] = -jump_size + rng.normal(scale=noise, size=N)
    return y, X, P_true


def run_learner(y, X, G0, delta0, t0, mode, lam=0.99, alpha0=0.09, beta0=0.5):
    """Learning only (no decision), mirrors the update branch of bench.policy.run_policy."""
    N = y.shape[1]
    G, delta = G0.copy(), float(delta0)
    gamma0 = 1 - alpha0 - beta0
    err, pred_err, weights = [], [], []
    for t in range(t0, len(y)):
        Gyy, Gyx, Gxx = G[:N, :N], G[:N, N:], G[N:, N:]
        P = Gyx @ np.linalg.inv(Gxx)
        y_hat = P @ X[t]
        pred_err.append(float(np.linalg.norm(y[t] - y_hat)))
        d = np.concatenate((y[t], X[t]))
        if mode == 'optimal':
            args = policy.forget_args(alpha0, beta0, gamma0, delta, delta0, G, G0, y[t], y_hat, X[t])
            al, be, ga = func.opt_forget_factors(args)
            G = func.update_G(G, d, G0, al, be)
            delta = (al + be) * delta + be + ga * delta0
        elif mode == 'none':
            al, be, ga = 0.0, 1.0, 0.0
            G = policy.update_G_general(G, d, G0, 1.0, 1.0, 0.0)
            delta += 1
        else:
            al, be, ga = lam, 1.0, 0.0
            G = policy.update_G_general(G, d, G0, lam, 1.0, 0.0)
            delta = lam * delta + 1
        weights.append((al, be, ga))
        err.append(P)
    return np.array(err), np.array(pred_err), np.array(weights)


def main(seed=0):
    y, X, P_true = make_data(seed=seed)
    N, rho = y.shape[1], X.shape[1]
    t_bar, t0 = 60, 120
    V0, G0, delta0 = policy.optimal_prior(y, X, t_bar, 0.9)
    results, rows = {}, []
    for mode in ('optimal', 'none', 'fixed'):
        Ps, pe, w = run_learner(y, X, G0, delta0, t0, mode)
        est_err = np.linalg.norm(Ps - P_true[t0:], axis=(1, 2))
        results[mode] = (est_err, pe, w)
        for t, (ee, p) in enumerate(zip(est_err, pe)):
            rows.append({'mode': mode, 't': t0 + t, 'est_err': ee, 'pred_err': p,
                         'alpha': w[t, 0], 'beta': w[t, 1], 'gamma': w[t, 2]})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(CODE_DIR, 'results'), exist_ok=True)
    df.to_csv(os.path.join(CODE_DIR, 'results', 'stress_synthetic.csv'), index=False)

    labels = {'optimal': 'data-based optimal forgetting', 'none': 'no forgetting', 'fixed': 'exp. forgetting 0.99'}
    cols = {'optimal': '#2a78d6', 'none': '#eb6834', 'fixed': '#1baf7a'}
    t = np.arange(t0, len(y))
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.2), sharex=True)
    for mode in ('optimal', 'none', 'fixed'):
        axes[0].plot(t, results[mode][0], color=cols[mode], lw=1.2, label=labels[mode])
        axes[1].plot(t, pd.Series(results[mode][1]).rolling(10).mean(), color=cols[mode], lw=1.2)
    w = results['optimal'][2]
    for k, (nm, c) in enumerate(zip(('$\\alpha$', '$\\beta$', '$\\gamma$'), ('#2a78d6', '#eb6834', '#1baf7a'))):
        axes[2].plot(t, w[:, k], color=c, lw=1.0, label=nm)
    for ax in axes:
        for j in (300, 450):
            ax.axvline(j, color='#e34948', lw=0.8, ls=':')
        ax.axvline(550, color='#0b0b0b', lw=0.8, ls='--')
    axes[0].set_ylabel('$\\|\\hat{P}_t - P_t\\|_F$')
    axes[0].legend(fontsize=6, ncol=1, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    axes[1].set_ylabel('prediction error')
    axes[2].set_ylabel('forgetting weights')
    axes[2].legend(fontsize=6, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.3), handlelength=1.8)
    axes[2].set_xlabel('time step')
    fig.tight_layout()
    os.makedirs(TEX_IMG, exist_ok=True)
    fig.savefig(os.path.join(TEX_IMG, 'stress_synthetic.pdf'))
    fig.savefig(os.path.join(TEX_IMG, 'stress_synthetic.png'), dpi=200)

    # summary numbers
    print('mean estimation error by phase (t<300 | 300-550 | >550) and mean prediction error:')
    for mode in ('optimal', 'none', 'fixed'):
        ee, pe, w = results[mode]
        seg = lambda a, lo, hi: a[(t >= lo) & (t < hi)].mean()
        print(f"  {labels[mode]:32s} {seg(ee, t0, 300):.3f} | {seg(ee, 300, 550):.3f} | {seg(ee, 550, 700):.3f}   pred {pe.mean():.4f}")
    w = results['optimal'][2]
    for j in (300, 450, 550):
        k = j - t0
        print(f'  optimal forgetting weights at t={j}: alpha={w[k,0]:.2f} beta={w[k,1]:.2f} gamma={w[k,2]:.2f} '
              f'(day before: {w[k-1,0]:.2f}/{w[k-1,1]:.2f}/{w[k-1,2]:.2f})')


if __name__ == '__main__':
    main()
