"""Benchmark + ablation driver.

    python bench/run_benchmarks.py --n 200 --workers 20                 # full run (resumable: existing JSONs are skipped)
    python bench/run_benchmarks.py --quick                              # 2 portfolios x 30 steps, sanity check

Every portfolio (random 8-12 stocks of the paper's 20-stock universe, fixed seed) is evaluated on the same
500 test days (2023-11-03 .. 2025-10-31) by: the paper's policy and its ablations (VARIANTS), the classical
benchmarks (bench.baselines.CLASSICAL), a conditional Markowitz using the same regressors, and SPY buy-and-hold.
Results: one JSON per (variant, portfolio) under --out, aggregated by bench/report.py.
"""
import os
import sys
import json
import time
import argparse
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from bench import data, regressors, policy, baselines, metrics  # noqa: E402

BASE = dict(mu=0.9, p=10, t_bar=125, T=250, n_total=750, cost=0.002, end=None, source='paper',
            ga=dict(batch=8, p_mut=0.5, max_iter=500, decay=0.992))

# Test windows. 'paper' = the data of the published experiments. The others use the yfinance re-download
# (bench.data.load_extended) and end the 750-day window at the given date, so that the 500 test days cover:
#   covid    : 2019-01 .. 2020-12  (COVID crash, Feb-Mar 2020)
#   bear2022 : 2021-01 .. 2022-12  (2022 bear market)
#   oos2026  : 2024-09 .. 2026-09  (entirely after the paper's data; contains the live-test period)
WINDOWS = {'paper': dict(end=None, source='paper'), 'covid': dict(end='2020-12-31', source='extended'),
           'bear2022': dict(end='2022-12-31', source='extended'), 'oos2026': dict(end='2026-09-11', source='extended')}

# keys 'se' and 'prior' are handled by the job, the rest is passed to policy.run_policy
# the policy adopted for the revision; the ablations below are built from it
FPD_CFG = dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='hyperplane',
               forecast_shrink='adaptive', cost_rule='l1')

VARIANTS = {
    'ra':           dict(),                              # paper's policy with the corrected constrained QP
    'ra_softmax':   dict(solver='softmax'),              # legacy behaviour = what produced the published tables
    'ra_smalbe':    dict(solver='smalbe'),               # Sec. 3.2 algorithm after the fix (should equal 'ra')
    'rn':           dict(risk='neutral'),                # ablation: no FPD risk term (greedy quadratic loss)
    'ra_noforget':  dict(forgetting='none'),             # ablation: plain Bayesian update
    'ra_fixforget': dict(forgetting='fixed', lam=0.99),  # ablation: exponential forgetting
    'ra_nose':      dict(se=False),                      # ablation: no structure estimation (all regressors)
    'ra_flatprior': dict(prior='flat'),                  # ablation: vague textbook prior
    'ra_h5':        dict(h=5, iit=False),                # receding horizon 5 instead of 1 + loss-to-go propagation
    'ra_thompson':  dict(thompson=True),                 # Thompson sampling of the ARX parameters
    # hyperparameter sensitivity (reviewer request): prior shrinkage mu and forgetting priors (alpha0, beta0)
    'ra_mu05':      dict(mu=0.5),
    'ra_mu07':      dict(mu=0.7),
    'ra_mu095':     dict(mu=0.95),
    'ra_ab_a03b06': dict(alpha0=0.3, beta0=0.6),
    'ra_ab_a02b02': dict(alpha0=0.2, beta0=0.2),
    'ra_ab_a05b045': dict(alpha0=0.5, beta0=0.45),
    # the risk weight omega* always hits its search bound (1e3); these cap it to see what the bound does
    'ra_omega1':    dict(omega_max=1.0),
    'ra_omega10':   dict(omega_max=10.0),
    'ra_omega100':  dict(omega_max=100.0),
    # principled elicitations of omega instead of the search bound
    'ra_omega_kld':   dict(omega_rule='unit_kld'),         # KLD(m||m^I) = 1/2
    'ra_omega_pred':  dict(omega_rule='match_pred'),       # ideal mean shift = predicted return
    'ra_omega_fix40': dict(omega_rule='fixed', omega_fixed=40.0),
    # revised ideal (MK, Nov 2026): m^I has the model covariance and the mean omega*a_t. 'ideal' is the
    # stationary point of the unrestricted elicitation integral, 'ideal_simplex' the same integral
    # restricted to the action set; 'prec' weights the mismatch by Sigma^{-1} (the exact KLD), 'sigma'
    # by Sigma as MK's note writes it. All four use the new quadratic loss (act.get_loss_matrix_ideal).
    'ra_ideal':          dict(omega_rule='ideal', ideal_weight='prec'),
    'ra_ideal_sigma':    dict(omega_rule='ideal', ideal_weight='sigma'),
    'ra_ideal_spx':      dict(omega_rule='ideal_simplex', ideal_weight='prec'),
    'ra_ideal_spx_sig':  dict(omega_rule='ideal_simplex', ideal_weight='sigma'),
    # ideal mean omega*Sigma*a_t (the exponential tilt of the published paper), with omega elicited
    # by the same rule: the mismatch term is then exactly the paper's loss -2 omega a'mu + omega^2 a'Sigma a
    'ra_tilt':           dict(omega_rule='ideal', ideal_weight='tilt'),
    'ra_tilt_spx':       dict(omega_rule='ideal_simplex', ideal_weight='tilt'),
    # diagnostic: how strong would the cost ideal have to be for the revised ideal to be usable?
    'ra_ideal_spx_c100': dict(omega_rule='ideal_simplex', ideal_weight='prec', ideal_cost_scale=100.0),
    'ra_ideal_spx_c1e4': dict(omega_rule='ideal_simplex', ideal_weight='prec', ideal_cost_scale=1e4),
    'ra_tilt_spx_c100':  dict(omega_rule='ideal_simplex', ideal_weight='tilt', ideal_cost_scale=100.0),
    'ra_tilt_spx_c1e4':  dict(omega_rule='ideal_simplex', ideal_weight='tilt', ideal_cost_scale=1e4),
    # aggregate (scalar) ideal, Nov 2026: the ideal is stated on the decided scalar z_t = a_t'y_t,
    # m^I = N(omega, sig2) against the induced m = N(a'mu, a'Sigma a), so the penalty carries the
    # genuine portfolio variance and the forecast is tracked rather than levered. 'scalar' elicits
    # omega in closed form on R^N, 'scalar_simplex' on the action set. sig2 is the squared target
    # volatility (annualised, 'ideal_vol_annual') or the variance of the portfolio held ('current').
    'ra_sc':         dict(omega_rule='scalar'),
    'ra_sc_spx':     dict(omega_rule='scalar_simplex'),
    'ra_sc_cur':     dict(omega_rule='scalar_simplex', ideal_vol='current'),
    # what the log-variance barrier is worth: with it dropped the risk part minimises variance
    # instead of targeting sig2, and the square-root LQR design of (21) becomes exact again
    'ra_sc_nobar':   dict(omega_rule='scalar_simplex', ideal_barrier=False),
    'ra_sc_lqr':     dict(omega_rule='scalar_simplex', ideal_barrier=False, scalar_exact=False),
    # sensitivity to the one user input the aggregate ideal still needs
    'ra_sc_v08':     dict(omega_rule='scalar_simplex', ideal_vol_annual=0.08),
    'ra_sc_v25':     dict(omega_rule='scalar_simplex', ideal_vol_annual=0.25),
    'ra_sc_v40':     dict(omega_rule='scalar_simplex', ideal_vol_annual=0.40),
    # the asset-by-asset ideal through the same exact one-step solver, so that the comparison of the
    # two ideals is not confounded by the LQR path's accumulated loss-to-go
    'ra_ideal_spx_ex': dict(omega_rule='ideal_simplex', ideal_weight='prec', ideal_exact=True),
    'ra_tilt_spx_ex':  dict(omega_rule='ideal_simplex', ideal_weight='tilt', ideal_exact=True),
    # MK's reply (Nov 2026): freeze the log-variance term so the optimal rule stays Gaussian and the
    # closed form for omega* is exact, and read sigma_I^2 off Sigma_hat rather than setting it by
    # hand. His (1) is the minimum over the hyperplane 1'a = 1; 'simplex_min' is the minimum actually
    # reachable with a >= 0; 'max_diag' is his conservative alternative (max over the action set).
    'ra_scf_held':   dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current'),
    'ra_scf_hyp':    dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='hyperplane'),
    'ra_scf_spxmin': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='simplex_min'),
    'ra_scf_maxd':   dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='max_diag'),
    # the same, with the forecast shrunk online by the factor the data support (kappa -> 0)
    'ra_scf_shrink': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                          forecast_shrink='adaptive'),
    # with the forecast shrunk, omega* -> 0 and sigma_I^2 becomes the ONLY weight of risk against
    # cost, so MK's question about it is live again precisely in the regime that works
    'ra_scf_shr_hyp':  dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='hyperplane',
                            forecast_shrink='adaptive'),
    'ra_scf_shr_spx':  dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='simplex_min',
                            forecast_shrink='adaptive'),
    'ra_scf_shr_maxd': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='max_diag',
                            forecast_shrink='adaptive'),
    # raising the precision D of the cost ideal, on the best configuration (frozen barrier,
    # sig_I from the held portfolio, forecast shrunk). D = c I under-penalises a proportional cost
    # by 1/(2|da|), so the self-consistent value is a few hundred times larger.
    'ra_d1e1': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=10.0),
    'ra_d1e2': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=100.0),
    'ra_d1e3': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=1e3),
    'ra_d1e4': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=1e4),
    'ra_d1e5': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=1e5),
    'ra_d1e6': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', ideal_cost_scale=1e6),
    'ra_dk3': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', cost_rule='risk', cost_kappa=1e-3),
    'ra_dk2': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', cost_rule='risk', cost_kappa=1e-2),
    'ra_dk1': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', cost_rule='risk', cost_kappa=1e-1),
    'ra_dl1': dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='current',
                        forecast_shrink='adaptive', cost_rule='l1'),
    # ---- the policy adopted for the revision (Nov 2026) ----
    # Aggregate ideal on the portfolio return; log-variance term frozen, so the optimal rule stays
    # Gaussian and omega* is exact; sigma_I^2 = [1'Sigma^-1 1]^-1 (MK's (1)); forecast shrunk online
    # by the factor the data support; cost precision matched to the true L1 cost.
    'ra_fpd':           dict(FPD_CFG),
    # ablations: each removes one ingredient
    'ra_fpd_noshrink':  dict(FPD_CFG, forecast_shrink='none'),
    'ra_fpd_fixD':      dict(FPD_CFG, cost_rule='fixed'),
    'ra_fpd_spxmin':    dict(FPD_CFG, ideal_vol='simplex_min'),
    'ra_fpd_barrier':   dict(FPD_CFG, ideal_barrier=True),
    # ablations of the learning, as for the submitted policy
    'ra_fpd_noforget':  dict(FPD_CFG, forgetting='none'),
    'ra_fpd_fixforget': dict(FPD_CFG, forgetting='fixed', lam=0.99),
    'ra_fpd_nose':      dict(FPD_CFG, se=False),
    'ra_fpd_flatprior': dict(FPD_CFG, prior='flat'),
    'ra_fpd_mu07':      dict(FPD_CFG, mu=0.7),
    # closed-form elicitation on R^N (eq. for omega*) instead of the integral restricted
    # to Omega_BE, to show the relaxation costs nothing
    'ra_fpd_cf':        dict(FPD_CFG, omega_rule='scalar'),
    'ra_fpd_nf':        dict(FPD_CFG, forgetting='none', mu=0.7),
    # sensitivity of the adopted policy to the quantities the user still sets: the prior
    # shrinkage mu, the prior forgetting weights, and the step-size floor of the L1-matched D
    'ra_fpd_mu05':       dict(FPD_CFG, mu=0.5),
    'ra_fpd_mu095':      dict(FPD_CFG, mu=0.95),
    'ra_fpd_ab_a02b02':  dict(FPD_CFG, alpha0=0.2, beta0=0.2),
    'ra_fpd_ab_a03b06':  dict(FPD_CFG, alpha0=0.3, beta0=0.6),
    'ra_fpd_ab_a05b045': dict(FPD_CFG, alpha0=0.5, beta0=0.45),
    'ra_fpd_floor4':     dict(FPD_CFG, l1_floor=1e-4),
    'ra_fpd_floor2':     dict(FPD_CFG, l1_floor=1e-2),
}
NEW_IDEAL = ['ra_ideal', 'ra_ideal_sigma', 'ra_ideal_spx', 'ra_ideal_spx_sig', 'ra_tilt', 'ra_tilt_spx',
             'ra_ideal_spx_c100', 'ra_ideal_spx_c1e4', 'ra_tilt_spx_c100', 'ra_tilt_spx_c1e4']
SCALAR_IDEAL = ['ra_sc', 'ra_sc_spx', 'ra_sc_cur', 'ra_sc_nobar', 'ra_sc_lqr',
                'ra_sc_v08', 'ra_sc_v25', 'ra_sc_v40', 'ra_ideal_spx_ex', 'ra_tilt_spx_ex']
MK_REPLY = ['ra_scf_held', 'ra_scf_hyp', 'ra_scf_spxmin', 'ra_scf_maxd', 'ra_scf_shrink',
            'ra_scf_shr_hyp', 'ra_scf_shr_spx', 'ra_scf_shr_maxd']
FPD = ['ra_fpd', 'ra_fpd_noshrink', 'ra_fpd_fixD', 'ra_fpd_spxmin', 'ra_fpd_barrier',
       'ra_fpd_noforget', 'ra_fpd_fixforget', 'ra_fpd_nose', 'ra_fpd_flatprior', 'ra_fpd_mu07', 'ra_fpd_cf']
FPD_SENS = ['ra_fpd', 'ra_fpd_mu05', 'ra_fpd_mu07', 'ra_fpd_mu095', 'ra_fpd_ab_a02b02',
            'ra_fpd_ab_a03b06', 'ra_fpd_ab_a05b045', 'ra_fpd_floor4', 'ra_fpd_floor2']
COST_IDEAL = ['ra_d1e1', 'ra_d1e2', 'ra_d1e3', 'ra_d1e4', 'ra_d1e5', 'ra_d1e6',
              'ra_dk3', 'ra_dk2', 'ra_dk1', 'ra_dl1']
SENSITIVITY = ['ra_mu05', 'ra_mu07', 'ra_mu095', 'ra_ab_a03b06', 'ra_ab_a02b02', 'ra_ab_a05b045',
               'ra_omega1', 'ra_omega10', 'ra_omega100', 'ra_omega_kld', 'ra_omega_pred', 'ra_omega_fix40']
MAIN_VARIANTS = ['ra', 'ra_softmax']


def universe_for(base):
    """Tickers with complete data in the window (MRNA/CRWD are missing early in the extended data)."""
    if base.get('source', 'paper') == 'paper':
        return list(data.UNIVERSE20)
    df = data.load_extended()[data.UNIVERSE20]
    win = data.experiment_window(df, base['n_total'] + base['p'], end=base.get('end'))
    return [t for t in data.UNIVERSE20 if not win[t].isna().any()]


def prepare(tickers, base):
    src = data.load_universe() if base.get('source', 'paper') == 'paper' else data.load_extended()
    df = src[list(tickers)]
    win = data.experiment_window(df, base['n_total'] + base['p'], end=base.get('end'))
    assert not win.isna().any().any(), 'NaN returns in window'
    r = win.values
    X = regressors.build_regressor_matrix(r, base['p'])
    return r[base['p']:], X[base['p']:], win.index[base['p']:]


def _to_list(a):
    return np.asarray(a).tolist()


def run_variant_job(job):
    pid, tickers, variant, base, out_dir, quick = job
    path = os.path.join(out_dir, variant, f'p{pid:03d}.json')
    if os.path.exists(path):
        return (variant, pid, 'skip', '')
    try:
        spec = dict(VARIANTS[variant])
        base = dict(base)
        use_se = spec.pop('se', True)
        prior = spec.pop('prior', 'optimal')
        if 'mu' in spec:
            base['mu'] = spec.pop('mu')
        cfg = dict(spec)
        cfg['cost'] = base['cost']

        y, X, dates = prepare(tickers, base)
        N, rho_full = y.shape[1], X.shape[1]
        t_bar, T = base['t_bar'], base['T']
        t_end = len(y) if not quick else min(len(y), T + quick)
        ga = dict(base['ga'])
        if quick:
            ga['max_iter'] = 30

        tic = time.perf_counter()
        if prior == 'optimal':
            V0, G0, delta0 = policy.optimal_prior(y, X, t_bar, base['mu'])
        else:
            V0, G0, delta0 = policy.flat_prior(N, rho_full)
        if use_se:
            mask, ll = policy.structure_estimation(y, X, V0, delta0, t_bar, T, base['mu'], seed=1000 + pid, **ga)
        else:
            mask, ll = np.ones(rho_full, dtype=bool), float('nan')
        V0r, G0r = policy.reduce_prior(V0, N, mask)
        Xr = X[:, mask]
        setup_time = time.perf_counter() - tic

        res = policy.run_policy(y, Xr, T, t_end, G0r, delta0, cfg, seed=2000 + pid)
        wealth, costs, turns = baselines.simulate(res['weights'], y[T:t_end], base['cost'])

        rec = {
            'pid': pid, 'tickers': list(tickers), 'variant': variant, 'cfg': res['cfg'],
            'prior': prior, 'structure_estimation': bool(use_se),
            'dates': [str(d.date()) for d in dates[T:t_end]],
            'wealth': _to_list(wealth), 'weights': _to_list(res['weights']),
            'costs': _to_list(costs), 'turnover': _to_list(turns),
            'forget': _to_list(res['forget']), 'omega': _to_list(res['omega']), 'delta': _to_list(res['delta']),
            'kappa': _to_list(res.get('kappa', [])), 'leverage': _to_list(res.get('leverage', [])),
            'mask': _to_list(mask.astype(int)), 'rho_full': int(rho_full), 'rho_selected': int(mask.sum()),
            'regressor_names': regressors.regressor_names(list(tickers), base['p']),
            'delta0': int(delta0), 'ga_loglik': ll,
            'setup_time_s': setup_time, 'policy_time_s': float(res['step_time'].sum()),
            'step_time_mean_s': float(res['step_time'].mean()), 'n_fallback': int(res['n_fallback']),
            'summary': metrics.summarize(wealth, costs, turns),
        }
        if variant == 'ra':
            # same regressors, classical estimator + optimiser
            Wc = baselines.conditional_mean_variance(y, Xr, T, t_end, lookback=120, gamma=1000.0)  # gamma = the policy's effective omega
            wc, cc, tc = baselines.simulate(Wc, y[T:t_end], base['cost'])
            rec['cond_markowitz120'] = {'wealth': _to_list(wc), 'costs': _to_list(cc), 'turnover': _to_list(tc),
                                        'summary': metrics.summarize(wc, cc, tc)}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            json.dump(rec, fh)
        return (variant, pid, 'ok', f"TR={rec['summary']['total_return']:.3f} rho={mask.sum()} "
                                    f"setup={setup_time:.0f}s policy={rec['policy_time_s']:.0f}s")
    except Exception:
        return (variant, pid, 'fail', traceback.format_exc())


def run_baseline_job(job):
    pid, tickers, base, out_dir, quick = job
    path = os.path.join(out_dir, 'baselines', f'p{pid:03d}.json')
    if os.path.exists(path):
        return ('baselines', pid, 'skip', '')
    try:
        y, X, dates = prepare(tickers, base)
        T = base['T']
        t_end = len(y) if not quick else min(len(y), T + quick)
        test_dates = dates[T:t_end]
        out = {'pid': pid, 'tickers': list(tickers), 'dates': [str(d.date()) for d in test_dates], 'strategies': {}}
        for name, fn in baselines.CLASSICAL.items():
            W = fn(y, T, t_end)
            w, c, tr = baselines.simulate(W, y[T:t_end], base['cost'])
            out['strategies'][name] = {'wealth': _to_list(w), 'costs': _to_list(c), 'turnover': _to_list(tr),
                                       'summary': metrics.summarize(w, c, tr)}
        spy = data.index_returns('SPY').reindex(test_dates).fillna(0.0).values
        w = baselines.index_buyhold_wealth(spy)
        out['strategies']['spy_buyhold'] = {'wealth': _to_list(w), 'summary': metrics.summarize(w)}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            json.dump(out, fh)
        return ('baselines', pid, 'ok', ' '.join(f"{k}={v['summary']['total_return']:.3f}" for k, v in out['strategies'].items()))
    except Exception:
        return ('baselines', pid, 'fail', traceback.format_exc())


def _dispatch(job):
    kind, payload = job
    return run_baseline_job(payload) if kind == 'baselines' else run_variant_job(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='portfolios for the main variants and baselines')
    ap.add_argument('--n-ablation', type=int, default=100, help='portfolios for the ablation variants')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 4))
    ap.add_argument('--variants', type=str, default=','.join(v for v in VARIANTS if v not in SENSITIVITY))
    ap.add_argument('--out', type=str, default=os.path.join(CODE_DIR, 'results', 'bench'))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-baselines', action='store_true')
    ap.add_argument('--window', type=str, default='paper', choices=list(WINDOWS.keys()))
    args = ap.parse_args()
    BASE.update(WINDOWS[args.window])
    if args.window != 'paper' and args.out == os.path.join(CODE_DIR, 'results', 'bench'):
        args.out = os.path.join(CODE_DIR, 'results', f'bench_{args.window}')

    quick = 30 if args.quick else 0
    if args.quick:
        args.n, args.n_ablation = 2, 2
        args.out = os.path.join(CODE_DIR, 'results', 'bench_quick')
        args.workers = min(args.workers, 4)
    os.makedirs(args.out, exist_ok=True)

    universe = universe_for(BASE)
    portfolios = data.sample_portfolios(max(args.n, args.n_ablation), seed=args.seed, universe=universe)
    print(f'window={args.window} universe={len(universe)} tickers', flush=True)
    with open(os.path.join(args.out, 'portfolios.json'), 'w') as fh:
        json.dump({'seed': args.seed, 'window': args.window, 'base': BASE, 'universe': universe, 'portfolios': portfolios}, fh, indent=1)

    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    jobs = []
    if not args.no_baselines:
        jobs += [('baselines', (pid, tk, BASE, args.out, quick)) for pid, tk in enumerate(portfolios[:args.n])]
    for v in variants:
        n_v = args.n if v in MAIN_VARIANTS else args.n_ablation
        jobs += [('variant', (pid, tk, v, BASE, args.out, quick)) for pid, tk in enumerate(portfolios[:n_v])]
    print(f'{len(jobs)} jobs, {args.workers} workers, out={args.out}', flush=True)

    t0 = time.time()
    fail_log = open(os.path.join(args.out, 'failures.log'), 'a')
    done = 0
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for variant, pid, status, msg in pool.imap_unordered(_dispatch, jobs):
            done += 1
            if status == 'fail':
                fail_log.write(f'--- {variant} p{pid:03d}\n{msg}\n')
                fail_log.flush()
                msg = msg.strip().splitlines()[-1]
            print(f'[{done}/{len(jobs)} {time.time() - t0:6.0f}s] {variant:14s} p{pid:03d} {status:4s} {msg}', flush=True)
    fail_log.close()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
