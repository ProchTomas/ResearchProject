"""Aggregate results/bench*/ into CSV + LaTeX tables and figures for the paper.

    python bench/report.py                      # results/bench  -> tex/Tables, tex/Images/bench_*.pdf
    python bench/report.py --dir results/bench_oos2026 --tag oos2026
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
from bench import metrics  # noqa: E402

TEX_DIR = os.path.join(os.path.dirname(CODE_DIR), 'article')

PRETTY = {
    'ra_fpd': 'FPD, aggregate ideal', 'ra_fpd_noshrink': 'FPD, forecast not shrunk',
    'ra_fpd_fixD': 'FPD, $D=cI$', 'ra_fpd_spxmin': 'FPD, $\\sigma_I$ from the simplex',
    'ra_fpd_barrier': 'FPD, log term kept', 'ra_fpd_noforget': 'FPD, no forgetting',
    'ra_fpd_fixforget': 'FPD, exponential forgetting', 'ra_fpd_nose': 'FPD, no structure estimation',
    'ra_fpd_flatprior': 'FPD, flat prior', 'ra_fpd_mu07': 'FPD, $\\mu=0.7$',
    'ra_fpd_mu05': r'FPD, $\mu=0.5$', 'ra_fpd_mu095': r'FPD, $\mu=0.95$',
    'ra_fpd_ab_a02b02': r'FPD, $(\alpha_0,\beta_0)=(0.2,0.2)$',
    'ra_fpd_ab_a03b06': r'FPD, $(\alpha_0,\beta_0)=(0.3,0.6)$',
    'ra_fpd_ab_a05b045': r'FPD, $(\alpha_0,\beta_0)=(0.5,0.45)$',
    'ra_fpd_floor4': r'FPD, $\underline{\delta}=10^{-4}$',
    'ra_fpd_floor2': r'FPD, $\underline{\delta}=10^{-2}$',
    'ra_fpd_cf': r'FPD, $\omega^{\ast}$ in closed form',
    'ra': 'Risk-Averse (RA), submitted', 'ra_softmax': 'RA, legacy softmax solver', 'ra_smalbe': 'RA, SMALBE solver',
    'rn': 'Risk-Neutral loss', 'ra_noforget': 'RA, no forgetting', 'ra_fixforget': 'RA, exp. forgetting 0.99',
    'ra_nose': 'RA, no structure est.', 'ra_flatprior': 'RA, flat prior', 'ra_h5': 'RA, horizon 5',
    'ra_thompson': 'RA, Thompson sampling',
    'ra_mu05': r'RA, $\mu=0.5$', 'ra_mu07': r'RA, $\mu=0.7$', 'ra_mu095': r'RA, $\mu=0.95$',
    'ra_ab_a03b06': r'RA, $(\alpha_0,\beta_0)=(0.3,0.6)$', 'ra_ab_a02b02': r'RA, $(\alpha_0,\beta_0)=(0.2,0.2)$',
    'ra_ab_a05b045': r'RA, $(\alpha_0,\beta_0)=(0.5,0.45)$',
    'ra_omega1': r'RA, $\omega_{\max}=1$', 'ra_omega10': r'RA, $\omega_{\max}=10$', 'ra_omega100': r'RA, $\omega_{\max}=100$',
    'ra_omega_kld': r'RA, $\omega$: unit KLD', 'ra_omega_pred': r'RA, $\omega$: match prediction', 'ra_omega_fix40': r'RA, $\omega=40$',
    'ew_rebalanced': 'Equal-weight, rebalanced', 'ew_buyhold': 'Equal-weight, buy \\& hold',
    'inverse_vol60': 'Inverse volatility (60d)', 'minvar120': 'Min-variance (120d)', 'minvar250': 'Min-variance (250d)',
    'markowitz120': 'Mean-variance (120d)', 'markowitz250': 'Mean-variance (250d)',
    'markowitz120_costaware': 'Mean-variance, cost-aware (120d)', 'cond_markowitz120': 'ARX-conditional mean-variance',
    'spy_buyhold': 'S\\&P 500 (SPY) buy \\& hold',
}
ORDER_MAIN = ['ra_fpd', 'ew_rebalanced', 'ew_buyhold', 'inverse_vol60', 'minvar120', 'minvar250',
              'markowitz120', 'markowitz250', 'markowitz120_costaware', 'cond_markowitz120', 'spy_buyhold']
ORDER_ABL = ['ra_fpd', 'ra_fpd_noshrink', 'ra_fpd_fixD', 'ra_fpd_barrier', 'ra_fpd_spxmin',
             'ra_fpd_noforget', 'ra_fpd_fixforget', 'ra_fpd_nose', 'ra_fpd_flatprior',
             'ra_fpd_mu07', 'ra_fpd_cf']
ORDER_SENS = ['ra_fpd', 'ra_fpd_mu05', 'ra_fpd_mu07', 'ra_fpd_mu095', 'ra_fpd_ab_a02b02',
              'ra_fpd_ab_a03b06', 'ra_fpd_ab_a05b045', 'ra_fpd_floor4', 'ra_fpd_floor2']
COLS = [('total_return', 'total return', '{:.3f}'), ('ann_return', 'ann. return', '{:.1%}'),
        ('ann_vol', 'ann. vol.', '{:.1%}'), ('sharpe_annual', 'Sharpe (ann.)', '{:.2f}'),
        ('max_drawdown', 'max DD', '{:.1%}'), ('calmar', 'Calmar', '{:.2f}'),
        ('turnover_daily', 'turnover/day', '{:.1%}'), ('cost_total', 'cost paid', '{:.1%}')]

# categorical slots (validated reference palette, fixed order)
C = {'ra_fpd': '#2a78d6', 'ra': '#8c8c8c', 'ra_softmax': '#eb6834', 'ew_rebalanced': '#1baf7a', 'minvar120': '#eda100',
     'markowitz120': '#e87ba4', 'spy_buyhold': '#008300', 'ra_noforget': '#4a3aa7', 'rn': '#e34948',
     'ra_fpd_noforget': '#4a3aa7'}
GREY = '#52514e'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e3', 'grid.linewidth': 0.5, 'legend.frameon': False,
                     'font.family': 'serif'})


# ---------------------------------------------------------------- loading
def load(out_dir):
    rows, wealth, dates, diag = [], {}, {}, {}
    for f in sorted(glob.glob(os.path.join(out_dir, 'baselines', 'p*.json'))):
        rec = json.load(open(f))
        pid = rec['pid']
        dates[pid] = pd.to_datetime(rec['dates'])
        for name, s in rec['strategies'].items():
            rows.append({'pid': pid, 'strategy': name, 'n_assets': len(rec['tickers']), **s['summary']})
            wealth.setdefault(name, {})[pid] = np.asarray(s['wealth'])
    for vdir in sorted(glob.glob(os.path.join(out_dir, '*'))):
        v = os.path.basename(vdir)
        if not os.path.isdir(vdir) or v == 'baselines':
            continue
        for f in sorted(glob.glob(os.path.join(vdir, 'p*.json'))):
            rec = json.load(open(f))
            pid = rec['pid']
            dates.setdefault(pid, pd.to_datetime(rec['dates']))
            rows.append({'pid': pid, 'strategy': v, 'n_assets': len(rec['tickers']), **rec['summary'],
                         'rho_full': rec['rho_full'], 'rho_selected': rec['rho_selected'],
                         'setup_time_s': rec['setup_time_s'], 'step_time_mean_s': rec['step_time_mean_s'],
                         'n_fallback': rec['n_fallback']})
            wealth.setdefault(v, {})[pid] = np.asarray(rec['wealth'])
            diag.setdefault(v, {})[pid] = {k: np.asarray(rec[k]) for k in ('forget', 'omega', 'delta', 'weights', 'mask')}
            diag[v][pid]['regressor_names'] = rec['regressor_names']
            if 'cond_markowitz120' in rec:
                s = rec['cond_markowitz120']
                rows.append({'pid': pid, 'strategy': 'cond_markowitz120', 'n_assets': len(rec['tickers']), **s['summary']})
                wealth.setdefault('cond_markowitz120', {})[pid] = np.asarray(s['wealth'])
    df = pd.DataFrame(rows)
    return df, wealth, dates, diag


def common_pids(df, strategies):
    sets = [set(df.loc[df.strategy == s, 'pid']) for s in strategies if s in set(df.strategy)]
    return sorted(set.intersection(*sets)) if sets else []


# ---------------------------------------------------------------- LaTeX helpers
def tex_escape(s):
    return s.replace('%', '\\%').replace('_', '\\_')


def write_table(path, header, rows, caption, label, align=None):
    align = align or ('l' + 'r' * (len(header) - 1))
    size = '\\footnotesize' if len(header) > 8 else '\\small'
    lines = ['\\begin{table*}[ht!]', '\\centering', size, '\\setlength{\\tabcolsep}{4pt}',
             f'\\begin{{tabular}}{{{align}}}', '\\hline',
             ' & '.join(header) + ' \\\\', '\\hline']
    lines += [' & '.join(r) + ' \\\\' for r in rows]
    lines += ['\\hline', '\\end{tabular}', f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\end{table*}', '']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))


def fmt(v, f):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '--'
    return f.format(v).replace('%', '\\%')


def pstr(p):
    if not np.isfinite(p):
        return '--'
    return '$<$0.001' if p < 1e-3 else f'{p:.3f}'


# ---------------------------------------------------------------- tables
def table_metrics(df, order, pids, path, caption, label, stat='mean'):
    sub = df[df.pid.isin(pids)]
    header = ['strategy'] + [c[1] for c in COLS]
    rows = []
    for s in order:
        g = sub[sub.strategy == s]
        if g.empty:
            continue
        agg = g.mean(numeric_only=True) if stat == 'mean' else g.median(numeric_only=True)
        rows.append([PRETTY.get(s, s)] + [fmt(agg.get(c[0], np.nan), c[2]) for c in COLS])
    write_table(path, header, rows, caption + f' ({stat} over {len(pids)} portfolios).', label)


def table_paired(df, cand, order, pids, path, caption, label):
    sub = df[df.pid.isin(pids)].set_index(['strategy', 'pid'])
    header = ['benchmark', '$\\Delta$Sharpe', '95\\% CI', '$p$', 'win rate',
              '$\\Delta$max DD', '$p$', '$\\Delta$total ret.', '$p$']
    rows, out = [], []
    a = sub.loc[cand]
    for s in order:
        if s == cand or s not in sub.index.get_level_values(0):
            continue
        b = sub.loc[s].reindex(a.index)
        sh = metrics.paired_stats(a.sharpe_annual, b.sharpe_annual)
        dd = metrics.paired_stats(a.max_drawdown, b.max_drawdown)      # higher (less negative) is better
        tr = metrics.paired_stats(a.total_return, b.total_return)
        rows.append([PRETTY.get(s, s), f"{sh['mean_diff']:+.2f}", f"[{sh['ci_lo']:+.2f}, {sh['ci_hi']:+.2f}]",
                     pstr(sh['wilcoxon_p']), f"{sh['win_rate']:.0%}".replace('%', '\\%'),
                     f"{dd['mean_diff']:+.1%}".replace('%', '\\%'), pstr(dd['wilcoxon_p']),
                     f"{tr['mean_diff']:+.3f}", pstr(tr['wilcoxon_p'])])
        out.append({'candidate': cand, 'benchmark': s, **{f'sharpe_{k}': v for k, v in sh.items()},
                    **{f'mdd_{k}': v for k, v in dd.items()}, **{f'tr_{k}': v for k, v in tr.items()}})
    write_table(path, header, rows, caption, label)
    return pd.DataFrame(out)


def table_runtime(df, order, path, label):
    header = ['variant', 'regressors selected', 'setup [s]', 'time / step [s]', 'fallbacks']
    rows = []
    for s in order:
        g = df[df.strategy == s]
        if g.empty or 'rho_selected' not in g or g.rho_selected.isna().all():
            continue
        rows.append([PRETTY.get(s, s), f"{g.rho_selected.mean():.0f} / {g.rho_full.mean():.0f}",
                     f"{g.setup_time_s.mean():.1f}", f"{g.step_time_mean_s.mean():.2f}", f"{g.n_fallback.sum():.0f}"])
    write_table(path, header, rows, 'Computational cost per portfolio (means): regressors kept by the structure '
                'estimation out of the full set, prior + structure estimation time, and wall time per trading day of '
                'the online loop (single core).', label)


# ---------------------------------------------------------------- figures
def fig_wealth(wealth, dates, pids, path, strategies=('ra_fpd', 'ew_rebalanced', 'ew_buyhold', 'minvar250', 'spy_buyhold')):
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    d = dates[pids[0]]
    for s in strategies:
        if s not in wealth:
            continue
        M = np.array([wealth[s][p] for p in pids if p in wealth[s]])
        med = np.median(M, axis=0)
        x = np.concatenate([[d[0] - pd.Timedelta(days=1)], d])[:len(med)]
        if s == 'ra_fpd':
            ax.fill_between(x, np.quantile(M, 0.25, axis=0), np.quantile(M, 0.75, axis=0), color=C['ra_fpd'], alpha=0.15, lw=0)
        ax.plot(x, med, color=C.get(s, GREY), lw=1.6 if s == 'ra_fpd' else 1.2, ls='--' if s == 'spy_buyhold' else '-',
                label=PRETTY[s].replace('\\&', '&'))
    ax.set_ylabel('median cumulative wealth')
    ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def fig_sharpe_box(df, order, pids, path):
    sub = df[df.pid.isin(pids)]
    data, labels, colors = [], [], []
    for s in order:
        g = sub[sub.strategy == s]
        if g.empty:
            continue
        data.append(g.sharpe_annual.values)
        labels.append(PRETTY[s].replace('\\&', '&'))
        colors.append(C.get(s, '#b8b7b0'))
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops={'color': '#0b0b0b', 'lw': 1.2})
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
        patch.set_linewidth(0.6)
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel('annualised Sharpe ratio')
    fig.tight_layout()
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def fig_scatter(df, pids, path, a='ra_fpd', b='ew_rebalanced'):
    sub = df[df.pid.isin(pids)].set_index(['strategy', 'pid'])
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for s in (b, a):
        g = sub.loc[s]
        ax.scatter(g.ann_vol, g.ann_return, s=12, color=C.get(s, GREY), alpha=0.7, edgecolors='white', linewidths=0.5,
                   label=PRETTY[s].replace('\\&', '&'))
    ax.set_xlabel('annualised volatility')
    ax.set_ylabel('annualised return')
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def fig_forgetting(diag, wealth, dates, pids, path, shock=('2025-04-02', '2025-04-09')):
    """Forgetting weights of the proposed policy and what dropping them does to the drawdown."""
    ref = 'ra_fpd' if 'ra_fpd' in diag else 'ra'
    off = ref + '_noforget' if ref + '_noforget' in wealth else 'ra_noforget'
    pids = [p for p in pids if p in diag[ref] and p in wealth.get(off, {})]
    if not pids:
        return
    d = dates[pids[0]]
    F = np.array([diag[ref][p]['forget'] for p in pids])            # (P, T, 3)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.0), sharex=True)
    ax = axes[0]
    for k, (name, col) in enumerate(zip(('$\\alpha$ (old statistic)', '$\\beta$ (updated statistic)', '$\\gamma$ (prior)'),
                                        ('#2a78d6', '#eb6834', '#1baf7a'))):
        ax.plot(d[:F.shape[1]], np.median(F[:, :, k], axis=0), color=col, lw=1.2, label=name)
    ax.set_ylabel('median forgetting weight')
    ax.legend(fontsize=6, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    ax = axes[1]
    for s, col in ((ref, C[ref]), (off, C[off]), ('ew_rebalanced', C['ew_rebalanced'])):
        if s not in wealth:
            continue
        M = np.array([wealth[s][p] for p in pids if p in wealth[s]])
        dd = M / np.maximum.accumulate(M, axis=1) - 1.0
        ax.plot(d[:M.shape[1] - 1], np.median(dd[:, 1:], axis=0), color=col, lw=1.2, label=PRETTY[s].replace('\\&', '&'))
    ax.set_ylabel('median drawdown')
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=1.8)
    if shock is not None and pd.Timestamp(shock[0]) >= d[0] and pd.Timestamp(shock[1]) <= d[-1]:
        for a_ in axes:
            a_.axvspan(pd.Timestamp(shock[0]), pd.Timestamp(shock[1]), color='#e34948', alpha=0.15, lw=0)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def fig_ablation(paired, path):
    if paired.empty:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    labels = [PRETTY[b].replace('\\&', '&') for b in paired.benchmark]
    y = np.arange(len(labels))
    diff = -paired.sharpe_mean_diff.values          # ablation minus RA
    lo, hi = -paired.sharpe_ci_hi.values, -paired.sharpe_ci_lo.values
    ax.barh(y, diff, color='#b8b7b0', height=0.6)
    ax.errorbar(diff, y, xerr=[diff - lo, hi - diff], fmt='none', ecolor='#0b0b0b', elinewidth=0.8, capsize=2)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel('Sharpe (ann.) minus RA: mean, 95% CI')
    fig.tight_layout()
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def selection_frequency(diag, pids, path):
    """How often each regressor *type* is kept by the structure estimation."""
    if 'ra' not in diag:
        return
    counts = {}
    for p in pids:
        if p not in diag['ra']:
            continue
        names, mask = diag['ra'][p]['regressor_names'], diag['ra'][p]['mask']
        for n, m in zip(names, mask):
            typ = n.split('_', 1)[1] if '_' in n else n
            counts.setdefault(typ, [0, 0])
            counts[typ][0] += int(m)
            counts[typ][1] += 1
    df = pd.DataFrame([(k, v[0] / v[1]) for k, v in counts.items()], columns=['regressor', 'kept_frequency'])
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(CODE_DIR, 'results', 'bench'))
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    tag = f'_{args.tag}' if args.tag else ''
    tdir = os.path.join(TEX_DIR, 'Tables')
    idir = os.path.join(TEX_DIR, 'Images')
    os.makedirs(tdir, exist_ok=True)

    df, wealth, dates, diag = load(args.dir)
    if df.empty:
        print('no results in', args.dir)
        return
    df.to_csv(os.path.join(args.dir, 'metrics_long.csv'), index=False)
    present = [s for s in ORDER_MAIN if s in set(df.strategy)]
    pids_main = common_pids(df, present)
    present_abl = [s for s in ORDER_ABL if s in set(df.strategy)]
    pids_abl = common_pids(df, present_abl)
    print(f'strategies: {sorted(set(df.strategy))}\nmain: {len(pids_main)} common portfolios, ablation: {len(pids_abl)}')

    table_metrics(df, present, pids_main, os.path.join(tdir, f'bench_mean{tag}.tex'),
                  'Benchmark comparison on the 500 test days 2023-11-03 to 2025-10-31, all strategies on the same '
                  'random 8--12 stock portfolios, 0.2\\% proportional transaction cost', f'tab:bench_mean{tag}', 'mean')
    table_metrics(df, present, pids_main, os.path.join(tdir, f'bench_median{tag}.tex'),
                  'Benchmark comparison, medians', f'tab:bench_median{tag}', 'median')
    paired_main = table_paired(df, 'ra_fpd', present, pids_main, os.path.join(tdir, f'bench_paired{tag}.tex'),
                               'Paired comparison of the proposed policy against every benchmark across portfolios: '
                               'mean difference of the annualised Sharpe ratio with bootstrap 95\\% CI, Wilcoxon '
                               'signed-rank $p$-value, fraction of portfolios in which it is better; the same for '
                               'maximum drawdown (positive = smaller drawdown) and total return.', f'tab:bench_paired{tag}')
    paired_main.to_csv(os.path.join(args.dir, f'paired_ra_vs_benchmarks{tag}.csv'), index=False)
    if 'ra_softmax' in present:
        table_paired(df, 'ra_softmax', present, pids_main, os.path.join(tdir, f'bench_paired_softmax{tag}.tex'),
                     'Paired comparison of the legacy (softmax) policy against every benchmark.', f'tab:bench_paired_softmax{tag}')
    if pids_abl:
        table_metrics(df, present_abl, pids_abl, os.path.join(tdir, f'ablation_mean{tag}.tex'),
                      'Ablation study: each row removes or replaces one component of the proposed policy', f'tab:ablation{tag}', 'mean')
        paired_abl = table_paired(df, 'ra_fpd', present_abl, pids_abl, os.path.join(tdir, f'ablation_paired{tag}.tex'),
                                  'Paired comparison of the proposed policy against its ablations.', f'tab:ablation_paired{tag}')
        paired_abl.to_csv(os.path.join(args.dir, f'paired_ra_vs_ablations{tag}.csv'), index=False)
        fig_ablation(paired_abl, os.path.join(idir, f'bench_ablation{tag}'))
    present_sens = [s for s in ORDER_SENS if s in set(df.strategy)]
    pids_sens = common_pids(df, present_sens) if len(present_sens) > 1 else []
    if pids_sens:
        table_metrics(df, present_sens, pids_sens, os.path.join(tdir, f'sensitivity_mean{tag}.tex'),
                      r'Sensitivity of the proposed policy to the quantities the user sets: prior shrinkage $\mu$, prior forgetting weights $(\alpha_0,\beta_0)$, step-size floor $\underline{\delta}$', f'tab:sensitivity{tag}', 'mean')
        table_paired(df, 'ra_fpd', present_sens, pids_sens, os.path.join(tdir, f'sensitivity_paired{tag}.tex'),
                     'Paired comparison of the adopted values against the alternatives.', f'tab:sensitivity_paired{tag}')
    table_runtime(df, present_abl or present, os.path.join(tdir, f'runtime{tag}.tex'), f'tab:runtime{tag}')

    fig_wealth(wealth, dates, pids_main, os.path.join(idir, f'bench_wealth{tag}'))
    fig_sharpe_box(df, present, pids_main, os.path.join(idir, f'bench_sharpe{tag}'))
    fig_scatter(df, pids_main, os.path.join(idir, f'bench_scatter{tag}'))
    fig_forgetting(diag, wealth, dates, pids_main, os.path.join(idir, f'bench_forgetting{tag}'))
    sf = selection_frequency(diag, pids_main, os.path.join(args.dir, f'regressor_selection{tag}.csv'))

    # console summary
    pd.set_option('display.width', 200)
    summ = df[df.pid.isin(pids_main) & df.strategy.isin(present)].groupby('strategy')[[c[0] for c in COLS]].mean().reindex(present)
    print('\n=== MEANS (main) ===\n', summ.round(4))
    print('\n=== RA vs benchmarks (Sharpe) ===\n', paired_main[['benchmark', 'sharpe_mean_diff', 'sharpe_ci_lo', 'sharpe_ci_hi', 'sharpe_wilcoxon_p', 'sharpe_win_rate', 'mdd_mean_diff', 'mdd_wilcoxon_p']].round(3))
    if pids_abl:
        summ_a = df[df.pid.isin(pids_abl) & df.strategy.isin(present_abl)].groupby('strategy')[[c[0] for c in COLS]].mean().reindex(present_abl)
        print('\n=== MEANS (ablation) ===\n', summ_a.round(4))
    if sf is not None:
        print('\n=== regressor types kept by structure estimation ===\n', sf.sort_values('kept_frequency', ascending=False).round(2).to_string(index=False))
    if 'ra_fpd' in diag:
        om = np.concatenate([diag['ra_fpd'][p]['omega'] for p in pids_main if p in diag['ra_fpd']])
        print(f'\nomega*: median {np.median(om):.1f}, share at upper bound (1000): {np.mean(om > 999):.1%}')


if __name__ == '__main__':
    main()
