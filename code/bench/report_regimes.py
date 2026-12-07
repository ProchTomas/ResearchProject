r"""Compact cross-window table: Sharpe / max drawdown / total return of the key strategies in every test window.
    python bench/report_regimes.py  -> tex/Tables/regimes.tex, results/regimes_summary.csv
"""
import os
import sys
import pandas as pd

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
from bench import metrics  # noqa: E402
from bench.report import PRETTY  # noqa: E402

WINDOWS = [('bench_covid', '2019-01 -- 2020-12'),
           ('bench_bear2022', '2021-01 -- 2022-12'),
           ('bench', '2023-11 -- 2025-10'),
           ('bench_oos2026', '2024-09 -- 2026-09')]
ROWS = ['ra_fpd', 'ew_rebalanced', 'ew_buyhold', 'inverse_vol60', 'minvar250', 'markowitz250', 'spy_buyhold']


def main():
    header = ['strategy'] + [r'\multicolumn{3}{c}{' + w[1] + '}' for w in WINDOWS]
    sub = [''] + ['Sharpe', 'max DD', 'return'] * len(WINDOWS)
    table = {r: [PRETTY[r]] for r in ROWS}
    stats_rows = []
    for d, name in WINDOWS:
        df = pd.read_csv(os.path.join(CODE_DIR, 'results', d, 'metrics_long.csv'))
        pids = sorted(set.intersection(*[set(df[df.strategy == s].pid) for s in ROWS]))
        g = df[df.pid.isin(pids)]
        m = g.groupby('strategy')[['sharpe_annual', 'max_drawdown', 'total_return']].mean()
        s = g.set_index(['strategy', 'pid'])
        for r in ROWS:
            sh, dd, tr = m.loc[r]
            star = ''
            if r != 'ra_fpd':
                p = metrics.paired_stats(s.loc['ra_fpd'].sharpe_annual, s.loc[r].reindex(s.loc['ra_fpd'].index).sharpe_annual)
                star = '$^{*}$' if p['wilcoxon_p'] < 0.01 else ''
                stats_rows.append({'window': d, 'benchmark': r, 'n': len(pids), **{f'sharpe_{k}': v for k, v in p.items()}})
            table[r] += [f'{sh:.2f}{star}', f'{dd:.0%}'.replace('%', r'\%'), f'{tr:.2f}']
    rows = [table[r] for r in ROWS]
    caption = (r'\caption{Mean annualised Sharpe ratio, maximum drawdown and total return over 100 random portfolios '
               r'(200 for the paper window) in four 500-day test windows: 2019--2020 contains the COVID crash, '
               r'2021--2022 the 2022 bear market, 2023--2025 is the window of the previous sections, 2024--2026 lies '
               r"after the paper's data. Each window uses its own 250-day warm-up. "
               r'$^{*}$: Sharpe ratio differs from that of the proposed policy at $p<0.01$ (paired Wilcoxon).}')
    lines = [r'\begin{table*}[ht!]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{l' + 'rrr' * len(WINDOWS) + '}', r'\hline',
             ' & '.join(header) + r' \\', ' & '.join(sub) + r' \\', r'\hline']
    lines += [' & '.join(r) + r' \\' for r in rows]
    lines += [r'\hline', r'\end{tabular}', caption, r'\label{tab:regimes}', r'\end{table*}', '']
    path = os.path.join(os.path.dirname(CODE_DIR), 'article', 'Tables', 'regimes.tex')
    open(path, 'w', encoding='utf-8').write('\n'.join(lines))
    pd.DataFrame(stats_rows).to_csv(os.path.join(CODE_DIR, 'results', 'regimes_summary.csv'), index=False)
    print('\n'.join(' | '.join(r) for r in rows))


if __name__ == '__main__':
    main()
