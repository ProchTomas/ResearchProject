# Bayesian Adaptive Portfolio Optimisation Exploiting Fully Probabilistic Design

Code, data and manuscript for

> T. Procházka, M. Kárný, *Bayesian Adaptive Portfolio Optimisation Exploiting Fully Probabilistic
> Design*, submitted to **Omega**.

The repository contains everything needed to regenerate every table and figure of the experimental
section from a single script.

## Layout

| path | content |
|---|---|
| `article/` | LaTeX sources and compiled PDFs of the paper (`omega.pdf`), the complementary material (`supplement.pdf`) and the response to the reviewers |
| `code/` | the method and the experiment harness (below) |
| `code/data/` | daily returns used by the experiments |
| `app/` | a separate desktop prototype that runs the allocation interactively; not part of the paper |

### `code/`

| path | content |
|---|---|
| `func.py` | Bayesian ARX learning: square-root update of the sufficient statistic, optimal prior, structure estimation by a genetic search, data-based forgetting, and the elicitation of the targeted return |
| `act.py` | decision design: the quadratic loss implied by the fully probabilistic design, the square-root Riccati recursion, and the constrained quadratic programme on the simplex (SLSQP reference and the SMALBE solver) |
| `bench/policy.py` | one online run: predict, calibrate the forecast, elicit `omega*`, build the loss, solve for the allocation, update the statistic |
| `bench/run_benchmarks.py` | the grid: random portfolios, every strategy and ablation on the same portfolios and days |
| `bench/baselines.py` | equal weight, inverse volatility, minimum variance and mean variance (Ledoit–Wolf), the ARX-conditional allocation, the index, and the common wealth simulator that charges every strategy identically |
| `bench/report.py`, `bench/report_regimes.py` | aggregation into the `article/Tables/*.tex` and `article/Images/*.pdf` of the manuscript |
| `bench/stress_synthetic.py` | the synthetic stress test of the forgetting (Sec. S8) |
| `tests/` | `test_solver.py` (the constrained solvers agree with an independent reference and with brute force), `test_scalar_ideal.py` and `test_new_ideal.py` (the loss, its square root and the elicitation against numerical integration), `probe_forecast.py` (quality of the raw ARX forecast) |

## Reproducing the experiments

Python 3.10 or newer; `pip install -r requirements.txt`.

```bash
cd code
python tests/test_solver.py                     # solver sanity check, seconds
python tests/test_scalar_ideal.py               # the loss and the elicitation, seconds
python bench/run_benchmarks.py --quick          # 2 portfolios x 30 days, ~20 s
./run_all.sh                                    # the full grid, about an hour on 20 cores
python bench/report.py --dir results/bench      # -> ../article/Tables, ../article/Images
python bench/report_regimes.py                  # the four-window table
python bench/stress_synthetic.py                # the synthetic stress test
```

`run_benchmarks.py` draws portfolios of 8–12 stocks from the paper's 20-stock universe with a fixed
seed and evaluates every strategy, benchmark and ablation on exactly the same portfolios and days, so
that all comparisons are paired; per-run seeds fix the genetic search. Each portfolio uses 750
trading days: 125 for the optimal prior, 125 for the structure estimation, 500 for the test period.
Wealth is computed for every strategy by the same simulator, which charges 0.2 % of the value
actually traded and does not charge the drift of the weights caused by the realised returns.

Results are written as one JSON per (strategy, portfolio) under `code/results/`, which is not part of
the repository: the full grid is about 2.7 GB. The aggregated tables and figures are in `article/`.

The policy reported in the paper is the variant `ra_fpd` of `run_benchmarks.py`, defined by

```python
FPD_CFG = dict(omega_rule='scalar_simplex', ideal_barrier=False, ideal_vol='hyperplane',
               forecast_shrink='adaptive', cost_rule='l1')
```

and its ablations are the variants `ra_fpd_*`. The dictionary also holds the exploratory variants
behind the design, which the manuscript does not report.

## Data

| file | content |
|---|---|
| `code/data/universe20_returns_dated.csv` | daily simple returns of the 20 stocks of the paper, 2020-02-04 to 2025-10-31, from adjusted closes |
| `code/data/returns_2018_2026.csv` | a re-download of the same universe plus SPY, ^GSPC and ^VIX, 2018-01-03 to 2026-09-11, used for the three further market windows; it agrees with the file above to less than 1e-6 on common dates |
| `code/data/build_returns_from_csv.py` | how the first file was derived from the full S&P 500 download, which is not included here because of its size |

The universe is the 20 least pair-wise correlated stocks among the 100 S&P 500 members with the
highest average daily return in 2021. That screen precedes the test period but is a screen on past
performance; Sec. S9 of the complementary material therefore repeats the study on windows before and
after it, and every table reports the S&P 500.

## Note on earlier results

The experiments were rerun after four implementation errors were corrected, the first of which
changes all numbers published earlier: the inner loop of the constrained solver returned its starting
point, so the earlier tables described the softmax of the unconstrained action rather than the
constrained optimum. `tests/test_solver.py` guards against a recurrence. The remaining three
concerned under- and overflow of determinants of high-dimensional statistics, a wrong block in the
structure criterion, and the prior factor after the regressor set is reduced.
