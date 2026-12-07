#!/bin/bash
# The full experimental grid of the paper. Resumable: rerun to fill in missing result files.
set -e
cd "$(dirname "$0")"

# main window: 200 portfolios for the benchmarks, 100 for the ablations and the sensitivity study
python bench/run_benchmarks.py --n 200 --n-ablation 100 --workers 20

# three further 500-day windows, each with its own warm-up
for W in covid bear2022 oos2026; do
  python bench/run_benchmarks.py --window "$W" --n 100 --n-ablation 100 --workers 20 \
         --variants ra_fpd,ra_fpd_mu05,ra_fpd_mu07
done

# tables and figures of the manuscript
python bench/report.py --dir results/bench
python bench/report_regimes.py
python bench/stress_synthetic.py
echo ALL_DONE
