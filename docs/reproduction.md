# Reproduction instructions

## Environment
- Reported runs: Google Colab, CPU runtime, shap 0.54.1, xgboost 3.4.1 (see `requirements.txt`).
- Local: `pip install -r requirements.txt` or `conda env create -f environment.yml`.

## Study 1
1. Run `study1/src/shap_saf_study1.py --n-seeds 20 --out <dir>` (or the notebook). Seeds 1-20; resumable (finished seeds are skipped).
2. Run `analyze_study1.py --results <dir>` to print and save Tables A-E and the paired tests.
3. Run `make_figures.py --results <dir>` to create Figs 1-2 (300 dpi).

Runtime: about 380 s per seed on a Colab CPU runtime (all six configurations), i.e. about 2 h for 20 seeds.

## What to expect
- The archived CSVs in `study1/results/` are the reference for the numbers in the paper.
- A fresh run uses the same seeds but may differ slightly with other library versions or hardware; qualitative conclusions should hold.
- Aggregates reported in the paper (mean +/- SD over 20 seeds) can be recomputed from `study1_results.csv` and `study1_perf.csv`.

## Study 2 (optional, exploratory)
See `study2/README.md`. Requires downloading WESAD (about 2.1 GB) and the SWELL HRV table yourself.
