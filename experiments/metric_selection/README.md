# Metric-selection experiment

Chooses a small default metric set from known-truth simulations. Method, results and limits: `docs/metric-selection.md`. Nothing here is imported by the package.

Rerun (about 3 minutes for run.py and 1 minute for analyse.py on 14 cores; needs numpy, pandas, scipy, scikit-learn, joblib, matplotlib):

    cd experiments/metric_selection
    python run.py            # writes results/single.csv.gz, cinkus.csv.gz, mixtures.csv.gz, profile_seconds.csv
    python analyse.py        # writes results/summary.json, response_profiles.csv, response_components.csv, and docs/figures/*.png
    python followup.py       # reads mixtures.csv.gz and cinkus.csv.gz, writes results/followup_summary.json

Options for run.py: `--seeds 20 --mixtures 600 --lengths 50 365 3650 --workers N`. All series are seeded, so reruns give identical numbers.

Raw outputs are not in git (they are in `.gitignore`): `results/*.csv.gz` (single, cinkus, mixtures; 1 to 2 MB each) and `results/response_components.csv` (0.5 MB). Run the three commands above to regenerate them. Small summaries are tracked: `summary.json`, `followup_summary.json`, `response_profiles.csv`, `profile_seconds.csv`, `cinkus_single_metrics.csv`, and the logs.

Files: `generate.py` (base series and the six error recipes), `run.py` (every metric output per simulated pair), `analyse.py` (analyses A to E; decision thresholds are at its top and were fixed before results were read), `followup.py` (ceiling, oracle features and candidate-set comparison; added after seeing results). Recipe tests: `tests/test_metric_selection_recipes.py`.
