# spatial_behaviour experiment

This experiment measures how SPAEF, Esp, MSPAEF and WASPAEF respond to correlation, standard-deviation ratio and mean gap on the synthetic maps of Gomez et al. (2024) and Karpasitis et al. (2026). Nothing here is imported by the package. The method, pass rules, results and limits are in [`docs/spatial-behaviour.md`](../../docs/spatial-behaviour.md).

## Files

- `generate.py`: Matérn correlation (`standard` and `karpasitis_code` forms), `gomez_pair` and `karpasitis_pair`.
- `paper_readings.json`: values read by eye (precision about +-0.05) from Gomez et al. Fig. 2 (SPAEF) and Fig. 4 (WASPAEF), "Undisturbed" series.
- `run.py`: runs both arms and applies the pass rules. The constants and rule functions are at the top of the file. The script writes `results/raw.csv` (not tracked), `results/summary.json` and the figures `docs/figures/spatial_behaviour_*.png`.
- `../../tests/test_spatial_behaviour_recipes.py`: unit tests for the generators.

## Run

    cd experiments/spatial_behaviour
    python run.py        # about 50 seconds; needs numpy, scipy, matplotlib and the package
    python -m pytest ../../tests/test_spatial_behaviour_recipes.py

Seeds are a function of cell and repeat, so runs repeat exactly. `results/summary.json` is identical across reruns in the same environment; it records the numpy and scipy versions. Warnings are errors. The script counts a library warning in `summary.json` (`library_warnings`) and records NaN for that call.

## Settings

All scores are distances (lower is better, 0 is perfect): 1 minus the score for SPAEF, Esp and MSPAEF, and WASPAEF as returned. Each call is `ErrorMetrics(predictions, observations)` with the model map as the predictions.

- Gomez arm: 5 x 5 grid, 100 states (2500 values), standard Matérn (nu = 1.5). rho in {-0.9, -0.3, 0.3, 0.9}, lambda (standard-deviation ratio) in {0.1, 0.7, 1.0, 1.3, 1.9}, delta (mean gap) in {0, 1, 5}. Series are normal and disturbed (transform exp(1 + 0.5 x') of the reference field). 100 seeds per cell. rho, lambda and delta hold exactly in every repeat.
- Karpasitis arm: one 10 x 10 field per repeat, Matérn as coded in the authors' `Metric_evaluation.py` (Zenodo 10.5281/zenodo.15094921). rho as above, lambda in {0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.8}, delta in {0, 1, 3}. Series are normal and skewed (the authors' code, which differs from their Eq. 15). 200 realizations per cell, median reported.
- Diagnostic (Gomez arm only, in `run.py`, not library code): "WASPAEF, figure-matching reading". phi is computed on standardized values re-centred on each series' own mean, so the mean gap enters in raw units. It equals the library phi in the Gomez design, where the reference SD is 1.

## Results

From `results/summary.json` (no library warnings):

- G1: 60 of 60 cells pass, largest miss 0.
- G2: 60 of 60 cells pass, largest miss 0. The library WASPAEF centres and scales each series to SD 1 and adds the mean gap in observation SD units.
- G2-diag: 60 of 60 cells pass, largest miss 0.
- K-M1 to K-M3, K-S1 to K-S5, K-E1 to K-E5, K-W2, K-W3 and K-W4 pass (16 of 17).
- K-W1 fails. At delta = 3 the WASPAEF minimum is at lambda = 1.5 (rho -0.3) and 0.7 (rho 0.3 and 0.9), not 1.0. At delta 3 the curve is nearly flat: the minimum lies 0.009 to 0.023 below the value at lambda 1, against a bootstrap standard error of 0.035 to 0.058, so this design does not resolve where the minimum is. The rule compares the library WASPAEF with a statement Karpasitis et al. make about their own, differently computed WSPAEF.

Rule definitions are in `docs/spatial-behaviour.md` and at the top of `run.py`.
