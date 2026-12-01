"""Post-hoc check, NOT one of the pre-fixed pass rules.

Power of the lag test with noisy predictions: predictions are the observations shifted by
2 steps plus white noise (size in SD of the observations); count seeds (of 20) where the
accepted lag is 2, with the chance-level test (n_surrogates=199) and without it (0).
Writes results/posthoc_power.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from generate import MAX_LAG, N_SEEDS, delay, make_observations  # noqa: E402
from error_metrics import error_sources  # noqa: E402

out = {}
for noise in (0.0, 0.25, 0.5, 1.0):
    row = {}
    for ns in (199, 0):
        hits, gains = 0, []
        for seed in range(N_SEEDS):
            o = make_observations(seed)
            rng = np.random.default_rng(30_000 + seed)
            p = delay(o, 2) + rng.normal(0, noise * o.std(), o.size)
            r = error_sources(o, p, max_lag=MAX_LAG, n_surrogates=ns, seed=seed)
            hits += int(r.lag == 2)
            gains.append(r.lag_gain)
        row[f"lag2_found_with_n_surrogates_{ns}"] = hits
        row["median_gain"] = float(np.median(gains))
    out[f"noise_{noise}_sd"] = row
    print(noise, row)
json.dump(out, open(Path(__file__).parent / "results" / "posthoc_power.json", "w"), indent=1)
