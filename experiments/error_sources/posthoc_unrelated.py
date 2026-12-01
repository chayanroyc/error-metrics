"""Post-hoc check, NOT one of the pre-fixed pass rules.

Counts
how often error_sources accepts a non-zero lag when the predictions are unrelated to
the observations (same settings as the experiment: n = 1440, max_lag = 8, 20 seeds).
Run for the automatic bootstrap block length and for 24 and 72 steps.
Two kinds of unrelated predictions: white noise, and an independent series from the
same generator (same diurnal cycle period, so a spurious phase match is possible).
Writes results/posthoc_unrelated.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from generate import MAX_LAG, N_SEEDS, make_observations  # noqa: E402
from error_metrics import error_sources  # noqa: E402

out = {}
for blen in (None, 24, 72):
    for kind in ("white_noise", "independent_series_same_generator"):
        lags = []
        for seed in range(N_SEEDS):
            o = make_observations(seed)
            if kind == "white_noise":
                p = np.random.default_rng(20_000 + seed).normal(o.mean(), o.std(), o.size)
            else:
                p = make_observations(1000 + seed)
            lags.append(error_sources(o, p, max_lag=MAX_LAG, block_length=blen, seed=seed).lag)
        key = f"{kind}_block_{'auto' if blen is None else blen}"
        out[key] = dict(accepted_nonzero=int(sum(l != 0 for l in lags)), seeds=N_SEEDS, lags=lags)
        print(key, out[key]["accepted_nonzero"], "of", N_SEEDS, "accepted a non-zero lag")
json.dump(out, open(Path(__file__).parent / "results" / "posthoc_unrelated.json", "w"), indent=1)
