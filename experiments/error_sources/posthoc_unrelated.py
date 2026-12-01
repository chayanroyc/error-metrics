"""Post-hoc check, NOT one of the pre-fixed pass rules.

After the unit tests showed a false lag on two unrelated random series, this counts
how often error_sources accepts a non-zero lag when the predictions are unrelated to
the observations (same settings as the experiment: n = 1440, max_lag = 8, 20 seeds).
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
for kind in ("white_noise", "independent_series_same_generator"):
    lags, gains = [], []
    for seed in range(N_SEEDS):
        o = make_observations(seed)
        if kind == "white_noise":
            p = np.random.default_rng(20_000 + seed).normal(o.mean(), o.std(), o.size)
        else:
            p = make_observations(1000 + seed)
        r = error_sources(o, p, max_lag=MAX_LAG)
        lags.append(r.lag)
        gains.append(r.lag_gain)
    out[kind] = dict(accepted_nonzero=int(sum(l != 0 for l in lags)), seeds=N_SEEDS, lags=lags,
                     median_best_shift_gain=float(np.median(gains)))
    print(kind, out[kind]["accepted_nonzero"], "of", N_SEEDS, "accepted a non-zero lag; lags", lags)
json.dump(out, open(Path(__file__).parent / "results" / "posthoc_unrelated.json", "w"), indent=1)
