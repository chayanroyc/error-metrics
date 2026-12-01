"""Post-hoc check, NOT one of the pre-fixed pass rules.

Power of the lag test with noisy predictions: predictions are the observations shifted by
2 steps plus white noise (size in SD of the observations); count seeds (of 20) where the
accepted lag is 2, with the bootstrap range (automatic block length, and 24) and with the 5% gain rule alone (n_boot=0).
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
    for label, kw in (("bootstrap_auto", {}), ("bootstrap_block_24", {"block_length": 24}), ("gain_rule_only", {"n_boot": 0})):
        hits = 0
        for seed in range(N_SEEDS):
            o = make_observations(seed)
            p = delay(o, 2) + np.random.default_rng(30_000 + seed).normal(0, noise * o.std(), o.size)
            hits += int(error_sources(o, p, max_lag=MAX_LAG, seed=seed, **kw).lag == 2)
        row[label] = hits
    out[f"noise_{noise}_sd"] = row
    print(noise, row)
json.dump(out, open(Path(__file__).parent / "results" / "posthoc_power.json", "w"), indent=1)
