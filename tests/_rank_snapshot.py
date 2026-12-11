"""Seeded rank calls without groups, and a plain-data record of each result.

``tests/rank_groups_none_golden.json`` was made with the code as it was before ``groups`` existed. The test compares the
whole-number and text fields exactly and the float fields to a relative 1e-9.
"""
import warnings
from collections.abc import Mapping

import numpy as np


def plain(x):
    """Mappings as dicts, tuples and arrays as lists, numpy numbers as Python numbers, so that json can store them."""
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def cases(rank):
    rng = np.random.default_rng(2026)
    n = 120
    obs = rng.gamma(4.0, 2.0, n) + 1
    cands = {"A": obs + rng.normal(0, 1, n), "B": obs * 1.2 + rng.normal(0, 0.5, n), "C": obs + rng.normal(0, 2, n) + 1}
    cands["B"][3] = np.nan
    w = rng.uniform(0.5, 3, n)
    w[7] = 0
    labels = np.repeat(np.arange(12), 10)
    clim = rng.normal(5, 1, n)
    runs = {
        "plain": (["MAE", "RMSE", "MB", "R"], {}),
        "stability": (["MAE", "RMSE", "MB", "GMB"], dict(stability=True, seed=3, n_draws=200, n_resamples=60)),
        "blocks_int": (["MAE", "RMSE", "KGE[2]", "KGE"], dict(n_resamples=40, blocks=12, seed=2)),
        "blocks_labels": (["MAE", "RMSE", "NSE"], dict(n_resamples=40, blocks=labels, seed=2)),
        "weights": (["MAE", "RMSE", "MB"], dict(point_weights=w, n_resamples=40, seed=4)),
        "critic": (["MAE", "RMSE", "MB", "R", "NSE"], dict(weights="critic", stability=True, seed=1, n_resamples=30)),
        "ine": (["MAE", "INE"], dict(params={"INE": {"climatology": clim}}, n_resamples=30, seed=1)),
        "ideals": (["MEAN[1]", "MAE"], dict(ideals={"MEAN[1]": 8.0}, n_resamples=20, seed=1)),
    }
    out = {}
    for name, (metrics, kwargs) in runs.items():
        for method in ("promethee", "vikor"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = rank(cands, obs, metrics, method=method, **kwargs)
            rs = r.resampling
            out[f"{name}/{method}"] = plain({
                "order": r.order, "ranks": r.ranks, "notes": r.notes, "repr": repr(r),
                "scores": r.scores, "raw": r.raw, "distances": r.distances,
                "p_rank1": None if rs is None else rs["p_rank1"],
                "resample_ranks": None if rs is None else rs["ranks"],
                "stability": r.stability,
            })
    return out
