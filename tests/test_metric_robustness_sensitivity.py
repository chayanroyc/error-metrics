"""The stability checks of the metric-robustness experiment reuse the decision of analyse.py."""
from pathlib import Path

import numpy as np
import pytest

from _scripts import load_experiment
from test_metric_robustness_recipes import run_main

G = load_experiment("metric_robustness")
CELL = ("unordered", 10, "normal")
OTHER_CELL = ("unordered", 10, "heavy")
SEEDS = 10
# A few outputs of every question keep the scoring fast. The reported-only outputs must stay in event agreement.
SUBSET = {"bias": ["MB", "SMAdecomposition[1]"], "spread": ["KGE[2]", "SMAdecomposition[0]"],
          "distribution": ["KSI", "BDSdecomposition[2]"], "pattern": ["SpearmanR", "KendallTau"],
          "error size": ["MAE", "MSE"], "relative error size": ["RAE", "MRAE"], "gain": ["SBF", "LCEf[5]"],
          "overall": ["BM", "NSE"], "event frequency": ["EventScores[0]"],
          "event agreement": ["EventScores[7]", "ClassScores[4]"]}


def _modules(monkeypatch):
    """The analysis and sensitivity scripts, which import pandas. A test that loads them is skipped when pandas is missing."""
    pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    import analyse
    import sensitivity

    return analyse, sensitivity


def synthetic(A, cell, seed):
    """Seed-dependent matrices for every key the scoring of a cell reads. All values lie below 1, so every table changes."""
    rng = np.random.default_rng(seed)
    keys = set(A.STRESS_KEYS) | {("undamaged", 0.0)}
    keys |= {k for q in A.QUESTIONS for part in A.question_chains(cell[0], q) for _, _, ks in part for k in ks}
    intended = [A.CUTOFFS[c.split("@")[1]][2] for c in A.SHARE_COLS]
    M = {k: rng.uniform(0.2, 0.9, (SEEDS, len(A.NAMES))) for k in sorted(keys)}
    shares = {k: np.tile(intended, (SEEDS, 1)) for k in keys}
    return M, shares


def scored_subset(A):
    return {q: cols + (A.REPORTED_ONLY if q == A.REPORTED_QUESTION else []) for q, cols in SUBSET.items()}


def fields(res):
    return {(q, c): {k: r[k] for k in ("failed_cells", "n_na", "worst_r2_share", "worst_r3_ratio", "finite_share",
                                       "outlier_rank_shift", "near_zero_rank_shift")}
            for q, records in res.items() for c, r in records.items()}


def test_base_thresholds_and_identity_draw_reproduce_analyse(tmp_path, monkeypatch):
    A, S = _modules(monkeypatch)
    cells = [CELL]
    _, _, _, summary = run_main(tmp_path, monkeypatch, cells, True)
    sd_ratio, _ = A.tuple_components_check()
    cand = A.candidates(sd_ratio)
    scored = {q: cols + (A.REPORTED_ONLY if q == A.REPORTED_QUESTION else []) for q, cols in cand.items()}
    items = [item[:3] for item in S.cell_stream(str(tmp_path / "calibration_raw.csv.gz"), G.CALIBRATION_SEEDS)]
    base = {"defined_min": A.DEFINED_MIN, "react_min": A.REACT_MIN, "ignore_max": A.IGNORE_MAX}
    configs = [{"name": "default", "thresholds": {}, "idx": None},
               {"name": "explicit base", "thresholds": base, "idx": None},
               {"name": "identity", "thresholds": {}, "idx": np.arange(SEEDS)}]
    results = S.score_all(items, scored, configs, workers=1)
    assert fields(results[0]) == fields(results[1]) == fields(results[2])
    for res in results:
        outcome = S.outcome(res)
        for q, record in summary["questions"].items():
            assert outcome[q] == {k: record[k] for k in ("winner", "tie", "decided_by")}, q


def test_each_threshold_moves_only_its_own_rule(monkeypatch):
    A, _ = _modules(monkeypatch)
    M, _ = synthetic(A, CELL, 1)
    cols = [A.NAMES.index(c) for c in SUBSET["bias"]]
    # R3 does not read the middle level of an offset chain. MB is finite there in 90 % of the seeds: R1 fails at 0.99, passes at 0.5.
    M[("offset", -0.5)][0, cols[0]] = np.nan

    def failures(**thresholds):
        fails, *_ = A.evaluate_cell(M, CELL[0], "bias", cols, **thresholds)
        counts = {}
        for found in fails.values():
            for rule, _ in found:
                name = " ".join(rule.split()[:2])  # "R2 reacts (sign)" counts with "R2 reacts"
                counts[name] = counts.get(name, 0) + 1
        return counts

    base = failures()
    assert base["R2 reacts"] > 0 and base["R3 ignores"] > 0 and base["R1 defined"] == 1
    assert "R1 defined" not in failures(defined_min=0.5)
    assert failures(react_min=0.0).get("R2 reacts", 0) == 0 and failures(react_min=1.01)["R2 reacts"] >= base["R2 reacts"]
    assert failures(ignore_max=1e9).get("R3 ignores", 0) == 0 and failures(ignore_max=0.0)["R3 ignores"] >= base["R3 ignores"]
    for rule, kw in (("R1 defined", {"defined_min": 0.5}), ("R2 reacts", {"react_min": 0.0}), ("R3 ignores", {"ignore_max": 1e9})):
        assert {k: v for k, v in failures(**kw).items() if k != rule} == {k: v for k, v in base.items() if k != rule}


def controlled(A, ratios, col):
    """Matrices in which SMAdecomposition[0] (spread question) reacts in every seed except one and ignores damage at a known ratio per seed.

    Target chains move away from the ideal value by 1 per level, and the ignored chains move by ratios[seed] times the largest target
    shift. Seed 0 has an out-of-order second level in each target chain, so R2 holds in 9 of 10 seeds for the largest-versus-smallest comparison.
    """
    M, shares = synthetic(A, CELL, 5)
    target, ignored = A.question_chains(CELL[0], "spread")
    ideal = A.IDEAL[col]
    for key in M:
        M[key][:, col] = ideal
    top = 0.0
    for _, _, keys in target:
        for i, key in enumerate(keys):
            M[key][:, col] = ideal + i
        M[keys[1]][0, col] = ideal + 100.0
        top = max(top, float(len(keys) - 1))
    for _, _, keys in ignored:
        for key in keys[1:]:
            if all(key not in tkeys for _, _, tkeys in target):
                M[key][:, col] = ideal + ratios * top
    return M, shares


def test_duplicated_seeds_count_twice(monkeypatch):
    A, S = _modules(monkeypatch)
    M, shares = synthetic(A, CELL, 2)
    col = A.NAMES.index("MB")
    M[("undamaged", 0.0)][0, col] = np.nan  # MB is undefined in seed 0 only
    scored = scored_subset(A)

    def finite_share(idx):
        acc = S.Accumulator(scored, [{"name": "x", "thresholds": {}, "idx": idx}])
        acc.add_cell(CELL, M, shares)
        return acc.res[0]["bias"]["MB"]["finite_share"]

    assert finite_share(None) == pytest.approx(0.9)
    assert finite_share(np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])) == pytest.approx(0.8)  # seed 0 drawn twice, seed 9 not drawn
    assert finite_share(np.array([1, 1, 1, 2, 3, 4, 5, 6, 7, 8])) == pytest.approx(1.0)  # seed 0 not drawn
    Mr, shares_r = S.resample(M, shares, np.array([3, 3, 0] + [1] * 7))
    key = ("undamaged", 0.0)
    assert np.array_equal(Mr[key][:2], M[key][[3, 3]]) and np.array_equal(shares_r[key][2], shares[key][0])


def test_duplicated_seeds_count_twice_in_the_r2_share_and_the_r3_median(monkeypatch):
    A, S = _modules(monkeypatch)
    col = A.NAMES.index("SMAdecomposition[0]")
    ratios = np.array([0.5] * 5 + [0.01] * 5)  # the median of ratios over all ten seeds is 0.255
    M, shares = controlled(A, ratios, col)
    scored = scored_subset(A)

    def record(idx):
        acc = S.Accumulator(scored, [{"name": "x", "thresholds": {}, "idx": idx}])
        acc.add_cell(CELL, M, shares)
        return acc.res[0]["spread"]["SMAdecomposition[0]"]

    once = record(None)
    assert once["worst_r2_share"] == pytest.approx(0.9) and once["worst_r3_ratio"] == pytest.approx(0.255)
    twice = record(np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8]))  # seed 0 drawn twice
    assert twice["worst_r2_share"] == pytest.approx(0.8)
    assert twice["worst_r3_ratio"] == pytest.approx(0.5)  # seed 0 has ratio 0.5: 6 of 10 draws read 0.5, so the median moves up
    assert record(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 9]))["worst_r2_share"] == pytest.approx(1.0)  # seed 0 not drawn
    assert record(np.array([0] * 6 + [5] * 4))["worst_r3_ratio"] == pytest.approx(0.5)  # seed 0 six times
    assert record(np.array([5] * 6 + [0] * 4))["worst_r3_ratio"] == pytest.approx(0.01)


def test_changed_thresholds_reach_the_scoring_of_cells_and_event_units(monkeypatch):
    A, S = _modules(monkeypatch)
    scored = scored_subset(A)
    col = A.NAMES.index("SMAdecomposition[0]")
    M, shares = controlled(A, np.array([0.05] * 10), col)

    def run(M, shares, **thresholds):
        acc = S.Accumulator(scored, [{"name": "x", "thresholds": thresholds, "idx": None}])
        acc.add_cell(CELL, M, shares)
        return acc.res[0]

    base = run(M, shares)["spread"]["SMAdecomposition[0]"]
    # R2 holds in 9 of 10 seeds and R3 reads 0.05, so the base thresholds pass. A stricter threshold fails the cell.
    assert base["failed_cells"] == 0 and base["worst_r2_share"] == pytest.approx(0.9) and base["worst_r3_ratio"] == pytest.approx(0.05)
    for changed in ({"react_min": 0.95}, {"ignore_max": 0.01}):
        assert run(M, shares, **changed)["spread"]["SMAdecomposition[0]"]["failed_cells"] == 1, changed
    # Event units: relaxed thresholds remove failures that the base thresholds find in the same units.
    M, shares = synthetic(A, CELL, 3)
    default = run(M, shares)
    relaxed = run(M, shares, defined_min=0.0, react_min=0.0, ignore_max=1e9)
    for q in ("event frequency", "event agreement"):
        for c, r in default[q].items():
            assert r["n_units"] > 0 and r["n_units"] == relaxed[q][c]["n_units"]
    assert any(r["failed_cells"] > 0 for q in ("event frequency", "event agreement") for r in default[q].values())
    assert all(r["failed_cells"] == 0 for q in ("event frequency", "event agreement") for r in relaxed[q].values())


def test_merging_cells_equals_scoring_them_together(monkeypatch):
    A, S = _modules(monkeypatch)
    scored = scored_subset(A)
    configs = [{"name": "base", "thresholds": {}, "idx": None},
               {"name": "draw", "thresholds": {}, "idx": np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 9])}]
    items = [(c, *synthetic(A, c, i)) for i, c in enumerate((CELL, OTHER_CELL))]
    together = S.score_all(items, scored, configs, workers=1)
    parts = [S.score_all([item], scored, configs, workers=1) for item in items]
    for total, part in zip(parts[0], parts[1]):
        S.merge_results(total, part)
    assert [fields(r) for r in parts[0]] == [fields(r) for r in together]


def test_draws_are_reproducible_and_with_replacement(monkeypatch):
    _, S = _modules(monkeypatch)
    a, b = S.draw_indices(500, 4, 7), S.draw_indices(500, 4, 7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], S.draw_indices(500, 4, 8)[0])
    assert all(len(x) == 500 and x.min() >= 0 and x.max() < 500 for x in a)
    assert any(len(np.unique(x)) < 500 for x in a)  # a draw of 500 from 500 repeats seeds


def test_seed_report_shares_and_B_choice(monkeypatch):
    A, S = _modules(monkeypatch)
    q = {name: {"winner": None, "tie": [], "decided_by": "x"} for name in A.QUESTIONS}
    win = lambda w: {**q, "bias": {"winner": w, "tie": [], "decided_by": "x"}}
    tie = {**q, "bias": {"winner": None, "tie": ["A", "B"], "decided_by": "x"}}
    outcomes = [win("MB"), win("MB"), win("MAE"), tie]
    report = S.seeds_report(win("MB"), outcomes, {"B": 4})["questions"]["bias"]
    assert report["win_share"] == {"MB": 0.5, "MAE": 0.25}
    assert report["tie_share"] == 0.25 and report["tie_sets"] == {"A | B": 0.25}
    assert report["same_as_base_share"] == 0.5 and report["no_decision_share"] == 0
    B, _, reason = S.choose_B([5.0, 5.0], 50, 14, 7)
    assert B < 200 and "over" in reason
    B, _, reason = S.choose_B([0.01, 0.01], 50, 14, 7)
    assert B == 200 and "fits" in reason
