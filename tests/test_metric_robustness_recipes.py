"""Each damage of the metric-robustness experiment must do only what it says."""
import json
from pathlib import Path

import numpy as np
import pytest

from _scripts import load_experiment

G = load_experiment("metric_robustness")


def _run():
    """The run script, which imports pandas. A test that loads it is skipped when pandas is missing."""
    pytest.importorskip("pandas")
    import run

    return run


def _analyse():
    """The analyse script, which imports pandas. A test that loads it is skipped when pandas is missing."""
    pytest.importorskip("pandas")
    import analyse

    return analyse


SMALL = [("unordered", 30), ("series", 50), ("profile", 20), ("map", 10)]
MARGS = G.MARGINALS
NONZERO = [m for m in MARGS if m != "zeros"]
ALL_CELLS = [(a, n, m) for a, n in SMALL for m in MARGS]


def pairs(cell, seed=3):
    return G.make_pairs(cell, seed)


def test_cell_count():
    assert len(G.cells()) == 50
    assert {("unordered", 10, m) for m in MARGS} <= set(G.cells())
    assert {("unordered", 1000, m) for m in MARGS} <= set(G.cells())


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_marginals_finite_and_observed_in_support(cell):
    for dmg, lv, obs, pred in pairs(cell):
        if dmg == "missing":
            continue
        assert np.all(np.isfinite(pred))  # predictions may leave the support (documented), but stay finite
        for x in (obs,):
            assert np.all(np.isfinite(x))
            if dmg in {"mean_sd", "outlier_obs"}:
                continue
            if cell[2] == "skewed":
                assert (x > 0).all()
            if cell[2] == "zeros":
                assert (x >= 0).all()
            if cell[2] == "bounded":
                assert (x >= 0).all()


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_pairing_damage_keeps_observed_values(cell):
    for dmg, lv, obs, pred in pairs(cell):
        if dmg == "noise":
            assert np.array_equal(np.sort(pred.ravel()), np.sort(obs.ravel()))
            assert pred.shape == obs.shape


@pytest.mark.parametrize("cell", [c for c in ALL_CELLS if c[2] in NONZERO])
def test_marginal_damages_keep_ranks(cell):
    for dmg, lv, obs, pred in pairs(cell):
        if dmg in ("offset", "amplitude", "shape"):
            ro = np.argsort(obs.ravel(), kind="stable")
            rp = np.argsort(pred.ravel(), kind="stable")
            assert np.array_equal(ro, rp), (dmg, lv)


@pytest.mark.parametrize("cell", [c for c in ALL_CELLS if c[2] == "zeros"])
def test_zeros_stay_tied_under_amplitude_and_shape(cell):
    ps = pairs(cell)
    obs = ps[0][2]
    assert 0.2 < (obs == 0).mean() < 0.6
    z = obs == 0
    for dmg, lv, o, pred in ps:
        if dmg in ("amplitude", "shape"):
            assert np.ptp(pred[z]) == 0, (dmg, lv)


@pytest.mark.parametrize("arr,n", [("series", 50), ("profile", 20), ("map", 10)])
def test_shift_uses_one_common_overlap(arr, n):
    cell = (arr, n, "normal")
    ps = pairs(cell)
    obs = ps[0][2]
    kmax = G.K_MAX
    for dmg, k, o, p in ps:
        if dmg == "shift":
            k = int(k)
            assert o.shape[0] == n - kmax and p.shape == o.shape
            assert np.array_equal(o, obs[kmax:])
            assert np.array_equal(p, obs[kmax - k:n - k])  # pred[i] = obs[i - k], no wraparound
        if dmg == "shift_ref":
            assert np.array_equal(o, obs[kmax:]) and np.array_equal(p, o)


def test_unordered_has_no_shift():
    assert not any(d.startswith("shift") for d, *_ in pairs(("unordered", 30, "normal")))


@pytest.mark.parametrize("cell", [("series", 50, "normal"), ("map", 10, "heavy")])
def test_error_scaling_multiplies_errors_exactly(cell):
    ps = {(d, lv): (o, p) for d, lv, o, p in pairs(cell)}
    obs, base = ps[("noise", 0.6)]
    for c in G.LEVELS["scaling"]["both"]:
        o, p = ps[("scaling", c)]
        assert np.allclose(np.abs(p - o), c * np.abs(base - obs), rtol=1e-12, atol=0)


def test_same_seed_gives_identical_arrays():
    cell = ("profile", 20, "zeros")
    a, b = pairs(cell, 7), pairs(cell, 7)
    for (d1, l1, o1, p1), (d2, l2, o2, p2) in zip(a, b):
        assert (d1, l1) == (d2, l2)
        assert np.array_equal(o1, o2, equal_nan=True) and np.array_equal(p1, p2, equal_nan=True)
    assert not np.array_equal(pairs(cell, 8)[0][2], a[0][2])


def by_key(cell, seed=3):
    return {(d, lv): (o, p) for d, lv, o, p in pairs(cell, seed)}


def test_noise_is_fresh_for_every_level():
    d = G.draws(("series", 50, "heavy"), 3)
    es = [d["e"][s] for s in G.LEVELS["noise"]["both"]]
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            assert not np.allclose(es[i], es[j])
            assert abs(np.corrcoef(es[i], es[j])[0, 1]) < 0.6
    cell = ("series", 50, "heavy")
    obs = pairs(cell)[0][2]
    for s in (0.2, 0.6, 0.9):
        zp = G.noise_latent(d["z"], d["e"][s], s)
        assert np.array_equal(by_key(cell)[("noise", s)][1], G.reassign(obs, zp, d["perm"]))


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_offset_changes_only_the_mean(cell):
    k = by_key(cell)
    for b in G.LEVELS["offset"]["neg"] + G.LEVELS["offset"]["pos"]:
        o, p = k[("offset", b)]
        assert np.isclose(p.mean() - o.mean(), b * o.std(), rtol=1e-9, atol=1e-12 * o.std())
        assert np.allclose(p.std(), o.std(), rtol=1e-9)
        assert np.allclose(p - o, b * o.std())


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_amplitude_changes_only_the_sd(cell):
    k = by_key(cell)
    for a in G.LEVELS["amplitude"]["neg"] + G.LEVELS["amplitude"]["pos"]:
        o, p = k[("amplitude", a)]
        assert np.isclose(p.mean(), o.mean(), rtol=1e-9, atol=1e-12 * o.std())
        assert np.isclose(p.std(), a * o.std(), rtol=1e-9)
        assert np.array_equal(np.argsort(o.ravel(), kind="stable"), np.argsort(p.ravel(), kind="stable"))


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_shape_keeps_mean_sd_and_ranks(cell):
    k = by_key(cell)
    for g in G.LEVELS["shape"]["neg"] + G.LEVELS["shape"]["pos"]:
        o, p = k[("shape", g)]
        assert np.isclose(p.mean(), o.mean(), rtol=1e-9, atol=1e-9 * o.std())
        assert np.isclose(p.std(), o.std(), rtol=1e-9)
        assert np.array_equal(np.argsort(o.ravel(), kind="stable"), np.argsort(p.ravel(), kind="stable"))
        assert not np.allclose(p, o)


def test_shape_skew_cap_and_ordered_levels():
    cell = ("series", 365, "heavy")
    o = pairs(cell)[0][2]
    z = (o - o.mean()) / o.std()
    assert np.abs(z).max() > 3  # heavy tails: the cap is active
    for g in (0.25, 1.5, -1.5):
        assert np.isclose(G.shape_geff(o, g), g * 3.0 / np.abs(z).max())
    assert G.shape_geff(np.array([1.0, 2.0, 3.0]), 1.0) == 1.0  # max |z| < 3: no cap
    effs = [abs(G.shape_geff(o, g)) for g in (0.25, 0.5, 1.0, 1.5)]
    assert effs == sorted(effs)


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_local_moves_only_the_chosen_points(cell):
    k = by_key(cell)
    n = k[("local", 1.0)][0].size
    moved = None
    for lv in G.LEVELS["local"]["neg"] + G.LEVELS["local"]["pos"]:
        o, p = k[("local", lv)]
        m = p != o
        assert m.sum() == max(1, int(round(0.1 * n)))
        assert np.allclose((p - o)[m], lv * o.std())
        moved = m if moved is None else moved
        assert np.array_equal(m, moved)  # same points at every level


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_unbalanced_net_is_a_fifth_of_m_sd(cell):
    k = by_key(cell)
    n = k[("unbalanced", 1.0)][0].size
    n_a = int(round(0.6 * n))
    net = (n_a - (n - n_a)) / n
    assert abs(net - 0.2) < 0.01
    for lv in G.LEVELS["unbalanced"]["neg"] + G.LEVELS["unbalanced"]["pos"]:
        o, p = k[("unbalanced", lv)]
        assert np.isclose(p.mean() - o.mean(), net * lv * o.std(), rtol=1e-9, atol=1e-12 * o.std())
        assert np.isclose(np.sign(p.mean() - o.mean()), np.sign(lv))
        assert np.allclose(np.abs(p - o), abs(lv) * o.std())
    if n in (30, 50, 20, 100):  # 0.6 n is an integer and the net is exactly 0.2
        o, p = k[("unbalanced", 2.0)]
        assert np.isclose(p.mean() - o.mean(), 0.4 * o.std(), rtol=1e-9)
        o, p = k[("unbalanced", -2.0)]
        assert np.isclose(p.mean() - o.mean(), -0.4 * o.std(), rtol=1e-9)


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_mixed_keeps_the_mean_exactly_and_hits_half(cell):
    k = by_key(cell)
    n = k[("mixed", 1.0)][0].size
    for lv in G.LEVELS["mixed"]["both"]:
        o, p = k[("mixed", lv)]
        assert np.isclose(p.mean(), o.mean(), rtol=1e-12, atol=1e-12 * o.std())
        d = p - o
        assert (d > 0).sum() == n // 2 and (d < 0).sum() == n // 2
        assert np.allclose(np.abs(d[d != 0]), lv * o.std())


def test_mixed_odd_n_drops_the_centre_point():
    o, p = by_key(("series", 365, "normal"))[("mixed", 1.0)]
    assert (p == o).sum() == 1


def test_raw_values_are_the_affine_map_of_the_marginal():
    scales, centres = [], []
    for seed in range(20):
        for cell in [("unordered", 30, m) for m in MARGS]:
            d = G.draws(cell, seed)
            s, c = G.affine(cell, seed)
            obs = pairs(cell, seed)[0][2]
            if cell[2] == "zeros":
                pos, zp = G.zero_pattern(d["z"])
                base = G.zeros_values(pos, zp)
            else:
                base = G.to_marginal(d["z"], cell[2])
            assert np.allclose(obs, c + s * base, rtol=1e-12)
            assert 1e-2 <= s <= 1e2
            if cell[2] in ("normal", "heavy"):
                assert abs(c) <= 3 * s
                centres.append(c / s)
            else:
                assert c == 0.0
                assert obs.min() >= 0.0
            scales.append(s)
    assert max(scales) / min(scales) > 100 and min(centres) < -1 and max(centres) > 1


def test_support_violation_is_recorded():
    cell = ("unordered", 30, "skewed")
    o, p = by_key(cell)[("offset", -2.0)]
    assert G.outside_share(cell, 3, p) > 0
    assert G.outside_share(cell, 3, o) == 0
    assert G.outside_share(("unordered", 30, "normal"), 3, p) == 0


def test_seed_ranges_are_disjoint():
    ev = range(G.EVAL_SEED_START, G.EVAL_SEED_START + 500)
    assert (ev.start, ev.stop) == (1000, 1500)
    for other in (G.CALIBRATION_SEEDS, G.V2_SEEDS):
        assert not set(ev) & set(other)
    assert not set(G.CALIBRATION_SEEDS) & set(G.V2_SEEDS)
    assert (G.CALIBRATION_SEEDS.start, G.CALIBRATION_SEEDS.stop) == (100, 110)


def test_latent_is_standardised_and_matern_is_correlated():
    for arr, n in SMALL:
        z = G.latent(arr, n, np.random.default_rng(0))
        assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9
    z = G.latent("map", 10, np.random.default_rng(1))
    assert np.corrcoef(z[:, :-1].ravel(), z[:, 1:].ravel())[0, 1] > 0.5


def test_tail_safe_is_finite_far_out():
    z = np.array([-30.0, -8.0, 0.0, 8.0, 30.0])
    assert np.all(np.isfinite(G.tail_safe(G._T3, z)))
    assert np.all(np.isfinite(G.tail_safe(G._GAMMA, z)))


def test_non_finite_generated_value_raises():
    with pytest.raises(ValueError):
        G._check_finite(np.array([1.0, np.inf]), "x")


def test_analyse_rules_on_synthetic_matrices():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "metric_robustness"))
    A = _analyse()
    rng = np.random.default_rng(0)
    S, C = 20, 3
    M = {}
    for dmg, lv in [("undamaged", 0.0), ("noise", 0.2), ("noise", 0.9), ("offset", 0.25), ("offset", 2.0)]:
        M[(dmg, lv)] = np.zeros((S, C))
    for lv in (-0.25, -0.5, -1.0, -2.0, 0.5, 1.0):
        M[("offset", lv)] = np.zeros((S, C))
    for lv in (0.4, 0.6, 0.8):
        M[("noise", lv)] = np.zeros((S, C))
    # column 0 reacts to offset only; column 1 also moves with noise; column 2 is NaN under noise
    for lv in (-0.25, -0.5, -1.0, -2.0, 0.25, 0.5, 1.0, 2.0):
        M[("offset", lv)][:] = np.array([lv, lv, lv])
    for lv in (0.2, 0.4, 0.6, 0.8, 0.9):
        M[("noise", lv)][:] = np.array([0.0, lv * 2, np.nan])
    A_QUESTIONS = dict(A.QUESTIONS)
    A.QUESTIONS = {"t": (["offset"], ["noise"])}
    try:
        fails, _, worst, worst3 = A.evaluate_cell(M, "unordered", "t", [0, 1, 2])
    finally:
        A.QUESTIONS = A_QUESTIONS
    assert fails[0] == []
    assert any(r == "R3 ignores" for r, _ in fails[1])
    assert any(r == "R3 ignores" for r, _ in fails[2])  # NaN fails, no nan-dropping
    assert any(r == "R1 defined" for r, _ in fails[2])


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_proportional_and_unit_changes(cell):
    records = by_key(cell)
    obs, _ = records["undamaged", 0.0]
    for levels in G.LEVELS["proportional"].values():
        for gain in levels:
            o, p = records["proportional", gain]
            np.testing.assert_array_equal(o, obs)
            np.testing.assert_array_equal(p, gain * obs)
    o, p = records["proportional", G.UNITS_BASE_GAIN]
    assert np.any(o != p)
    for factor in G.LEVELS["units"]["both"]:
        scaled_o, scaled_p = records["units", factor]
        np.testing.assert_array_equal(scaled_o, factor * o)
        np.testing.assert_array_equal(scaled_p, factor * p)


def test_registry_output_coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    from error_metrics.core import _BEST_VALUES

    sd, _ = A.tuple_components_check()
    assert "SMAdecomposition[0]" not in sd
    groups = A.candidates(sd)
    inventory = A.coverage(groups)
    expected = {"MEAN[0]", "MEAN[1]", "MEDIAN[0]", "MEDIAN[1]", "STD", "IQR", "Gini", "PeakTiming[1]",
                "DiagRatios[0]", "DiagRatios[1]"}
    for parent, ideal in _BEST_VALUES.items():
        if parent in A.REG:
            expected.update([f"{parent}[{i}]" for i in range(len(ideal))] if isinstance(ideal, tuple) else [parent])
    assert set(inventory) == expected
    assert {col.split("[")[0] for col in inventory} == set(A.REG)
    assert groups.keys() == A.QUESTIONS.keys()
    for col, rec in inventory.items():
        assert rec["questions"] == [q for q, cols in groups.items() if col in cols]
        assert bool(rec["questions"]) + ("excluded" in rec) + ("reported_only" in rec) == 1
    assert all(inventory[c]["questions"] == ["relative error size"] for c in ["MAPE", "sMAPE", "MRAE", "MSPE", "RMSPE"])
    assert inventory["PeakTiming[0]"]["arrangements"] == ["series"]
    assert inventory["EventScores[0]"]["questions"] == ["event frequency"]
    assert [c for c, r in inventory.items() if r["questions"] == ["event agreement"]] == (
        [f"EventScores[{i}]" for i in range(4, 8)] + [f"ClassScores[{i}]" for i in range(4, 10)])
    reported = ["EventScores[1]", "EventScores[2]", "EventScores[3]", "EventScores[8]"] + [f"ClassScores[{i}]" for i in range(4)]
    assert set(reported) == set(A.REPORTED_ONLY)
    for col in reported:
        assert inventory[col]["questions"] == [] and "excluded" not in inventory[col]
        assert inventory[col]["scored_under"] == "event agreement" and "reported_only" in inventory[col]
        assert not any(col in cols for cols in groups.values())
    assert not any(c.startswith(("EventScores@", "ClassScores@")) for c in inventory)
    assert all(inventory[f"DiagRatios[{i}]"]["excluded"] == "no fixed ideal" for i in range(2))
    assert inventory["PinballLoss"]["questions"] == ["error size"]
    assert sum("excluded" in r for r in inventory.values()) == 15
    assert inventory["GTcriteria[0]"]["questions"] == ["pattern"]
    assert inventory["GTcriteria[1]"]["questions"] == ["gain"]
    groups["error size"].remove("MSE")
    with pytest.raises(ValueError, match="MSE must have questions"):
        A.coverage(groups)


def test_unit_invariance_uses_damaged_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()

    # On proportional pairs one slope tracks gain, another also responds to changing units.
    gains = ["GTcriteria[1]", "GTcriteria[2]"]
    indices = [A.NAMES.index(c) for c in gains]
    matrices = {}
    for damage in ("proportional", "offset", "units"):
        for _, keys in A.chains(damage, "series"):
            for key, level in keys:
                row = np.ones((1, len(A.NAMES)))
                if key == "proportional":
                    row[:, indices] = level
                if key == "units":
                    row[:, indices] = [G.UNITS_BASE_GAIN, G.UNITS_BASE_GAIN * level]
                matrices[key, level] = row
    fails, _, _, _ = A.evaluate_cell(matrices, "series", "gain", indices)
    assert not fails[indices[0]]
    assert {r for r, _ in fails[indices[1]]} == {"R3 ignores"}


def test_proportional_levels_avoid_tolerance_boundaries():
    for levels in G.LEVELS["proportional"].values():
        for level in levels:
            for ratio in (level, 1 / level):
                assert not np.any(np.isclose(ratio, [0.9, 1.1, 0.8, 1.2, 0.5, 2.0]))


def test_fixed_metric_arguments(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    run = _run()
    from error_metrics import ErrorMetrics

    for scale in (1, 10):
        obs = scale * np.array([1., 2., 3., 4., 5., 6.])
        pred = scale * np.array([2., 4., 5., 2., 6., 8.])
        values = run.compute(pred, obs, "unordered")
        scores = ErrorMetrics(pred, obs).event_scores(threshold=np.median(obs))
        np.testing.assert_allclose([values[f"EventScores[{i}]"] for i in range(9)], scores)
        class_scores = ErrorMetrics(pred, obs).class_scores(threshold=np.median(obs))
        np.testing.assert_allclose([values[f"ClassScores[{i}]"] for i in range(10)], class_scores)
        assert values["PinballLoss"] == pytest.approx(np.abs(pred - obs).mean() / 2)


def test_bias_magnitude_keeps_reaction_and_ignore_checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()

    unsigned = ("MSDdecomposition[1] BVdecomposition[1] BDSdecomposition[1] KSdecomposition[1] "
                "NSEdecomposition[3] MSPAEF[3] MAEdecomposition[1]").split()
    assert set(unsigned) <= set(A.candidates([])["bias"])
    indices = [A.NAMES.index(c) for c in ["MB", *unsigned]]
    matrices = {}
    targets, ignores = A.QUESTIONS["bias"]
    for damage in targets + ignores:
        for _, keys in A.chains(damage, "unordered"):
            for key, level in keys:
                row = A.IDEAL.copy()
                if key in targets:
                    row[indices] += abs(level)
                matrices[key, level] = row[None, :]
    fails, _, _, _ = A.evaluate_cell(matrices, "unordered", "bias", indices)
    assert {rule for rule, _ in fails[indices[0]]} == {"R2 reacts (sign)"}
    assert all(not fails[i] for i in indices[1:])
    matrices["noise", 0.2][:, indices[1]] += 100
    matrices["offset", -0.25][:, indices[2]] = A.IDEAL[indices[2]]
    fails, _, _, _ = A.evaluate_cell(matrices, "unordered", "bias", indices)
    assert {rule for rule, _ in fails[indices[1]]} == {"R3 ignores"}
    assert {rule for rule, _ in fails[indices[2]]} == {"R2 reacts"}


@pytest.mark.parametrize("shape,counts", [((10,), [2, 3, 4]), ((20,), [2, 3, 4]), ((300,), [3, 15, 60]),
                                          ((32, 32), [11, 52, 205])])
def test_outlier_ladder(shape, counts):
    obs = np.arange(np.prod(shape), dtype=float).reshape(shape)
    pairs = {(d, lv): (o, p) for d, lv, o, p in G.robustness_pairs(obs, np.random.default_rng(100))}
    good = pairs["good", 0][1]
    previous = np.zeros(shape)
    for share, count in zip(G.OUTLIER_SHARES, counts):
        o, p = pairs["outlier_obs", share]
        o2, p2 = pairs["outlier_pred", share]
        delta = o - obs
        np.testing.assert_array_equal(p, good)
        np.testing.assert_array_equal(o2, obs)
        np.testing.assert_allclose(p2 - good, delta)
        assert np.count_nonzero(delta) == count
        assert delta.min() < 0 < delta.max()
        assert np.all((np.abs(delta[delta != 0]) / obs.std() >= 5) &
                      (np.abs(delta[delta != 0]) / obs.std() <= 10))
        np.testing.assert_array_equal(delta[previous != 0], previous[previous != 0])
        previous = delta


def test_stress_controls_and_pairwise_deletion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    run = _run()
    records = by_key(("map", 10, "normal"))
    o, p = records["good", 0]
    for centre in [-1e-8, 0, 1e-8]:
        x, y = records["mean_sd", centre]
        assert x.mean() / o.std() == pytest.approx(centre, abs=1e-14)
        np.testing.assert_allclose(y - x, p - o)
    assert np.ptp(records["plateau", .5][0].ravel()[:50]) == 0
    assert np.ptp(records["constant", 1][0]) == 0
    for n in (2, 5):
        assert records["small", n][0].size == n
    x, y = records["missing", .1]
    valid = np.isfinite(x) & np.isfinite(y)
    assert valid.sum() == 90
    expected = run.compute(y[valid], x[valid], "unordered")
    actual = run.compute(y, x, "unordered")
    for c in ("MB", "MAE", "EventScores[0]"):
        assert actual[c] == pytest.approx(expected[c])


def test_stress_evidence_and_decision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    cols = ["MAE", "PinballLoss", "ME"]
    idx = [A.NAMES.index(c) for c in cols]
    M = {k: np.zeros((3, len(A.NAMES))) for k in A.STRESS_KEYS}
    for damage in A.QUESTIONS["error size"][0]:
        for _, keys in A.chains(damage, "series"):
            for k in keys:
                M.setdefault(k, np.zeros((3, len(A.NAMES))))
    for k, row in M.items():
        if k not in A.STRESS_KEYS:
            row[:, idx] = [k[1], k[1] / 2, k[1]**3]
    M["outlier_obs", .20][:, idx] = [1.2, .6, 1.2**3]
    M["mean_sd", -1e-8][0, idx[1]] = np.nan
    for k in [("constant", 1), ("small", 2)]:
        M[k][:, idx] = np.nan
    finite, influence, near_zero = A.stress_evidence(M, ("series", 50, "normal"), "error size", cols)
    np.testing.assert_allclose(finite, [1, 2/3, 1])
    # Cubing the response changes curvature but preserves every percentile.
    assert 0 < influence[0] < 1
    np.testing.assert_allclose(influence, influence[0])
    np.testing.assert_array_equal(near_zero, 0)
    for marginal in ("zeros", "bounded", "skewed"):
        finite, _, _ = A.stress_evidence(M, ("series", 50, marginal), "error size", cols)
        np.testing.assert_array_equal(finite, 1)
    records = [dict(output=c, n_na=0, failed_cells=0, worst_r2_share=1., finite_share=f,
                    outlier_rank_shift=.2, near_zero_rank_shift=0.) for c, f in zip(cols, [1, 2/3, 1])]
    expected = ["MAE / PinballLoss", "ME"]
    assert A.decide(records[::-1], "error size")["tie"] == expected
    records[-1].update(n_na=30)
    assert A.decide(records, "error size")["winner"] == expected[0]
    result = A.decide(records[-1:], "error size")
    assert result["winner"] is None and "30 cells" in result["dropped_outputs"]["ME"]


EVENT_MEMBERS = {"ClassScores[9]", "ClassScores[5]", "EventScores[5]", "ClassScores[0]", "ClassScores[2]"}


def test_formula_families_on_shared_domain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    run = _run()
    rng = np.random.default_rng(109)
    for n, mean in [(10, -2), (30, 4)]:
        obs = rng.normal(mean, 1.5, n)
        pred = rng.normal(-mean, 2, n) - obs
        raw = run.compute(pred, obs, "series")
        mse, mb, sd = raw["MSE"], raw["MB"], obs.std()
        iqr = np.subtract(*np.percentile(obs, [75, 25]))
        normalised = {"KGEdp[3]": mb / sd, "NSEdecomposition[3]": (mb / sd)**2,
                      "MSPAEF[3]": abs(mb) / iqr, "PinballLoss": raw["MAE"] / 2,
                      "RMSE": np.sqrt(mse), "SSE": n * mse, "RSE": np.sqrt(n * mse / (n - 2)),
                      "MAD": np.sign(obs.mean()) * 100 * raw["NMAEp"], "RRSE": np.sqrt(raw["RelSE"]),
                      "NNSE": 1 / (1 + raw["RelSE"]), "LCE": 1 - raw["RAE"],
                      "VAF": 100 * raw["EV"], "MAPE": 100 * raw["RE"]}
        for c in ["NSE", "EC", "SS", "NSEdecomposition[0]"]:
            normalised[c] = 1 - raw["RelSE"]
        csi, hss, pss, pofd, npv = (raw[k] for k in ("EventScores[4]", "EventScores[6]", "EventScores[7]",
                                                     "EventScores[3]", "ClassScores[1]"))
        normalised.update({"ClassScores[9]": (pss + 1) / 2, "ClassScores[5]": 2 * csi / (1 + csi),
                           "EventScores[5]": hss / (2 - hss), "ClassScores[0]": 1 - pofd, "ClassScores[2]": 1 - npv})
        for ref in A.FAMILIES:
            for c in A.FAMILIES[ref].split():
                if c in EVENT_MEMBERS and not (np.isfinite(raw[c]) and np.isfinite(normalised[c])):
                    continue  # a table cell of 0 leaves the score undefined; test_event_formula_families covers finite tables
                assert raw[c] == pytest.approx(normalised.get(c, raw[ref])), c
        assert raw["LCEf[5]"] != pytest.approx(raw["SBF"])


def test_decision_uses_evidence_in_declared_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    base = dict(n_na=0, failed_cells=1, worst_r2_share=.96, finite_share=.995,
                outlier_rank_shift=1., near_zero_rank_shift=1.)
    fields = [("failed_cells", 0), ("worst_r2_share", .98), ("finite_share", 1.),
              ("outlier_rank_shift", .5), ("near_zero_rank_shift", .5)]
    for i, (field, value) in enumerate(fields):
        preferred = dict(base, output="B")
        preferred[field] = value
        other = dict(base, output="A")
        other.update(fields[i+1:])
        result = A.decide([other, preferred], "pattern")
        assert result["winner"] == "B"
        assert result["decided_by"] == A.STEPS[i]
    records = [dict(base, output=c) for c in ["RRSE", "RMSD", "iqRMSE"]]
    assert A.decide(records, "relative error size")["tie"] == ["RMSD", "RRSE", "iqRMSE"]


def write_fake_raw(tmp_path, A, cells, seeds, prefix, share=None):
    """Raw output whose every metric is its ideal plus the damage level. share(tag) is the realized share."""
    pd = pytest.importorskip("pandas")

    run = _run()
    data = []
    rare = [c for c, (p, _, _) in zip(A.NAMES, A.COLS) if p in A.THRESHOLD_VARIANTS and p.split("@")[1] in run.MIN_N]
    for arr, size, marginal in cells:
        keys = [(d, lv) for d, lv, _, _ in pairs((arr, size, marginal))] if size < 1000 else \
            [(d, lv) for d, lv, _, _ in pairs((arr, size, marginal), seed=1)]
        for seed in seeds:
            for damage, level in keys:
                metrics = dict(zip(A.NAMES, A.IDEAL + level))
                small = size * (size if arr == "map" else 1) < 1000
                shares = {c: (share or (lambda t: run.CUTOFFS[t][2]))(c.split("@")[1]) for c in run.SHARE_COLS}
                if small:
                    metrics.update(dict.fromkeys(rare, np.nan))
                    shares.update({f"share@{t}": np.nan for t in run.MIN_N})
                if marginal == "bounded" and damage in ("mean_sd", "outlier_obs"):
                    metrics["MB"] = np.nan
                data.append(dict(arr=arr, size=size, marginal=marginal, seed=seed, damage=damage,
                                 level=level, geff=level, outside=.25, **metrics, **shares))
    pd.DataFrame(data).to_csv(tmp_path / (prefix + "raw.csv.gz"), index=False)
    (tmp_path / (prefix + "timing.csv")).write_text("cell,seconds\n" + "".join(f"{G.cell_name(c)},1\n" for c in cells))
    (tmp_path / (prefix + "wall_seconds.txt")).write_text(f"1 1 {len(seeds)}")


def run_main(tmp_path, monkeypatch, cells, calibration, extra=()):
    import json
    import sys

    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    monkeypatch.setattr(A.G, "cells", lambda: cells)
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyse.py"] + (["--calibration"] if calibration else []) + list(extra))
    # Exercise chunk boundaries both inside and between cells.
    reader = getattr(A.raw_cells, "original", A.raw_cells)
    chunked = lambda path: reader(path, chunksize=53)
    chunked.original = reader
    monkeypatch.setattr(A, "raw_cells", chunked)
    seeds = list(G.CALIBRATION_SEEDS) if calibration else [1000]
    prefix = "calibration_" if calibration else ""
    write_fake_raw(tmp_path, A, cells, seeds, prefix)
    A.main()
    infix = "old45_" if "old45" in extra else ""
    return A, seeds, prefix, json.loads((tmp_path / (prefix + infix + "summary.json")).read_text())


@pytest.mark.parametrize("calibration", [False, True])
def test_main_writes_summary_from_synthetic_raw(tmp_path, monkeypatch, calibration):
    cells = [("unordered", 10, "normal"), ("unordered", 10, "bounded")]
    A, seeds, prefix, summary = run_main(tmp_path, monkeypatch, cells, calibration)
    assert ("calibration_checks" in summary) == calibration
    assert summary["seeds"] == seeds
    assert set(summary["questions"]) == set(A.QUESTIONS)
    assert summary["outside_support_share"]["bounded"]["outlier_obs"] == .25
    assert summary["g_eff_mean"]["normal"]["0.25"] == .25
    assert "series-only" in summary["questions"]["pattern"]["dropped_outputs"]["PeakTiming[0]"]
    mb = summary["questions"]["bias"]["outputs"]["MB"]
    assert mb["finite_share"] == 1 and mb["outlier_rank_shift"] is not None
    assert mb["restricted_probe_rank_shifts"][G.cell_name(cells[1])]["outlier_rank_shift"] is None
    assert (tmp_path / (prefix + "failed_cells_by_output.csv")).is_file()


def test_event_units_and_absent_rare_cutoffs(tmp_path, monkeypatch):
    # Two 10-point cells have five cutoffs each: p1below and p99above are absent, not undefined.
    cells = [("unordered", 10, "normal"), ("unordered", 10, "bounded")]
    A, seeds, prefix, summary = run_main(tmp_path, monkeypatch, cells, False)
    for q in A.EVENT_QUESTIONS:
        out = summary["questions"][q]
        assert out["dropped_outputs"] == {}
        for rec in out["outputs"].values():
            assert rec["n_na"] == 0 and rec["n_units"] == 10
        assert set(summary["event_cutoffs"]["cells_evaluated_by_cutoff"][q]) == {"p10below", "p25below", "p50above", "p75above", "p90above"}
    assert summary["questions"]["event frequency"]["winner"] == "EventScores[0]"
    assert summary["questions"]["event frequency"]["decided_by"] == "one information family"
    assert set(summary["questions"]["event agreement"]["outputs"]) == {
        f"EventScores[{i}]" for i in range(4, 8)} | {f"ClassScores[{i}]" for i in range(4, 10)}
    assert set(summary["event_cutoffs"]["realized_share_undamaged"][G.cell_name(cells[0])]) == {
        "p10below", "p25below", "p50above", "p75above", "p90above"}
    # Fake ACC is 1 + level, so only negative levels change the table: positive chains are skipped with the reason.
    reasons = summary["event_cutoffs"]["skipped_by_reason"]["event agreement"]
    assert reasons["table changed in under 90 % of seeds"] > 0 and "realized share outside 0.5x to 2x of intended" not in reasons
    # Frequency bias fakes 1 + level: the sign is right for "above" and wrong for "below".
    # The fake also moves under the must-ignore noise, so every unit fails R3.
    fbi = summary["questions"]["event frequency"]["outputs"]["EventScores[0]"]
    assert fbi["failed_cells"] == 10
    for f in fbi["failures"]:
        assert ("R2 reacts (sign)" in f["rules"]) == f["cutoff"].endswith("below")


def test_reported_only_outputs_are_scored_never_ranked(tmp_path, monkeypatch):
    cells = [("unordered", 10, "normal")]
    A, seeds, prefix, summary = run_main(tmp_path, monkeypatch, cells, False)
    reported = summary["reported_only"]["outputs"]
    assert set(reported) == set(A.REPORTED_ONLY)
    assert all({"failed_cells", "n_units", "worst_r2_share", "failures"} <= set(r) and r["n_units"] == 5 for r in reported.values())
    assert not any(c in q["outputs"] for q in summary["questions"].values() for c in reported)
    named = [w for q in summary["questions"].values() for w in (q["winner"] or "").split(" / ") + q["tie"]]
    assert not set(named) & set(reported) and not set(summary["core_set"].values()) & set(reported)
    pd = pytest.importorskip("pandas")
    table = pd.read_csv(tmp_path / "failed_cells_by_output.csv")
    assert set(table[table.question == "reported only"].output) == set(A.REPORTED_ONLY)
    assert "reported_only" in summary["coverage"]["ClassScores[0]"] and not summary["coverage"]["ClassScores[0]"]["questions"]


def test_cells_subset_old45_drops_the_1000_point_cells(tmp_path, monkeypatch):
    cells = [("unordered", 10, "normal"), ("unordered", 1000, "normal")]
    A, seeds, prefix, full = run_main(tmp_path, monkeypatch, cells, False)
    assert full["cells"] == [G.cell_name(c) for c in cells]
    assert full["questions"]["event frequency"]["outputs"]["EventScores[0]"]["n_units"] == 5 + 7
    assert set(full["event_cutoffs"]["realized_share_undamaged"][G.cell_name(cells[1])]) == set(A.CUTOFFS)
    A, seeds, prefix, subset = run_main(tmp_path, monkeypatch, cells, False, extra=("--cells-subset", "old45"))
    assert subset["cells"] == [G.cell_name(cells[0])]
    assert subset["questions"]["event frequency"]["outputs"]["EventScores[0]"]["n_units"] == 5
    assert (tmp_path / "old45_failed_cells_by_output.csv").is_file()
    assert json.loads((tmp_path / "summary.json").read_text())["cells"] == full["cells"]  # the full files stay untouched
    assert subset["questions"]["bias"]["outputs"]["MB"]["failed_cells"] <= full["questions"]["bias"]["outputs"]["MB"]["failed_cells"]


@pytest.mark.parametrize("target", ["scaling", "units"])
def test_r3_target_uses_undamaged_baseline(monkeypatch, target):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    monkeypatch.setitem(A.QUESTIONS, "test", ([target], ["offset"]))
    matrices = {k: np.zeros((2, 1)) for damage in (target, "offset")
                for _, keys in A.chains(damage, "series") for k in keys}
    keys = A.chains(target, "series")[0][1]
    matrices[keys[0]][:] = 9
    matrices[keys[-1]][:] = 10
    matrices["offset", .25][:] = .5
    _, _, _, ratios = A.evaluate_cell(matrices, "series", "test", [0])
    assert ratios[0] == pytest.approx(.05)


def contingency(pred, obs, thr, direction):
    """Hits a, false alarms b, misses c and correct negatives d from a direct inclusive comparison."""
    ev = (lambda x: x >= thr) if direction == "above" else (lambda x: x <= thr)
    po, pp = ev(obs), ev(pred)
    return (int((po & pp).sum()), int((~po & pp).sum()), int((po & ~pp).sum()), int((~po & ~pp).sum()))


CUTOFF_CASES = [("p1below", .01, "below"), ("p10below", .10, "below"), ("p25below", .25, "below"),
                ("p75above", .75, "above"), ("p90above", .90, "above"), ("p99above", .99, "above")]


def tied_pair(n=40):
    """Observations with 40 % zeros (ties at the low end) and repeated values; predictions are a noisy copy."""
    rng = np.random.default_rng(11)
    obs = np.concatenate([np.zeros(int(.4 * n)), np.round(rng.gamma(2, 2, n - int(.4 * n)), 0)])
    rng.shuffle(obs)
    return obs + rng.normal(0, .8, n) * (obs > 0), obs


def test_cutoff_columns_follow_the_threshold_and_direction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    run = _run()
    pred, obs = tied_pair()
    out = run.compute(pred, obs, "unordered")
    for tag, quantile, direction in CUTOFF_CASES:
        thr = np.quantile(obs, quantile)
        a, b, c, d = contingency(pred, obs, thr, direction)
        assert run.CUTOFFS[tag][:2] == (quantile, direction)
        assert out[f"EventScores@{tag}[0]"] == pytest.approx((a + b) / (a + c) if a + c else np.nan, nan_ok=True)
        assert out[f"EventScores@{tag}[1]"] == pytest.approx(a / (a + c) if a + c else np.nan, nan_ok=True)
        assert out[f"ClassScores@{tag}[4]"] == pytest.approx((a + d) / (a + b + c + d))
        assert out[f"share@{tag}"] == pytest.approx((a + c) / obs.size)
    # Ties: the zeros make p10 and p25 equal 0 and "at or below 0" is every zero; "at or above" 0 is every point.
    assert np.quantile(obs, .1) == np.quantile(obs, .25) == 0
    assert out["share@p10below"] == out["share@p25below"] == pytest.approx((obs == 0).mean())
    assert (obs <= 0).sum() == (obs == 0).sum() > .25 * obs.size
    # "below" is a direct comparison, not the complement of "above": the cutoff point itself is an event in both.
    assert contingency(pred, obs, 0.0, "below")[0] + contingency(pred, obs, 0.0, "below")[2] == (obs == 0).sum()
    assert (obs >= 0).all()
    # The median cutoff keeps the original columns: median of the observations, direction above.
    em_scores = ErrorMetrics_event_scores(pred, obs, np.median(obs), "above")
    np.testing.assert_allclose([out[f"EventScores[{i}]"] for i in range(9)], em_scores, equal_nan=True)
    assert out["share@p50above"] == pytest.approx(np.mean(obs >= np.median(obs)))


def ErrorMetrics_event_scores(pred, obs, thr, direction):
    from error_metrics import ErrorMetrics
    return ErrorMetrics(pred, obs).event_scores(threshold=thr, direction=direction)


def test_new_columns_follow_the_original_ones(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    run = _run()
    names = [c for _, c, _ in run.COLS]
    old = [c for p, c, _ in run.COLS if p not in run.THRESHOLD_VARIANTS]
    assert names[:len(old)] == old and len(names) == len(old) + 6 * 19
    assert names[len(old):len(old) + 19] == [f"EventScores@p1below[{i}]" for i in range(9)] + [f"ClassScores@p1below[{i}]" for i in range(10)]
    assert not set(run.SHARE_COLS) & set(names) and len(run.SHARE_COLS) == 7
    assert [p for p, _, _ in run.COLS[len(old):] if "@p50above" in p] == []  # the median cutoff has no duplicate columns
    out = run.compute(*tied_pair(), "unordered")
    assert list(out)[:len(names)] == names and list(out)[len(names):] == run.SHARE_COLS
    # Existing outputs are the old call, not a quantile of the same value.
    from error_metrics import ErrorMetrics
    pred, obs = tied_pair()
    assert out["EventScores[1]"] == ErrorMetrics(pred, obs).event_scores(threshold=np.median(obs))[1]


def test_rare_cutoffs_need_a_cell_of_1000_points(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    run = _run()
    rng = np.random.default_rng(3)
    obs = rng.gamma(2, 1, 1000)
    pred = obs + rng.normal(0, .5, obs.size)
    rare = ("p1below", "p99above")
    for cell_n, present in [(999, False), (1000, True), (None, True)]:
        out = run.compute(pred, obs, "unordered", cell_n)
        for tag in run.CUTOFFS:
            expect = present or tag not in rare
            assert np.isfinite(out[f"share@{tag}"]) == expect, (cell_n, tag)
            assert np.isfinite(out[f"EventScores@{tag}[1]" if tag != "p50above" else "EventScores[1]"]) == expect
    assert [c for c in A.unit_tags(("unordered", 300, "normal"))] == [t for t in run.CUTOFFS if t not in rare]
    for cell in [("unordered", 1000, "zeros"), ("map", 32, "normal")]:
        assert A.unit_tags(cell) == list(run.CUTOFFS)
    for cell in [("series", 365, "normal"), ("profile", 60, "heavy"), ("map", 10, "normal"), ("unordered", 10, "normal")]:
        assert set(A.unit_tags(cell)) == set(run.CUTOFFS) - set(rare)
    # cell_job passes the cell size: a 10-point cell leaves both rare cutoffs NaN.
    rows, _ = run.cell_job((("unordered", 10, "normal"), 100))
    assert all(np.isnan(r[c]) for r in rows for c in ("share@p1below", "share@p99above", "EventScores@p99above[0]", "ClassScores@p1below[4]"))
    assert all(np.isfinite(r["share@p10below"]) for r in rows if r["damage"] == "undamaged")


def test_shift_pairs_take_the_cutoff_from_the_overlap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    run = _run()
    cell = ("series", 50, "normal")
    rows = {(d, lv): (o, p) for d, lv, o, p in pairs(cell)}
    o, p = rows["shift", 2]
    assert o.size == 45
    out = run.compute(p, o, "series", 50)
    assert out["share@p90above"] == pytest.approx(np.mean(o >= np.quantile(o, .9)))
    assert np.isnan(out["share@p99above"]) and np.isnan(out["EventScores@p1below[0]"])  # 50-point cell: rare cutoffs absent
    # The cell size decides, not the pair size: the 32 x 32 map has 1,024 points but its shift overlap only 864.
    big = run.compute(p, o, "series", 1024)
    assert big["share@p99above"] == pytest.approx(np.mean(o >= np.quantile(o, .99)))
    assert big["share@p1below"] == pytest.approx(np.mean(o <= np.quantile(o, .01)))


def screen_fixture(A, tag, neutral_share, changed, seeds=20):
    """Matrices over every chain of the event agreement question with a chosen neutral share and ACC change."""
    M = {("undamaged", 0.0): np.zeros((seeds, len(A.NAMES)))}
    shares = {("undamaged", 0.0): np.full((seeds, len(A.SHARE_COLS)), neutral_share)}
    acc = A.NAMES.index(A.cutoff_column("ClassScores[4]", tag))
    tch, ich = A.question_chains("unordered", "event agreement")
    for _, _, keys in tch + ich:
        for k in keys:
            M.setdefault(k, np.zeros((seeds, len(A.NAMES))))
            shares.setdefault(k, np.full((seeds, len(A.SHARE_COLS)), neutral_share))
    for _, _, keys in tch:
        M[keys[1]][:, acc] = np.where(np.arange(seeds) < changed, .9, 1.0)
    return M, shares


def test_table_change_gate_is_ninety_percent_of_seeds_on_targets_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    assert A.TABLE_CHANGE_MIN == .9
    for changed, kept in [(18, True), (19, True), (20, True), (17, False), (0, False)]:
        M, shares = screen_fixture(A, "p50above", .5, changed)
        tch, ich, skipped = A.screen_chains(M, shares, "unordered", "event agreement", "p50above")
        all_t, all_i = A.question_chains("unordered", "event agreement")
        assert len(tch) == (len(all_t) if kept else 0)
        assert len(ich) == len(all_i) == 0  # the question has no must-ignore damage
        assert [x["reason"] for x in skipped] == ([] if kept else ["table changed in under 90 % of seeds"] * len(all_t))
    # A table change of NaN counts as unchanged, and ignore chains are never gated by the table.
    M, shares = screen_fixture(A, "p50above", .5, 20)
    acc = A.NAMES.index("ClassScores[4]")
    M[("offset", .25)][:, acc] = np.nan
    tch, _, skipped = A.screen_chains(M, shares, "unordered", "event agreement", "p50above")
    assert [(x["damage"], x["side"]) for x in skipped] == [("offset", "pos")]
    monkeypatch.setitem(A.QUESTIONS, "gate test", (["offset"], ["noise"]))
    M, shares = screen_fixture(A, "p50above", .5, 20)
    M.update({k: np.zeros((20, len(A.NAMES))) for _, keys in A.chains("noise", "unordered") for k in keys})
    shares.update({k: np.full((20, len(A.SHARE_COLS)), .5) for _, keys in A.chains("noise", "unordered") for k in keys})
    tch, ich, skipped = A.screen_chains(M, shares, "unordered", "gate test", "p50above")
    assert len(ich) == 1 and not skipped  # noise never changes the table in the fixture and is still kept


@pytest.mark.parametrize("tag,intended,kept,skipped", [
    ("p10below", .10, [.05, .1, .2], [.0499, .2001, .4]),
    ("p25below", .25, [.125, .4, .5], [.1249, .5001, 1.0]),
    ("p90above", .10, [.05, .2], [.04, .21]),
    ("p99above", .01, [.005, .02], [.0049, .0201]),
])
def test_share_skip_is_strictly_outside_half_to_double(monkeypatch, tag, intended, kept, skipped):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    assert A.CUTOFFS[tag][2] == intended
    for share, expect_kept in [(v, True) for v in kept] + [(v, False) for v in skipped]:
        M, shares = screen_fixture(A, tag, share, 20)
        tch, _, skip = A.screen_chains(M, shares, "unordered", "event agreement", tag)
        assert bool(tch) == expect_kept, (tag, share)
        if not expect_kept:
            assert {x["reason"] for x in skip} == {"realized share outside 0.5x to 2x of intended"}


def test_share_skip_uses_the_median_over_seeds_at_the_neutral_pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    # Zero-inflated data: p10 is 0 and "at or below 0" holds for 40 % of the points, four times the intended 10 %.
    M, shares = screen_fixture(A, "p10below", .4, 20)
    assert not A.screen_chains(M, shares, "unordered", "event agreement", "p10below")[0]
    # The same data at p25below is kept: 0.4 is 1.6 times the intended 25 %.
    M, shares = screen_fixture(A, "p25below", .4, 20)
    assert A.screen_chains(M, shares, "unordered", "event agreement", "p25below")[0]
    # A few seeds with the wrong share do not matter; the median decides.
    M, shares = screen_fixture(A, "p10below", .1, 20)
    for k in shares:
        shares[k][:9, A.SHARE_COLS.index("share@p10below")] = .5
    assert A.screen_chains(M, shares, "unordered", "event agreement", "p10below")[0]
    for k in shares:
        shares[k][:11, A.SHARE_COLS.index("share@p10below")] = .5
    assert not A.screen_chains(M, shares, "unordered", "event agreement", "p10below")[0]
    # Shift chains take the share of their own neutral pair (the overlap), not of the undamaged pair.
    M, shares = screen_fixture(A, "p10below", .1, 20)
    tch, _ = A.question_chains("series", "event agreement")
    for _, _, keys in tch:
        for k in keys:
            M.setdefault(k, np.zeros((20, len(A.NAMES))))
            shares.setdefault(k, np.full((20, len(A.SHARE_COLS)), .1))
    shares[("shift_ref", 0.0)][:] = .4
    acc = A.NAMES.index(A.cutoff_column("ClassScores[4]", "p10below"))
    for _, _, keys in tch:
        M[keys[1]][:, acc] = .9
    kept, _, skipped = A.screen_chains(M, shares, "series", "event agreement", "p10below")
    assert [x["damage"] for x in skipped] == ["shift"]


def fbi_matrices(A, slope):
    """FBI = 1 + slope * level on every chain of the event frequency question; zero shift under noise."""
    fbi = A.NAMES.index("EventScores[0]")
    M = {("undamaged", 0.0): np.tile(A.IDEAL, (20, 1))}
    tch, ich = A.question_chains("unordered", "event frequency")
    for _, _, keys in tch + ich:
        for k in keys:
            M[k] = np.tile(A.IDEAL, (20, 1))
    for dmg, _, keys in tch:
        for k in keys:
            M[k][:, fbi] = 1 + slope * k[1]
    return M, fbi


@pytest.mark.parametrize("direction,slope,passes", [("above", .1, True), ("above", -.1, False),
                                                    ("below", -.1, True), ("below", .1, False)])
def test_frequency_bias_sign_flips_for_cutoffs_below(monkeypatch, direction, slope, passes):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    M, fbi = fbi_matrices(A, slope)
    fails, _, worst, _ = A.evaluate_cell(M, "unordered", "event frequency", [fbi], direction=direction)
    assert (not fails[fbi]) == passes
    if not passes:
        assert {r for r, _ in fails[fbi]} == {"R2 reacts (sign)"} and worst[fbi] == 0.0
    # Bias is untouched: the default direction keeps the sign of the level, and FBI is not a bias candidate.
    assert "EventScores[0]" not in A.candidates([])["bias"]
    assert A.candidates([])["event frequency"] == ["EventScores[0]"]


def test_fbi_sign_check_covers_offset_and_local_but_not_unbalanced(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    assert set(A.SIGNED) == {"offset", "local", "unbalanced"}  # the bias question keeps all three
    assert set(A.EVENT_SIGNED) == {"offset", "local"}
    assert A.QUESTIONS["event frequency"] == (["offset", "local", "unbalanced"], ["noise"])
    assert A.QUESTIONS["event agreement"] == A.QUESTIONS["overall"]
    M, fbi = fbi_matrices(A, .1)
    for direction, wrong_slope in (("above", -.1), ("below", .1)):
        for dmg in ("offset", "local", "unbalanced"):
            wrong = {k: v.copy() for k, v in M.items()}
            for _, keys in A.chains(dmg, "unordered"):
                for k in keys[1:]:
                    # Offset and local: FBI moves against the expected sign. Unbalanced: FBI rises on both sides.
                    wrong[k][:, fbi] = 1 + (.1 * abs(k[1]) if dmg == "unbalanced" else wrong_slope * k[1])
            fails, *_ = A.evaluate_cell(wrong, "unordered", "event frequency", [fbi], direction=direction)
            of_dmg = [(r, d) for r, d in fails[fbi] if d["damage"] == dmg]
            if dmg == "unbalanced":
                assert not of_dmg, (direction, dmg)
            else:
                assert {r for r, _ in of_dmg} == {"R2 reacts (sign)"}, (direction, dmg)
    # Offset and local are signed and flip for "below"; the bias question still checks unbalanced with its sign.
    right = {k: v.copy() for k, v in M.items()}
    for dmg in ("offset", "local"):
        for _, keys in A.chains(dmg, "unordered"):
            for k in keys[1:]:
                right[k][:, fbi] = 1 - .1 * k[1]
    assert not A.evaluate_cell(right, "unordered", "event frequency", [fbi], direction="below")[0][fbi]
    assert A.evaluate_cell(right, "unordered", "event frequency", [fbi], direction="above")[0][fbi]
    bias = A.NAMES.index("MB")
    Mb = {k: np.tile(A.IDEAL, (20, 1)) for dmg in A.QUESTIONS["bias"][0] + A.QUESTIONS["bias"][1] for _, ks in A.chains(dmg, "unordered") for k in ks}
    for _, keys in A.chains("unbalanced", "unordered"):
        for k in keys[1:]:
            Mb[k][:, bias] = A.IDEAL[bias] + abs(k[1])  # wrong sign on the negative side
    fails, *_ = A.evaluate_cell(Mb, "unordered", "bias", [bias])
    assert any(r == "R2 reacts (sign)" and d["damage"] == "unbalanced" for r, d in fails[bias])


def test_stress_evidence_reads_the_column_of_the_cutoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    cols = ["EventScores[4]", "ClassScores[5]"]
    M = {k: np.ones((3, len(A.NAMES))) for k in A.STRESS_KEYS}
    for _, _, keys in sum(A.question_chains("series", "event agreement"), []):
        for k in keys:
            M.setdefault(k, np.ones((3, len(A.NAMES))))
    for k in M:
        M[k][:, A.NAMES.index("EventScores@p10below[4]")] = np.nan
    cell = ("series", 50, "normal")
    finite, _, _ = A.stress_evidence(M, cell, "event agreement", cols, "p10below")
    np.testing.assert_array_equal(finite, [0, 1])
    finite, _, _ = A.stress_evidence(M, cell, "event agreement", cols)
    np.testing.assert_array_equal(finite, [1, 1])
    finite, _, _ = A.stress_evidence(M, cell, "event agreement", cols, "p50above")
    np.testing.assert_array_equal(finite, [1, 1])


def test_event_formula_families(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    A = _analyse()
    run = _run()
    assert {A.FAMILY[c] for c in EVENT_MEMBERS} == {"EventScores[7]", "EventScores[4]", "EventScores[6]", "EventScores[3]", "ClassScores[1]"}
    rng = np.random.default_rng(4)
    for n in (40, 200):
        obs = rng.normal(0, 1, n)
        pred = obs + rng.normal(0, 1, n)
        raw = run.compute(pred, obs, "unordered")
        a, b, c, d = contingency(pred, obs, np.median(obs), "above")
        pod, pofd = a / (a + c), b / (b + d)
        assert min(a, b, c, d) > 0
        assert raw["EventScores[7]"] == pytest.approx(pod - pofd)
        assert raw["ClassScores[9]"] == pytest.approx((raw["EventScores[7]"] + 1) / 2)
        assert raw["ClassScores[5]"] == pytest.approx(2 * raw["EventScores[4]"] / (1 + raw["EventScores[4]"]))
        assert raw["EventScores[5]"] == pytest.approx(raw["EventScores[6]"] / (2 - raw["EventScores[6]"]))
        assert raw["ClassScores[0]"] == pytest.approx(1 - raw["EventScores[3]"])
        assert raw["ClassScores[2]"] == pytest.approx(1 - raw["ClassScores[1]"])
        for col, value in A.event_transforms(raw).items():
            assert raw[col] == pytest.approx(value)
    A.check_formula_families()
