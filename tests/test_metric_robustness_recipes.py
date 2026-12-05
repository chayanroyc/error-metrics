"""Each damage of the metric-robustness experiment must do only what it says."""
from pathlib import Path

import numpy as np
import pytest

from _scripts import load_experiment

G = load_experiment("metric_robustness")

SMALL = [("unordered", 30), ("series", 50), ("profile", 20), ("map", 10)]
MARGS = G.MARGINALS
NONZERO = [m for m in MARGS if m != "zeros"]
ALL_CELLS = [(a, n, m) for a, n in SMALL for m in MARGS]


def pairs(cell, seed=3):
    return G.make_pairs(cell, seed)


def test_cell_count():
    assert len(G.cells()) == 45
    assert {("unordered", 10, m) for m in MARGS} <= set(G.cells())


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
    import analyse as A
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
    import analyse as A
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
        assert bool(rec["questions"]) != bool(rec.get("excluded"))
    assert all(inventory[c]["questions"] == ["relative error size"] for c in ["MAPE", "sMAPE", "MRAE", "MSPE", "RMSPE"])
    assert inventory["PeakTiming[0]"]["arrangements"] == ["series"]
    assert inventory["EventScores[0]"]["questions"] == ["bias"]
    assert all(inventory[f"EventScores[{i}]"]["questions"] == ["overall"] for i in range(1, 9))
    assert all(inventory[f"ClassScores[{i}]"]["questions"] == ["overall"] for i in range(10))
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
    import analyse as A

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
    import run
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
    import analyse as A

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
    import run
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
    import analyse as A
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


def test_formula_families_on_shared_domain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    import analyse as A
    import run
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
        for ref in A.FAMILIES:
            for c in A.FAMILIES[ref].split():
                assert raw[c] == pytest.approx(normalised.get(c, raw[ref])), c
        assert raw["LCEf[5]"] != pytest.approx(raw["SBF"])


def test_decision_uses_evidence_in_declared_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    import analyse as A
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


@pytest.mark.parametrize("calibration", [False, True])
def test_main_writes_summary_from_synthetic_raw(tmp_path, monkeypatch, calibration):
    import json
    import sys
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    import analyse as A
    cells = [("unordered", 10, "normal"), ("unordered", 10, "bounded")]
    monkeypatch.setattr(A.G, "cells", lambda: cells)
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyse.py"] + (["--calibration"] if calibration else []))
    # Exercise chunk boundaries both inside and between cells.
    reader = A.raw_cells
    monkeypatch.setattr(A, "raw_cells", lambda path: reader(path, chunksize=53))
    seeds = list(G.CALIBRATION_SEEDS) if calibration else [1000]
    prefix = "calibration_" if calibration else ""
    data = []
    for arr, size, marginal in cells:
        keys = [(d, lv) for d, lv, _, _ in pairs((arr, size, marginal))]
        for seed in seeds:
            for damage, level in keys:
                metrics = dict(zip(A.NAMES, A.IDEAL + level))
                if marginal == "bounded" and damage in ("mean_sd", "outlier_obs"):
                    metrics["MB"] = np.nan
                data.append(dict(arr=arr, size=size, marginal=marginal, seed=seed, damage=damage,
                                 level=level, geff=level, outside=.25, **metrics))
    pd.DataFrame(data).to_csv(tmp_path / (prefix + "raw.csv.gz"), index=False)
    (tmp_path / (prefix + "timing.csv")).write_text("cell,seconds\nfake,1\n")
    (tmp_path / (prefix + "wall_seconds.txt")).write_text(f"1 1 {len(seeds)}")
    A.main()
    summary = json.loads((tmp_path / (prefix + "summary.json")).read_text())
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


@pytest.mark.parametrize("target", ["scaling", "units"])
def test_r3_target_uses_undamaged_baseline(monkeypatch, target):
    monkeypatch.syspath_prepend(str(Path(G.__file__).parent))
    import analyse as A
    monkeypatch.setitem(A.QUESTIONS, "test", ([target], ["offset"]))
    matrices = {k: np.zeros((2, 1)) for damage in (target, "offset")
                for _, keys in A.chains(damage, "series") for k in keys}
    keys = A.chains(target, "series")[0][1]
    matrices[keys[0]][:] = 9
    matrices[keys[-1]][:] = 10
    matrices["offset", .25][:] = .5
    _, _, _, ratios = A.evaluate_cell(matrices, "series", "test", [0])
    assert ratios[0] == pytest.approx(.05)
