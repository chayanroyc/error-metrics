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
    assert len(G.cells()) == 40


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_marginals_finite_and_observed_in_support(cell):
    for dmg, lv, obs, pred in pairs(cell):
        assert np.all(np.isfinite(pred))  # predictions may leave the support (documented), but stay finite
        for x in (obs,):
            assert np.all(np.isfinite(x))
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
        assert np.array_equal(o1, o2) and np.array_equal(p1, p2)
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
