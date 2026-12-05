"""Each damage of the metric-robustness experiment must do only what it says."""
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
def test_marginals_finite_and_in_support(cell):
    for dmg, lv, obs, pred in pairs(cell):
        if dmg == "scaling":
            continue  # exempt from support checks
        for x in (obs, pred):
            assert np.all(np.isfinite(x))
            if cell[2] == "skewed":
                assert (x > 0).all()
            if cell[2] == "zeros":
                assert (x >= 0).all()
            if cell[2] == "bounded":
                assert (x >= 0).all() and (x <= 1).all()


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
def test_zeros_keep_the_zero_pattern(cell):
    ps = pairs(cell)
    obs = ps[0][2]
    assert 0.2 < (obs == 0).mean() < 0.6
    for dmg, lv, o, pred in ps:
        if dmg in ("offset", "amplitude", "shape"):
            assert np.array_equal(pred == 0, obs == 0), (dmg, lv)
            pos = obs > 0
            assert np.array_equal(np.argsort(pred[pos]), np.argsort(obs[pos]))


@pytest.mark.parametrize("arr,n", [("series", 50), ("profile", 20), ("map", 10)])
def test_shift_has_no_wraparound_and_cuts_overlap(arr, n):
    cell = (arr, n, "normal")
    ps = pairs(cell)
    obs = ps[0][2]
    for dmg, k, o, p in ps:
        if dmg == "shift":
            k = int(k)
            assert o.shape[0] == n - k and p.shape == o.shape
            assert np.array_equal(o, obs[k:])
            assert np.array_equal(p, obs[:n - k])
        if dmg == "shift_ref":
            k = int(k)
            assert np.array_equal(o, obs[k:]) and np.array_equal(p, o)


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


def test_common_random_numbers_across_levels():
    cell = ("series", 50, "heavy")
    d = G.draws(cell, 3)
    obs = pairs(cell)[0][2]
    for s in (0.2, 0.6, 0.9):
        # same noise vector: the latent at level s is rebuilt from the same z and e
        zp = G.noise_latent(d["z"], d["e"], s)
        pred = dict(((k, lv), p) for k, lv, o, p in pairs(cell))[("noise", s)]
        assert np.array_equal(pred, G.reassign(obs, zp, d["perm"]))
    zp1, zp2 = G.noise_latent(d["z"], d["e"], 0.2), G.noise_latent(d["z"], d["e"], 0.4)
    assert np.allclose((zp1 - np.sqrt(1 - 0.04) * d["z"]) / 0.2, (zp2 - np.sqrt(1 - 0.16) * d["z"]) / 0.4)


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
