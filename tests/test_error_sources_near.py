"""error_sources with ``near``: correlation of the leftover error, and the order of the points in time."""

import datetime
import warnings

import numpy as np
import pytest

from error_metrics import MetricWarning, error_sources
from error_metrics import _near, _scatter

PARTS = ("timing", "bias", "amplitude", "nonlinearity", "scatter")


def _ar(n, phi, rng, size=None):
    """AR(1) series with unit variance; shape (n,) or (n, size)."""
    shape = (n,) if size is None else (n, size)
    a = rng.normal(size=(n + 100,) + shape[1:])
    for i in range(1, n + 100):
        a[i] = phi * a[i - 1] + np.sqrt(1 - phi ** 2) * a[i]
    return a[100:]


def _case(n=400, seed=0, error=None):
    """Observations, predictions with a bias, slope 0.8 and a mild saturation, and the error that was added."""
    rng = np.random.default_rng(seed)
    o = rng.normal(10, 3, n)
    e = rng.normal(size=n) if error is None else error
    p = 12 + 2.4 * 2.5 * np.tanh((o - 10) / 7.5) + e
    return o, p, e, rng


def _sites(sites=8, steps=40, seed=0, delay=0):
    """A flattened (site, hour) record with hourly times and a daily cycle, rows in random order."""
    rng = np.random.default_rng(seed)
    n = sites * steps
    site = np.repeat(np.arange(sites), steps)
    hour = np.tile(np.arange(steps), sites).astype(float)
    base = 40 + rng.normal(0, 8, (sites, 1)) + 10 * np.sin(2 * np.pi * np.arange(steps + 2) / 24 + rng.uniform(0, 1, (sites, 1))) + rng.normal(0, 2, (sites, steps + 2))
    o = base[:, 2:].ravel()
    p = base[:, 2 - delay:steps + 2 - delay].ravel() + rng.normal(0, 2, n)
    q = rng.permutation(n)
    return p[q], o[q], {"time": hour[q], "place": site[q]}, rng


# ---------------------------------------------------------------------------------------------
# near=None changes nothing
# ---------------------------------------------------------------------------------------------

def _old_case():
    n = 600
    rng = np.random.default_rng(123)
    t = np.arange(n)
    o = 10 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.5, n)
    p = 0.8 * np.roll(o, 2) + 3 + 0.02 * (np.roll(o, 2) - 10) ** 2 + rng.normal(0, 1, n)
    p[100] = np.nan
    return p, o


def test_numbers_without_near_equal_the_numbers_before_the_change():
    p, o = _old_case()
    r = error_sources(p, o, max_lag=6, seed=5)
    expected = {"timing": 3.264911438109944, "bias": 1.66637265039747, "amplitude": 0.42547746010354603,
                "nonlinearity": 0.0, "scatter": 1.0342048038184897}
    for k, v in expected.items():
        assert r.components[k] == pytest.approx(v, rel=1e-12, abs=0)
    assert r.mse == pytest.approx(6.390966352429451, rel=1e-12)
    assert (r.lag, r.lag_range, r.n_used) == (2, (2, 2), 575)
    assert r.slope == pytest.approx(0.8185955456808194, rel=1e-12)
    assert r.outlier_ratio == pytest.approx(1.2588406611543745, rel=1e-12)
    r0 = error_sources(p, o, seed=5)
    assert r0.components["scatter"] == pytest.approx(3.4364069962563013, rel=1e-12)
    assert r0.components["amplitude"] == pytest.approx(1.1749845648801753, rel=1e-12)
    assert r0.correlations is None and r0.pair_correlation is None
    assert r0.scatter_size == pytest.approx(np.sqrt(r0.components["scatter"]), rel=1e-12)


def test_near_without_time_leaves_the_split_unchanged():
    p, o = _old_case()
    t = np.arange(o.size, dtype=float)
    for kw in (dict(max_lag=6, seed=5), dict(seed=5)):
        ref = error_sources(p, o, **kw)
        got = error_sources(p, o, near={"temperature": o + 1.0, "who": ["a", "b"] * 300}, **kw)
        for k in PARTS:
            assert got.components[k] == ref.components[k]
        assert got.lag == ref.lag and got.n_used == ref.n_used and got.lag_range == ref.lag_range
    assert error_sources(p, o, seed=5, near={"temperature": t}).correlations is not None


def test_one_place_in_order_without_gaps_equals_no_near():
    p, o = _old_case()
    for kw in (dict(max_lag=6, seed=5), dict(seed=5)):
        ref = error_sources(p, o, **kw)
        got = error_sources(p, o, near={"time": np.arange(o.size) * 0.5}, **kw)
        for k in PARTS:
            assert got.components[k] == ref.components[k]
        assert (got.lag, got.lag_range, got.n_used, got.block_length) == (ref.lag, ref.lag_range, ref.n_used, ref.block_length)


# ---------------------------------------------------------------------------------------------
# Time order and shuffled rows
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("max_lag", [None, 3])
def test_shuffled_rows_give_the_same_components(max_lag):
    p, o, near, rng = _sites(sites=10, steps=60, seed=2, delay=2)
    p[5] = np.nan
    o[17] = np.nan
    ref = error_sources(p, o, max_lag=max_lag, near=near, seed=1)
    q = rng.permutation(o.size)
    got = error_sources(p[q], o[q], max_lag=max_lag, near={k: v[q] for k, v in near.items()}, seed=1)
    for k in PARTS:
        assert got.components[k] == pytest.approx(ref.components[k], rel=1e-12, abs=1e-300)
    assert got.lag == ref.lag and got.n_used == ref.n_used and got.lag_range == ref.lag_range
    assert got.slope == pytest.approx(ref.slope, rel=1e-12)
    if max_lag:
        assert ref.lag == 2


@pytest.mark.parametrize("gap, expect", [("complete", 2), ("5% missing", 2), ("one long gap per site", 2), ("separate days", 2)])
@pytest.mark.parametrize("delay", [2, 0])
def test_delay_is_recovered_by_real_time(delay, gap, expect):
    sites, steps = 15, 96
    rng = np.random.default_rng(10 + delay)
    site, t = [x.ravel() for x in np.meshgrid(np.arange(sites), np.arange(steps), indexing="ij")]
    base = 40 + rng.normal(0, 8, (sites, 1)) + 10 * np.sin(2 * np.pi * np.arange(steps + 2) / 24 + rng.uniform(0, 1, (sites, 1))) + rng.normal(0, 2, (sites, steps + 2))
    o = base[:, 2:].ravel()
    p = 45 + 9.6 * np.tanh((base[:, 2 - delay:steps + 2 - delay].ravel() + rng.normal(0, 2, o.size) - 40) / 12)
    keep, times = np.ones(o.size, bool), t.astype(float)
    if gap.endswith("missing"):
        keep = rng.random(o.size) >= 0.05
    if gap.startswith("one"):
        start = rng.integers(10, 60, sites)[site]
        keep = (t < start) | (t >= start + 25)
    if gap == "separate days":
        times = t + (t // 24) * 24 * 7
    q = rng.permutation(np.flatnonzero(keep))
    r = error_sources(p[q], o[q], max_lag=4, near={"time": times[q], "place": site[q]}, seed=0)
    assert r.lag == delay
    assert r.n_used > 0.5 * q.size
    if delay == 0:
        assert r.components["timing"] == 0 and r.max_lag == 4


def test_time_as_datetimes_equals_time_as_numbers():
    p, o, near, _ = _sites(sites=6, steps=48, seed=4, delay=1)
    start = np.datetime64("2024-03-01T00:00")
    stamps = start + (near["time"] * 3600).astype("timedelta64[s]")
    ref = error_sources(p, o, max_lag=3, near=near, seed=2)
    got = error_sources(p, o, max_lag=3, near={"time": stamps, "place": near["place"]}, seed=2)
    pyobj = np.array([datetime.datetime(2024, 3, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=float(h)) for h in near["time"]], dtype=object)
    got_obj = error_sources(p, o, max_lag=3, near={"time": pyobj, "place": near["place"]}, seed=2)
    for k in PARTS:
        assert got.components[k] == ref.components[k] == got_obj.components[k]
    assert got.lag == ref.lag == got_obj.lag == 1


def test_a_gap_that_is_not_a_whole_number_of_steps_is_a_break():
    # One place with a gap of 2.5 steps in the middle: no shift reaches across it.
    t = np.concatenate([np.arange(0, 100.0), np.arange(102.5, 202.5)])
    rng = np.random.default_rng(3)
    o = np.sin(t / 5) * 4 + rng.normal(0, 0.3, t.size)
    p = np.sin((t - 1) / 5) * 4 + rng.normal(0, 0.3, t.size)
    r = error_sources(p, o, max_lag=3, near={"time": t}, seed=0)
    assert r.lag == 1
    assert r.n_used == t.size - 2 * 3 - 2 * 3  # the first and last 3 rows, and 3 rows at each side of the break
    assert any("shift partners" in n for n in r.notes)


def test_lag_bootstrap_sums_the_places_at_each_time():
    p, o, near, _ = _sites(sites=6, steps=60, seed=5, delay=2)
    r = error_sources(p, o, max_lag=4, near=near, seed=3)
    # block length from the number of distinct times on the window, not from the points
    assert r.block_length == max(2 * 4 + 1, round((60 - 2 * 4) ** (1 / 3)))
    assert r.lag == 2


def test_note_when_few_points_are_on_the_common_window():
    rng = np.random.default_rng(1)
    n = 800
    o = rng.normal(size=n)
    p = o + rng.normal(size=n)
    t = np.arange(n, dtype=float)
    keep = rng.random(n) > 0.30
    r = error_sources(p[keep], o[keep], max_lag=4, near={"time": t[keep]}, seed=0)
    assert any("smaller max_lag" in x and str(r.n_used) in x for x in r.notes)
    assert r.n_used < 0.5 * keep.sum()


# ---------------------------------------------------------------------------------------------
# r against the definition
# ---------------------------------------------------------------------------------------------

def _check(e, near, seed=0):
    items = _near.read_near(near, e, e.size)
    return _scatter.check_scatter(e, items, np.arange(e.size), np.random.default_rng(seed))


def _brute_r(e, dist, allowed=None, limit=None):
    """r from the definition. ``dist`` is the (n, n) distance matrix of the item; ``allowed`` the pairs that count;
    a point has neighbours only if its smallest allowed distance is at most ``limit``."""
    e = e - e.mean()
    v = np.mean(e ** 2)
    n = e.size
    ok = ~np.eye(n, dtype=bool) if allowed is None else allowed & ~np.eye(n, dtype=bool)
    terms = []
    for i in range(n):
        d = np.where(ok[i], dist[i], np.inf)
        m = d.min()
        if not np.isfinite(m) or (limit is not None and m > limit):
            continue
        tied = d <= m * (1 + 1e-9) + 1e-12
        terms.append(0.5 * np.mean((e[i] - e[tied]) ** 2))
    return 1 - np.mean(terms) / v


def _numeric_dist(x):
    return np.abs(x[:, None] - x[None, :])


def _great_circle(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    h = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None] * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    return 2 * np.arcsin(np.sqrt(h))


def _correlated(x, rng):
    """Leftover error that depends smoothly on x."""
    return np.sin(3 * (x - x.min()) / np.ptp(x)) + rng.normal(0, 0.5, x.size)


@pytest.mark.parametrize("kind", ["number", "label", "coordinates", "latlon", "ties"])
def test_correlation_equals_the_definition(kind):
    rng = np.random.default_rng(7)
    n = 100
    if kind == "number":
        x = rng.normal(size=n)
        item, dist, e = x, _numeric_dist(x), _correlated(x, rng)
    elif kind == "label":
        lab = np.tile(np.array(list("abcde")), 20)
        item, dist = lab, (lab[:, None] != lab[None]).astype(float)
        e = rng.normal(size=5)[np.searchsorted(list("abcde"), lab)] + rng.normal(0, 0.7, n)
    elif kind == "coordinates":
        xy = rng.uniform(0, 10, (n, 2))
        item, dist = xy, np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        e = _correlated(xy[:, 0] + xy[:, 1], rng)
    elif kind == "latlon":
        lat, lon = rng.uniform(-80, 80, n), rng.uniform(-180, 180, n)
        item, dist = {"lat": lat, "lon": lon}, _great_circle(lat, lon)
        e = _correlated(lat, rng)
    else:
        x = np.tile(np.arange(10.0), 10)
        item, dist = x, _numeric_dist(x)
        e = rng.normal(size=10)[x.astype(int)] + rng.normal(0, 0.7, n)
    corr, pair, _ = _check(e, {"item": item})
    assert corr["item"]["r"] == pytest.approx(_brute_r(e, dist), abs=1e-9)
    assert corr["item"]["n"] == n
    assert corr["item"]["r"] > 0.1


def test_correlation_with_pairs_left_out_equals_the_definition():
    rng = np.random.default_rng(8)
    n = 150
    a, b = rng.normal(size=n), rng.normal(size=n)
    e = np.sin(2 * a) + rng.normal(0, 0.5, n)
    da, db = _numeric_dist(a), _numeric_dist(b)
    cut = lambda d: np.quantile(d[np.triu_indices(n, 1)], 0.10)
    corr, _, _ = _check(e, {"a": a, "b": b})
    assert corr["a"]["inseparable_from"] == ()
    assert corr["a"]["r"] == pytest.approx(_brute_r(e, da, allowed=db > cut(db), limit=cut(da)), abs=1e-9)
    assert corr["b"]["r"] == pytest.approx(_brute_r(e, db, allowed=da > cut(da), limit=cut(db)), abs=1e-9)
    assert corr["a"]["detected"] and not corr["b"]["detected"]
    # without the exclusion b would borrow from a: it is a different number
    assert _brute_r(e, db) != pytest.approx(corr["b"]["r"], abs=1e-3)


def test_pair_correlation_equals_the_definition():
    rng = np.random.default_rng(9)
    sites, steps = 8, 40
    site = np.repeat(np.arange(sites), steps)
    t = np.tile(np.arange(steps), sites).astype(float)
    e = _ar(steps, 0.9, rng, sites).T.ravel() + rng.normal(0, 0.5, sites * steps)
    q = rng.permutation(e.size)
    e, site, t = e[q], site[q], t[q]
    corr, pair, _ = _check(e, {"time": t, "place": site})
    assert pair is not None and pair["items"] == ("time", "place")
    same = site[:, None] == site[None]
    different = _numeric_dist(t) > 0
    assert pair["r"] == pytest.approx(_brute_r(e, _numeric_dist(t), allowed=same & different), abs=1e-9)
    assert "autocorrelated in time at each place" in pair["text"]


# ---------------------------------------------------------------------------------------------
# Recovery through error_sources
# ---------------------------------------------------------------------------------------------

def _detected(r):
    return {k for k, v in r.correlations.items() if v["detected"]}


def test_a_slow_error_in_time_is_found_and_unrelated_items_are_not():
    false, found = 0, 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 500
        t = np.arange(n, dtype=float)
        o, p, e, _ = _case(n, seed, error=_ar(n, 0.95, rng) + rng.normal(size=n))
        q = rng.permutation(n)
        near = {"time": t[q], "temperature": rng.normal(size=n)[q], "instrument": np.array(list("ABC"))[rng.integers(0, 3, n)][q]}
        r = error_sources(p[q], o[q], near=near, seed=seed)
        found += "time" in _detected(r)
        false += len(_detected(r) - {"time"})
        assert r.correlations["time"]["r"] > 0.2
        assert "autocorrelated in time" in r.correlations["time"]["text"]
    assert found == 10
    assert false <= 3        # 20 chances at 5%


def test_an_error_that_depends_on_a_label_and_on_a_place_is_found():
    n = 480
    rng = np.random.default_rng(3)
    inst = np.array(list("ABCD"))[rng.integers(0, 4, n)]
    xy = rng.uniform(0, 100, (n, 2))
    e = np.array([-1.0, -0.3, 0.3, 1.0])[np.searchsorted(list("ABCD"), inst)] + np.sin(xy[:, 0] / 20) + rng.normal(size=n)
    o, p, _, _ = _case(n, 3, error=e)
    r = error_sources(p, o, near={"instrument": inst, "place": xy, "temperature": rng.normal(size=n)}, seed=0)
    assert {"instrument", "place"} <= _detected(r)
    assert "temperature" not in _detected(r)
    assert "correlated between points with the same instrument" in r.correlations["instrument"]["text"]
    assert "neighbouring places" in r.correlations["place"]["text"]
    assert "no correlation detected" == r.correlations["temperature"]["text"]


def test_a_drift_at_each_site_is_reported_as_a_pair():
    p, o, near, rng = _sites(sites=12, steps=60, seed=6)
    drift = _ar(60, 0.9, rng, 12).T.ravel()                    # (site, hour) order, like _sites
    q_order = np.argsort(near["time"] + 1000 * near["place"], kind="stable")
    e = np.empty(o.size)
    e[q_order] = drift
    o2, p2, _, _ = _case(o.size, 6, error=e + rng.normal(size=o.size))
    r = error_sources(p2, o2, near=near, seed=0)
    assert r.pair_correlation is not None
    assert r.pair_correlation["items"] == ("time", "place")
    assert r.pair_correlation["r"] > 0.3
    assert "autocorrelated in time at each place" in repr(r)


def test_place_and_time_effects_that_add_up_are_not_reported_as_a_pair():
    sites, steps = 15, 40
    rng = np.random.default_rng(2)
    site = np.repeat(np.arange(sites), steps)
    t = np.tile(np.arange(steps), sites).astype(float)
    e = (rng.normal(size=sites)[site] + rng.normal(size=steps)[t.astype(int)]) / np.sqrt(2) + rng.normal(size=sites * steps)
    q = rng.permutation(e.size)
    o, p, _, _ = _case(e.size, 2, error=e[q])
    r = error_sources(p, o, near={"time": t[q], "place": site[q]}, seed=0)
    assert _detected(r) == {"time", "place"}
    assert r.pair_correlation is None


# ---------------------------------------------------------------------------------------------
# Chance
# ---------------------------------------------------------------------------------------------

def test_independent_errors_are_detected_about_as_often_as_the_level():
    hits, total = 0, 0
    for seed in range(60):
        rng = np.random.default_rng(100 + seed)
        n = 150
        near = {"a": rng.normal(size=n), "b": np.array(list("xyz"))[rng.integers(0, 3, n)], "t": np.arange(n, dtype=float)}
        corr, pair, _ = _check(rng.normal(size=n), near, seed=seed)
        hits += sum(v["detected"] for v in corr.values()) + (pair is not None)
        total += len(corr)
    assert hits / total <= 0.15


def test_same_seed_same_result_and_a_generator_is_advanced():
    o, p, e, rng = _case(300, 1, error=_ar(300, 0.9, np.random.default_rng(1)))
    near = {"time": np.arange(300.0), "temperature": rng.normal(size=300)}
    a = error_sources(p, o, near=near, seed=4)
    b = error_sources(p, o, near=near, seed=4)
    assert a.correlations == b.correlations and repr(a) == repr(b)
    g = np.random.default_rng(4)
    error_sources(p, o, near=near, seed=g)
    assert g.bit_generator.state != np.random.default_rng(4).bit_generator.state


# ---------------------------------------------------------------------------------------------
# Hard cases
# ---------------------------------------------------------------------------------------------

def test_items_that_always_go_together_are_reported_not_separated():
    n = 400
    rng = np.random.default_rng(5)
    t = np.arange(n, dtype=float)
    o, p, _, _ = _case(n, 5, error=_ar(n, 0.95, rng) + rng.normal(size=n))
    r = error_sources(p, o, near={"time": t, "hour_count": t * 2 + 1}, seed=0)
    assert r.correlations["time"]["inseparable_from"] == ("hour_count",)
    assert r.correlations["hour_count"]["inseparable_from"] == ("time",)
    assert r.correlations["time"]["detected"] and r.correlations["hour_count"]["detected"]
    assert "; cannot be separated from hour_count" in r.correlations["time"]["text"]


def test_nested_labels_site_inside_region():
    n = 600
    rng = np.random.default_rng(6)
    site = rng.integers(0, 24, n)
    region = site // 6
    e = rng.normal(size=24)[site] + rng.normal(0, 0.7, n)
    o, p, _, _ = _case(n, 6, error=e)
    r = error_sources(p, o, near={"site": site.astype(str), "region": region.astype(str)}, seed=0)
    assert r.correlations["site"]["detected"]
    assert r.correlations["site"]["inseparable_from"] == ("region",)
    assert not r.correlations["region"]["detected"]


def test_points_with_missing_metadata_leave_the_correlation_check_only():
    n = 400
    rng = np.random.default_rng(7)
    t = np.arange(n, dtype=float)
    o, p, _, _ = _case(n, 7, error=_ar(n, 0.95, rng) + rng.normal(size=n))
    t_missing = t.copy()
    t_missing[[3, 50, 51]] = np.nan
    lab = np.array(list("ABC"), dtype=object)[rng.integers(0, 3, n)]
    lab[[10, 11]] = None
    r = error_sources(p, o, near={"time": t_missing, "instrument": lab}, seed=0)
    assert r.n_used == n and sum(r.components.values()) == pytest.approx(r.mse, rel=1e-9)
    assert any("5 of 400 points have a missing value in near" in x for x in r.notes)
    assert r.correlations["time"]["detected"]
    with pytest.raises(ValueError, match="near\\['time'\\] has missing values"):
        error_sources(p, o, near={"time": t_missing}, max_lag=3)
    with pytest.raises(ValueError, match="near\\['place'\\] has missing values"):
        error_sources(p, o, near={"time": t, "place": lab}, max_lag=3)


def test_constant_observations_perfect_predictions_and_constant_items():
    n = 120
    rng = np.random.default_rng(8)
    x = rng.normal(size=n)
    near = {"time": np.arange(n, dtype=float), "x": x}
    with pytest.warns(MetricWarning, match="constant"):
        r = error_sources(x, np.full(n, 3.0), near=near)
    assert r.correlations is None and r.pair_correlation is None
    assert any("not checked because the observations are constant" in t for t in r.notes)
    o, p, _, _ = _case(n, 8)
    r = error_sources(o.copy(), o, near=near)
    assert r.correlations is None and any("predictions equal the observations" in t for t in r.notes)
    r = error_sources(p, o, near={"instrument": ["A"] * n, "x": x})
    assert list(r.correlations) == ["x"]
    assert any("instrument is constant and was skipped" in t for t in r.notes)
    r = error_sources(p, o, near={"instrument": ["A"] * n})
    assert r.correlations is None


def test_few_points_cannot_be_judged():
    n = 40
    o, p, _, rng = _case(n, 9)
    r = error_sources(p, o, near={"x": rng.normal(size=n)})
    assert r.correlations["x"]["text"] == "too few points to tell"
    assert np.isnan(r.correlations["x"]["r"]) and not r.correlations["x"]["detected"]
    assert r.pair_correlation is None
    assert "x:" in repr(r)


def test_a_curve_through_every_point_leaves_the_check_out_with_a_true_note():
    rng = np.random.default_rng(1)
    o = rng.normal(size=200)
    near = {"x": rng.normal(size=200)}
    note = "The correlation of the leftover error was not checked because the fitted curve passes through every point."
    r = error_sources(2.0 * o + 1.0, o, near=near)           # a straight line through every point
    assert r.correlations is None and note in r.notes
    r = error_sources(np.exp(2 * o), o, near=near)           # a curve through every point, yet the scatter is not 0
    assert r.shares["scatter"] > 0.05
    assert r.correlations is None and note in r.notes


@pytest.mark.parametrize("near, kwargs, text", [
    ([1, 2, 3], {}, "near must be a mapping"),
    ({}, {}, "near is empty"),
    ({1: np.arange(60.0)}, {}, "names in near must be strings"),
    ({"x": np.arange(59.0)}, {}, r"near\['x'\] must have one value per point \(60\), got 59"),
    ({"x": 5.0}, {}, "single value"),
    ({"x": {"lat": np.zeros(60), "lon": np.zeros(60), "alt": np.zeros(60)}}, {}, "exactly the keys 'lat' and 'lon'"),
    ({"x": {"lat": np.full(60, 95.0), "lon": np.zeros(60)}}, {}, "latitude outside"),
    ({"x": (np.zeros(60), np.zeros(59))}, {}, "one per point|each coordinate"),
    ({"x": np.array([1, "a"] * 30, dtype=object)}, {}, "mixed types"),
    ({"time": np.array(list("ab") * 30)}, {}, "must be numbers or datetimes"),
    ({"time": np.zeros(60)}, {"max_lag": 3}, "same time more than once. Pass near\\['place'\\]"),
    ({"time": np.zeros(60), "place": np.arange(60) // 20}, {"max_lag": 3}, "same time twice at one place"),
    ({"time": np.arange(60.0) ** 1.5}, {"max_lag": 3}, "not equally spaced"),
    ({"time": np.arange(60.0)}, {"max_lag": 20}, "distinct times / 4"),
])
def test_bad_near_gives_a_message_that_says_what_to_do(near, kwargs, text):
    o, p, _, _ = _case(60, 0)
    with pytest.raises(ValueError, match=text):
        error_sources(p, o, near=near, **kwargs)


def test_pandas_metadata_must_have_the_index_of_the_observations():
    pd = pytest.importorskip("pandas")
    o, p, _, rng = _case(120, 2)
    obs = pd.Series(o, index=range(120))
    pred = pd.Series(p, index=range(120))
    meta = rng.normal(size=120)
    with pytest.raises(ValueError, match=r"near\['x'\] differ; align them first"):
        error_sources(pred, obs, near={"x": pd.Series(meta, index=range(1, 121))})
    ok = error_sources(pred, obs, near={"x": pd.Series(meta, index=range(120)), "who": pd.Categorical(["a", "b"] * 60),
                                       "when": pd.Series(pd.date_range("2024-01-01", periods=120, freq="h", tz="Europe/Paris"))})
    assert set(ok.correlations) == {"x", "who", "when"}


def test_labels_of_every_kind_and_coordinates_as_tuple_or_array():
    n = 200
    o, p, _, rng = _case(n, 3)
    xy = rng.uniform(0, 1, (n, 2))
    near = {"flag": rng.random(n) > 0.5, "xy_array": xy, "xy_tuple": (xy[:, 0], xy[:, 1]), "name": np.array(list("abc"))[rng.integers(0, 3, n)]}
    r = error_sources(p, o, near=near, seed=0)
    assert set(r.correlations) == set(near)
    assert r.correlations["xy_array"]["r"] == r.correlations["xy_tuple"]["r"]
    assert "same flag" in repr(r) or "no correlation detected" in r.correlations["flag"]["text"]


# ---------------------------------------------------------------------------------------------
# Printout
# ---------------------------------------------------------------------------------------------

def test_printout_and_html():
    n = 400
    rng = np.random.default_rng(2)
    o, p, _, _ = _case(n, 2, error=_ar(n, 0.95, rng) + rng.normal(size=n))
    r = error_sources(p, o, near={"time": np.arange(n, dtype=float), "<b>x&y</b>": rng.normal(size=n)}, seed=0)
    text = repr(r)
    assert f"scatter:" in text and "typical size" in text and "in data units (root mean square)" in text
    assert "leftover error is autocorrelated in time (r = " in text
    assert "no correlation detected" in text
    assert "These are correlations of the scatter; they can overlap and do not add up." in text
    assert "—" not in text
    assert r.scatter_size == pytest.approx(np.sqrt(r.components["scatter"]), rel=1e-12)
    html = r._repr_html_()
    assert "&lt;b&gt;x&amp;y&lt;/b&gt;" in html and "<b>x&y</b>" not in html
    with pytest.raises(TypeError):
        r.correlations["time"]["r"] = 0.0
    with pytest.raises(TypeError):
        r.correlations["new"] = {}
    assert isinstance(r.correlations["time"]["inseparable_from"], tuple)


def test_time_and_place_phrases():
    f = lambda name, item, n=300, **kw: error_sources(*_case(n, 0, error=_ar(n, 0.97, np.random.default_rng(0)) + np.random.default_rng(1).normal(size=n))[:2], near={name: item}, seed=0, **kw).correlations[name]["text"]
    t = np.arange(300.0)
    assert f("time", t).startswith("leftover error is autocorrelated in time (r = ")
    assert f("time", np.repeat(np.arange(30.0), 10)).startswith("leftover error is correlated between points at the same time (r = ")
    assert f("place", np.repeat(np.arange(30), 10)).startswith("leftover error is correlated between points at the same place (r = ")
    assert f("place", (t, t * 0.5)).startswith("leftover error is correlated between neighbouring places (r = ")
    assert f("temperature", t).startswith("leftover error is correlated between points with similar temperature (r = ")
    assert f("instrument", np.repeat(np.array(list("ABCDEFGHIJ")), 30)).startswith("leftover error is correlated between points with the same instrument (r = ")


def test_huge_max_lag_is_refused_before_any_rows_are_made():
    o, p, _, _ = _case(120, 1)
    near = {"time": np.tile(np.arange(20.0), 6), "place": np.repeat(np.arange(6), 20)}
    with pytest.raises(ValueError, match="distinct times / 4"):
        error_sources(p, o, max_lag=10 ** 9, near=near)


def test_too_few_points_after_gaps_says_to_lower_max_lag():
    rng = np.random.default_rng(0)
    o, p, _, _ = _case(360, 2)
    site, hour = np.repeat(np.arange(6), 60), np.tile(np.arange(60.0), 6)
    keep = rng.random(360) > 0.2
    with pytest.raises(ValueError, match="smaller max_lag or max_lag=None"):
        error_sources(p[keep], o[keep], max_lag=14, near={"time": hour[keep], "place": site[keep]})


def test_labels_that_never_repeat_cannot_be_judged():
    o, p, _, _ = _case(300, 3)
    r = error_sources(p, o, near={"inst": np.array([f"s{i}" for i in range(300)])})
    assert r.correlations["inst"]["text"] == "too few points to tell"


# ---------------------------------------------------------------------------------------------
# Masked arrays, indexes inside tuples, scales, ties, categoricals
# ---------------------------------------------------------------------------------------------

def _missing_count(value, n=60, name="x"):
    return int(_near.read_near({name: value}, np.zeros(n), n)[name].missing.sum())


def test_masked_entries_of_every_kind_of_item_are_missing_values():
    n = 60
    hide = np.arange(n) % 10 == 0
    rng = np.random.default_rng(0)
    xs, ys = rng.normal(size=n), rng.normal(size=n)
    assert _missing_count(np.ma.masked_array(xs, hide)) == 6
    assert _missing_count(np.ma.masked_array(np.array(["a", "b", "c"] * 20), hide)) == 6
    assert _missing_count(np.ma.masked_array(np.arange(n), hide)) == 6
    assert _missing_count((np.ma.masked_array(xs, hide), ys)) == 6
    assert _missing_count({"lat": np.ma.masked_array(xs * 20, hide), "lon": ys * 20}) == 6
    both = np.ma.masked_array(np.stack([xs, ys], axis=1), np.stack([hide, np.arange(n) % 15 == 0], axis=1))
    assert _missing_count(both) == 8                   # 6 + 4 - the 2 rows that are in both
    o, p, _, _ = _case(n, 1)
    r = error_sources(p, o, near={"x": np.ma.masked_array(xs, hide), "y": ys})
    assert any("6 of 60 points have a missing value in near" in t for t in r.notes)


def test_a_masked_time_or_place_with_max_lag_raises_like_nan():
    o, p, _, _ = _case(120, 2)
    t = np.ma.masked_array(np.arange(120.0), np.arange(120) == 7)
    with pytest.raises(ValueError, match=r"near\['time'\] has missing values"):
        error_sources(p, o, max_lag=3, near={"time": t})
    place = np.ma.masked_array(np.arange(120) // 40, np.arange(120) == 7)
    with pytest.raises(ValueError, match=r"near\['place'\] has missing values"):
        error_sources(p, o, max_lag=3, near={"time": np.arange(120.0) % 40, "place": place})


def test_every_labelled_part_of_a_tuple_or_lat_lon_mapping_must_have_the_index_of_the_observations():
    pd = pytest.importorskip("pandas")
    n = 80
    o, p, _, rng = _case(n, 3)
    obs, pred = pd.Series(o), pd.Series(p)
    good = pd.Series(rng.uniform(-50, 50, n))
    bad = pd.Series(good.to_numpy(), index=range(1, n + 1))
    for value in [(good, bad), (bad, good), {"lat": good, "lon": bad}, {"lat": bad, "lon": good}]:
        with pytest.raises(ValueError, match="differ; align them first"):
            error_sources(pred, obs, near={"loc": value})
    assert set(error_sources(pred, obs, near={"loc": (good, good), "ll": {"lat": good, "lon": good}}).correlations) == {"loc", "ll"}


def _stacked_coordinates():
    """(predictions, observations, (n, 2) coordinates) as DataArrays with one ``point`` dimension of (site, hour)."""
    xr = pytest.importorskip("xarray")
    o, p, _, rng = _case(120, 5)
    grid = xr.Dataset({"obs": (("site", "hour"), o.reshape(6, 20)), "pred": (("site", "hour"), p.reshape(6, 20)),
                       "xy": (("site", "hour", "axis"), np.repeat(rng.uniform(0, 10, (6, 2)), 20, axis=0).reshape(6, 20, 2))},
                      coords={"site": list("abcdef"), "hour": range(20)}).stack(point=("site", "hour"))
    return grid["pred"], grid["obs"], grid["xy"].transpose("point", "axis")


def test_an_n_by_d_dataarray_gives_the_numbers_of_the_same_numpy_array():
    pred, obs, xy = _stacked_coordinates()
    got = error_sources(pred, obs, seed=0, near={"place": xy})
    ref = error_sources(pred.to_numpy(), obs.to_numpy(), seed=0, near={"place": xy.to_numpy()})
    assert np.isfinite(ref.correlations["place"]["r"])
    assert got.correlations == ref.correlations
    assert str(got) == str(ref)


def test_an_n_by_d_dataarray_must_have_the_labels_of_the_observations():
    pred, obs, xy = _stacked_coordinates()
    with pytest.raises(ValueError, match="coordinate 'point' differs"):
        error_sources(pred, obs, near={"place": xy[::-1]})
    with pytest.raises(ValueError, match=r"has dimensions \('row', 'axis'\)"):
        error_sources(pred, obs, near={"place": type(xy)(xy.to_numpy(), dims=("row", "axis"))})


def test_the_hint_for_a_transposed_n_by_d_dataarray_works():
    pred, obs, xy = _stacked_coordinates()
    with pytest.raises(ValueError, match="transpose first") as info:
        error_sources(pred, obs, near={"place": xy.T})
    hint = "near['place'].transpose(*obs.dims, ...)"
    assert hint in str(info.value)
    fixed = eval(hint, {"near": {"place": xy.T}, "obs": obs})
    assert error_sources(pred, obs, seed=0, near={"place": fixed}).correlations == error_sources(pred, obs, seed=0, near={"place": xy}).correlations


def test_an_array_without_columns_is_refused_with_a_clear_message():
    o, p, _, _ = _case(60, 6)
    with pytest.raises(ValueError, match=r"near\['x'\] has no columns"):
        error_sources(p, o, near={"x": np.zeros((60, 0))})


def test_datetime_objects_with_a_missing_one_give_no_warning():
    """NumPy 2.5 warns about a NaT without a unit and will refuse it later."""
    o, p, _, _ = _case(60, 6)
    start = datetime.datetime(2026, 1, 1)
    times = np.array([start + datetime.timedelta(hours=h) for h in range(60)], dtype=object)
    times[7] = None
    ref = np.datetime64("2026-01-01", "ns") + np.arange(60) * np.timedelta64(1, "h")
    ref[7] = np.datetime64("NaT", "ns")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = error_sources(p, o, seed=0, near={"when": times})
    assert str(got) == str(error_sources(p, o, seed=0, near={"when": ref}))


@pytest.mark.parametrize("scale", [1e160, 1e-175])
def test_correlation_does_not_depend_on_the_scale_of_the_item(scale):
    rng = np.random.default_rng(4)
    x = rng.normal(size=120)
    xy = rng.normal(size=(120, 2))
    e = np.sin(2 * x) + rng.normal(0, 0.5, 120)
    ref, _, _ = _check(e, {"x": x, "xy": xy})
    big, _, _ = _check(e, {"x": x * scale, "xy": xy * scale})
    for k in ("x", "xy"):
        assert big[k]["r"] == pytest.approx(ref[k]["r"], abs=1e-12)
        assert np.isfinite(big[k]["r"])


@pytest.mark.parametrize("dtype, base", [(np.int64, 2 ** 60), (np.uint64, 2 ** 63 + 2 ** 60), (np.int64, -2 ** 62)])
def test_large_integers_keep_their_differences(dtype, base):
    rng = np.random.default_rng(5)
    steps = np.cumsum(rng.integers(1, 6, 100))
    e = np.sin(steps / 40.0) + rng.normal(0, 0.3, 100)
    ref, _, _ = _check(e, {"t": steps.astype(float)})
    big, _, _ = _check(e, {"t": (np.array(base, dtype=dtype) + steps.astype(dtype))})
    assert big["t"]["r"] == ref["t"]["r"]
    item = _near.read_near({"t": np.array(base, dtype=dtype) + steps.astype(dtype)}, e, 100)["t"]
    assert np.array_equal(item.x[:, 0], steps - steps.min())


def test_places_less_than_a_metre_apart_are_still_different_places():
    rng = np.random.default_rng(6)
    n_places, per = 20, 10
    lat = 47.0 + np.repeat(rng.uniform(0, 1e-5, n_places), per)        # 1e-5 degrees is 1.1 m
    lon = 8.0 + np.repeat(rng.uniform(0, 1e-5, n_places), per)
    effect = rng.normal(size=n_places)
    e = np.repeat(effect, per) + rng.normal(0, 0.5, n_places * per)
    corr, _, _ = _check(e, {"place": {"lat": lat, "lon": lon}})
    same = (lat[:, None] == lat[None]) & (lon[:, None] == lon[None])
    dist = np.where(same, 0.0, 1.0)
    assert corr["place"]["r"] == pytest.approx(_brute_r(e, dist), abs=1e-9)
    # a cluster within 2 metres, no repeated place: the nearest neighbour is the nearest on the sphere
    lat2, lon2 = 47.0 + rng.uniform(0, 2e-5, 200), 8.0 + rng.uniform(0, 2e-5, 200)
    e2 = np.sin(lat2 * 1e5) + rng.normal(0, 0.3, 200)
    corr2, _, _ = _check(e2, {"p": {"lat": lat2, "lon": lon2}})
    assert corr2["p"]["r"] == pytest.approx(_brute_r(e2, _great_circle(lat2, lon2)), abs=1e-9)


def test_any_pandas_categorical_is_a_label():
    pd = pytest.importorskip("pandas")
    ids = np.tile(np.arange(1, 6), 12)
    for value in (pd.Series(pd.Categorical(ids)), pd.Categorical(ids), pd.Categorical(ids.astype(float)), pd.Categorical(ids.astype(str))):
        assert _near.read_near({"x": value}, np.zeros(60), 60)["x"].kind == "label"
    assert _near.read_near({"x": ids}, np.zeros(60), 60)["x"].kind == "number"
    o, p, _, _ = _case(60, 4)
    r = error_sources(p, o, near={"batch": pd.Categorical(ids)})
    assert r.correlations["batch"]["text"] in ("no correlation detected", "too few points to tell") or "with the same batch" in r.correlations["batch"]["text"]


# ---------------------------------------------------------------------------------------------
# The parts of the method that a plausible mistake would leave looking right
# ---------------------------------------------------------------------------------------------

def test_a_slow_trend_is_not_taken_for_the_cause_of_a_slow_error_because_blocks_of_time_are_flipped():
    hits = 0
    for seed in range(24):
        rng = np.random.default_rng(900 + seed)
        n = 600
        t = np.arange(n, dtype=float)
        e = _ar(n, 0.99, rng) + rng.normal(size=n)
        corr, _, _ = _check(e, {"time": t, "trend": t / n + rng.normal(0, 0.1, n)}, seed=seed)
        hits += corr["trend"]["detected"]
        assert corr["time"]["detected"]
    assert hits <= 11            # 24 runs: about 5 are found with the block flips and about 17 without them


def test_shuffled_rows_give_the_same_components_when_the_curve_matters():
    p, o, near, rng = _sites(sites=10, steps=60, seed=8, delay=1)
    p = 40 + 0.05 * (p - 40) ** 2 + 0.6 * (p - 40)               # a convex curve of the observations
    p = np.where(o > 0, p + 0.0 * o, p)
    for max_lag in (None, 2):
        ref = error_sources(p, o, max_lag=max_lag, near=near, seed=1)
        assert ref.components["nonlinearity"] > 0
        q = rng.permutation(o.size)
        got = error_sources(p[q], o[q], max_lag=max_lag, near={k: v[q] for k, v in near.items()}, seed=1)
        for k in PARTS:
            assert got.components[k] == pytest.approx(ref.components[k], rel=1e-12, abs=1e-300)


def _direct_lag_bootstrap(p, o, max_lag, block, n_boot, seed):
    """Range and sign share of the best lag over moving-block resamples of the times, written out from the definition.

    ``p`` and ``o`` are (places, times) on a complete grid; the squared errors of all places at one time are added."""
    sites, steps = o.shape
    lags = np.arange(-max_lag, max_lag + 1)
    width = steps - 2 * max_lag
    diffs = [p[:, max_lag + k:steps - max_lag + k] - o[:, max_lag:steps - max_lag] for k in lags]
    per_time = np.array([((d - d.mean()) ** 2).sum(axis=0) for d in diffs])            # (lags, times)
    starts = np.random.default_rng(seed).integers(0, width - block + 1, size=(n_boot, -(-width // block)))
    totals = np.array([[sum(per_time[j, s:s + block].sum() for s in row) for j in range(lags.size)] for row in starts])
    best = lags[np.argmin(totals, axis=1)]
    full = lags[np.argmin([d.var() for d in diffs])]
    ordered = np.sort(best)
    low, high = ordered[int(np.floor(0.05 * (n_boot - 1)))], ordered[int(np.ceil(0.95 * (n_boot - 1)))]
    return (int(low), int(high)), float(np.mean(np.sign(best) == np.sign(full)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_lag_bootstrap_adds_the_places_at_each_time_and_draws_blocks_of_times(seed):
    rng = np.random.default_rng(seed)
    sites, steps = 5, 70
    base = rng.normal(0, 1, (sites, steps + 2)).cumsum(axis=1) * 0.3
    o = base[:, 2:]
    p = base[:, 1:steps + 1] + rng.normal(0, 1.2, (sites, steps))               # a delay of 1 step, much noise
    site = np.repeat(np.arange(sites), steps)
    hour = np.tile(np.arange(steps), sites).astype(float)
    q = rng.permutation(sites * steps)
    r = error_sources(p.ravel()[q], o.ravel()[q], max_lag=3, block_length=7, n_boot=200, seed=seed,
                      near={"time": hour[q], "place": site[q]})
    expected_range, expected_share = _direct_lag_bootstrap(p, o, 3, 7, 200, seed)
    assert r.lag_range == expected_range
    assert r.lag_sign_share == pytest.approx(expected_share, abs=1e-12)
    assert r.lag_range[0] < r.lag_range[1]


def test_mediated_and_additive_effects_do_not_make_a_pair():
    # additive: place and time both matter, and the pair would beat each single r but not their sum
    sites, steps = 40, 40
    rng = np.random.default_rng(12)
    site = np.repeat(np.arange(sites), steps)
    t = np.tile(np.arange(steps), sites)
    e = (rng.normal(size=sites)[site] + rng.normal(size=steps)[t]) / np.sqrt(2) + 0.7 * rng.normal(size=sites * steps)
    corr, pair, _ = _check(e, {"time": t.astype(float), "place": site})
    assert corr["time"]["detected"] and corr["place"]["detected"] and pair is None
    # mediated: the error follows a temperature that has a daily cycle and a level at each site
    rng = np.random.default_rng(13)
    sites, steps = 30, 40
    site = np.repeat(np.arange(sites), steps)
    t = np.tile(np.arange(steps), sites)
    temp = 8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 4, sites)[site] + rng.normal(0, 2, sites * steps)
    e = (temp - temp.mean()) ** 2 / temp.var() + rng.normal(size=sites * steps)
    corr, pair, _ = _check(e, {"place": site, "time": t.astype(float), "temperature": temp})
    assert corr["temperature"]["detected"] and pair is None


def test_a_weak_correlation_is_detected_by_chance_not_by_size():
    rng = np.random.default_rng(14)
    n = 2000
    x = rng.uniform(0, 1, n)
    e = 0.3 * np.sin(8 * x) + rng.normal(size=n)
    corr, _, _ = _check(e, {"x": x})
    assert 0 < corr["x"]["r"] < 0.1
    assert corr["x"]["detected"] and corr["x"]["p"] <= 0.05
    # a correlation as large as 0.1 by luck would be detected only if the flips agree: independent data is not
    null, _, _ = _check(rng.normal(size=n), {"x": x})
    assert not null["x"]["detected"]


@pytest.mark.parametrize("max_lag", [5, None])
def test_time_step_with_datetimes_raises(max_lag):
    # Hourly times and time_step="1 day" used to print "model 2 day late" for a shift of 2 hours.
    noise = np.random.default_rng(1).normal(size=309)
    o = np.convolve(noise, np.ones(8) / 8, "valid")
    hourly = np.datetime64("2024-01-01T00") + np.arange(300) * np.timedelta64(1, "h")
    for times in (hourly, hourly.astype(object)):
        with pytest.raises(ValueError, match="time_step cannot be used when near"):
            error_sources(o[:-2], o[2:], max_lag=max_lag, time_step="1 day", near={"time": times}, seed=0)
    r = error_sources(o[:-2], o[2:], max_lag=5, near={"time": hourly}, seed=0)
    assert r.lag == 2 and r.lag_label is None and "model 2 steps late" in repr(r)
    numbers = error_sources(o[:-2], o[2:], max_lag=5, time_step="1 h", near={"time": np.arange(300)}, seed=0)
    assert numbers.lag_label == "2 h"  # numbers carry no unit, so time_step still names it
