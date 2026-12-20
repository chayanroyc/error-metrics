"""NSE, NSEdecomposition and KSdecomposition stay exact for tiny and huge values."""
import math
import warnings

import numpy as np
import pytest
from _metric_probe_kwargs import required_kwargs
import _weights_reference as R
from _weights_reference import ARGUMENTS

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics.core import _spec

SCALES = [1e-300, 1e-170, 1e-160, 1.0, 1e150, 1e300]
PRED = np.array([1.0, 2.0, 4.0])
OBS = np.array([1.0, 2.0, 3.0])
SQUARED = ("MSD", "SB", "SDSD", "LCS")


def _ks(scale):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = ErrorMetrics(PRED * scale, OBS * scale).kobayashi_salam_decomposition()
    return value, [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]


def test_nse_exact_at_1e_160():
    em = ErrorMetrics(PRED * 1e-160, OBS * 1e-160)
    assert em.nash_sutcliffe_efficiency() == 0.5
    assert em.nse_decomposition()[0] == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize("scale", SCALES)
def test_nse_and_decomposition_match_scale_one(scale):
    base = ErrorMetrics(PRED, OBS)
    em = ErrorMetrics(PRED * scale, OBS * scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nse = em.nash_sutcliffe_efficiency()
        components = em.nse_decomposition()
    assert nse == pytest.approx(base.nash_sutcliffe_efficiency(), rel=1e-12)
    assert components[0] == pytest.approx(nse, rel=1e-12)
    assert components == pytest.approx(base.nse_decomposition(), rel=1e-12)


@pytest.mark.parametrize("scale", [1e-170, 1e150, 1e300])
def test_nse_constant_observations_still_nan_with_warning(scale):
    em = ErrorMetrics(PRED * scale, np.full(3, 2.0 * scale))
    with pytest.warns(MetricWarning, match="NSE is NaN"):
        assert np.isnan(em.nash_sutcliffe_efficiency())
    with pytest.warns(MetricWarning, match="NSEdecomposition is NaN"):
        assert all(np.isnan(em.nse_decomposition()))


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e150])
def test_perfect_forecast_stays_ideal(scale):
    x = np.array([1.0, 2.0, 5.0]) * scale
    em = ErrorMetrics(x, x.copy())
    assert em.nash_sutcliffe_efficiency() == 1.0
    assert em.nse_decomposition() == (1.0, 1.0, 0.0, 0.0)
    assert em.kobayashi_salam_decomposition() == (0.0,) * 7


@pytest.mark.parametrize("scale", SCALES)
def test_ks_shares_exact_at_every_scale(scale):
    base, _ = _ks(1.0)
    value, _ = _ks(scale)
    assert value[4:] == pytest.approx(base[4:], rel=1e-12)
    assert sum(value[4:]) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("scale", SCALES)
def test_ks_squared_parts_or_nan_with_warning(scale):
    base, _ = _ks(1.0)
    value, messages = _ks(scale)
    assert not any(np.isinf(v) for v in value)
    undefined = []
    for name, got, ref in zip(SQUARED, value[:4], base[:4]):
        with np.errstate(all="ignore"):
            expected = (ref * scale) * scale
        if np.isnan(got):
            undefined.append(name)
            assert not np.isfinite(expected) or expected == 0
        else:
            assert np.isfinite(expected) and expected > 0
            # Subnormal results keep only a few digits.
            rel = 1e-12 if expected > 2.3e-308 else 1e-2
            assert got == pytest.approx(expected, rel=rel)
    if undefined:
        assert len(messages) == 1
        assert "too small to store as a float" in messages[0] or "too large to store as a float" in messages[0]
        assert all(name in messages[0] for name in undefined)
    else:
        assert not messages


@pytest.mark.parametrize("scale", [1e-300, 1e-170])
def test_ks_underflow_is_never_the_perfect_match_tuple(scale):
    value, messages = _ks(scale)
    assert value != (0.0,) * 7
    assert all(np.isnan(v) for v in value[:4])
    assert "too small" in messages[0]


@pytest.mark.parametrize("scale", [1e300])
def test_ks_overflow_is_nan_not_inf(scale):
    value, messages = _ks(scale)
    assert all(np.isnan(v) for v in value[:4])
    assert "too large" in messages[0]


def _old_nse(pred, obs):
    diff = pred - obs
    return 1 - np.sum(diff ** 2) / np.sum((obs - obs.mean()) ** 2)


def _old_murphy(pred, obs):
    sd_o, sd_p = obs.std(), pred.std()
    r = np.corrcoef(pred, obs)[0, 1]
    skill = 1.0 - np.mean((pred - obs) ** 2) / sd_o ** 2
    c = ((pred.mean() - obs.mean()) / sd_o) ** 2
    return (skill, r ** 2, (r - sd_p / sd_o) ** 2, c)


def _old_ks(pred, obs):
    sd_o, sd_p = obs.std(), pred.std()
    cov = np.mean((pred - pred.mean()) * (obs - obs.mean()))
    msd = np.mean((pred - obs) ** 2)
    sb = (pred.mean() - obs.mean()) ** 2
    sdsd = (sd_p - sd_o) ** 2
    lcs = max(0.0, 2.0 * (sd_p * sd_o - cov))
    return (msd, sb, sdsd, lcs, sb / msd, sdsd / msd, lcs / msd)


@pytest.mark.parametrize("seed", range(5))
def test_normal_data_matches_old_formulas(seed):
    rng = np.random.default_rng(seed)
    obs = rng.uniform(1, 50, 40)
    pred = obs * rng.uniform(0.8, 1.2, 40) + rng.normal(0, 2, 40)
    em = ErrorMetrics(pred, obs)
    assert em.nash_sutcliffe_efficiency() == pytest.approx(_old_nse(pred, obs), rel=1e-12)
    assert em.nse_decomposition() == pytest.approx(_old_murphy(pred, obs), rel=1e-12)
    assert em.kobayashi_salam_decomposition() == pytest.approx(_old_ks(pred, obs), rel=1e-12, abs=1e-15)


TOO_NEGATIVE = "is NaN because the skill score is below about -1e308, too large to store as a float."


@pytest.mark.parametrize("method, abbr", [
    ("nash_sutcliffe_efficiency", "NSE"), ("efficiency_coefficient", "EC"),
    ("skill_score_against_climatology", "SS"), ("normalized_nse", "NNSE"),
])
def test_skill_below_float_range_names_the_cause(method, abbr):
    # Pred 1, 2 vs obs 1e-200, 2e-200: NSE = 1 - 5 / 0.5e-400, about -1e401.
    em = ErrorMetrics([1.0, 2.0], [1e-200, 2e-200])
    with pytest.warns(MetricWarning) as record:
        value = getattr(em, method)()
    assert np.isnan(value)
    assert [str(w.message) for w in record] == [f"{abbr} {TOO_NEGATIVE}"]


def test_murphy_keeps_storable_parts_when_skill_is_below_float_range():
    em = ErrorMetrics([1.0, 2.0], [1e-200, 2e-200])
    with pytest.warns(MetricWarning, match=f"NSEdecomposition {TOO_NEGATIVE}"):
        ss, a, b, c = em.nse_decomposition()
    assert np.isnan(ss) and np.isnan(b) and np.isnan(c)
    assert a == pytest.approx(1.0)  # r = 1, so A = r^2 is still stored


def test_observations_that_scale_to_zero_still_name_the_cause():
    # Dividing by the scale 1e300 turns every observation into 0, but the raw observations vary.
    em = ErrorMetrics([1e300, -1e300, 0.0], [1e-300, 2e-300, 0.0])
    with pytest.warns(MetricWarning, match=f"NSE {TOO_NEGATIVE}"):
        assert np.isnan(em.nash_sutcliffe_efficiency())


@pytest.mark.parametrize("shift", [-540, -600, -800, -1000])
def test_pcd_counts_matching_steps_at_any_scale(shift):
    # The product of two tiny differences underflows to 0, which counted a matching step as a miss.
    pred = np.array([1.0, 2.0, 1.5, 3.0, 3.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0, 2.0, 2.5, 1.0])
    base = ErrorMetrics(pred, obs).prediction_of_change_in_direction()
    assert base == pytest.approx(2 / 5)  # steps 1 and 5 match; the flat step 4 of pred does not
    scale = 2.0 ** shift
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = ErrorMetrics(pred * scale, obs * scale).prediction_of_change_in_direction()
    assert value == base


# ---- tiny values: a metric with a scale_degree gives scale-1 value times 2^(shift * degree) ----------------------

SCALED = sorted(a for a in MetricRegistry.get_all_metrics() if _spec(a).scale_degree is not None)
SHIFTS = (-518, -530, -560, -700, -1000)
TOLERANCE = 1e-12


def _datasets():
    rng = np.random.default_rng(7)
    out = {}
    o = rng.normal(5, 1, 50)
    out["normal50"] = (o + rng.normal(0.3, 0.6, 50), o)
    o = rng.normal(0, 1, 40)
    out["signed40"] = (0.8 * o + rng.normal(0, 0.5, 40), o)
    o = rng.lognormal(0, 0.7, 60)
    out["lognorm60"] = (o * rng.lognormal(0.05, 0.3, 60), o)
    return out


def _near_perfect():
    """Values near 2^-480 whose differences are near 2^-530, scaled to ordinary size (2^480 times larger)."""
    rng = np.random.default_rng(11)
    o = rng.uniform(1, 2, 50)
    return o + 2.0 ** -50 * rng.normal(size=50), o


def _degrees(abbr, n):
    degree = _spec(abbr).scale_degree
    return list(degree) + [None] * (n - len(degree)) if isinstance(degree, tuple) else [degree] * n


def _components(abbr, pred, obs, weights=None):
    """(components as floats or None, MetricWarning texts) of one metric on the data."""
    kwargs = {**required_kwargs(abbr), **ARGUMENTS.get(abbr, {})}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = MetricRegistry.get_metric(abbr).function(ErrorMetrics(pred, obs, point_weights=weights), **kwargs)
    texts = [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]
    values = value if isinstance(value, tuple) else (value,)
    return [float(v) if isinstance(v, (float, np.floating)) else None for v in values], texts


def _scale_failures(abbr, cases, shifts, weights=None):
    """(data, shift, component, got, want) of every component that is not scale-1 value times 2^(shift * degree).

    A component is skipped when it is not a finite float at scale 1 or when its true value is not a normal float.
    """
    failures = []
    for name, (pred, obs) in cases.items():
        w = None if weights is None else weights[:len(obs)]
        base, _ = _components(abbr, pred, obs, w)
        degrees = _degrees(abbr, len(base))
        for shift in shifts:
            scaled_pred, scaled_obs = np.ldexp(pred, shift), np.ldexp(obs, shift)
            if not (np.array_equal(np.ldexp(scaled_pred, -shift), pred) and np.array_equal(np.ldexp(scaled_obs, -shift), obs)):
                continue  # the scaled data are not exact
            got, _ = _components(abbr, scaled_pred, scaled_obs, w)
            if len(got) != len(base):
                failures.append((name, shift, "length", got, base))
                continue
            for i, (b, g, d) in enumerate(zip(base, got, degrees)):
                if d is None or b is None or not math.isfinite(b):
                    continue
                if b != 0 and not -1021 <= math.frexp(b)[1] + shift * d <= 1023:
                    continue
                want = math.ldexp(b, shift * d) if b != 0 else 0.0
                if g is None or not math.isfinite(g) or abs(g - want) > TOLERANCE * abs(want):
                    failures.append((name, shift, i, g, want))
    return failures


@pytest.mark.parametrize("abbr", SCALED)
def test_every_scaled_metric_follows_its_degree_down_to_2_pow_minus_1000(abbr):
    assert _scale_failures(abbr, _datasets(), SHIFTS) == []


@pytest.mark.parametrize("abbr", SCALED)
def test_every_scaled_metric_follows_its_degree_on_near_perfect_tiny_data(abbr):
    # Values near 2^-480 and differences near 2^-530.
    assert _scale_failures(abbr, {"near_perfect": _near_perfect()}, (-480,)) == []


@pytest.mark.parametrize("abbr", ["MAE", "RMSE", "R", "KGE", "NSE", "LCCC", "MBD", "SD", "CRMSE", "EV", "WIA", "MSE"])
def test_weighted_scaled_metrics_follow_their_degree(abbr):
    weights = np.random.default_rng(3).uniform(0.5, 2.0, 60)
    assert _scale_failures(abbr, _datasets(), SHIFTS, weights) == []


# ---- the shortcuts hand tiny groups, draws and subsets to ErrorMetrics ------------------------------------------

SIX = ["MAE", "MAGE", "CRPS", "MSE", "RMSE", "MB"]


def test_grouped_fast_path_hands_a_tiny_group_to_error_metrics(monkeypatch):
    import error_metrics.grouped as grouped_module
    from error_metrics import grouped_metrics

    rng = np.random.default_rng(3)
    n_groups = grouped_module._FAST_MIN_GROUPS + 20
    obs = rng.normal(5.0, 2.0, (n_groups, 4))
    pred = obs + rng.normal(0.0, 1.0, obs.shape)
    expected_rmse = ErrorMetrics(pred[77], obs[77]).root_mean_squared_error()
    pred[77], obs[77] = np.ldexp(pred[77], -540), np.ldexp(obs[77], -540)
    seen = []
    real = grouped_module._fast_values

    def spy(*a, **k):
        values, trusted = real(*a, **k)
        seen.append(int(trusted.sum()))
        return values, trusted

    monkeypatch.setattr(grouped_module, "_fast_values", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = grouped_metrics(pred, obs, SIX, "rows")
        assert seen and seen[-1] == n_groups - 1  # every group but the tiny one was scored by the fast path
        monkeypatch.setattr(grouped_module, "_FAST", False)
        reference = grouped_metrics(pred, obs, SIX, "rows")
    for base in SIX:
        assert fast.per_group[base].tobytes() == reference.per_group[base].tobytes(), base
    assert fast.per_group["RMSE"][77] == pytest.approx(np.ldexp(expected_rmse, -540), rel=1e-12)


def _tiny_draw_table(names=("MB", "MAE", "MSE", "RMSE")):
    from error_metrics.ranking import _PointwiseTable, _resolve_metric

    rng = np.random.default_rng(4)
    n = 40
    obs = rng.normal(5.0, 1.0, n)
    pred = obs + rng.normal(0.0, 0.5, n)
    obs[:10], pred[:10] = np.ldexp(obs[:10], -520), np.ldexp(pred[:10], -520)  # ten tiny pairs
    table = _PointwiseTable(obs, {"a": pred}, ["a"], [_resolve_metric(name, {}, {}) for name in names])
    return table, obs, pred


def test_pointwise_table_hands_a_draw_below_2_pow_minus_200_to_the_metric():
    table, obs, _ = _tiny_draw_table()
    tiny = np.array([0, 3, 3, 7, 9])  # only tiny pairs: the largest value of the draw is below 2^-200
    assert table.values("a", tiny, obs[tiny]) is None
    mixed = np.array([0, 3, 12, 20])
    assert table.values("a", mixed, obs[mixed]) is not None


def test_rank_resampling_hands_every_tiny_draw_to_error_metrics(monkeypatch):
    from error_metrics import rank
    from error_metrics.ranking import _PointwiseTable

    rng = np.random.default_rng(1)
    n = 40
    obs = rng.normal(5.0, 1.0, n)
    a = obs + rng.normal(0, 0.5, n)
    b = obs + rng.normal(0, 0.4, n)
    for series in (obs, a, b):
        series[1:] = np.ldexp(series[1:], -520)  # one ordinary pair, 39 tiny ones: about a third of the draws are tiny
    cands = {"a": a, "b": b}
    kw = dict(n_resamples=300, seed=2, stability=True, n_draws=10)
    seen = {"tiny": 0, "other": 0}
    real = _PointwiseTable.values

    def spy(self, c, idx, o):
        row = real(self, c, idx, o)
        if cands[c][idx].size and max(np.abs(cands[c][idx]).max(), np.abs(o).max()) < 2.0 ** -200:
            seen["tiny"] += 1
            assert row is None  # a draw whose largest value is tiny is scored by ErrorMetrics
        else:
            seen["other"] += 1
        return row

    monkeypatch.setattr(_PointwiseTable, "values", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = rank(cands, obs, ["MB", "MAE", "RMSE"], **kw)
        monkeypatch.setattr(_PointwiseTable, "plan", classmethod(lambda cls, *args, **kwargs: None))
        slow = rank(cands, obs, ["MB", "MAE", "RMSE"], **kw)
    assert seen["tiny"] > 0 and seen["other"] > 0
    assert np.array_equal(fast.resampling["ranks"], slow.resampling["ranks"])
    assert fast.resampling["p_rank1"] == slow.resampling["p_rank1"]


@pytest.mark.parametrize("base", ["MAE", "MSE", "RMSE", "MB", "MAGE", "CRPS"])
def test_fast_jackknife_steps_aside_when_a_subset_is_tiny(base):
    from error_metrics._intervals import mean_jackknife

    rng = np.random.default_rng(5)
    obs = np.ldexp(rng.normal(5.0, 1.0, 12), -600)
    pred = obs + np.ldexp(rng.normal(0.0, 0.5, 12), -600)
    assert mean_jackknife(base, pred, obs) is None  # the whole sample is tiny
    # Only the subset without the one large pair is tiny.
    obs[4], pred[4] = 5.0, 5.5
    assert mean_jackknife(base, pred, obs) is None
    obs[4], pred[4] = np.ldexp(5.0, -600), np.ldexp(5.5, -600)
    obs[0], pred[0] = 5.0, 5.5
    assert mean_jackknife(base, pred, obs) is None


def test_bca_interval_never_takes_the_fast_jackknife_for_tiny_subsets(monkeypatch):
    import error_metrics.core as core_module

    rng = np.random.default_rng(6)
    obs = rng.normal(5.0, 1.0, 30)
    pred = obs + rng.normal(0.0, 0.5, 30)
    obs[1:], pred[1:] = np.ldexp(obs[1:], -520), np.ldexp(pred[1:], -520)  # one ordinary pair, 29 tiny ones
    ordinary = rng.normal(5.0, 1.0, 30)
    results = []
    real = core_module.mean_jackknife

    def spy(*args, **kwargs):
        results.append(real(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(core_module, "mean_jackknife", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = ErrorMetrics(pred, obs).get_metrics(["RMSE", "MAE", "MSE"], ci=0.95, method="bca", seed=1)
        assert results and all(r is None for r in results)  # the subsets without the ordinary pair are tiny
        results.clear()
        ErrorMetrics(ordinary + 0.3 * rng.normal(size=30), ordinary).get_metrics(["RMSE", "MAE", "MSE"], ci=0.95, method="bca", seed=1)
        assert results and any(r is not None for r in results)  # ordinary data still use it
        monkeypatch.setattr(core_module, "mean_jackknife", lambda *args, **kwargs: None)
        slow = ErrorMetrics(pred, obs).get_metrics(["RMSE", "MAE", "MSE"], ci=0.95, method="bca", seed=1)
    for key in ("RMSE", "MAE", "MSE"):
        assert fast.intervals[key] == slow.intervals[key], key



@pytest.mark.parametrize("abbr", SCALED)
def test_tiny_data_give_the_warnings_of_scale_one_and_none_from_the_first_attempt(abbr):
    # A value that is finite at scale 1 and on the tiny data carries the same MetricWarning texts at both scales
    # (domain notes only, such as the points that MRAE skips), so the failed first attempt leaks none. A NaN
    # carries exactly one MetricWarning.
    for name, (pred, obs) in _datasets().items():
        base, base_texts = _components(abbr, pred, obs)
        for shift in (-520, -600):
            scaled_pred, scaled_obs = np.ldexp(pred, shift), np.ldexp(obs, shift)
            if not (np.array_equal(np.ldexp(scaled_pred, -shift), pred) and np.array_equal(np.ldexp(scaled_obs, -shift), obs)):
                continue
            got, texts = _components(abbr, scaled_pred, scaled_obs)
            if any(g is not None and math.isnan(g) for g in got):
                assert len(texts) == 1, (name, shift, texts)
            elif all(b is not None and math.isfinite(b) for b in base) and all(g is not None and math.isfinite(g) for g in got):
                assert texts == base_texts, (name, shift, texts, base_texts)


def _degenerate_cases():
    rng = np.random.default_rng(0)
    varying = rng.uniform(1, 10, 20)
    return {
        "constant_obs": (5 + rng.normal(0, 1, 20), np.full(20, 5.0)),
        "constant_pred": (np.full(20, 5.0), varying.copy()),
        "constant_offset": (varying + 1, varying.copy()),
        "zero_mean_obs": (np.linspace(-2, 2, 21) + rng.normal(0, 0.3, 21), np.linspace(-2, 2, 21)),
        "zero_obs": (rng.uniform(1, 2, 20), np.zeros(20)),
        "some_zero_obs": (rng.uniform(1, 2, 20), np.where(np.arange(20) % 5 == 0, 0.0, varying)),
        "negative": (-varying, varying.copy()),
        "two_points": (np.array([1.0, 2.0]), np.array([2.0, 1.0])),
    }


@pytest.mark.parametrize("abbr", SCALED)
def test_tiny_degenerate_data_give_the_nan_pattern_and_warnings_of_scale_one(abbr):
    # Where the true value can be stored, the tiny data are NaN in the same components and carry the same
    # warning texts (reason and possible causes) as at scale 1.
    for name, (pred, obs) in _degenerate_cases().items():
        base, base_texts = _components(abbr, pred, obs)
        degrees = _degrees(abbr, len(base))
        for shift in (-520, -600):
            got, texts = _components(abbr, np.ldexp(pred, shift), np.ldexp(obs, shift))
            assert len(got) == len(base), (name, shift)
            storable = True
            for b, d in zip(base, degrees):
                if b is not None and math.isfinite(b) and b != 0 and d is not None and not -1021 <= math.frexp(b)[1] + shift * d <= 1023:
                    storable = False
            if not storable:
                continue
            nan_base = [b is not None and math.isnan(b) for b in base]
            nan_got = [g is not None and math.isnan(g) for g in got]
            assert nan_got == nan_base, (name, shift, got, base)
            assert texts == base_texts, (name, shift, texts, base_texts)


def test_crm_of_tiny_data_with_opposite_signed_means_is_nan_with_a_warning():
    # The product of two tiny means underflows to 0, which hid their opposite signs and gave -2.0 with no warning.
    pred = np.ldexp(-np.arange(1.0, 21.0), -600)
    obs = np.ldexp(np.arange(1.0, 21.0), -600)
    with pytest.warns(MetricWarning, match="CRM is NaN because the prediction and observation means have different signs"):
        assert np.isnan(ErrorMetrics(pred, obs).coefficient_of_residual_mass())


# ---- one series tiny, the other ordinary: no wrong value without a warning ----------------------------------------

ONE_SERIES_SHIFTS = (-530, -600, -1000)
NORMAL_FLOAT = 2.0 ** -1022
REFERENCED = sorted(R.REFERENCES)


def _comparable(abbr, value):
    """The components of a library value, squared as tests/test_point_weights_exact.py does for a square-root metric."""
    with np.errstate(over="ignore"):
        if abbr in R.TUPLES:
            squared = R.SQUARED_PARTS.get(abbr, ())
            return [v * abs(v) if i in squared else v for i, v in enumerate(value)]
        value = value[0] if isinstance(value, tuple) else value
        if abbr in R.SIGNED:
            return [value * abs(value)]
        return [value ** 2 if abbr in R.SQUARED else value]


def _storable(reference):
    """The reference as a float, or None when its true value is too large or too small (not 0) to be a normal float."""
    try:
        exact = float(reference)
    except OverflowError:
        return None
    return None if reference != 0 and abs(exact) < NORMAL_FLOAT else exact


# Named exemptions of the registry-wide one-series test, each with its reason. They are reported, not fixed here.
# A component of EXEMPT_NAN may be NaN with a warning although the exact value fits in a float; a finite value must be exact.
EXEMPT_NAN = {
    ("KGE", 0): "the score divides by the mean of the tiny series; the true value is near 1e160 and above",
    ("KGE", 1): "weighted KGE with tiny observations: a Python float ** overflows, all four components are NaN (as before)",
    ("KGE", 3): "same as (KGE, 1)",
    ("KGE", 2): "same as (KGE, 1)",
    ("KGE2012", 0): "same cause as KGE",
    ("KGEdp", 0): "same cause as KGE",
    ("LME", 0): "same cause as KGE",
    ("LCEf", 0): "same cause as KGE",
    ("RED", 0): "same cause as KGE",
    ("U95", 0): "same cause as KGE (it divides by the observation mean)",
    ("RD", 0): "the sum of (error / observation)^2 overflows for tiny observations although the ratio of sums fits",
}
# A component of EXEMPT_LOSSY is not checked: these metrics have no scale_degree and their docstring states the NaN or the
# digits near 2^-530 that tiny data lose (GTcriteria, Rm), or they are outside this fix (INE).
EXEMPT_LOSSY = {("GTcriteria", i) for i in range(5)} | {("Rm", 0)} | {("INE", i) for i in range(6)}
# These are 1 - ratio with a ratio within 1e-157 of 1: no double holds the difference, so the absolute error counts.
CANCELLATION = {"EV", "VAF", "WIA", "lambda"}


def _series_data(pred, obs, which, shift):
    """The data with one series (or, for "split", the predictions by 2 ** (3 shift / 2) and the observations by 2 ** (shift / 2)) scaled."""
    if which == "split":  # both tiny, at different sizes
        return np.ldexp(np.array(pred, float), 3 * shift // 2), np.ldexp(np.array(obs, float), shift // 2)
    return (np.ldexp(np.array(pred, float), shift if which == "pred" else 0),
            np.ldexp(np.array(obs, float), shift if which == "obs" else 0))


def _one_series_failures(abbr, which, shifts=ONE_SERIES_SHIFTS, weighted=False):
    """(data, shift, component, got, reference, warnings) of every component that is not the exact value.

    ``which`` names the series multiplied by 2 ** shift ("pred" or "obs"), or "split" for both at different sizes.
    A component whose exact value is a normal float (or 0) must equal it within 1e-9 relative (1e-12 absolute for 0).
    A component whose exact value is undefined must be NaN, with exactly one MetricWarning. A component whose exact
    value is not a normal float is not checked. EXEMPT_NAN, EXEMPT_LOSSY and CANCELLATION name the exceptions.
    """
    _, kinds = R.REFERENCES[abbr]
    failures = []
    for index, (pred, obs, w) in enumerate(R.DATASETS[kinds[0]][:2]):
        weights = w if weighted else [1] * len(pred)
        for shift in shifts:
            p, o = _series_data(pred, obs, which, shift)
            reference = R.evaluate(abbr, p, o, weights)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                em = ErrorMetrics(p, o, point_weights=weights if weighted else None)
                value = MetricRegistry.get_metric(abbr).function(em, **ARGUMENTS.get(abbr, {}))
            texts = [str(m.message) for m in caught if issubclass(m.category, MetricWarning)]
            got = _comparable(abbr, value)
            parts = [None] * len(got) if reference is None else list(reference) if isinstance(reference, tuple) else [reference]
            for i, (g, ref) in enumerate(zip(got, parts)):
                label = (f"{which}[{index}]", shift, i)
                exact = None if ref is None else _storable(ref)
                if ref is not None and exact is None:
                    continue
                if exact is None:
                    if not (math.isnan(g) and len(texts) == 1):
                        failures.append((*label, g, ref, texts))
                elif (abbr, i) in EXEMPT_LOSSY or ((abbr, i) in EXEMPT_NAN and math.isnan(g)):
                    continue
                elif abbr in CANCELLATION:
                    if not abs(g - exact) <= 1e-10:
                        failures.append((*label, g, exact, texts))
                elif not math.isfinite(g) or not (abs(g - exact) <= 1e-9 * abs(exact) if exact else abs(g) <= 1e-12):
                    failures.append((*label, g, exact, texts))
    return failures


@pytest.mark.parametrize("which", ["pred", "obs", "split"])
@pytest.mark.parametrize("abbr", REFERENCED)
def test_one_series_tiny_gives_the_exact_value_or_a_warned_nan(abbr, which):
    assert _one_series_failures(abbr, which) == []


@pytest.mark.parametrize("which", ["pred", "obs"])
@pytest.mark.parametrize("abbr", ["R", "KGE", "NSEdecomposition"])
def test_one_series_tiny_with_weights_gives_the_exact_value_or_a_warned_nan(abbr, which):
    assert _one_series_failures(abbr, which, weighted=True) == []


@pytest.mark.parametrize("abbr", ["SpearmanR", "KendallTau", "dCor"])
@pytest.mark.parametrize("which", ["pred", "obs"])
@pytest.mark.parametrize("shift", ONE_SERIES_SHIFTS)
def test_rank_and_distance_correlations_do_not_change_when_one_series_is_scaled(abbr, which, shift):
    pred, obs, _ = R.DATASETS["positive"][1]
    base = MetricRegistry.get_metric(abbr).function(ErrorMetrics(np.array(pred, float), np.array(obs, float)))
    p = np.ldexp(np.array(pred, float), shift if which == "pred" else 0)
    o = np.ldexp(np.array(obs, float), shift if which == "obs" else 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = MetricRegistry.get_metric(abbr).function(ErrorMetrics(p, o))
    assert got == pytest.approx(base, rel=1e-12)


@pytest.mark.parametrize("shift", (-514, -520, -530, -540, -600, -1000))
@pytest.mark.parametrize("which", ["pred", "obs"])
def test_r_of_one_tiny_series_equals_r_at_scale_one(which, shift):
    rng = np.random.default_rng(7)
    o = rng.normal(5, 1, 50)
    p = o + rng.normal(0.3, 0.6, 50)
    base = ErrorMetrics(p, o).pearson_r() if hasattr(ErrorMetrics, "pearson_r") else float(np.corrcoef(p, o)[0, 1])
    scaled = (np.ldexp(p, shift), o) if which == "pred" else (p, np.ldexp(o, shift))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = MetricRegistry.get_metric("R").function(ErrorMetrics(*scaled))
    assert got == pytest.approx(base, rel=1e-12)


def test_weighted_r_of_one_tiny_series_is_a_number_not_a_warned_nan():
    pred, obs, w = R.DATASETS["positive"][1]
    for which in ("pred", "obs"):
        p = np.ldexp(np.array(pred, float), -600 if which == "pred" else 0)
        o = np.ldexp(np.array(obs, float), -600 if which == "obs" else 0)
        signed_square = float(R.evaluate("R", p, o, w))  # the reference of R is sign(r) * r^2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = MetricRegistry.get_metric("R").function(ErrorMetrics(p, o, point_weights=w))
        assert got == pytest.approx(math.copysign(math.sqrt(abs(signed_square)), signed_square), rel=1e-9)


@pytest.mark.parametrize("shift", (-530, -600, -1000))
@pytest.mark.parametrize("which", ["pred", "obs", "both"])
def test_peak_timing_uses_the_observation_spread_of_tiny_data(which, shift):
    # The default prominence is the standard deviation of the observations. Its squares underflow for tiny
    # observations, which gave 0, so 44 small wiggles counted as peaks instead of the 5 real ones.
    rng = np.random.default_rng(5)
    o = np.sin(np.arange(200) / 6.0) * 3 + rng.normal(0, 0.6, 200) + 5
    p = np.roll(o, 2) + rng.normal(0, 0.2, 200)
    peak_timing = MetricRegistry.get_metric("PeakTiming").function
    base = peak_timing(ErrorMetrics(p, o), window=3, distance=3)
    assert base[1] == 5
    got = peak_timing(ErrorMetrics(np.ldexp(p, shift if which != "obs" else 0), np.ldexp(o, shift if which != "pred" else 0)),
                      window=3, distance=3)
    assert got == base


@pytest.mark.parametrize("tiny", ["pred", "obs"])
def test_mspaef_r_keeps_its_digits_when_one_series_is_tiny(tiny):
    # MSPAEF takes r from its own np.corrcoef. With one series times 2^-530 its squares are subnormal, and r was
    # 0.86011 or 0.860033 where the value is 0.859811. The score itself is NaN with a warning there (see its docstring).
    rng = np.random.default_rng(7)
    obs = rng.normal(5, 1, 50)
    pred = obs + rng.normal(0.3, 0.6, 50)
    expected = np.corrcoef(pred, obs)[0, 1]
    if tiny == "pred":
        pred = np.ldexp(pred, -530)
    else:
        obs = np.ldexp(obs, -530)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ErrorMetrics(pred, obs).modified_spatial_efficiency()[1]
    assert r == pytest.approx(expected, rel=1e-13)
