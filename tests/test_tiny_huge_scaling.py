"""NSE, NSEdecomposition and KSdecomposition stay exact for tiny and huge values."""
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricWarning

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
