"""Time labels pair by what they are: instants with a time zone, times without one, never one against the other."""
import re
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from error_metrics import ErrorMetrics, rank
from error_metrics._pairs import _same_times, check_labels_aligned, label_view

WHO = "the predictions"
VALUES = np.arange(4.0)


def _check(obs, pred):
    check_labels_aligned(obs, pred, WHO)


def _differ(obs, pred, match="differ"):
    with pytest.raises(ValueError, match=match):
        _check(obs, pred)


def _refused(obs, pred):
    """The ValueError that names the input without a time zone, and nothing else."""
    with pytest.raises(ValueError, match="has no time zone") as info:
        _check(obs, pred)
    return str(info.value)


def _run_fix(message, **inputs):
    """Run the code that follows 'for example' in ``message`` on ``inputs`` and return the changed names."""
    code = re.search(r"for example (.*)\.$", message).group(1)
    namespace = {name: value.copy() for name, value in inputs.items()}  # the code assigns to .index or .columns
    exec(code, {"pd": pytest.importorskip("pandas")}, namespace)  # noqa: S102 (the code under test is the library's own suggestion)
    return namespace


# ---- numpy level: units, truncation, overflow ------------------------------------------------------
def test_same_times_across_units():
    for unit in ("s", "ms", "us", "ns"):
        x = np.array(["2024-01-01T00:00:01", "NaT"], dtype="M8[s]")
        assert _same_times(x, x.astype(f"M8[{unit}]"))
        assert _same_times(x.astype(f"M8[{unit}]"), x)
        d = np.array([1, 2], dtype="m8[s]")
        assert _same_times(d, d.astype(f"m8[{unit}]"))


def test_same_times_never_equal_by_truncation():
    fine = np.array(["2024-01-01T00:00:00.500"], dtype="M8[ms]")
    assert not _same_times(fine, fine.astype("M8[s]"))
    assert not _same_times(fine.astype("M8[s]"), fine)
    assert not _same_times(np.array([1500], dtype="m8[ms]"), np.array([1], dtype="m8[s]"))
    assert not _same_times(np.array([1], dtype="m8[s]"), np.array([1500], dtype="m8[ms]"))


def test_same_times_no_false_equality_from_overflow():
    coarse = np.array(["3000-01-01T00:00:00"], dtype="M8[s]")
    # The year 3000 does not fit in nanoseconds. This is the wrapped value that older NumPy gives; newer NumPy raises.
    wrapped = np.array([int(coarse.astype("i8")[0]) * 10**9 % 2**64], dtype="u8").astype("i8").view("M8[ns]")
    assert wrapped.astype("M8[s]") != coarse
    assert not _same_times(coarse, wrapped)
    assert not _same_times(wrapped, coarse)
    assert _same_times(coarse, coarse.copy())


def test_same_times_nat_and_shapes_and_kinds():
    a = np.array(["2024-01-01", "NaT", "2024-01-03"], dtype="M8[D]")
    assert _same_times(a, a.astype("M8[ns]"))
    assert not _same_times(a, np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="M8[D]"))
    assert not _same_times(a, np.array(["NaT", "2024-01-01", "2024-01-03"], dtype="M8[D]"))
    assert not _same_times(a, a[:2])
    assert not _same_times(np.array([1], dtype="M8[s]"), np.array([1], dtype="m8[s]"))
    assert _same_times(np.array(["NaT"], dtype="M8[s]"), np.array(["NaT"], dtype="M8[ns]"))
    assert _same_times(np.array([], dtype="M8[s]"), np.array([], dtype="M8[ns]"))


def test_same_times_units_without_a_common_cast():
    weeks = np.array(["2024-01-04", "2024-01-11"], dtype="M8[W]")
    months = np.array(["2024-01", "2024-02"], dtype="M8[M]")
    assert _same_times(weeks, weeks.astype("M8[D]"))
    assert not _same_times(weeks, months)


# ---- pandas -----------------------------------------------------------------------------------------
@pytest.fixture
def pd():
    return pytest.importorskip("pandas")


@pytest.fixture
def utc(pd):
    return pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")


def _unit(index, unit):
    if not hasattr(index, "as_unit"):
        pytest.skip("this pandas has only nanosecond times")
    return index.as_unit(unit)


def test_pandas_equal_instants_in_two_zones_are_equal(pd, utc):
    ny = utc.tz_convert("America/New_York")
    tokyo = utc.tz_convert("Asia/Tokyo")
    _check(pd.Series(VALUES, utc), pd.Series(VALUES, ny))
    _check(pd.Series(VALUES, ny), pd.Series(VALUES, tokyo))
    _check(pd.DataFrame({"a": VALUES}, utc), pd.DataFrame({"a": VALUES}, ny))
    _check(pd.DataFrame([VALUES], columns=utc), pd.DataFrame([VALUES], columns=ny))
    _differ(pd.Series(VALUES, utc), pd.Series(VALUES, ny[::-1]))
    _differ(pd.Series(VALUES, utc), pd.Series(VALUES, utc + pd.Timedelta("1h")))
    # The same clock times in another zone are other instants.
    same_clock = utc.tz_localize(None).tz_localize("America/New_York")
    _differ(pd.Series(VALUES, utc), pd.Series(VALUES, same_clock), match="indexes of the observations and the predictions differ")


@pytest.mark.parametrize("aware_is_obs", [True, False])
def test_pandas_one_zone_is_refused_even_when_the_clock_times_match(pd, utc, aware_is_obs):
    naive = utc.tz_localize(None)
    aware, plain = pd.Series(VALUES, utc), pd.Series(VALUES, naive)
    obs, pred = (aware, plain) if aware_is_obs else (plain, aware)
    message = _refused(obs, pred)
    name = "the predictions" if aware_is_obs else "the observations"
    assert message.startswith(f"the index of {name} has no time zone")
    assert "reindex" not in message and "tz_localize" in message
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])


def test_pandas_zone_refusal_for_columns_and_the_fix(pd, utc):
    obs = pd.DataFrame([VALUES], columns=utc)
    pred = pd.DataFrame([VALUES], columns=utc.tz_localize(None))
    message = _refused(obs, pred)
    assert message.startswith("the column index of the predictions has no time zone")
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])


def test_pandas_zone_refusal_wins_over_other_differences(pd, utc):
    _refused(pd.Series(VALUES, utc), pd.Series(VALUES[::-1], utc.tz_localize(None)[::-1]))
    _refused(pd.Series(VALUES, utc), pd.Series(VALUES[:3], utc.tz_localize(None)[:3]))


def test_pandas_naive_times_equal_in_any_stored_unit(pd, utc):
    naive = utc.tz_localize(None)
    base = pd.Series(VALUES, naive)
    for unit in ("s", "ms", "us", "ns"):
        _check(base, pd.Series(VALUES, _unit(naive, unit)))
        _check(pd.Series(VALUES, _unit(naive, unit)), base)
        _check(pd.Series(VALUES, _unit(utc, unit)), pd.Series(VALUES, utc))
    half = pd.DatetimeIndex(naive + pd.Timedelta("500ms"))
    _differ(base, pd.Series(VALUES, _unit(half, "ms")))
    _differ(pd.Series(VALUES, _unit(half, "ms")), pd.Series(VALUES, _unit(naive, "s")))
    _differ(pd.Series(VALUES, _unit(naive, "s")), pd.Series(VALUES, _unit(half, "ms")))


def test_pandas_timedelta_labels_equal_in_any_stored_unit(pd):
    td = pd.timedelta_range("0s", periods=4, freq="1s")
    for unit in ("s", "ms", "us", "ns"):
        _check(pd.Series(VALUES, td), pd.Series(VALUES, _unit(td, unit)))
    _differ(pd.Series(VALUES, _unit(td, "ms")), pd.Series(VALUES, _unit(td + pd.Timedelta("1ms"), "ms")))
    _differ(pd.Series(VALUES, _unit(td + pd.Timedelta("500ms"), "ms")), pd.Series(VALUES, _unit(td, "s")))


def test_pandas_time_zone_against_timedeltas_is_not_a_zone_error(pd, utc):
    td = pd.timedelta_range("0s", periods=4, freq="1h")
    for other in (utc, utc.tz_localize(None)):
        _differ(pd.Series(VALUES, td), pd.Series(VALUES, other), match="indexes of the observations and the predictions differ")
        _differ(pd.Series(VALUES, other), pd.Series(VALUES, td), match="indexes of the observations and the predictions differ")
    _check(pd.Series(VALUES, td), pd.Series(VALUES, td))


def test_pandas_nat_positions(pd, utc):
    def idx(aware, positions):
        values = list(utc)
        for p in positions:
            values[p] = pd.NaT
        out = pd.DatetimeIndex(values)
        return out if aware else out.tz_localize(None)
    for aware in (True, False):
        _check(pd.Series(VALUES, idx(aware, [1])), pd.Series(VALUES, idx(aware, [1])))
        _differ(pd.Series(VALUES, idx(aware, [1])), pd.Series(VALUES, idx(aware, [2])))
        _differ(pd.Series(VALUES, idx(aware, [1])), pd.Series(VALUES, idx(aware, [])))
        _differ(pd.Series(VALUES, idx(aware, [1])), pd.Series(VALUES, idx(aware, [1, 2])))
    ny_nat = idx(True, [1]).tz_convert("America/New_York")
    _check(pd.Series(VALUES, idx(True, [1])), pd.Series(VALUES, ny_nat))
    _check(pd.Series(VALUES, _unit(idx(False, [1]), "s")), pd.Series(VALUES, idx(False, [1])))
    _refused(pd.Series(VALUES, idx(True, [1])), pd.Series(VALUES, idx(False, [1])))


def test_pandas_all_nat_and_empty(pd):
    nat_naive = pd.DatetimeIndex([pd.NaT, pd.NaT])
    nat_aware = pd.DatetimeIndex([pd.NaT, pd.NaT], tz="UTC")
    two = np.zeros(2)
    _check(pd.Series(two, nat_naive), pd.Series(two, _unit(nat_naive, "s")))
    _check(pd.Series(two, nat_aware), pd.Series(two, nat_aware.tz_convert("Asia/Tokyo")))
    _refused(pd.Series(two, nat_aware), pd.Series(two, nat_naive))
    _refused(pd.Series(two, nat_naive), pd.Series(two, nat_aware))
    empty_naive, empty_aware = pd.DatetimeIndex([]), pd.DatetimeIndex([], tz="UTC")
    none = np.zeros(0)
    _check(pd.Series(none, empty_naive), pd.Series(none, _unit(empty_naive, "s")))
    _check(pd.Series(none, empty_aware), pd.Series(none, empty_aware.tz_convert("Asia/Tokyo")))
    _refused(pd.Series(none, empty_aware), pd.Series(none, empty_naive))
    _refused(pd.Series(none, empty_naive), pd.Series(none, empty_aware))


def test_pandas_daylight_saving_changeover(pd):
    utc = pd.date_range("2024-11-03 04:00", periods=5, freq="h", tz="UTC")  # 01:00 occurs twice in New York
    ny = utc.tz_convert("America/New_York")
    assert list(ny.hour) == [0, 1, 1, 2, 3]
    _check(pd.Series(np.arange(5.0), utc), pd.Series(np.arange(5.0), ny))
    _differ(pd.Series(np.arange(5.0), utc), pd.Series(np.arange(5.0), ny[::-1]))
    clock = ny.tz_localize(None)  # the repeated 01:00 is two equal labels
    _refused(pd.Series(np.arange(5.0), ny), pd.Series(np.arange(5.0), clock))
    _check(pd.Series(np.arange(5.0), clock), pd.Series(np.arange(5.0), _unit(clock, "s")))
    _differ(pd.Series(np.arange(5.0), clock), pd.Series(np.arange(5.0), utc.tz_localize(None)))
    spring = pd.date_range("2024-03-10 05:00", periods=4, freq="h", tz="UTC")  # 02:00 does not exist in New York
    _check(pd.Series(VALUES, spring), pd.Series(VALUES, spring.tz_convert("America/New_York")))
    _refused(pd.Series(VALUES, spring.tz_convert("America/New_York")), pd.Series(VALUES, spring.tz_localize(None)))


def test_pandas_multiindex_follows_the_rule_per_level(pd, utc):
    def mi(times, second=(1, 2, 3, 4)):
        return pd.MultiIndex.from_arrays([times, list(second)], names=["t", "k"])
    naive = utc.tz_localize(None)
    obs = pd.Series(VALUES, mi(utc))
    _check(obs, pd.Series(VALUES, mi(utc.tz_convert("Asia/Tokyo"))))
    _check(pd.Series(VALUES, mi(naive)), pd.Series(VALUES, mi(_unit(naive, "s"))))
    _differ(obs, pd.Series(VALUES, mi(utc, (1, 2, 3, 5))))
    _differ(obs, pd.Series(VALUES, mi(utc[::-1])))
    pred = pd.Series(VALUES, mi(naive))
    message = _refused(obs, pred)
    assert message.startswith("level 0 of the index of the predictions has no time zone")
    assert "set_levels" in message and "reindex" not in message
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])
    message = _refused(pred, obs)
    assert message.startswith("level 0 of the index of the observations has no time zone")
    fixed = _run_fix(message, obs=pred, pred=obs)
    _check(fixed["obs"], fixed["pred"])
    # Zone on the second level, and a MultiIndex with a zone on neither.
    swapped = pd.MultiIndex.from_arrays([[1, 2, 3, 4], utc])
    _check(pd.Series(VALUES, swapped), pd.Series(VALUES, pd.MultiIndex.from_arrays([[1, 2, 3, 4], utc.tz_convert("Asia/Tokyo")])))
    with pytest.raises(ValueError, match="level 1 of the index of the predictions has no time zone"):
        _check(pd.Series(VALUES, swapped), pd.Series(VALUES, pd.MultiIndex.from_arrays([[1, 2, 3, 4], naive])))
    plain = lambda second: pd.Series(VALUES, pd.MultiIndex.from_arrays([list("abcd"), second]))  # noqa: E731
    _check(plain([1, 2, 3, 4]), plain([1, 2, 3, 4]))
    _differ(plain([1, 2, 3, 4]), plain([1, 2, 3, 5]))
    _differ(plain([1, 2, 3, 4]), pd.Series(VALUES, pd.Index(list("abcd"))))


def test_equals_is_never_true_for_a_zone_against_none(pd, utc):
    naive = utc.tz_localize(None)
    assert not utc.equals(naive) and not naive.equals(utc)
    assert not utc.equals(utc.tz_convert("Asia/Tokyo"))  # equal instants in two zones go through the time rule
    assert not pd.DatetimeIndex([], tz="UTC").equals(pd.DatetimeIndex([]))
    mi_aware = pd.MultiIndex.from_arrays([utc, [1, 2, 3, 4]])
    mi_naive = pd.MultiIndex.from_arrays([naive, [1, 2, 3, 4]])
    assert not mi_aware.equals(mi_naive) and not mi_naive.equals(mi_aware)


def test_pandas_other_labels_keep_their_comparison(pd):
    for labels in (list("abcd"), [1, 2, 3, 4], [1.5, 2.5, np.nan, 4.5], pd.period_range("2024-01", periods=4, freq="M"),
                   pd.CategoricalIndex(list("abab")), ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]):
        _check(pd.Series(VALUES, labels), pd.Series(VALUES, labels))
        _differ(pd.Series(VALUES, labels), pd.Series(VALUES, list(labels)[::-1]))
    _check(pd.Series(VALUES, [1, 2, 3, 4]), pd.Series(VALUES, [1.0, 2.0, 3.0, 4.0]))
    # Strings are never parsed as dates.
    _differ(pd.Series(VALUES, ["2024-01-01"] * 4), pd.Series(VALUES, pd.DatetimeIndex(["2024-01-01"] * 4)))
    _differ(pd.Series(VALUES, ["2024-01-01"] * 4), pd.Series(VALUES, ["2024-01-01T00:00:00"] * 4))
    _differ(pd.Series(VALUES, ["2024-01-01T00:00:00+00:00"] * 4), pd.Series(VALUES, ["2024-01-01T00:00:00"] * 4))
    _differ(pd.Series(VALUES, ["2024-01-01T00:00:00+00:00"] * 4), pd.Series(VALUES, pd.DatetimeIndex(["2024-01-01"] * 4, tz="UTC")))


def test_pandas_object_index_of_datetimes(pd, utc):
    plus1 = timezone(timedelta(hours=1))
    aware = pd.Index([datetime(2024, 1, 1, h, tzinfo=timezone.utc) for h in range(4)], dtype=object)
    shifted = pd.Index([datetime(2024, 1, 1, h + 1, tzinfo=plus1) for h in range(4)], dtype=object)
    naive = pd.Index([datetime(2024, 1, 1, h) for h in range(4)], dtype=object)
    _check(pd.Series(VALUES, aware), pd.Series(VALUES, shifted))
    _check(pd.Series(VALUES, aware), pd.Series(VALUES, utc))  # an object index of aware datetimes against a DatetimeIndex
    _check(pd.Series(VALUES, naive), pd.Series(VALUES, utc.tz_localize(None)))
    _refused(pd.Series(VALUES, aware), pd.Series(VALUES, utc.tz_localize(None)))
    _refused(pd.Series(VALUES, naive), pd.Series(VALUES, utc))
    # An object index has no tz_localize, so the suggested code goes through DatetimeIndex.
    for obs, pred in ((pd.Series(VALUES, aware), pd.Series(VALUES, naive)), (pd.Series(VALUES, naive), pd.Series(VALUES, aware))):
        fixed = _run_fix(_refused(obs, pred), obs=obs, pred=pred)
        _check(fixed["obs"], fixed["pred"])
    mixed = pd.Index([datetime(2024, 1, 1, 0, tzinfo=timezone.utc)] + list(naive[1:]), dtype=object)
    _check(pd.Series(VALUES, mixed), pd.Series(VALUES, mixed.copy()))
    _differ(pd.Series(VALUES, mixed), pd.Series(VALUES, aware))
    _differ(pd.Series(VALUES, mixed), pd.Series(VALUES, naive))


def test_pandas_zone_errors_through_the_public_functions(pd, utc):
    obs = pd.Series(np.arange(1.0, 5.0), utc)
    pred = pd.Series(np.arange(1.5, 5.5), utc.tz_localize(None))
    with pytest.raises(ValueError, match="the index of the predictions has no time zone"):
        ErrorMetrics(predictions=pred, observations=obs)
    with pytest.raises(ValueError, match="the index of candidate 'x' has no time zone"):
        rank(candidates={"x": pred, "y": obs + 1}, observations=obs, metrics=["MAE", "RMSE"])
    ny = pd.Series(np.arange(1.5, 5.5), utc.tz_convert("America/New_York"))
    assert ErrorMetrics(predictions=ny, observations=obs).get_metrics(["MAE"])["MAE"] == 0.5


# ---- duck-typed labels without xarray's .indexes -------------------------------------------------------
class _FakeDataArray:
    """The attributes the check reads from a DataArray: dims and coords. No ``indexes``."""

    def __init__(self, labels):
        self.dims = ("time",)
        self.coords = {"time": np.asarray(labels)}
        self.shape = (len(labels),)

    def __array__(self, dtype=None, copy=None):
        return np.zeros(self.shape) if dtype is None else np.zeros(self.shape, dtype)


def _objects(hours, tz=timezone.utc):
    return np.array([datetime(2024, 1, 1, h, tzinfo=tz) for h in hours], dtype=object)


def _naive64(hours, unit="ns"):
    return np.array([f"2024-01-01T{h:02d}" for h in hours], dtype=f"M8[{unit}]")


def test_fake_object_arrays_of_aware_datetimes():
    plus1 = timezone(timedelta(hours=1))
    aware, other_zone = _FakeDataArray(_objects(range(4))), _FakeDataArray(
        np.array([datetime(2024, 1, 1, h + 1, tzinfo=plus1) for h in range(4)], dtype=object))
    _check(aware, other_zone)
    _check(aware, _FakeDataArray(_objects(range(4))))
    _differ(aware, _FakeDataArray(_objects(range(1, 5))), match="coordinate 'time' differs")
    _differ(aware, _FakeDataArray(_objects(range(4))[::-1]), match="coordinate 'time' differs")
    # What old xarray hands over for a zone: an object array. Against times without a zone it is refused.
    message = _refused(aware, _FakeDataArray(_naive64(range(4))))
    assert message.startswith("the coordinate 'time' of the predictions has no time zone")
    assert "assign_coords" in message and "reindex" not in message
    _refused(_FakeDataArray(_naive64(range(4))), aware)
    _refused(aware, _FakeDataArray(np.array([datetime(2024, 1, 1, h) for h in range(4)], dtype=object)))


def test_fake_naive_times_in_any_unit_and_object_form():
    base = _FakeDataArray(_naive64(range(4)))
    for unit in ("s", "ms", "us", "ns"):
        _check(base, _FakeDataArray(_naive64(range(4), unit)))
    _check(base, _FakeDataArray(np.array([datetime(2024, 1, 1, h) for h in range(4)], dtype=object)))
    _differ(base, _FakeDataArray(_naive64(range(1, 5), "s")), match="coordinate 'time' differs")
    half = np.array(["2024-01-01T00:00:00.500"] * 4, dtype="M8[ms]")
    _differ(_FakeDataArray(half), _FakeDataArray(np.array(["2024-01-01T00:00:00"] * 4, dtype="M8[s]")), match="differs")


def test_fake_nat_positions_all_nat_and_empty():
    with_nat = np.array(["2024-01-01T00", "NaT", "2024-01-01T02", "NaT"], dtype="M8[s]")
    _check(_FakeDataArray(with_nat), _FakeDataArray(with_nat.astype("M8[ns]")))
    _differ(_FakeDataArray(with_nat), _FakeDataArray(with_nat[[0, 2, 1, 3]]), match="differs")
    all_nat = np.array(["NaT", "NaT"], dtype="M8[s]")
    _check(_FakeDataArray(all_nat), _FakeDataArray(all_nat.astype("M8[ms]")))
    _check(_FakeDataArray(np.array([], dtype="M8[s]")), _FakeDataArray(np.array([], dtype="M8[ns]")))


def test_fake_object_arrays_with_nat_values():
    pd = pytest.importorskip("pandas")
    utc_ts = [pd.Timestamp("2024-01-01 00:00", tz="UTC"), pd.NaT, pd.Timestamp("2024-01-01 02:00", tz="UTC")]
    ny_ts = [t.tz_convert("America/New_York") if t is not pd.NaT else pd.NaT for t in utc_ts]
    naive_ts = [pd.Timestamp("2024-01-01 00:00"), pd.NaT, pd.Timestamp("2024-01-01 02:00")]
    obj = lambda values: _FakeDataArray(np.array(values, dtype=object))  # noqa: E731
    _check(obj(utc_ts), obj(ny_ts))
    _differ(obj(utc_ts), obj([utc_ts[0], utc_ts[2], pd.NaT]), match="differs")
    _check(obj(naive_ts), obj(naive_ts))
    _check(obj(naive_ts), _FakeDataArray(pd.DatetimeIndex(naive_ts).to_numpy()))
    _refused(obj(utc_ts), obj(naive_ts))
    _refused(obj(naive_ts), obj(utc_ts))


def test_fake_mixed_aware_and_naive_objects_are_never_paired():
    mixed = np.array([datetime(2024, 1, 1, 0, tzinfo=timezone.utc), datetime(2024, 1, 1, 1)], dtype=object)
    aware = _objects(range(2))
    naive = np.array([datetime(2024, 1, 1, h) for h in range(2)], dtype=object)
    _check(_FakeDataArray(mixed), _FakeDataArray(mixed.copy()))
    _differ(_FakeDataArray(mixed), _FakeDataArray(aware), match="differs")
    _differ(_FakeDataArray(mixed), _FakeDataArray(naive), match="differs")
    _differ(_FakeDataArray(aware), _FakeDataArray(mixed), match="differs")


def test_fake_mixed_pandas_timestamps_are_never_paired_with_numpy_times():
    pd = pytest.importorskip("pandas")
    clock = pd.date_range("2024-01-01", periods=2, freq="h")
    mixed = np.array([clock[0].tz_localize("UTC"), clock[1]], dtype=object)
    _differ(_FakeDataArray(mixed), _FakeDataArray(clock.to_numpy()), match="differs")
    _differ(_FakeDataArray(clock.to_numpy()), _FakeDataArray(mixed), match="differs")
    _differ(_FakeDataArray(mixed), _FakeDataArray(clock.tz_localize("UTC").to_numpy()), match="differs")
    _check(_FakeDataArray(mixed), _FakeDataArray(mixed.copy()))


def test_fake_other_labels_keep_their_comparison():
    for labels in (["a", "b", "c"], [1, 2, 3], [1.5, np.nan, 3.5], ["2024-01-01", "2024-01-02", "2024-01-03"],
                   np.array([("a", 1), ("b", 2), ("c", 3)], dtype=object)):
        _check(_FakeDataArray(labels), _FakeDataArray(list(labels)))
        _differ(_FakeDataArray(labels), _FakeDataArray(list(labels)[::-1]), match="differs")
    _check(_FakeDataArray([1, 2, 3]), _FakeDataArray([1.0, 2.0, 3.0]))
    _differ(_FakeDataArray(["2024-01-01"]), _FakeDataArray(np.array(["2024-01-01"], dtype="M8[D]")), match="differs")
    _differ(_FakeDataArray(["2024-01-01T00:00:00+00:00"] * 2), _FakeDataArray(_objects(range(2))), match="differs")


def test_fake_cftime_labels_keep_their_comparison():
    cftime = pytest.importorskip("cftime")
    days = np.array([cftime.DatetimeNoLeap(2024, 1, d) for d in (1, 2, 3)], dtype=object)
    _check(_FakeDataArray(days), _FakeDataArray(days.copy()))
    _differ(_FakeDataArray(days), _FakeDataArray(days[::-1]), match="differs")


# ---- xarray -----------------------------------------------------------------------------------------
@pytest.fixture
def xr():
    return pytest.importorskip("xarray")


def _da(xr, times, name="time", values=None):
    values = VALUES[: len(times)] if values is None else values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old xarray warns when it casts [s] or [ms] times to [ns]
        return xr.DataArray(values, coords={name: times}, dims=name)


def test_xarray_keeps_the_time_zone_in_its_index(xr, utc):
    # Detection relies on this. Where a DataArray lost the zone, a zone could not be told from none.
    index = _da(xr, utc).indexes["time"]
    assert index.tz is not None and str(index.tz) == "UTC"
    assert _da(xr, utc.tz_localize(None)).indexes["time"].tz is None


def test_xarray_equal_instants_in_two_zones_are_equal(xr, utc):
    _check(_da(xr, utc), _da(xr, utc.tz_convert("America/New_York")))
    _check(_da(xr, utc.tz_convert("Asia/Tokyo")), _da(xr, utc.tz_convert("America/New_York")))
    _differ(_da(xr, utc), _da(xr, utc.tz_convert("America/New_York")[::-1]), match="coordinate 'time' differs")
    same_clock = utc.tz_localize(None).tz_localize("America/New_York")
    _differ(_da(xr, utc), _da(xr, same_clock), match="coordinate 'time' differs")
    two_d = xr.DataArray(np.zeros((4, 2)), coords={"time": utc, "x": [10, 20]}, dims=("time", "x"))
    _check(two_d, two_d.assign_coords(time=utc.tz_convert("Asia/Tokyo")))


@pytest.mark.parametrize("aware_is_obs", [True, False])
def test_xarray_one_zone_is_refused_even_when_the_clock_times_match(xr, utc, aware_is_obs):
    aware, plain = _da(xr, utc), _da(xr, utc.tz_localize(None))
    obs, pred = (aware, plain) if aware_is_obs else (plain, aware)
    message = _refused(obs, pred)
    name = "the predictions" if aware_is_obs else "the observations"
    assert message.startswith(f"the coordinate 'time' of {name} has no time zone")
    assert "assign_coords" in message and "reindex" not in message
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])
    # The fixed input now has the zone of the other one and the values are untouched.
    np.testing.assert_array_equal(fixed["pred"].values, pred.values)


def test_xarray_zone_refusal_names_the_dimension(xr, utc):
    obs = xr.DataArray(np.zeros((4, 2)), coords={"when": utc, "x": [1, 2]}, dims=("when", "x"))
    pred = obs.assign_coords(when=utc.tz_localize(None))
    message = _refused(obs, pred)
    assert message.startswith("the coordinate 'when' of the predictions has no time zone")
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])


def test_xarray_dimension_name_that_is_not_an_identifier(xr, utc):
    obs, pred = _da(xr, utc, name="my time"), _da(xr, utc.tz_localize(None), name="my time")
    message = _refused(obs, pred)
    assert message.startswith("the coordinate 'my time' of the predictions has no time zone")
    fixed = _run_fix(message, obs=obs, pred=pred)
    _check(fixed["obs"], fixed["pred"])


def test_xarray_cftime_coordinates_keep_their_comparison(xr):
    pytest.importorskip("cftime")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # newer xarray deprecates cftime_range
        days = xr.cftime_range("2024-01-01", periods=4, calendar="noleap")
    _check(_da(xr, days), _da(xr, days))
    _differ(_da(xr, days), _da(xr, days[::-1]), match="coordinate 'time' differs")
    _differ(_da(xr, days), _da(xr, days.shift(1, "D")), match="coordinate 'time' differs")
    _differ(_da(xr, days), _da(xr, np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="M8[ns]")),
            match="coordinate 'time' differs")


def test_xarray_naive_times_equal_in_any_stored_unit(xr, utc):
    naive = utc.tz_localize(None)
    for unit in ("s", "ms", "us", "ns"):
        _check(_da(xr, naive), _da(xr, _unit(naive, unit)))
        _check(_da(xr, _unit(utc, unit)), _da(xr, utc))
    pd = pytest.importorskip("pandas")
    half = pd.DatetimeIndex(naive + pd.Timedelta("500ms"))
    _differ(_da(xr, _unit(half, "ms")), _da(xr, _unit(naive, "s")), match="coordinate 'time' differs")


def test_xarray_nat_all_nat_and_empty(xr, utc):
    pd = pytest.importorskip("pandas")
    def idx(aware, positions):
        values = list(utc)
        for p in positions:
            values[p] = pd.NaT
        out = pd.DatetimeIndex(values)
        return out if aware else out.tz_localize(None)
    for aware in (True, False):
        _check(_da(xr, idx(aware, [1])), _da(xr, idx(aware, [1])))
        _differ(_da(xr, idx(aware, [1])), _da(xr, idx(aware, [2])), match="coordinate 'time' differs")
    _refused(_da(xr, idx(True, [1])), _da(xr, idx(False, [1])))
    nat_aware, nat_naive = pd.DatetimeIndex([pd.NaT, pd.NaT], tz="UTC"), pd.DatetimeIndex([pd.NaT, pd.NaT])
    two = np.zeros(2)
    _check(_da(xr, nat_naive, values=two), _da(xr, nat_naive, values=two))
    _refused(_da(xr, nat_aware, values=two), _da(xr, nat_naive, values=two))
    _refused(_da(xr, nat_naive, values=two), _da(xr, nat_aware, values=two))
    none = np.zeros(0)
    empty_naive, empty_aware = pd.DatetimeIndex([]), pd.DatetimeIndex([], tz="UTC")
    _check(_da(xr, empty_naive, values=none), _da(xr, empty_naive, values=none))
    _check(_da(xr, empty_aware, values=none), _da(xr, empty_aware, values=none))
    _refused(_da(xr, empty_aware, values=none), _da(xr, empty_naive, values=none))
    _refused(_da(xr, empty_naive, values=none), _da(xr, empty_aware, values=none))


def test_xarray_daylight_saving_changeover(xr):
    pd = pytest.importorskip("pandas")
    utc = pd.date_range("2024-11-03 04:00", periods=5, freq="h", tz="UTC")
    ny = utc.tz_convert("America/New_York")
    values = np.arange(5.0)
    _check(_da(xr, utc, values=values), _da(xr, ny, values=values))
    _refused(_da(xr, ny, values=values), _da(xr, ny.tz_localize(None), values=values))
    _differ(_da(xr, ny.tz_localize(None), values=values), _da(xr, utc.tz_localize(None)[::-1], values=values),
            match="coordinate 'time' differs")


def test_xarray_object_coordinate_of_aware_datetimes(xr, utc):
    plus1 = timezone(timedelta(hours=1))
    aware = _da(xr, np.array([datetime(2024, 1, 1, h, tzinfo=timezone.utc) for h in range(4)], dtype=object))
    shifted = _da(xr, np.array([datetime(2024, 1, 1, h + 1, tzinfo=plus1) for h in range(4)], dtype=object))
    _check(aware, shifted)
    _check(aware, _da(xr, utc))
    _refused(aware, _da(xr, utc.tz_localize(None)))
    _refused(_da(xr, utc.tz_localize(None)), aware)


def _multi(xr, times, second=(1, 2, 3, 4)):
    pd = pytest.importorskip("pandas")
    mi = pd.MultiIndex.from_arrays([times, list(second)], names=["t", "k"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(xr, "Coordinates") and hasattr(xr.Coordinates, "from_pandas_multiindex"):
            return xr.DataArray(VALUES, coords=xr.Coordinates.from_pandas_multiindex(mi, "s"), dims="s")
        return xr.DataArray(VALUES, coords={"s": mi}, dims="s")


def test_xarray_multiindex_follows_the_rule_per_level(xr, utc):
    naive = utc.tz_localize(None)
    obs = _multi(xr, utc)
    _check(obs, _multi(xr, utc.tz_convert("Asia/Tokyo")))
    _check(_multi(xr, naive), _multi(xr, _unit(naive, "s")))
    _differ(obs, _multi(xr, utc, (1, 2, 3, 5)), match="coordinate 's' differs")
    message = _refused(obs, _multi(xr, naive))
    assert message.startswith("level 0 of the coordinate 's' of the predictions has no time zone")
    assert "reindex" not in message and "before you build the DataArray" in message
    _refused(_multi(xr, naive), obs)


def test_xarray_equals_is_never_true_for_a_zone_against_none(xr, utc):
    aware, plain = _da(xr, utc), _da(xr, utc.tz_localize(None))
    assert not aware.indexes["time"].equals(plain.indexes["time"])
    assert not plain.indexes["time"].equals(aware.indexes["time"])
    assert not aware["time"].equals(plain["time"]) and not plain["time"].equals(aware["time"])
    assert not _multi(xr, utc).indexes["s"].equals(_multi(xr, utc.tz_localize(None)).indexes["s"])


def test_xarray_other_labels_keep_their_comparison(xr):
    for labels in (list("abcd"), [1, 2, 3, 4], [1.5, 2.5, np.nan, 4.5], ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]):
        _check(_da(xr, labels), _da(xr, list(labels)))
        _differ(_da(xr, labels), _da(xr, list(labels)[::-1]), match="coordinate 'time' differs")
    _differ(_da(xr, ["2024-01-01"] * 2, values=np.zeros(2)), _da(xr, np.array(["2024-01-01"] * 2, dtype="M8[D]"), values=np.zeros(2)),
            match="coordinate 'time' differs")


def test_xarray_zone_errors_through_the_public_functions(xr, utc):
    obs = _da(xr, utc, values=np.arange(1.0, 5.0))
    pred = _da(xr, utc.tz_localize(None), values=np.arange(1.5, 5.5))
    with pytest.raises(ValueError, match="the coordinate 'time' of the predictions has no time zone"):
        ErrorMetrics(predictions=pred, observations=obs)
    with pytest.raises(ValueError, match="the coordinate 'time' of candidate 'x' has no time zone"):
        rank(candidates={"x": pred, "y": obs + 1}, observations=obs, metrics=["MAE", "RMSE"])
    ny = _da(xr, utc.tz_convert("America/New_York"), values=np.arange(1.5, 5.5))
    assert ErrorMetrics(predictions=ny, observations=obs).get_metrics(["MAE"])["MAE"] == 0.5


# ---- label_view: the stand-in gives the same result and message as the object itself ----------------------
def _outcome(obs, other):
    try:
        check_labels_aligned(obs, other, WHO)
    except ValueError as err:
        return str(err)
    return None


def test_label_view_gives_the_same_result_and_message_as_a_fake_dataarray():
    pd = pytest.importorskip("pandas")
    clock = pd.date_range("2024-01-01", periods=4, freq="h")
    pairs = [
        (_FakeDataArray(_naive64(range(4))), _FakeDataArray(_naive64(range(4), "s"))),                 # match
        (_FakeDataArray(_naive64(range(4))), _FakeDataArray(_naive64(range(1, 5)))),                    # differ
        (_FakeDataArray(_objects(range(4))), _FakeDataArray(_naive64(range(4)))),                       # aware vs naive
        (_FakeDataArray(_naive64(range(4))), _FakeDataArray(_objects(range(4)))),                       # naive vs aware
        (_FakeDataArray(clock.to_numpy()), _FakeDataArray(clock.tz_localize("UTC").to_numpy())),
    ]
    for obs, other in pairs:
        view = label_view(obs)
        assert type(view) is not type(obs) and not hasattr(view, "shape")
        assert _outcome(view, other) == _outcome(obs, other)
    assert _outcome(label_view(pairs[0][0]), pairs[0][1]) is None
    assert "differs" in _outcome(label_view(pairs[1][0]), pairs[1][1])
    assert "has no time zone" in _outcome(label_view(pairs[3][0]), pairs[3][1])

    class WithIndexes(_FakeDataArray):  # xarray also offers .indexes, the pandas index that keeps the time zone
        def __init__(self, index):
            super().__init__(index.to_numpy())
            self.indexes = {"time": index}

    utc, naive = clock.tz_localize("UTC"), clock
    for obs, other in [(WithIndexes(utc), WithIndexes(utc.tz_convert("Asia/Tokyo"))), (WithIndexes(utc), WithIndexes(naive)),
                       (WithIndexes(naive), WithIndexes(utc)), (WithIndexes(naive), WithIndexes(naive[::-1]))]:
        assert _outcome(label_view(obs), other) == _outcome(obs, other)
    assert _outcome(label_view(WithIndexes(utc)), WithIndexes(naive)) is not None


def test_label_view_gives_the_same_result_and_message_as_pandas():
    pd = pytest.importorskip("pandas")
    clock = pd.date_range("2024-01-01", periods=4, freq="h")
    series = lambda ix: pd.Series(VALUES, index=ix)  # noqa: E731
    frame = lambda ix, cols: pd.DataFrame(np.zeros((4, 2)), index=ix, columns=cols)  # noqa: E731
    cases = [(series(clock), series(clock)), (series(clock), series(clock[::-1])),
             (series(clock.tz_localize("UTC")), series(clock)), (series(clock), series(clock.tz_localize("UTC"))),
             (frame(clock, ["a", "b"]), frame(clock, ["a", "b"])), (frame(clock, ["a", "b"]), frame(clock, ["b", "a"])),
             (frame(clock, ["a", "b"]), frame(clock, pd.DatetimeIndex(["2024-01-01", "2024-01-02"]))),
             (frame(clock, pd.DatetimeIndex(["2024-01-01", "2024-01-02"], tz="UTC")),
              frame(clock, pd.DatetimeIndex(["2024-01-01", "2024-01-02"])))]
    for obs, other in cases:
        assert _outcome(label_view(obs), other) == _outcome(obs, other)
    assert _outcome(label_view(cases[3][0]), cases[3][1]).startswith("the index of the observations has no time zone")
    assert "column index" in _outcome(label_view(cases[7][0]), cases[7][1])
    assert not hasattr(label_view(series(clock)), "columns")  # a Series has no columns, so the stand-in has none
    assert label_view(cases[4][0]).columns.equals(cases[4][0].columns)
    assert label_view(np.zeros(3)) is None and label_view([1, 2]) is None and label_view(range(3)) is None


def test_label_view_of_a_real_dataarray_when_xarray_is_installed():
    xr = pytest.importorskip("xarray")
    pd = pytest.importorskip("pandas")
    clock = pd.date_range("2024-01-01", periods=4, freq="h")
    make = lambda ix: xr.DataArray(VALUES, coords={"time": ix}, dims="time")  # noqa: E731
    for obs, other in [(make(clock), make(clock)), (make(clock), make(clock[::-1])),
                       (make(clock.tz_localize("UTC")), make(clock)), (make(clock), make(clock.tz_localize("UTC")))]:
        assert _outcome(label_view(obs), other) == _outcome(obs, other)
