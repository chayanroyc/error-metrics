"""Bootstrap intervals from ``ErrorMetrics.get_metrics(ci=...)``."""

import copy
import math
import pickle
import warnings

import numpy as np
import pytest
from scipy.stats import bootstrap

from error_metrics import ErrorMetrics, MetricResult, MetricWarning, grouped_metrics, rank_table
from error_metrics._resample import _make_sampler, _resampling_rng


def _pair(n, seed):
    """(predictions, observations) with iid normal errors of unit spread."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=n)
    return obs + rng.normal(size=n), obs


def _ar1(n, phi, rng):
    e = np.empty(n)
    e[0] = rng.normal() / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal()
    return e


def _width(iv):
    return iv.high - iv.low


def test_ci_none_leaves_output_unchanged():
    pred, obs = _pair(120, 1)
    plain = ErrorMetrics(pred, obs).get_metrics(["RMSE", "KGE", "PeakTiming"], round_factor=3)
    explicit_none = ErrorMetrics(pred, obs).get_metrics(["RMSE", "KGE", "PeakTiming"], round_factor=3, ci=None)
    assert dict(explicit_none) == dict(plain)
    assert repr(explicit_none) == repr(plain)
    assert explicit_none.intervals == {} and explicit_none.interval_notes == ()
    assert "interval" not in repr(plain)


@pytest.mark.parametrize("kwargs, text", [
    (dict(n_boot=1000), "n_boot needs ci"),
    (dict(n_boot=500), "n_boot needs ci"),
    (dict(blocks=None), "blocks needs ci"),
    (dict(blocks=5), "blocks needs ci"),
    (dict(seed=0), "seed needs ci"),
    (dict(method="percentile"), "method needs ci"),
    (dict(seed=0, method="bca"), "seed and method need ci"),
])
def test_interval_options_without_ci_raise(kwargs, text):
    pred, obs = _pair(120, 1)
    with pytest.raises(ValueError, match=text):
        ErrorMetrics(pred, obs).get_metrics(["MAE"], **kwargs)


def test_same_seed_reproduces_and_other_seed_differs():
    pred, obs = _pair(80, 2)
    kw = dict(ci=0.9, n_boot=200)
    first = ErrorMetrics(pred, obs).get_metrics(["MAE", "KGE"], seed=4, **kw)
    again = ErrorMetrics(pred, obs).get_metrics(["MAE", "KGE"], seed=4, **kw)
    other = ErrorMetrics(pred, obs).get_metrics(["MAE", "KGE"], seed=5, **kw)
    assert first.intervals == again.intervals
    assert first.intervals != other.intervals


def test_mae_percentile_interval_covers_the_true_value_about_95_percent():
    true_mae = math.sqrt(2 / math.pi)  # E|e| for a standard normal error
    hits = 0
    for e in range(200):
        rng = np.random.default_rng(1000 + e)
        obs = rng.normal(size=100)
        pred = obs + rng.normal(size=100)
        iv = ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.95, n_boot=500, seed=e).intervals["MAE"]
        hits += iv.low <= true_mae <= iv.high
    assert 0.88 <= hits / 200 <= 0.99


def test_blocks_and_groups_widen_the_interval_on_autocorrelated_errors():
    rng = np.random.default_rng(2)
    obs = rng.normal(size=400)
    pred = obs + _ar1(400, 0.9, rng)
    kw = dict(ci=0.95, n_boot=1000, seed=1)
    iid = ErrorMetrics(pred, obs).get_metrics(["MAE"], **kw).intervals["MAE"]
    blocks = ErrorMetrics(pred, obs).get_metrics(["MAE"], blocks=24, **kw).intervals["MAE"]
    groups = ErrorMetrics(pred, obs).get_metrics(["MAE"], blocks=np.repeat(np.arange(4), 100), **kw)
    assert _width(blocks) > 1.5 * _width(iid)
    assert _width(groups.intervals["MAE"]) > 1.5 * _width(iid)
    assert groups.intervals["MAE"].low < groups.intervals["MAE"].high


def test_few_blocks_add_a_note():
    pred, obs = _pair(400, 3)
    res = ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.9, n_boot=50, seed=0, blocks=100)
    assert any("Only 4 blocks of 100 points" in note for note in res.interval_notes)


def test_bca_with_blocks_raises():
    pred, obs = _pair(100, 4)
    with pytest.raises(ValueError, match="blocks=None"):
        ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.9, method="bca", blocks=5)


def test_bca_with_ties_at_the_estimate_matches_the_percentile_interval():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=60)
    pred = obs.copy()
    pred[:10] += 1  # the median absolute error is 0, and every resample has the same median
    bca = ErrorMetrics(pred, obs).get_metrics(["MedAE"], ci=0.9, n_boot=500, seed=1, method="bca")
    pct = ErrorMetrics(pred, obs).get_metrics(["MedAE"], ci=0.9, n_boot=500, seed=1)
    assert (bca.intervals["MedAE"].low, bca.intervals["MedAE"].high) == (0.0, 0.0)
    assert bca.intervals["MedAE"] == pct.intervals["MedAE"]


@pytest.mark.parametrize("name, stat, data_of", [
    ("MAE", np.mean, lambda pred, obs: np.abs(pred - obs)),
    ("RMSE", lambda x, axis=-1: np.sqrt(np.mean(x ** 2, axis=axis)), lambda pred, obs: pred - obs),
])
def test_bca_agrees_with_scipy_on_mae_and_rmse(name, stat, data_of):
    rng = np.random.default_rng(3)
    obs = rng.normal(size=200)
    pred = obs + rng.exponential(size=200) - 1.0
    data = data_of(pred, obs)
    ours = ErrorMetrics(pred, obs).get_metrics([name], ci=0.95, n_boot=9999, seed=0, method="bca").intervals[name]
    ref = bootstrap((data,), stat, method="BCa", confidence_level=0.95, n_resamples=9999,
                    random_state=0).confidence_interval
    assert abs(ours.low - ref.low) < 0.02
    assert abs(ours.high - ref.high) < 0.02


def test_bca_agrees_with_scipy_on_a_skewed_mean_and_differs_from_percentile():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=200)
    diff = rng.exponential(size=200) - 1.0  # skewed errors, so the acceleration matters
    pred = obs + diff
    ours = ErrorMetrics(pred, obs).get_metrics(["MB"], ci=0.95, n_boot=9999, seed=0, method="bca").intervals["MB"]
    pct = ErrorMetrics(pred, obs).get_metrics(["MB"], ci=0.95, n_boot=9999, seed=0).intervals["MB"]
    ref = bootstrap((diff,), np.mean, method="BCa", confidence_level=0.95, n_resamples=9999,
                    random_state=0).confidence_interval
    assert abs(ours.low - ref.low) < 0.02
    assert abs(ours.high - ref.high) < 0.02
    assert max(abs(ours.low - pct.low), abs(ours.high - pct.high)) > 0.01


def test_tuple_metric_gives_one_interval_per_component_and_skips_counts():
    pred, obs = _pair(150, 5)
    res = ErrorMetrics(pred, obs).get_metrics(["KGE"], ci=0.9, n_boot=100, seed=0)
    assert set(res.intervals) == {"KGE[0]", "KGE[1]", "KGE[2]", "KGE[3]"}
    peak = ErrorMetrics(pred, obs).get_metrics(["PeakTiming"], ci=0.9, n_boot=100, seed=0, blocks=10)
    assert "PeakTiming[0]" in peak.intervals
    assert "PeakTiming[1]" not in peak.intervals  # the count of peaks used


def test_rank_table_accepts_a_result_from_a_ci_call_unchanged():
    pred_a, obs = _pair(150, 6)
    pred_b = obs + np.random.default_rng(7).normal(size=150) * 0.4
    names = ["RMSE", "KGE[2]"]
    plain = {k: ErrorMetrics(p, obs).get_metrics(["RMSE", "KGE"]) for k, p in (("a", pred_a), ("b", pred_b))}
    with_ci = {k: ErrorMetrics(p, obs).get_metrics(["RMSE", "KGE"], ci=0.9, n_boot=50, seed=0)
               for k, p in (("a", pred_a), ("b", pred_b))}
    assert dict(with_ci["a"]) == dict(plain["a"])
    assert rank_table(with_ci, metrics=names).order == rank_table(plain, metrics=names).order
    assert rank_table(with_ci, metrics=names).scores == rank_table(plain, metrics=names).scores


def test_undefined_resamples_are_counted_and_warned():
    obs = np.array([5.0] * 10 + [6.0])  # about a third of the single-pair resamples are constant
    pred = obs + np.arange(11) * 0.1
    with pytest.warns(MetricWarning, match="More than 10%"):
        res = ErrorMetrics(pred, obs).get_metrics(["KGE"], ci=0.95, n_boot=1000, seed=0)
    iv = res.intervals["KGE[0]"]
    assert 0.25 < iv.n_undefined / 1000 < 0.45
    assert res.intervals["KGE[3]"].n_undefined == 0
    assert np.isfinite(iv.low) and np.isfinite(iv.high)
    assert any(note.startswith("Undefined in") for note in res.interval_notes)


def test_fewer_than_ten_pairs_gives_no_interval_with_a_note():
    pred, obs = _pair(9, 8)
    res = ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.95, n_boot=50, seed=0)
    iv = res.intervals["MAE"]
    assert math.isnan(iv.low) and math.isnan(iv.high)
    assert any("at least 10 finite pairs" in note for note in res.interval_notes)


def test_order_dependent_metric_warns_only_when_resampling_runs():
    pred, obs = _pair(100, 9)
    with pytest.warns(MetricWarning, match="time order"):
        ErrorMetrics(pred, obs).get_metrics(["MASE"], ci=0.9, n_boot=20, seed=0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ErrorMetrics(pred, obs).get_metrics(["MASE"], ci=0.9, n_boot=20, seed=0, blocks=10)
    assert not [w for w in seen if "time order" in str(w.message)]
    # fewer than 10 pairs: nothing is resampled, so no warning
    short_pred, short_obs = _pair(9, 9)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ErrorMetrics(short_pred, short_obs).get_metrics(["MASE"], ci=0.9, n_boot=20, seed=0)
    assert not [w for w in seen if "time order" in str(w.message)]
    # only a count component gets an interval, so nothing is resampled
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = ErrorMetrics(pred, obs).get_metrics(["PeakTiming[1]"], ci=0.9, n_boot=20, seed=0)
    assert res.intervals == {}
    assert not [w for w in seen if "time order" in str(w.message)]


def test_metric_error_in_one_resample_counts_as_undefined():
    rng = np.random.default_rng(20)
    obs = rng.normal(size=30)
    pred = obs + rng.normal(size=30)
    weights = np.zeros(30)
    weights[[0, 1]] = 1.0  # a resample that misses both points has all weights 0, which INE rejects
    with pytest.warns(MetricWarning, match="More than 10%"):
        res = ErrorMetrics(pred, obs).get_metrics(["INE", "MAE"], params={"INE": {"weights": weights}},
                                                  ci=0.9, n_boot=1000, seed=0)
    # Replay the seeded draws the interval uses: each draw that misses both weighted points raises
    # in INE and must be counted among the undefined resamples.
    rng = _resampling_rng(0)
    draw = _make_sampler("points", 30, None)
    missed = sum(1 for _ in range(1000) if not {0, 1} & set(draw(rng).tolist()))
    assert missed > 0
    assert res.intervals["INE[0]"].n_undefined >= missed
    assert res.intervals["MAE"].n_undefined == 0
    assert np.isfinite(res.intervals["MAE"].low)
    assert any("Undefined in" in note for note in res.interval_notes)


@pytest.mark.parametrize("kwargs, message", [
    (dict(ci=1.2), "ci must be"),
    (dict(ci=True), "ci must be"),
    (dict(ci=0.9, n_boot=0), "n_boot must be"),
    (dict(ci=0.9, n_boot=2.5), "n_boot must be"),
    (dict(ci=0.9, method="normal"), "method must be"),
    (dict(ci=0.9, seed=-1), "seed must be"),
    (dict(ci=0.9, blocks=0), "blocks must be"),
    (dict(ci=0.9, blocks=[1, 2, 3]), "one group label per observation"),
    (dict(ci=0.9, blocks=np.zeros(120)), "fewer than 2 distinct labels"),
    (dict(ci=0.9, blocks=200), "leaves 1 block"),
])
def test_bad_arguments_raise(kwargs, message):
    pred, obs = _pair(120, 10)
    with pytest.raises(ValueError, match=message):
        ErrorMetrics(pred, obs).get_metrics(["MAE"], **kwargs)


def test_per_point_arguments_follow_their_pairs():
    pred, obs = _pair(120, 11)
    pred[[5, 17]] = np.nan
    clim = np.random.default_rng(12).normal(size=120)
    keep = np.isfinite(pred) & np.isfinite(obs)
    kw = dict(ci=0.9, n_boot=200, seed=3)
    full = ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": clim}}, **kw)
    cut = ErrorMetrics(pred[keep], obs[keep]).get_metrics(["INE"],
                                                         params={"INE": {"climatology": clim[keep]}}, **kw)
    assert set(full.intervals) >= {"INE[0]", "INE[1]", "INE[2]"}
    for key, iv in full.intervals.items():
        assert np.allclose([iv.low, iv.high], [cut.intervals[key].low, cut.intervals[key].high], rtol=1e-12)


def test_round_factor_rounds_the_interval_ends():
    pred, obs = _pair(100, 13)
    res = ErrorMetrics(pred, obs).get_metrics(["RMSE"], round_factor=2, ci=0.9, n_boot=100, seed=0)
    iv = res.intervals["RMSE"]
    assert iv.low == round(iv.low, 2) and iv.high == round(iv.high, 2)


def test_printout_shows_the_interval_column_and_footer():
    pred, obs = _pair(100, 14)
    res = ErrorMetrics(pred, obs).get_metrics(["RMSE"], ci=0.9, n_boot=100, seed=0)
    text = repr(res)
    assert "interval" in text and "Intervals: 90% percentile, 100 resamples" in text
    assert "<th style='text-align:right'>interval</th>" in res._repr_html_()


def test_pandas_inputs_give_the_same_intervals_as_arrays():
    pd = pytest.importorskip("pandas")
    pred, obs = _pair(100, 15)
    index = pd.date_range("2024-01-01", periods=100, freq="h")
    labelled = ErrorMetrics(pd.Series(pred, index=index), pd.Series(obs, index=index)).get_metrics(
        ["MAE"], ci=0.9, n_boot=100, seed=0)
    plain = ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.9, n_boot=100, seed=0)
    assert labelled.intervals == plain.intervals


def test_xarray_inputs_give_the_same_intervals_as_arrays():
    xr = pytest.importorskip("xarray")
    pred, obs = _pair(100, 16)
    labelled = ErrorMetrics(xr.DataArray(pred, dims="t"), xr.DataArray(obs, dims="t")).get_metrics(
        ["MAE"], ci=0.9, n_boot=100, seed=0)
    plain = ErrorMetrics(pred, obs).get_metrics(["MAE"], ci=0.9, n_boot=100, seed=0)
    assert labelled.intervals == plain.intervals


# ---- blocks labels must have the index of the observations --------------------------------------------

def _labelled_blocks_data():
    pd = pytest.importorskip("pandas")
    pred, obs = _pair(60, 21)
    index = pd.date_range("2024-01-01", periods=60, freq="h")
    labels = np.repeat(np.arange(6), 10)
    return pd, pd.Series(pred, index=index), pd.Series(obs, index=index), labels


def _interval_call(pred, obs, blocks):
    return ErrorMetrics(pred, obs).get_metrics(["MAE", "RMSE"], ci=0.9, n_boot=100, seed=0, blocks=blocks)


def test_blocks_series_with_the_index_of_the_observations_is_accepted():
    pd, pred, obs, labels = _labelled_blocks_data()
    same = _interval_call(pred, obs, pd.Series(labels, index=obs.index))
    assert same.intervals == _interval_call(pred.to_numpy(), obs.to_numpy(), labels).intervals


def test_blocks_series_in_another_order_is_refused():
    pd, pred, obs, labels = _labelled_blocks_data()
    reordered = pd.Series(labels, index=obs.index).iloc[::-1]
    with pytest.raises(ValueError, match="indexes of the observations and blocks differ"):
        _interval_call(pred, obs, reordered)


def test_blocks_series_with_another_index_is_refused_and_the_message_names_to_numpy():
    pd, pred, obs, labels = _labelled_blocks_data()
    with pytest.raises(ValueError, match=r"blocks = blocks\.reindex\(obs\.index\), or, to pair by position, "
                                         r"pass blocks\.to_numpy\(\)"):
        _interval_call(pred, obs, pd.Series(labels))
    # the way out the message names pairs by position
    by_position = _interval_call(pred, obs, pd.Series(labels).to_numpy())
    assert by_position.intervals == _interval_call(pred.to_numpy(), obs.to_numpy(), labels).intervals


@pytest.mark.parametrize("make", [list, np.asarray, lambda labels: 5, lambda labels: None], ids=["list", "ndarray", "int", "None"])
def test_blocks_without_an_index_are_unchanged_for_labelled_observations(make):
    pd, pred, obs, labels = _labelled_blocks_data()
    blocks = make(labels)
    assert (_interval_call(pred, obs, blocks).intervals
            == _interval_call(pred.to_numpy(), obs.to_numpy(), blocks).intervals)


def test_the_kept_labels_hold_no_data_and_survive_pickle_and_deepcopy():
    pd = pytest.importorskip("pandas")
    n = 20000
    pred, obs = _pair(n, 22)
    index = pd.date_range("2024-01-01", periods=n, freq="h")
    em = ErrorMetrics(pd.Series(pred, index=index), pd.Series(obs, index=index))
    kept = em._labelled_observations
    assert len(pickle.dumps(kept)) < len(pickle.dumps(index)) + 1000  # the labels and a small wrapper, not the values
    plain = ErrorMetrics(pd.Series(pred), pd.Series(obs))._labelled_observations  # a RangeIndex is a few bytes
    assert len(pickle.dumps(plain)) < 1000 < len(pickle.dumps(obs))
    assert not hasattr(kept, "values") and not hasattr(kept, "columns")  # no data, and a Series has no columns
    frame_em = ErrorMetrics(pd.DataFrame(np.zeros((200, 100))), pd.DataFrame(np.zeros((200, 100))))
    assert len(pickle.dumps(frame_em._labelled_observations)) < len(pickle.dumps(np.zeros((200, 100))))
    assert ErrorMetrics(pred, obs)._labelled_observations is None
    blocks = np.repeat(np.arange(100), n // 100)
    other_index = pd.Series(blocks)  # another index: refused
    for clone in (pickle.loads(pickle.dumps(em)), copy.deepcopy(em)):
        assert clone.get_metrics(["MAE"], ci=0.9, n_boot=50, seed=0, blocks=pd.Series(blocks, index=index)).intervals
        with pytest.raises(ValueError, match="indexes of the observations and blocks differ"):
            clone.get_metrics(["MAE"], ci=0.9, n_boot=50, seed=0, blocks=other_index)


def _with_intervals(names=("MAE", "KGE")):
    rng = np.random.default_rng(0)
    obs = rng.lognormal(size=60)
    return ErrorMetrics(1.2 * obs + rng.normal(0, 0.2, 60), obs).get_metrics(list(names), ci=0.9, n_boot=20, seed=0)


@pytest.mark.parametrize("change", [
    lambda r: r.__setitem__("MAE", 360.0),
    lambda r: r.__setitem__("KGE", (0.0,) * 4),
    lambda r: r.update(MAE=360.0),
    lambda r: r.update({"note": 1, "MAE": 360.0}),
    lambda r: r.__ior__({"MAE": 360.0}),
    lambda r: (r.pop("MAE"), r.setdefault("MAE", 360.0)),
])
def test_a_score_with_an_interval_cannot_be_changed(change):
    for result in (_with_intervals(), copy.copy(_with_intervals()), pickle.loads(pickle.dumps(_with_intervals()))):
        with pytest.raises(TypeError, match=r"has an interval.*dict\(result\)"):
            change(result)
        assert result.get("MAE", 0.0) != 360.0 and "note" not in result


def test_other_changes_to_a_result_still_work():
    result = _with_intervals()
    result["note"] = 1
    result.update(second=2)
    result |= {"third": 3}
    assert result.setdefault("MAE", 0.0) == _with_intervals()["MAE"] and result["note"] == 1
    assert result["second"] == 2 and result["third"] == 3 and type(result) is MetricResult
    plain = dict(result)
    plain["MAE"] = 360.0
    without = ErrorMetrics([1.0, 2.0, 4.0], [1.0, 3.0, 3.0]).get_metrics(["MAE"])
    without["MAE"] = 360.0
    assert without["MAE"] == plain["MAE"] == 360.0


@pytest.mark.parametrize("make", [copy.copy, copy.deepcopy, lambda r: pickle.loads(pickle.dumps(r))])
def test_a_copy_of_a_result_with_intervals_is_complete(make):
    rng = np.random.default_rng(0)
    obs = rng.lognormal(size=(12, 5))
    grouped = grouped_metrics(1.2 * obs, obs + 0.1, ["MAE", "KGE"], "rows", ci=0.9, n_boot=20, seed=0)
    for result in (_with_intervals(), grouped):
        twin = make(result)
        assert type(twin) is type(result) and twin == result and repr(twin) == repr(result)
        assert twin.intervals == result.intervals and twin.interval_notes == result.interval_notes
