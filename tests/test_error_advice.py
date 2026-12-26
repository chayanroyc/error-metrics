"""The advice in an error message must work: each case raises the message, then does what the message says."""
import warnings
import zlib

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, error_sources, grouped_metrics, rank, rank_table

N = 120
RNG = np.random.default_rng(0)
OBS = 40 + 10 * np.sin(2 * np.pi * np.arange(N) / 24) + RNG.normal(0, 3, N)
PRED = 0.8 * OBS + 6 + RNG.normal(0, 3, N)
HOUR = np.arange(N) % 30
SITE = np.repeat(["a", "b", "c", "d"], 30)
DAY = np.repeat(np.arange(12), 10)
CANDS = {"x": PRED, "y": OBS + 4}
W = np.linspace(1, 2, N)
EM = ErrorMetrics(PRED, OBS)
BAD_TABLE = {"x": {"MAE": 1.0, "RMSE": float("nan")}, "y": {"MAE": 2.0, "RMSE": 3.0}, "z": {"MAE": 3.0, "RMSE": 4.0}}


def _near(**kwargs):
    lag = kwargs.pop("max_lag", None)
    return error_sources(PRED, OBS, max_lag=lag, seed=0, n_boot=20, near=kwargs.pop("near", kwargs or None))


def _ci(**kwargs):
    return EM.get_metrics(["MAE"], n_boot=20, seed=0, **kwargs)


def _grouped(groups=SITE, metrics=("MAE",), **kwargs):
    return grouped_metrics(PRED, OBS, list(metrics), groups, **kwargs)


def _missing_time(rows):
    t = np.arange(float(N))
    t[3] = np.nan
    return error_sources(PRED[rows], OBS[rows], max_lag=2, seed=0, n_boot=20, near={"time": t[rows]})


# text of the message: (the call that raises it, the calls that follow its advice)
CASES = {
    "weights is a single number. A constant weight is the same as weights=None":
        (lambda: EM.get_metrics(["INE"], params={"INE": {"weights": 2.0}}), [lambda: EM.get_metrics(["INE"], params={"INE": {"weights": None}})]),
    "INE got weights and the data has point_weights":
        (lambda: ErrorMetrics(PRED, OBS, point_weights=W).get_metrics(["INE"], params={"INE": {"weights": W}}),
         [lambda: ErrorMetrics(PRED, OBS, point_weights=W).get_metrics(["INE"]), lambda: EM.get_metrics(["INE"], params={"INE": {"weights": W}})]),
    "climatology has shape":
        (lambda: EM.get_metrics(["INE"], params={"INE": {"climatology": W[:5]}}),
         [lambda: EM.get_metrics(["INE"], params={"INE": {"climatology": 40.0}}), lambda: EM.get_metrics(["INE"], params={"INE": {"climatology": OBS * 0 + W}})]),
    "near must be a mapping from a name to one value per point": (lambda: _near(near=HOUR), [lambda: _near(near={"time": np.arange(N)})]),
    "near is empty": (lambda: _near(near={}), [lambda: _near(near={"time": np.arange(N)}), lambda: _near()]),
    "near['time'] has the same time more than once":
        (lambda: _near(time=HOUR, max_lag=2), [lambda: _near(time=HOUR, place=SITE, max_lag=2), lambda: _near(time=HOUR)]),
    "are not equally spaced":
        (lambda: _near(time=np.cumsum(np.linspace(1, 2, N) ** 3), max_lag=2), [lambda: _near(time=np.cumsum(np.linspace(1, 2, N) ** 3)), lambda: _near(time=np.arange(N), max_lag=2)]),
    "has labels of mixed types": (lambda: _near(who=np.array([1, "a"] * 60, dtype=object)), [lambda: _near(who=[str(v) for v in [1, "a"] * 60])]),
    "values for each coordinate, one per point": (lambda: _near(place=(W, W[:5])), [lambda: _near(place=(W, OBS))]),
    "has coordinates that are not numbers": (lambda: _near(place=(SITE, SITE)), [lambda: _near(place=(W, OBS)), lambda: _near(place=SITE)]),
    "has a latitude outside -90 to 90 degrees": (lambda: _near(place={"lat": W * 100, "lon": W}), [lambda: _near(place={"lat": W, "lon": W * 100})]),
    "has the same time twice at one place":
        (lambda: _near(time=HOUR // 2, place=SITE, max_lag=2), [lambda: _near(time=HOUR, place=SITE, max_lag=2), lambda: _near(time=HOUR // 2, place=SITE)]),
    "near['time'] has missing values": (lambda: _missing_time(np.arange(N)), [lambda: _missing_time(np.arange(N) != 3)]),
    "time_step cannot be used when near['time'] holds datetimes":
        (lambda: error_sources(PRED, OBS, max_lag=2, time_step="1 h", near={"time": np.datetime64("2026-01-01T00") + np.arange(N)}),
         [lambda: _near(time=np.datetime64("2026-01-01T00") + np.arange(N), max_lag=2)]),
    "a masked array of dtype":
        (lambda: ErrorMetrics(PRED, OBS, point_weights=np.ma.masked_array(W.astype(str), W > 1.9)),
         [lambda: ErrorMetrics(PRED[W <= 1.9], OBS[W <= 1.9], point_weights=np.ma.masked_array(W, W > 1.9)[W <= 1.9])]),
    "point_weights is a single number": (lambda: ErrorMetrics(PRED, OBS, point_weights=2), [lambda: ErrorMetrics(PRED, OBS, point_weights=None)]),
    "point_weights has shape": (lambda: ErrorMetrics(PRED, OBS, point_weights=W[:7]), [lambda: ErrorMetrics(PRED, OBS, point_weights=W)]),
    "point_weights has a NaN or infinite value":
        (lambda: ErrorMetrics(PRED, OBS, point_weights=np.where(W > 1.9, np.nan, W)), [lambda: ErrorMetrics(PRED, OBS, point_weights=np.where(W > 1.9, 0, W))]),
    "labels must not be True/False values": (lambda: _grouped(W > 1.5), [lambda: _grouped((W > 1.5).astype(int)), lambda: _grouped((W > 1.5).astype(str))]),
    "blocks must keep every group inside one block":
        (lambda: _grouped(DAY, ci=0.9, n_boot=20, blocks=np.arange(N) // 15), [lambda: _grouped(DAY, ci=0.9, n_boot=20, blocks=DAY // 2), lambda: _grouped(DAY, ci=0.9, n_boot=20)]),
    "leaves 1 block for 120 pairs": (lambda: _ci(ci=0.9, blocks=N), [lambda: _ci(ci=0.9, blocks=N - 1)]),
    "is a block length for single points":
        (lambda: _grouped(DAY, ci=0.9, n_boot=20, blocks=5), [lambda: _grouped(DAY, ci=0.9, n_boot=20), lambda: _grouped(DAY, ci=0.9, n_boot=20, blocks=DAY // 2)]),
    "blocks labels must be of one comparable type": (lambda: _ci(ci=0.9, blocks=np.array([1, "a"] * 60, dtype=object)), [lambda: _ci(ci=0.9, blocks=SITE), lambda: _ci(ci=0.9, blocks=DAY)]),
    "groups labels must be of one comparable type": (lambda: _grouped(np.array([1, "a"] * 60, dtype=object)), [lambda: _grouped(SITE), lambda: _grouped(DAY)]),
    "ci, for example ci=0.95": (lambda: EM.get_metrics(["MAE"], n_boot=20), [lambda: EM.get_metrics(["MAE"], n_boot=20, ci=0.95)]),
    "ci must be None or a level between 0 and 1": (lambda: _ci(ci=95), [lambda: _ci(ci=0.95), lambda: EM.get_metrics(["MAE"], ci=None)]),
    "Key params by the base abbreviation": (lambda: EM.get_metrics(["KGE[2]"], params={"KGE[2]": {}}), [lambda: EM.get_metrics(["KGE[2]"], params={"KGE": {}})]),
    "method='bca' needs blocks=None":
        (lambda: _ci(ci=0.9, method="bca", blocks=5), [lambda: _ci(ci=0.9, method="percentile", blocks=5), lambda: _ci(ci=0.9, method="bca", blocks=None)]),
    "method='bca' is not available with groups": (lambda: _grouped(DAY, ci=0.9, n_boot=20, method="bca"), [lambda: _grouped(DAY, ci=0.9, n_boot=20, method="percentile")]),
    "is not a library metric": (lambda: rank_table({"x": {"mine": 1.0}, "y": {"mine": 2.0}}), [lambda: rank_table({"x": {"mine": 1.0}, "y": {"mine": 2.0}}, ideals={"mine": 0.0})]),
    "has no fixed perfect value": (lambda: rank(CANDS, OBS, ["MEAN[1]"], n_resamples=0), [lambda: rank(CANDS, OBS, ["MEAN[1]"], n_resamples=0, ideals={"MEAN[1]": 40.0})]),
    "weights must give every metric a weight": (lambda: rank(CANDS, OBS, ["MAE", "R"], weights={"MAE": 1}), [lambda: rank(CANDS, OBS, ["MAE", "R"], weights={"MAE": 1, "R": 2})]),
    "metrics is empty": (lambda: rank(CANDS, OBS, []), [lambda: rank(CANDS, OBS, ["MAE"])]),
    "summary needs groups": (lambda: rank(CANDS, OBS, ["MAE"], summary="worst"), [lambda: rank({k: v.reshape(12, 10) for k, v in CANDS.items()}, OBS.reshape(12, 10), ["MAE"], summary="worst", groups="rows")]),
    "Use nan_policy='drop_candidate' or 'drop_metric' to continue":
        (lambda: rank_table(BAD_TABLE, nan_policy="raise"), [lambda: rank_table(BAD_TABLE, nan_policy="drop_candidate"), lambda: rank_table(BAD_TABLE, nan_policy="drop_metric")]),
    "A summary function has no known perfect value":
        (lambda: rank(CANDS, OBS, ["MAE"], groups=DAY, summary=lambda values, weights: values.max()), [lambda: rank(CANDS, OBS, ["MAE"], groups=DAY, summary=lambda values, weights: values.max(), ideals={"MAE": 0.0})]),
    'summary "rms" keeps the perfect value of a metric only when it is 0':
        (lambda: rank(CANDS, OBS, ["R"], groups=DAY, summary="rms"), [lambda: rank(CANDS, OBS, ["R"], groups=DAY, summary="rms", ideals={"R": 1.0})]),
}


@pytest.mark.parametrize("message", list(CASES))
def test_following_the_message_works(message):
    bad, fixes = CASES[message]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as info:
            bad()
        assert message in str(info.value)
        for fix in fixes:
            fix()


def test_read_only_data_message_works():
    with pytest.raises(AttributeError, match="build a new ErrorMetrics"):
        EM.predictions = OBS
    assert ErrorMetrics(OBS, OBS).get_metrics(["MAE"])["MAE"] == 0


def test_spotis_bounds_message_works():
    metrics = [m for m in ("MAE", "RMSE")]
    with pytest.raises(ValueError, match=r"Pass spotis_bounds=\{.*: \(min, max\)\}"):
        rank(CANDS, OBS, metrics, method="spotis")
    rank(CANDS, OBS, metrics, method="spotis", spotis_bounds={m: (0, 20) for m in metrics})


# ---- repeated labels cannot be reindexed -------------------------------------------------------------
def _advised(text, scope):
    return eval(text.split("e.g. ", 1)[1].split(" = ", 1)[1].split(", or, to pair")[0].rstrip("."), scope)


def test_reindex_advice_works_when_the_labels_are_unique():
    pd = pytest.importorskip("pandas")
    obs = pd.Series(OBS)
    pred = pd.Series(PRED)[::-1]
    with pytest.raises(ValueError, match="reindex") as info:
        ErrorMetrics(pred, obs)
    np.testing.assert_array_equal(ErrorMetrics(_advised(str(info.value), {"pred": pred, "obs": obs}), obs).predictions, PRED)


def test_repeated_pandas_labels_do_not_get_the_advice_to_reindex():
    pd = pytest.importorskip("pandas")
    obs, pred = pd.Series(OBS, index=HOUR), pd.Series(PRED, index=HOUR)[::-1]
    for call in (lambda: ErrorMetrics(pred, obs), lambda: rank({"x": pred, "y": obs + 1}, obs, ["MAE"]), lambda: ErrorMetrics(obs, obs, point_weights=pred.abs())):
        with pytest.raises(ValueError, match="labels repeat") as info:
            call()
        assert "reindex(" not in str(info.value)
    keys = pd.MultiIndex.from_arrays([SITE, HOUR])   # the advice: labels that do not repeat, such as (place, time)
    a, b = pd.Series(OBS, index=keys), pd.Series(PRED, index=keys)[::-1]
    np.testing.assert_array_equal(ErrorMetrics(b.reindex(a.index), a).predictions, PRED)


def test_repeated_xarray_labels_do_not_get_the_advice_to_reindex():
    xr = pytest.importorskip("xarray")
    obs = xr.DataArray(OBS, dims="t", coords={"t": HOUR})
    pred = xr.DataArray(PRED, dims="t", coords={"t": HOUR})[::-1]
    with pytest.raises(ValueError, match="labels repeat") as info:
        ErrorMetrics(pred, obs)
    assert "reindex_like(" not in str(info.value)


def _by_label(labels):
    """A value that depends on the label only, so a wrong pairing shows."""
    return np.array([zlib.crc32(str(label).encode()) % 1000 + 1.0 for label in labels])


LEVELS = [(s, h) for s in "abc" for h in range(4)]
LABEL_CASES = {   # (labels of the observations, labels of the other input): does the message suggest code?
    "reversed": (list(range(12)), list(range(12))[::-1], True), "some others": (list(range(12)), list(range(3, 15)), True),
    "no common label": (list(range(12)), list(range(50, 62)), False), "the observations repeat": ([0, 1] * 6, list(range(12)), False),
    "the other repeats": (list(range(12)), [0, 1] * 6, False), "both repeat": ([0, 1] * 6, [1, 0] * 6, False),
    "two levels, reversed": (LEVELS, LEVELS[::-1], True), "two levels, swapped": (LEVELS, [(h, s) for s, h in LEVELS], False),
    "two levels against one": (LEVELS, list(range(12)), False)}


@pytest.mark.filterwarnings("ignore:INE is NaN")   # the climatology equals the observations here
@pytest.mark.parametrize("name", list(LABEL_CASES))
def test_label_advice_is_given_only_when_it_pairs_by_label(name):
    pd = pytest.importorskip("pandas")
    a, b, suggested = LABEL_CASES[name]
    index = lambda labels: pd.MultiIndex.from_tuples(labels) if isinstance(labels[0], tuple) else pd.Index(labels)   # noqa: E731
    obs, other = pd.Series(_by_label(a), index=index(a)), pd.Series(_by_label(b), index=index(b))
    calls = {"pred": lambda x: ErrorMetrics(x, obs), "point_weights": lambda x: ErrorMetrics(obs + 1, obs, point_weights=x),
             "climatology": lambda x: ErrorMetrics(obs + 1, obs).get_metrics(["INE"], params={"INE": {"climatology": x}})}
    for variable, call in calls.items():
        with pytest.raises(ValueError, match="differ") as info:
            call(other)
        text = str(info.value)
        if suggested and variable != "pred" and not set(a) <= set(b):   # a prediction may have gaps, a weight may not
            assert "e.g. " not in text and "3 of the 12 labels of the observations are missing" in text, text
            continue
        assert ("e.g. " in text) == suggested, text
        if suggested:
            fixed = _advised(text, {variable: other, "obs": obs})
            call(fixed)
            here = fixed.notna().to_numpy()
            np.testing.assert_array_equal(fixed.to_numpy()[here], obs.to_numpy()[here])
            assert here.sum() == len(set(a) & set(b))


def test_other_column_names_do_not_get_advice_that_raises():
    pd = pytest.importorskip("pandas")
    obs = pd.DataFrame({"u": OBS, "v": OBS + 1})
    with pytest.raises(ValueError, match="columns of the observations and the predictions differ") as info:
        ErrorMetrics(obs.rename(columns={"v": "w"}), obs)
    assert "e.g. " not in str(info.value)
    turned = obs[["v", "u"]]
    with pytest.raises(ValueError, match="columns .* differ") as info:
        ErrorMetrics(turned, obs)
    assert ErrorMetrics(_advised(str(info.value), {"pred": turned, "obs": obs}), obs).get_metrics(["MAE"])["MAE"] == 0


@pytest.mark.parametrize("library", ["pandas", "xarray"])
def test_one_labelled_value_per_cell_of_a_table_gets_the_advice_to_pair_by_position(library):
    module = pytest.importorskip(library)
    table = (lambda v: module.DataFrame(v)) if library == "pandas" else (lambda v: module.DataArray(v, dims=("y", "x")))
    flat = (lambda v: module.Series(v)) if library == "pandas" else (lambda v: module.DataArray(v, dims="p"))
    obs, pred, extra = table(OBS.reshape(12, 10)), table(PRED.reshape(12, 10)), flat(W)
    calls = {"point_weights": lambda x: str(ErrorMetrics(pred, obs, point_weights=x).get_metrics(["MAE"])),
             "climatology": lambda x: str(ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"climatology": x}})),
             "weights": lambda x: str(ErrorMetrics(pred, obs).get_metrics(["INE"], params={"INE": {"weights": x}}))}
    for name, call in calls.items():
        with pytest.raises(ValueError, match=rf"pass {name}\.to_numpy\(\)") as info:
            call(extra)
        assert "reindex" not in str(info.value)
        assert call(extra.to_numpy()) == call(W.reshape(12, 10))


def test_a_ragged_climatology_keeps_its_clear_message():
    with pytest.raises(ValueError, match="climatology must be None, a number or an array of numbers"):
        ErrorMetrics([1, 2, 3], [2, 1, 3]).get_metrics(["INE"], params={"INE": {"climatology": [[1, 2], [1]]}})


# ---- random labels: whatever the message suggests must run and pair by label --------------------------
def _random_labels(rng, n, text=None):
    """A set of ``n`` labels of a random kind: in order, turned, partly or wholly different, repeated, or dates as text."""
    days = [f"2026-01-{d + 1:02d}" for d in range(2 * n)]
    base = days if (rng.random() < 0.3 if text is None else text) else list(range(2 * n))
    kind = rng.choice(["same", "same", "turned", "turned", "shifted", "other", "repeated"])
    labels = {"same": base[:n], "turned": list(rng.permutation(base[:n])), "shifted": base[1:n + 1], "other": base[n:], "repeated": [base[i // 2] for i in range(n)]}[kind]
    return [str(v) for v in labels] if base is days else [int(v) for v in labels]


def _follow(call, variable, x, obs, truth):
    """Follow the messages of ``call`` until it accepts the input or no code is left. True when it accepts."""
    for _ in range(4):
        try:
            call(x)
        except ValueError as exc:
            text = str(exc)
            assert "differ" in text or "have" in text or "has" in text, text   # a message on labels, no other error
            assert "No valid data" not in text, text
            if "e.g. " not in text:
                return False
            x = _advised(text, {variable: x, "obs": obs})
        else:
            values = np.asarray(x, dtype=float)
            kept = np.isfinite(values)
            assert kept.any()
            np.testing.assert_array_equal(values[kept], truth[kept])
            return True
    raise AssertionError("the messages go round in circles")


@pytest.mark.filterwarnings("ignore:INE is")
@pytest.mark.parametrize("seed", range(4))
def test_random_pandas_labels(seed):
    pd = pytest.importorskip("pandas")
    rng, accepted, in_table = np.random.default_rng(seed), 0, 0
    for _ in range(60):
        index = [pd.Index(_random_labels(rng, 6)) for _ in range(2)]
        if index[0].dtype != index[1].dtype and rng.random() < 0.5:
            index = [pd.DatetimeIndex(i) if isinstance(i[0], str) else i for i in index]
        elif isinstance(index[0][0], str) and rng.random() < 0.3:
            index[0] = pd.DatetimeIndex(index[0])
        obs, other = (pd.Series(_by_label([str(v)[:10] for v in i]), index=i) for i in index)
        truth = obs.to_numpy()
        accepted += _follow(lambda x: ErrorMetrics(x, obs), "pred", other, obs, truth)
        _follow(lambda x: ErrorMetrics(obs, obs, point_weights=x), "point_weights", other, obs, truth)
        table = obs.to_frame("obs")   # a table of one column next to one labelled series
        in_table += _follow(lambda x: ErrorMetrics(table, table).get_metrics(["INE"], params={"INE": {"weights": x}}), "weights", other, table, truth)
    assert accepted > 10 and in_table > 10


@pytest.mark.parametrize("seed", range(4))
def test_random_xarray_labels(seed):
    xr = pytest.importorskip("xarray")
    rng, accepted = np.random.default_rng(seed), 0
    for _ in range(60):
        text = rng.random(2) < 0.3
        def grid():   # noqa: E306
            x, y = _random_labels(rng, 4, text[0]), _random_labels(rng, 3, text[1])
            values = _by_label(x)[:, None] * 1000 + _by_label(y)[None]
            return xr.DataArray(values, dims=("x", "y"), coords={"x": x, "y": y})
        obs, other = grid(), grid()
        other = other.transpose(*rng.permutation(["x", "y"]).tolist())
        if rng.random() < 0.3:
            other = other.rename(x="lat")
        accepted += _follow(lambda v: ErrorMetrics(v, obs), "pred", other, obs, obs.to_numpy())
    assert accepted > 5


def test_values_along_one_axis_of_a_grid_get_the_message_on_the_shape():
    xr = pytest.importorskip("xarray")
    x = xr.DataArray(OBS.reshape(12, 10), dims=("lat", "lon"), coords={"lat": np.arange(12.0), "lon": np.arange(10.0)})
    for key, value in (("weights", np.cos(np.radians(x.lat))), ("climatology", x.mean("lat"))):
        with pytest.raises(ValueError, match=f"{key} has shape") as info:
            ErrorMetrics(x + 1, x).get_metrics(["INE"], params={"INE": {key: value}})
        assert "to_numpy" not in str(info.value)


def test_xarray_levels_with_other_names_do_not_get_advice_that_raises():
    xr, pd = pytest.importorskip("xarray"), pytest.importorskip("pandas")
    make = lambda names, values: xr.DataArray(values, dims="p", coords=xr.Coordinates.from_pandas_multiindex(pd.MultiIndex.from_tuples(LEVELS, names=names), "p"))   # noqa: E731
    obs, pred = make(["a", "b"], OBS[:12]), make(["c", "d"], PRED[:12])[::-1]
    _follow(lambda x: ErrorMetrics(x, obs), "pred", pred, obs, PRED[:12])


def test_labels_of_groups_and_blocks_with_gaps_do_not_get_advice_that_leaves_gaps():
    pd = pytest.importorskip("pandas")
    obs, day = pd.Series(OBS), pd.Series(DAY, index=range(10, N + 10))
    for name, call in {"groups": lambda x: grouped_metrics(obs + 1, obs, ["MAE"], x), "blocks": lambda x: rank({"x": obs + 1, "y": obs + 2}, obs, ["MAE"], blocks=x, n_resamples=20)}.items():
        with pytest.raises(ValueError, match="10 of the 120 labels of the observations are missing") as info:
            call(day)
        assert "e.g. " not in str(info.value) and f"pass {name}.to_numpy()" in str(info.value)
        call(day.to_numpy())


@pytest.mark.parametrize("labelled", [False, True])
def test_ragged_labels_keep_their_clear_messages(labelled):
    obs = pytest.importorskip("pandas").Series(OBS) if labelled else OBS
    ragged = [[1, 2], [1]]
    for text, call in {"blocks must be": lambda: ErrorMetrics(obs + 1, obs).get_metrics(["MAE"], ci=0.9, blocks=ragged),
                       "groups must be": lambda: grouped_metrics(obs + 1, obs, ["MAE"], ragged),
                       "could not be read as one value per point": lambda: error_sources(obs + 1, obs, near={"p": ragged})}.items():
        with pytest.raises(ValueError, match=text):
            call()


def test_time_zone_advice_works_for_a_coordinate_without_an_index():
    xr, pd = pytest.importorskip("xarray"), pytest.importorskip("pandas")
    days = pd.date_range("2026-01-01", periods=N)
    obs = xr.DataArray(OBS, dims="x", coords={"x": days}).drop_indexes("x")
    pred = xr.DataArray(PRED, dims="x", coords={"x": days.tz_localize("UTC")})
    with pytest.raises(ValueError, match="has no time zone") as info:
        ErrorMetrics(pred, obs)
    code = str(info.value).split("for example ", 1)[1].split(" = ", 1)[1].rstrip(".")
    ErrorMetrics(pred, eval(code, {"obs": obs, "pd": pd}))


@pytest.mark.parametrize("without_index", [("obs",), ("pred",), ("obs", "pred")])
def test_a_zoned_coordinate_without_an_index_keeps_its_zone(without_index):
    xr, pd = pytest.importorskip("xarray"), pytest.importorskip("pandas")
    days = pd.date_range("2026-01-01", periods=N, tz="UTC")
    data = {"obs": xr.DataArray(OBS, dims="x", coords={"x": days}), "pred": xr.DataArray(PRED, dims="x", coords={"x": days})}
    turned = {"obs": data["obs"], "pred": data["pred"][::-1]}
    for pair in (data, turned):
        for name in without_index:
            pair[name] = pair[name].drop_indexes("x")
    em = ErrorMetrics(data["pred"], data["obs"])
    np.testing.assert_array_equal(em.predictions, PRED)
    em.get_metrics(["MAE"], ci=0.9, n_boot=10, seed=0, blocks=xr.DataArray(DAY, dims="x", coords={"x": days}))
    with pytest.raises(ValueError, match="coordinate 'x' differs") as info:
        ErrorMetrics(turned["pred"], turned["obs"])
    assert "e.g. " not in str(info.value)   # reindex_like needs an index on both sides
