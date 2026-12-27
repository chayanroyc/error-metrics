"""Every kind of input that the public functions accept gives the numbers of the same values in a float NumPy array."""
import math
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, error_sources, grouped_metrics, rank

N = 120
PARAMS = {"EventScores": {"threshold": 40}, "ClassScores": {"threshold": 40}, "DiagRatios": {"threshold": 40}, "PinballLoss": {"alpha": 0.9}}
SITE = np.repeat(["s1", "s2", "s3", "s4"], N // 4)
RNG = np.random.default_rng(3)
OBS = np.round(40 + 12 * np.sin(2 * np.pi * np.arange(N) / 24) + RNG.normal(0, 5, N))
PRED = np.round(0.8 * np.roll(OBS, 2) + 8 + RNG.normal(0, 4, N))
DATA = {"whole numbers": (PRED, OBS), "fractions": (PRED + RNG.random(N), OBS + RNG.random(N)), "missing values": (PRED.copy(), OBS.copy())}
DATA["missing values"][0][[17, 60]] = np.nan
DATA["missing values"][1][[5, 60]] = np.nan


def _pd():
    return pytest.importorskip("pandas")


def _times():
    return _pd().date_range("2026-01-01", periods=N, freq="h")


def _data_array(v, **coords):
    return pytest.importorskip("xarray").DataArray(v, dims="time", coords=coords)


def _missing_as(v, marker):
    return [marker if x != x else x for x in v.tolist()]


ANY = {   # kinds that hold any of the three data sets
    "list": lambda v: v.tolist(), "tuple": lambda v: tuple(v.tolist()), "list with None": lambda v: _missing_as(v, None),
    "object array": lambda v: np.array(v.tolist(), dtype=object), "masked array": np.ma.masked_invalid, "big-endian": lambda v: v.astype(">f8"),
    "strided": lambda v: np.repeat(v, 2)[::2], "Series": lambda v: _pd().Series(v), "Series of objects": lambda v: _pd().Series(v).astype(object),
    "Series with times": lambda v: _pd().Series(v, index=_times()), "Series with a time zone": lambda v: _pd().Series(v, index=_times().tz_localize("UTC")),
    "nullable Series": lambda v: _pd().Series(_missing_as(v, _pd().NA), dtype="Float64"),
    "DataArray": lambda v: _data_array(v, time=_times()), "DataArray without coordinates": _data_array,
}
WHOLE = {"int64": lambda v: v.astype("int64"), "int16": lambda v: v.astype("int16"), "uint8": lambda v: v.astype("uint8"), "float32": lambda v: v.astype("float32"),
         "nullable integers": lambda v: _pd().Series(v).astype("Int64"), "integer Series": lambda v: _pd().Series(v.astype("int32"))}
CASES = [(data, kind) for data in DATA for kind in ANY] + [("whole numbers", kind) for kind in WHOLE]


def _all_metrics(p, o):
    return dict(ErrorMetrics(p, o).all_metrics(params=PARAMS))


def _with_intervals(p, o):
    return str(ErrorMetrics(p, o).get_metrics(["MAE", "RMSE", "R", "KGE"], ci=0.9, n_boot=20, seed=0, blocks=12))


def _sources(p, o):
    r = error_sources(p, o, max_lag=4, seed=0, n_boot=20)
    return {**r.components, "lag": r.lag, "text": str(r)}


def _rank(p, o):
    return str(rank({"a": p, "b": [40.0] * (N - 1) + [41.0]}, o, ["MAE", "RMSE", "MB"], n_resamples=10, seed=0))


def _groups(p, o):
    r = grouped_metrics(p, o, ["MAE", "R"], SITE)
    return {**r, **{f"{k} of each group": tuple(np.asarray(v, dtype=float).tolist()) for k, v in r.per_group.items()}, "text": str(r)}


CALLS = {"all_metrics": _all_metrics, "intervals": _with_intervals, "error_sources": _sources, "rank": _rank, "grouped_metrics": _groups}


def _assert_same(got, want, where):
    if isinstance(want, dict):
        assert list(got) == list(want), where
        for k in want:
            _assert_same(got[k], want[k], f"{where}, {k}")
    elif isinstance(want, tuple):
        assert len(got) == len(want), where
        for g, w in zip(got, want):
            _assert_same(g, w, where)
    elif isinstance(want, float):
        assert (math.isnan(got) and math.isnan(want)) or got == pytest.approx(want, rel=1e-12, abs=1e-13), where
    else:
        assert got == want, where


@pytest.fixture(scope="module")
def expected():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {(data, call): f(*DATA[data]) for data in DATA for call, f in CALLS.items()}


@pytest.mark.parametrize("data, kind", CASES)
def test_input_kinds_give_the_numbers_of_numpy(data, kind, expected):
    p, o = DATA[data]
    make = {**ANY, **WHOLE}[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call, f in CALLS.items():
            _assert_same(f(make(p), make(o)), expected[data, call], f"{call}, both")
        for call in ("all_metrics", "error_sources"):   # one input of this kind, the other a NumPy array
            _assert_same(CALLS[call](make(p), o), expected[data, call], f"{call}, predictions")
            _assert_same(CALLS[call](p, make(o)), expected[data, call], f"{call}, observations")


LABELS = {"list": lambda v: v.tolist(), "objects": lambda v: v.astype(object), "Series": lambda v: _pd().Series(v), "categories": lambda v: _pd().Series(v).astype("category"),
          "pandas strings": lambda v: _pd().Series(v).astype("string"), "DataArray": _data_array}


@pytest.mark.parametrize("kind", list(LABELS))
def test_label_kinds_give_the_result_of_numpy_labels(kind):
    make, day = LABELS[kind], np.char.add("day ", np.repeat(np.arange(12), 10).astype(str))
    calls = {
        "groups": lambda x: str(grouped_metrics(PRED, OBS, ["MAE", "R"], x)),
        "blocks": lambda x: str(ErrorMetrics(PRED, OBS).get_metrics(["MAE"], ci=0.9, n_boot=20, seed=0, blocks=x)),
        "blocks of rank": lambda x: str(rank({"a": PRED, "b": OBS + 5}, OBS, ["MAE", "RMSE"], blocks=x, n_resamples=20, seed=0)),
        "groups of rank": lambda x: str(rank({"a": PRED, "b": OBS + 5}, OBS, ["MAE", "RMSE"], groups=x, n_resamples=20, seed=0)),
        "near": lambda x: str(error_sources(PRED, OBS, seed=0, near={"place": x})),
    }
    for name, call in calls.items():
        assert call(make(day)) == call(day), name


@pytest.mark.parametrize("kind", ["nested lists", "DataFrame", "DataFrame of integers", "DataArray", "Fortran order"])
def test_map_kinds_give_the_numbers_of_numpy(kind):
    make = {"nested lists": lambda v: v.tolist(), "DataFrame": lambda v: _pd().DataFrame(v), "DataFrame of integers": lambda v: _pd().DataFrame(v.astype(int)),
            "DataArray": lambda v: pytest.importorskip("xarray").DataArray(v, dims=("lat", "lon")), "Fortran order": np.asfortranarray}[kind]
    p, o = PRED.reshape(10, 12), OBS.reshape(10, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_same(_all_metrics(make(p), make(o)), _all_metrics(p, o), "all_metrics")
        call = lambda a, b, c: str(rank({"a": a, "b": b}, c, ["MAE", "RMSE"], n_resamples=10, seed=0))   # noqa: E731
        assert call(make(p), make(p + 1), make(o)) == call(p, p + 1, o)


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_columns_work_wherever_numbers_are_accepted(dtype):
    pd = _pd()
    make = lambda v: pd.Series(_missing_as(v, pd.NA), dtype=dtype)   # noqa: E731
    p, o = DATA["missing values"]
    weights, day = np.arange(1.0, N + 1), np.repeat(np.arange(12.0), 10)
    clim = np.full(N, 40.0)
    ine = lambda **kwargs: ErrorMetrics(PRED, OBS).get_metrics(["INE"], params={"INE": kwargs})["INE"]   # noqa: E731
    near = lambda x: str(error_sources(PRED, OBS, seed=0, near={"x": x}))   # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = _all_metrics(np.column_stack([p, PRED]), np.column_stack([o, OBS]))
        for second in (make, pd.Series):   # a table of nullable columns, and one that mixes them with float columns
            tables = pd.DataFrame({"a": make(p), "b": second(PRED)}), pd.DataFrame({"a": make(o), "b": second(OBS)})
            _assert_same(_all_metrics(*tables), want, f"DataFrame, {second}")
        _assert_same(ErrorMetrics(p, o, make(weights)).get_metrics(["MAE"])["MAE"], ErrorMetrics(p, o, weights).get_metrics(["MAE"])["MAE"], "point_weights")
        _assert_same(ine(climatology=make(clim), weights=make(weights)), ine(climatology=clim, weights=weights), "INE")
        assert near((make(weights), make(day))) == near((weights, day)) == near(pd.DataFrame({"a": make(weights), "b": make(day)}))
        assert near((make(p), make(day))) == near((p, day))
        want = ErrorMetrics(p, o).get_metrics(["MAE", "R"])
        for kind in (lambda s: s.array, pd.Index):
            assert ErrorMetrics(kind(make(p)), kind(make(o))).get_metrics(["MAE", "R"]) == want
    with pytest.raises(ValueError):
        ErrorMetrics(PRED, OBS, make(np.where(day == 3, np.nan, weights)))
