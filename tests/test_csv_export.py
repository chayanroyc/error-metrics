"""CSV export of get_metrics, all_metrics and grouped_metrics results: as_rows() and to_csv(path)."""
import csv
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, grouped_metrics

OBS = [3.0, 4.0, 8.0, 10.0]
PRED = [2.0, 5.0, 9.0, 7.0]


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def _same_number(text, value):
    """True when the CSV text reads back as exactly the value, NaN included."""
    number = float(text)
    return (math.isnan(number) and math.isnan(value)) or number == value


def _data(n=60, seed=3):
    rng = np.random.default_rng(seed)
    obs = rng.uniform(1.0, 5.0, n)
    return obs + rng.normal(0.0, 0.5, n), obs


def test_the_example_file_has_the_columns_of_the_printout(tmp_path):
    path = tmp_path / "scores.csv"
    ErrorMetrics(PRED, OBS).get_metrics(["MAE", "MB"]).to_csv(path)
    assert _read(path) == [
        ["metric", "value", "perfect", "meaning"],
        ["MAE", "1.5", "0", "Mean Absolute Error"],
        ["MB", "-0.5", "0", "Mean Bias"],
    ]


def test_a_tuple_metric_gives_one_row_per_component_named_like_its_interval_key(tmp_path):
    result = ErrorMetrics(PRED, OBS).get_metrics(["KGE", "KGE[2]"])
    path = tmp_path / "kge.csv"
    result.to_csv(path)
    rows = _read(path)
    assert [r[0] for r in rows[1:]] == ["KGE[0]", "KGE[1]", "KGE[2]", "KGE[3]", "KGE[2]"]
    assert [r[3] for r in rows[1:]] == ["Kling-Gupta Efficiency (2009 version)", "Pearson correlation",
                                        "ratio of standard deviations", "ratio of means",
                                        "ratio of standard deviations"]
    assert [r[2] for r in rows[1:]] == ["1"] * 5
    expected = list(result["KGE"]) + [result["KGE[2]"]]
    assert all(_same_number(r[1], v) for r, v in zip(rows[1:], expected))


def test_every_value_of_all_metrics_reads_back_bit_for_bit(tmp_path):
    pred, obs = _data(50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics(pred, obs).all_metrics()
    path = tmp_path / "all.csv"
    result.to_csv(path)
    rows = _read(path)[1:]
    expected = []
    for key, value in result.items():
        if isinstance(value, (tuple, list)):
            expected += [(f"{key}[{i}]", v) for i, v in enumerate(value)]
        else:
            expected.append((key, value))
    assert [r[0] for r in rows] == [name for name, _ in expected]
    assert all(_same_number(r[1], v) for r, (_, v) in zip(rows, expected))
    assert any(r[1] == "nan" for r in rows) == any(math.isnan(v) for _, v in expected)


def test_intervals_add_low_high_and_n_undefined_after_value(tmp_path):
    pred, obs = _data()
    result = ErrorMetrics(pred, obs).get_metrics(["RMSE", "KGE"], ci=0.9, n_boot=200, seed=1)
    path = tmp_path / "ci.csv"
    result.to_csv(path)
    rows = _read(path)
    assert rows[0] == ["metric", "value", "low", "high", "n_undefined", "perfect", "meaning"]
    assert len(rows) == 1 + 1 + 4
    for row in rows[1:]:
        interval = result.intervals[row[0]]
        assert _same_number(row[2], interval.low) and _same_number(row[3], interval.high)
        assert int(row[4]) == interval.n_undefined
    assert float(rows[1][2]) < result["RMSE"] < float(rows[1][3])


def test_a_nan_value_is_written_as_nan(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics([-1.0, -2.0], [-1.5, -2.5]).get_metrics(["MSA", "MAE"])
    path = tmp_path / "nan.csv"
    result.to_csv(path)
    assert [r[:2] for r in _read(path)[1:]] == [["MSA", "nan"], ["MAE", "0.5"]]


def test_round_factor_values_are_written_as_rounded(tmp_path):
    result = ErrorMetrics(PRED, OBS).get_metrics(["RMSE", "MSA"], round_factor=3)
    path = tmp_path / "rounded.csv"
    result.to_csv(path)
    assert [r[1] for r in _read(path)[1:]] == ["1.732", "33.631"]


def test_an_empty_result_writes_only_the_header(tmp_path):
    path = tmp_path / "empty.csv"
    ErrorMetrics(PRED, OBS).get_metrics([]).to_csv(path)
    assert _read(path) == [["metric", "value", "perfect", "meaning"]]


def test_a_string_path_works_and_as_rows_holds_python_numbers(tmp_path):
    result = ErrorMetrics(PRED, OBS).get_metrics(["MAE"])
    result.to_csv(str(tmp_path / "plain.csv"))
    assert _read(tmp_path / "plain.csv")[1][:2] == ["MAE", "1.5"]
    assert type(result.as_rows()[1][1]) is float


def test_grouped_summary_file_adds_the_summary_column(tmp_path):
    pred, obs = _data()
    groups = np.repeat(["a", "b", "c"], 20)
    result = grouped_metrics(pred, obs, ["RMSE", "KGE[2]"], groups, summary=("quantile", 0.9))
    path = tmp_path / "summary.csv"
    result.to_csv(path)
    rows = _read(path)
    assert rows[0] == ["metric", "value", "perfect", "meaning", "summary"]
    assert [r[0] for r in rows[1:]] == ["RMSE", "KGE[2]"]
    assert [r[4] for r in rows[1:]] == ['("quantile", 0.9)'] * 2
    assert _same_number(rows[1][1], result["RMSE"]) and _same_number(rows[2][1], result["KGE[2]"])
    std = result.summarize("std")
    std.to_csv(path)
    assert [r[2] for r in _read(path)[1:]] == ["0", "0"]   # the perfect value of a spread is 0
    assert [r[4] for r in _read(path)[1:]] == ["std", "std"]

    def worst_two(values, weights):
        return float(np.sort(values)[-2])

    assert result.summarize(worst_two).as_rows()[1][4] == "worst_two"


def test_grouped_per_group_file_matches_the_per_group_scores(tmp_path):
    pred, obs = _data(90)
    groups = np.repeat(["b,c", 'say "hi"', "Zürich"], 30)   # a comma, quotes and a non-ASCII letter
    weights = np.random.default_rng(5).uniform(0.5, 2.0, 90)
    result = grouped_metrics(pred, obs, ["RMSE", "KGE"], groups, point_weights=weights)
    path = tmp_path / "groups.csv"
    result.to_csv(path, per_group=True)
    rows = _read(path)
    assert rows[0] == ["group", "weight", "RMSE", "KGE[0]", "KGE[1]", "KGE[2]", "KGE[3]"]
    assert [r[0] for r in rows[1:]] == [str(label) for label in result.group_labels]
    for g, row in enumerate(rows[1:]):
        assert _same_number(row[1], result.group_weights[g])
        assert _same_number(row[2], result.per_group["RMSE"][g])
        assert all(_same_number(row[3 + i], result.per_group["KGE"][g, i]) for i in range(4))


def test_per_group_labels_keep_their_type_and_datetimes_become_iso_text():
    pred, obs = _data(40)
    numbers = grouped_metrics(pred, obs, ["MAE"], np.repeat([3, 7], 20)).as_rows(per_group=True)
    assert [row[0] for row in numbers[1:]] == [3, 7] and all(type(row[0]) is int for row in numbers[1:])
    times = np.repeat(np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"), 20)
    stamped = grouped_metrics(pred, obs, ["MAE"], times).as_rows(per_group=True)
    assert [row[0] for row in stamped[1:]] == ["2020-01-01T00:00:00.000000000", "2020-01-02T00:00:00.000000000"]


def test_a_list_of_python_datetimes_is_written_with_str(tmp_path):
    import datetime
    pred, obs = _data(40)
    days = [datetime.datetime(2020, 1, 1)] * 20 + [datetime.datetime(2020, 1, 2)] * 20
    result = grouped_metrics(pred, obs, ["MAE"], days)
    assert result.as_rows(per_group=True)[1][0] == datetime.datetime(2020, 1, 1)
    path = tmp_path / "days.csv"
    result.to_csv(path, per_group=True)
    assert [row[0] for row in _read(path)[1:]] == ["2020-01-01 00:00:00", "2020-01-02 00:00:00"]


def test_grouped_intervals_appear_in_the_summary_file(tmp_path):
    pred, obs = _data(120)
    groups = np.repeat(np.arange(12), 10)
    result = grouped_metrics(pred, obs, ["MAE"], groups, ci=0.9, n_boot=100, seed=2)
    path = Path(tmp_path) / "grouped_ci.csv"
    result.to_csv(path)
    rows = _read(path)
    assert rows[0] == ["metric", "value", "low", "high", "n_undefined", "perfect", "meaning", "summary"]
    interval = result.intervals["MAE"]
    assert _same_number(rows[1][2], interval.low) and _same_number(rows[1][3], interval.high)
    assert math.isfinite(interval.low) and rows[1][7] == "mean"


# ---- the perfect and meaning cells are those of the printout ----

from error_metrics._report import _rows  # noqa: E402  (the printout's own rows)

KEYS = ["MAE", "MSA", "KGE", "KGE[0]", "KGE[2]", "DE", "DE[0]", "NSEdecomposition", "NSEdecomposition[0]",
        "PeakTiming", "PeakTiming[0]", "PeakTiming[1]", "EventScores", "EventScores[0]"]
PARAMS = {"EventScores": {"threshold": 3.0}}


def _printout_cells(result):
    """(perfect, meaning) of every printout row that shows a value, in order. A tuple metric whose first
    component is not an overall score has a heading row without a value, which the CSV does not have."""
    return [(row[4], row[5]) for row in _rows(result) if row[2] is not None]


def _csv_cells(result):
    header, *rows = result.as_rows()
    perfect, meaning = header.index("perfect"), header.index("meaning")
    return [(row[perfect], row[meaning]) for row in rows]


def _peaky_data(n=120):
    t = np.arange(n)
    obs = 3 + np.sin(t / 3.0)
    return obs + 0.3 * np.sin(t / 3.0 + 0.4) + 0.05 * np.cos(t), obs


def test_perfect_and_meaning_cells_match_the_printout_for_every_kind_of_key():
    pred, obs = _peaky_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics = ErrorMetrics(pred, obs)
        results = [metrics.get_metrics(KEYS, params=PARAMS),
                   metrics.get_metrics(KEYS, params=PARAMS, ci=0.9, n_boot=50, seed=0),
                   metrics.all_metrics(params=PARAMS)]
    for result in results:
        assert _csv_cells(result) == _printout_cells(result)


@pytest.mark.parametrize("summary", ["mean", "median", "std", "iqr", "worst", ("quantile", 0.9),
                                     ("share_within", 2.0), "rms"])
def test_grouped_perfect_and_meaning_cells_match_the_printout(summary):
    pred, obs = _peaky_data()
    groups = np.repeat(["a", "b", "c", "d"], 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = grouped_metrics(pred, obs, ["MAE", "KGE", "KGE[0]", "MSA"], groups, summary=summary)
    assert _csv_cells(result) == _printout_cells(result)


def test_a_count_component_has_no_perfect_value_and_no_interval(tmp_path):
    pred, obs = _peaky_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics(pred, obs).get_metrics(["PeakTiming"], ci=0.9, n_boot=50, seed=0)
    path = tmp_path / "peaks.csv"
    result.to_csv(path)
    rows = {row[0]: row for row in _read(path)[1:]}
    assert "PeakTiming[1]" not in result.intervals
    assert rows["PeakTiming[1]"][2:6] == ["", "", "", "none"]       # no interval, no perfect value
    assert int(rows["PeakTiming[1]"][1]) == result["PeakTiming"][1]  # the count is written as an integer
    assert _same_number(rows["PeakTiming[0]"][2], result.intervals["PeakTiming[0]"].low)
