"""MetricResult (the return value of get_metrics): dict behaviour, table layout, HTML, component labels, MetricInfo repr."""
import copy
import json
import pickle
import re
import warnings

import numpy as np
import pytest

from error_metrics import (
    ErrorMetrics, MetricInfo, MetricRegistry, MetricResult, MetricWarning, error_sources, rank_table)
from error_metrics._text import _number
from error_metrics.core import NO_IDEAL, _MetricFacts, _spec, _validate_facts

OBS = [1, 2, 3, 5]
PRED = [1.5, 2, 2.5, 4]
SAMPLE = ["MB", "MAE", "KGE", "SMAdecomposition[0]"]
_RNG = np.random.default_rng(3)
_O = _RNG.gamma(4.0, 2.0, 80)
_P = _O * 1.1 + _RNG.normal(0, 0.5, 80)
TUPLE_METRICS = sorted(a for a in MetricRegistry.get_all_metrics() if isinstance(_spec(a).best, tuple)
                       or _spec(a).nan_length is not None)


@pytest.fixture
def em():
    return ErrorMetrics(PRED, OBS)


def lines(result):
    return repr(result).splitlines()


def row(result, name):
    return next(ln for ln in lines(result) if ln.split()[:1] == [name] or ln.strip().split()[:1] == [name])


# ---- it is still a dict ---------------------------------------------------------------------

def test_result_is_a_dict_with_unchanged_values(em):
    names = ["MB", "MAE", "KGE", "MEAN", "SMAdecomposition[0]"]
    result = em.get_metrics(names)
    assert isinstance(result, dict) and isinstance(result, MetricResult)
    assert list(result) == names and len(result) == 5
    assert result["MAE"] == float(em.mean_absolute_error())
    assert result["KGE"] == em.kling_gupta_efficiency()
    assert type(result["MAE"]) is float and type(result["KGE"]) is tuple
    assert result == dict(result) and dict(result) == result
    assert list(result.items()) == list(dict(result).items())
    assert em.all_metrics.__annotations__["return"] is MetricResult


def test_json_pickle_and_copy_work(em):
    result = em.get_metrics(SAMPLE, round_factor=4)
    assert json.loads(json.dumps(dict(result))) == json.loads(json.dumps(result))
    assert json.loads(json.dumps(dict(result)))["MB"] == -0.25
    for clone in (pickle.loads(pickle.dumps(result)), copy.copy(result), copy.deepcopy(result)):
        assert type(clone) is MetricResult and clone == result
        assert repr(clone) == repr(result)
    assert type(result.copy()) is dict


def test_round_factor_still_rounds_the_values(em):
    full = em.get_metrics(["RMSE", "KGE"])
    rounded = em.get_metrics(["RMSE", "KGE"], round_factor=2)
    assert rounded["RMSE"] == round(full["RMSE"], 2)
    assert rounded["KGE"] == tuple(round(v, 2) for v in full["KGE"])
    assert full["RMSE"] != rounded["RMSE"]


def test_all_metrics_returns_a_metric_result(em):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ErrorMetrics(_P, _O).all_metrics(params={"EventScores": {"threshold": 8.0}, "ClassScores": {"threshold": 8.0},
                                                       "DiagRatios": {"threshold": 8.0}, "PinballLoss": {"alpha": 0.9}})
    assert type(result) is MetricResult
    assert len(result) == len(MetricRegistry.get_all_metrics())
    assert all(len(ln) <= 100 for ln in lines(result))


# ---- layout ---------------------------------------------------------------------------------

def test_printout_of_the_sample(em):
    expected = "\n".join([
        "metric               value  perfect  meaning",
        "MB                   -0.25  0        Mean Bias",
        "MAE                   0.50  0        Mean Absolute Error",
        "KGE                   0.62  1        Kling-Gupta Efficiency (2009 version)",
        "  r                   0.99  1          Pearson correlation",
        "  alpha               0.63  1          ratio of standard deviations",
        "  beta                0.91  1          ratio of means",
        "SMAdecomposition[0]   0.63  1        slope of the SMA line",
    ])
    assert repr(em.get_metrics(SAMPLE)) == expected
    assert str(em.get_metrics(SAMPLE)) == expected


def test_decimals_follow_round_factor(em):
    assert row(em.get_metrics(["MB"]), "MB").split()[1] == "-0.25"
    assert row(em.get_metrics(["KGE"], round_factor=3), "KGE").split()[1] == "0.621"
    assert row(em.get_metrics(["KGE"], round_factor=0), "KGE").split()[1] == "1"
    assert "-0.00" not in repr(ErrorMetrics([1.0, 2.0, 3.001], [1.0, 2.0, 3.0]).get_metrics(["MB"]))


def test_tuple_with_an_overall_score_shows_it_on_the_metric_row(em):
    text = lines(em.get_metrics(["KGEdp"]))
    assert text[1].split()[:3] == ["KGEdp", f"{em.get_metrics(['KGEdp'])['KGEdp'][0]:.2f}", "1"]
    assert [ln.split()[0] for ln in text[2:]] == ["r", "alpha", "beta_n"]
    assert all(ln.startswith("  ") for ln in text[2:])
    assert text[4].split()[2] == "0"          # beta_n has ideal 0


def test_tuple_without_an_overall_score_has_a_header_row_and_every_component(em):
    text = lines(em.get_metrics(["SMAdecomposition"]))
    assert text[1].split()[0] == "SMAdecomposition" and text[1].split()[1] == "SMA"   # no value on the header
    assert [ln.split()[0] for ln in text[2:]] == ["slope", "intercept", "MSE", "MLA", "MLP", "PLA", "PLP"]
    mean = lines(em.get_metrics(["MEAN"]))
    assert [ln.split()[:3] for ln in mean[2:]] == [["obs", "2.75", "none"], ["pred", "2.50", "none"]]


def test_component_key_is_one_row_with_the_component_meaning(em):
    result = em.get_metrics(["KGE[2]", "SMAdecomposition[0]", "SMAdecomposition[1]"])
    text = lines(result)
    assert len(text) == 4
    assert text[1].split()[0] == "KGE[2]" and text[1].endswith("ratio of standard deviations")
    assert text[2].endswith("slope of the SMA line") and text[2].split()[2] == "1"
    assert text[3].endswith("intercept of the SMA line") and text[3].split()[2] == "0"


def test_per_bin_and_count_components(em):
    quantile = lines(ErrorMetrics(_P, _O).get_metrics(["QuantileDecomposition"], params={"QuantileDecomposition": {"n_bins": 6}}))
    assert [ln.split()[0] for ln in quantile[2:]] == [f"share_{k}" for k in range(1, 7)]
    assert all(ln.split()[2] == "0" for ln in quantile[1:])
    peak = lines(ErrorMetrics(_P, _O).get_metrics(["PeakTiming"]))
    count = peak[2].split()
    assert count[:2] == ["peaks", "used"] and re.fullmatch(r"\d+", count[2]) and count[3] == "none"


def test_nan_prints_as_nan_with_a_note():
    constant = ErrorMetrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    with pytest.warns(MetricWarning):
        result = constant.get_metrics(["R", "KGE"])
    text = lines(result)
    assert text[1].split()[:2] == ["R", "nan"]
    assert text[2].split()[:2] == ["KGE", "nan"] and "nan" in text[3]
    assert text[-1].startswith("nan means") and "MetricWarning" in text[-1]
    assert "nan means" not in repr(ErrorMetrics(PRED, OBS).get_metrics(["MAE"]))


def test_huge_and_tiny_values_use_the_compact_format():
    result = MetricResult({"MAE": 1.2345678e12, "MB": 3.4567e-5, "RMSE": -2.0e-9, "R": 0.0, "SD": -0.0})
    values = {ln.split()[0]: ln.split()[1] for ln in lines(result)[1:]}
    assert values == {"MAE": "1.235e+12", "MB": "3.457e-05", "RMSE": "-2e-09", "R": "0.00", "SD": "0.00"}
    assert _number(float("inf")) == "inf" and _number(float("-inf")) == "-inf"
    assert _number(123456.789) == "123456.79" and _number(1e6) == "1e+06"
    assert _number(0.004, 3) == "0.004" and _number(0.0004, 3) == "0.0004"
    assert _number(7) == "7" and _number(np.int64(7)) == "7" and _number(True) == "True"
    assert _number(np.float32(0.5)) == "0.50"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_long_meanings_are_shortened_to_the_width():
    text = lines(ErrorMetrics(_P, _O).get_metrics(["PeakTiming", "KSdecomposition", "EventScores"],
                                                  params={"EventScores": {"threshold": 8.0}}))
    assert max(map(len, text)) <= 100
    assert any(ln.endswith("…") for ln in text)
    assert not any("(Kratzert" in ln for ln in text)      # a trailing citation goes first


def test_the_table_never_raises(em):
    assert repr(MetricResult()) == "{}" and MetricResult()._repr_html_() == "<pre>{}</pre>"
    odd = MetricResult({"NOPE": 1.5, "NOPE[1]": 2.0, "KGE[9]": 3.0, "MAE": 1, "MB": True, "KGE": (1.0, 2.0),
                        "SMAdecomposition": (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), "EMPTY": ()})
    text = repr(odd)
    assert "[1]" in text and "NOPE" in text and "True" in text
    assert MetricResult({1: 2.0}).__repr__().splitlines()[1].startswith("1")
    assert odd._repr_html_().startswith("<div")


def test_a_custom_metric_without_facts_prints_with_plain_labels():
    @MetricRegistry.register("Pair", "PAIRX", "A custom pair metric")
    def pair(self):
        return (1.0, 2.0)
    try:
        text = lines(ErrorMetrics(PRED, OBS).get_metrics(["PAIRX"]))
        assert text[1].split() == ["PAIRX", "A", "custom", "pair", "metric"]
        assert text[2].split()[:3] == ["[0]", "1.00", "none"] and text[3].split()[:3] == ["[1]", "2.00", "none"]
    finally:
        MetricRegistry._unregister("PAIRX")


# ---- HTML -----------------------------------------------------------------------------------

def test_html_has_the_same_rows_and_escapes_names(em):
    html = em.get_metrics(SAMPLE)._repr_html_()
    assert html.count("<tr>") == 1 + 7 and "<th style='text-align:left'>metric</th>" in html
    assert "<td style='text-align:left'>KGE</td>" in html and ">ratio of means<" in html and ">-0.25<" in html
    hostile = MetricResult({"<script>x</script>&": 1.0, "KGE": (1.0, "a<b", 1.0, 1.0)})
    out = hostile._repr_html_()
    assert "<script>" not in out and "&lt;script&gt;x&lt;/script&gt;&amp;" in out and "a&lt;b" in out
    nan = MetricResult({"MAE": float("nan")})._repr_html_()
    assert ">nan<" in nan and "MetricWarning" in nan


# ---- component labels -----------------------------------------------------------------------

@pytest.mark.parametrize("abbr", TUPLE_METRICS)
def test_every_tuple_metric_declares_labels_that_match_its_docstring_and_result(abbr):
    facts = _spec(abbr)
    assert facts.components, abbr
    doc = MetricRegistry.get_metric(abbr).function.__doc__
    returns = next((ln.strip() for ln in doc.splitlines() if ln.strip().startswith("Returns:")), "")
    inside = re.search(r"\((.*)\)", returns)
    tokens = [t.strip() for t in inside.group(1).split(", ")] if inside else []
    formula = " ".join(ln for ln in doc.splitlines() if ln.strip().startswith("Formula:"))
    for name, meaning in facts.components:
        name = name.replace("{k}", "1")
        if tokens:
            # exact entry of the Returns tuple, or (for a long entry such as "number of peaks used") a part of it
            assert name in tokens or any(name in t and len(name) >= 4 for t in tokens), (abbr, name, tokens)
        else:
            assert name in formula, (abbr, name)
        assert meaning.strip(), (abbr, name)
    kwargs = {abbr: {"threshold": 8.0}} if abbr in ("EventScores", "ClassScores", "DiagRatios") else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = ErrorMetrics(_P, _O).get_metrics([abbr], params=kwargs)[abbr]
    if facts.per_bin_default is None:
        assert len(value) == len(facts.components)
    else:
        assert len(value) == facts.per_bin_default + 1


def test_scalar_metrics_have_no_labels():
    assert all(_spec(a).components is None for a in MetricRegistry.get_all_metrics() if a not in TUPLE_METRICS)


@pytest.mark.parametrize("changes, match", [
    ({"best": (0.0, 0.0), "overall_first": True, "components": (("a", "x"),)}, "has 1 pairs but the result has 2"),
    ({"best": (0.0, 0.0), "overall_first": True, "components": (("a", "x"), ("", "y"))}, "pairs of text"),
    ({"best": (0.0, 0.0), "overall_first": True, "components": (("a", "x"), ("b",))}, "pairs of text"),
    ({"best": 0.0, "components": (("a", "x"),)}, "only applies to a tuple metric"),
    ({"best": NO_IDEAL, "components": (("a", "x"),)}, "only applies to a tuple metric"),
    ({"best": (0.0,) * 5, "overall_first": True, "per_bin_default": 4,
      "components": (("a", "x"), ("b", "y"))}, "second with a name that holds"),
])
def test_validation_rejects_bad_components(changes, match):
    with pytest.raises(ValueError, match=match):
        _validate_facts({"BROKEN": _MetricFacts(**changes)}, {})


# ---- MetricInfo -----------------------------------------------------------------------------

def test_metric_info_repr_is_one_readable_line():
    assert repr(MetricRegistry.get_metric("MAE")) == "MetricInfo(MAE, 'Mean Absolute Error', method=mean_absolute_error, perfect=0)"
    kge = repr(MetricRegistry.get_metric("KGE"))
    assert kge == "MetricInfo(KGE, 'Kling-Gupta Efficiency', method=kling_gupta_efficiency, perfect=(1, 1, 1, 1))"
    assert "perfect=none" in repr(MetricRegistry.get_metric("IQR"))
    assert "perfect=(0, none)" in repr(MetricRegistry.get_metric("PeakTiming"))
    assert all("\n" not in repr(i) and "0x" not in repr(i) for i in MetricRegistry.get_all_metrics().values())


def test_metric_info_keeps_its_fields_and_survives_an_unknown_abbreviation():
    info = MetricInfo(name="X <y>", function=len, description="d & e", abbreviation="NOPE")
    assert (info.name, info.function, info.description, info.abbreviation) == ("X <y>", len, "d & e", "NOPE")
    assert repr(info) == "MetricInfo(NOPE, 'X <y>', method=len, perfect=none)"
    html = info._repr_html_()
    assert "X &lt;y&gt;" in html and "d &amp; e" in html and "components" not in html


def test_metric_info_html_lists_the_components():
    html = MetricRegistry.get_metric("KGE")._repr_html_()
    assert "Kling-Gupta Efficiency (2009 version)" in html and ">ratio of standard deviations<" in html
    assert html.count("<tr>") == 5 + 1 + 4
    quantile = MetricRegistry.get_metric("QuantileDecomposition")._repr_html_()
    assert "share_1" in quantile and "share_{k}" not in quantile


def test_keyword_construction_long_descriptions_and_huge_round_factor():
    assert MetricResult(MB=1.0, MAE=2.0) == {"MB": 1.0, "MAE": 2.0}

    @MetricRegistry.register("Multi", "MULTIX", "first line\nsecond   line")
    def multi(self):
        return 1.0
    try:
        text = lines(ErrorMetrics(PRED, OBS).get_metrics(["MULTIX"]))
        assert len(text) == 2 and text[1].endswith("first line second line")
    finally:
        MetricRegistry._unregister("MULTIX")
    wide = lines(ErrorMetrics(PRED, OBS).get_metrics(["KGE"], round_factor=400))
    assert max(map(len, wide)) <= 120


# ---- alignment of the notebook tables -------------------------------------------------------

def _html_rows(html):
    """[[(tag, style, text)]] of every table row in ``html``."""
    cell = re.compile(r"<(t[hd])(?: style='([^']*)')?>(.*?)</t[hd]>")
    return [cell.findall(row) for row in re.findall(r"<tr>(.*?)</tr>", html)]


def _notebook_tables(em):
    table = {"A": {"RMSE": 1.0, "R": 0.9}, "B": {"RMSE": 2.0, "R": 0.8}, "C": {"RMSE": 3.0, "R": 0.95}}
    ranking = rank_table(table)
    return {
        "metrics": em.get_metrics(SAMPLE)._repr_html_(),
        "metric": MetricRegistry.get_metric("KGE")._repr_html_(),
        "ranking": ranking._repr_html_(),
        "grid": ranking.rank_grid()._repr_html_(),
        "error sources": error_sources(np.arange(50.0) + 1, np.arange(50.0))._repr_html_(),
    }


@pytest.mark.parametrize("name", ["metrics", "metric", "ranking", "grid", "error sources"])
def test_every_cell_of_a_notebook_table_sets_its_side(em, name):
    """Jupyter moves a cell without a side of its own to the right."""
    head = None
    for row in _html_rows(_notebook_tables(em)[name]):
        sides = [re.findall(r"text-align:(left|right)", style) for _, style, _ in row]
        assert row and all(len(side) == 1 for side in sides), row
        if all(tag == "th" for tag, _, _ in row):
            head = sides
        elif head is not None:
            assert sides == head, row  # a column is on the same side as its heading


def test_notebook_table_has_text_left_numbers_right_and_indented_components(em):
    rows = {row[0][2]: row for row in _html_rows(em.get_metrics(["KGE"])._repr_html_())}
    assert ["left" in style for _, style, _ in rows["KGE"]] == [True, False, True, True]
    assert "padding-left" not in rows["KGE"][0][1]
    for name in ("r", "alpha", "beta"):
        assert all("text-align:left" in rows[name][i][1] and "padding-left:1.5em" in rows[name][i][1] for i in (0, 3))
