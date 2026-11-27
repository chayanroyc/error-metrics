"""Style checks for MetricWarning text (short plain sentences, ASD-STE100 structure)."""
import os
import re
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning

_RNG = np.random.default_rng(1)
_VARYING = _RNG.uniform(1, 10, 20)

CASES = {
    "perfect_flat": (np.full(20, 5.0), np.full(20, 5.0)),
    "flat_obs_one_miss": (np.r_[np.full(19, 5.0), 6.0], np.full(20, 5.0)),
    "all_zero_obs": (_VARYING, np.zeros(20)),
    "negative": (-_VARYING, _VARYING.copy()),
    "single_point": ([1.0], [2.0]),
    "interior_nan_gaps": (np.r_[1.0, np.nan, 3.0, 2.0, np.nan, 5.0], np.r_[2.0, 2.0, 4.0, np.nan, 1.0, 3.0]),
    "huge": (np.r_[1e200, 2e200, 3e200], np.r_[2e200, 1e200, 4e200]),
    "gmb_partial": (np.r_[2.0, 0.0, -3.0, 4.0], np.r_[1.0, 4.0, 2.0, 3.0]),
    "gmb_none": (np.r_[0.0, -1.0], np.r_[1.0, 2.0]),
    "single_point_many_causes": ([-1e200], [0.0]),
    "four_causes": ([5.0, 5.0], [-1e200, 1e200]),
}

_MAX_WORDS = 20
_EXTERNAL = re.compile(r"(because of an? \w+:|NumPy says:).*", re.DOTALL)


def _collect(case):
    pred, obs = CASES[case]
    messages = []
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            em = ErrorMetrics(pred, obs)
        except ValueError:
            return messages
        names = sorted(MetricRegistry.get_all_metrics())
        em.get_metrics(names)
        for name in names:
            try:
                MetricRegistry.get_metric(name).function(em)
            except Exception:
                pass
    for item in caught:
        if issubclass(item.category, MetricWarning) or "is NaN" in str(item.message):
            messages.append(str(item.message))
    return messages


def _all_messages():
    out = []
    for case in CASES:
        out.extend(_collect(case))
    return out


def _check(message):
    assert message.strip(), "empty warning"
    text = _EXTERNAL.sub("", message)
    assert ";" not in text, message
    assert "(s)" not in text, message
    assert not re.search(r"\w'\w", text), message
    assert "np.float64(" not in message, message
    for sentence in re.split(r"(?<=\.)\s+", text.strip()):
        assert len(sentence.split()) <= _MAX_WORDS, sentence


@pytest.mark.parametrize("case", sorted(CASES))
def test_warnings_follow_style_rules(case):
    for message in _collect(case):
        _check(message)


def test_some_warnings_are_collected():
    messages = _all_messages()
    assert messages
    assert all(m.strip() for m in messages)
    dump = os.environ.get("ERROR_METRICS_DUMP_WARNINGS")
    if dump:
        with open(dump, "w") as handle:
            handle.write("\n".join(sorted(set(messages))) + "\n")


def test_singular_and_plural_counts():
    messages = _all_messages()
    assert not any(re.search(r"\b1 points\b", m) for m in messages)
    assert any("1 point " in m for m in messages)


def test_exception_text_has_article_and_no_double_period():
    from error_metrics.core import _because_of, _bin_edges, _Undefined

    assert _because_of(OverflowError("too big.")) == "of an OverflowError: too big"
    assert _because_of(ZeroDivisionError("boom")) == "of a ZeroDivisionError: boom"
    with pytest.raises(_Undefined) as info:
        _bin_edges(np.array([-1.7e308, 1.7e308]), 10)
    _check(f"X is NaN because {info.value.reason}.")


def test_get_metrics_exception_warning_style():
    name = "__style_boom__"
    MetricRegistry.register("Boom", name)(lambda self: (_ for _ in ()).throw(KeyError("k")))
    try:
        with pytest.warns(UserWarning) as record:
            ErrorMetrics([1.0, 2.0], [2.0, 1.0]).get_metrics([name])
    finally:
        MetricRegistry._metrics.pop(name, None)
    assert str(record[0].message) == f"{name} is NaN because of a KeyError: 'k'"


def test_inner_gap_sentence_only_for_interior_gaps():
    gap = "Inner gaps make the time steps uneven."
    cases = {
        "leading": ([np.nan, 1.0, 2.0, 3.0], [9.0, 1.0, 3.0, 2.0]),
        "trailing": ([1.0, 2.0, 3.0, np.nan], [1.0, 3.0, 2.0, 9.0]),
        "interior": ([1.0, np.nan, 2.0, 3.0], [1.0, 9.0, 3.0, 2.0]),
    }
    for name, (pred, obs) in cases.items():
        em = ErrorMetrics(pred, obs)
        for method in ("mean_absolute_scaled_error", "trend_accuracy",
                       "prediction_of_change_in_direction"):
            with pytest.warns(MetricWarning) as record:
                getattr(em, method)()
            text = " ".join(str(w.message) for w in record)
            assert "skipped 1 point with NaN or infinite values." in text
            assert (gap in text) == (name == "interior"), (name, method, text)
