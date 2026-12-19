"""Tests for the domain warnings: out-of-domain data keeps the formula's number plus a MetricWarning."""
import re
import warnings

import numpy as np
import pytest

from _metric_probe_kwargs import required_kwargs
from error_metrics import ErrorMetrics, MetricRegistry, MetricWarning
from error_metrics.core import _DOMAIN_NOTES

VARYING = np.random.default_rng(7).uniform(1, 10, 20)

NEG_TEXT = {
    "FB": "FB got negative values. FB is meant for values of 0 or more, where it lies in [-2, 2].",
    "FBCH": "FBCH got negative values. FBCH is meant for values of 0 or more, where it lies in [-2, 2].",
    "FAE": "FAE got negative values. FAE is meant for values of 0 or more, where it lies in [0, 2].",
    "FAC2": "FAC2 got negative values. FAC2 is meant for values of 0 or more.",
    "FoM": "FoM got negative values. FoM is meant for values of 0 or more, where it lies in [0, 100].",
    "KLD": "KLD got negative values. KLD uses their absolute values, so the signs are lost.",
}
SKIP_ABBRS = ("MAPE", "RE", "MNAE", "MPE", "MNB", "MSPE", "RMSPE")


def _run(abbr, pred, obs, **kwargs):
    em = ErrorMetrics(pred, obs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = MetricRegistry.get_metric(abbr).function(em, **kwargs)
    return value, [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]


def _run_silent(abbr, pred, obs, **kwargs):
    em = ErrorMetrics(pred, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MetricRegistry.get_metric(abbr).function(em, **kwargs)


def _only(messages, text):
    assert messages == [text]


def test_table_names_exactly_the_approved_metrics():
    assert set(_DOMAIN_NOTES) == set(NEG_TEXT) | {"NMSE", "RMSD", "MAD", "SD", "SUSE", "PHI", "QuantileDecomposition", "DE", "MRAE", "MdAPE", *SKIP_ABBRS}


# Negative values: FB, FAE, FAC2, FoM, KLD.
@pytest.mark.parametrize("abbr", sorted(NEG_TEXT))
def test_negative_values_warn_and_keep_the_value(abbr):
    pred, obs = np.r_[1.0, 2.0, -0.5, 4.0], np.r_[2.0, 2.5, -1.0, 3.0]
    value, messages = _run(abbr, pred, obs)
    _only(messages, NEG_TEXT[abbr])
    assert value == _run_silent(abbr, pred, obs)


@pytest.mark.parametrize("abbr", sorted(NEG_TEXT))
def test_negative_prediction_only_also_warns(abbr):
    _, messages = _run(abbr, np.r_[-0.5, 2.0, 3.0], np.r_[1.0, 2.0, 4.0])
    assert NEG_TEXT[abbr] in messages


@pytest.mark.parametrize("abbr", sorted(NEG_TEXT))
def test_non_negative_values_do_not_warn(abbr):
    _, messages = _run(abbr, VARYING * 1.1, VARYING)
    assert messages == []
    _, messages = _run(abbr, np.r_[0.0, 2.0, 3.0], np.r_[0.0, 3.0, 2.0])
    assert messages == []


@pytest.mark.parametrize("abbr", sorted(NEG_TEXT))
def test_perfect_forecast_with_negative_values_has_no_domain_warning(abbr):
    _, messages = _run(abbr, np.r_[-1.0, 2.0, 3.0], np.r_[-1.0, 2.0, 3.0])
    assert messages == []


def test_fb_worked_example_from_the_changelog():
    value, messages = _run("FB", [-0.5], [1.0])
    assert value == -6.0
    _only(messages, NEG_TEXT["FB"])


def test_fb_and_fae_give_one_warning_only_when_mixed_signs_make_them_nan():
    for abbr in ("FB", "FAE"):
        value, messages = _run(abbr, np.r_[-1.0, -2.0], np.r_[1.0, 2.0])
        assert np.isnan(value)
        assert len(messages) == 1
        assert "is NaN" in messages[0]


def test_fb_fae_match_numpy_reference():
    pred, obs = np.r_[1.0, 2.0, -0.5, 4.0], np.r_[2.0, 2.5, -1.0, 3.0]
    assert _run("FB", pred, obs)[0] == pytest.approx(2 * np.mean((pred - obs) / (pred + obs)))
    assert _run("FAE", pred, obs)[0] == pytest.approx(2 * np.mean(np.abs(pred - obs) / (pred + obs)))


def test_fac2_zeros_keep_their_rule_without_warning():
    value, messages = _run("FAC2", np.r_[0.0, 1.0, 2.0], np.r_[0.0, 0.0, 2.0])
    assert messages == []
    assert value == pytest.approx(2 / 3)


# Opposite-sign means: NMSE.
def test_nmse_opposite_sign_means_warn_and_keep_the_value():
    pred, obs = -VARYING, VARYING.copy()
    value, messages = _run("NMSE", pred, obs)
    _only(messages, "NMSE is negative because the prediction and observation means have opposite signs.")
    assert value < 0
    assert value == pytest.approx(np.mean((obs - pred) ** 2) / (pred.mean() * obs.mean()))
    assert value == _run_silent("NMSE", pred, obs)


def test_nmse_same_sign_and_perfect_do_not_warn():
    assert _run("NMSE", VARYING * 1.1, VARYING)[1] == []
    assert _run("NMSE", -VARYING * 1.1, -VARYING)[1] == []
    assert _run("NMSE", -VARYING, -VARYING)[1] == []


# Negative observation mean: RMSD, MAD, SD.
@pytest.mark.parametrize("abbr", ["RMSD", "MAD", "SD"])
def test_negative_observation_mean_warns_and_keeps_the_value(abbr):
    obs = -VARYING
    pred = obs + np.random.default_rng(3).normal(0, 0.5, 20) + 0.4
    value, messages = _run(abbr, pred, obs)
    _only(messages, f"{abbr} is negative because the observation mean is negative.")
    assert value < 0
    diff = pred - obs
    reference = {
        "RMSD": 100 * np.sqrt(np.mean(diff ** 2)) / obs.mean(),
        "MAD": 100 * np.mean(np.abs(diff)) / obs.mean(),
        "SD": 100 * np.sqrt(np.mean((diff - diff.mean()) ** 2)) / obs.mean(),
    }[abbr]
    assert value == pytest.approx(reference)
    assert value == _run_silent(abbr, pred, obs)


@pytest.mark.parametrize("abbr", ["RMSD", "MAD", "SD"])
def test_positive_observation_mean_does_not_warn(abbr):
    assert _run(abbr, VARYING * 1.1, VARYING)[1] == []


@pytest.mark.parametrize("abbr", ["RMSD", "MAD", "SD"])
def test_perfect_forecast_with_negative_mean_has_no_domain_warning(abbr):
    assert _run(abbr, -VARYING, -VARYING)[1] == []


def test_sd_of_constant_offset_with_negative_mean_gives_no_warning():
    value, messages = _run("SD", -VARYING + 1.0, -VARYING)
    assert messages == []
    assert abs(value) < 1e-9


# Skipped zero observations: MAPE, RE, MNAE, MPE, MNB, MSPE, RMSPE.
@pytest.mark.parametrize("abbr", SKIP_ABBRS)
def test_skipped_zero_observations_warn_and_keep_the_value(abbr):
    pred, obs = np.r_[1.0, 2.0, 3.0, 5.0], np.r_[0.0, 0.0, 2.0, 4.0]
    value, messages = _run(abbr, pred, obs)
    _only(messages, f"{abbr} skipped 2 points where the observation is 0.")
    keep = obs != 0
    ratio = (pred[keep] - obs[keep]) / obs[keep]
    scale = 100 if abbr in ("MAPE", "MPE") else 1
    ratio = np.abs(ratio) if abbr in ("MAPE", "RE", "MNAE") else ratio
    expected = scale * ratio.mean()
    if abbr == "MSPE":
        expected = 1e4 * (ratio ** 2).mean()
    elif abbr == "RMSPE":
        expected = 100 * np.sqrt((ratio ** 2).mean())
    assert value == pytest.approx(expected)
    assert value == _run_silent(abbr, pred, obs)


@pytest.mark.parametrize("abbr", SKIP_ABBRS)
def test_one_skipped_zero_uses_singular_wording(abbr):
    _, messages = _run(abbr, np.r_[1.0, 2.0, 3.0], np.r_[0.0, 2.5, 4.0])
    _only(messages, f"{abbr} skipped 1 point where the observation is 0.")


@pytest.mark.parametrize("abbr", SKIP_ABBRS)
def test_no_zero_observation_does_not_warn(abbr):
    assert _run(abbr, VARYING * 1.1, VARYING)[1] == []


@pytest.mark.parametrize("abbr", SKIP_ABBRS)
def test_all_zero_observations_keep_the_single_nan_warning(abbr):
    value, messages = _run(abbr, np.r_[1.0, 2.0], np.r_[0.0, 0.0])
    assert np.isnan(value)
    assert len(messages) == 1
    assert "is NaN" in messages[0]


@pytest.mark.parametrize("abbr", SKIP_ABBRS)
def test_perfect_forecast_with_zero_observations_has_no_domain_warning(abbr):
    assert _run(abbr, np.r_[0.0, 2.0], np.r_[0.0, 2.0])[1] == []


# Fewer points than bins: SUSE.
def test_suse_fewer_points_than_bins_warns_and_keeps_the_value():
    pred, obs = np.r_[1.0, 2.0, 4.0, 3.0, 5.0], np.r_[2.0, 2.5, 3.0, 4.0, 6.0]
    value, messages = _run("SUSE", pred, obs)
    _only(messages, "SUSE has 5 points but 10 bins, so at least 5 bins are empty.")
    assert value == _run_silent("SUSE", pred, obs)


def test_suse_reads_n_bins_from_keyword_and_position():
    pred, obs = np.r_[1.0, 2.0, 4.0], np.r_[2.0, 2.5, 3.0]
    _only(_run("SUSE", pred, obs, n_bins=8)[1], "SUSE has 3 points but 8 bins, so at least 5 bins are empty.")
    em = ErrorMetrics(pred, obs)
    with pytest.warns(MetricWarning, match=re.escape("SUSE has 3 points but 4 bins, so at least 1 bin is empty.")):
        em.suse(4)


def test_suse_single_point_wording():
    _only(_run("SUSE", [1.0], [2.0], n_bins=2)[1], "SUSE has 1 point but 2 bins, so at least 1 bin is empty.")


def test_suse_enough_points_does_not_warn():
    assert _run("SUSE", VARYING * 1.1, VARYING)[1] == []
    assert _run("SUSE", np.r_[1.0, 2.0, 4.0], np.r_[2.0, 2.5, 3.0], n_bins=3)[1] == []


def test_suse_perfect_forecast_has_no_domain_warning():
    assert _run("SUSE", [1.0, 2.0], [1.0, 2.0])[1] == []


# Fewer points than bins: PHI.
def test_phi_fewer_points_than_bins_warns_and_keeps_the_value():
    pred, obs = np.r_[1.0, 2.0, 4.0, 3.0, 5.0], np.r_[2.0, 2.5, 3.0, 4.0, 6.0]
    value, messages = _run("PHI", pred, obs)
    _only(messages, "PHI has 5 points but 10 bins, so at least 5 bins are empty.")
    assert value == _run_silent("PHI", pred, obs)


def test_phi_reads_n_bins_from_keyword_and_position():
    pred, obs = np.r_[1.0, 2.0, 4.0], np.r_[2.0, 2.5, 3.0]
    _only(_run("PHI", pred, obs, n_bins=8)[1], "PHI has 3 points but 8 bins, so at least 5 bins are empty.")
    em = ErrorMetrics(pred, obs)
    with pytest.warns(MetricWarning, match=re.escape("PHI has 3 points but 4 bins, so at least 1 bin is empty.")):
        em.phi(4)


def test_phi_single_point_wording():
    _only(_run("PHI", [1.0], [2.0], n_bins=2)[1], "PHI has 1 point but 2 bins, so at least 1 bin is empty.")


def test_phi_enough_points_does_not_warn():
    assert _run("PHI", VARYING * 1.1, VARYING)[1] == []
    assert _run("PHI", np.r_[1.0, 2.0, 4.0], np.r_[2.0, 2.5, 3.0], n_bins=3)[1] == []


def test_phi_perfect_forecast_has_no_domain_warning():
    assert _run("PHI", [1.0, 2.0], [1.0, 2.0])[1] == []


# Composites never leak a component warning.
def test_u95_and_ts_never_emit_a_component_domain_warning():
    obs = -VARYING
    pred = obs + np.random.default_rng(3).normal(0, 0.5, 20) + 0.4
    for abbr in ("U95", "TS"):
        _, messages = _run(abbr, pred, obs)
        assert not [m for m in messages if "is negative because" in m], (abbr, messages)


def test_composites_do_not_emit_any_domain_text():
    pred, obs = np.r_[1.0, 2.0, -0.5, 4.0, 0.5], np.r_[0.0, 2.5, -1.0, 3.0, 0.0]
    domain = ("got negative values", "is negative because", "skipped", "bins, so at least")
    em = ErrorMetrics(pred, obs)
    for abbr in sorted(MetricRegistry.get_all_metrics()):
        if abbr in _DOMAIN_NOTES or abbr == "GMB":
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MetricRegistry.get_metric(abbr).function(em, **required_kwargs(abbr))
        for w in caught:
            text = str(w.message)
            if text.startswith(abbr + " "):
                continue
            assert not any(d in text for d in domain), (abbr, text)


def test_de_warns_when_it_leaves_out_nonpositive_observations():
    em = ErrorMetrics([5, 5, 2, 4, 6, 8], [0, 0, 2, 4, 6, 8])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = em.diagnostic_efficiency()
    messages = [str(w.message) for w in caught if issubclass(w.category, MetricWarning)]
    assert messages == ["DE left out 2 points with an observation of 0 or below from its bias components. The correlation component still uses them."]
    assert result[2] == 0.0 and result[3] == 0.0  # the left-out pairs do not enter the bias components


def test_de_gives_no_warning_when_every_observation_is_positive():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ErrorMetrics([1, 2, 3, 5], [1, 3, 2, 4]).diagnostic_efficiency()
