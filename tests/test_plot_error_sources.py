"""plot_error_sources draws the shares of an error_sources result as bars."""
import builtins

import numpy as np
import pytest

from error_metrics import MetricWarning, error_sources, plot_error_sources

NAMES = ["timing", "bias", "amplitude", "nonlinearity", "scatter"]


@pytest.fixture
def plt():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yield plt
    plt.close("all")


def _series(shift=2, n=480):
    rng = np.random.default_rng(1)
    obs = 40 + 15 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 2, n)
    return 6 + 0.8 * np.roll(obs, shift) + rng.normal(0, 2, n), obs


def _labels(ax):
    """{component: text at the end of its bar}, matched by the height of the text and the tick."""
    ticks = {round(y): t.get_text() for y, t in zip(ax.get_yticks(), ax.get_yticklabels())}
    return {ticks[round(t.xy[1])]: t.get_text() for t in ax.texts}  # xy: the end of the bar that the text belongs to


def test_bars_are_the_shares_in_the_order_of_the_printout(plt):
    pred, obs = _series()
    result = error_sources(pred, obs, max_lag=6, seed=0)
    ax = plot_error_sources(result)
    assert [t.get_text() for t in ax.get_yticklabels()] == NAMES
    assert [bar.get_width() for bar in ax.patches] == [result.shares[k] for k in NAMES]
    assert sum(bar.get_width() for bar in ax.patches) == pytest.approx(1.0, abs=1e-12)
    top, bottom = sorted(ax.get_ylim(), reverse=True)
    assert ax.yaxis_inverted() and bottom < 0 < 4 < top  # timing at the top, every bar in view
    labels = _labels(ax)
    printed = {line.split(":")[0].strip(): line for line in str(result).splitlines() if ":" in line}
    for name in NAMES:
        assert labels[name].endswith("%") and labels[name] in printed[name]


def test_timing_says_not_tested_without_max_lag(plt):
    pred, obs = _series()
    assert _labels(plot_error_sources(error_sources(pred, obs, seed=0)))["timing"] == "not tested"


@pytest.mark.parametrize("n_boot", [500, 0])  # with 0 there is no bootstrap range, only the edge flag
def test_timing_says_unclear_when_the_best_shift_is_at_the_edge(plt, n_boot):
    pred, obs = _series(shift=5)
    result = error_sources(pred, obs, max_lag=3, seed=0, n_boot=n_boot)
    assert result.lag_at_edge
    assert _labels(plot_error_sources(result))["timing"] == "unclear"


def test_timing_says_unclear_when_the_bootstrap_range_includes_zero(plt):
    for seed in range(200):  # find a result whose printout cannot tell whether there is a shift
        rng = np.random.default_rng(seed)
        result = error_sources(rng.normal(size=60), rng.normal(size=60), max_lag=3, seed=0)
        if "can't tell" in str(result):
            break
    assert "can't tell" in str(result)
    assert _labels(plot_error_sources(result))["timing"] == "unclear"


@pytest.mark.parametrize("n_boot", [200, 0])
def test_timing_says_not_accepted_when_the_shift_does_not_lower_the_plain_mse(plt, n_boot):
    noise = np.random.default_rng(5).normal(size=217)
    obs = np.convolve(noise, np.ones(8) / 8, "valid") + 0.02 * np.arange(210)
    result = error_sources(obs[8:-2] + 0.6, obs[10:], max_lag=5, seed=0, n_boot=n_boot)
    assert "was not accepted" in str(result)
    assert _labels(plot_error_sources(result))["timing"] == "not accepted"


def test_an_undefined_share_has_no_bar_and_says_so(plt):
    with pytest.warns(MetricWarning, match="The observations are constant"):
        result = error_sources(np.arange(50.0), np.full(50, 3.0), seed=0)
    assert np.isnan(result.shares["scatter"])
    ax = plot_error_sources(result)
    labels = _labels(ax)
    assert [labels[k] for k in ("amplitude", "nonlinearity", "scatter")] == ["undefined"] * 3
    assert all(np.isfinite(bar.get_width()) for bar in ax.patches)


def test_perfect_forecast_gives_zero_bars(plt):
    obs = np.arange(50.0)
    ax = plot_error_sources(error_sources(obs, obs, max_lag=2, seed=0))
    labels = _labels(ax)
    assert [labels[k] for k in NAMES] == ["not tested"] + ["0%"] * 4  # as printed: no error, so no shift is tested
    assert [bar.get_width() for bar in ax.patches] == [0.0] * 5


def test_existing_axes_and_color(plt):
    from matplotlib.colors import to_rgba
    _, ax0 = plt.subplots()
    pred, obs = _series()
    ax = plot_error_sources(error_sources(pred, obs, seed=0), ax=ax0, color="tab:red")
    assert ax is ax0
    assert {bar.get_facecolor() for bar in ax.patches} == {to_rgba("tab:red")}


def test_without_matplotlib(monkeypatch):
    result = error_sources(np.arange(50.0) + 1, np.arange(50.0), seed=0)
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="plot_error_sources needs matplotlib: pip install matplotlib"):
        plot_error_sources(result)
