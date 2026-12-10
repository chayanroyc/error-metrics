"""Tests for PinballLoss, the mean pinball (quantile) loss."""

import decimal
import warnings

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry, rank
from error_metrics.core import REQUIRED_PARAMS

ALPHAS = (0.05, 0.25, 0.5, 0.7, 0.9, 0.99)


def pinball(pred, obs, alpha):
    return ErrorMetrics(pred, obs).pinball_loss(alpha)


def mae(pred, obs):
    return ErrorMetrics(pred, obs).mean_absolute_error()


def data(seed, n=60):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(2.0, 3.0, n)
    return obs + rng.normal(0.5, 2.0, n), obs


def test_registry_entry():
    info = MetricRegistry.get_metric("PinballLoss")
    assert info.function.__name__ == "pinball_loss"
    assert info.name == "Pinball Loss"
    assert REQUIRED_PARAMS["PinballLoss"] == ("alpha",)


def test_direction():
    assert pinball([0.0], [1.0], 0.9) == pytest.approx(0.9, abs=1e-12)
    assert pinball([1.0], [0.0], 0.9) == pytest.approx(0.1, abs=1e-12)


def test_hand_computed_value():
    # Residuals p - o: -2 (cost 0.8 * 2), 3 (cost 0.2 * 3), 0.
    assert pinball([0.0, 5.0, 4.0], [2.0, 2.0, 4.0], 0.8) == pytest.approx((1.6 + 0.6) / 3)


@pytest.mark.parametrize("seed", range(5))
def test_identities_with_mae(seed):
    pred, obs = data(seed)
    total = mae(pred, obs)
    assert pinball(pred, obs, 0.5) == pytest.approx(total / 2, rel=1e-12)
    for alpha in ALPHAS:
        assert pinball(pred, obs, alpha) + pinball(pred, obs, 1 - alpha) == pytest.approx(total, rel=1e-12)
        assert pinball(obs, pred, alpha) == pytest.approx(pinball(pred, obs, 1 - alpha), rel=1e-12)


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "1.22.0",
    reason="calls np.quantile(method=...), which NumPy added in 1.22; NumPy 1.21 takes only interpolation=",
)
@pytest.mark.parametrize("alpha", (0.1, 0.5, 0.8))
def test_best_constant_is_the_quantile(alpha):
    obs = np.random.default_rng(7).normal(10.0, 3.0, 400)
    grid = np.linspace(obs.min(), obs.max(), 2001)
    step = grid[1] - grid[0]
    losses = [pinball(np.full_like(obs, c), obs, alpha) for c in grid]
    best = grid[int(np.argmin(losses))]
    # When n * alpha is a whole number every value between two order statistics ties.
    low, high = np.quantile(obs, alpha, method="lower"), np.quantile(obs, alpha, method="higher")
    assert low - step - 1e-12 <= best <= high + step + 1e-12
    assert abs(best - np.quantile(obs, alpha)) <= step + (high - low)


def test_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(2, 300))
        alpha = float(rng.uniform(0.001, 0.999))
        obs = rng.normal(rng.uniform(-5, 5), rng.uniform(0.1, 10), n)
        pred = obs + rng.normal(rng.uniform(-2, 2), rng.uniform(0.1, 5), n)
        assert pinball(pred, obs, alpha) == pytest.approx(sk.mean_pinball_loss(obs, pred, alpha=alpha), rel=1e-12)


def test_perfect_forecast_gives_zero():
    obs = np.array([1.0, 4.0, 2.5, 9.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pinball(obs.copy(), obs, 0.3) == 0.0


@pytest.mark.parametrize("bad", [None, True, False, 1 + 0j, np.complex128(0.5), float("nan"), float("inf"),
                                 -float("inf"), 0, 1, 0.0, 1.0, -0.1, 1.5, "0.5", [0.5], decimal.Decimal("1"),
                                 decimal.Decimal("NaN")])
def test_bad_alpha_raises(bad):
    with pytest.raises(ValueError):
        ErrorMetrics([1.0, 2.0, 4.0], [2.0, 2.0, 3.0]).pinball_loss(bad)


def test_alpha_is_required():
    with pytest.raises(ValueError, match="alpha"):
        ErrorMetrics([1.0, 2.0], [2.0, 3.0]).pinball_loss()


@pytest.mark.parametrize("good", [np.float64(0.9), np.float32(0.5), decimal.Decimal("0.9"), np.float64(0.9).item()])
def test_numeric_alpha_types_are_accepted(good):
    em = ErrorMetrics([1.0, 2.0, 4.0], [2.0, 2.0, 3.0])
    assert em.pinball_loss(good) == pytest.approx(em.pinball_loss(float(good)))


def test_nonfinite_pairs_are_dropped():
    pred = [1.0, np.nan, 3.0, 9.0, np.inf]
    obs = [2.0, 5.0, 2.0, np.nan, 1.0]
    assert pinball(pred, obs, 0.8) == pytest.approx(pinball([1.0, 3.0], [2.0, 2.0], 0.8))


def test_all_metrics_skips_without_params_and_includes_with_params():
    em = ErrorMetrics(*data(1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = em.all_metrics()
        with_params = em.all_metrics(params={"PinballLoss": {"alpha": 0.9}})
    assert "PinballLoss" not in without
    assert with_params["PinballLoss"] == pytest.approx(em.pinball_loss(0.9))
    assert "EventScores" not in with_params


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_all_metrics_entry_without_alpha_raises():
    em = ErrorMetrics([1.0, 6.0, 3.0], [2.0, 7.0, 4.0])
    with pytest.raises(ValueError, match="alpha"):
        em.all_metrics(params={"PinballLoss": {}})


def test_get_metrics_with_params():
    em = ErrorMetrics(*data(2))
    assert em.get_metrics(["PinballLoss"], params={"PinballLoss": {"alpha": 0.3}})["PinballLoss"] == \
        pytest.approx(em.pinball_loss(0.3))


def test_rank_with_params_prefers_lower_loss():
    rng = np.random.default_rng(5)
    obs = rng.gamma(2.0, 3.0, 200)
    good = obs + rng.normal(0, 0.5, 200)
    bad = obs + rng.normal(0, 4.0, 200)
    result = rank({"bad": bad, "good": good}, obs, ["PinballLoss"], params={"PinballLoss": {"alpha": 0.9}})
    assert pinball(good, obs, 0.9) < pinball(bad, obs, 0.9)
    assert result.order[0] == "good"
