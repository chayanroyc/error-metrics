"""dCor computed by sorting must equal the N x N double-centred (biased V-statistic) definition."""
import time
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from error_metrics import ErrorMetrics, MetricWarning


def _brute_force_dcor(obs, pred):
    """Reference: the earlier N x N implementation (Szekely, Rizzo and Bakirov 2007, V-statistic)."""
    a = squareform(pdist(obs[:, None]))
    b = squareform(pdist(pred[:, None]))
    A = a - a.mean(axis=1)[:, None] - a.mean(axis=1)[None, :] + a.mean()
    B = b - b.mean(axis=1)[:, None] - b.mean(axis=1)[None, :] + b.mean()
    xy, xx, yy = max(np.mean(A * B), 0.0), max(np.mean(A * A), 0.0), max(np.mean(B * B), 0.0)
    if xx == 0 or yy == 0:
        return np.nan
    return np.sqrt(xy) / np.sqrt(np.sqrt(xx) * np.sqrt(yy))


def _fast(obs, pred):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ErrorMetrics(pred, obs).distance_correlation()


def _cases(rng, n):
    x = rng.normal(size=n)
    yield "independent", x, rng.normal(size=n)
    yield "linear", x, 2 * x + 0.1 * rng.normal(size=n)
    yield "parabola", x, x ** 2
    yield "sine", x, np.sin(3 * x)
    yield "integers", np.round(2 * x), rng.integers(0, 5, n).astype(float)
    yield "ties", np.round(x), np.round(x + rng.normal(size=n))
    yield "heavy tail", rng.standard_cauchy(n), rng.standard_cauchy(n)
    outlier = np.zeros(n)
    outlier[0] = 1e6
    yield "outlier", x + outlier, x ** 2


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 50, 200, 1000])
def test_fast_dcor_matches_brute_force(n):
    rng = np.random.default_rng(n)
    for name, x, y in _cases(rng, n):
        for offset in (0.0, 1e6, -1e6):
            for scale in (1e-8, 1.0, 1e8):
                o, p = x * scale + offset, y * scale
                ref = _brute_force_dcor(o, p)
                if np.isnan(ref):
                    continue
                assert _fast(o, p) == pytest.approx(ref, rel=1e-10, abs=0), (name, n, offset, scale)


def test_fast_dcor_sparse_series_near_zero_is_exact():
    # one nonzero point in each series at different positions: dCov^2 is about 1e-6 times its parts, so plain float sums lose digits.
    # Exact value: 1/(n - 1), checked with exact rational arithmetic for n = 1000.
    for n in (1000, 5000):
        x = np.zeros(n)
        x[3] = 1.0
        y = np.zeros(n)
        y[n // 2] = 1.0
        assert _fast(x, y) == pytest.approx(1.0 / (n - 1), rel=1e-12, abs=0)
        assert _fast(1e6 + 7.5 * x, -3.0 * y) == pytest.approx(1.0 / (n - 1), rel=1e-12, abs=0)


def test_exact_integer_path_matches_brute_force():
    from error_metrics._metrics.correlation import _dcor_exact, _dcor_scale

    rng = np.random.default_rng(3)
    for n in (2, 5, 60, 300):
        for name, x, y in _cases(rng, n):
            ref = _brute_force_dcor(x, y)
            if np.isnan(ref):
                continue
            assert _dcor_exact(_dcor_scale(x), _dcor_scale(y)) == pytest.approx(ref, rel=1e-10, abs=0), (name, n)


def test_fast_dcor_small_hand_values():
    # 2 points always give 1; the documented example gives 0.8573
    assert _fast(np.array([1.0, 2.0]), np.array([5.0, -3.0])) == pytest.approx(1.0)
    assert _fast(np.array([1.0, 3, 2, 4]), np.array([1.0, 2, 3, 5])) == pytest.approx(0.8573, abs=5e-5)


def test_fast_dcor_extreme_scales_do_not_overflow():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = x ** 2 + 0.1 * rng.normal(size=100)
    ref = _brute_force_dcor(x, y)
    for scale in (1e-300, 1e-200, 1e200, 1e300):
        assert _fast(x * scale, y * scale) == pytest.approx(ref, rel=1e-10)
    assert _fast(x * 1e300, y * 1e-300) == pytest.approx(ref, rel=1e-10)


def test_fast_dcor_undefined_cases_and_exact_forecast():
    obs = np.array([1.0, 2.0, 3.0])
    constant = np.array([0.1, 0.1, 0.1])
    with pytest.warns(MetricWarning):
        assert np.isnan(ErrorMetrics(constant, obs).distance_correlation())
    with pytest.warns(MetricWarning):
        assert np.isnan(ErrorMetrics(obs, constant).distance_correlation())
    with pytest.warns(MetricWarning):
        assert np.isnan(ErrorMetrics([1.0], [2.0]).distance_correlation())
    with pytest.warns(MetricWarning):
        assert ErrorMetrics(constant, constant).distance_correlation() == 1.0


def test_fast_dcor_nan_masking():
    obs = np.array([1.0, np.nan, 3.0, 2.0, 5.0])
    pred = np.array([1.5, 2.0, np.nan, 2.5, 4.0])
    keep = ~np.isnan(obs) & ~np.isnan(pred)
    assert _fast(obs, pred) == pytest.approx(_brute_force_dcor(obs[keep], pred[keep]), rel=1e-10)


def test_fast_dcor_large_n_runs_in_seconds_without_n_by_n_memory():
    # An N x N float64 matrix at N = 200000 would need 320 GB; this must finish in a few seconds.
    rng = np.random.default_rng(1)
    n = 200_000
    x = rng.normal(size=n)
    y = x + rng.normal(size=n)
    start = time.perf_counter()
    value = ErrorMetrics(y, x).distance_correlation()
    elapsed = time.perf_counter() - start
    print(f"dCor N={n}: {elapsed:.2f} s")
    assert 0.5 < value < 0.8  # bivariate normal with rho = 0.707
    assert elapsed < 10
