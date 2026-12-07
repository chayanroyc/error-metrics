"""The fast paths of KSI/OVER/CPI, Gini, PeakTiming, dCor and the error_sources lag bootstrap must equal
the straightforward implementations they replaced, which are kept here as references."""
import warnings

import numpy as np
import pytest

import error_metrics.diagnose as diagnose
from error_metrics import ErrorMetrics, error_sources
from error_metrics._helpers import _ecdf, bn
from error_metrics._metrics import correlation, diagnostics

TOL = 1e-12


# ---------------------------------------------------------------- reference implementations (the earlier code)

def ref_ksi_over(obs, pred):
    """(raw KSI, raw OVER, value range) rebuilt from scratch, as KSI and OVER each did before."""
    x = np.unique(np.concatenate((obs, pred)))
    D = np.abs(_ecdf(obs, x) - _ecdf(pred, x))
    Vc = 1.63 / np.sqrt(len(obs))
    ksi = np.sum(D[:-1] * np.diff(x))
    over = np.sum(np.where(D > Vc, D - Vc, 0.0)[:-1] * np.diff(x))
    return float(ksi), float(over), float(x.max() - x.min())


def ref_gini(obs, pred):
    order = np.argsort(-pred, kind="stable")
    n = len(pred)
    total = bn.nansum(obs)
    shares = obs[order] / total
    # Each block of equal predictions takes the mean share of its pairs (the average over all orders of the tied pairs).
    start = 0
    for i in range(1, n + 1):
        if i == n or pred[order[i]] != pred[order[start]]:
            shares[start:i] = np.sum(shares[start:i]) / (i - start)
            start = i
    acc_pop = acc_loss = score = 0.0
    for i in range(n):
        acc_loss += shares[i]
        acc_pop += 1.0 / n
        score += acc_loss - acc_pop
    return score / n


def ref_peak_timing(obs, pred, window, distance, prominence):
    from scipy.signal import find_peaks

    n = len(obs)
    peaks, _ = find_peaks(obs, distance=distance, prominence=prominence)
    offsets = []
    for i in peaks:
        if i - window < 0 or i + window >= n:
            continue
        if pred[i] > pred[i - 1] and pred[i] > pred[i + 1]:
            offsets.append(0)
        else:
            offsets.append(int(np.argmax(pred[i - window:i + window + 1])) - window)
    return (float(np.mean(np.abs(np.asarray(offsets, dtype=float)))), len(offsets)) if offsets else None


def ref_bootstrap_lags(centred_sq, lags, block_length, n_boot, rng):
    """The earlier lag bootstrap, which held the squared errors and cumulative sums of every lag at once."""
    n_lags, N = centred_sq.shape
    n_starts = N - block_length + 1
    n_draw = -(-N // block_length)
    starts = rng.integers(0, n_starts, size=(n_boot, n_draw))
    total = np.empty((n_boot, n_lags))
    zero = np.zeros((n_lags, 1))
    cum = np.concatenate((zero, np.cumsum(centred_sq, axis=1)), axis=1)
    for j in range(n_lags):
        block_sums = cum[j, block_length:] - cum[j, :n_starts]
        total[:, j] = block_sums[starts].sum(axis=1)
    best = total.min(axis=1)
    near = total <= (best + 1e-12 * np.abs(best))[:, None]
    return lags[np.argmin(np.where(near, np.abs(lags)[None, :], np.iinfo(np.int64).max), axis=1)]


def ref_dcor(obs, pred):
    """dCor with the row sums of every covariance term recomputed, as before."""
    xs, ys = correlation._dcor_scale(obs), correlation._dcor_scale(pred)
    if xs is None or ys is None:
        return np.nan
    x, y = correlation._dcor_prepare(xs), correlation._dcor_prepare(ys)
    n = x.size
    dcov2, worst = [], 0.0
    for a, b in ((x, y), (x, x), (y, y)):
        s1, s2, s3 = correlation._dcov2_numerators(a, b)
        total = s1 + s2 - 2.0 * s3
        dcov2.append(max(total, 0.0) / float(n) ** 4)
        worst = max(worst, (abs(s1) + abs(s2) + 2.0 * abs(s3)) / total) if total > 0 else np.inf
    if worst > correlation._DCOR_CONDITION_LIMIT and n <= correlation._DCOR_EXACT_MAX_N:
        return correlation._dcor_exact(xs, ys)
    return float(min(np.sqrt(dcov2[0]) / np.sqrt(np.sqrt(dcov2[1]) * np.sqrt(dcov2[2])), 1.0))


# ---------------------------------------------------------------- random data

def _cases(n, seed):
    """Random, tied, integer, constant, NaN-paired and identical series of length n."""
    rng = np.random.default_rng(seed)
    o = rng.normal(size=n)
    yield "random", o, o + rng.normal(size=n)
    yield "ties", np.round(2 * o), np.round(2 * o + rng.normal(size=n))
    yield "integers", rng.integers(0, 4, n).astype(float), rng.integers(0, 4, n).astype(float)
    yield "constant pred", o + 5, np.full(n, 2.0)
    yield "constant obs", np.full(n, 3.0), o
    yield "identical", o + 5, (o + 5).copy()
    on, pn = o + 5, o + rng.normal(size=n)
    if n > 3:
        on[rng.integers(0, n, max(1, n // 8))] = np.nan
        pn[rng.integers(0, n, max(1, n // 8))] = np.nan
    yield "nan pairs", on, pn


def _relative(a, b):
    if np.isnan(a) and np.isnan(b):
        return 0.0
    assert np.isfinite(a) == np.isfinite(b)
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def _both(fn):
    """The value of fn(), or the type and text of the error it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return "ok", fn()
        except (ValueError, ZeroDivisionError) as exc:
            return "error", type(exc).__name__, str(exc)


SIZES = [2, 3, 5, 8, 20, 64, 300, 1000]


# ---------------------------------------------------------------- KSI, OVER, CPI

@pytest.mark.parametrize("n", SIZES)
def test_ksi_over_cpi_match_the_rebuilt_distributions(n):
    for name, o, p in _cases(n, n):
        keep = np.isfinite(o) & np.isfinite(p)
        if not keep.any():
            continue
        ksi, over, value_range = ref_ksi_over(o[keep], p[keep])
        em = ErrorMetrics(p, o)
        assert _relative(em.ksi(normed=False), ksi) <= TOL, name
        assert _relative(em.over_metric(normed=False), over) <= TOL, name
        rmse = np.sqrt(np.mean((p[keep] - o[keep]) ** 2))
        assert _relative(em.cpi(), (ksi + over + 2 * rmse) / 4) <= TOL, name
        count = keep.sum()
        if value_range > 0:
            assert _relative(em.ksi(), 100 * ksi / (1.63 / np.sqrt(count) * value_range)) <= TOL, name
            assert _relative(em.over_metric(), 100 * over / (1.63 / np.sqrt(count) * value_range)) <= TOL, name


def test_shared_distribution_is_built_once_and_call_order_does_not_matter():
    rng = np.random.default_rng(0)
    o = rng.normal(size=500)
    p = o + rng.normal(size=500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = {name: getattr(ErrorMetrics(p, o), name)() for name in ("ksi", "over_metric", "cpi")}
        em = ErrorMetrics(p, o)
        calls = []
        original = np.unique
        try:
            np.unique = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
            em.get_metrics(["CPI", "OVER", "KSI"])
            em.cpi()
            em.ksi(normed=False)
        finally:
            np.unique = original
        assert len(calls) == 1
        assert em.ksi() == fresh["ksi"] and em.over_metric() == fresh["over_metric"] and em.cpi() == fresh["cpi"]


# ---------------------------------------------------------------- Gini

@pytest.mark.parametrize("n", SIZES)
def test_gini_matches_the_loop(n):
    for name, o, p in _cases(n, 10 + n):
        keep = np.isfinite(o) & np.isfinite(p)
        if not keep.any() or abs(o[keep].sum()) < 1e-9:
            continue
        got = ErrorMetrics(p, o).gini_coefficient()
        expected = ref_gini(o[keep], p[keep])
        # Constant predictions give exactly 0 in the library and a rounding residue of about 1e-17 in the loop.
        assert _relative(got, expected) <= TOL or abs(got - expected) <= 1e-15, name


# ---------------------------------------------------------------- PeakTiming

@pytest.fixture(params=["automatic", "gather", "rolling"])
def search_path(request, monkeypatch):
    """Let PeakTiming choose its window search, or force the per-window gather or the rolling maximum."""
    if request.param != "automatic":
        monkeypatch.setattr(diagnostics, "_PEAK_ROLLING_RATIO", 1e12 if request.param == "gather" else 0)
    return request.param


@pytest.mark.parametrize("n", [7, 20, 64, 300, 1000, 3000])
@pytest.mark.parametrize("window,distance", [(1, 1), (3, 2), (3, 100), (5, 1), (40, 1), (200, 1), (499, 1), (499, 100)])
def test_peak_timing_matches_the_peak_loop(search_path, n, window, distance):
    for name, o, p in _cases(n, 20 + n):
        keep = np.isfinite(o) & np.isfinite(p)
        o, p = o[keep], p[keep]
        if len(o) < 2 * window + 1 or np.all(o == o[0]):
            continue
        ref = ref_peak_timing(o, p, window, distance, float(np.std(o)))
        got = _both(lambda: ErrorMetrics(p, o).peak_timing(window=window, distance=distance))
        if ref is None:
            # no peak: NaN with count 0, or (0, 0) when the predictions equal the observations
            assert got[0] == "ok" and got[1][1] == 0 and (np.isnan(got[1][0]) or name == "identical"), name
        else:
            assert got == ("ok", ref), name


@pytest.mark.parametrize("path_ratio", [0, 1e12])
def test_window_first_argmax_takes_the_first_of_tied_maxima(monkeypatch, path_ratio):
    monkeypatch.setattr(diagnostics, "_PEAK_ROLLING_RATIO", path_ratio)
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(3, 200))
        window = int(rng.integers(1, (n - 1) // 2 + 1))
        values = np.round(rng.normal(size=n) * rng.choice([1, 3, 100]))  # many ties; sometimes a constant stretch
        centres = np.arange(window, n - window)
        centres = centres[rng.random(centres.size) < rng.random()]
        if not centres.size:
            continue
        expected = [c - window + int(np.argmax(values[c - window:c + window + 1])) for c in centres]
        assert diagnostics._window_first_argmax(values, centres, window).tolist() == expected


def test_peak_timing_batches_give_the_same_answer(monkeypatch):
    rng = np.random.default_rng(1)
    o = rng.normal(size=2000)
    p = o + rng.normal(size=2000)
    monkeypatch.setattr(diagnostics, "_PEAK_ROLLING_RATIO", 1e12)
    whole = ErrorMetrics(p, o).peak_timing(window=4, distance=1)
    monkeypatch.setattr(diagnostics, "_PEAK_BATCH_ELEMENTS", 20)
    assert ErrorMetrics(p, o).peak_timing(window=4, distance=1) == whole


# ---------------------------------------------------------------- dCor

@pytest.mark.parametrize("n", [2, 3, 5, 20, 100, 1000, 5000])
def test_dcor_shared_row_sums_match_recomputed_row_sums(n):
    for name, o, p in _cases(n, 30 + n):
        keep = np.isfinite(o) & np.isfinite(p)
        o, p = o[keep], p[keep]
        if len(o) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = ErrorMetrics(p, o).distance_correlation()
        assert _relative(got, ref_dcor(o, p)) <= TOL, name


# ---------------------------------------------------------------- error_sources lag bootstrap

@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n_lags,block_length,n_boot", [(1, 3, 40), (7, 5, 60), (25, 9, 30), (3, 40, 17)])
def test_streamed_bootstrap_equals_the_stored_bootstrap(monkeypatch, seed, n_lags, block_length, n_boot):
    gen = np.random.default_rng(100 + seed)
    N = 150
    lags = np.arange(-n_lags, n_lags + 1)
    squared = gen.gamma(2.0, 1.0, size=(lags.size, N))
    squared[::3] = np.round(squared[::3])  # many equal totals, to exercise the near-tie rule
    expected = ref_bootstrap_lags(squared, lags, block_length, n_boot, np.random.default_rng(seed))
    for batch in (1 << 22, 1, 50):  # one batch, and batches of one row and of a few rows
        monkeypatch.setattr(diagnose, "_GATHER_ELEMENTS", batch)
        rng = np.random.default_rng(seed)
        starts = diagnose._bootstrap_starts(N, block_length, n_boot, rng)
        totals = np.empty((lags.size, n_boot))
        for j in range(lags.size):
            totals[j] = diagnose._resample_totals(squared[j], block_length, starts)
        assert np.array_equal(diagnose._best_lags(totals.T, lags), expected)


@pytest.mark.parametrize("seed", [0, 3])
def test_error_sources_lag_range_equals_the_stored_bootstrap(seed):
    rng = np.random.default_rng(seed)
    n, L, n_boot = 400, 12, 80
    t = np.arange(n)
    obs = np.sin(t / 9) + 0.2 * rng.normal(size=n)
    pred = np.roll(obs, 4) + 0.3 * rng.normal(size=n)
    result = error_sources(pred, obs, max_lag=L, n_boot=n_boot, seed=seed, block_length=2 * L + 1)
    idx = np.arange(L, n - L)
    scale = max(np.max(np.abs(obs[idx])), max(np.max(np.abs(pred[idx + k])) for k in range(-L, L + 1)))
    o, p_all = obs[idx] / scale, pred / scale
    lags = np.arange(-L, L + 1)
    squared = np.array([(d - d.mean()) ** 2 for d in (p_all[idx + k] - o for k in lags)])
    boot = ref_bootstrap_lags(squared, lags, 2 * L + 1, n_boot, np.random.default_rng(seed))
    ordered = np.sort(boot)
    assert result.lag_range == (int(ordered[int(np.floor(0.05 * (n_boot - 1)))]), int(ordered[int(np.ceil(0.95 * (n_boot - 1)))]))
    assert result.lag_sign_share == float(np.mean(np.sign(boot) == np.sign(result.best_lag)))
