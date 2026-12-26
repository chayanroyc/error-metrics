"""Each recipe of the metric-selection experiment must change only its own property."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from _scripts import ROOT, load_experiment

G = load_experiment("metric_selection")

N = 2000


@pytest.fixture(params=["P", "A"])
def case(request):
    dt = request.param
    obs = G.base_series(dt, N, 1)
    w = np.log(obs) if dt == "P" else obs
    return dt, obs, w, np.random.default_rng(5)


def _w(x, dt):
    return np.log(x) if dt == "P" else x


def test_base_series_types():
    assert (G.base_series("P", 365, 0) > 0).all()
    a = G.base_series("A", 365, 0)
    assert abs(a.mean()) < 1e-9 and (a < 0).any()
    assert np.array_equal(G.base_series("A", 50, 3), G.base_series("A", 50, 3))


def test_neutral_levels_are_identity(case):
    dt, obs, _, rng = case
    for e, v in G.NEUTRAL.items():
        assert np.allclose(G.apply_errors(obs, dt, rng, **{e: v}), obs)


def test_offset_changes_only_mean(case):
    dt, obs, w, rng = case
    p = _w(G.apply_errors(obs, dt, rng, offset=1.0), dt)
    assert np.isclose(p.mean() - w.mean(), w.std())
    assert np.isclose(p.std(), w.std())
    assert np.allclose(p - p.mean(), w - w.mean())


def test_amplitude_changes_only_sd(case):
    dt, obs, w, rng = case
    p = _w(G.apply_errors(obs, dt, rng, amplitude=0.5), dt)
    assert np.isclose(p.mean(), w.mean())
    assert np.isclose(p.std(), 0.5 * w.std())
    assert np.isclose(np.corrcoef(p, w)[0, 1], 1.0)


def test_timing_keeps_sorted_values(case):
    dt, obs, _, rng = case
    p = G.apply_errors(obs, dt, rng, timing=7)
    assert np.allclose(np.sort(p), np.sort(obs), rtol=1e-14 if dt == "P" else 0, atol=0)
    assert not np.allclose(p, obs)


def test_noise_is_variance_preserving(case):
    dt, obs, w, rng = case
    p = _w(G.apply_errors(obs, dt, rng, noise=0.6), dt)
    assert abs(p.mean() - w.mean()) < 0.15 * w.std()
    assert abs(p.std() / w.std() - 1) < 0.08
    assert np.corrcoef(p, w)[0, 1] < 0.9


@pytest.mark.parametrize("g", [-1.0, 1.0])
def test_shape_keeps_rank_mean_sd(case, g):
    dt, obs, w, rng = case
    p = _w(G.apply_errors(obs, dt, rng, shape=g), dt)
    assert np.array_equal(np.argsort(p, kind="stable"), np.argsort(w, kind="stable"))
    assert np.isclose(p.mean(), w.mean())
    assert np.isclose(p.std(), w.std())
    skew = lambda x: np.mean(((x - x.mean()) / x.std()) ** 3)
    assert abs(skew(p) - skew(w)) > 0.1


def test_outliers_keep_mean_and_add_spikes(case):
    dt, obs, w, rng = case
    p = G.apply_errors(obs, dt, rng, outliers=0.05)
    assert np.isclose(p.mean(), obs.mean())
    changed = ~np.isclose(p, obs, rtol=1e-6, atol=1e-9)
    assert changed.sum() >= 0.04 * N
    assert _w(p, dt).std() > 1.5 * w.std()


def test_type_p_stays_positive_under_every_error():
    obs = G.base_series("P", 365, 2)
    rng = np.random.default_rng(0)
    for e, sides in G.LEVELS.items():
        for lvls in sides.values():
            for v in lvls:
                assert (G.apply_errors(obs, "P", rng, **{e: v}) > 0).all(), (e, v)
    for _ in range(20):
        assert (G.apply_errors(obs, "P", rng, **G.mixture_levels(rng)) > 0).all()


def test_conditions_cover_every_error_once_at_zero():
    cond = G.conditions()
    for e in G.ERRORS:
        assert sum(1 for c in cond if c[0] == e and c[1] == "zero") == 1


def test_analyse_uses_only_the_metrics_in_the_saved_runs(tmp_path):
    """The library gains metrics after a run; analyse.py must still read the runs that lack them."""
    pd = pytest.importorskip("pandas")
    for package in ("sklearn", "joblib"):
        pytest.importorskip(package)
    source = ROOT / "experiments" / "metric_selection"
    for name in ("analyse.py", "generate.py", "run.py"):
        shutil.copy(source / name, tmp_path)
    (tmp_path / "results").mkdir()
    runs = pd.DataFrame({"dtype": ["P"], "n": [50], "RMSE": [2.0], "KGE[0]": [0.25], "MAE": [1.5]})
    runs.to_csv(tmp_path / "results" / "single.csv.gz", index=False)
    code = ("import analyse as A; d = A.dist(A.read('single.csv.gz')); "
            "print(A.PARENTS, A.COMPONENTS['KGE'], d['RMSE'][0], d['KGE[0]'][0], 'NSE' in A.SKIPPED)")
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "['RMSE', 'KGE', 'MAE'] ['KGE[0]'] 2.0 0.75 True"
