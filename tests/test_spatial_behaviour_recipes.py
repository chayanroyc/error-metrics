"""The spatial_behaviour generators must hit their stated correlation, spread ratio and mean gap."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).parents[1] / "experiments" / "spatial_behaviour" / "generate.py"
_spec = importlib.util.spec_from_file_location("spatial_behaviour_generate", _path)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


def test_matern_standard_values():
    c = G.matern(np.array([0.0, 1.0, 2.0]), "standard")
    assert c[0] == 1.0
    assert c[1] == pytest.approx(0.4833, abs=1e-4)
    assert c[2] == pytest.approx(0.1397, abs=1e-4)


def test_matern_karpasitis_code_differs_from_standard_beyond_one():
    r = np.array([0.0, 1.0, 2.0])
    k, s = G.matern(r, "karpasitis_code"), G.matern(r, "standard")
    assert k[0] == 1.0
    assert k[1] == pytest.approx(s[1], abs=1e-12)
    assert abs(k[2] - s[2]) > 0.1


@pytest.mark.parametrize("form,g", [("standard", 5), ("karpasitis_code", 10)])
def test_correlation_matrix_positive_definite(form, g):
    assert np.linalg.eigvalsh(G.corr_matrix(g, form)).min() > 0


@pytest.mark.parametrize("rho,lam,delta,disturbed", [(0.9, 0.1, 0, False), (-0.3, 1.9, 5, False), (0.3, 1.3, 1, True), (-0.9, 0.7, 5, True)])
def test_gomez_pair_hits_targets(rho, lam, delta, disturbed):
    x, y = G.gomez_pair(np.random.default_rng(3), rho, lam, delta, disturbed)
    assert x.size == y.size == 2500
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(rho, abs=1e-10)
    assert y.std() / x.std() == pytest.approx(lam, abs=1e-10)
    assert y.mean() - x.mean() == pytest.approx(delta, abs=1e-10)


@pytest.mark.parametrize("rho,lam,delta", [(0.9, 1.0, 0), (0.3, 1.5, 1), (-0.3, 0.7, 3)])
def test_karpasitis_pair_normal_medians(rho, lam, delta):
    out = np.array([[np.corrcoef(x, y)[0, 1], y.std() / x.std(), y.mean() - x.mean()]
                    for x, y in (G.karpasitis_pair(np.random.default_rng([7, s]), rho, lam, delta, False) for s in range(200))])
    med = np.median(out, axis=0)
    assert med[0] == pytest.approx(rho, abs=0.05)
    assert med[1] == pytest.approx(lam, abs=0.05)
    assert med[2] == pytest.approx(delta, abs=0.05)


def test_same_seed_same_output():
    for f, args in ((G.gomez_pair, (0.3, 1.0, 1, True)), (G.karpasitis_pair, (0.3, 1.0, 1, True))):
        a, b = f(np.random.default_rng(11), *args), f(np.random.default_rng(11), *args)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("make", [lambda r: G.gomez_pair(r, 0.3, 1.3, 1, True), lambda r: G.karpasitis_pair(r, 0.3, 1.3, 1, True)])
def test_scores_unchanged_by_common_permutation(make):
    from error_metrics import ErrorMetrics
    x, y = make(np.random.default_rng(5))
    p = np.random.default_rng(6).permutation(x.size)
    a, b = ErrorMetrics(y, x), ErrorMetrics(y[p], x[p])
    for name in ("spatial_efficiency", "spatial_pattern_efficiency", "modified_spatial_efficiency", "wasserstein_spatial_efficiency"):
        assert np.allclose(getattr(a, name)(), getattr(b, name)(), rtol=0, atol=1e-12), name
