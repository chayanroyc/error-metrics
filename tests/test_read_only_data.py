"""The data of an ErrorMetrics object cannot change after it is built, so every metric uses the same data."""
import copy
import pickle

import numpy as np
import pytest

from error_metrics import ErrorMetrics

NAMES = ("predictions", "observations", "diff", "sum_", "N", "pred_mean", "obs_mean")
ARRAYS = ("predictions", "observations", "diff", "sum_", "_w", "_keep_mask")


def _build():
    rng = np.random.default_rng(0)
    obs = rng.lognormal(size=60)
    return 1.2 * obs + rng.normal(0, 0.2, 60), obs, rng.uniform(1, 2, 60)


COPIES = {
    "built": lambda em: em,
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda em: pickle.loads(pickle.dumps(em)),
    "rescaled": lambda em: em._rescaled(3),
}


@pytest.mark.parametrize("make", COPIES.values(), ids=COPIES)
def test_the_data_cannot_be_replaced_or_edited(make):
    em = make(ErrorMetrics(*_build()))
    before = em.get_metrics(["MAE", "NSE"])
    for name in NAMES:
        with pytest.raises(AttributeError, match="build a new ErrorMetrics"):
            setattr(em, name, getattr(em, name))
    for name in ARRAYS:
        with pytest.raises(ValueError, match="read-only"):
            getattr(em, name)[0] = 0
    assert em.get_metrics(["MAE", "NSE"]) == before


def test_the_arrays_of_the_caller_stay_writable_and_separate():
    pred, obs, weights = _build()
    em = ErrorMetrics(pred, obs, weights)
    before = em.get_metrics(["MAE", "NSE"])
    pred[:], obs[:], weights[:] = 0, 1, 1
    assert em.get_metrics(["MAE", "NSE"]) == before


def test_peak_search_gets_data_it_can_write_to(monkeypatch):
    """SciPy before 1.10 refuses read-only data in find_peaks."""
    import scipy.signal
    find_peaks, writable = scipy.signal.find_peaks, []
    monkeypatch.setattr(scipy.signal, "find_peaks", lambda x, **kwargs: writable.append(x.flags.writeable) or find_peaks(x, **kwargs))
    obs = 10 + np.sin(np.arange(200) / 8)
    em = ErrorMetrics(np.roll(obs, 2), obs)
    assert em.get_metrics(["PeakTiming"])["PeakTiming"][0] == 2
    assert writable and all(writable)
    assert not em.observations.flags.writeable


def test_other_attributes_can_still_be_set():
    em = ErrorMetrics(*_build())
    em.label = "run 1"
    assert pickle.loads(pickle.dumps(em)).label == "run 1"
