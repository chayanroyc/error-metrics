"""Re-run the invariance probes behind audit/metrics.yaml taxonomy labels.

The four invariance answers (unpaired and paired_pattern coupling,
swap_invariant, penalty_symmetric) are measured, not judged. These tests
repeat the measurement on the current code so the stored labels stay true.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from _metric_probe_kwargs import required_kwargs
from error_metrics import ErrorMetrics, MetricRegistry

INVENTORY = json.loads(
    (Path(__file__).resolve().parents[1] / "audit" / "metrics.yaml").read_text(
        encoding="utf-8"
    )
)["metrics"]
REGISTRY = MetricRegistry.get_all_metrics()
# Coupling labels that are not decided by the shuffle and offset probes.
NOT_PROBED_COUPLING = {"univariate", "mixed", "sequential"}
SEEDS = range(5)


def _flatten(value):
    out = []

    def walk(item):
        if isinstance(item, dict):
            for part in item.values():
                walk(part)
        elif isinstance(item, (list, tuple, np.ndarray)):
            for part in item:
                walk(part)
        else:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                out.append(float("nan"))

    walk(value)
    return np.array(out)


def _value(abbreviation, pred, obs):
    method = REGISTRY[abbreviation].function.__name__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return _flatten(getattr(ErrorMetrics(pred, obs), method)(**required_kwargs(abbreviation, "taxonomy_probe")))
        except Exception as error:  # an error is itself a comparable outcome
            return ("error", type(error).__name__)


def _same(left, right):
    if isinstance(left, tuple) or isinstance(right, tuple):
        return left == right
    return left.shape == right.shape and np.allclose(
        left, right, rtol=1e-9, equal_nan=True
    )


def _datasets():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        obs = rng.uniform(5, 15, 60)
        error = rng.normal(0, 1.5, 60)
        yield rng, obs, error, obs + error


def _probe(abbreviation):
    shuffle, offset, swap, sign = [], [], [], []
    for rng, obs, error, pred in _datasets():
        base = _value(abbreviation, pred, obs)
        shuffle.append(_same(_value(abbreviation, rng.permutation(pred), obs), base))
        offset.append(_same(_value(abbreviation, pred + 3.0, obs), base))
        swap.append(_same(_value(abbreviation, obs, pred), base))
        sign.append(
            _same(
                _value(abbreviation, obs - error, obs),
                _value(abbreviation, obs + error, obs),
            )
        )
    return all(shuffle), all(offset), all(swap), all(sign)


PROBES = {}


def probe(abbreviation):
    if abbreviation not in PROBES:
        PROBES[abbreviation] = _probe(abbreviation)
    return PROBES[abbreviation]


def test_every_registered_metric_has_a_taxonomy_record():
    assert list(INVENTORY) == list(REGISTRY)
    for abbreviation, record in INVENTORY.items():
        assert isinstance(record.get("taxonomy"), dict), abbreviation


PROBED_COUPLING = [
    abbreviation
    for abbreviation, record in INVENTORY.items()
    if record["taxonomy"]["coupling"] not in NOT_PROBED_COUPLING
]


@pytest.mark.parametrize("abbreviation", PROBED_COUPLING)
def test_stored_coupling_matches_shuffle_and_offset_probes(abbreviation):
    taxonomy = INVENTORY[abbreviation]["taxonomy"]
    shuffle, offset, _, _ = probe(abbreviation)
    assert shuffle == (taxonomy["coupling"] == "unpaired")
    assert offset == (taxonomy["coupling"] == "paired_pattern")


@pytest.mark.parametrize("abbreviation", list(REGISTRY))
def test_stored_swap_and_penalty_flags_match_probes(abbreviation):
    taxonomy = INVENTORY[abbreviation]["taxonomy"]
    if taxonomy["coupling"] == "univariate":
        assert taxonomy["swap_invariant"] is None
        assert taxonomy["penalty_symmetric"] is None
        return
    _, _, swap, sign = probe(abbreviation)
    assert swap == taxonomy["swap_invariant"]
    assert sign == taxonomy["penalty_symmetric"]


def test_core_filter_axes_equal_vocabulary_axes():
    from error_metrics import _taxonomy_vocab as vocab
    from error_metrics.core import _TAXONOMY_AXES

    assert tuple(_TAXONOMY_AXES) == vocab.TAXONOMY_AXES
    assert set(vocab.TAXONOMY_AXES) < set(vocab.TAXONOMY_FIELDS)
