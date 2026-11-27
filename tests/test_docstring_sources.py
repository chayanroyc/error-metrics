"""Keep each metric docstring in sync with its audit/metrics.yaml record."""
import json
from pathlib import Path

import pytest

import error_metrics  # noqa: F401  (registers the metrics)
from error_metrics.core import MetricRegistry

INVENTORY = json.loads(
    (Path(__file__).resolve().parents[1] / "audit" / "metrics.yaml").read_text(encoding="utf-8")
)["metrics"]
ABBREVIATIONS = sorted(MetricRegistry._metrics)


def test_every_registered_metric_has_an_inventory_record():
    assert set(ABBREVIATIONS) <= set(INVENTORY)


@pytest.mark.parametrize("abbr", ABBREVIATIONS)
def test_docstring_names_every_source_in_the_yaml(abbr):
    doc = MetricRegistry._metrics[abbr].function.__doc__ or ""
    for heading in ("References:", "Range:", "Best value:"):
        assert heading in doc, f"{abbr}: docstring lacks {heading!r}"
    for ref in INVENTORY[abbr]["scientific_basis"]["references"]:
        assert ref["url_or_doi"] in doc, f"{abbr}: docstring lacks {ref['url_or_doi']}"
