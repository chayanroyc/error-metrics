import importlib.util
from pathlib import Path

import pytest

from error_metrics import MetricRegistry

README = Path(__file__).parents[1] / "README.md"
START = "<!-- metric-reference:start -->"
END = "<!-- metric-reference:end -->"
_SPEC = importlib.util.spec_from_file_location(
    "audit_metrics", Path(__file__).parents[1] / "scripts" / "audit_metrics.py")
AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(AUDIT)
FAMILIES_START = "| Family | Relevant abbreviations |"


def test_readme_has_guided_sections():
    text = README.read_text(encoding="utf-8")
    for heading in (
        "## Quick start",
        "## Which metric should I use?",
        "## API patterns",
        "## Metric families",
        "## Complete metric reference",
    ):
        assert heading in text


def test_readme_metric_reference_matches_registry():
    text = README.read_text(encoding="utf-8")
    table = text.split(START, 1)[1].split(END, 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("| `")]
    cells = [
        [cell.strip() for cell in row.strip("|").split("|")]
        for row in rows
    ]
    abbreviations = [row[0].strip("`") for row in cells]
    documented = {
        row[0].strip("`"): row[2].strip("`")
        for row in cells
    }
    registered = [
        (key, info.function.__name__)
        for key, info in MetricRegistry.get_all_metrics().items()
    ]

    assert len(rows) == len(registered)
    assert all(len(row) == 6 for row in cells)
    assert len(abbreviations) == len(set(abbreviations))
    assert abbreviations == [key for key, _ in registered]
    assert documented == dict(registered)


def test_readme_metric_families_partition_registry():
    text = README.read_text(encoding="utf-8")
    table = text.split(FAMILIES_START, 1)[1].split("\n\n", 1)[0]
    abbreviations = [
        token.strip("`")
        for line in table.splitlines()[2:]
        for token in line.split("|")[2].strip().split(", ")
    ]

    assert len(abbreviations) == len(set(abbreviations))
    assert set(abbreviations) == set(MetricRegistry.get_all_metrics())


def test_readme_metric_table_is_the_rendering_of_the_registry():
    text = README.read_text(encoding="utf-8")
    assert AUDIT.render_readme(text, MetricRegistry.get_all_metrics()) == text


def test_readme_ideal_cells_come_from_the_registry_facts():
    text = README.read_text(encoding="utf-8")
    table = text.split(START, 1)[1].split(END, 1)[0]
    for line in table.splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            abbreviation = cells[0].strip("`")
            expected = AUDIT.canonical_ideal(abbreviation)
            assert cells[5].replace("`", "") == expected.replace("`", ""), abbreviation


def test_readme_row_missing_for_a_registered_metric_is_an_error():
    text = README.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("| `MAE` |")]
    with pytest.raises(ValueError, match="MAE"):
        AUDIT.render_readme("\n".join(lines), MetricRegistry.get_all_metrics())
