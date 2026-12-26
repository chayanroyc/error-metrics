import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from error_metrics import ErrorMetrics, MetricRegistry
from error_metrics.core import _spec
from _metric_probe_kwargs import required_kwargs
from _scripts import audit_script

README = Path(__file__).parents[1] / "README.md"
METRICS_DOC = Path(__file__).parents[1] / "docs" / "metrics.md"
USAGE_DOC = Path(__file__).parents[1] / "docs" / "usage.md"
DETAILS_DOC = Path(__file__).parents[1] / "docs" / "metric-details.md"
START = "<!-- metric-reference:start -->"
END = "<!-- metric-reference:end -->"
AUDIT = audit_script()
FAMILIES_START = "| Family | Relevant abbreviations |"


def test_readme_has_guided_sections():
    text = README.read_text(encoding="utf-8")
    for heading in (
        "## Installation",
        "## Quick start",
        "## I want to know...",
        "## Common tasks",
        "## Documentation",
        "## Contributing",
        "## Citation",
        "## License",
    ):
        assert heading in text


def test_metrics_doc_has_its_sections():
    text = METRICS_DOC.read_text(encoding="utf-8")
    for heading in ("## Metric families", "## Complete metric reference"):
        assert heading in text


def test_usage_doc_has_its_sections():
    text = USAGE_DOC.read_text(encoding="utf-8")
    for heading in (
        "## Start with a core set",
        "## Find metrics by their labels",
        "## Common tasks",
        "## API patterns",
        "## Input validation and missing values",
        "## Performance",
    ):
        assert heading in text


def test_metrics_doc_metric_reference_matches_registry():
    text = METRICS_DOC.read_text(encoding="utf-8")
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
    assert all(len(row) == 8 for row in cells)
    assert len(abbreviations) == len(set(abbreviations))
    assert abbreviations == [key for key, _ in registered]
    assert documented == dict(registered)


def test_metrics_doc_metric_families_partition_registry():
    text = METRICS_DOC.read_text(encoding="utf-8")
    table = text.split(FAMILIES_START, 1)[1].split("\n\n", 1)[0]
    abbreviations = [
        token
        for line in table.splitlines()[2:]
        for token in line.split("|")[2].strip().split(", ")
    ]
    links = [re.fullmatch(r"\[`([^`]+)`\]\(metric-details\.md#(.+)\)", token) for token in abbreviations]
    assert all(links) and all(link[2] == link[1].lower() for link in links)
    abbreviations = [link[1] for link in links]

    assert len(abbreviations) == len(set(abbreviations))
    assert set(abbreviations) == set(MetricRegistry.get_all_metrics())


def test_metrics_doc_metric_table_is_the_rendering_of_the_registry():
    text = METRICS_DOC.read_text(encoding="utf-8")
    assert AUDIT.render_metrics_doc(text, MetricRegistry.get_all_metrics()) == text


def test_metrics_doc_ideal_cells_come_from_the_registry_facts():
    text = METRICS_DOC.read_text(encoding="utf-8")
    table = text.split(START, 1)[1].split(END, 1)[0]
    for line in table.splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            abbreviation = cells[0].strip("`")
            expected = AUDIT.canonical_ideal(abbreviation)
            assert cells[5].replace("`", "") == expected.replace("`", ""), abbreviation


def test_metrics_doc_says_which_metrics_take_weights():
    text = METRICS_DOC.read_text(encoding="utf-8")
    table = text.split(START, 1)[1].split(END, 1)[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    documented = {row[0].strip("`"): row[6] for row in rows}
    assert documented == {key: "yes" if _spec(key).weighted else "no" for key in MetricRegistry.get_all_metrics()}


@pytest.mark.filterwarnings("ignore::error_metrics.MetricWarning")
def test_metrics_doc_says_how_many_numbers_each_metric_returns():
    table = METRICS_DOC.read_text(encoding="utf-8").split(START, 1)[1].split(END, 1)[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    documented = {row[0].strip("`"): row[7] for row in rows}
    rng = np.random.default_rng(0)
    obs = rng.gamma(4.0, 2.0, 60)
    metrics = ErrorMetrics(obs + rng.normal(0, 0.5, 60), obs)
    sizes = {key: np.size(getattr(metrics, info.function.__name__)(**required_kwargs(key)))
             for key, info in MetricRegistry.get_all_metrics().items()}
    assert documented.pop("QuantileDecomposition") == "`n_bins + 1`"
    assert sizes.pop("QuantileDecomposition") == 5  # the default is 4 bins
    assert documented == {key: str(size) for key, size in sizes.items()}


def test_metrics_doc_row_missing_for_a_registered_metric_is_an_error():
    text = METRICS_DOC.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("| `MAE` |")]
    with pytest.raises(ValueError, match="MAE"):
        AUDIT.render_metrics_doc("\n".join(lines), MetricRegistry.get_all_metrics())


def _words(text):
    """The words and numbers of ``text``, sorted, without markup. Backslashes only escape markdown."""
    return sorted(re.findall(r"\w+", text.replace("\\", "")))


def test_metric_details_has_the_whole_docstring_of_every_metric():
    parts = re.split(r"^### (.+)$", DETAILS_DOC.read_text(encoding="utf-8"), flags=re.MULTILINE)
    entries = dict(zip(parts[1::2], parts[2::2]))
    registry = MetricRegistry.get_all_metrics()
    assert parts[1::2] == sorted(registry, key=str.lower)
    for abbreviation, info in registry.items():
        body = re.search(r"</summary>\n(.*)</details>", entries[abbreviation], re.DOTALL).group(1)
        docstring = inspect.getdoc(info.function)
        method = f"Method {info.function.__name__} "
        assert _words(body) == _words(method + docstring), abbreviation


def test_every_metric_in_the_reference_table_links_to_its_details():
    table = METRICS_DOC.read_text(encoding="utf-8").split(START, 1)[1].split(END, 1)[0]
    links = dict(re.findall(r"^\| `([^`]+)` \| \[[^\]]+\]\(metric-details\.md#([^)]+)\) \|", table, re.MULTILINE))
    assert links == {name: name.lower() for name in MetricRegistry.get_all_metrics()}


def test_metric_details_matches_the_docstrings():
    assert DETAILS_DOC.read_text(encoding="utf-8") == AUDIT.render_metric_details(MetricRegistry.get_all_metrics())


@pytest.mark.parametrize("page", ["usage", "ranking", "error-sources", "intervals", "weights", "groups"])
def test_long_pages_start_with_a_list_of_their_sections(page):
    text = re.sub(r"^```.*?^```", "", (METRICS_DOC.parent / f"{page}.md").read_text(encoding="utf-8"), flags=re.M | re.S)
    start = text.split("\n## ", 1)[0]
    listed = re.findall(r"^- \[(.+)\]\(#(.+)\)$", start, flags=re.MULTILINE)
    headings = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
    assert listed == [(h.replace("`", ""), re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")) for h in headings]
