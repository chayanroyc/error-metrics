#!/usr/bin/env python3
"""Validate the metric inventory and render the docs and labels that come from it."""

import argparse
import inspect
import json
import pprint
import re
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping


ROOT = Path(__file__).resolve().parents[1]
INVENTORY_PATH = ROOT / "audit" / "metrics.yaml"


def _load_vocab():
    """Load the stdlib-only vocabulary by path, so the generated taxonomy
    module is not imported while it may be stale or missing."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_taxonomy_vocab", ROOT / "error_metrics" / "_taxonomy_vocab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_VOCAB = _load_vocab()
TAXONOMY_AXES = _VOCAB.TAXONOMY_AXES
TAXONOMY_FIELDS = _VOCAB.TAXONOMY_FIELDS
TAXONOMY_PROPERTY_FIELDS = _VOCAB.TAXONOMY_PROPERTY_FIELDS
TAXONOMY_BOOLEAN_PROPERTIES = _VOCAB.TAXONOMY_BOOLEAN_PROPERTIES
TAXONOMY_VALUES = _VOCAB.TAXONOMY_VALUES
TAXONOMY_PROPERTY_VALUES = _VOCAB.TAXONOMY_PROPERTY_VALUES
TAXONOMY_SCALED = _VOCAB.TAXONOMY_SCALED
TAXONOMY_PATH = ROOT / "docs" / "metric-taxonomy.md"
TAXONOMY_MODULE_PATH = ROOT / "error_metrics" / "_taxonomy.py"
METRICS_DOC_PATH = ROOT / "docs" / "metrics.md"
DETAILS_PATH = ROOT / "docs" / "metric-details.md"
# The line of links at the top of every page in docs/.
DOCS_NAV = (
    "[Home](../README.md) | "
    "[Usage](usage.md) | "
    "[Metrics](metrics.md) | "
    "[Ranking](ranking.md) | "
    "[Error sources](error-sources.md) | "
    "[Intervals](intervals.md) | "
    "[Weights](weights.md) | "
    "[Groups](groups.md) | "
    "[All pages](../README.md#documentation)"
)
METRICS_DOC_START = "<!-- metric-reference:start -->"
METRICS_DOC_END = "<!-- metric-reference:end -->"
METRICS_DOC_HEADER = (
    "| Abbreviation | Metric | Method | Purpose | Range | Ideal | Takes weights | Returns |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
)

RECORD_FIELDS = ("name", "method", "output", "references", "taxonomy")
OUTPUT_FIELDS = ("return_shape", "implemented_range", "ideal_value")
REFERENCE_FIELDS = ("type", "title", "authors_or_organization", "year", "url_or_doi")
REFERENCE_TYPES = {"primary", "authoritative", "secondary"}


def load_inventory(path: Path) -> Dict[str, Any]:
    """Load the JSON-compatible YAML inventory at *path*."""
    with path.open(encoding="utf-8") as inventory_file:
        return json.load(inventory_file)


def _validate_exact_keys(
    value: Mapping[str, Any], expected: tuple, path: str, errors: List[str],
    optional: tuple = (),
) -> None:
    for field in expected:
        if field not in value:
            errors.append(f"{path}.{field}: missing field")
    for field in value:
        if field not in expected and field not in optional:
            errors.append(f"{path}.{field}: unexpected field")


def _validate_string(value: Any, path: str, errors: List[str]) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: expected string")


def _validate_string_list(value: Any, path: str, errors: List[str]) -> None:
    if not isinstance(value, list):
        errors.append(f"{path}: expected list")
        return
    for index, item in enumerate(value):
        _validate_string(item, f"{path}.{index}", errors)


def _validate_object(
    value: Any, expected: tuple, path: str, errors: List[str], optional: tuple = ()
) -> bool:
    if not isinstance(value, dict):
        errors.append(f"{path}: expected object")
        return False
    _validate_exact_keys(value, expected, path, errors, optional)
    return True


def _validate_taxonomy(
    taxonomy: Any, path: str, registry: Mapping[str, Any], errors: List[str]
) -> None:
    if not _validate_object(taxonomy, TAXONOMY_FIELDS, path, errors):
        return
    for field, allowed in TAXONOMY_VALUES.items():
        if field in taxonomy and taxonomy[field] not in allowed:
            errors.append(f"{path}.{field}: unknown value {taxonomy[field]!r}")
    coupling = taxonomy.get("coupling")
    univariate = coupling == "univariate"
    if (taxonomy.get("aspect") == "summary") != univariate:
        errors.append(f"{path}.aspect: 'summary' is for univariate metrics only")
    for field in ("swap_invariant", "penalty_symmetric"):
        value = taxonomy.get(field)
        if univariate and value is not None:
            errors.append(f"{path}.{field}: expected null for a univariate metric")
        if not univariate and field in taxonomy and type(value) is not bool:
            errors.append(f"{path}.{field}: expected boolean")
    paired_point = coupling == "paired_point"
    aggregation = taxonomy.get("aggregation")
    if paired_point and aggregation == "not_applicable":
        errors.append(f"{path}.aggregation: a paired_point metric needs an aggregation")
    if not paired_point and aggregation not in (None, "not_applicable"):
        errors.append(f"{path}.aggregation: expected not_applicable unless coupling is paired_point")
    scaling_order = taxonomy.get("scaling_order")
    if taxonomy.get("scaling") in TAXONOMY_SCALED:
        if scaling_order not in ("per_point", "after_aggregation"):
            errors.append(f"{path}.scaling_order: a scaled metric needs per_point or after_aggregation")
    elif scaling_order not in (None, "not_applicable"):
        errors.append(f"{path}.scaling_order: expected not_applicable unless the metric is scaled")
    properties = taxonomy.get("properties")
    if _validate_object(properties, TAXONOMY_PROPERTY_FIELDS, f"{path}.properties", errors):
        for field in TAXONOMY_BOOLEAN_PROPERTIES:
            if field in properties and type(properties[field]) is not bool:
                errors.append(f"{path}.properties.{field}: expected boolean")
        min_n = properties.get("min_n")
        if "min_n" in properties and (type(min_n) is not int or min_n < 1):
            errors.append(f"{path}.properties.min_n: expected integer >= 1")
        for field, allowed in TAXONOMY_PROPERTY_VALUES.items():
            if field in properties and properties[field] not in allowed:
                errors.append(f"{path}.properties.{field}: unknown value {properties[field]!r}")
    if "note" in taxonomy:
        _validate_string(taxonomy["note"], f"{path}.note", errors)
    partners = taxonomy.get("shares_engine_with")
    if "shares_engine_with" in taxonomy:
        _validate_string_list(partners, f"{path}.shares_engine_with", errors)
        if isinstance(partners, list):
            for name in partners:
                if isinstance(name, str) and name not in registry:
                    errors.append(f"{path}.shares_engine_with: {name!r} is not a registered metric")


def _validate_engine_symmetry(
    metrics: Mapping[str, Any], errors: List[str]
) -> None:
    for abbreviation, record in metrics.items():
        taxonomy = record.get("taxonomy") if isinstance(record, dict) else None
        partners = taxonomy.get("shares_engine_with") if isinstance(taxonomy, dict) else None
        if not isinstance(partners, list):
            continue
        if abbreviation in partners:
            errors.append(f"metrics.{abbreviation}.taxonomy.shares_engine_with: lists itself")
        for name in partners:
            other = metrics.get(name) if isinstance(name, str) else None
            other_tax = other.get("taxonomy") if isinstance(other, dict) else None
            if isinstance(other_tax, dict) and isinstance(other_tax.get("shares_engine_with"), list):
                if abbreviation not in other_tax["shares_engine_with"]:
                    errors.append(
                        f"metrics.{abbreviation}.taxonomy.shares_engine_with: "
                        f"{name} does not list {abbreviation} back"
                    )


def _validate_references(references: Any, path: str, errors: List[str]) -> None:
    if not isinstance(references, list):
        errors.append(f"{path}: expected list")
        return
    for index, reference in enumerate(references):
        reference_path = f"{path}.{index}"
        if not _validate_object(reference, REFERENCE_FIELDS, reference_path, errors):
            continue
        for field in REFERENCE_FIELDS:
            if field in reference and field != "year":
                _validate_string(reference[field], f"{reference_path}.{field}", errors)
        if "year" in reference:
            year = reference["year"]
            if type(year) is not int and year != "unknown":
                errors.append(f"{reference_path}.year: expected integer or 'unknown'")
        if isinstance(reference.get("type"), str) and reference["type"] not in REFERENCE_TYPES:
            errors.append(f"{reference_path}.type: unknown source quality")


def validate_inventory(
    inventory: Mapping[str, Any], registry: Mapping[str, Any]
) -> List[str]:
    """Return deterministic validation errors for *inventory*."""
    errors: List[str] = []
    if not isinstance(inventory, dict):
        return ["inventory: expected object"]
    _validate_exact_keys(inventory, ("schema_version", "metrics"), "inventory", errors)
    if inventory.get("schema_version") != 2:
        errors.append("schema_version: expected 2")
    metrics = inventory.get("metrics")
    if not isinstance(metrics, dict):
        return errors + ["metrics: expected object"]
    if list(metrics) != list(registry):
        errors.append(
            "metrics: registry order mismatch "
            f"(inventory={list(metrics)!r}, registry={list(registry)!r})"
        )
    for abbreviation, record in metrics.items():
        path = f"metrics.{abbreviation}"
        if abbreviation not in registry:
            errors.append(f"{path}: unregistered abbreviation")
            continue
        if not _validate_object(record, RECORD_FIELDS, path, errors):
            continue
        info = registry[abbreviation]
        if record.get("name") != info.name:
            errors.append(f"{path}.name: does not match registry")
        if record.get("method") != info.function.__name__:
            errors.append(f"{path}.method: does not match registry")
        # ideal_note is hand-written, optional, and qualifies the generated ideal_value.
        output = record.get("output")
        if "output" in record and _validate_object(output, OUTPUT_FIELDS, f"{path}.output", errors, ("ideal_note",)):
            for field, value in output.items():
                _validate_string(value, f"{path}.output.{field}", errors)
        if "references" in record:
            _validate_references(record["references"], f"{path}.references", errors)
        if "taxonomy" in record:
            _validate_taxonomy(record["taxonomy"], f"{path}.taxonomy", registry, errors)
    _validate_engine_symmetry(metrics, errors)
    return errors


TAXONOMY_ASPECT_ORDER = (
    "accuracy", "bias", "spread", "association", "distribution_shape",
    "timing", "composite", "decomposed", "summary",
)
TAXONOMY_TABLE_AXES = (
    "coupling", "error_form", "scaling", "scaling_order", "aggregation",
    "swap_invariant", "penalty_symmetric",
)
TAXONOMY_SIGNATURE_AXES = TAXONOMY_TABLE_AXES[:]


def _taxonomy_cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return f"`{value}`"


def _engine_groups(metrics: Mapping[str, Any]) -> List[List[str]]:
    groups: List[List[str]] = []
    seen = set()
    for abbreviation, record in metrics.items():
        partners = record["taxonomy"]["shares_engine_with"]
        if abbreviation in seen or not partners:
            continue
        group = [abbreviation] + [name for name in partners if name in metrics]
        seen.update(group)
        groups.append(group)
    return groups


def _candidate_duplicate_groups(metrics: Mapping[str, Any]) -> List[List[str]]:
    engine_of = {}
    for index, group in enumerate(_engine_groups(metrics)):
        for name in group:
            engine_of[name] = index
    by_signature: Dict[tuple, List[str]] = {}
    for abbreviation, record in metrics.items():
        taxonomy = record["taxonomy"]
        if taxonomy["coupling"] == "univariate":
            continue
        signature = tuple(taxonomy[axis] for axis in TAXONOMY_SIGNATURE_AXES)
        by_signature.setdefault(signature, []).append(abbreviation)
    groups = []
    for members in by_signature.values():
        if len(members) < 2:
            continue
        engines = {engine_of.get(name, ("alone", name)) for name in members}
        if len(engines) == 1:
            continue
        groups.append(members)
    return groups


TAXONOMY_INTRO = DOCS_NAV + """

# Metric taxonomy

This page is generated from the `taxonomy` object of each record in `audit/metrics.yaml`. It labels every registered metric on a fixed set of axes, so a reader can compare metrics that look alike and see where the library repeats itself or has no metric. Each label describes what the library computes by default, not other definitions that share the name.

## Axes

- **coupling**: how predictions are matched to observations.
  - `unpaired` compares the two series as distributions or summaries and ignores the pairing (Bennett et al. 2013, section 4.1).
  - `paired_point` forms point-by-point errors (section 4.2).
  - `paired_pattern` compares how the two series vary together over the whole series, such as correlation (section 4.3).
  - `sequential` uses time order.
  - `mixed` combines components with different coupling.
  - `univariate` reads one series and does not compare.
- **aspect**: the part of the mismatch the metric measures. The values are accuracy, bias, spread, association, distribution shape, timing, composite (one score built from several components), decomposed (a result returned in components), and summary (a plain statistic of one series). Murphy (1988) and Gupta et al. (2009) discuss these aspects.
- **error_form**: the form of the discrepancy. The values are signed, absolute, squared, log ratio, hit rate, rank, distribution distance, dependence, and moments (means, standard deviations and correlation). Botchkarev (2019) lists the point distances as D1 to D5. Bennett et al. (2013), Table 3, lists the hit rates.
- **scaling**: what the error is divided by or compared with. The values are nothing (data units), the observations, the sum of prediction and observation, an observation-mean baseline (as in `NSE`), a persistence baseline (a forecast that repeats the previous observation, as in `MASE`), and dimensionless by construction. Botchkarev (2019) lists the scalings as N1 to N5. Hyndman and Koehler (2006) define the baselines.
- **scaling_order**: for a scaled metric, when the scaling happens.
  - `per_point`: each error is scaled before the average. Example: `MAPE` = 100 * mean(|e| / |obs|). Hyndman and Koehler (2006) call this a relative error.
  - `after_aggregation`: the errors are aggregated first, and the result is then scaled. Example: `MAD` = 100 * mean|e| / mean(obs). Hyndman and Koehler (2006) call this a relative measure. Botchkarev (2019) calls the two forms primary and extended measures.
  - `not_applicable`: the metric is not scaled.
  - A scaled metric of any coupling has `per_point` or `after_aggregation`. A ratio of means or of other aggregates has `after_aggregation`.
- **aggregation**: how point errors combine, for example mean, median or sum. Only point-by-point metrics have one.
- **swap_invariant**: whether swapping predictions and observations leaves the value unchanged.
- **penalty_symmetric**: whether an over-prediction and an under-prediction of the same size get the same penalty.

## Sources

- Hyndman and Koehler (2006), International Journal of Forecasting 22(4):679-688.
- Botchkarev (2019), Interdisciplinary Journal of Information, Knowledge, and Management 14:45-76, doi 10.28945/4184.
- Bennett et al. (2013), Environmental Modelling and Software 40:1-20, doi 10.1016/j.envsoft.2012.09.011, sections 4.1 to 4.3.
- Murphy (1988).
- Gupta et al. (2009).

## How the labels are checked

Running the code gives four labels: the `unpaired` and `paired_pattern` values of coupling, `swap_invariant` and `penalty_symmetric`. `tests/test_taxonomy.py` repeats those runs, so a code change that breaks a label fails the test. A person assigned all other labels. Each record also stores the data requirements and the output shape under `properties`.
"""


def render_taxonomy_markdown(inventory: Mapping[str, Any]) -> str:
    """Render the metric taxonomy tables, duplicate lists and gap list."""
    metrics = inventory["metrics"]
    lines = [TAXONOMY_INTRO.rstrip("\n"), "", "## Metrics by aspect", ""]
    header = ["Metric"] + [axis.replace("_", " ") for axis in TAXONOMY_TABLE_AXES]
    for aspect in TAXONOMY_ASPECT_ORDER:
        members = [
            abbreviation
            for abbreviation, record in metrics.items()
            if record["taxonomy"]["aspect"] == aspect
        ]
        if not members:
            continue
        lines.extend([f"### {aspect.replace('_', ' ').capitalize()} ({len(members)})", ""])
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for abbreviation in members:
            taxonomy = metrics[abbreviation]["taxonomy"]
            cells = [f"`{abbreviation}`"] + [
                _taxonomy_cell(taxonomy[axis]) for axis in TAXONOMY_TABLE_AXES
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## Confirmed duplicates",
            "",
            "The metrics in each group share one computation engine, as their docstrings state. Within a group, the metrics differ only by a scale, a flag, or a special-case rule.",
            "",
        ]
    )
    for group in _engine_groups(metrics):
        lines.append("- " + ", ".join(f"`{name}`" for name in group))
    lines.extend(
        [
            "",
            "## Candidate duplicates",
            "",
            "Each group lists metrics that are not `univariate` and have the same label on coupling, error_form, scaling, scaling_order, aggregation, swap_invariant and penalty_symmetric. Groups that share one engine are left out. Equal labels do not mean equal values. The groups are unconfirmed and mark metrics to compare.",
            "",
        ]
    )
    candidates = _candidate_duplicate_groups(metrics)
    if candidates:
        for group in candidates:
            first = metrics[group[0]]["taxonomy"]
            lines.append(
                "- "
                + ", ".join(f"`{name}`" for name in group)
                + f" (coupling {_taxonomy_cell(first['coupling'])}, error form {_taxonomy_cell(first['error_form'])}, scaling {_taxonomy_cell(first['scaling'])})"
            )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "### Known algebraic relations",
            "",
            "A person wrote these relations. Each was checked against the code on random positive data.",
            "",
            "- `LCE` = 1 - `RAE`. Both divide the sum of absolute errors by the sum of the absolute deviations of the observations from their mean.",
            "- `R2` is the square of `R`.",
            "- `NNSE` = 1 / (2 - `NSE`).",
            "- `sMAPE` = 100 * `FAE` when all prediction and observation values are positive. With mixed signs, the two denominators differ.",
            "- `MFB` and `FB` differ only in how they handle a (0, 0) pair. `MFB` counts the pair as 0. `FB` leaves it out of the mean. Without such pairs, the two are equal. `MFE` and `FAE` have the same relation.",
            "",
            "## Gaps named in the literature",
            "",
            "The library has no metric for these topics. `error_metrics/_metrics/` contains none.",
            "",
            "- Time shift or lag: no cross-correlation function and no lag at maximum correlation (Bennett et al. 2013, Table 6.2). `MASE` and `U2` use time order only for the persistence baseline.",
            "- Event-based scores: `EventScores`, `ClassScores` and `DiagRatios` cover binary events (hits, false alarms, misses and correct negatives against one threshold, Bennett et al. 2013, Table 3, items 3.3 to 3.9, and the binary scores of Naser and Alavi 2023, Table 2). It has no multi-category table and no probability of exceeding a threshold. `FAC2`, `AIndex` and `PCD` are hit rates on a ratio band or on direction, not event scores. `PeakTiming` is the only peak metric. It scores the time offset at observed peaks, not the peak magnitude.",
            "- Per-point benchmark-relative errors: no MRAE or GMRAE of Hyndman and Koehler (2006, section 2.3), which divide each error by the error of a benchmark forecast. The `MRAE` of this library divides by the distance of the observation from the observation mean. `MASE` and `U2` have `after_aggregation` scaling order, because each divides an aggregated error by an aggregated persistence error. `RAE` compares summed errors with an observation-mean baseline, not with a point-by-point benchmark forecast.",
            "",
        ]
    )
    return "\n".join(lines)


def render_taxonomy_module(inventory: Mapping[str, Any]) -> str:
    """Render error_metrics/_taxonomy.py: abbreviation -> taxonomy dict."""
    table = {
        abbreviation: record["taxonomy"]
        for abbreviation, record in sorted(inventory["metrics"].items())
        if "taxonomy" in record
    }
    body = pprint.pformat(table, width=100, sort_dicts=False)
    return (
        '"""Metric taxonomy labels, generated from audit/metrics.yaml.\n\n'
        "Do not edit by hand. Regenerate with\n"
        "`python scripts/audit_metrics.py render --write`; "
        '`render --check` fails when this file is stale.\n"""\n\n'
        f"TAXONOMY = {body}\n"
    )


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def takes_weights(abbreviation: str) -> str:
    """"yes" if a registered metric accepts unequal point_weights, else "no"."""
    sys.path.insert(0, str(ROOT))
    from error_metrics.core import _spec

    return "yes" if _spec(abbreviation).weighted else "no"


def number_of_values(abbreviation: str) -> str:
    """How many numbers a registered metric returns."""
    sys.path.insert(0, str(ROOT))
    from error_metrics.core import _spec

    facts = _spec(abbreviation)
    return str(len(facts.components or [None])) if facts.per_bin_default is None else "`n_bins + 1`"


def canonical_ideal(abbreviation: str) -> str:
    """Ideal value text of a registered metric, built from its registry facts."""
    sys.path.insert(0, str(ROOT))
    from error_metrics.core import NO_IDEAL, _spec

    facts = _spec(abbreviation)
    best = facts.best
    if best is None or best is NO_IDEAL:
        return "No fixed ideal"
    if facts.per_bin_default is not None:
        return "All zeros (length `n_bins + 1`)"
    if isinstance(best, tuple):
        text = ", ".join(_number_text(v) for v in best)
        if facts.trailing_count:
            return (text if len(best) == 1 else "(" + text + ")") + " and the peak count"
        return "(" + text + ")"
    return _number_text(best)


def _metrics_doc_ideal_cell(text: str) -> str:
    """Metric-reference form of canonical ideal text: the number or tuple part in backticks."""
    return re.sub(r"^(\([^)]*\)|-?\d+(?:\.\d+)?)", r"`\1`", text)


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


_RECORD_START = re.compile(r'^    "([^"]+)": \{$', re.MULTILINE)
_JSON_STRING = r'"(?:[^"\\]|\\.)*"'


def sync_inventory_text(text: str, registry: Mapping[str, Any]) -> str:
    """Rewrite name, method and ideal_value of every record from the registry.

    One targeted replacement per field; a field already equal is left byte for byte.
    """
    starts = [(m.group(1), m.start(), m.end()) for m in _RECORD_START.finditer(text)]
    pieces: List[str] = []
    cursor = 0
    for index, (abbreviation, _, body_start) in enumerate(starts):
        end = starts[index + 1][1] if index + 1 < len(starts) else len(text)
        block = text[body_start:end]
        if abbreviation in registry:
            info = registry[abbreviation]
            wanted = {
                "name": info.name,
                "method": info.function.__name__,
                "ideal_value": canonical_ideal(abbreviation),
            }
            for field, value in wanted.items():
                prefix = r"^      " if field != "ideal_value" else r""
                pattern = re.compile(
                    f'({prefix}"{field}": )({_JSON_STRING})', re.MULTILINE
                )
                match = pattern.search(block)
                if match is None or json.loads(match.group(2)) == value:
                    continue
                block = (
                    block[: match.start(2)] + _json_string(value) + block[match.end(2):]
                )
        pieces.append(text[cursor:body_start])
        pieces.append(block)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _metrics_doc_table_bounds(text: str) -> tuple:
    start = text.index(METRICS_DOC_START) + len(METRICS_DOC_START)
    return start, text.index(METRICS_DOC_END)


def render_metrics_doc(text: str, registry: Mapping[str, Any]) -> str:
    """Text of docs/metrics.md with the metric table rebuilt from the registry.

    Purpose and Range are hand-written: they are kept from the existing row.
    """
    start, end = _metrics_doc_table_bounds(text)
    prose: Dict[str, tuple] = {}
    for line in text[start:end].splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            prose[cells[0].strip("`")] = (cells[3], cells[4])
    missing = [abbreviation for abbreviation in registry if abbreviation not in prose]
    if missing:
        raise ValueError(
            "docs/metrics.md metric table has no Purpose and Range row for: "
            + ", ".join(missing)
            + ". Write the row by hand, then rerun."
        )
    rows = list(METRICS_DOC_HEADER)
    for abbreviation, info in registry.items():
        purpose, value_range = prose[abbreviation]
        rows.append(
            f"| `{abbreviation}` | [{info.name}](metric-details.md#{abbreviation.lower()}) | `{info.function.__name__}` | "
            f"{purpose} | {value_range} | "
            f"{_metrics_doc_ideal_cell(canonical_ideal(abbreviation))} | {takes_weights(abbreviation)} | "
            f"{number_of_values(abbreviation)} |"
        )
    return text[:start] + "\n" + "\n".join(rows) + "\n" + text[end:]


DETAILS_INTRO = DOCS_NAV + """

# Metric details

This page has an entry for each metric, in alphabetical order. Open an entry to see the formula, the range, an example, the cases in which the metric is undefined, and the references. The [metric reference](metrics.md#complete-metric-reference) lists all metrics in one table.

In the formulas, `pred` is the predictions, `obs` is the observations, `|x|` is the absolute value of x, and `^` is a power. "Names" lists names that papers use for the metric. The library accepts only the abbreviation in the heading.

`scripts/audit_metrics.py` makes this page from the docstrings in the code. In Python, `help(ErrorMetrics.mean_absolute_error)` prints the same text for one metric.
"""
_DOCSTRING_LABEL = re.compile(r"([A-Z][a-z]+(?: \([^:]*\))?(?: when)?):(?: (.*))?")
_URL = re.compile(r"(https?://\S*[^\s.,;:])")


def _markdown(text: str) -> str:
    """Plain text as markdown: markup characters are escaped and every URL is a link."""
    parts = _URL.split(text)
    parts[::2] = [re.sub(r"([\\`*_\[\]<>~|$])", r"\\\1", part) for part in parts[::2]]
    parts[1::2] = [f"<{url}>" for url in parts[1::2]]
    return "".join(parts)


def _details_entry(abbreviation: str, info: Any) -> List[str]:
    """The lines of one metric: its docstring as a folded list, with the example after the range."""
    text, references = inspect.getdoc(info.function).split("\nReferences:\n")
    head, _, facts = text.partition("\nFormula")
    title, _, description = head.partition("\n")
    items: List[tuple] = []
    for line in ("Formula" + facts).splitlines():
        if line.startswith(" "):
            items[-1][1].append(f"  - {_markdown(line.strip())}")
        elif line:
            match = _DOCSTRING_LABEL.fullmatch(line)
            label, body = match.groups(default="") if match else ("", line)
            items.append((label, [((f"- **{label}:** " if label else "- ") + _markdown(body)).rstrip()]))
    labels = [label for label, _ in items]
    items.insert(labels.index("Range") + 1, items.pop(labels.index("Example")))
    return [
        f"### {abbreviation}", "", "<details>", f"<summary>{info.name}</summary>", "",
        f"**{_markdown(title)}** {_markdown(' '.join(description.split()))}", "",
        f"- **Method:** `{info.function.__name__}`",
        *(line for _, lines in items for line in lines),
        "- **References:**",
        *(f"  - {_markdown(line.strip())}" for line in references.splitlines() if line.strip()),
        "", "</details>", "",
    ]


def render_metric_details(registry: Mapping[str, Any]) -> str:
    """Render docs/metric-details.md from the docstrings of the registered metrics."""
    lines = [DETAILS_INTRO]
    for abbreviation in sorted(registry, key=str.lower):
        lines.extend(_details_entry(abbreviation, registry[abbreviation]))
    return "\n".join(lines)


def _live_registry() -> Mapping[str, Any]:
    sys.path.insert(0, str(ROOT))
    from error_metrics import MetricRegistry

    return MetricRegistry.get_all_metrics()


def _validate_command() -> int:
    inventory = load_inventory(INVENTORY_PATH)
    errors = validate_inventory(inventory, _live_registry())
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"Inventory valid: {len(inventory['metrics'])} metrics")
    return 0


def _render_command(check: bool, write: bool) -> int:
    registry = _live_registry()
    inventory_text = INVENTORY_PATH.read_text(encoding="utf-8")
    synced_text = sync_inventory_text(inventory_text, registry)
    metrics_doc_text = METRICS_DOC_PATH.read_text(encoding="utf-8")
    try:
        metrics_doc_rendered = render_metrics_doc(metrics_doc_text, registry)
    except ValueError as error:
        print(error)
        return 1
    if write and synced_text != inventory_text:
        INVENTORY_PATH.write_text(synced_text, encoding="utf-8")
        print(f"Wrote {INVENTORY_PATH.relative_to(ROOT)}")
    if check and synced_text != inventory_text:
        print(f"Out of date: {INVENTORY_PATH.relative_to(ROOT)}")
        return 1
    taxonomy_rendered = render_taxonomy_markdown(load_inventory(INVENTORY_PATH))
    module_rendered = render_taxonomy_module(load_inventory(INVENTORY_PATH))
    details_rendered = render_metric_details(registry)
    if write:
        TAXONOMY_PATH.write_text(taxonomy_rendered, encoding="utf-8")
        print(f"Wrote {TAXONOMY_PATH.relative_to(ROOT)}")
        TAXONOMY_MODULE_PATH.write_text(module_rendered, encoding="utf-8")
        print(f"Wrote {TAXONOMY_MODULE_PATH.relative_to(ROOT)}")
        METRICS_DOC_PATH.write_text(metrics_doc_rendered, encoding="utf-8")
        print(f"Wrote {METRICS_DOC_PATH.relative_to(ROOT)}")
        DETAILS_PATH.write_text(details_rendered, encoding="utf-8")
        print(f"Wrote {DETAILS_PATH.relative_to(ROOT)}")
        return 0
    if check:
        if not TAXONOMY_PATH.is_file() or TAXONOMY_PATH.read_text(encoding="utf-8") != taxonomy_rendered:
            print(f"Out of date: {TAXONOMY_PATH.relative_to(ROOT)}")
            return 1
        if (not TAXONOMY_MODULE_PATH.is_file()
                or TAXONOMY_MODULE_PATH.read_text(encoding="utf-8") != module_rendered):
            print(f"Out of date: {TAXONOMY_MODULE_PATH.relative_to(ROOT)}")
            return 1
        if metrics_doc_rendered != metrics_doc_text:
            print(f"Out of date: {METRICS_DOC_PATH.relative_to(ROOT)}")
            return 1
        if not DETAILS_PATH.is_file() or DETAILS_PATH.read_text(encoding="utf-8") != details_rendered:
            print(f"Out of date: {DETAILS_PATH.relative_to(ROOT)}")
            return 1
        print(f"Up to date: {INVENTORY_PATH.relative_to(ROOT)}")
        print(f"Up to date: {METRICS_DOC_PATH.relative_to(ROOT)}")
        print(f"Up to date: {TAXONOMY_MODULE_PATH.relative_to(ROOT)}")
        print(f"Up to date: {TAXONOMY_PATH.relative_to(ROOT)}")
        print(f"Up to date: {DETAILS_PATH.relative_to(ROOT)}")
        return 0
    raise AssertionError("render mode not selected")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate", help="validate inventory against live registry")
    render_parser = subparsers.add_parser("render", help="render the generated docs and labels")
    render_mode = render_parser.add_mutually_exclusive_group(required=True)
    render_mode.add_argument("--check", action="store_true")
    render_mode.add_argument("--write", action="store_true")
    args = parser.parse_args()

    if args.command == "validate":
        return _validate_command()
    return _render_command(args.check, args.write)


if __name__ == "__main__":
    raise SystemExit(main())
