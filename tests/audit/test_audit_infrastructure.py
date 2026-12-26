from pathlib import Path
import subprocess
import sys
from copy import deepcopy

from error_metrics import MetricRegistry
from _scripts import audit_script


ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "audit" / "metrics.yaml"
TAXONOMY_PATH = ROOT / "docs" / "metric-taxonomy.md"
SCRIPT_PATH = ROOT / "scripts" / "audit_metrics.py"


def load_audit_module():
    return audit_script()


def valid_record(info):
    return {
        "name": info.name,
        "method": info.function.__name__,
        "output": {"return_shape": "scalar", "implemented_range": "unknown", "ideal_value": "unknown"},
        "references": [],
        "taxonomy": {
            "coupling": "paired_point",
            "aspect": "accuracy",
            "error_form": "absolute",
            "scaling": "none",
            "scaling_order": "not_applicable",
            "aggregation": "mean",
            "swap_invariant": True,
            "penalty_symmetric": True,
            "properties": {
                "requires_nonnegative": False,
                "requires_positive": False,
                "requires_nonzero_obs": False,
                "requires_nonzero_mean": False,
                "requires_time_order": False,
                "min_n": 1,
                "outlier_sensitivity": "moderate",
                "units": "data",
                "output_shape": "scalar",
            },
            "shares_engine_with": [],
            "note": "",
        },
    }


def valid_reference(year):
    return {
        "type": "primary",
        "title": "Source title",
        "authors_or_organization": "Source author",
        "year": year,
        "url_or_doi": "https://example.com/source",
    }


def validate_single(record):
    audit_metrics = load_audit_module()
    abbreviation, info = next(iter(MetricRegistry.get_all_metrics().items()))
    record["name"] = info.name
    record["method"] = info.function.__name__
    return audit_metrics.validate_inventory(
        {"schema_version": 2, "metrics": {abbreviation: record}},
        {abbreviation: info},
    )


def test_inventory_exists_and_uses_schema_version_two():
    assert INVENTORY_PATH.is_file()
    inventory = load_audit_module().load_inventory(INVENTORY_PATH)
    assert inventory["schema_version"] == 2


def test_inventory_matches_live_registry_order_and_identity():
    inventory = load_audit_module().load_inventory(INVENTORY_PATH)
    registry = MetricRegistry.get_all_metrics()

    assert list(inventory["metrics"]) == list(registry)
    assert len(inventory["metrics"]) == len(registry)
    assert [
        (abbreviation, record["name"], record["method"])
        for abbreviation, record in inventory["metrics"].items()
    ] == [
        (
            abbreviation,
            info.name,
            info.function.__name__,
        )
        for abbreviation, info in registry.items()
    ]


def test_inventory_has_no_validation_errors():
    audit_metrics = load_audit_module()
    inventory = audit_metrics.load_inventory(INVENTORY_PATH)
    assert audit_metrics.validate_inventory(
        inventory, MetricRegistry.get_all_metrics()
    ) == []


def test_record_reports_each_missing_field_path():
    fields = ("name", "method", "output", "references", "taxonomy")
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    for field in fields:
        record = valid_record(info)
        del record[field]
        audit = load_audit_module()
        errors = audit.validate_inventory({"schema_version": 2, "metrics": {"MB": record}}, {"MB": info})
        assert f"metrics.MB.{field}: missing field" in errors
    record = valid_record(info)
    record["output"], record["taxonomy"] = {}, {}
    errors = validate_single(record)
    assert "metrics.MB.output.return_shape: missing field" in errors
    assert "metrics.MB.taxonomy.coupling: missing field" in errors


def test_validator_rejects_wrong_types_and_extra_fields():
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    record = valid_record(info)
    record["output"]["return_shape"] = []
    record["output"]["extra"] = "x"
    record["references"] = {}
    record["extra"] = True
    errors = validate_single(record)
    assert "metrics.MB.output.return_shape: expected string" in errors
    assert "metrics.MB.output.extra: unexpected field" in errors
    assert "metrics.MB.references: expected list" in errors
    assert "metrics.MB.extra: unexpected field" in errors


def test_validator_rejects_a_bad_reference():
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    record = valid_record(info)
    record["references"] = [{**valid_reference("2020"), "type": "blog", "extra": True}, "not an object"]
    errors = validate_single(record)
    assert "metrics.MB.references.0.type: unknown source quality" in errors
    assert "metrics.MB.references.0.year: expected integer or 'unknown'" in errors
    assert "metrics.MB.references.0.extra: unexpected field" in errors
    assert "metrics.MB.references.1: expected object" in errors


def test_validate_cli_runs_from_repository_root():
    result = subprocess.run(
        [sys.executable, SCRIPT_PATH, "validate"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Inventory valid: {len(MetricRegistry.get_all_metrics())} metrics\n"


def test_valid_record_has_no_validation_errors():
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    record = valid_record(info)
    record["references"] = [valid_reference(2000)]
    assert validate_single(record) == []


def test_reference_year_accepts_integer_or_exact_unknown():
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    for year in (2000, "unknown"):
        record = valid_record(info)
        record["references"] = [valid_reference(year)]
        assert validate_single(record) == []


def test_reference_year_rejects_other_strings_null_and_bool():
    _, info = next(iter(MetricRegistry.get_all_metrics().items()))
    for year in ("2000", "Unknown", None, True):
        record = valid_record(info)
        record["references"] = [valid_reference(year)]
        assert (
            "metrics.MB.references.0.year: "
            "expected integer or 'unknown'"
        ) in validate_single(record)


def test_taxonomy_report_is_deterministic_and_committed():
    audit_metrics = load_audit_module()
    inventory = audit_metrics.load_inventory(INVENTORY_PATH)

    rendered = audit_metrics.render_taxonomy_markdown(inventory)

    assert rendered == audit_metrics.render_taxonomy_markdown(inventory)
    assert rendered == TAXONOMY_PATH.read_text()
    assert "\u2014" not in rendered


def test_taxonomy_rules_reject_inconsistent_labels():
    info = next(iter(MetricRegistry.get_all_metrics().values()))
    cases = {
        "coupling": ("unpaired", "aggregation: expected not_applicable"),
        "scaling": ("observations", "scaling_order: a scaled metric"),
        "aspect": ("summary", "'summary' is for univariate"),
        "shares_engine_with": (["NOPE"], "not a registered metric"),
    }
    for field, (value, message) in cases.items():
        record = valid_record(info)
        record["taxonomy"][field] = value
        assert any(message in error for error in validate_single(record)), field

    record = valid_record(info)
    record["taxonomy"].update(coupling="unpaired", aspect="bias", aggregation="not_applicable",
                              scaling="observations", scaling_order="not_applicable")
    assert any("scaling_order: a scaled metric" in e for e in validate_single(record))
    record["taxonomy"]["scaling_order"] = "after_aggregation"
    assert not any("scaling_order" in e for e in validate_single(record))

    record = valid_record(info)
    record["taxonomy"]["extra"] = 1
    assert any("extra: unexpected field" in e for e in validate_single(record))


def test_taxonomy_engine_sharing_must_be_symmetric():
    audit_metrics = load_audit_module()
    inventory = audit_metrics.load_inventory(INVENTORY_PATH)
    broken = deepcopy(inventory)
    broken["metrics"]["MAE"]["taxonomy"]["shares_engine_with"] = ["MAGE"]

    errors = audit_metrics.validate_inventory(
        broken, MetricRegistry.get_all_metrics()
    )

    assert any("does not list CRPS back" in error for error in errors)
