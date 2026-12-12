"""The shared contract-test helper must enforce Draft 2020-12, not a subset."""

import copy
import json
from pathlib import Path

import pytest

from tests.contracts.test_file_contracts import _load_schema, _matches, _validate


@pytest.mark.parametrize("schema,value", [
    ({"type": "object", "minProperties": 1}, {}),
    ({"type": "object", "maxProperties": 1}, {"a": 1, "b": 2}),
    ({"type": "object", "additionalProperties": {"type": "string"}}, {"images": 0}),
    ({"type": "array", "uniqueItems": True}, ["x", "x"]),
    ({"type": "number", "exclusiveMinimum": 0}, 0),
    ({"type": "number", "exclusiveMaximum": 1}, 1),
    ({"$defs": {"id": {"type": "string"}}, "$ref": "#/$defs/id"}, 12),
    ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, None),
    ({"anyOf": [{"const": "a"}, {"const": "b"}]}, "c"),
    ({"not": {"const": "forbidden"}}, "forbidden"),
    ({"dependentRequired": {"a": ["b"]}}, {"a": 1}),
    ({"type": "string", "format": "date-time"}, "not-a-time"),
    ({"const": True}, 1),
    ({"enum": [False]}, 0),
    ({"type": "string", "format": "uri"}, "https://example.invalid/bad path"),
    ({"type": "string", "format": "date-time"}, "2026-02-30T00:00:00Z"),
])
def test_standard_constraints_are_not_silently_ignored(schema, value):
    with pytest.raises(AssertionError):
        _validate(schema, value)
    assert not _matches(schema, value)


@pytest.mark.parametrize("fault", ["empty_units", "numeric_units", "duplicate_inputs", "created_at"])
def test_actual_dataset_version_contract_rejects_invalid_metadata(fault):
    path = Path(__file__).resolve().parents[2] / "contracts/examples/dataset-version.cifar100-train-subset-v1.json"
    value = json.loads(path.read_text("utf-8"))
    if fault == "empty_units":
        value["variables"]["variable_units"] = {}
    elif fault == "numeric_units":
        value["variables"]["variable_units"] = {"images": 0}
    elif fault == "duplicate_inputs":
        value["variables"]["inputs"] = ["images", "images"]
    else:
        value["created_at"] = "not-a-time"
    with pytest.raises(AssertionError):
        _validate(_load_schema("dataset-version.schema.json"), value)


def test_local_references_and_valid_formats_preserve_inputs():
    schema = {"$defs": {"time": {"type": "string", "format": "date-time"}},
              "type": "object", "properties": {"timestamp": {"$ref": "#/$defs/time"}}}
    value = {"timestamp": "2026-12-02T00:00:00Z"}
    original = copy.deepcopy((schema, value))
    _validate(schema, value)
    assert (schema, value) == original


def test_nested_failure_preserves_assertion_and_caller_path():
    schema = {"type": "object", "properties": {"units": {"minProperties": 1}}}
    with pytest.raises(AssertionError, match=r"request.*units"):
        _validate(schema, {"units": {}}, path="request")


def test_missing_format_checker_is_explicit_not_silently_valid():
    with pytest.raises(RuntimeError, match="format validator is unavailable"):
        _validate({"format": "not-an-installed-format"}, "anything")


def test_unknown_remote_reference_never_fetches_network(monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        pytest.fail("schema references must never access network")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    from referencing.exceptions import Unresolvable

    with pytest.raises(Unresolvable):
        _validate({"$ref": "https://untrusted.invalid/schema.json"}, {})


@pytest.mark.parametrize("uri", ["file:///tmp/dataset.npz", "s3://bucket/fixed-object?versionId=version-1"])
def test_contract_uri_format_is_not_runtime_admission(uri):
    _validate({"type": "string", "format": "uri"}, uri)
