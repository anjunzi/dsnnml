"""Derived POD metadata contract; not a publication or recovery permit."""

import json
from pathlib import Path

import jsonschema
import pytest

from dsnnml.domain.algorithm_definition import algorithm_definition_schema

ROOT = Path(__file__).resolve().parents[2] / "contracts"


def test_derived_pod_contract_has_its_own_resolvable_identity():
    from tests.contracts.test_file_contracts import _validate

    identity = "https://dsnnml.local/contracts/graph-field-inference-metadata-v3.schema.json"
    schema = json.loads((ROOT / "graph-field-inference-metadata-v3.schema.json").read_text("utf-8"))
    assert schema["$id"] == identity
    value = json.loads((ROOT / "examples/graph-field-derived-pod-fixed-v3.json").read_text("utf-8"))
    _validate({"$ref": identity}, value)


@pytest.mark.parametrize("kind", ["fixed", "automatic"])
def test_derived_pod_original_examples_and_definition_contract(kind):
    schema = json.loads((ROOT / "graph-field-inference-metadata-v3.schema.json").read_text("utf-8"))
    value = json.loads((ROOT / "examples" / ("graph-field-derived-pod-" + kind + "-v3.json")).read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(value)
    for key, expected in algorithm_definition_schema("PODReducer").items():
        assert schema["properties"]["pod_definition"][key] == expected
    assert value["pod_definition"]["configuration"]["n_modes"] == (2 if kind == "fixed" else None)
    assert value["pod_configuration"]["n_modes"] == (2 if kind == "fixed" else 3)
    for version in ("v1", "v2"):
        old = json.loads((ROOT / ("graph-field-inference-metadata-" + version + ".schema.json")).read_text("utf-8"))
        assert not jsonschema.Draft202012Validator(old).is_valid(value)


@pytest.mark.parametrize("damage", ["missing", "boolean", "zero", "algorithm", "threshold", "extra", "version"])
def test_derived_pod_schema_rejects_false_scope_or_invalid_types(damage):
    schema = json.loads((ROOT / "graph-field-inference-metadata-v3.schema.json").read_text("utf-8"))
    value = json.loads((ROOT / "examples/graph-field-derived-pod-automatic-v3.json").read_text("utf-8"))
    if damage == "missing":
        value.pop("pod_definition")
    elif damage == "boolean":
        value["pod_configuration"]["n_modes"] = True
    elif damage == "zero":
        value["pod_configuration"]["n_modes"] = 0
    elif damage == "algorithm":
        value["pod_definition"]["base_component"] = "DMDReducer"
    elif damage == "threshold":
        value["pod_definition"]["configuration"]["energy_threshold"] = 2
    elif damage == "extra":
        value["publication_authorized"] = True
    else:
        value["schema_version"] = "graph-field-inference-metadata-v2"
    assert not jsonschema.Draft202012Validator(schema).is_valid(value)
