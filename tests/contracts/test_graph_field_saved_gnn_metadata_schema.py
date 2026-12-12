"""Saved GNN metadata shape is independent of remote publication admission."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from dsnnml.domain.gnn_architecture import gnn_definition_schema

ROOT = Path(__file__).resolve().parents[2] / "contracts"


def documents(kind):
    schema = json.loads((ROOT / "graph-field-inference-metadata-v2.schema.json").read_text("utf-8"))
    value = json.loads((ROOT / "examples" / ("graph-field-saved-gnn-" + kind + "-v2.json")).read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema), value


@pytest.mark.parametrize("kind", ["sage", "gat", "sage-two-vars"])
def test_original_synthetic_saved_gnn_examples_follow_definition_contract(kind):
    validator, value = documents(kind)
    validator.validate(value)
    assert validator.schema["properties"]["gnn_definition"] == gnn_definition_schema()
    old = json.loads((ROOT / "graph-field-inference-metadata-v1.schema.json").read_text("utf-8"))
    assert not jsonschema.Draft202012Validator(old).is_valid(value)
    assert value["inference"]["outputs"][0]["shape"] == ["batch", 16 if kind == "sage-two-vars" else 8]


@pytest.mark.parametrize("kind", ["sage", "gat", "sage-two-vars"])
@pytest.mark.parametrize("damage", ["definition", "layers", "heads", "bool", "basis_rank", "mean_rank", "modes", "dtype", "digest", "version", "extra"])
def test_saved_gnn_schema_rejects_unsupported_descriptions(kind, damage):
    validator, original = documents(kind)
    value = copy.deepcopy(original)
    if damage == "definition":
        value.pop("gnn_definition")
    elif damage == "layers":
        value["gnn_definition"]["architecture"]["n_layers"] = 9
    elif damage == "heads":
        value["gnn_structure"]["n_heads"] = 17
    elif damage == "bool":
        value["gnn_structure"]["n_layers"] = True
    elif damage == "basis_rank":
        value["pod"]["basis_transpose"]["shape"] = [3]
    elif damage == "mean_rank":
        value["pod"]["field_mean"]["shape"] = [1, 8]
    elif damage == "modes":
        value["pod"]["n_modes"] = 513
    elif damage == "dtype":
        value["pod"]["field_mean"]["dtype"] = "float64"
    elif damage == "digest":
        value["graph_checksum"] = "sha256:wrong"
    elif damage == "version":
        value["schema_version"] = "graph-field-inference-metadata-v1"
    else:
        value["training_resume_supported"] = True
    assert not validator.is_valid(value)
