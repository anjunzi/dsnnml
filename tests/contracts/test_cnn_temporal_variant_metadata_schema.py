"""Offline v2 documentation contract; not execution or publication approval."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[2] / "contracts"


def documents():
    schema = json.loads((ROOT / "cnn-temporal-inference-metadata-v2.schema.json").read_text(encoding="utf-8"))
    value = json.loads((ROOT / "examples/cnn-temporal-inference-metadata-v2.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema), value


def test_real_synthetic_v2_example_and_definition_schema_agree():
    validator, value = documents()
    validator.validate(value)
    definition = json.loads((ROOT / "cnn-component-definition.schema.json").read_text(encoding="utf-8"))
    definition.pop("$schema")
    definition.pop("title")
    embedded = validator.schema["properties"]["cnn_source_evidence"]["properties"]["structure"]["properties"]["component_definition"]
    assert embedded == definition
    old = json.loads((ROOT / "cnn-temporal-inference-metadata-v1.schema.json").read_text(encoding="utf-8"))
    assert not jsonschema.Draft202012Validator(old).is_valid(value)


@pytest.mark.parametrize("fault", ["unknown", "source_unknown", "axes", "shape", "scale", "definition", "layout"])
def test_variant_schema_rejects_out_of_contract_description(fault):
    validator, original = documents()
    value = copy.deepcopy(original)
    if fault == "unknown":
        value["upload_checkpoint"] = True
    elif fault == "source_unknown":
        value["cnn_source_evidence"]["trusted"] = True
    elif fault == "axes":
        value["cnn_source_evidence"]["structure"]["grid_length"] = 7
    elif fault == "shape":
        value["geometry"]["spatial_shape"] = [2, 3, 4, 5]
    elif fault == "scale":
        value["cnn_source_evidence"]["input_scale"][0] = 0
    elif fault == "definition":
        value["cnn_source_evidence"]["structure"]["component_definition"]["component_id"] = "CNNFieldEncoder"
    else:
        value["inference"]["flatten_order"] = "time_then_unknown"
    assert not validator.is_valid(value)
