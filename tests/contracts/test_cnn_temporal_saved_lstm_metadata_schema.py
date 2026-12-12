"""Offline saved-LSTM metadata examples; schema is not publication permission."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from dsnnml.domain.cnn_temporal_training import training_parameters_schema

ROOT = Path(__file__).resolve().parents[2] / "contracts"


def documents(source):
    schema = json.loads((ROOT / "cnn-temporal-inference-metadata-v3.schema.json").read_text("utf-8"))
    value = json.loads((ROOT / "examples" / ("cnn-temporal-saved-lstm-" + source + "-v3.json")).read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema), value


@pytest.mark.parametrize("source", ["builtin", "custom"])
def test_original_synthetic_v3_examples_and_definition_contract(source):
    validator, value = documents(source)
    validator.validate(value)
    assert validator.schema["properties"]["lstm_definition"] == training_parameters_schema()["properties"]["component_definition"]
    for version in ("v1", "v2"):
        old = json.loads((ROOT / ("cnn-temporal-inference-metadata-" + version + ".schema.json")).read_text("utf-8"))
        assert not jsonschema.Draft202012Validator(old).is_valid(value)


@pytest.mark.parametrize("source", ["builtin", "custom"])
@pytest.mark.parametrize("fault", ["missing_definition", "layers", "width", "cnn_axes", "source_kind", "resume", "version"])
def test_saved_lstm_schema_rejects_invalid_scope_or_shadow_structure(source, fault):
    validator, original = documents(source)
    value = copy.deepcopy(original)
    if fault == "missing_definition":
        value.pop("lstm_definition")
    elif fault in {"layers", "width"}:
        value["lstm_definition"]["architecture"]["hidden_dims"] = [4] * 5 if fault == "layers" else [513]
    elif fault == "cnn_axes":
        value["cnn_source_evidence"]["structure"]["grid_depth"] = 2
    elif fault == "source_kind":
        value["cnn_source_evidence"]["feature_contract"]["component_identity"] = (
            None if source == "custom" else dict(component_id="custom:cnn", component_version="1", definition_sha256="0" * 64))
    elif fault == "resume":
        value["inference"]["training_resume_supported"] = True
    else:
        value["schema_version"] = "cnn-temporal-inference-metadata-v2"
    assert not validator.is_valid(value)
