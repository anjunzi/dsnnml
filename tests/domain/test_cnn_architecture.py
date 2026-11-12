"""Definition and local JSON checks; no model initialization or training."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.domain.cnn_architecture import (
    cnn_definition_schema,
    cnn_parameter_count,
    validate_cnn_definition,
    validate_cnn_design_parameters,
)


def draft():
    return {"schema_version": "1.0", "component_id": "custom:thermal-cnn", "component_version": "1",
            "display_name": "温度场自定义 CNN", "base_component": "CNNFieldEncoder",
            "architecture": {"contract": "cnn-sequential-v1", "global_pool": "avg",
                "blocks": [
                    {"out_channels": 4, "kernel_size": 3, "batch_norm": True, "activation": "relu"},
                    {"out_channels": 6, "kernel_size": 1, "batch_norm": False, "activation": "tanh"},
                ],
                "head": {"hidden_dims": [5], "activation": "relu", "dropout": 0.2}}}


def definition():
    return validate_cnn_definition(draft(), require_digest=False)


def test_identity_is_deterministic_owned_and_pinned():
    raw = draft()
    before = copy.deepcopy(raw)
    sealed = validate_cnn_definition(raw, require_digest=False)
    assert raw == before and "definition_sha256" not in raw
    assert validate_cnn_definition(sealed) == sealed
    assert validate_cnn_definition(dict(reversed(list(raw.items()))), require_digest=False) == sealed
    sealed["architecture"]["blocks"][0]["out_channels"] = 5
    assert raw == before
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_cnn_definition(sealed)
    with pytest.raises(ValueError, match="definition_sha256.*required"):
        validate_cnn_definition(raw)


@pytest.mark.parametrize("path,value", [
    (("extra",), 1), (("component_id",), "CNNFieldEncoder"), (("component_version",), "../x"),
    (("display_name",), "  "), (("base_component",), "LSTMBlackbox"), (("schema_version",), "2.0"),
    (("architecture", "contract"), "python"), (("architecture", "global_pool"), "median"),
    (("architecture", "blocks"), []), (("architecture", "blocks"), [None]),
    (("architecture", "blocks", 0, "out_channels"), True), (("architecture", "blocks", 0, "out_channels"), 513),
    (("architecture", "blocks", 0, "kernel_size"), True), (("architecture", "blocks", 0, "kernel_size"), 2),
    (("architecture", "blocks", 0, "batch_norm"), 1), (("architecture", "blocks", 0, "activation"), "eval"),
    (("architecture", "blocks", 0, "stride"), 2), (("architecture", "head", "hidden_dims"), [True]),
    (("architecture", "head", "hidden_dims"), [1, 2, 3, 4]), (("architecture", "head", "dropout"), True),
    (("architecture", "head", "dropout"), float("nan")), (("architecture", "head", "dropout"), 0.9),
    (("architecture", "head", "activation"), "eval"), (("architecture", "head", "hidden_dims"), []),
])
def test_unknown_or_unsafe_design_is_rejected(path, value):
    raw = draft()
    target = raw
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate_cnn_definition(raw, require_digest=False)


def test_budget_checked_before_allocating_model():
    raw = draft()
    raw["architecture"]["blocks"] = [dict(out_channels=512, kernel_size=7, batch_norm=True, activation="relu")] * 8
    with pytest.raises(ValueError, match="5000000"):
        validate_cnn_definition(raw, require_digest=False)
    with pytest.raises(ValueError, match="5000000"):
        cnn_parameter_count(definition(), 1_000_000, 2)


@pytest.mark.parametrize("conflict", ["channels", "kernel_size"])
def test_design_has_no_competing_structure_source(conflict):
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_cnn_design_parameters({"component_definition": definition(), conflict: None})


def test_runtime_defaults_do_not_inject_builtin_architecture():
    from dsnnml.service.cnn_execution import _parameters

    values = {"input_variables": ["x"], "output_variables": ["y"], "grid_height": 2, "grid_width": 2,
              "component_definition": definition()}
    resolved = _parameters(SimpleNamespace(parameters=values))
    assert "channels" not in resolved and "kernel_size" not in resolved
    assert resolved["epochs"] == 20 and resolved["component_definition"] == values["component_definition"]


def test_schema_example_and_generated_sources_agree():
    from scripts.build_cnn_design_contract import documents

    root = Path(__file__).resolve().parents[2]
    for name, document in documents().items():
        assert json.loads((root / name).read_text(encoding="utf-8")) == document
    assert json.loads((root / "contracts/examples/cnn-component-definition.json").read_text(encoding="utf-8")) == definition()
    from dsnnml.domain.component_registry import component_catalog

    cnn = next(item for item in component_catalog() if item.component == "CNNFieldEncoder").to_dict()
    assert cnn["parameter_schema"]["properties"]["component_definition"]["required"] == cnn_definition_schema()["required"]


@pytest.mark.parametrize("key,value", [("input_variables", None), ("output_variables", []), ("input_variables", [False])])
def test_malformed_binding_rejected_before_model_allocation(key, value):
    parameters = {"component_definition": definition(), "input_variables": ["x"], "output_variables": ["y"]}
    parameters[key] = value
    with pytest.raises(ValueError, match="variable names"):
        validate_cnn_design_parameters(parameters)


def test_misplaced_definition_is_not_silently_dropped():
    from dsnnml.domain.model_graph import ComponentNode

    with pytest.raises(ValueError, match="belongs in node.parameters"):
        ComponentNode.from_dict({"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network",
                                 "component_definition": definition()})
