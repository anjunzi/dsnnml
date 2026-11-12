"""Execution and delivery contracts; no training or public admission claims."""

import pytest

from dsnnml.domain.delivery import DeliveryCapabilityError, delivery_capability_for_profile
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph


def graph():
    return {
        "graph_id": "modal-coefficients-v1", "name": "Modal compensation",
        "training_mode": "staged", "output_node": "modal", "edges": [],
        "nodes": [{"node_id": "modal", "component": "ModalTruncationCompensator",
                   "kind": "neural_network", "trainable": True,
                   "input_ports": ["training_data"], "output_ports": ["high_coefficients"],
                   "parameters": {"n_low": 1}}],
    }


def compile_graph(raw):
    model = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(model, ExecutionPlanner.build(model))


def test_modal_execution_and_onnx_only_delivery():
    profile = compile_graph(graph())
    assert profile.shape is ExecutionShape.MODAL_COMPENSATION
    assert profile.stage_id("ModalTruncationCompensator") == "stage-1"
    capability = delivery_capability_for_profile(profile)
    assert capability.delivery_type == "modal_coefficient_compensator"
    assert capability.downloadable_formats == capability.deployable_formats == ("onnx",)
    assert capability.planned_formats == capability.readiness_checks == ()
    with pytest.raises(DeliveryCapabilityError):
        capability.require("fmu")


@pytest.mark.parametrize("field,value", [
    ("trainable", False), ("kind", "reduction"),
    ("input_ports", ["snapshots"]), ("output_ports", ["predictions"]),
    ("parameters", {}), ("parameters", {"n_low": True}),
    ("parameters", {"n_low": 1, "incremental": {}}),
    ("parameters", {"n_low": 1, "hpo": {}}),
    ("parameters", {"n_low": 1, "component_definition": {}}),
])
def test_modal_invalid_node_rejected(field, value):
    raw = graph()
    raw["nodes"][0][field] = value
    with pytest.raises(ValueError):
        compile_graph(raw)


def test_modal_joint_training_rejected():
    raw = graph()
    raw["training_mode"] = "joint"
    with pytest.raises(ValueError):
        compile_graph(raw)


def test_modal_catalog_matches_execution_parameters():
    from dsnnml.domain.component_registry import component_catalog
    from dsnnml.domain.modal_parameters import DEFAULTS

    entry = next(item.to_dict() for item in component_catalog() if item.component == "ModalTruncationCompensator")
    assert entry["default_parameters"] == DEFAULTS
    schema = entry["parameter_schema"]
    assert schema["required"] == ["n_low"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == set(DEFAULTS) | {"n_low"}
    assert all(value["description_zh"] for value in schema["properties"].values())
    assert "SAC" not in schema["properties"]["hidden"]["description_zh"]
    assert schema["properties"]["n_low"]["maximum"] == 511
    assert schema["properties"]["grad_clip"]["type"] == ["number", "null"]
    contract = entry["node_contracts"][0]
    assert set(contract["parameter_names"]) == set(schema["properties"])
    assert contract["execution_shapes"] == ["modal_compensation_v1"]
