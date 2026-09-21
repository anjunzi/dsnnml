from pathlib import Path

import pytest

from dsnnml.domain.delivery import (
    DeliveryArtifactMissingError,
    DeliveryCapabilityError,
    delivery_capability_for_profile,
    evaluate_run_delivery,
    validate_delivery_request,
)
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph


def _profile(graph: dict) -> GraphExecutionProfile:
    if graph["nodes"][0]["component"] == "LSTMBlackbox":
        import yaml

        graph = yaml.safe_load(
            (Path(__file__).resolve().parents[2] / "configs/recipes/blackbox_lstm.yaml").read_text(
                encoding="utf-8"
            )
        )
    model_graph = ModelGraph.from_dict(graph)
    return GraphExecutionProfile.compile(
        model_graph,
        ExecutionPlanner.build(model_graph),
    )


def test_blackbox_distinguishes_onnx_artifact_from_fmu_plan():
    profile = _profile(
        {
            "graph_id": "blackbox",
            "name": "blackbox",
            "nodes": [
                {
                    "node_id": "network",
                    "component": "LSTMBlackbox",
                    "kind": "neural_network",
                    "trainable": True,
                }
            ],
            "output_node": "network",
        }
    )

    capability = delivery_capability_for_profile(profile)

    assert capability.downloadable_formats == ("onnx",)
    assert capability.readiness_checks == ("fmu_emulation",)
    assert capability.planned_formats == ("fmu",)
    with pytest.raises(DeliveryCapabilityError, match="not generated"):
        capability.require("fmu")


def test_reduction_only_delivers_offline_bundle():
    profile = _profile(
        {
            "graph_id": "pod",
            "name": "pod",
            "nodes": [
                {
                    "node_id": "reducer",
                    "component": "PODReducer",
                    "kind": "reduction",
                    "input_ports": ["snapshots"],
                }
            ],
            "output_node": "reducer",
        }
    )

    capability = delivery_capability_for_profile(profile)

    assert capability.delivery_type == "offline_reduction_bundle"
    assert capability.downloadable_formats == ("bundle",)
    assert capability.deployable_formats == ()


def test_requested_delivery_has_no_export_override():
    import inspect

    assert set(inspect.signature(validate_delivery_request).parameters) == {
        "capability",
        "requested_format",
    }


def test_explicit_delivery_request_requires_actual_artifact(tmp_path):
    capability = delivery_capability_for_profile(
        _profile(
            {
                "graph_id": "blackbox",
                "name": "blackbox",
                "nodes": [
                    {
                        "node_id": "network",
                        "component": "LSTMBlackbox",
                        "kind": "neural_network",
                        "trainable": True,
                    }
                ],
                "output_node": "network",
            }
        )
    )

    with pytest.raises(DeliveryArtifactMissingError, match="not produced"):
        evaluate_run_delivery(
            capability,
            requested_format="onnx",
            model_path=tmp_path / "missing.onnx",
            bundle_path=tmp_path / "missing.zip",
            summary={},
        )

    model_path = Path(tmp_path / "model.onnx")
    model_path.write_bytes(b"onnx")
    result = evaluate_run_delivery(
        capability,
        requested_format="onnx",
        model_path=model_path,
        bundle_path=tmp_path / "missing.zip",
        summary={"fmu_ready": True},
    )
    assert result["available_formats"] == ["onnx"]
    assert result["primary_artifact_ready"] is True
    assert result["readiness"]["fmu_emulation"] == "passed"
