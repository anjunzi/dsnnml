"""Minimal CPU evidence for the serialized modal node boundary, not HTTP admission."""

import json

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import build_production_node_runner_registry
from tests.service.test_modal_dataset import artifact


def request(tmp_path):
    ref = artifact(tmp_path)
    workspace = tmp_path / "run"
    workspace.mkdir()
    return NodeExecutionRequest(
        request_id="modal-worker-test",
        envelope=NodeExecutionEnvelope(
            graph_id="modal-graph", component="ModalTruncationCompensator",
            node_id="modal", stage_id="fit", input_ports=("training_data",),
            output_ports=("high_coefficients",),
            inputs={"training_data": ArtifactRef.from_value(ref)},
            parameters={"n_low": 1, "hidden": 4, "epochs": 2, "batch_size": 2},
            execution_fingerprint="modal-worker-fingerprint",
        ),
        runtime=NodeRuntimeResources.from_local_workspace("run", workspace),
    )


def test_modal_spawn_training_and_completed_epoch_resume(tmp_path):
    source = request(tmp_path)
    registry = build_production_node_runner_registry("ModalTruncationCompensator")
    executor = NodeProcessExecutor(timeout_seconds=45)
    restored_request = NodeExecutionRequest.from_json(source.to_json())
    result = executor.execute(registry, restored_request)
    assert (result.component, result.node_id, result.stage_id) == (
        "ModalTruncationCompensator", "modal", "fit")
    assert result.outputs["summary"]["epochs_completed"] == 2
    model_path = result.output_artifacts["high_coefficients"].local_path()
    assert model_path.is_file()
    before = model_path.read_bytes()
    second = executor.execute(registry, restored_request)
    assert second.outputs["summary"]["resumed_from_epoch"] == 2
    assert second.outputs["summary"]["resume_source_job_id"] == "run"
    assert model_path.read_bytes() == before
    card = json.loads((tmp_path / "run/card.json").read_text(encoding="utf-8"))
    assert card["evaluation"]["sample_count"] == 2
    assert not card["evaluation"]["physical_stability_verified"]
    assert (tmp_path / "run/modal/in_progress").is_dir()
    second.to_transport_dict()


@pytest.mark.parametrize("ports", [(), ("predictions",), ("high_coefficients", "extra")])
def test_modal_ports_rejected_before_dataset_or_training(tmp_path, monkeypatch, ports):
    source = request(tmp_path).to_dict()
    source["envelope"]["output_ports"] = list(ports)
    import dsnnml.service.modal_execution as module

    def forbidden(*args, **kwargs):
        pytest.fail("invalid port contract reached dataset loading")

    monkeypatch.setattr(module, "load_modal_dataset", forbidden)
    registry = build_production_node_runner_registry("ModalTruncationCompensator")
    with pytest.raises(NodeExecutionError, match="training_data -> high_coefficients"):
        registry.execute_request(NodeExecutionRequest.from_dict(source))
    assert not (tmp_path / "run/modal").exists()
