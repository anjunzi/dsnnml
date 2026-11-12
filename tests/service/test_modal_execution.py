import json

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.modal_execution import execute_modal_compensator
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from tests.service.test_modal_dataset import artifact


def test_actual_minimal_node_delivery(tmp_path):
    ref = artifact(tmp_path)
    workspace = tmp_path / "run"
    workspace.mkdir()
    (workspace / "events.jsonl").write_text('{"event":"existing-event"}\n', encoding="utf-8")
    context = NodeExecutionContext(component="ModalTruncationCompensator", node_id="modal", stage_id="fit",
        inputs={"training_data": ArtifactRef.from_value(ref)}, execution_fingerprint="modal-test",
        runtime=NodeRuntimeResources.from_local_workspace("run", workspace),
        payload={"parameters": {"n_low": 1, "hidden": 4, "epochs": 2, "batch_size": 2}})
    result = execute_modal_compensator(context)
    assert result.outputs["summary"]["epochs_completed"] == 2
    assert result.outputs["summary"]["checkpoint_cleanup_deferred"]
    assert result.output_artifacts["high_coefficients"].local_path().is_file()
    assert result.output_artifacts["high_coefficients"].local_path() == workspace / "onnx/blackbox_step.onnx"
    card = json.loads((workspace / "card.json").read_text(encoding="utf-8"))
    assert card["evaluation"]["sample_count"] == 2
    assert card["evaluation"]["coefficient_mse"] >= 0
    assert card["input_variables"] == ["mode_0"]
    assert card["output_variables"] == ["mode_1", "mode_2"]
    assert not card["evaluation"]["pod_fit_partition_verified"]
    result.to_transport_dict()
    restored = execute_modal_compensator(context)
    assert restored.outputs["summary"]["resumed_from_epoch"] == 2
    assert restored.outputs["summary"]["resume_source_job_id"] == "run"
    events = [json.loads(line) for line in (workspace / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0] == {"event": "existing-event"}
    training = events[1:]
    assert all(event["phase"] == "training" and event["component"] == "ModalTruncationCompensator"
               and event["node_id"] == "modal" and event["stage_id"] == "fit" for event in training)
    epochs = [event for event in training if event["event"] == "epoch"]
    assert [event["epoch"] for event in epochs] == [1, 2]
    starts = [event for event in training if event["event"] == "run_start"]
    assert [event["resumed_from_epoch"] for event in starts] == [0, 2]
    assert len([event for event in training if event["event"] == "run_end"]) == 2
