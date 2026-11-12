"""Real supervisor plus synthetic delivery bytes; no training or ONNX claim."""

import json
import os

import pytest

from dsnnml.service.anomaly_search_evidence import search_identity
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.anomaly_search_supervision import inspect_anomaly_delivery
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_search_execution import context


def synthetic_delivery(context):
    workspace = context.runtime.local_workspace()
    root = workspace / "anomaly-search"
    root.mkdir()
    state = dict(schema_version="1.1", phase="completed", run_id=context.runtime.run_id,
        node_id=context.node_id, dataset_sha256="0" * 64, elapsed_seconds=0.,
        search_identity=search_identity(context, "0" * 64, plan_anomaly_search(context)))
    (root / "progress.json").write_text(json.dumps(state), encoding="utf-8")
    artifacts = {"model": "onnx/blackbox_step.onnx", "checkpoint": "anomaly/transformer_anomaly.pt",
                 "report": "anomaly/report.json", "base_card": "anomaly/card.json"}
    for key, relative in list(artifacts.items()):
        path = workspace / relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"synthetic evidence, not a real model")
        artifacts[key] = str(path)
    return NodeExecutionResult(artifacts=artifacts, outputs={"summary": {"synthetic": True}})


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence")
def test_successful_delivery_requires_matching_stage_and_bytes(tmp_path):
    source = context(tmp_path)
    envelope = NodeExecutionEnvelope(graph_id="delivery-evidence", component=source.component,
        node_id=source.node_id, stage_id=source.stage_id, input_ports=("training_data",),
        output_ports=("anomaly_scores",), inputs=source.inputs, parameters=source.parameters,
        execution_fingerprint=source.execution_fingerprint)
    request = NodeExecutionRequest(request_id="delivery-evidence", envelope=envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, synthetic_delivery))
    workspace = source.runtime.local_workspace()
    NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
        registry, request, observer=StageManifestStore(workspace / "stages"))
    evidence = inspect_anomaly_delivery(request)
    assert evidence["run_success_authorized"] is False
    assert evidence["result"].outputs["summary"] == {"synthetic": True}
    stage = next((workspace / "stages").glob("*.json"))
    original = stage.read_bytes()
    for field, value in (("execution_request_id", "different"), ("status", "failed"),
                         ("execution_fingerprint", "different"), ("artifacts", {})):
        try:
            changed = json.loads(original)
            changed[field] = value
            stage.write_text(json.dumps(changed), encoding="utf-8")
            with pytest.raises(ValueError):
                inspect_anomaly_delivery(request)
        finally:
            stage.write_bytes(original)
    model = workspace / "onnx/blackbox_step.onnx"
    raw = model.read_bytes()
    try:
        model.write_bytes(b"x" * len(raw))
        with pytest.raises(ValueError, match="digest"):
            inspect_anomaly_delivery(request)
    finally:
        model.write_bytes(raw)
    assert inspect_anomaly_delivery(request)["stage_sha256"] == evidence["stage_sha256"]
    assert stage.read_bytes() == original
