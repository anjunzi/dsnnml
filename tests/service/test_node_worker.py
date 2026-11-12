from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.node_worker import (
    NodeProcessExecutor,
    NodeWorkerTimeoutError,
)
from dsnnml.service.stage_manifest import StageManifestStore


def _process_probe(context):
    workspace = context.runtime.local_workspace()
    counter = workspace / "process-probe-count.txt"
    count = int(counter.read_text(encoding="utf-8")) + 1 if counter.exists() else 1
    counter.write_text(str(count), encoding="utf-8")
    output = workspace / "process-output.json"
    output.write_text(
        json.dumps(
            {
                "run_id": context.runtime.run_id,
                "device": context.runtime.device,
                "parameter": context.parameters["value"],
            }
        ),
        encoding="utf-8",
    )
    return NodeExecutionResult(
        metrics={"process_count": count},
        artifacts={"output": str(output)},
        output_artifacts={
            "result": ArtifactRef.from_local_file(
                f"{context.envelope.graph_id}:{context.node_id}:result",
                output,
                format="application/json",
            )
        },
        outputs={"summary": {"process_count": count}},
    )


def _cancel_probe(context):
    marker = context.runtime.local_workspace() / "cancel-probe-started"
    marker.write_text("started", encoding="utf-8")
    while True:
        context.cancellation_token.raise_if_requested("node_worker_probe_loop")
        time.sleep(0.01)


def _large_response_probe(context):
    (context.runtime.local_workspace() / "response-computed").write_text("done", encoding="utf-8")
    return NodeExecutionResult(outputs={"summary": {"report": "中" * context.parameters["value"]}})


@pytest.mark.parametrize("size", [256, 128 * 1024])
def test_process_executor_returns_large_response_without_pipe_backpressure(tmp_path, size):
    request = _request(tmp_path, component="LargeResponseProbe")
    request.envelope.parameters["value"] = size
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("LargeResponseProbe", _large_response_probe))
    try:
        result = NodeProcessExecutor(timeout_seconds=8).execute(registry, request)
    finally:
        assert (tmp_path / "response-computed").exists(), "worker did not reach response construction"
    assert result.outputs["summary"]["report"] == "中" * size


def _invalid_response_entry(registry, request_json, cancel_event, start_event,
                            response_path, expected_parent_pid, require_containment):
    start_event.wait()
    request = NodeExecutionRequest.from_json(request_json)
    mode = request.envelope.parameters["value"]
    (request.runtime.local_workspace() / "response-directory").write_text(
        str(Path(response_path).parent), encoding="utf-8"
    )
    if mode == "partial":
        Path(response_path).write_bytes(b'{"status":')
    elif mode == "oversize":
        Path(response_path).write_bytes(b" " * (16 * 1024 * 1024 + 1))
    elif mode == "abnormal":
        Path(response_path).write_text(json.dumps({
            "schema_version": "1.0", "request_id": request.request_id,
            "status": "succeeded", "result": NodeExecutionResult().to_transport_dict(),
        }), encoding="utf-8")
        os._exit(7)


def _wrong_result_identity_entry(registry, request_json, cancel_event, start_event,
                                 response_path, expected_parent_pid, require_containment):
    start_event.wait()
    request = NodeExecutionRequest.from_json(request_json)
    raw = NodeExecutionResult().to_transport_dict()
    raw.update(component=request.envelope.component, node_id=request.envelope.node_id,
               stage_id=request.envelope.stage_id)
    raw[request.envelope.parameters["value"]] = "wrong-owner"
    workspace = request.runtime.local_workspace()
    (workspace / "response-directory").write_text(str(Path(response_path).parent), encoding="utf-8")
    (workspace / "child-pid").write_text(str(os.getpid()), encoding="utf-8")
    Path(response_path).write_text(json.dumps({
        "schema_version": "1.0", "request_id": request.request_id,
        "status": "succeeded", "result": raw}), encoding="utf-8")


@pytest.mark.parametrize("field", ["component", "node_id", "stage_id"])
def test_process_executor_rejects_success_result_for_another_node(tmp_path, monkeypatch, field):
    import dsnnml.service.node_worker as worker

    monkeypatch.setattr(worker, "_node_worker_entry", _wrong_result_identity_entry)
    request = _request(tmp_path)
    request.envelope.parameters["value"] = field
    observer = StageManifestStore(tmp_path / "stages")
    before = request.to_json()
    with pytest.raises(NodeExecutionError, match="result identity"):
        NodeProcessExecutor(timeout_seconds=10).execute(NodeRunnerRegistry(), request, observer=observer)
    assert int((tmp_path / "child-pid").read_text()) != os.getpid()
    assert request.to_json() == before
    assert observer.list()[0]["status"] == "failed"
    assert observer.list()[0]["cache_reusable"] is False
    assert not Path((tmp_path / "response-directory").read_text()).exists()


@pytest.mark.parametrize("mode,message", [
    ("partial", "invalid JSON"),
    ("oversize", "exceeds 16 MiB"),
    ("abnormal", "exited abnormally"),
    ("missing", "without a response"),
])
def test_process_executor_rejects_invalid_response_and_cleans_file(tmp_path, monkeypatch, mode, message):
    import dsnnml.service.node_worker as worker

    monkeypatch.setattr(worker, "_node_worker_entry", _invalid_response_entry)
    request = _request(tmp_path)
    request.envelope.parameters["value"] = mode
    with pytest.raises(NodeExecutionError, match=message):
        NodeProcessExecutor(timeout_seconds=10).execute(NodeRunnerRegistry(), request)
    response_directory = Path((tmp_path / "response-directory").read_text(encoding="utf-8"))
    assert not response_directory.exists()


def test_process_executor_rejects_oversize_result_without_truncating(tmp_path):
    request = _request(tmp_path, component="LargeResponseProbe")
    request.envelope.parameters["value"] = 6 * 1024 * 1024
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("LargeResponseProbe", _large_response_probe))
    with pytest.raises(NodeExecutionError, match="store large data as artifacts"):
        NodeProcessExecutor(timeout_seconds=15).execute(registry, request)


def _uncooperative_process_tree_probe(context):
    workspace = context.runtime.local_workspace()
    heartbeat = workspace / "node-grandchild-heartbeat"
    script = (
        "import pathlib, sys, time\n"
        "path = pathlib.Path(sys.argv[1])\n"
        "for _ in range(400):\n"
        "    path.write_text(str(time.monotonic()), encoding='utf-8')\n"
        "    time.sleep(0.05)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(heartbeat)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (workspace / "node-grandchild-pid").write_text(
        str(child.pid),
        encoding="utf-8",
    )
    (workspace / "node-process-tree-started").write_text(
        "ready",
        encoding="utf-8",
    )
    while True:
        time.sleep(0.05)


def _wait_path(path, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert path.exists()


def _assert_heartbeat_stopped(path):
    _wait_path(path)
    time.sleep(0.2)
    stopped_value = path.read_text(encoding="utf-8")
    time.sleep(0.35)
    assert path.read_text(encoding="utf-8") == stopped_value


def _request(tmp_path, *, component="ProcessProbe"):
    envelope = NodeExecutionEnvelope(
        graph_id="worker-graph",
        component=component,
        node_id="worker-node",
        stage_id="stage-1",
        output_ports=("result",) if component == "ProcessProbe" else (),
        parameters={"value": 42},
        execution_fingerprint="f" * 64,
    )
    runtime = NodeRuntimeResources.from_local_workspace(
        "run-1",
        tmp_path,
        device="cpu",
        metadata={"attempt": 1},
    )
    return NodeExecutionRequest(
        request_id=f"request-{component}",
        envelope=envelope,
        runtime=runtime,
    )


def test_node_execution_request_round_trips_json(tmp_path):
    request = _request(tmp_path)

    restored = NodeExecutionRequest.from_json(request.to_json())

    assert restored == request
    assert restored.runtime.local_workspace() == tmp_path.resolve()


def test_runtime_resources_resolve_only_workspace_owned_paths_and_sibling_runs(tmp_path):
    current = tmp_path / "current"
    sibling = tmp_path / "source"
    current.mkdir()
    sibling.mkdir()
    runtime = NodeRuntimeResources.from_local_workspace("current", current)

    assert runtime.workspace_path("onnx/model.onnx") == (
        current / "onnx" / "model.onnx"
    ).resolve()
    assert runtime.sibling_workspace("source") == sibling.resolve()
    with pytest.raises(ValueError, match="escapes"):
        runtime.workspace_path("../outside.txt")
    with pytest.raises(ValueError, match="run_id is invalid"):
        runtime.sibling_workspace("../source")


def test_process_executor_consumes_request_and_reuses_manifest(tmp_path):
    request = _request(tmp_path)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    observer = StageManifestStore(tmp_path / "stages")
    executor = NodeProcessExecutor(timeout_seconds=10.0)

    first = executor.execute(registry, request, observer=observer)
    restored = executor.execute(registry, request, observer=observer)

    assert first.metrics == {"process_count": 1}
    assert first.output_artifacts["result"].local_path().is_file()
    assert restored.cache_hit is True
    assert restored.outputs == first.outputs
    assert (tmp_path / "process-probe-count.txt").read_text(encoding="utf-8") == "1"
    manifest = observer.list()[0]
    assert manifest["execution_envelope"]["node_id"] == "worker-node"
    assert manifest["cache_hit_count"] == 1


def test_process_executor_runs_production_reducer_without_local_payload(tmp_path):
    import pandas as pd

    from dsnnml.service.gnn_execution import execute_pod_component

    source = tmp_path / "snapshots.parquet"
    pd.DataFrame(
        {
            "time": list(range(12)),
            "field_a": [float(index) for index in range(12)],
            "field_b": [float(index * index) for index in range(12)],
        }
    ).to_parquet(source)
    envelope = NodeExecutionEnvelope(
        graph_id="reduction-graph",
        component="PODReducer",
        node_id="reducer",
        stage_id="stage-1",
        input_ports=("snapshots",),
        inputs={
            "snapshots": ArtifactRef.from_local_file(
                "snapshots-v1",
                source,
                format="parquet",
            )
        },
        parameters={
            "time_column": "time",
            "columns": ["field_a", "field_b"],
            "n_modes": 1,
        },
        execution_fingerprint="a" * 64,
    )
    request = NodeExecutionRequest(
        request_id="request-production-reducer",
        envelope=envelope,
        runtime=NodeRuntimeResources.from_local_workspace(
            "reduction-run",
            tmp_path,
            metadata={"executor": "node_process"},
        ),
    )
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", execute_pod_component))
    observer = StageManifestStore(tmp_path / "stages")

    result = NodeProcessExecutor(timeout_seconds=20.0).execute(
        registry,
        request,
        observer=observer,
    )

    assert result.outputs["summary"]["component"] == "PODReducer"
    assert (tmp_path / "bundle" / "reduction_bundle.zip").is_file()
    # Raw node output is immutable; the outer production runner makes the public card.
    assert Path(result.artifacts["card"]) == tmp_path / "reduction/card.json"
    assert Path(result.artifacts["card"]).is_file()
    manifest = observer.list()[0]
    assert manifest["execution_runtime"] == {
        "run_id": "reduction-run",
        "device": "cpu",
        "executor": "node_process",
    }
    assert "workspace_uri" not in manifest["execution_runtime"]


def test_process_executor_runs_graph_field_pod_from_npz_artifact(tmp_path):
    import numpy as np
    import torch

    from dsnnml.service.gnn_execution import execute_pod_component

    source = tmp_path / "field-training.npz"
    np.savez(
        source,
        conditions=np.arange(16, dtype=np.float32).reshape(8, 2),
        fields=np.arange(32, dtype=np.float32).reshape(8, 4),
    )
    envelope = NodeExecutionEnvelope(
        graph_id="field-graph",
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        input_ports=("snapshots",),
        output_ports=("coefficients",),
        inputs={
            "snapshots": ArtifactRef.from_local_file(
                "field-training-v1",
                source,
                format="npz",
            )
        },
        parameters={"n_modes": 2},
        execution_fingerprint="b" * 64,
    )
    request = NodeExecutionRequest(
        request_id="request-graph-field-pod",
        envelope=envelope,
        runtime=NodeRuntimeResources.from_local_workspace(
            "field-run",
            tmp_path,
            metadata={
                "executor": "node_process",
                "execution_shape": "graph_native_explicit_field",
                "field_variables": ["distortion"],
                "split_seed": 42,
                "train_rows": 5,
                "pod_n_modes": 2,
                "pod_energy_threshold": 0.99,
            },
        ),
    )
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", execute_pod_component))

    result = NodeProcessExecutor(timeout_seconds=20.0).execute(
        registry,
        request,
        observer=StageManifestStore(tmp_path / "stages"),
    )

    checkpoint_path = result.output_artifacts["coefficients"].local_path()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["component"] == "PODReducer"
    assert checkpoint["fit_report"]["n_modes"] == 2
    assert result.outputs["stage_state"]["checkpoint_sha256"] == (
        result.output_artifacts["coefficients"].checksum.split(":", 1)[-1]
    )


def test_process_executor_propagates_cooperative_cancellation(tmp_path):
    request = _request(tmp_path, component="CancelProbe")
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CancelProbe", _cancel_probe))
    observer = StageManifestStore(tmp_path / "stages")
    executor = NodeProcessExecutor(
        timeout_seconds=10.0,
        cancel_grace_seconds=2.0,
    )
    token = CancellationToken()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            executor.execute,
            registry,
            request,
            observer=observer,
            cancellation_token=token,
        )
        marker = tmp_path / "cancel-probe-started"
        deadline = time.monotonic() + 10.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        token.request("operator stop")
        with pytest.raises(CancellationRequested) as captured:
            future.result(timeout=10.0)

    assert captured.value.reason == "operator stop"
    assert captured.value.safe_point == "node_worker_probe_loop"
    manifest = observer.list()[0]
    assert manifest["status"] == "canceled"
    assert manifest["cancel_safe_point"] == "node_worker_probe_loop"


def test_process_executor_forced_cancel_terminates_grandchild_tree(tmp_path):
    request = _request(tmp_path, component="ProcessTreeProbe")
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner("ProcessTreeProbe", _uncooperative_process_tree_probe)
    )
    observer = StageManifestStore(tmp_path / "stages")
    executor = NodeProcessExecutor(
        timeout_seconds=10.0,
        cancel_grace_seconds=0.15,
    )
    token = CancellationToken()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            executor.execute,
            registry,
            request,
            observer=observer,
            cancellation_token=token,
        )
        _wait_path(tmp_path / "node-process-tree-started")
        _wait_path(tmp_path / "node-grandchild-heartbeat")
        token.request("operator hard stop")
        with pytest.raises(CancellationRequested) as captured:
            future.result(timeout=10.0)

    assert captured.value.safe_point == (
        "node_process_terminated_after_cancel_grace"
    )
    termination = captured.value.process_termination
    assert termination["requested_scope"] == "process_tree"
    assert termination["attempted_backend"] in {
        "windows_job_object",
        "windows_taskkill",
        "posix_process_group",
    }
    assert termination["tree_termination_succeeded"] is True
    assert termination["process_terminated"] is True
    _assert_heartbeat_stopped(tmp_path / "node-grandchild-heartbeat")

    manifest = observer.list()[0]
    assert manifest["status"] == "canceled"
    assert manifest["process_termination"] == termination


def test_process_executor_timeout_terminates_grandchild_tree(tmp_path):
    request = _request(tmp_path, component="ProcessTreeProbe")
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner("ProcessTreeProbe", _uncooperative_process_tree_probe)
    )
    observer = StageManifestStore(tmp_path / "stages")

    with pytest.raises(NodeExecutionError) as captured:
        NodeProcessExecutor(
            timeout_seconds=8.0,
            cancel_grace_seconds=0.15,
        ).execute(registry, request, observer=observer)

    assert isinstance(captured.value.cause, NodeWorkerTimeoutError)
    termination = captured.value.cause.process_termination
    assert termination["reason"] == "node_timeout"
    assert termination["requested_scope"] == "process_tree"
    assert termination["tree_termination_succeeded"] is True
    assert termination["process_terminated"] is True
    _assert_heartbeat_stopped(tmp_path / "node-grandchild-heartbeat")

    manifest = observer.list()[0]
    assert manifest["status"] == "failed"
    assert manifest["process_termination"] == termination
