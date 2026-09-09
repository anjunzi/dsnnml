from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.service.temporal_field_execution import SHAPE


def source(tmp_path):
    path = tmp_path / "data.npz"
    times = np.arange(40, dtype=np.float64) * 0.1
    fields = np.stack([np.sin(times), np.cos(times), times * 0.1], axis=1)[:, :, None].astype(np.float32)
    np.savez(path, times=times, snapshots=fields)
    return ArtifactRef.from_local_file("temporal-data", path, format="npz")


def request(tmp_path, data, component, upstream=None):
    index = {"PODReducer": 1, "LSTMBlackbox": 2, "PODDecoder": 3}[component]
    port = "snapshots" if index == 1 else "coefficients"
    output = {1: "coefficients", 2: "predicted_coefficients", 3: "reconstructed_field"}[index]
    parameters = {1: {"n_modes": 2}, 2: {"hidden_dims": [4], "epochs": 2}, 3: {}}[index]
    return NodeExecutionRequest(
        request_id=f"request-{index}",
        envelope=NodeExecutionEnvelope(graph_id="temporal-graph", component=component, node_id=f"node-{index}",
                                       stage_id=f"stage-{index}", input_ports=(port,), output_ports=(output,),
                                       inputs={port: data if index == 1 else upstream}, parameters=parameters,
                                       execution_fingerprint=str(index) * 64),
        runtime=NodeRuntimeResources.from_local_workspace("temporal-run", tmp_path, metadata={
            "execution_shape": SHAPE, "executor": "node_process", "source_artifact": data.to_dict(),
            "data_parameters": {"field_variables": ["pressure"], "point_ids": ["a", "b", "c"], "sequence_length": 3},
        }),
    )


def run(request, *, process=False, observer=None, token=None):
    registry = build_production_node_runner_registry(request.envelope.component)
    if process:
        return NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=observer, cancellation_token=token)
    return registry.execute_request(request, observer=observer, cancellation_token=token)


@pytest.mark.parametrize("process", [False, True])
def test_three_real_nodes_deliver_onnx_and_reuse_stages(tmp_path, process):
    data = source(tmp_path)
    observer = StageManifestStore(tmp_path / "stages")
    upstream = None
    for component in ("PODReducer", "LSTMBlackbox", "PODDecoder"):
        req = request(tmp_path, data, component, upstream)
        result = run(req, process=process, observer=observer)
        assert result.component == component
        assert result.cache_hit is False
        repeated = run(req, process=process, observer=observer)
        assert repeated.cache_hit is True
        assert repeated.outputs == result.outputs
        upstream = next(iter(result.output_artifacts.values()))
        assert upstream.local_path().is_file()
    assert upstream.format == "onnx"
    assert upstream.kind == "model"
    summary = result.outputs["summary"]
    assert summary["evaluation"]["sample_count"] == 3
    assert summary["evaluation"]["evaluation_mode"] == "observed_history_one_step"
    card = json.loads((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card["training"]["resume_supported"] is False
    assert card["extra"]["input_shape"] == ["batch", 9]
    assert len(observer.list()) == 3


def test_changed_source_rejected_by_network(tmp_path):
    data = source(tmp_path)
    upstream = run(request(tmp_path, data, "PODReducer")).output_artifacts["coefficients"]
    req = request(tmp_path, data, "LSTMBlackbox", upstream)
    changed = replace(upstream, metadata={**upstream.metadata, "source_identity": "f" * 64})
    req = replace(req, envelope=replace(req.envelope, inputs={"coefficients": changed}))
    with pytest.raises(NodeExecutionError, match="source identity mismatch"):
        run(req)


@pytest.mark.parametrize("mutation", ["shape", "checksum", "node", "basis", "ordinary_lstm"])
def test_lineage_descriptor_rejects_mismatched_identity(tmp_path, mutation):
    data = source(tmp_path)
    pod = run(request(tmp_path, data, "PODReducer")).output_artifacts["coefficients"]
    req = request(tmp_path, data, "LSTMBlackbox", pod)
    result = run(req)
    context = NodeExecutionContext(component=req.envelope.component, node_id=req.envelope.node_id,
                                   stage_id=req.envelope.stage_id, runtime=req.runtime,
                                   execution_fingerprint=req.envelope.execution_fingerprint)
    assert StageManifestStore._lineage_state_is_supported(context, result)
    if mutation == "ordinary_lstm":
        context.runtime = replace(req.runtime, metadata={"execution_shape": "blackbox"})
    else:
        key = {"shape": "execution_shape", "checksum": "checksum", "node": "node_id", "basis": "basis_identity"}[mutation]
        result.outputs["stage_state"][key] = "mismatch"
    assert not StageManifestStore._lineage_state_is_supported(context, result)


def test_export_failure_does_not_publish_card_or_model(tmp_path, monkeypatch):
    import torch

    data = source(tmp_path)
    pod = run(request(tmp_path, data, "PODReducer")).output_artifacts["coefficients"]
    network = run(request(tmp_path, data, "LSTMBlackbox", pod)).output_artifacts["predicted_coefficients"]

    def fail(*args, **kwargs):
        raise RuntimeError("injected export failure")

    monkeypatch.setattr(torch.onnx, "export", fail)
    with pytest.raises(NodeExecutionError, match="injected export failure"):
        run(request(tmp_path, data, "PODDecoder", network))
    assert not (tmp_path / "card.json").exists()
    assert not list((tmp_path / "onnx").iterdir())
    assert network.local_path().is_file()


def test_pre_requested_cancellation_is_propagated(tmp_path):
    data = source(tmp_path)
    token = CancellationToken()
    token.request("stop")
    with pytest.raises(CancellationRequested):
        run(request(tmp_path, data, "PODReducer"), token=token)
    assert not (tmp_path / "temporal").exists()


def test_source_checksum_is_rechecked_by_node_not_only_preflight(tmp_path):
    data = replace(source(tmp_path), checksum="sha256:" + "0" * 64)
    with pytest.raises(NodeExecutionError, match="artifact checksum mismatch"):
        run(request(tmp_path, data, "PODReducer"))
    assert not (tmp_path / "temporal").exists()
