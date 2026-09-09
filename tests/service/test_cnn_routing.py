"""CNN request transport and service-owned routing, independent of model fitting."""

from __future__ import annotations

import json
import pickle
from dataclasses import replace
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
)
from dsnnml.service.runner import (
    DefaultJobRunner,
    JobContext,
    build_production_node_runner_registry,
)
from dsnnml.service.stage_manifest import StageManifestStore, stage_fingerprint
from tests.domain.test_cnn_production import _graph


class _RecordingBackend:
    """Replace only the worker boundary; these tests do not claim to train ONNX."""

    kind = NodeExecutorKind.NODE_PROCESS

    def __init__(self):
        self.requests = []

    def execute(self, request, *, observer=None, payload=None, cancellation_token=None):
        assert payload is None
        assert observer is not None
        # Round-trip the exact protocol consumed by a spawned worker.
        self.requests.append(NodeExecutionRequest.from_json(request.to_json()))
        return NodeExecutionResult(
            outputs={
                "summary": {
                    "component": "CNNFieldEncoder",
                    "rmse": 0.125,
                }
            }
        )


def _context(tmp_path, *, device="cpu", overrides=None):
    artifact_path = tmp_path / "worker-input.npz"
    artifact_path.write_bytes(b"worker-boundary-fixture-not-read-by-routing")
    artifact = ArtifactRef.from_local_file("grids", artifact_path, format="npz")
    workspace = tmp_path / "run"
    workspace.mkdir()
    graph = _graph()
    return JobContext(
        job_id="run",
        config_path="",
        shared_defaults_path="",
        device=device,
        job_dir=workspace,
        events_path=workspace / "events.jsonl",
        card_path=workspace / "card.json",
        model_path=workspace / "onnx" / "blackbox_step.onnx",
        overrides=overrides or {},
        extra={
            "model_graph": graph,
            "production_order": {
                "recipe_snapshot": graph,
                "data_bindings": {"cnn.training_data": artifact.to_dict()},
            },
        },
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
@pytest.mark.parametrize("deferred_cleanup", [False, True])
@pytest.mark.parametrize("source_run_id", ["", "previous"])
def test_cnn_runner_preserves_graph_contract_and_device_in_isolated_request(
    tmp_path, device, deferred_cleanup, source_run_id,
):
    backend = _RecordingBackend()
    backends = NodeExecutionBackendRegistry()
    backends.register(backend)
    runner = DefaultJobRunner(execution_backends=backends)
    context = _context(tmp_path, device=device)
    context.extra["defer_cnn_checkpoint_cleanup"] = deferred_cleanup
    if source_run_id:
        source = tmp_path / source_run_id
        source.mkdir()
        context.extra["run_resume_sources"] = [(source_run_id, source)]

    summary = runner(context)

    assert len(backend.requests) == 1
    request = backend.requests[0]
    assert request.envelope.component == "CNNFieldEncoder"
    assert request.envelope.node_id == "cnn"
    assert request.envelope.parameters == _graph()["nodes"][0]["parameters"]
    assert request.envelope.input_ports == ("training_data",)
    assert request.envelope.output_ports == ("predictions",)
    assert request.runtime.device == device
    assert request.runtime.metadata == {
        "executor": "node_process", "defer_cnn_checkpoint_cleanup": deferred_cleanup,
        "resume_source_run_id": source_run_id,
    }
    assert request.envelope.execution_fingerprint == stage_fingerprint(
        context.extra["execution_profile"],
        "CNNFieldEncoder",
        node_id="cnn",
        inputs=request.envelope.inputs,
        execution_parameters={"__cnn_execution_contract__": "3.0"},
        config_digest=context.extra["config_digest"],
    )
    assert summary["execution_shape"] == "grid_regression"
    assert summary["delivery_capability"]["delivery_type"] == "grid_regression_model"
    assert summary["delivery_capability"]["readiness_checks"] == []
    assert summary["delivery_capability"]["planned_formats"] == []
    assert summary["rmse"] == 0.125


@pytest.mark.parametrize(
    "overrides", [{"epochs": 1}, {"export_onnx": False}, {"source_path": "other"}]
)
def test_cnn_runner_rejects_runtime_overrides_before_dispatch(tmp_path, overrides):
    backend = _RecordingBackend()
    backends = NodeExecutionBackendRegistry()
    backends.register(backend)
    runner = DefaultJobRunner(execution_backends=backends)
    context = _context(tmp_path, overrides=overrides)
    with pytest.raises(ValueError, match="per-run overrides are not supported"):
        runner(context)
    assert backend.requests == []
    assert not context.events_path.exists()


def test_cnn_production_registry_is_spawn_serializable():
    registry = build_production_node_runner_registry("CNNFieldEncoder")
    assert registry.components() == ("CNNFieldEncoder",)
    restored = pickle.loads(pickle.dumps(registry))
    assert restored.components() == ("CNNFieldEncoder",)


@pytest.mark.parametrize("legacy_contract", ["1.0", "2.0"])
def test_same_run_does_not_reuse_legacy_cnn_stage_and_card(tmp_path, legacy_contract):
    from tests.service.test_cnn_api import _dataset, _request

    data_path = tmp_path / "grids.npz"
    _dataset(data_path)
    request = _request(data_path)
    context = _context(tmp_path)
    context.extra["model_graph"] = request["recipe_snapshot"]
    context.extra["production_order"] = request
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("CNNFieldEncoder"))
    runner(context)
    store = StageManifestStore(context.job_dir / "stages")
    manifest = store.list()[0]
    envelope = NodeExecutionEnvelope.from_dict(manifest["execution_envelope"])
    legacy_fingerprint = stage_fingerprint(
        context.extra["execution_profile"], "CNNFieldEncoder", node_id="cnn",
        inputs=envelope.inputs,
        execution_parameters={"__cnn_execution_contract__": legacy_contract},
        config_digest=context.extra["config_digest"],
    )
    envelope = replace(envelope, execution_fingerprint=legacy_fingerprint)
    old_context = NodeExecutionContext(
        component=envelope.component, node_id=envelope.node_id, stage_id=envelope.stage_id,
        inputs=envelope.inputs, execution_fingerprint=legacy_fingerprint, envelope=envelope,
    )
    card_path = Path(manifest["artifacts"]["base_card"])
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["training"]["resume_supported"] = False
    for field in (
        "resume_granularity", "resume_device_policy", "resumed_from_epoch",
        "resume_status", "resume_source_job_id",
    ):
        card["training"].pop(field, None)
    card_path.write_text(json.dumps(card), encoding="utf-8")
    store.started(old_context)
    store.succeeded(old_context, NodeExecutionResult.from_transport_dict(manifest))
    assert store.restore(old_context) is not None

    summary = runner(context)

    current_card = json.loads(context.card_path.read_text(encoding="utf-8"))
    assert current_card["training"]["resume_supported"] is True
    assert current_card["training"]["resume_granularity"] == "completed_epoch"
    assert summary["resumed_from_epoch"] == 0
    current_stage = store.list()[0]
    assert current_stage["execution_fingerprint"] != legacy_fingerprint
    assert current_stage["cache_validation"]["status"] == "miss"
    assert current_stage["cache_validation"]["reason"] == "manifest_mismatch:execution_fingerprint"
