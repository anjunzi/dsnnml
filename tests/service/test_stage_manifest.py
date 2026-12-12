from __future__ import annotations

import hashlib
import typing as _typing
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlanner,
    GraphEdge,
    ModelGraph,
)
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.stage_manifest import (
    StageManifestStore,
    stage_fingerprint,
)


def _profile() -> GraphExecutionProfile:
    graph = ModelGraph(
        graph_id="manifest-test",
        name="manifest",
        nodes=(
            ComponentNode(
                "network",
                "LSTMBlackbox",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
                parameters={"hidden": 16},
                input_ports=("training_data",),
                output_ports=("model",),
            ),
        ),
        output_node="network",
    )
    return GraphExecutionProfile(
        shape=ExecutionShape.FIELD_SURROGATE
        if graph.output_node == "decoder"
        else ExecutionShape.BLACKBOX,
        graph=graph,
        plan=ExecutionPlanner.build(graph),
    )


def _training_input() -> _typing.Dict[str, ArtifactRef]:
    return {"training_data": ArtifactRef.from_value({"artifact_id": "dataset", "version": "v1"})}


def _pod_profile() -> GraphExecutionProfile:
    graph = ModelGraph(
        graph_id="pod-manifest-test",
        name="pod manifest",
        nodes=(
            ComponentNode(
                "pod",
                "PODReducer",
                ComponentKind.REDUCTION,
                output_ports=("coefficients",),
            ),
            ComponentNode(
                "network",
                "GNNTopologyModel",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
                input_ports=("coefficients",),
                output_ports=("predicted_coefficients",),
            ),
            ComponentNode(
                "decoder",
                "PODDecoder",
                ComponentKind.RECONSTRUCTION,
                input_ports=("coefficients",),
                output_ports=("reconstructed_field",),
            ),
        ),
        edges=(
            GraphEdge(
                "pod",
                "network",
                source_port="coefficients",
                target_port="coefficients",
            ),
            GraphEdge(
                "network",
                "decoder",
                source_port="predicted_coefficients",
                target_port="coefficients",
            ),
        ),
        output_node="decoder",
    )
    return GraphExecutionProfile(
        shape=ExecutionShape.FIELD_SURROGATE
        if graph.output_node == "decoder"
        else ExecutionShape.BLACKBOX,
        graph=graph,
        plan=ExecutionPlanner.build(graph),
    )


def test_stage_fingerprint_is_stable_and_tracks_artifact_version():
    profile = _profile()
    first_inputs = {
        "training_data": ArtifactRef.from_value({"artifact_id": "dataset", "version": "v1"})
    }
    first = stage_fingerprint(
        profile,
        "LSTMBlackbox",
        inputs=first_inputs,
        execution_parameters={"epochs": 2},
        config_digest="config-a",
    )
    repeated = stage_fingerprint(
        profile,
        "LSTMBlackbox",
        inputs=first_inputs,
        execution_parameters={"epochs": 2},
        config_digest="config-a",
    )
    changed = stage_fingerprint(
        profile,
        "LSTMBlackbox",
        inputs={
            "training_data": ArtifactRef.from_value({"artifact_id": "dataset", "version": "v2"})
        },
        execution_parameters={"epochs": 2},
        config_digest="config-a",
    )

    assert first == repeated
    assert first != changed
    assert len(first) == 64


def test_registry_writes_success_manifest_atomically(tmp_path):
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda _context: NodeExecutionResult(
                metrics={"r2": 0.9},
                artifacts={"checkpoint": "checkpoints/network.pt"},
            ),
        )
    )
    store = StageManifestStore(tmp_path / "stages")

    registry.execute(
        _profile(),
        "LSTMBlackbox",
        inputs=_training_input(),
        execution_fingerprint="f" * 64,
        observer=store,
    )

    manifests = store.list()
    assert len(manifests) == 1
    assert manifests[0]["status"] == "succeeded"
    assert manifests[0]["execution_fingerprint"] == "f" * 64
    assert manifests[0]["metrics"] == {"r2": 0.9}
    assert manifests[0]["execution_envelope"]["schema_version"] == "1.0"
    assert manifests[0]["execution_envelope"]["node_id"] == "network"
    assert manifests[0]["cache_reusable"] is False
    assert not list((tmp_path / "stages").glob("*.tmp"))


def test_registry_writes_failed_manifest(tmp_path):
    registry = NodeRunnerRegistry()

    def fail(_context):
        raise RuntimeError("node failed")

    registry.register(FunctionNodeRunner("LSTMBlackbox", fail))
    store = StageManifestStore(tmp_path / "stages")

    with pytest.raises(NodeExecutionError):
        registry.execute(
            _profile(),
            "LSTMBlackbox",
            inputs=_training_input(),
            execution_fingerprint="e" * 64,
            observer=store,
        )

    manifest = store.list()[0]
    assert manifest["status"] == "failed"
    assert "RuntimeError: node failed" in manifest["error"]


def test_registry_preserves_cancellation_and_marks_manifest_canceled(tmp_path):
    registry = NodeRunnerRegistry()

    def cancel(_context):
        raise CancellationRequested("operator stop", "node_safe_point")

    registry.register(FunctionNodeRunner("LSTMBlackbox", cancel))
    store = StageManifestStore(tmp_path / "stages")

    with pytest.raises(CancellationRequested):
        registry.execute(
            _profile(),
            "LSTMBlackbox",
            inputs=_training_input(),
            execution_fingerprint="c" * 64,
            observer=store,
        )

    manifest = store.list()[0]
    assert manifest["status"] == "canceled"
    assert manifest["error"] is None
    assert manifest["cancel_reason"] == "operator stop"
    assert manifest["cancel_safe_point"] == "node_safe_point"
    assert manifest["cache_reusable"] is False


def test_registry_reuses_only_verified_restorable_result(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "network.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"verified-checkpoint")
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        return NodeExecutionResult(
            metrics={"r2": 0.95},
            artifacts={"checkpoint": str(checkpoint)},
            output_artifacts={
                "model": ArtifactRef.from_local_file(
                    "manifest-test:network:model",
                    checkpoint,
                )
            },
            outputs={"summary": {"track": "blackbox", "r2": 0.95}},
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("LSTMBlackbox", run))
    store = StageManifestStore(tmp_path / "stages")
    kwargs = {
        "inputs": _training_input(),
        "execution_fingerprint": "a" * 64,
        "observer": store,
    }

    first = registry.execute(_profile(), "LSTMBlackbox", **kwargs)
    restored = registry.execute(_profile(), "LSTMBlackbox", **kwargs)

    assert calls == 1
    assert first.cache_hit is False
    assert restored.cache_hit is True
    assert restored.outputs == first.outputs
    assert restored.output_artifacts == first.output_artifacts
    manifest = store.list()[0]
    assert manifest["cache_reusable"] is True
    assert manifest["cache_hit_count"] == 1
    assert manifest["cache_validation"]["status"] == "hit"
    assert manifest["artifact_integrity"]["checkpoint"]["size_bytes"] > 0
    assert manifest["output_artifacts"]["model"]["checksum"].startswith("sha256:")


def test_corrupt_artifact_forces_execution_and_records_reason(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "network.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"original")
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            outputs={"summary": {"call": calls}},
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("LSTMBlackbox", run))
    store = StageManifestStore(tmp_path / "stages")
    kwargs = {
        "inputs": _training_input(),
        "execution_fingerprint": "b" * 64,
        "observer": store,
    }
    registry.execute(_profile(), "LSTMBlackbox", **kwargs)
    checkpoint.write_bytes(b"tampered")

    result = registry.execute(_profile(), "LSTMBlackbox", **kwargs)

    assert calls == 2
    assert result.cache_hit is False
    manifest = store.list()[0]
    assert manifest["cache_validation"] == {
        "status": "miss",
        "reason": "artifact_digest_mismatch:checkpoint",
    }


def test_checkpoint_loader_verifies_integrity_and_identity(tmp_path):
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "checkpoints" / "network.pt"
    checkpoint.parent.mkdir()
    torch.save(
        {
            "component": "LSTMBlackbox",
            "node_id": "network",
            "state_dict": {"weight": torch.ones(1)},
        },
        checkpoint,
    )
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda _context: NodeExecutionResult(
                artifacts={"checkpoint": str(checkpoint)},
                outputs={"summary": {"ok": True}},
            ),
        )
    )
    store = StageManifestStore(tmp_path / "stages")
    registry.execute(
        _profile(),
        "LSTMBlackbox",
        inputs=_training_input(),
        execution_fingerprint="c" * 64,
        observer=store,
    )
    manifest = store.list()[0]

    loaded = store.load_checkpoint(manifest)
    assert loaded["component"] == "LSTMBlackbox"
    assert loaded["state_dict"]["weight"].item() == 1

    wrong_identity = dict(manifest)
    wrong_identity["component"] = "PODReducer"
    with pytest.raises(ValueError, match="component does not match"):
        store.load_checkpoint(wrong_identity)

    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="integrity validation failed"):
        store.load_checkpoint(manifest)


@pytest.mark.parametrize("minimum_jobs_path", [0, 177], ids=["short", "long-copy-temp"])
def test_lineage_restore_imports_verified_artifacts_into_target_job(tmp_path, minimum_jobs_path):
    jobs_dir = tmp_path / "jobs"
    if len(str(jobs_dir.absolute())) < minimum_jobs_path:
        jobs_dir = jobs_dir / ("p" * max(1, minimum_jobs_path - len(str(jobs_dir.absolute())) - 1))
    source_dir = jobs_dir / "source"
    target_dir = jobs_dir / "target"
    checkpoint = source_dir / "checkpoints" / "pod.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"verified-pod-state")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            output_artifacts={
                "coefficients": ArtifactRef.from_local_file(
                    "pod-manifest-test:pod:coefficients",
                    checkpoint,
                )
            },
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": "PODReducer",
                    "checkpoint_sha256": digest,
                }
            },
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", run))
    source_store = StageManifestStore(source_dir / "stages")
    kwargs = {
        "execution_fingerprint": "d" * 64,
    }
    registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=source_store,
        **kwargs,
    )
    target_store = StageManifestStore(
        target_dir / "stages",
        restore_sources=[("source", source_dir / "stages")],
    )

    restored = registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=target_store,
        **kwargs,
    )

    assert calls == 1
    assert restored.cache_hit is True
    imported = restored.artifacts["checkpoint"]
    Path(imported).resolve().relative_to(target_dir.resolve())
    assert Path(imported).read_bytes() == b"verified-pod-state"
    assert checkpoint.read_bytes() == b"verified-pod-state"
    assert not imported.startswith("\\\\?\\")
    if minimum_jobs_path:
        # Final identity remains short; only its atomic-copy temporary exceeds
        # the Windows traditional path limit. Do not shorten the production path.
        assert len(str(Path(imported).with_name("." + Path(imported).name + "." + "f" * 32 + ".tmp"))) >= 260
    imported_output = restored.output_artifacts["coefficients"]
    imported_output_path = imported_output.local_path()
    assert imported_output_path is not None
    imported_output_path.resolve().relative_to(target_dir.resolve())
    manifest = target_store.list()[0]
    assert manifest["cache_origin"]["source_job_id"] == "source"
    assert manifest["cache_validation"]["reason"] == ("lineage_source_verified_and_imported")


def test_tampered_lineage_artifact_forces_target_execution(tmp_path):
    jobs_dir = tmp_path / "jobs"
    source_dir = jobs_dir / "source"
    target_dir = jobs_dir / "target"
    source_checkpoint = source_dir / "checkpoints" / "pod.pt"
    source_checkpoint.parent.mkdir(parents=True)
    source_checkpoint.write_bytes(b"original")
    calls = 0
    active_checkpoint = {"path": source_checkpoint}

    def run(_context):
        nonlocal calls
        calls += 1
        checkpoint = active_checkpoint["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"run-{calls}".encode())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": "PODReducer",
                    "checkpoint_sha256": digest,
                }
            },
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", run))
    source_store = StageManifestStore(source_dir / "stages")
    kwargs = {"execution_fingerprint": "e" * 64}
    registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=source_store,
        **kwargs,
    )
    source_checkpoint.write_bytes(b"tampered")
    target_checkpoint = target_dir / "checkpoints" / "pod.pt"
    active_checkpoint["path"] = target_checkpoint
    target_store = StageManifestStore(
        target_dir / "stages",
        restore_sources=[("source", source_dir / "stages")],
    )

    result = registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=target_store,
        **kwargs,
    )

    assert calls == 2
    assert result.cache_hit is False
    manifest = target_store.list()[0]
    assert manifest["cache_validation"]["reason"] == (
        "lineage_source_miss:source:artifact_size_mismatch:checkpoint"
    )


def test_global_checkpoint_index_imports_exact_verified_match(tmp_path):
    jobs_dir = tmp_path / "jobs"
    source_dir = jobs_dir / "source"
    target_dir = jobs_dir / "target"
    active_checkpoint = {"path": source_dir / "checkpoints" / "pod.pt"}
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        checkpoint = active_checkpoint["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"run-{calls}".encode())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": "PODReducer",
                    "checkpoint_sha256": digest,
                }
            },
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", run))
    checkpoint_index = CheckpointIndex(jobs_dir)
    kwargs = {"execution_fingerprint": "7" * 64}
    registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(
            source_dir / "stages",
            checkpoint_index=checkpoint_index,
        ),
        **kwargs,
    )
    active_checkpoint["path"] = target_dir / "checkpoints" / "pod.pt"

    result = registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(
            target_dir / "stages",
            checkpoint_index=checkpoint_index,
        ),
        **kwargs,
    )

    assert calls == 1
    assert result.cache_hit is True
    imported = Path(result.artifacts["checkpoint"])
    imported.resolve().relative_to(target_dir.resolve())
    assert imported.read_bytes() == b"run-1"
    manifest = StageManifestStore(target_dir / "stages").list()[0]
    assert manifest["cache_origin"]["type"] == "global_checkpoint_index"
    assert manifest["cache_origin"]["source_job_id"] == "source"
    assert manifest["cache_validation"]["reason"] == (
        "global_checkpoint_index_verified_and_imported"
    )


def test_global_checkpoint_index_discards_tampered_candidate_and_recomputes(
    tmp_path,
):
    jobs_dir = tmp_path / "jobs"
    source_dir = jobs_dir / "source"
    target_dir = jobs_dir / "target"
    active_checkpoint = {"path": source_dir / "checkpoints" / "pod.pt"}
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        checkpoint = active_checkpoint["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"run-{calls}".encode())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": "PODReducer",
                    "checkpoint_sha256": digest,
                }
            },
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", run))
    checkpoint_index = CheckpointIndex(jobs_dir)
    kwargs = {"execution_fingerprint": "8" * 64}
    source_store = StageManifestStore(
        source_dir / "stages",
        checkpoint_index=checkpoint_index,
    )
    registry.execute(_pod_profile(), "PODReducer", observer=source_store, **kwargs)
    active_checkpoint["path"].write_bytes(b"tampered")
    active_checkpoint["path"] = target_dir / "checkpoints" / "pod.pt"

    result = registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(
            target_dir / "stages",
            checkpoint_index=checkpoint_index,
        ),
        **kwargs,
    )

    assert calls == 2
    assert result.cache_hit is False
    manifest = StageManifestStore(target_dir / "stages").list()[0]
    assert manifest["cache_validation"]["reason"] == (
        "global_checkpoint_index_invalid:source:artifact_size_mismatch:checkpoint"
    )
    candidates = checkpoint_index.candidates(
        component="PODReducer",
        node_id="pod",
        execution_fingerprint="8" * 64,
        exclude_job_ids={"target"},
    )
    assert candidates == []


def test_direct_retry_source_takes_priority_over_global_index(tmp_path):
    jobs_dir = tmp_path / "jobs"
    active_checkpoint = {"path": jobs_dir / "indexed" / "checkpoints" / "pod.pt"}
    calls = 0

    def run(_context):
        nonlocal calls
        calls += 1
        checkpoint = active_checkpoint["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"run-{calls}".encode())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return NodeExecutionResult(
            artifacts={"checkpoint": str(checkpoint)},
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": "PODReducer",
                    "checkpoint_sha256": digest,
                }
            },
        )

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", run))
    checkpoint_index = CheckpointIndex(jobs_dir)
    kwargs = {"execution_fingerprint": "9" * 64}
    registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(
            jobs_dir / "indexed" / "stages",
            checkpoint_index=checkpoint_index,
        ),
        **kwargs,
    )
    active_checkpoint["path"] = jobs_dir / "direct" / "checkpoints" / "pod.pt"
    registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(jobs_dir / "direct" / "stages"),
        **kwargs,
    )

    result = registry.execute(
        _pod_profile(),
        "PODReducer",
        observer=StageManifestStore(
            jobs_dir / "target" / "stages",
            restore_sources=[("direct", jobs_dir / "direct" / "stages")],
            checkpoint_index=checkpoint_index,
        ),
        **kwargs,
    )

    assert calls == 2
    assert result.cache_hit is True
    assert Path(result.artifacts["checkpoint"]).read_bytes() == b"run-2"
    manifest = StageManifestStore(jobs_dir / "target" / "stages").list()[0]
    assert manifest["cache_origin"]["type"] == "source_job"
    assert manifest["cache_origin"]["source_job_id"] == "direct"
