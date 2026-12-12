from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRuntimeResources,
)
from dsnnml.service.remote_artifact_materializer import (
    MaterializedRemoteTask,
    RemoteArtifactMaterializer,
    RemoteMaterializationError,
)
from dsnnml.service.remote_execution_protocol import RemoteNodeTask

NOW = "2026-08-05T10:00:00+08:00"


class MemoryArtifactStore:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})
        self.published = []
        self.fail_download = False
        self.fail_publish = False

    def open_reader(self, uri: str):
        if self.fail_download:
            raise RuntimeError(f"download failed for secret URI {uri}")
        return io.BytesIO(self.objects[uri])

    def publish_file(
        self,
        source: Path,
        destination_uri: str,
        *,
        checksum: str,
    ) -> None:
        if self.fail_publish:
            raise RuntimeError(f"publish failed for secret URI {destination_uri}")
        payload = source.read_bytes()
        existing = self.objects.get(destination_uri)
        if existing is not None and existing != payload:
            raise RuntimeError("immutable object collision")
        self.objects[destination_uri] = payload
        self.published.append((destination_uri, checksum))


def _checksum(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _task(payload: bytes = b"npz-input") -> RemoteNodeTask:
    artifact = ArtifactRef(
        artifact_id="dataset-v1",
        uri="s3://datasets/private/input.npz?signature=secret",
        kind="dataset",
        format="application/x-npz",
        checksum=_checksum(payload),
        version="1.0",
    )
    envelope = NodeExecutionEnvelope(
        graph_id="graph-1",
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        input_ports=("snapshots",),
        output_ports=("coefficients",),
        inputs={"snapshots": artifact},
        parameters={"rank": 2},
    )
    request = NodeExecutionRequest(
        request_id="run-1:stage-1:pod",
        envelope=envelope,
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="worker://workspace/run-1/stage-1/pod",
        ),
    )
    task = RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="s3://outputs/jobs/run-1",
        created_at=NOW,
    )
    task.validate()
    return task


def _materializer(tmp_path, store, **kwargs) -> RemoteArtifactMaterializer:
    return RemoteArtifactMaterializer(tmp_path / "worker-root", store, **kwargs)


def _result(materialized: MaterializedRemoteTask, payload: bytes = b"model"):
    model = materialized.workspace / "models" / "pod.pt"
    model.parent.mkdir()
    model.write_bytes(payload)
    result = NodeExecutionResult(
        metrics={"loss": 0.1},
        output_artifacts={
            "coefficients": ArtifactRef.from_local_file(
                "pod-checkpoint",
                model,
                format="application/x-pytorch",
            )
        },
        outputs={"rank": 2},
    )
    result.component = "PODReducer"
    result.node_id = "pod"
    result.stage_id = "stage-1"
    return result


def test_versioned_publication_keeps_fixed_version_in_result(tmp_path):
    class VersionedStore(MemoryArtifactStore):
        def publish_file(self, source, destination_uri, *, checksum):
            super().publish_file(source, destination_uri, checksum=checksum)
            return destination_uri + "?versionId=fixed-v1"

    task = _task()
    store = VersionedStore({task.request.envelope.inputs["snapshots"].uri: b"npz-input"})
    materializer = _materializer(tmp_path, store)
    local = materializer.materialize(task)
    result = materializer.publish_result(local, _result(local))
    assert result.output_artifacts["coefficients"].uri.endswith("?versionId=fixed-v1")
    assert local.task == task


@pytest.mark.parametrize("returned", [
    "s3://other/changed?versionId=v1", "s3://outputs/wrong?versionId=v1",
    "suffix-null", "suffix-empty",
])
def test_invalid_versioned_publication_never_becomes_result(tmp_path, returned):
    class InvalidVersionStore(MemoryArtifactStore):
        def publish_file(self, source, destination_uri, *, checksum):
            super().publish_file(source, destination_uri, checksum=checksum)
            if returned == "suffix-null":
                return destination_uri + "?versionId=null"
            if returned == "suffix-empty":
                return destination_uri + "?versionId="
            return returned

    task = _task()
    store = InvalidVersionStore({task.request.envelope.inputs["snapshots"].uri: b"npz-input"})
    materializer = _materializer(tmp_path, store)
    local = materializer.materialize(task)
    with pytest.raises(RemoteMaterializationError, match="publication failed"):
        materializer.publish_result(local, _result(local))
    assert local.workspace.is_dir()


def test_materialize_rewrites_remote_inputs_into_isolated_workspace(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    store = MemoryArtifactStore({task.request.envelope.inputs["snapshots"].uri: payload})
    materializer = _materializer(tmp_path, store)

    materialized = materializer.materialize(task)

    workspace = materialized.request.runtime.local_workspace()
    local = materialized.request.envelope.inputs["snapshots"].local_path()
    assert workspace == materialized.workspace
    assert workspace.parent == materializer.workspace_root
    assert local is not None and local.read_bytes() == payload
    assert local.name == "input-0000.npz"
    assert local.parent == workspace / "inputs"
    assert task.request.envelope.inputs["snapshots"].uri.startswith("s3://")
    assert "signature" not in materialized.request.to_json()


def test_checksum_mismatch_fails_closed_and_removes_partial_workspace(tmp_path):
    task = _task(b"expected")
    source_uri = task.request.envelope.inputs["snapshots"].uri
    materializer = _materializer(tmp_path, MemoryArtifactStore({source_uri: b"tampered"}))

    with pytest.raises(RemoteMaterializationError, match="checksum mismatch") as caught:
        materializer.materialize(task)

    assert caught.value.phase == "input_checksum"
    assert caught.value.retryable is False
    assert list(materializer.workspace_root.iterdir()) == []


def test_input_size_limit_is_total_and_cleans_workspace(tmp_path):
    payload = b"12345"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    materializer = _materializer(
        tmp_path,
        MemoryArtifactStore({source_uri: payload}),
        max_input_bytes=4,
    )

    with pytest.raises(RemoteMaterializationError, match="size limit") as caught:
        materializer.materialize(task)

    assert caught.value.phase == "input_size"
    assert caught.value.retryable is False
    assert list(materializer.workspace_root.iterdir()) == []


def test_download_failure_maps_to_safe_retryable_error_without_uri(tmp_path):
    task = _task()
    store = MemoryArtifactStore()
    store.fail_download = True
    materializer = _materializer(tmp_path, store)

    with pytest.raises(RemoteMaterializationError) as caught:
        materializer.materialize(task)

    error = caught.value.to_remote_error()
    assert error.retryable is True
    assert error.details == {
        "phase": "input_download",
        "artifact_id": "dataset-v1",
        "port": "snapshots",
    }
    assert "s3://" not in error.message
    assert "secret" not in error.message


def test_publish_result_returns_content_addressed_remote_artifacts(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    store = MemoryArtifactStore({source_uri: payload})
    materializer = _materializer(tmp_path, store)
    materialized = materializer.materialize(task)
    result = _result(materialized, b"trained-model")

    remote = materializer.publish_result(materialized, result)

    artifact = remote.output_artifacts["coefficients"]
    assert artifact.uri.startswith("s3://outputs/jobs/run-1/")
    assert "/attempt-1/coefficients/" in artifact.uri
    assert artifact.uri.endswith(".pt")
    assert artifact.checksum == _checksum(b"trained-model")
    assert store.objects[artifact.uri] == b"trained-model"
    assert remote.request_id == task.request.request_id
    assert remote.metrics == {"loss": 0.1}
    assert remote.outputs == {"rank": 2}


def test_publication_uri_is_stable_for_duplicate_attempt_delivery(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    store = MemoryArtifactStore({source_uri: payload})
    materializer = _materializer(tmp_path, store)
    first = materializer.materialize(task)
    second = materializer.materialize(task)

    first_result = materializer.publish_result(first, _result(first, b"same-model"))
    second_result = materializer.publish_result(second, _result(second, b"same-model"))

    assert (
        first_result.output_artifacts["coefficients"].uri
        == second_result.output_artifacts["coefficients"].uri
    )


def test_publish_rejects_output_outside_worker_workspace(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    store = MemoryArtifactStore({source_uri: payload})
    materializer = _materializer(tmp_path, store)
    materialized = materializer.materialize(task)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"host-secret")
    result = _result(materialized)
    result.output_artifacts["coefficients"] = ArtifactRef.from_local_file(
        "outside",
        outside,
        format="application/x-pytorch",
    )

    with pytest.raises(RemoteMaterializationError, match="escapes") as caught:
        materializer.publish_result(materialized, result)

    assert caught.value.phase == "output_validation"
    assert store.published == []


@pytest.mark.parametrize("invalid", ["identity", "ports"])
def test_publish_validates_result_before_upload(tmp_path, invalid):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    store = MemoryArtifactStore({source_uri: payload})
    materializer = _materializer(tmp_path, store)
    materialized = materializer.materialize(task)
    result = _result(materialized)
    if invalid == "identity":
        result.node_id = "other-node"
    else:
        result.output_artifacts = {}

    with pytest.raises(RemoteMaterializationError, match=invalid):
        materializer.publish_result(materialized, result)

    assert store.published == []


def test_publish_failure_is_retryable_and_does_not_expose_destination(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    store = MemoryArtifactStore({source_uri: payload})
    materializer = _materializer(tmp_path, store)
    materialized = materializer.materialize(task)
    store.fail_publish = True

    with pytest.raises(RemoteMaterializationError) as caught:
        materializer.publish_result(materialized, _result(materialized))

    error = caught.value.to_remote_error()
    assert error.retryable is True
    assert error.details["phase"] == "output_publish"
    assert "s3://" not in error.message


def test_cleanup_is_idempotent_but_refuses_unowned_directory(tmp_path):
    payload = b"npz-input"
    task = _task(payload)
    source_uri = task.request.envelope.inputs["snapshots"].uri
    materializer = _materializer(tmp_path, MemoryArtifactStore({source_uri: payload}))
    materialized = materializer.materialize(task)
    workspace = materialized.workspace

    materializer.cleanup(materialized)
    materializer.cleanup(materialized)
    assert not workspace.exists()

    outside = tmp_path / "outside"
    outside.mkdir()
    unowned = MaterializedRemoteTask(task=task, request=task.request, workspace=outside)
    with pytest.raises(ValueError, match="not owned"):
        materializer.cleanup(unowned)
    assert outside.is_dir()
