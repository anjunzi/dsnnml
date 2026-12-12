"""Secure artifact materialization for transport-neutral remote node tasks.

The materializer is a worker-side boundary.  It converts checksum-pinned
remote ``ArtifactRef`` values into local files before a ``NodeRunner`` is
invoked, then publishes runner outputs back to immutable remote locations.
It intentionally does not implement a concrete object-store client or a
remote execution backend.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import typing as _typing
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import parse_qs, quote, urlparse, urlunparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeError,
    RemoteNodeResult,
    RemoteNodeTask,
)

_CHUNK_SIZE = 1024 * 1024
_FORMAT_SUFFIXES = {
    "application/json": ".json",
    "application/npz": ".npz",
    "application/x-npz": ".npz",
    "application/x-pytorch": ".pt",
    "bundle": ".zip",
    "csv": ".csv",
    "json": ".json",
    "npz": ".npz",
    "onnx": ".onnx",
    "parquet": ".parquet",
}


class RemoteArtifactStore(Protocol):
    """Storage adapter supplied by a future Worker deployment.

    ``publish_file`` must be idempotent for an existing object with the same
    checksum and must not expose a partially written object at the final URI.
    Versioned S3 adapters return the same location pinned to its confirmed
    version; existing immutable HTTPS/loopback adapters return None.
    """

    def open_reader(self, uri: str) -> BinaryIO: ...

    def publish_file(
        self,
        source: Path,
        destination_uri: str,
        *,
        checksum: str,
    ) -> _typing.Union[str, None]: ...


class RemoteMaterializationError(RuntimeError):
    """Safe, stable failure that can be mapped onto ``RemoteNodeError``."""

    code = "REMOTE_MATERIALIZATION_FAILED"

    def __init__(
        self,
        message: str,
        *,
        phase: str,
        artifact_id: str = "",
        port: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.artifact_id = artifact_id
        self.port = port
        self.retryable = retryable

    def to_remote_error(self) -> RemoteNodeError:
        details = {"phase": self.phase}
        if self.artifact_id:
            details["artifact_id"] = self.artifact_id
        if self.port:
            details["port"] = self.port
        error = RemoteNodeError(
            code=self.code,
            message=str(self),
            retryable=self.retryable,
            details=details,
        )
        error.validate()
        return error


@dataclass(frozen=True)
class MaterializedRemoteTask:
    """A remote task rewritten to one isolated local Worker workspace."""

    task: RemoteNodeTask
    request: NodeExecutionRequest
    workspace: Path


class RemoteArtifactMaterializer:
    """Materialize inputs and publish outputs without owning a transport."""

    def __init__(
        self,
        workspace_root: _typing.Union[str, Path],
        store: RemoteArtifactStore,
        *,
        max_input_bytes: int = 100 * 1024 * 1024 * 1024,
    ) -> None:
        if not isinstance(max_input_bytes, int) or isinstance(max_input_bytes, bool):
            raise TypeError("remote materializer max_input_bytes must be an integer")
        if max_input_bytes < 1:
            raise ValueError("remote materializer max_input_bytes must be at least 1")
        root = Path(workspace_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise ValueError("remote materializer workspace_root must be a directory")
        self._workspace_root = root
        self._store = store
        self._max_input_bytes = max_input_bytes

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    def materialize(self, task: RemoteNodeTask) -> MaterializedRemoteTask:
        """Download and verify every input before returning a local request."""
        task.validate()
        workspace = self._create_workspace(task)
        inputs_root = workspace / "inputs"
        inputs_root.mkdir()
        local_inputs = {}
        total_bytes = 0
        try:
            for index, (port, artifact) in enumerate(
                sorted(task.request.envelope.inputs.items())
            ):
                suffix = _FORMAT_SUFFIXES.get(artifact.format.lower(), ".bin")
                destination = inputs_root / f"input-{index:04d}{suffix}"
                remaining = self._max_input_bytes - total_bytes
                size = self._download_verified(
                    artifact,
                    port=port,
                    destination=destination,
                    remaining_bytes=remaining,
                )
                total_bytes += size
                local_inputs[port] = replace(artifact, uri=destination.resolve().as_uri())

            local_envelope = replace(task.request.envelope, inputs=local_inputs)
            local_runtime = replace(
                task.request.runtime,
                workspace_uri=workspace.resolve().as_uri(),
            )
            local_request = replace(
                task.request,
                envelope=local_envelope,
                runtime=local_runtime,
            )
            local_request.validate()
            return MaterializedRemoteTask(
                task=task,
                request=local_request,
                workspace=workspace.resolve(),
            )
        except Exception:
            self._remove_owned_workspace(workspace)
            raise

    def publish_result(
        self,
        materialized: MaterializedRemoteTask,
        result: NodeExecutionResult,
    ) -> RemoteNodeResult:
        """Publish workspace-owned output files and return durable references."""
        task = materialized.task
        task.validate()
        workspace = self._owned_workspace(materialized.workspace)
        self._validate_result_identity_and_ports(task, result)
        try:
            result.to_transport_dict()
        except (TypeError, ValueError) as exc:
            raise RemoteMaterializationError(
                "remote node result is not transport safe",
                phase="output_validation",
                retryable=False,
            ) from exc

        published = {}
        for port, artifact in sorted(result.output_artifacts.items()):
            artifact.validate()
            try:
                source = artifact.local_path()
            except (FileNotFoundError, ValueError) as exc:
                raise RemoteMaterializationError(
                    "remote node output failed local integrity validation",
                    phase="output_validation",
                    artifact_id=artifact.artifact_id,
                    port=port,
                    retryable=False,
                ) from exc
            if source is None or not source.is_file():
                raise RemoteMaterializationError(
                    "remote node output must be a materialized local file",
                    phase="output_validation",
                    artifact_id=artifact.artifact_id,
                    port=port,
                    retryable=False,
                )
            source = source.resolve()
            if workspace not in source.parents:
                raise RemoteMaterializationError(
                    "remote node output escapes its Worker workspace",
                    phase="output_validation",
                    artifact_id=artifact.artifact_id,
                    port=port,
                    retryable=False,
                )
            digest = self._sha256(source)
            checksum = f"sha256:{digest}"
            destination_uri = self._output_uri(task, port, digest, artifact.format)
            try:
                published_uri = self._store.publish_file(
                    source,
                    destination_uri,
                    checksum=checksum,
                )
                if published_uri is not None:
                    original = urlparse(destination_uri)
                    pinned = urlparse(published_uri)
                    query = parse_qs(pinned.query, keep_blank_values=True, strict_parsing=True)
                    if (pinned.scheme != "s3" or pinned._replace(query="") != original
                            or set(query) != {"versionId"} or len(query["versionId"]) != 1
                            or not query["versionId"][0].strip() or query["versionId"][0] == "null"):
                        raise ValueError("publication returned an invalid fixed-version identity")
                    destination_uri = published_uri
            except Exception as exc:
                raise RemoteMaterializationError(
                    "remote node output publication failed",
                    phase="output_publish",
                    artifact_id=artifact.artifact_id,
                    port=port,
                    retryable=True,
                ) from exc
            published[port] = replace(
                artifact,
                uri=destination_uri,
                checksum=checksum,
            )

        remote_result = RemoteNodeResult(
            request_id=task.request.request_id,
            component=task.request.envelope.component,
            node_id=task.request.envelope.node_id,
            stage_id=task.request.envelope.stage_id,
            output_artifacts=published,
            metrics=dict(result.metrics),
            outputs=dict(result.outputs),
        )
        remote_result.validate()
        return remote_result

    def cleanup(self, materialized: MaterializedRemoteTask) -> None:
        """Idempotently remove one workspace owned by this materializer."""
        self._remove_owned_workspace(materialized.workspace)

    def _create_workspace(self, task: RemoteNodeTask) -> Path:
        identity = (
            f"{task.execution_id}\0{task.idempotency_key}\0{task.attempt}".encode()
        )
        prefix = hashlib.sha256(identity).hexdigest()[:16]
        for _ in range(10):
            candidate = self._workspace_root / f"remote-{prefix}-{uuid.uuid4().hex[:16]}"
            try:
                candidate.mkdir()
                return candidate
            except FileExistsError:
                continue
        raise RuntimeError("could not allocate a unique remote Worker workspace")

    def _download_verified(
        self,
        artifact: ArtifactRef,
        *,
        port: str,
        destination: Path,
        remaining_bytes: int,
    ) -> int:
        expected = artifact.checksum.split(":", 1)[-1].lower()
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
        digest = hashlib.sha256()
        size = 0
        try:
            with self._store.open_reader(artifact.uri) as source:
                with temporary.open("xb") as target:
                    for chunk in iter(lambda: source.read(_CHUNK_SIZE), b""):
                        if not isinstance(chunk, bytes):
                            raise TypeError("remote artifact reader must return bytes")
                        size += len(chunk)
                        if size > remaining_bytes:
                            raise RemoteMaterializationError(
                                "remote node inputs exceed the configured size limit",
                                phase="input_size",
                                artifact_id=artifact.artifact_id,
                                port=port,
                                retryable=False,
                            )
                        target.write(chunk)
                        digest.update(chunk)
                    target.flush()
                    os.fsync(target.fileno())
            if digest.hexdigest().lower() != expected:
                raise RemoteMaterializationError(
                    "remote node input checksum mismatch",
                    phase="input_checksum",
                    artifact_id=artifact.artifact_id,
                    port=port,
                    retryable=False,
                )
            os.replace(temporary, destination)
            return size
        except RemoteMaterializationError:
            temporary.unlink(missing_ok=True)
            raise
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RemoteMaterializationError(
                "remote node input download failed",
                phase="input_download",
                artifact_id=artifact.artifact_id,
                port=port,
                retryable=True,
            ) from exc

    def _validate_result_identity_and_ports(
        self,
        task: RemoteNodeTask,
        result: NodeExecutionResult,
    ) -> None:
        expected_identity = (
            task.request.envelope.component,
            task.request.envelope.node_id,
            task.request.envelope.stage_id,
        )
        if (result.component, result.node_id, result.stage_id) != expected_identity:
            raise RemoteMaterializationError(
                "remote node result identity does not match its task",
                phase="output_validation",
                retryable=False,
            )
        expected_ports = set(task.request.envelope.output_ports)
        if set(result.output_artifacts) != expected_ports:
            raise RemoteMaterializationError(
                "remote node result output ports do not match its task",
                phase="output_validation",
                retryable=False,
            )

    def _owned_workspace(self, workspace: Path) -> Path:
        path = Path(workspace)
        if path.is_symlink():
            raise ValueError("remote Worker workspace cannot be a symbolic link")
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError("remote Worker workspace does not exist") from exc
        if (
            not resolved.is_dir()
            or resolved.parent != self._workspace_root
            or not resolved.name.startswith("remote-")
        ):
            raise ValueError("remote Worker workspace is not owned by this materializer")
        return resolved

    def _remove_owned_workspace(self, workspace: Path) -> None:
        path = Path(workspace)
        if not path.exists() and not path.is_symlink():
            return
        resolved = self._owned_workspace(path)
        shutil.rmtree(resolved)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _output_uri(
        task: RemoteNodeTask,
        port: str,
        digest: str,
        artifact_format: str,
    ) -> str:
        parsed = urlparse(task.output_base_uri)
        execution_token = hashlib.sha256(task.execution_id.encode("utf-8")).hexdigest()[:24]
        suffix = _FORMAT_SUFFIXES.get(artifact_format.lower(), ".bin")
        relative = "/".join(
            [
                execution_token,
                f"attempt-{task.attempt}",
                quote(port, safe=""),
                f"{digest}{suffix}",
            ]
        )
        path = f"{parsed.path.rstrip('/')}/{relative}"
        return urlunparse(parsed._replace(path=path))
