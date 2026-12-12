"""Atomic per-node execution manifests and deterministic stage fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import typing as _typing
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml._paths import io_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionResult,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _requires_full_training_state(context: NodeExecutionContext) -> bool:
    if (context.component == "LSTMBlackbox" and context.runtime is not None
            and context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1"
            and context.runtime.metadata.get("s3_strict_resume") is True):
        # A completed inference-stage file is not owned epoch/batch evidence.
        # Re-enter the existing trainer validator even at the final budget.
        return True
    if (context.component == "CNNFieldEncoder"
            and isinstance(context.parameters.get("hpo"), dict)
            and context.parameters["hpo"].get("workers", 1) == 1):
        # Serial search must recheck supervisor authority and cumulative cost;
        # a completed stage cache is not a substitute for candidate checkpoints.
        return True
    if context.component == "SACAgent" and (
        "component_definition" in context.parameters
        or (context.runtime is not None and context.runtime.metadata.get("sac_training_id"))
    ):
        return True
    return context.component == "JointTemporalField" and (
        "incremental" in context.parameters
        or context.runtime is not None and "joint_candidate" in context.runtime.metadata
    )


def stage_fingerprint(
    profile: GraphExecutionProfile,
    component: str,
    *,
    node_id: _typing.Union[str, None] = None,
    inputs: _typing.Dict[str, ArtifactRef],
    execution_parameters: _typing.Dict[str, Any],
    config_digest: str = "",
) -> str:
    node = next(
        node
        for node in profile.graph.nodes
        if (
            node.node_id == node_id
            if node_id is not None
            else node.component == component
        )
    )
    incoming_edges = [
        {
            "source_node": edge.source_node,
            "target_node": edge.target_node,
            "source_port": edge.source_port,
            "target_port": edge.target_port,
        }
        for edge in profile.graph.edges
        if edge.target_node == node.node_id
    ]
    payload = {
        "schema_version": "1.0",
        "graph_id": profile.graph.graph_id,
        "node": node.to_dict(),
        "incoming_edges": incoming_edges,
        "inputs": {port: artifact.fingerprint_dict() for port, artifact in sorted(inputs.items())},
        "execution_parameters": execution_parameters,
        "config_digest": config_digest,
    }
    return hashlib.sha256(_canonical(payload)).hexdigest()


class StageManifestStore:
    """Node-execution observer that writes one recoverable JSON manifest."""

    def __init__(
        self,
        root: _typing.Union[str, Path],
        restore_sources: _typing.Union[_typing.List[_typing.Tuple[str, _typing.Union[str, Path]]], None] = None,
        checkpoint_index: _typing.Union[CheckpointIndex, None] = None,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache_miss_reasons: _typing.Dict[Path, str] = {}
        self._restore_sources = self._validated_restore_sources(restore_sources or [])
        self._checkpoint_index = checkpoint_index

    def _validated_restore_sources(
        self,
        restore_sources: _typing.List[_typing.Tuple[str, _typing.Union[str, Path]]],
    ) -> _typing.List[_typing.Tuple[str, Path]]:
        """Accept only sibling job ``stages`` directories under one jobs root."""
        jobs_root = self.root.parent.parent.resolve()
        accepted: _typing.List[_typing.Tuple[str, Path]] = []
        for source_job_id, raw_root in restore_sources:
            if not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
                source_job_id,
            ):
                continue
            try:
                source_root = Path(raw_root).resolve(strict=True)
                if (
                    source_root.name != "stages"
                    or source_root.parent.name != source_job_id
                    or source_root.parent.parent.resolve() != jobs_root
                    or source_root == self.root.resolve()
                ):
                    continue
            except (OSError, ValueError):
                continue
            accepted.append((source_job_id, source_root))
        return accepted

    def _path(self, context: NodeExecutionContext) -> Path:
        identity = f"{context.stage_id}\0{context.node_id}".encode()
        name = hashlib.sha256(identity).hexdigest()[:20]
        return self.root / f"{name}.json"

    @staticmethod
    def _inputs(context: NodeExecutionContext) -> _typing.Dict[str, Any]:
        return {port: artifact.to_dict() for port, artifact in sorted(context.inputs.items())}

    @staticmethod
    def _execution_envelope(context: NodeExecutionContext) -> _typing.Union[_typing.Dict[str, Any], None]:
        return context.envelope.to_dict() if context.envelope is not None else None

    @staticmethod
    def _execution_runtime(context: NodeExecutionContext) -> _typing.Union[_typing.Dict[str, Any], None]:
        """Persist an operational view without leaking the workspace URI."""
        if context.runtime is None:
            return None
        executor = str(context.runtime.metadata.get("executor") or "")
        if executor not in {"inline", "node_process"}:
            executor = ""
        return {
            "run_id": context.runtime.run_id,
            "device": context.runtime.device,
            "executor": executor,
        }

    def _write(self, path: Path, manifest: _typing.Dict[str, Any]) -> None:
        # The atomic temporary name can exceed Windows' legacy path limit even
        # when the stages directory fits. Convert only I/O, never manifest identity.
        temp = io_path(path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp"))
        temp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp, io_path(path))

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _local_artifact_path(self, raw_path: Any) -> _typing.Union[Path, None]:
        if not isinstance(raw_path, (str, os.PathLike)):
            return None
        path = Path(raw_path)
        if not path.is_absolute():
            path = self.root.parent / path
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(self.root.parent.resolve())
        except (OSError, ValueError):
            return None
        return resolved if resolved.is_file() else None

    def _artifact_integrity(
        self,
        artifacts: _typing.Dict[str, Any],
    ) -> _typing.Union[_typing.Dict[str, _typing.Dict[str, Any]], None]:
        integrity: _typing.Dict[str, _typing.Dict[str, Any]] = {}
        for name, raw_path in sorted(artifacts.items()):
            path = self._local_artifact_path(raw_path)
            if path is None:
                return None
            integrity[name] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": self._sha256(path),
            }
        return integrity

    @staticmethod
    def _json_snapshot(value: _typing.Dict[str, Any]) -> _typing.Union[_typing.Dict[str, Any], None]:
        try:
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError):
            return None
        decoded = json.loads(encoded)
        return decoded if isinstance(decoded, dict) else None

    @staticmethod
    def _output_artifacts_snapshot(
        value: _typing.Dict[str, ArtifactRef],
    ) -> _typing.Dict[str, _typing.Dict[str, Any]]:
        return {port: artifact.to_dict() for port, artifact in sorted(value.items())}

    @staticmethod
    def _output_artifacts_from_manifest(
        raw: Any,
    ) -> _typing.Dict[str, ArtifactRef]:
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise ValueError("stage output_artifacts must be an object")
        return {str(port): ArtifactRef.from_value(value) for port, value in raw.items()}

    def _validate_integrity(
        self,
        manifest: _typing.Dict[str, Any],
    ) -> _typing.Tuple[bool, str]:
        artifacts = manifest.get("artifacts")
        integrity = manifest.get("artifact_integrity")
        if not isinstance(artifacts, dict) or not artifacts:
            return False, "no_artifacts"
        if not isinstance(integrity, dict) or set(integrity) != set(artifacts):
            return False, "integrity_manifest_mismatch"
        for name, expected in integrity.items():
            if not isinstance(expected, dict):
                return False, f"invalid_integrity:{name}"
            path = self._local_artifact_path(artifacts[name])
            if path is None:
                return False, f"artifact_missing_or_external:{name}"
            if path.stat().st_size != expected.get("size_bytes"):
                return False, f"artifact_size_mismatch:{name}"
            if self._sha256(path) != expected.get("sha256"):
                return False, f"artifact_digest_mismatch:{name}"
        return True, "verified"

    def _restore_from_path(
        self,
        context: NodeExecutionContext,
        path: Path,
    ) -> _typing.Tuple[_typing.Union[NodeExecutionResult, None], str]:
        manifest = self._read(path)
        reason = "manifest_not_found"
        if manifest is not None:
            expected = {
                "status": "succeeded",
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "execution_fingerprint": context.execution_fingerprint,
                "cache_reusable": True,
            }
            mismatch = next(
                (key for key, value in expected.items() if manifest.get(key) != value),
                None,
            )
            if mismatch is not None:
                reason = f"manifest_mismatch:{mismatch}"
            elif not isinstance(manifest.get("outputs"), dict):
                reason = "outputs_not_restorable"
            else:
                valid, reason = self._validate_integrity(manifest)
                if valid:
                    result = NodeExecutionResult(
                        metrics=dict(manifest.get("metrics") or {}),
                        artifacts=dict(manifest.get("artifacts") or {}),
                        output_artifacts=self._output_artifacts_from_manifest(
                            manifest.get("output_artifacts")
                        ),
                        outputs=dict(manifest["outputs"]),
                    )
                    result.restored_manifest = manifest
                    return result, "verified"
        return None, reason

    @staticmethod
    def _rewrite_paths(value: Any, replacements: _typing.Dict[str, str]) -> Any:
        if isinstance(value, str):
            return replacements.get(value, value)
        if isinstance(value, list):
            return [StageManifestStore._rewrite_paths(item, replacements) for item in value]
        if isinstance(value, dict):
            return {
                key: StageManifestStore._rewrite_paths(item, replacements)
                for key, item in value.items()
            }
        return value

    @staticmethod
    def _lineage_state_is_supported(
        context: NodeExecutionContext,
        result: NodeExecutionResult,
    ) -> bool:
        descriptor = result.outputs.get("stage_state")
        if context.component == "PODProjection":
            from dsnnml.service.pod_projection_reuse import supports as supports_projection

            return supports_projection(context, result)
        from dsnnml.fmu.reuse import supports

        if supports(context, result):
            return True
        from dsnnml.domain.temporal_graph import SHAPE

        if context.runtime is not None and context.runtime.metadata.get("execution_shape") == SHAPE:
            from dsnnml.service.s3_temporal_pod_recovery import checked_reference_path

            port = {"PODReducer": "coefficients", "LSTMBlackbox": "predicted_coefficients"}.get(context.component)
            ref = result.output_artifacts.get(port) if port else None
            if not isinstance(descriptor, dict) or ref is None:
                return False
            return (
                descriptor.get("schema_version") == "1.0"
                and descriptor.get("execution_shape") == SHAPE
                and descriptor.get("component") == context.component
                and descriptor.get("node_id") == context.node_id
                and descriptor.get("execution_fingerprint") == context.execution_fingerprint
                and ref.kind == "stage_output" and ref.format == "pytorch"
                and bool(ref.checksum) and descriptor.get("checksum") == ref.checksum
                and descriptor.get("checkpoint") == result.artifacts.get("checkpoint") == str(checked_reference_path(context, ref))
                and all(descriptor.get(key) == ref.metadata.get(key) for key in (
                    "execution_shape", "node_id", "execution_fingerprint", "source_identity", "basis_identity"
                ))
                and all(isinstance(descriptor.get(key), str) and len(descriptor[key]) == 64
                        for key in ("source_identity", "basis_identity"))
            )
        if isinstance(descriptor, dict) and descriptor.get("execution_shape") == SHAPE:
            return False
        return (
            isinstance(descriptor, dict)
            and descriptor.get("schema_version") == "1.0"
            and descriptor.get("component") == context.component
            and context.component
            in {
                "PODReducer",
                "DMDReducer",
                "KrylovReducer",
                "BalancedTruncationReducer",
                "GNNTopologyModel",
            }
        )

    def _import_lineage_result(
        self,
        context: NodeExecutionContext,
        source_job_id: str,
        source_store: StageManifestStore,
        result: NodeExecutionResult,
        *,
        origin_type: str = "source_job",
        validation_reason: str = "lineage_source_verified_and_imported",
        precommit_check: _typing.Union[_typing.Callable[[], None], None] = None,
        temporal_pod_observation: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> NodeExecutionResult:
        source_manifest = result.restored_manifest
        if source_manifest is None:
            raise ValueError("lineage source manifest is missing")
        artifacts = dict(result.artifacts)
        source_integrity = source_manifest.get("artifact_integrity") or {}
        destination_dir = self.root.parent / "restored" / self._path(context).stem
        destination_dir.mkdir(parents=True, exist_ok=True)
        imported_artifacts: _typing.Dict[str, str] = {}
        replacements: _typing.Dict[str, str] = {}
        for artifact_name, raw_path in sorted(artifacts.items()):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested("lineage_before_copy")
            source_path = source_store._local_artifact_path(raw_path)
            expected = source_integrity.get(artifact_name) or {}
            if source_path is None or not isinstance(expected, dict):
                raise ValueError(f"lineage artifact is unavailable: {artifact_name}")
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", artifact_name)
            suffix = "".join(source_path.suffixes)
            destination = destination_dir / f"{safe_name}{suffix}"
            # Only the random atomic-copy suffix may exceed Windows MAX_PATH.
            # Keep the final artifact path/URI plain; extend filesystem IO only.
            temp = io_path(destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp"))
            try:
                shutil.copyfile(source_path, temp)
                if temp.stat().st_size != expected.get("size_bytes") or self._sha256(
                    temp
                ) != expected.get("sha256"):
                    raise ValueError(f"lineage artifact changed during import: {artifact_name}")
                os.replace(temp, destination)
            finally:
                # Strict temporal imports retain failed copies as evidence,
                # never as restorable models. Their admitted observation is
                # supplied only by the strict temporal POD importer. Other
                # stage families keep their existing temporary-file cleanup.
                if temporal_pod_observation is None and temp.exists():
                    temp.unlink()
            imported_artifacts[artifact_name] = str(destination)
            replacements[str(raw_path)] = str(destination)
            replacements[source_path.resolve().as_uri()] = destination.resolve().as_uri()

        imported_outputs = self._rewrite_paths(result.outputs, replacements)
        imported_output_artifacts_raw = self._rewrite_paths(
            self._output_artifacts_snapshot(result.output_artifacts),
            replacements,
        )
        imported_output_artifacts = self._output_artifacts_from_manifest(
            imported_output_artifacts_raw
        )
        if "fmu_reuse" in result.outputs:
            from dsnnml.fmu.reuse import rebind_imported_card

            rebind_imported_card(Path(imported_artifacts["base_card"]), replacements,
                                 context.runtime.run_id, self.root.parent, self._rewrite_paths)
        if context.component in {"PODProjection", "PODIdentification"}:
            from dsnnml.service.pod_projection_reuse import rebind_card

            rebind_card(imported_artifacts, replacements, context.runtime.run_id, self._rewrite_paths)
        strict_rbf = (context.component == "RBFLifter" and context.runtime is not None
                      and "s3_rbf_stage_claim" in context.runtime.metadata)
        if strict_rbf:
            from dsnnml.service.s3_rbf_recovery import rebind_card

            rebind_card(imported_artifacts, replacements, context.runtime.run_id, self._rewrite_paths)
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("lineage_before_commit")
        imported_integrity = self._artifact_integrity(imported_artifacts)
        if imported_integrity is None:
            raise ValueError("imported lineage artifacts failed validation")
        if strict_rbf:
            from dsnnml.service.s3_rbf_recovery import verify_imported

            verify_imported(context, NodeExecutionResult(metrics=dict(result.metrics), artifacts=imported_artifacts,
                output_artifacts=imported_output_artifacts, outputs=imported_outputs))
        if temporal_pod_observation is not None:
            from dsnnml.service.s3_temporal_pod_recovery import verify_imported

            projection = verify_imported(context, NodeExecutionResult(metrics=dict(result.metrics), artifacts=imported_artifacts,
                output_artifacts=imported_output_artifacts, outputs=imported_outputs))
            if _canonical(projection) != _canonical(temporal_pod_observation["projection"]):
                raise ValueError("temporal POD imported projection identity differs")
        if precommit_check is not None:
            precommit_check()
        if (strict_rbf or temporal_pod_observation is not None) and self._artifact_integrity(imported_artifacts) != imported_integrity:
            raise ValueError("RBF imported artifacts changed during final validation" if strict_rbf
                             else "temporal POD imported artifacts changed during final validation")
        if (strict_rbf or temporal_pod_observation is not None) and context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("s3_rbf_lineage_before_commit" if strict_rbf
                                                         else "s3_temporal_pod_before_commit")
        now = _utc_now()
        manifest = {
            "schema_version": "1.3",
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
            "execution_fingerprint": context.execution_fingerprint,
            "status": "succeeded",
            "inputs": self._inputs(context),
            "execution_envelope": self._execution_envelope(context),
            "execution_request_id": context.request_id,
            "execution_runtime": self._execution_runtime(context),
            "metrics": dict(result.metrics),
            "artifacts": imported_artifacts,
            "artifact_integrity": imported_integrity,
            "output_artifacts": imported_output_artifacts_raw,
            "outputs": imported_outputs,
            "started_at": now,
            "finished_at": now,
            "error": None,
            "cache_reusable": True,
            "cache_hit_count": 0,
            "cache_validation": {
                "status": "hit",
                "reason": validation_reason,
            },
            "cache_origin": {
                "type": origin_type,
                "source_job_id": source_job_id,
                "source_execution_fingerprint": source_manifest.get(
                    "execution_fingerprint",
                    "",
                ),
                "imported_at": now,
            },
        }
        if strict_rbf:
            # Keep only the validated direct-stage/model identity, not private
            # runtime metadata or workspace paths, for subsequent generations.
            manifest["cache_origin"]["rbf_completed_stage"] = self._json_snapshot(
                context.runtime.metadata["s3_rbf_stage_claim"])
        if temporal_pod_observation is not None:
            manifest["cache_origin"]["temporal_pod_stage"] = self._json_snapshot(temporal_pod_observation)
        target_path = self._path(context)
        self._write(target_path, manifest)
        if self._checkpoint_index is not None:
            self._checkpoint_index.register(target_path, manifest)
        imported = NodeExecutionResult(
            metrics=dict(result.metrics),
            artifacts=imported_artifacts,
            output_artifacts=imported_output_artifacts,
            outputs=dict(imported_outputs),
        )
        imported.restored_manifest = manifest
        return imported

    def restore(
        self,
        context: NodeExecutionContext,
    ) -> _typing.Union[NodeExecutionResult, None]:
        path = self._path(context)
        from dsnnml.service.s3_temporal_pod_recovery import applies as strict_temporal_pod

        if strict_temporal_pod(context):
            from dsnnml.service.s3_temporal_pod_recovery import restore_stage

            return restore_stage(self, context)
        if context.runtime is not None and any(key in context.runtime.metadata for key in (
                "s3_rbf_source_run_id", "s3_rbf_stage_claim")):
            from dsnnml.service.s3_rbf_recovery import restore_stage

            return restore_stage(self, context)
        if context.runtime is not None and any(key in context.runtime.metadata for key in (
                "s3_identification_source_run_id", "s3_identification_stage_claim")):
            from dsnnml.service.s3_identification_recovery import restore_stage

            return restore_stage(self, context)
        if context.runtime is not None and "s3_projection_source_run_id" in context.runtime.metadata:
            from dsnnml.service.s3_projection_recovery import restore_stage

            return restore_stage(self, context)
        if context.runtime is not None and any(key in context.runtime.metadata for key in ("s3_pod_source_run_id", "s3_dmd_source_run_id", "s3_rom_source_run_id")):
            from dsnnml.service.s3_reduction_recovery import restore_stage

            return restore_stage(self, context)
        if context.component == "PODIdentification":
            # Every retry revalidates all pinned inputs and rebuilds. Completed
            # stage reuse needs its own provenance rebind/validation contract.
            self._cache_miss_reasons[path] = "pod_identification_rebuild_required"
            return None
        if context.component == "PODProjection":
            from dsnnml.service.pod_projection_reuse import verify_inputs

            verify_inputs(context)
        if _requires_full_training_state(context):
            # Completed stages must not bypass owned epoch/episode validation.
            # Final-budget recovery republishes without optimizer updates.
            # Neither local, direct-source nor global stage imports apply here.
            self._cache_miss_reasons[path] = (
                "cnn_search_requires_supervised_recovery" if context.component == "CNNFieldEncoder"
                else "sac_requires_owned_episode_execution" if context.component == "SACAgent"
                else "s3_temporal_requires_owned_training_execution" if context.component == "LSTMBlackbox"
                else "joint_candidate_requires_owned_epoch_execution")
            return None
        result, reason = self._restore_from_path(context, path)
        if result is not None and context.component == "PODProjection" and not self._lineage_state_is_supported(context, result):
            result, reason = None, "pod_projection_state_not_supported"
        if result is not None:
            return result

        lineage_reason = reason
        checked_source_ids: _typing.Set[str] = set()
        for source_job_id, source_root in self._restore_sources:
            checked_source_ids.add(source_job_id)
            source_store = StageManifestStore(source_root)
            source_path = source_store._path(context)
            source_result, source_reason = source_store._restore_from_path(
                context,
                source_path,
            )
            if source_result is None:
                lineage_reason = f"lineage_source_miss:{source_job_id}:{source_reason}"
                continue
            if not self._lineage_state_is_supported(context, source_result):
                lineage_reason = f"lineage_source_not_supported:{source_job_id}:{context.component}"
                continue
            try:
                return self._import_lineage_result(
                    context,
                    source_job_id,
                    source_store,
                    source_result,
                )
            except (OSError, ValueError) as exc:
                lineage_reason = (
                    f"lineage_source_import_failed:{source_job_id}:{type(exc).__name__}"
                )

        if self._checkpoint_index is not None and context.component != "PODProjection":
            current_job_id = self.root.parent.name
            checked_source_ids.add(current_job_id)
            candidates = self._checkpoint_index.candidates(
                component=context.component,
                node_id=context.node_id,
                execution_fingerprint=context.execution_fingerprint,
                exclude_job_ids=checked_source_ids,
            )
            if (
                not candidates
                and not self._restore_sources
                and lineage_reason == "manifest_not_found"
            ):
                lineage_reason = "global_checkpoint_index_miss"
            for candidate in candidates:
                source_store = StageManifestStore(candidate.stages_root)
                source_result, source_reason = source_store._restore_from_path(
                    context,
                    candidate.manifest_path,
                )
                if source_result is None:
                    self._checkpoint_index.discard(
                        candidate.source_job_id,
                        candidate.manifest_path.name,
                    )
                    lineage_reason = (
                        "global_checkpoint_index_invalid:"
                        f"{candidate.source_job_id}:{source_reason}"
                    )
                    continue
                if not self._lineage_state_is_supported(context, source_result):
                    lineage_reason = (
                        "global_checkpoint_index_not_supported:"
                        f"{candidate.source_job_id}:{context.component}"
                    )
                    continue
                try:
                    return self._import_lineage_result(
                        context,
                        candidate.source_job_id,
                        source_store,
                        source_result,
                        origin_type="global_checkpoint_index",
                        validation_reason=(
                            "global_checkpoint_index_verified_and_imported"
                        ),
                    )
                except (OSError, ValueError) as exc:
                    self._checkpoint_index.discard(
                        candidate.source_job_id,
                        candidate.manifest_path.name,
                    )
                    lineage_reason = (
                        "global_checkpoint_index_import_failed:"
                        f"{candidate.source_job_id}:{type(exc).__name__}"
                    )
        self._cache_miss_reasons[path] = lineage_reason
        return None

    def reused(
        self,
        context: NodeExecutionContext,
        _result: NodeExecutionResult,
    ) -> None:
        path = self._path(context)
        manifest = self._read(path)
        if manifest is None:
            return
        manifest["cache_hit_count"] = int(manifest.get("cache_hit_count", 0)) + 1
        manifest["last_reused_at"] = _utc_now()
        manifest["cache_validation"] = {
            "status": "hit",
            "reason": (
                str(manifest["cache_validation"]["reason"])
                if manifest.get("cache_origin")
                and isinstance(manifest.get("cache_validation"), dict)
                and manifest["cache_validation"].get("reason")
                else "fingerprint_and_artifacts_verified"
            ),
        }
        self._write(path, manifest)

    def started(self, context: NodeExecutionContext) -> None:
        now = _utc_now()
        path = self._path(context)
        miss_reason = self._cache_miss_reasons.pop(path, "manifest_not_found")
        self._write(
            path,
            {
                "schema_version": "1.3",
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "execution_fingerprint": context.execution_fingerprint,
                "status": "running",
                "inputs": self._inputs(context),
                "execution_envelope": self._execution_envelope(context),
                "execution_request_id": context.request_id,
                "execution_runtime": self._execution_runtime(context),
                "metrics": {},
                "artifacts": {},
                "artifact_integrity": {},
                "output_artifacts": {},
                "outputs": {},
                "started_at": now,
                "finished_at": None,
                "error": None,
                "cache_reusable": False,
                "cache_hit_count": 0,
                "cache_validation": {
                    "status": "miss",
                    "reason": miss_reason,
                },
            },
        )

    def succeeded(
        self,
        context: NodeExecutionContext,
        result: NodeExecutionResult,
    ) -> None:
        path = self._path(context)
        manifest = self._read(path) or {}
        artifacts = dict(result.artifacts)
        integrity = self._artifact_integrity(artifacts)
        output_artifacts = self._output_artifacts_snapshot(result.output_artifacts)
        outputs = self._json_snapshot(result.outputs)
        cache_reusable = (bool(artifacts and integrity and outputs) and not _requires_full_training_state(context)
                          and context.component != "PODIdentification")
        manifest.update(
            {
                "status": "succeeded",
                "metrics": dict(result.metrics),
                "artifacts": artifacts,
                "artifact_integrity": integrity or {},
                "output_artifacts": output_artifacts,
                "outputs": outputs or {},
                "finished_at": _utc_now(),
                "error": None,
                "cache_reusable": cache_reusable,
            }
        )
        self._write(path, manifest)
        if self._checkpoint_index is not None:
            self._checkpoint_index.register(path, manifest)

    def failed(
        self,
        context: NodeExecutionContext,
        error: Exception,
    ) -> None:
        path = self._path(context)
        manifest = self._read(path) or {
            "schema_version": "1.3",
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
            "execution_fingerprint": context.execution_fingerprint,
            "inputs": self._inputs(context),
            "execution_envelope": self._execution_envelope(context),
            "execution_request_id": context.request_id,
            "execution_runtime": self._execution_runtime(context),
            "started_at": _utc_now(),
        }
        canceled = isinstance(error, CancellationRequested)
        manifest.update(
            {
                "status": "canceled" if canceled else "failed",
                "finished_at": _utc_now(),
                "error": (None if canceled else f"{type(error).__name__}: {error}"),
                "cache_reusable": False,
            }
        )
        process_termination = getattr(error, "process_termination", None)
        if isinstance(process_termination, dict):
            manifest["process_termination"] = self._json_snapshot(
                process_termination
            )
        if canceled:
            manifest["cancel_reason"] = error.reason
            manifest["cancel_safe_point"] = error.safe_point
        self._write(path, manifest)

    @staticmethod
    def _read(path: Path) -> _typing.Union[_typing.Dict[str, Any], None]:
        path = io_path(path)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def list(self) -> _typing.List[_typing.Dict[str, Any]]:
        manifests = [
            manifest
            for path in self.root.glob("*.json")
            if (manifest := self._read(path)) is not None
        ]
        return sorted(
            manifests,
            key=lambda item: (item.get("stage_id", ""), item.get("node_id", "")),
        )

    def load_checkpoint(
        self,
        manifest: _typing.Dict[str, Any],
        artifact_name: str = "checkpoint",
        *,
        map_location: str = "cpu",
    ) -> Any:
        """Verify a manifest-bound checkpoint before restricted Torch loading."""
        valid, reason = self._validate_integrity(manifest)
        if not valid:
            raise ValueError(f"checkpoint integrity validation failed: {reason}")
        artifacts = manifest.get("artifacts") or {}
        if artifact_name not in artifacts:
            raise ValueError(f"checkpoint artifact is missing: {artifact_name}")
        path = self._local_artifact_path(artifacts[artifact_name])
        if path is None:
            raise ValueError("checkpoint is outside the job directory")
        import torch

        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
        if isinstance(checkpoint, dict):
            component = checkpoint.get("component")
            node_id = checkpoint.get("node_id")
            if component is not None and component != manifest.get("component"):
                raise ValueError("checkpoint component does not match manifest")
            if node_id is not None and node_id != manifest.get("node_id"):
                raise ValueError("checkpoint node_id does not match manifest")
        return checkpoint
