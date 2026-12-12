"""Bounded decoding of pinned, service-owned native inference snapshots."""

import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

from dsnnml.domain.incremental import validate_incremental

_SNAPSHOTS = {"CNNFieldEncoder": "cnn/cnn_field.pt", "LSTMBlackbox": "lstm/lstm_blackbox.pt",
              "TransformerAnomalyDetector": "anomaly/transformer_anomaly.pt"}
MAX_SNAPSHOT_BYTES = 128 * 1024 * 1024
MAX_STAGE_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_STAGE_ENTRIES = 64


def _gnn_snapshot_location(parent, spec=None, *, read_guard=None):
    path, size, _ = _stage_snapshot_location(parent, "GNNTopologyModel", "native_snapshot", spec, read_guard=read_guard)
    return path, size


def _stage_snapshot_location(parent, component, artifact_key, spec=None, *, read_guard=None):
    """Resolve one owned completed component stage, including retry artifacts.

    No canonical-path fallback: a loose file is not evidence of a completed stage.
    Stage JSON reads have a shared byte budget, not a separate budget per file.
    """
    from dsnnml.service.candidate_parent import _read_file

    root = parent / "stages"
    if read_guard is not None:
        read_guard(root)
    if root.resolve() != root.absolute() or not root.is_dir():
        raise ValueError("invalid parent stage directory")
    remaining, candidates = MAX_STAGE_MANIFEST_BYTES, []
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries, 1):
            if count > MAX_STAGE_ENTRIES:
                raise ValueError("parent stage entry budget exceeded")
            if not entry.name.endswith(".json"):
                continue
            path = Path(entry.path)
            if read_guard is not None:
                read_guard(path)
            raw = _read_file(path, remaining, missing_code="PARENT_ARTIFACT_MISSING")
            if read_guard is not None:
                read_guard(path)
            remaining -= len(raw)
            manifest = json.loads(raw)
            if not isinstance(manifest, dict):
                raise ValueError("invalid parent stage manifest")
            if manifest.get("component") == component:
                candidates.append((entry.name, manifest))
    if len(candidates) != 1:
        raise ValueError("parent requires exactly one " + component + " stage")
    filename, manifest = candidates[0]
    stage, node = manifest.get("stage_id"), manifest.get("node_id")
    runtime = manifest.get("execution_runtime")
    if (manifest.get("schema_version") != "1.3" or manifest.get("status") != "succeeded"
            or not isinstance(stage, str) or not stage or not isinstance(node, str) or not node
            or not isinstance(runtime, dict) or runtime.get("run_id") != parent.name
            or filename != hashlib.sha256(f"{stage}\0{node}".encode()).hexdigest()[:20] + ".json"):
        raise ValueError("parent stage identity or completion mismatch")
    artifacts, integrity = manifest.get("artifacts"), manifest.get("artifact_integrity")
    if not isinstance(artifacts, dict) or not isinstance(integrity, dict):
        raise ValueError("missing parent stage artifact integrity")
    raw_path, record = artifacts.get(artifact_key), integrity.get(artifact_key)
    if (not isinstance(raw_path, str) or not raw_path or not isinstance(record, dict)
            or not isinstance(record.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
            or (spec is not None and record["sha256"] != spec["checkpoint_sha256"])
            or type(record.get("size_bytes")) is not int or not 0 < record["size_bytes"] <= MAX_SNAPSHOT_BYTES):
        raise ValueError("invalid parent native artifact record")
    path = Path(raw_path)
    if not path.is_absolute():
        path = parent / path
    # Preserve the lexical path for _read_file's symlink/junction rejection.
    if ".." in path.parts or path.absolute() != path.resolve():
        raise ValueError("invalid parent native artifact path")
    path.absolute().relative_to(parent.absolute())
    if record.get("path") != str(path.absolute()):
        raise ValueError("parent artifact paths disagree")
    return path, record["size_bytes"], manifest


def _temporal_snapshot_location(parent, spec=None, *, read_guard=None):
    """Locate a same-grid LSTM, never the independent blackbox LSTM file."""
    from dsnnml.domain.temporal_graph import SHAPE

    path, size, manifest = _stage_snapshot_location(parent, "LSTMBlackbox", "checkpoint", spec, read_guard=read_guard)
    outputs = manifest.get("outputs")
    state = outputs.get("stage_state") if isinstance(outputs, dict) else None
    fingerprint = manifest.get("execution_fingerprint")
    if (not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint)
            or not isinstance(state, dict) or state.get("schema_version") != "1.0"
            or state.get("execution_shape") != SHAPE or state.get("component") != "LSTMBlackbox"
            or state.get("node_id") != manifest["node_id"] or state.get("execution_fingerprint") != fingerprint
            or state.get("checkpoint") != str(path.absolute())
            or state.get("checksum") != "sha256:" + manifest["artifact_integrity"]["checkpoint"]["sha256"]):
        raise ValueError("parent temporal stage lineage mismatch")
    return path, size, manifest


def read_pinned_snapshot(parent, spec, component, *, execution_shape=None, read_guard=None):
    """No model mutation. Caller supplies a service-owned Run and checks semantics.

    Bounded archive I/O is not a hard memory limit or an OS security sandbox.
    API previews must retain their separate timed-process isolation.
    """
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.candidate_parent import _read_file

    guard = require_independent_path if read_guard is None else read_guard
    observed = set()

    def check(path):
        guard(path)
        observed.add(path)

    validate_incremental(spec, component=component)
    if execution_shape is not None and (execution_shape != "same_grid_temporal_v1" or component != "LSTMBlackbox"):
        raise ValueError("unsupported parent snapshot execution shape")
    if component not in _SNAPSHOTS and component != "GNNTopologyModel":
        raise ValueError("unsupported native parent snapshot component")
    if parent.name != spec["parent_job_id"]:
        raise ValueError("incremental parent directory identity mismatch")
    check(parent)
    status = json.loads(_read_file(parent / "status.json", 8 * 1024 * 1024,
                                   missing_code="PARENT_ARTIFACT_MISSING", read_guard=check))
    if not isinstance(status, dict) or status.get("job_id") != spec["parent_job_id"] or status.get("status") != "succeeded":
        raise ValueError("incremental parent must be succeeded")
    model_bytes = _read_file(parent / "onnx/blackbox_step.onnx", MAX_SNAPSHOT_BYTES,
                             missing_code="PARENT_ARTIFACT_MISSING", read_guard=check)
    if hashlib.sha256(model_bytes).hexdigest() != spec["model_sha256"]:
        raise ValueError("incremental parent model checksum mismatch")
    del model_bytes
    if execution_shape == "same_grid_temporal_v1":
        path, expected_size, _ = _temporal_snapshot_location(parent, spec, read_guard=check)
    elif component == "GNNTopologyModel":
        path, expected_size = _gnn_snapshot_location(parent, spec, read_guard=check)
    else:
        path, expected_size = parent / _SNAPSHOTS[component], None
    raw = _read_file(path, MAX_SNAPSHOT_BYTES,
                     missing_code="PARENT_ARTIFACT_MISSING", read_guard=check)
    if expected_size is not None and len(raw) != expected_size:
        raise ValueError("incremental parent checkpoint size mismatch")
    if hashlib.sha256(raw).hexdigest() != spec["checkpoint_sha256"]:
        raise ValueError("incremental parent checkpoint checksum mismatch")
    payload = decode_snapshot_bytes(raw)
    # A later read/decode must not hide a changed boundary observed earlier.
    for path in observed:
        guard(path)
    return payload


def decode_snapshot_bytes(raw):
    """Bounded restricted CPU decode; caller must first verify ownership and SHA."""
    import torch

    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_SNAPSHOT_BYTES:
        raise ValueError("native checkpoint bytes exceed size budget")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_SNAPSHOT_BYTES:
            raise ValueError("incremental parent expanded checkpoint is too large")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
