"""Bounded decoding of pinned, service-owned native inference snapshots."""

import hashlib
import io
import json
import zipfile

from dsnnml.domain.incremental import validate_incremental

_SNAPSHOTS = {"CNNFieldEncoder": "cnn/cnn_field.pt", "LSTMBlackbox": "lstm/lstm_blackbox.pt",
              "TransformerAnomalyDetector": "anomaly/transformer_anomaly.pt"}
MAX_SNAPSHOT_BYTES = 128 * 1024 * 1024


def read_pinned_snapshot(parent, spec, component):
    """No model mutation. Caller supplies a service-owned Run and checks semantics.

    Bounded archive I/O is not a hard memory limit or an OS security sandbox.
    API previews must retain their separate timed-process isolation.
    """
    import torch

    from dsnnml.service.candidate_parent import _read_file

    validate_incremental(spec, component=component)
    if component not in _SNAPSHOTS:
        raise ValueError("unsupported native parent snapshot component")
    if parent.name != spec["parent_job_id"]:
        raise ValueError("incremental parent directory identity mismatch")
    status = json.loads(_read_file(parent / "status.json", 8 * 1024 * 1024,
                                   missing_code="PARENT_ARTIFACT_MISSING"))
    if not isinstance(status, dict) or status.get("job_id") != spec["parent_job_id"] or status.get("status") != "succeeded":
        raise ValueError("incremental parent must be succeeded")
    model_bytes = _read_file(parent / "onnx/blackbox_step.onnx", MAX_SNAPSHOT_BYTES,
                             missing_code="PARENT_ARTIFACT_MISSING")
    if hashlib.sha256(model_bytes).hexdigest() != spec["model_sha256"]:
        raise ValueError("incremental parent model checksum mismatch")
    del model_bytes
    raw = _read_file(parent / _SNAPSHOTS[component], MAX_SNAPSHOT_BYTES,
                     missing_code="PARENT_ARTIFACT_MISSING")
    if hashlib.sha256(raw).hexdigest() != spec["checkpoint_sha256"]:
        raise ValueError("incremental parent checkpoint checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_SNAPSHOT_BYTES:
            raise ValueError("incremental parent expanded checkpoint is too large")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
