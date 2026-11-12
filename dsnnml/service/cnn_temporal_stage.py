"""Atomic owned frozen-feature stage; not public production graph admission.

Each invocation verifies the original source and dataset, even when reusing a
stage. Interrupted extraction never publishes a partial artifact. Invalid
existing artifacts are rejected, never silently overwritten or recomputed.
"""

import hashlib
import io
import json
import math
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.cnn_temporal_source import _hash, load_cnn_temporal_source
from dsnnml.service.cnn_temporal_validation import load_cnn_temporal_data

CONTRACT = "cnn-temporal-feature-stage-v1"
MAX_FEATURE_BYTES = 64 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_BATCH_MAP_BYTES = 32 * 1024 * 1024
MAX_FILE_BYTES = MAX_FEATURE_BYTES + MAX_METADATA_BYTES + 4096


def _cancel(token, point):
    if token is not None:
        token.raise_if_requested(point)


def _implementation():
    """Source and numerical runtime identity; no GPU detection or state changes."""
    import torch

    root = Path(__file__).resolve().parents[1]
    names = ("service/cnn_temporal_stage.py", "service/cnn_temporal_source.py",
             "service/cnn_temporal_validation.py", "service/cnn_incremental.py",
             "service/parent_snapshot.py", "service/candidate_parent.py",
             "training/cnn_temporal_data.py", "domain/cnn_temporal.py",
             "domain/cnn_features.py", "domain/cnn_architecture.py", "domain/cnn_geometry.py", "domain/cnn_transfer.py",
             "models/cnn_features.py", "models/cnn_designed.py", "models/cnn_field.py")
    return {"source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names},
            "torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu", "dtype": "float32",
            "torch_threads": torch.get_num_threads(), "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


@dataclass(frozen=True)
class TemporalFeatureStage:
    features: np.ndarray
    data: object
    encoder: object
    descriptor: dict
    artifact_path: Path
    artifact_sha256: str
    reused: bool

    def window(self, split, index):
        # Validate bounds via the same data window implementation. History and
        # target cannot cross splits/trajectories, and targets are never shifted.
        _, target = self.data.window(split, index)
        row = int(self.data.target_indices[split][index])
        return self.features[row - self.data.parameters["sequence_length"]:row], target


def _read_stage(raw, expected):
    """Check every member header before allocation; never load pickle/object."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if (len(archive.namelist()) != 2 or set(archive.namelist()) != {"features.npy", "metadata.npy"}
                or sum(m.file_size for m in archive.infolist()) > MAX_FILE_BYTES):
            raise ValueError("invalid CNN temporal feature stage members or size")
        for name in ("features.npy", "metadata.npy"):
            member = archive.getinfo(name)
            if member.flag_bits & 1 or member.compress_type != zipfile.ZIP_STORED:
                raise ValueError("feature stages require unencrypted stored NPY members")
            with archive.open(name) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("unsupported feature-stage NPY version")
                if name == "features.npy":
                    valid = shape == tuple(expected["features_shape"]) and dtype == np.dtype("float32")
                    size = expected["features_shape"][0] * expected["features_shape"][1] * 4
                else:
                    valid = (len(shape) == 1 and type(shape[0]) is int and 0 < shape[0] <= MAX_METADATA_BYTES
                             and dtype == np.dtype("uint8"))
                    size = shape[0] if valid else -1
                if not valid or fortran or stream.tell() + size != member.file_size:
                    raise ValueError("invalid feature-stage NPY shape/dtype/allocation")
        with archive.open("metadata.npy") as stream:
            metadata = json.loads(np.lib.format.read_array(stream, allow_pickle=False).tobytes())
        if (not isinstance(metadata, dict) or set(metadata) != {"descriptor", "features_sha256"}
                or _hash(metadata["descriptor"]) != _hash(expected)
                or not isinstance(metadata["features_sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", metadata["features_sha256"])):
            raise ValueError("feature-stage identity mismatch")
        with archive.open("features.npy") as stream:
            features = np.lib.format.read_array(stream, allow_pickle=False)
    if (not np.isfinite(features).all()
            or hashlib.sha256(features.tobytes()).hexdigest() != metadata["features_sha256"]):
        raise ValueError("feature-stage payload integrity failure")
    features.setflags(write=False)
    return features


def prepare_cnn_temporal_stage(parent, workspace, artifact, parameters, *, expected_source_identity,
                               extraction_batch_size=16, expected_artifact_sha256=None, cancellation_token=None):
    """Create or verify one internal stage in a different sibling Run workspace.

    Caller owns service Run resolution and supervision. A pinned artifact digest
    (from a completed stage record) requires reuse and must never trigger rebuild.
    Successful reuse still requires readable, valid original source and data.
    """
    import torch

    _cancel(cancellation_token, "cnn_temporal_stage_start")
    for value in (expected_source_identity, expected_artifact_sha256):
        if value is not None and (not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)):
            raise ValueError("invalid CNN temporal pinned identity")
    if expected_source_identity is None:
        raise ValueError("CNN temporal extraction requires an explicit pinned source identity")
    if type(extraction_batch_size) is not int or not 1 <= extraction_batch_size <= 256:
        raise ValueError("extraction_batch_size must be an integer in [1,256]")
    parent, workspace = Path(parent).absolute(), Path(workspace).absolute()
    if (workspace != workspace.resolve() or parent != parent.resolve() or workspace == parent
            or workspace.parent != parent.parent or not workspace.is_dir()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", workspace.name)):
        raise ValueError("feature stage requires a different existing owned sibling Run workspace")
    path = workspace / "cnn_temporal_features.npz"
    if path.is_symlink() or path.absolute() != path.resolve():
        raise ValueError("feature stage path must not be redirected")
    if expected_artifact_sha256 is not None and not path.is_file():
        raise ValueError("pinned feature stage is missing; refusing rebuild")
    ref, data = load_cnn_temporal_data(artifact, parameters)
    _cancel(cancellation_token, "cnn_temporal_data_loaded")
    encoder, evidence = load_cnn_temporal_source(parent, data.parameters, data.file_sha256,
                                               expected_source_identity=expected_source_identity)
    count, width = len(data.times), encoder.feature_dim
    if count * width * 4 > MAX_FEATURE_BYTES:
        raise ValueError("feature matrix exceeds 64 MiB budget")
    structure = evidence["structure"]
    channels = (structure["channels"] if "channels" in structure else
                [b["out_channels"] for b in structure["component_definition"]["architecture"]["blocks"]])
    map_bytes = min(count, extraction_batch_size) * max([len(data.parameters["input_variables"]), *channels]) * math.prod(encoder.spatial_shape) * 4
    if map_bytes > MAX_BATCH_MAP_BYTES:
        raise ValueError("single batch feature map estimate exceeds 32 MiB; reduce extraction_batch_size")
    mean, scale = data.target_statistics()
    descriptor = {"contract": CONTRACT, "source_identity": evidence["source_identity"],
        "source_job_id": parent.name, "dataset_identity": data.identity,
        "dataset_version": ref.version, "artifact_id": ref.artifact_id,
        "binding_identity": _hash({"contract": "cnn-temporal-binding-v1", "source_identity": evidence["source_identity"],
                                   "dataset_identity": data.identity}),
        "parameters": data.parameters, "features_shape": [count, width],
        "target_mean": mean.tolist(), "target_scale": scale.tolist(),
        "window_counts": {name: len(rows) for name, rows in data.target_indices.items()},
        "extraction_batch_size": extraction_batch_size, "implementation": _implementation()}
    # Stage identity includes data version, extraction grouping and numerical
    # implementation; it is intentionally stricter than preview binding_identity.
    descriptor["stage_identity"] = _hash(descriptor)
    # A pin requires a read even if the file disappeared after the early check.
    # Missing/read failures must never fall through to fresh feature extraction.
    if path.exists() or expected_artifact_sha256 is not None:
        raw = _read_file(path, MAX_FILE_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
        digest = hashlib.sha256(raw).hexdigest()
        if expected_artifact_sha256 is not None and digest != expected_artifact_sha256:
            raise ValueError("pinned feature artifact checksum mismatch")
        features = _read_stage(raw, descriptor)
        _cancel(cancellation_token, "cnn_temporal_stage_reused")
        return TemporalFeatureStage(features, data, encoder, descriptor, path, digest, True)

    features = np.empty((count, width), dtype=np.float32)
    for start in range(0, count, extraction_batch_size):
        _cancel(cancellation_token, "cnn_temporal_encode_batch")
        # Copy a bounded batch so Torch cannot alias read-only original data.
        batch = torch.from_numpy(data.grids[start:start + extraction_batch_size].copy()).flatten(1)
        features[start:start + extraction_batch_size] = encoder(batch).numpy()
    metadata = {"descriptor": descriptor, "features_sha256": hashlib.sha256(features.tobytes()).hexdigest()}
    encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("feature-stage metadata exceeds 1 MiB")
    _cancel(cancellation_token, "cnn_temporal_before_stage_write")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".cnn-temporal-", suffix=".tmp", dir=workspace, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, features=features, metadata=np.frombuffer(encoded, dtype=np.uint8))
            stream.flush()
            os.fsync(stream.fileno())
        raw = _read_file(temporary, MAX_FILE_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
        # Validate our persisted bytes before publication, not just memory arrays.
        features = _read_stage(raw, descriptor)
        digest = hashlib.sha256(raw).hexdigest()
        _cancel(cancellation_token, "cnn_temporal_before_stage_publish")
        # Atomic exclusive publication on supported same-volume filesystems.
        # No replace fallback: another completed stage must never be overwritten.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()
    return TemporalFeatureStage(features, data, encoder, descriptor, path, digest, False)
