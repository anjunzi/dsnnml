"""Readonly producer identity reconstruction, never recovery authorization.

The observer uses one CPU thread without recomputing features. Only its thread
budget may differ; the producer's original identity remains bound to evidence.
Keep training/producer modules unchanged because their bytes enter identities.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from dsnnml.service.cnn_temporal_source import _hash
from dsnnml.service.cnn_temporal_stage import (
    MAX_FILE_BYTES,
    MAX_METADATA_BYTES,
    TemporalFeatureStage,
    _implementation,
)


def producer_implementation(raw):
    """Read bounded metadata only; full stage/payload/pin checks remain required."""
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("feature observation exceeds file limit")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if (len(archive.namelist()) != 2
                or set(archive.namelist()) != {"features.npy", "metadata.npy"}
                or sum(m.file_size for m in archive.infolist()) > MAX_FILE_BYTES):
            raise ValueError("invalid feature observation archive")
        member = archive.getinfo("metadata.npy")
        if member.flag_bits & 1 or member.compress_type != zipfile.ZIP_STORED:
            raise ValueError("metadata must be unencrypted and stored")
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("unsupported observation metadata version")
            if (len(shape) != 1 or type(shape[0]) is not int
                    or not 0 < shape[0] <= MAX_METADATA_BYTES or fortran
                    or dtype != np.dtype("uint8")
                    or stream.tell() + shape[0] != member.file_size):
                raise ValueError("invalid observation metadata allocation")
            metadata = json.loads(stream.read(shape[0]))
    if not isinstance(metadata, dict) or set(metadata) != {"descriptor", "features_sha256"}:
        raise ValueError("invalid observation metadata")
    return compatible_producer(metadata["descriptor"]["implementation"])


def compatible_producer(producer):
    """Validate every runtime/code field except the observer thread budget."""
    expected = _implementation()
    if (not isinstance(producer, dict) or set(producer) != set(expected)
            or type(producer["torch_threads"]) is not int or producer["torch_threads"] < 1):
        raise ValueError("invalid producer implementation")
    expected["torch_threads"] = producer["torch_threads"]
    if _hash(producer) != _hash(expected):
        raise ValueError("producer implementation differs beyond observer threads")
    return expected


def observation_context(stage, parameters, *, fresh_order_id=None, checkpoint_interval_batches=0):
    """Mirror the evidence-bound context without invoking strict recovery entry.

    Parity with training_context is tested for epoch/batch and fresh contexts.
    This does not permit training under a different runtime or thread count.
    """
    from dsnnml.domain.cnn_temporal_initialization import bind_fresh_order
    from dsnnml.domain.cnn_temporal_training import resolved_training_parameters
    from dsnnml.training.cnn_temporal_training import SCHEMA

    if type(stage) is not TemporalFeatureStage:
        raise ValueError("invalid observation stage")
    compatible_producer(stage.descriptor["implementation"])
    budget = resolved_training_parameters(parameters, checkpoint_interval_batches)
    checkpoint_interval_batches = budget["checkpoint_interval_batches"]
    root = Path(__file__).resolve().parents[1]
    names = ("domain/cnn_temporal_initialization.py", "domain/cnn_temporal_training.py", "domain/lstm_architecture.py",
             "training/cnn_temporal_training.py", "training/temporal_candidate_resume.py",
             "service/cnn_temporal_training.py", "training/resume_checkpoint.py", "service/checkpoint_integrity.py",
             "models/cnn_temporal.py", "models/lstm_blackbox.py", "training/cnn_batch_progress.py")
    context = bind_fresh_order({"contract": SCHEMA, "stage_identity": stage.descriptor["stage_identity"],
        "feature_artifact_sha256": stage.artifact_sha256, "budget": budget,
        "implementation": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}, fresh_order_id)
    if type(checkpoint_interval_batches) is not int or checkpoint_interval_batches < 0:
        raise ValueError("invalid CNN temporal checkpoint interval")
    if checkpoint_interval_batches:
        context.update(contract="cnn-temporal-batch-v1", checkpoint_interval_batches=checkpoint_interval_batches)
    return context
