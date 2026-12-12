"""Readonly thread separation cannot relax producer or checkpoint identity."""

import copy
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from dsnnml.service.cnn_temporal_observation import (
    compatible_producer,
    observation_context,
    producer_implementation,
)
from dsnnml.service.cnn_temporal_stage import TemporalFeatureStage, _implementation, _read_stage
from dsnnml.training.cnn_temporal_training import training_context
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.mark.parametrize("interval", [0, 1])
@pytest.mark.parametrize("fresh", [None, "observation-context-order"])
def test_observer_context_matches_producer_but_recovery_remains_strict(interval, fresh):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        stage = TemporalFeatureStage(None, None, None,
            {"implementation": _implementation(), "stage_identity": "1" * 64}, None, "2" * 64, True)
        kwargs = {"fresh_order_id": fresh, "checkpoint_interval_batches": interval}
        expected = training_context(stage, OPTIONS, **kwargs)
        assert observation_context(stage, OPTIONS, **kwargs) == expected
        torch.set_num_threads(1)
        assert observation_context(stage, OPTIONS, **kwargs) == expected
        with pytest.raises(ValueError, match="implementation changed"):
            training_context(stage, OPTIONS, **kwargs)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("field", ["torch", "numpy", "device", "dtype", "source_sha256",
                                   "mkldnn_enabled", "deterministic_algorithms", "extra", "missing"])
def test_other_producer_fields_cannot_drift(field):
    producer = _implementation()
    if field == "missing":
        del producer["dtype"]
    elif field in {"mkldnn_enabled", "deterministic_algorithms"}:
        producer[field] = not producer[field]
    else:
        producer[field] = "different"
    with pytest.raises(ValueError, match="producer implementation"):
        compatible_producer(producer)


@pytest.mark.parametrize("threads", [True, False, 0, -1, 1.0, "8", None])
def test_invalid_producer_thread_value_rejected(threads):
    producer = _implementation()
    producer["torch_threads"] = threads
    with pytest.raises(ValueError, match="producer implementation"):
        compatible_producer(producer)


def test_bounded_metadata_and_unchanged_stage_identity():
    producer = _implementation()
    producer["torch_threads"] = 8
    descriptor = {"implementation": producer, "features_shape": [1, 1]}
    metadata = {"descriptor": descriptor, "features_sha256": "0" * 64}
    raw = io.BytesIO()
    np.savez(raw, features=np.zeros((1, 1), dtype=np.float32),
             metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8))
    assert producer_implementation(raw.getvalue()) == producer
    changed = copy.deepcopy(descriptor)
    changed["implementation"]["torch_threads"] = 1
    with pytest.raises(ValueError, match="identity mismatch"):
        _read_stage(raw.getvalue(), changed)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header,
        {"descr": "|u1", "fortran_order": False, "shape": (2 ** 40,)})
    malformed = io.BytesIO()
    with zipfile.ZipFile(malformed, "w") as archive:
        archive.writestr("metadata.npy", header.getvalue())
        archive.writestr("features.npy", b"unused")
    with pytest.raises(ValueError, match="metadata allocation"):
        producer_implementation(malformed.getvalue())
