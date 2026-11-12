import copy
import json

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import online_drift as drift


def sources(root):
    refs = []
    for role, offset in (("reference", 0), ("current", 2)):
        path = root / (role + ".npz")
        np.savez(path, inputs=np.full((2, 1), offset), times_seconds=np.array([offset, offset + 1]))
        meta = dict(contract_id=drift.WINDOW_CONTRACT, window_id=role,
            sample_ids=[role + "0", role + "1"], sample_namespace="sensors-v1",
            features=[{"name": "temperature", "unit": "K"}], coordinate_frame="site-1",
            time_origin="2026-10-01T00:00:00Z", time_unit="s")
        refs.append(ArtifactRef.from_local_file(role, path, kind="dataset", format="npz",
            version="v1", metadata=meta).to_dict())
    return refs


def assess(refs):
    return drift.assess_drift_artifacts(*refs, thresholds=[.5], minimum_samples=2)


def replace(ref, **changes):
    artifact = ArtifactRef.from_value(ref)
    path = artifact.local_path()
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays.update(changes)
    np.savez(path, **arrays)
    return ArtifactRef.from_local_file(artifact.artifact_id, path, kind="dataset", format="npz",
        version=artifact.version, metadata=artifact.metadata).to_dict()


def test_pinned_report_read_only_deterministic(tmp_path):
    refs = sources(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = assess(refs)
    assert result == assess(refs)
    assert result["status"] == "threshold_exceeded"
    assert result["metrics"]["maximum_distance"] == 1.
    assert result["source_binding_verified"] is True
    assert result["model_binding_verified"] is False
    assert result["execution_authorized"] is False
    assert "uri" not in result["sources"]["reference"]
    json.dumps(result, allow_nan=False)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("key,value", [
    ("window_id", "reference"), ("sample_ids", ["reference0", "current1"]),
    ("sample_ids", ["same", "same"]), ("sample_namespace", "other"),
    ("features", [{"name": "temperature", "unit": "C"}]), ("coordinate_frame", "other"),
    ("time_origin", "2026-10-01T00:00:00"), ("time_unit", "ms"),
    ("contract_id", "other"), ("extra", True),
])
def test_metadata_rejection(tmp_path, key, value):
    refs = sources(tmp_path)
    refs[1]["metadata"][key] = copy.deepcopy(value)
    with pytest.raises(ValueError):
        assess(refs)


@pytest.mark.parametrize("changes", [
    {"inputs": np.ones((1, 1))}, {"inputs": np.array([[2**53 + 1], [2**53 + 2]], dtype=np.int64)},
    {"times_seconds": np.array([1, 2])}, {"times_seconds": np.array([3, 2])},
    {"times_seconds": np.array([2**53 + 1, 2**53 + 2], dtype=np.int64)},
    {"inputs": np.array([[np.nan], [1.]])},
])
def test_arrays_rejected_before_lossy_comparison(tmp_path, changes):
    refs = sources(tmp_path)
    refs[1] = replace(refs[1], **changes)
    with pytest.raises(ValueError):
        assess(refs)


@pytest.mark.parametrize("index", [0, 1])
def test_hash_and_post_computation_recheck(tmp_path, monkeypatch, index):
    refs = sources(tmp_path)
    original = drift.assess_input_drift
    def change_source(*args, **kwargs):
        result = original(*args, **kwargs)
        ArtifactRef.from_value(refs[index]).local_path().write_bytes(b"replaced")
        return result
    monkeypatch.setattr(drift, "assess_input_drift", change_source)
    with pytest.raises(ValueError):
        assess(refs)


def test_unsigned_precision_and_unequal_rows(tmp_path):
    refs = sources(tmp_path)
    refs[1] = replace(refs[1], inputs=np.array([[2**64 - 1], [0]], dtype=np.uint64))
    with pytest.raises(ValueError, match="exact"):
        assess(refs)
    refs[1] = replace(refs[1], inputs=np.ones((3, 1)), times_seconds=np.array([2, 3, 4]))
    refs[1]["metadata"]["sample_ids"].append("current2")
    assert assess(refs)["current_sample_count"] == 3
