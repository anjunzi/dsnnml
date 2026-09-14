import hashlib
import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record


@pytest.fixture
def evidence(tmp_path):
    stem = hashlib.sha256(b"CNNFieldSurrogate\0cnn").hexdigest()[:20]
    root = tmp_path / "trial-001/checkpoints/in_progress"
    root.mkdir(parents=True)
    checkpoint = root / (stem + "-" + "a" * 32 + ".pt")
    # Intentionally not a torch archive: this boundary must never deserialize.
    checkpoint.write_bytes(b"bounded checkpoint evidence")
    manifest = {"schema_version": "1.0", "kind": "in_progress_training",
                "component": "CNNFieldSurrogate", "node_id": "cnn",
                "execution_fingerprint": "b" * 64, "completed_epoch": 2,
                "checkpoint_file": checkpoint.name, "size_bytes": checkpoint.stat().st_size,
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    pointer = root / (stem + "-resume.json")
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, pointer, checkpoint, manifest


def verify(evidence, **kwargs):
    return checkpoint_snapshot(evidence[0], 1, "CNNFieldSurrogate", "cnn", 2, **kwargs)


def test_bytes_verified_without_deserialization_or_source_mutation(evidence):
    before = [path.read_bytes() for path in evidence[1:3]]
    snapshot = verify(evidence)
    assert snapshot["checkpoint_bytes_revalidated"] is True
    assert verify(evidence, expected=snapshot) == snapshot
    assert [path.read_bytes() for path in evidence[1:3]] == before


@pytest.mark.parametrize("key,value", [
    ("schema_version", "9"), ("kind", "model"), ("component", "Other"),
    ("node_id", "other"), ("completed_epoch", 1), ("completed_epoch", True),
    ("completed_batches", 1), ("execution_fingerprint", "invalid"),
    ("checkpoint_file", "../../external.pt"), ("checkpoint_file", "C:\\external.pt"),
    ("size_bytes", True), ("size_bytes", 0), ("size_bytes", 512 * 1024 * 1024 + 1),
    ("sha256", "0" * 64),
])
def test_invalid_manifest_rejected(evidence, key, value):
    evidence[3][key] = value
    evidence[1].write_text(json.dumps(evidence[3]), encoding="utf-8")
    with pytest.raises(ValueError, match="HPO"):
        verify(evidence)


@pytest.mark.parametrize("change", ["missing", "size", "digest", "pointer", "oversize", "array", "json"])
def test_missing_changed_or_malformed_evidence_rejected(evidence, change):
    snapshot = verify(evidence)
    if change == "missing":
        evidence[2].unlink()
    elif change == "size":
        evidence[2].write_bytes(b"short")
    elif change == "digest":
        evidence[2].write_bytes(b"x" * evidence[2].stat().st_size)
    elif change == "pointer":
        evidence[1].write_bytes(evidence[1].read_bytes() + b" ")
    else:
        evidence[1].write_text({"oversize": " " * 65537, "array": "[]", "json": "{"}[change])
    with pytest.raises(ValueError, match="HPO"):
        verify(evidence, expected=snapshot)


def test_hash_verification_obeys_cancellation(evidence):
    class Stop:
        def raise_if_requested(self, point):
            assert point == "hpo_checkpoint_verification"
            raise CancellationRequested("stop")

    with pytest.raises(CancellationRequested):
        verify(evidence, cancellation_token=Stop())


@pytest.mark.parametrize("change", [
    {"trial": True}, {"trial": 2}, {"parameters": {"epochs": 1}},
    {"best_val_loss": float("nan")}, {"best_val_loss": float("inf")},
    {"best_val_loss": -1}, {"best_val_loss": True}, {"best_epoch": 0},
    {"best_epoch": True}, {"best_epoch": 3},
])
def test_candidate_plan_and_metrics_checked(change):
    record = {"trial": 1, "parameters": {"epochs": 2}, "best_val_loss": 0.1, "best_epoch": 1}
    validate_trial_record(record, 1, {"epochs": 2})
    record.update(change)
    with pytest.raises(ValueError, match="HPO"):
        validate_trial_record(record, 1, {"epochs": 2})
