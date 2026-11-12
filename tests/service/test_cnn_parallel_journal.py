"""Synthetic manifest/byte evidence, not trained checkpoints or recovery proof."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal


def journal(tmp_path):
    result = ParallelSearchJournal(tmp_path / "attempt", source_context())
    result.bind_identity({"contract": "synthetic-test-only"})
    return result


def source_context():
    return SimpleNamespace(component="CNNFieldEncoder", node_id="cnn", inputs={},
        execution_fingerprint="a" * 64, runtime=SimpleNamespace(run_id="run", device="cpu"),
        parameters={"epochs": 2, "hpo": {"search_space": {"lr": [.001, .002]},
            "max_trials": 2, "timeout_seconds": 30, "seed": 9}})


def evidence(instance, number, epoch=2):
    stem = hashlib.sha256(b"CNNFieldEncoder\0cnn").hexdigest()[:20]
    directory = instance.attempt / f"trial-{number:03d}/checkpoints/in_progress"
    directory.mkdir(parents=True, exist_ok=True)
    filename = stem + "-" + "a" * 32 + ".pt"
    raw = b"synthetic evidence, not a torch checkpoint"
    path = directory / filename
    path.write_bytes(raw)
    manifest = {"schema_version": "1.0", "kind": "in_progress_training", "component": "CNNFieldEncoder",
        "node_id": "cnn", "completed_epoch": epoch,
        "execution_fingerprint": instance.state["candidates"][number - 1]["execution_fingerprint"],
        "checkpoint_file": filename, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (directory / (stem + "-resume.json")).write_text(json.dumps(manifest), encoding="utf-8")
    return {"trial": number, "parameters": instance.state["candidates"][number - 1]["parameters"],
            "best_epoch": 1, "best_val_loss": float(number)}, path


def test_out_of_order_completion_and_ordered_revalidated_records(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    instance.reserve(2)
    for number in (2, 1):
        record, _ = evidence(instance, number)
        instance.complete(number, record)
        record["best_val_loss"] = 999
    assert [r["trial"] for r in instance.verified_records()] == [1, 2]
    assert instance.state["reserved_epochs"] == 4
    assert json.loads(instance.path.read_bytes()) == instance.state
    assert instance.state["search_resume_supported"] is False


def test_duplicate_reservation_completion_and_partial_selection_rejected(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    original = instance.path.read_bytes()
    with pytest.raises(ValueError, match="already reserved"):
        instance.reserve(1)
    assert instance.path.read_bytes() == original
    record, _ = evidence(instance, 1)
    instance.complete(1, record)
    with pytest.raises(ValueError, match="requires reserved"):
        instance.complete(1, record)
    with pytest.raises(ValueError, match="incomplete"):
        instance.verified_records()


def test_persistence_failure_fences_journal_without_refund(tmp_path, monkeypatch):
    instance = journal(tmp_path)
    original = instance.path.read_bytes()
    def fail(*args):
        raise OSError("injected replace failure")
    monkeypatch.setattr("dsnnml.service.cnn_parallel_journal.os.replace", fail)
    with pytest.raises(OSError):
        instance.reserve(1)
    assert instance.path.read_bytes() == original
    assert not list(instance.attempt.glob("*.tmp"))
    with pytest.raises(RuntimeError, match="unavailable"):
        instance.reserve(1)


def test_changed_checkpoint_blocks_selection(tmp_path):
    instance = journal(tmp_path)
    for number in (1, 2):
        instance.reserve(number)
        record, path = evidence(instance, number)
        instance.complete(number, record)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch"):
        instance.verified_records()


def test_multiple_partial_candidates_sealed_without_refunding(tmp_path):
    instance = journal(tmp_path)
    for number in (2, 1):
        instance.reserve(number)
        evidence(instance, number, epoch=1)
        instance.record_progress(number)
    instance.finish("failed")
    persisted = json.loads(instance.path.read_bytes())
    assert persisted["reserved_epochs"] == 4
    assert persisted["phase"] == "failed"
    assert persisted["elapsed_seconds"] >= 0
    assert [item["checkpoint_pointer"]["manifest"]["completed_epoch"]
            for item in persisted["candidates"]] == [1, 1]
    for operation in (lambda: instance.reserve(1), lambda: instance.record_progress(1),
                      lambda: instance.finish("failed")):
        with pytest.raises(ValueError, match="terminal"):
            operation()
    assert instance.path.read_bytes() == json.dumps(persisted, ensure_ascii=False, allow_nan=False).encode("utf-8")


def test_progress_regression_and_same_position_mutation_rejected(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    evidence(instance, 1, epoch=2)
    instance.record_progress(1)
    original = instance.path.read_bytes()
    evidence(instance, 1, epoch=1)
    with pytest.raises(ValueError, match="regressed"):
        instance.record_progress(1)
    _, path = evidence(instance, 1, epoch=2)
    pointer = path.parent / (path.name[:20] + "-resume.json")
    manifest = json.loads(pointer.read_bytes())
    manifest["extra_observation"] = "changed"
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="without progress"):
        instance.record_progress(1)
    assert instance.path.read_bytes() == original


def test_candidate_identity_mismatch_cannot_be_registered(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    record, path = evidence(instance, 1)
    pointer = path.parent / (path.name[:20] + "-resume.json")
    manifest = json.loads(pointer.read_bytes())
    manifest["execution_fingerprint"] = instance.state["candidates"][1]["execution_fingerprint"]
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    original = instance.path.read_bytes()
    with pytest.raises(ValueError, match="identity mismatch"):
        instance.record_progress(1)
    with pytest.raises(ValueError, match="identity mismatch"):
        instance.complete(1, record)
    assert instance.path.read_bytes() == original


def test_evaluated_terminal_requires_all_candidates(tmp_path):
    instance = journal(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        instance.finish("evaluated")
    for number in (2, 1):
        instance.reserve(number)
        record, _ = evidence(instance, number)
        instance.complete(number, record)
    instance.finish("evaluated")
    assert instance.state["phase"] == "evaluated"
    assert len(instance.verified_records()) == 2
