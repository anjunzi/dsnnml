"""Stopped synthetic sources: this never deserializes or trains a model."""

import json

import pytest

from dsnnml.service.cnn_parallel_source import inspect_parallel_source
from tests.service.test_cnn_parallel_journal import evidence, journal, source_context


def test_read_mixed_completed_partial_source_without_mutation(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    instance.reserve(2)
    evidence(instance, 1, epoch=1)
    instance.record_progress(1)
    record, _ = evidence(instance, 2)
    instance.complete(2, record)
    instance.finish("failed")
    original = instance.path.read_bytes()
    result = inspect_parallel_source(instance.attempt, source_context())
    assert result["state"]["reserved_epochs"] == 4
    assert result["resume_authorized"] is False
    assert len(result["journal_sha256"]) == 64
    assert instance.path.read_bytes() == original


@pytest.mark.parametrize("field,value", [("reserved_epochs", 0), ("reserved_epochs", True),
    ("elapsed_seconds", -1), ("phase", "running"), ("phase", "evaluated"),
    ("run_id", "foreign"), ("max_workers", True), ("recovery_ready", True)])
def test_reject_changed_source_contract(tmp_path, field, value):
    instance = journal(tmp_path)
    instance.reserve(1)
    instance.finish("failed")
    state = instance.state
    state[field] = value
    instance.path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_parallel_source(instance.attempt, source_context())


def test_unrecorded_checkpoint_and_changed_bytes_rejected(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    _, checkpoint = evidence(instance, 1, epoch=1)
    instance.finish("failed")
    with pytest.raises(ValueError, match="unrecorded"):
        inspect_parallel_source(instance.attempt, source_context())
    checkpoint.write_bytes(b"changed")
    # Unrecorded state remains rejected; presence never silently starts fresh.
    with pytest.raises(ValueError, match="unrecorded"):
        inspect_parallel_source(instance.attempt, source_context())


def test_duplicate_json_keys_rejected(tmp_path):
    instance = journal(tmp_path)
    instance.finish("failed")
    raw = instance.path.read_text(encoding="utf-8")
    instance.path.write_text('{"run_id":"foreign",' + raw[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        inspect_parallel_source(instance.attempt, source_context())


def test_expected_environment_identity_must_match(tmp_path):
    instance = journal(tmp_path)
    instance.finish("failed")
    inspect_parallel_source(instance.attempt, source_context(),
        expected_identity={"contract": "synthetic-test-only"})
    with pytest.raises(ValueError, match="environment identity mismatch"):
        inspect_parallel_source(instance.attempt, source_context(), expected_identity={"contract": "changed"})
