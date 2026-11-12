"""Reader isolation tests: no fitting, optimizer, forward pass or GPU.

The snapshot validator is replaced explicitly: these tests verify integrity and
orchestration only, not numerical state validation or parent eligibility.
"""

import hashlib
import io
from unittest.mock import Mock

import pytest
import torch

from dsnnml.service import field_snapshot_reader as reader
from dsnnml.service.candidate_parent import CandidateParentError


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    stream = io.BytesIO()
    torch.save({"training_evidence": {"example": [1]}, "fit_report": {}, "history": [],
                "config": {}, "pod_config": {}, "rbf_config": {}, "rbf_shape_parameter": 1.}, stream)
    raw = stream.getvalue()
    path = tmp_path / "field.pt"
    path.write_bytes(raw)
    model = object()
    validator = Mock(return_value=model)
    monkeypatch.setattr(reader, "validate_field_snapshot", validator)
    return path, hashlib.sha256(raw).hexdigest(), model, validator


def read(artifact, **overrides):
    path, digest, _, _ = artifact
    options = dict(sha256=digest, node_id="surrogate", execution_fingerprint="b" * 64)
    options.update(overrides)
    return reader.read_field_snapshot(path, **options)


def test_pinned_read_returns_detached_evidence_without_writing(artifact):
    path, _, expected, validator = artifact
    before = path.read_bytes()
    model, evidence = read(artifact)
    assert model is expected
    validator.assert_called_once()
    evidence["example"].append(2)
    assert validator.call_args.args[0]["training_evidence"] == {"example": [1]}
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("options", [
    {"sha256": "A" * 64}, {"sha256": None}, {"node_id": " "},
    {"execution_fingerprint": "invalid"}, {"sha256": "0" * 64},
])
def test_invalid_identity_rejected_before_decode(artifact, monkeypatch, options):
    decoder = Mock(side_effect=AssertionError("must not decode"))
    monkeypatch.setattr(reader, "decode_snapshot_bytes", decoder)
    with pytest.raises(ValueError):
        read(artifact, **options)
    decoder.assert_not_called()
    artifact[3].assert_not_called()


def test_mutation_during_validation_is_rejected(artifact):
    path, _, model, validator = artifact

    def mutate(*args, **kwargs):
        path.write_bytes(b"changed")
        return model

    validator.side_effect = mutate
    with pytest.raises(ValueError, match="checksum"):
        read(artifact)


def test_validator_failure_propagates(artifact):
    artifact[3].side_effect = ValueError("invalid tensor state")
    with pytest.raises(ValueError, match="tensor state"):
        read(artifact)


def test_missing_or_oversize_file_rejected_before_decode(artifact, monkeypatch):
    decoder = Mock(side_effect=AssertionError("must not decode"))
    monkeypatch.setattr(reader, "decode_snapshot_bytes", decoder)
    monkeypatch.setattr(reader, "MAX_SNAPSHOT_BYTES", 1)
    with pytest.raises(CandidateParentError):
        read(artifact)
    artifact[0].unlink()
    with pytest.raises(CandidateParentError):
        read(artifact)
    decoder.assert_not_called()


def test_cancellation_does_not_decode_or_write(artifact, monkeypatch):
    decoder = Mock(side_effect=AssertionError("must not decode"))
    monkeypatch.setattr(reader, "decode_snapshot_bytes", decoder)
    before = artifact[0].read_bytes()

    def cancel():
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        read(artifact, check=cancel)
    decoder.assert_not_called()
    assert artifact[0].read_bytes() == before


def test_corrupt_archive_rejected_before_validation(artifact):
    artifact[0].write_bytes(b"not a snapshot archive")
    import zipfile

    with pytest.raises(zipfile.BadZipFile):
        read(artifact, sha256=hashlib.sha256(artifact[0].read_bytes()).hexdigest())
    artifact[3].assert_not_called()
