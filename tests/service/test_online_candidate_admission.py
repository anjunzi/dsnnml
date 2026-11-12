"""Admission gates never turn old reports or audit metadata into permissions."""

from types import SimpleNamespace

import pytest

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_candidate_admission import (
    prepare_reviewed_candidate,
    recheck_reviewed_parent,
)


@pytest.mark.parametrize("key", [None, "", " ", " padded "])
def test_missing_fixed_idempotency_key_refuses_before_review(monkeypatch, key):
    from dsnnml.service import online_candidate_admission as module

    monkeypatch.setattr(module, "review_candidate", lambda *a: pytest.fail("missing key reviewed"))
    body = SimpleNamespace(review=SimpleNamespace(model_dump=lambda: {"candidate": {"idempotency_key": key}}))
    with pytest.raises(CandidateParentError) as error:
        prepare_reviewed_candidate(None, "parent", body)
    assert error.value.code == "ONLINE_CANDIDATE_IDEMPOTENCY_REQUIRED"


@pytest.mark.parametrize("status", ["awaiting_labels", "candidate_validation_failed", "insufficient_parent_history", "insufficient_numeric_evidence", "insufficient_drift_evidence"])
def test_incomplete_review_cannot_prepare_submission(monkeypatch, status):
    from dsnnml.service import online_candidate_admission as module

    monkeypatch.setattr(module, "review_candidate", lambda *a: {"status": status})
    body = SimpleNamespace(review=SimpleNamespace(model_dump=lambda: {"candidate": {"idempotency_key": "key"}}))
    with pytest.raises(CandidateParentError) as error:
        prepare_reviewed_candidate(None, "parent", body)
    assert error.value.code == "ONLINE_CANDIDATE_REVIEW_INCOMPLETE"


@pytest.mark.parametrize("fault", ["source_snapshot", "checkpoint", "model"])
def test_final_parent_guard_catches_changes_before_creation(monkeypatch, fault):
    from dsnnml.service import online_candidate_admission as module

    expected = {"checkpoint_sha256": "c" * 64, "model_sha256": "m" * 64, "order_snapshot_sha256": "o" * 64}
    current, hashes = dict(expected), {k: expected[k] for k in ("checkpoint_sha256", "model_sha256")}
    if fault == "source_snapshot":
        current["order_snapshot_sha256"] = "changed"
    else:
        hashes[fault + "_sha256"] = "changed"
    monkeypatch.setattr(module, "_snapshot", lambda *a: current)
    with pytest.raises(CandidateParentError) as error:
        recheck_reviewed_parent(None, "parent", expected, hashes)
    assert error.value.code == "ONLINE_PARENT_CHANGED"


def test_submission_does_not_accept_prefilled_audit_receipt(monkeypatch):
    from dsnnml.service import online_candidate_admission as module

    report = {"status": "review_required", "review_identity_sha256": "0" * 64,
              "observation": {"parent_binding": {}}}
    monkeypatch.setattr(module, "review_candidate", lambda *a: report)
    request = {"candidate": {"idempotency_key": "key", "artifact": {"metadata": {"online_review_receipt": {}}}}}
    body = SimpleNamespace(review=SimpleNamespace(model_dump=lambda: request), expected_review_sha256="0" * 64)
    with pytest.raises(CandidateParentError) as error:
        prepare_reviewed_candidate(None, "parent", body)
    assert error.value.code == "ONLINE_CANDIDATE_RECEIPT_RESERVED"


@pytest.mark.parametrize("role", ["inputs", "model", "observations", "labels", "candidate_data", "adaptation_data", "retention_data", "ewc_old_data"])
def test_all_reviewed_sources_are_rechecked_at_admission(tmp_path, role):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.online_candidate_admission import recheck_reviewed_data
    from dsnnml.service.online_cnn_mapping import _sources, verify_numeric_mapping
    from tests.service.test_candidate_assessment import artifact
    from tests.service.test_online_cnn_mapping import mapping_body

    body = mapping_body(tmp_path)
    retention = artifact(tmp_path / "retention.npz", 0, body["parameters"])
    body["candidate"]["assessment"]["retention_data"] = retention
    old = artifact(tmp_path / "ewc-old.npz", 0, body["parameters"])
    body["candidate"]["cnn_ewc"] = {"old_training_data": old, "lambda_ewc": 2., "sample_count": 1, "batch_size": 1}
    report = verify_numeric_mapping(body, workspace=tmp_path)
    recheck_reviewed_data(body, report)
    ref = old if role == "ewc_old_data" else retention if role == "retention_data" else _sources(body)[role]
    ArtifactRef.from_value(ref).local_path(verify_checksum=False).write_bytes(b"changed after review")
    with pytest.raises(CandidateParentError) as error:
        recheck_reviewed_data(body, report)
    assert error.value.code == "ONLINE_REVIEWED_DATA_CHANGED"
    assert str(tmp_path) not in error.value.message_zh
