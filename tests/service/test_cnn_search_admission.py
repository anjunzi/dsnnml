"""HTTP file admission with real owned sources; no fit during validation."""

import os

import onnx  # noqa: F401 -- Windows native import order
import pytest

from tests.service.test_cnn_search_exit_authority import owned_failure  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "nt", reason="owned Windows Job source")


def test_preview_is_read_only_and_explicit_about_execution_gap(owned_failure, monkeypatch):  # noqa: F811
    client, manager, source = owned_failure
    root = manager._job_dir(source)
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    jobs = client.get("/jobs").json()
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not enqueue")
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    result = client.post(f"/jobs/{source}/retry/validate", json={})
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["eligible"] and report["checkpoint_eligibility"] == "not_fully_evaluated"
    assert "checkpoint_commit_window" in report["checked"]
    assert "checkpoint_numerical_state" in report["checked"]
    assert "actual_recovery" in report["pending_checks"]
    assert client.get("/jobs").json() == jobs
    assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["receipt", "request", "journal", "manifest", "payload", "order"])
def test_invalid_source_refused_before_registration_or_queue(owned_failure, monkeypatch, fault):  # noqa: F811
    client, manager, source = owned_failure
    root = manager._job_dir(source)
    attempt = next((root / "hpo").iterdir())
    paths = {"receipt": attempt / "supervised-exit.json", "request": attempt / "supervised-request.json",
             "journal": attempt / "search-state.json", "order": root / "order.json",
             "manifest": next(attempt.glob("trial-*/checkpoints/in_progress/*-resume.json")),
             "payload": next(attempt.glob("trial-*/checkpoints/in_progress/*.pt"))}
    path = paths[fault]
    original = path.read_bytes()
    jobs = client.get("/jobs").json()
    directories = set(manager.jobs_dir.iterdir())
    def forbidden(*args, **kwargs):
        pytest.fail("invalid recovery must not enqueue")
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    try:
        path.write_bytes(b"corrupt")
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        actual = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "invalid-" + fault})
        assert preview.status_code == 200, preview.text
        assert not preview.json()["eligible"]
        assert actual.status_code == 409, actual.text
        assert preview.json()["issues"][0]["code"] == actual.json()["error"]["code"] == "HPO_RECOVERY_NOT_READY"
        assert client.get("/jobs").json() == jobs
        assert set(manager.jobs_dir.iterdir()) == directories
    finally:
        path.write_bytes(original)
