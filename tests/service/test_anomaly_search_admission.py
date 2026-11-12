"""Adapter failure/idempotency checks using real SQLite, injected preview."""

from dataclasses import replace

import pytest

from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import FIELD
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_anomaly_preview_budget import setup
from tests.service.test_anomaly_retry_reservation import child, evidence


def test_stale_authority_after_paid_preview_does_not_create_child(tmp_path, monkeypatch):
    repo = setup(tmp_path)
    proof = evidence(repo)
    observed = repo.get_run_with_order("root")
    def change():
        repo.upsert_run({**repo.get_run("root"), "error": "changed concurrently"})
    monkeypatch.setattr(admission, "budgeted_anomaly_preview", lambda *args: dict(records=[observed],
        recheck=change, budget=proof["budget"], preview={"progress_sha256": proof["source_progress_sha256"],
        "search_identity": {"sha256": proof["search_identity_sha256"]}}))
    with pytest.raises(OrderConflictError):
        admission.reserve_anomaly_retry(repo, tmp_path, "root", child())
    assert repo.get_run(child()["job_id"]) is None
    assert repo.get_run("root")[FIELD] == proof["budget"]


def test_idempotent_read_never_invokes_paid_preview(tmp_path, monkeypatch):
    repo = setup(tmp_path)
    proof = evidence(repo)
    run, _ = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    def forbidden(*args):
        raise AssertionError("idempotent read cannot preview or recharge")
    monkeypatch.setattr(admission, "budgeted_anomaly_preview", forbidden)
    assert admission.reserve_anomaly_retry(repo, tmp_path, "root", child())["run"] == run
    changed = {**child(), "retry_reason": "changed"}
    with pytest.raises(ValueError):
        admission.reserve_anomaly_retry(repo, tmp_path, "root", changed)


def test_execution_without_reserved_claim_rejects_before_core(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_search_authority as authority
    from dsnnml.service import anomaly_search_execution as execution
    from tests.service.test_anomaly_search_authority import prepared
    repo, _ = prepared(tmp_path)
    observed = authority.reconstruct_anomaly_search_contexts(repo, tmp_path, "child")
    monkeypatch.setattr(authority, "inspect_anomaly_stopped_sources", lambda *a, **k: observed)
    def forbidden(*args, **kwargs):
        raise AssertionError("unreserved retry cannot import or train")
    monkeypatch.setattr(execution, "execute_anomaly_search", forbidden)
    with pytest.raises(ValueError, match="reservation missing"):
        admission.execute_reserved_anomaly_recovery(repo, tmp_path, observed["contexts"]["child"])


def test_declared_retry_cannot_bypass_authority_callback(tmp_path):
    from dsnnml.service.anomaly_search_execution import execute_anomaly_search
    from tests.service.test_anomaly_search_execution import context
    active = context(tmp_path)
    active = replace(active, runtime=replace(active.runtime, metadata={"resume_source_run_id": "source"}))
    with pytest.raises(ValueError, match="independent CPU"):
        execute_anomaly_search(active, _recovery={"source_run_id": "source"})
    assert not (active.runtime.local_workspace() / "anomaly-search").exists()
