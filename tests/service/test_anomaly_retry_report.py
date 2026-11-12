"""Public read-only diagnostics; synthetic ledger records, no training."""

import os
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.app import create_app
from tests.service.test_anomaly_retry_reservation import evidence
from tests.service.test_anomaly_search_authority import prepared


@pytest.mark.parametrize("fault", ["supervisor", "receipt_write", "receipt_partial"])
def test_unknown_preview_exit_returns_conflict_without_releasing_owner(tmp_path, monkeypatch, fault):
    from dsnnml.service import anomaly_preview_receipt as receipt
    from dsnnml.service import anomaly_search_authority as authority
    from dsnnml.service import anomaly_search_isolated_preview as isolated
    if fault != "supervisor" and os.name != "nt":
        pytest.skip("real Windows owned exit before write failure")
    if fault == "supervisor":
        from dsnnml.service import anomaly_search_lifecycle as lifecycle
        # The injected supervisor raises before launching any process.
        monkeypatch.setattr(lifecycle, "require_runtime", lambda *a: None)
    _, records = prepared(tmp_path)
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        manager = app.state.manager
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        def observe(*args, **kwargs):
            return dict(records=[repo.get_run_with_order("root")],
                contexts={"root": SimpleNamespace(parameters={"hpo": {"timeout_seconds": 30}})},
                sources={"root": {"charged_elapsed_seconds": 5}}, recheck=lambda: None)
        monkeypatch.setattr(authority, "inspect_anomaly_stopped_sources", observe)
        calls = []
        original_supervisor = isolated.run_owned_preview
        def unknown(*args, **kwargs):
            calls.append(True)
            if fault == "supervisor":
                raise OSError("private local path " + str(tmp_path))
            return original_supervisor([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"], **kwargs)
        monkeypatch.setattr(isolated, "run_owned_preview", unknown)
        def write_failure(root, reservation, request, stopped):
            assert stopped["tree"]["active_processes"] == 0
            if fault == "receipt_partial":
                directory = root / "preview-exits" / reservation["root_run_id"]
                directory.mkdir(parents=True)
                (directory / (reservation["operation_id"] + ".json")).write_bytes(b'{"schema_version":')
            raise OSError("private evidence path " + str(tmp_path))
        if fault != "supervisor":
            monkeypatch.setattr(receipt, "persist_preview_exit", write_failure)
        def forbidden(*args, **kwargs):
            raise AssertionError("unknown preview must not dispatch training")
        monkeypatch.setattr(manager._pool, "submit", forbidden)
        response = client.post("/jobs/root/retry", json={"idempotency_key": "unknown-exit"})
        assert len(calls) == 1
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "HPO_RECOVERY_NOT_READY"
        assert str(tmp_path) not in response.text
        root = repo.get_run("root")
        assert root[FIELD]["active"] is not None
        assert root["transformer_search_preview_gate"]["state"] == "started"
        assert root.get(EXECUTION_FIELD) is None
        assert len(repo.list_runs()) == 1 and not manager._futures
        repeated = client.post("/jobs/root/retry", json={"idempotency_key": "unknown-exit"})
        assert repeated.status_code == 409
        assert repo.get_run("root") == root and len(calls) == 1
        manager._recover_orphans()
        assert repo.get_run("root") == root and not manager._futures


@pytest.mark.parametrize("state,code", [
    ("failed", "TRANSFORMER_SEARCH_SUBMISSION_RECHECK_REQUIRED"),
    ("canceled", "JOB_NOT_RETRYABLE"),
    ("reserved", "TRANSFORMER_SEARCH_EXECUTION_RESERVED"),
    ("preview", "TRANSFORMER_SEARCH_PREVIEW_RESERVED"),
    ("exhausted", "TRANSFORMER_SEARCH_BUDGET_EXHAUSTED"),
    ("invalid", "TRANSFORMER_SEARCH_BUDGET_INVALID"),
])
def test_http_retry_diagnostics_do_not_charge_or_enqueue(tmp_path, monkeypatch, state, code):
    _, records = prepared(tmp_path)
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        evidence(repo)
        root = repo.get_run("root")
        if state == "canceled":
            root["status"] = "canceled"
        elif state == "reserved":
            root[EXECUTION_FIELD] = {"run_id": "other"}
        elif state == "preview":
            root[FIELD]["active"] = {"operation_id": "pending"}
        elif state == "exhausted":
            root[FIELD]["charged_seconds"] = root[FIELD]["total_seconds"]
        elif state == "invalid":
            root[FIELD]["charged_seconds"] = True
        # Trusted fixture write, not ordinary status upsert (which preserves ledger).
        with repo._connect() as connection:
            repo._upsert_run(connection, root)
        before = repo.get_run_with_order("root")
        def forbidden(*args, **kwargs):
            raise AssertionError("read-only report must not enqueue")
        monkeypatch.setattr(manager._pool, "submit", forbidden)
        response = client.post("/jobs/root/retry/validate", json={"idempotency_key": "read-only"})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["eligible"] is False
        assert report["checkpoint_eligibility"] == "not_evaluated"
        assert code in [issue["code"] for issue in report["issues"]]
        assert all(issue["description_zh"] for issue in report["issues"])
        assert str(tmp_path) not in response.text
        assert repo.get_run_with_order("root") == before
        assert manager._futures == {}
        rejected = client.post("/jobs/root/retry", json={"idempotency_key": "reject-missing-evidence"})
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["error"]["code"] == "HPO_RECOVERY_NOT_READY"
        assert str(tmp_path) not in rejected.text
        assert repo.get_run_with_order("root") == before
        assert manager._futures == {}
