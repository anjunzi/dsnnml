"""Actual owner death during a prepared training retry; no fabricated receipt."""
import json
import multiprocessing
import sys
from pathlib import Path

import pytest

from tests.service.test_linux_tpe_owner_exit import _await, _wait

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux child takeover")


def _paused_retry(context):
    from dsnnml.service.tpe_training_dispatch import _training_worker
    original = context.cancellation_token

    class Pause:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "cnn_train_batch":
                _wait(context)

    context.cancellation_token = Pause()
    return _training_worker(context)


def _child_owner(directory, run_id):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    root = Path(directory)
    dispatch._training_worker = _paused_retry
    execute_tpe_lifecycle(ProductionOrderRepository(root), root, run_id)


def _stopped(root):
    from dsnnml.service.pod_process_identity import observe_pod_process
    for path in (root / ".linux-tpe-stages").glob("*/recorded.json"):
        marker = json.loads(path.read_text())
        if marker["receipt_name"] == "tpe-retry-supervised-exit.json":
            captured = json.loads((path.parent / "binding.json").read_text())["guardian"]
            return observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "stopped"
    return False


def test_training_child_owner_loss_settles_and_closes_without_changing_ancestor(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure
    repo, source = _setup(tmp_path, timeout_seconds=300)
    state = {**repo.get_run(source.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(state)
    (source / "status.json").write_text(json.dumps(state), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
        assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    source_before, source_files = repo.get_run_with_order(source.name), _files(source)
    root = _queued_child(repo, tmp_path, source.name, "child-owner-loss")
    owner = multiprocessing.get_context("spawn").Process(target=_child_owner, args=(str(tmp_path), root.name))
    owner.start()
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        owner.kill()
        owner.join(5)
        _await(lambda: _stopped(root))
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        # Exercise the agreed restart seam against original, actually emitted
        # receipts. Never substitute a fabricated stopped observation.
        markers = list((root / ".linux-tpe-stages").glob("*/recorded.json"))
        for path in markers + [root / "tpe-retry-supervised-exit.json"]:
            original = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                path.write_bytes(original)
        for path in (markers[0], root / "tpe-retry-supervised-exit.json"):
            withheld = path.with_name("withheld-" + path.name)
            path.rename(withheld)
            try:
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                withheld.rename(path)
        from dsnnml.service import linux_tpe_reconcile as reconciliation
        for status in ("running", "unknown"):
            with monkeypatch.context() as patch:
                patch.setattr(reconciliation, "observe_pod_process", lambda *a, **k: {"status": status})
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == files
        from fastapi.testclient import TestClient

        from dsnnml.service.app import create_app
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "failed"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                                   json={"idempotency_key": "child-owner-loss-http"})
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
            assert len(app.state.manager._orders.list_runs()) == 2 and not app.state.manager._futures
        result = repo.get_run(root.name)
        assert result["status"] == "failed"
        bill = result["tpe_supervised_settlement"]
        assert bill["phase"] == "interrupted" and bill["reserved_epochs"] == 3
        assert bill["settlement_performed"] and not bill["recovery_authorized"]
        assert bill["charged_seconds"] > before["tpe_recovery_reservation"]["charged_seconds"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        after = _files(root)
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
        reconcile_unstarted(manager, result)
        assert repo.get_run(root.name) == result and _files(root) == after
        _check_closed_source_reuse(repo, root, bill, markers[0])
        assert repo.get_run(root.name) == result and _files(root) == after
        from dsnnml.service.tpe_completion import load_completed_tpe_run
        from dsnnml.service.tpe_retry_plan import plan_tpe_retry
        target = _queued_child(repo, tmp_path, root.name, "child-owner-loss-next")
        for path in markers + [root / "tpe-failure-completion/entry.json"]:
            original = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                with pytest.raises(ValueError):
                    plan_tpe_retry(repo, tmp_path, root.name, target.name)
            finally:
                path.write_bytes(original)
        plan = plan_tpe_retry(repo, tmp_path, root.name, target.name)
        assert plan["candidates"][0]["progress"]["completed_epoch"] == 1
        assert plan["candidates"][0]["additional_reserved_epochs"] == 1
        final = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert final["status"] == "succeeded" and final["attempt"] == 3
        assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == final
        last_bill = final["tpe_publication_settlement"]
        assert last_bill["reserved_epochs"] == 4
        assert last_bill["charged_seconds"] > bill["charged_seconds"]
        assert last_bill["charged_seconds"] + last_bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
        assert repo.get_run(root.name) == result and _files(root) == after
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _check_closed_source_reuse(repo, root, bill, marker):
    """Actual historical reader: no training, writes, or persisted proof cache."""
    import torch

    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.service import cnn_execution
    from dsnnml.service.tpe_delivery_audit import audit_scope
    from dsnnml.service.tpe_retry_supervision import inspect_closed_retry_source
    from scripts.profile_tpe_delivery_audit import measure

    def once(identity=bill["identity"], **kwargs):
        report = inspect_closed_retry_source(repo, root, root.name, identity, **kwargs)
        assert report["charged_seconds"] == bill["charged_seconds"]
        assert report["reserved_epochs"] == 3 and not report["recovery_authorized"]
        report["charged_seconds"] = -1  # Must not poison subsequent reads.

    @audit_scope
    def operation():
        once()
        once()
        with pytest.raises(ValueError):
            once(identity="0" * 64)

    counts, _ = measure(operation, cnn_execution, torch)
    assert counts["numerical_calls"] == counts["distinct_validations"] == 1

    @audit_scope
    def changed():
        once()
        original = marker.read_bytes()
        try:
            marker.write_bytes(original + b"\n")
            with pytest.raises(ValueError, match="evidence changed"):
                once()
        finally:
            marker.write_bytes(original)

    measure(changed, cnn_execution, torch)

    @audit_scope
    def canceled():
        token = CancellationToken()
        once(cancellation_token=token)
        token.request("cancel synthetic historical inspection")
        with pytest.raises(CancellationRequested):
            once(cancellation_token=token)

    measure(canceled, cnn_execution, torch)
    counts, _ = measure(once, cnn_execution, torch)
    assert counts["numerical_calls"] == counts["distinct_validations"] == 1
