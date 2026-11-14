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


def _claimed_unstarted_retry(context):
    from dsnnml.service.tpe_training_dispatch import _training_worker

    original = context.cancellation_token

    class PauseAfterClaim:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_retry_execution_authority":
                _wait(context)

    context.cancellation_token = PauseAfterClaim()
    return _training_worker(context)


def _uncommitted_retry(context):
    from dsnnml.service import tpe_retry_execution as execution
    from dsnnml.service.tpe_training_dispatch import _training_worker

    original = execution._publish

    def pause_after_terminal(path, value):
        original(path, value)
        if Path(path).name == "retry-terminal.json":
            _wait(context)  # Actual terminal persisted, before the SQLite transaction.

    execution._publish = pause_after_terminal
    return _training_worker(context)


def _completed_retry_without_training(context):
    from dsnnml.service.tpe_training_dispatch import _training_worker
    from tests.service.test_tpe_delivery_dispatch import _without_training

    return _without_training(_training_worker, context)


def _uncommitted_failed_retry(context, *, committed=False, returned=False):
    from dsnnml.service.tpe_training_dispatch import _training_worker

    original = context.cancellation_token

    class FailBeforeNextBatch:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "cnn_train_batch":
                raise OSError("owned failure before retry terminal commit")

    context.cancellation_token = FailBeforeNextBatch()
    try:
        return (_training_worker if committed else _uncommitted_retry)(context)
    except OSError:
        if not committed or returned:
            raise
        _wait(context)  # Real failed terminal and SQLite commit; owner not yet notified.


def _committed_failed_retry(context):
    return _uncommitted_failed_retry(context, committed=True)


def _returned_failed_retry(context):
    return _uncommitted_failed_retry(context, committed=True, returned=True)


def _committed_success_retry(context):
    from dsnnml.service.tpe_training_dispatch import _training_worker

    _training_worker(context)
    _wait(context)  # Real successful terminal and DB commit, before worker response.


def _child_owner(directory, run_id, mode):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    root = Path(directory)
    repo = ProductionOrderRepository(root)
    original_worker = dispatch._training_worker
    if mode == "selected":
        from dsnnml.service.tpe_order_contract import prepare_tpe_order

        context = prepare_tpe_order(repo.get_run_with_order(run_id)["order"], root / run_id, run_id)["context"]
        original_reserve = dispatch.reserve_tpe_delivery

        def pause_after_selection(*args, **kwargs):
            original_reserve(*args, **kwargs)
            _wait(context)  # Actual selection and budget committed, no export launched.

        dispatch.reserve_tpe_delivery = pause_after_selection
    if mode in {"returned-failed", "settled-failed", "preexport", "returned-success"}:
        from dsnnml.service.tpe_order_contract import prepare_tpe_order

        context = prepare_tpe_order(repo.get_run_with_order(run_id)["order"], root / run_id, run_id)["context"]
        original_settle = dispatch.settle_retry_supervision

        def pause_at_settlement(*args, **kwargs):
            if mode in {"settled-failed", "preexport"}:
                original_settle(*args, **kwargs)
            _wait(context)  # Original worker/guardian returned; only owner is paused.

        dispatch.settle_retry_supervision = pause_at_settlement
    dispatch._training_worker = {"interrupted": _paused_retry, "uncommitted": _uncommitted_retry,
                                 "uncommitted-failed": _uncommitted_failed_retry,
                                 "committed-failed": _committed_failed_retry,
                                 "returned-failed": _returned_failed_retry,
                                 "settled-failed": _returned_failed_retry,
                                 "preexport": original_worker,
                                 "selected": original_worker,
                                 "returned-success": original_worker,
                                 "committed-success": _committed_success_retry,
                                 "preclaim": _wait, "claimed-unstarted": _claimed_unstarted_retry}[mode]
    execute_tpe_lifecycle(repo, root, run_id)


def _stopped(root):
    from dsnnml.service.pod_process_identity import observe_pod_process
    for path in (root / ".linux-tpe-stages").glob("*/recorded.json"):
        marker = json.loads(path.read_text())
        if marker["receipt_name"] == "tpe-retry-supervised-exit.json":
            captured = json.loads((path.parent / "binding.json").read_text())["guardian"]
            return observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "stopped"
    return False


@pytest.mark.parametrize("mode", ["preexport", "returned-success", "committed-success", "selected"])
def test_completed_training_owner_exit_recovers_delivery_only(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_delivery_dispatch as delivery
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify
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
    root = _queued_child(repo, tmp_path, source.name, "preexport-owner-loss")
    owner = multiprocessing.get_context("spawn").Process(
        target=_child_owner, args=(str(tmp_path), root.name, mode))
    owner.start()
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        before, files = repo.get_run(root.name), _files(root)
        bill = before.get("tpe_supervised_settlement")
        assert (bill is not None) == (mode in {"preexport", "selected"})
        assert before["status"] == "running" and before["tpe_recovery_reservation"]["phase"] == "trials_completed"
        assert before["tpe_recovery_reservation"]["reserved_epochs"] == 3
        if mode == "selected":
            selection = before["tpe_delivery_reservation"]
            assert selection["phase"] == "reserved" and selection["verification_elapsed_seconds"] > 0
            assert selection["charged_seconds"] > bill["charged_seconds"]
        else:
            assert "tpe_delivery_reservation" not in before
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        reconcile_unstarted(manager, before)
        assert owner.is_alive() and repo.get_run(root.name) == before and _files(root) == files
        owner.kill()
        owner.join(5)
        _await(lambda: _stopped(root))
        files = _files(root)
        markers = list((root / ".linux-tpe-stages").glob("*/recorded.json"))
        receipt = root / "tpe-retry-supervised-exit.json"
        from dsnnml.service.linux_tpe_binding import _digest

        stage = root / ".linux-tpe-stages" / _digest(json.loads(receipt.read_text())["binding"])
        historical = markers + [receipt, stage / "stopped.json", root / "tpe/retry-terminal.json"]
        if mode != "committed-success":
            historical.append(stage / "response.json")
        else:
            stopped = json.loads((stage / "stopped.json").read_text())
            assert stopped["reason"] == "owner_lost" and stopped["tree"]["exitcode"] != 0
            assert stopped["response_sha256"] is None and not (stage / "response.json").exists()
        for path in historical:
            original = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                path.write_bytes(original)
        response_path = stage / "response.json"
        if mode != "committed-success":
            withheld = response_path.with_name("withheld-response.json")
            response_path.rename(withheld)
            try:
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                withheld.rename(response_path)
        else:
            try:
                response_path.write_text("{}", encoding="utf-8")
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                response_path.unlink()  # Remove only this synthetic, untrusted response.
        export_start = root / "tpe-export-supervision-start.json"
        try:
            export_start.write_text("{}", encoding="utf-8")
            faulty_files = _files(root)
            reconcile_unstarted(manager, before)
            assert repo.get_run(root.name) == before and _files(root) == faulty_files
        finally:
            export_start.unlink()  # Only this test-owned conflicting start marker.
        from dsnnml.service.tpe_cancellation import request_tpe_cancellation

        request_tpe_cancellation(repo, tmp_path, root.name, reason="owned cancellation refusal probe")
        try:
            faulty_files = _files(root)
            reconcile_unstarted(manager, before)
            assert repo.get_run(root.name) == before and _files(root) == faulty_files
        finally:
            (root / "cancel-request.json").unlink()  # Restore this synthetic fault, never real cancellation.
        assert _files(root) == files
        if mode == "selected":
            import copy

            for field in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
                damaged = copy.deepcopy(before)
                damaged["tpe_delivery_reservation"][field] += 1
                try:
                    with repo._connect() as connection:
                        repo._upsert_run(connection, damaged)
                    faulty_files = _files(root)
                    reconcile_unstarted(manager, damaged)
                    assert repo.get_run(root.name) == damaged and _files(root) == faulty_files
                finally:
                    with repo._connect() as connection:
                        repo._upsert_run(connection, before)
        checked = []
        original_assert = repo._assert_authority

        def export_during_commit(connection, observations):
            original_assert(connection, observations)
            checked.append(True)
            export_start.write_text("{}", encoding="utf-8")

        try:
            with monkeypatch.context() as patch:
                patch.setattr(repo, "_assert_authority", export_during_commit)
                reconcile_unstarted(manager, before)
            assert checked and repo.get_run(root.name) == before and export_start.exists()
        finally:
            if checked:
                export_start.unlink()
        # The rejected transaction may retain its immutable intent for exact replay.
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "failed"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                                   json={"idempotency_key": "preexport-owner-loss-http"})
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
            assert len(app.state.manager._orders.list_runs()) == 2 and not app.state.manager._futures
        closed = repo.get_run(root.name)
        if bill is not None:
            assert closed["tpe_supervised_settlement"] == bill  # Never charge an existing bill twice.
        bill = closed["tpe_supervised_settlement"]
        assert bill["phase"] == ("committed_interrupted" if mode == "committed-success" else "trials_completed")
        assert bill["terminal_phase"] == "trials_completed" and bill["settlement_performed"]
        if mode == "committed-success":
            assert bill["exitcode"] != 0 and not response_path.exists()
        assert bill["reserved_epochs"] == 3 and not bill["recovery_authorized"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        after = _files(root)
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        reconcile_unstarted(manager, closed)
        assert repo.get_run(root.name) == closed and _files(root) == after
        if mode == "committed-success":
            assert not response_path.exists()  # No successful response manufactured by takeover.
        target = _queued_child(repo, tmp_path, root.name, "preexport-delivery-next")
        from dsnnml.service.node_worker import NodeWorkerError
        from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
        from dsnnml.service.tpe_retry_plan import plan_tpe_retry

        with pytest.raises(ValueError, match="delivery-only"):
            plan_tpe_retry(repo, tmp_path, root.name, target.name)
        if mode == "selected":
            from dsnnml.service.node_runner import NodeExecutionRequest
            from dsnnml.service.tpe_delivery_preparation_supervision import (
                TPEDeliveryPreparationStopRecorder,
            )
            from dsnnml.service.tpe_order_contract import prepare_tpe_order

            order = repo.get_run_with_order(target.name)["order"]
            context = prepare_tpe_order(order, target, target.name)["context"]
            request = NodeExecutionRequest(f"{target.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
            untouched = repo.get_run(target.name), _files(target)
            baseline_owner = TPEDeliveryPreparationStopRecorder(repo, request, order, stage="verification")
            assert not baseline_owner.armed and not baseline_owner.recorded
            for name in ("entry.json", "run.json"):
                path = root / "tpe-preexport-failure-completion" / name
                original = path.read_bytes()
                try:
                    path.write_text("{}", encoding="utf-8")
                    with pytest.raises((ValueError, KeyError)):
                        TPEDeliveryPreparationStopRecorder(repo, request, order, stage="verification")
                    assert (repo.get_run(target.name), _files(target)) == untouched
                finally:
                    path.write_bytes(original)
        for path in historical + [root / "tpe-preexport-failure-completion/entry.json"]:
            original = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                with pytest.raises((ValueError, NodeWorkerError)):
                    inspect_delivery_recovery(repo, tmp_path, root.name, target.name)
            finally:
                path.write_bytes(original)
        evidence = inspect_delivery_recovery(repo, tmp_path, root.name, target.name)
        assert evidence["bill_kind"] == "preexport" and not evidence["training_performed"]
        effective = closed["tpe_delivery_reservation"] if mode == "selected" else bill
        assert evidence["reserved_epochs"] == 3 and evidence["charged_seconds"] == effective["charged_seconds"]
        with monkeypatch.context() as patch:
            for name, worker in (("verification", _verify), ("preparation", _prepare),
                                 ("export", _export), ("publication", _publish)):
                patch.setattr(delivery, "_" + name + "_worker", worker)
            final = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert final["status"] == "succeeded" and final["attempt"] == 3
        assert "tpe_recovery_reservation" not in final and "tpe_delivery_recovery" in final
        assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == final
        last_bill = final["tpe_publication_settlement"]
        assert last_bill["reserved_epochs"] == 3 and last_bill["charged_seconds"] > effective["charged_seconds"]
        assert last_bill["charged_seconds"] + last_bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
        assert repo.get_run(root.name) == closed and _files(root) == after
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("mode", ["interrupted", "uncommitted", "uncommitted-failed",
                                  "preclaim", "claimed-unstarted", "committed-failed",
                                  "returned-failed", "settled-failed"])
def test_training_child_owner_loss_settles_and_closes_without_changing_ancestor(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace

    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure
    uncommitted = mode.startswith("uncommitted")
    committed_failure = mode in {"committed-failed", "returned-failed", "settled-failed"}
    with_terminal = uncommitted or committed_failure
    before_start = mode in {"preclaim", "claimed-unstarted"}
    repo, source = _setup(tmp_path, timeout_seconds=300)
    state = {**repo.get_run(source.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(state)
    (source / "status.json").write_text(json.dumps(state), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
        assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    source_before, source_files = repo.get_run_with_order(source.name), _files(source)
    root = _queued_child(repo, tmp_path, source.name, "child-owner-loss")
    owner = multiprocessing.get_context("spawn").Process(target=_child_owner, args=(str(tmp_path), root.name, mode))
    owner.start()
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        if with_terminal or before_start:
            live, live_files = repo.get_run(root.name), _files(root)
            reconcile_unstarted(SimpleNamespace(jobs_dir=tmp_path, _orders=repo), live)
            assert owner.is_alive() and repo.get_run(root.name) == live and _files(root) == live_files
        owner.kill()
        owner.join(5)
        _await(lambda: _stopped(root))
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        if before_start:
            assert before["tpe_recovery_reservation"]["phase"] == ("prepared" if mode == "preclaim" else "executing")
            assert not (root / "tpe/retry-start.json").exists()
            assert not (root / "tpe/retry-terminal.json").exists()
        if with_terminal:
            assert before["tpe_recovery_reservation"]["phase"] == ("executing" if uncommitted else "failed")
            terminal_path = root / "tpe/retry-terminal.json"
            terminal = json.loads(terminal_path.read_text())
            assert terminal["phase"] == ("trials_completed" if mode == "uncommitted" else "failed")
        if mode in {"returned-failed", "settled-failed"}:
            assert ("tpe_supervised_settlement" in before) == (mode == "settled-failed")
            training_receipt = root / "tpe-retry-supervised-exit.json"
            from dsnnml.service.linux_tpe_binding import _digest

            stage = root / ".linux-tpe-stages" / _digest(json.loads(training_receipt.read_text())["binding"])
            assert json.loads((stage / "stopped.json").read_text())["reason"] == "completed"
            assert json.loads((stage / "response.json").read_text())["status"] == "failed"
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        if mode in {"returned-failed", "settled-failed"}:
            response_path = stage / "response.json"
            original_response = response_path.read_bytes()
            try:
                response_path.write_text("{}", encoding="utf-8")
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                response_path.write_bytes(original_response)
            withheld = response_path.with_name("withheld-response.json")
            response_path.rename(withheld)
            try:
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                withheld.rename(response_path)
        if before_start:
            checkpoint = next((root / "tpe/trial-001").rglob("*.pt"))
            original_checkpoint = checkpoint.read_bytes()
            try:
                checkpoint.write_bytes(b"synthetic corrupted unstarted import")
                faulty_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == faulty_files
            finally:
                checkpoint.write_bytes(original_checkpoint)
            for name in ("retry-start.json", "retry-terminal.json"):
                path = root / "tpe" / name
                assert not path.exists()
                try:
                    path.write_text("{}", encoding="utf-8")
                    faulty_files = _files(root)
                    reconcile_unstarted(manager, before)
                    assert repo.get_run(root.name) == before and _files(root) == faulty_files
                finally:
                    path.unlink()  # Only this owned synthetic conflicting marker.
            start_path = root / "tpe/retry-start.json"
            checked = []
            original_assert = repo._assert_authority

            def start_during_transaction(connection, observations):
                original_assert(connection, observations)
                checked.append(True)
                start_path.write_text("{}", encoding="utf-8")

            try:
                with monkeypatch.context() as patch:
                    patch.setattr(repo, "_assert_authority", start_during_transaction)
                    reconcile_unstarted(manager, before)
                assert checked and repo.get_run(root.name) == before
                assert start_path.read_text() == "{}"
            finally:
                if checked:
                    start_path.unlink()  # Only the synthetic transaction fault.
            assert _files(root) == files
        if with_terminal:
            original_terminal = terminal_path.read_bytes()
            if committed_failure:
                withheld = terminal_path.with_name("withheld-" + terminal_path.name)
                terminal_path.rename(withheld)
                try:
                    faulty_files = _files(root)
                    reconcile_unstarted(manager, before)
                    assert repo.get_run(root.name) == before and _files(root) == faulty_files
                finally:
                    withheld.rename(terminal_path)
            for changed in ({"phase": "canceled"}, {"error_type": "CancellationRequested"},
                            {"charged_seconds": 0}, {"journal_sha256": "0" * 64},
                            {"reserved_epochs": 2}, {"source_run_id": "wrong-source"},
                            {"identity": "0" * 64}, {"unknown": True}):
                try:
                    terminal_path.write_text(json.dumps({**terminal, **changed}), encoding="utf-8")
                    faulty_files = _files(root)
                    reconcile_unstarted(manager, before)
                    assert repo.get_run(root.name) == before and _files(root) == faulty_files
                finally:
                    terminal_path.write_bytes(original_terminal)
            checked = []
            original_assert = repo._assert_authority

            def change_terminal_during_transaction(connection, observations):
                original_assert(connection, observations)
                checked.append(True)
                terminal_path.write_bytes(original_terminal + b"\n")

            try:
                with monkeypatch.context() as patch:
                    patch.setattr(repo, "_assert_authority", change_terminal_during_transaction)
                    reconcile_unstarted(manager, before)
                assert checked and repo.get_run(root.name) == before
                assert terminal_path.read_bytes() == original_terminal + b"\n"
            finally:
                terminal_path.write_bytes(original_terminal)
            assert _files(root) == files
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
        if mode == "settled-failed":
            assert bill == before["tpe_supervised_settlement"]  # No second billing on takeover.
        assert bill["phase"] == ({"preclaim": "preclaim_stopped", "claimed-unstarted": "claimed_unstarted",
                                  "committed-failed": "failed", "returned-failed": "failed", "settled-failed": "failed"}
                                  .get(mode, "commit_uncertain" if uncommitted else "interrupted"))
        assert bill["reserved_epochs"] == 3
        assert bill["settlement_performed"] and not bill["recovery_authorized"]
        assert bill["charged_seconds"] > before["tpe_recovery_reservation"]["charged_seconds"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        after = _files(root)
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
        reconcile_unstarted(manager, result)
        assert repo.get_run(root.name) == result and _files(root) == after
        if not before_start:
            _check_closed_source_reuse(repo, root, bill, markers[0])
        assert repo.get_run(root.name) == result and _files(root) == after
        from dsnnml.service.tpe_completion import load_completed_tpe_run
        from dsnnml.service.tpe_retry_plan import plan_tpe_retry
        target = _queued_child(repo, tmp_path, root.name, "child-owner-loss-next")
        historical = markers + [root / "tpe-failure-completion/entry.json"]
        if with_terminal:
            historical.append(root / "tpe/retry-terminal.json")
        if mode in {"returned-failed", "settled-failed"}:
            historical.append(response_path)
        for path in historical:
            original = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                from dsnnml.service.node_worker import NodeWorkerError

                expected = NodeWorkerError if path.name == "response.json" else ValueError
                with pytest.raises(expected):
                    plan_tpe_retry(repo, tmp_path, root.name, target.name)
            finally:
                path.write_bytes(original)
        plan = plan_tpe_retry(repo, tmp_path, root.name, target.name)
        assert plan["candidates"][0]["progress"]["completed_epoch"] == (2 if mode == "uncommitted" else 1)
        assert plan["candidates"][0]["additional_reserved_epochs"] == (0 if mode == "uncommitted" else 1)
        with monkeypatch.context() as patch:
            if mode == "uncommitted":
                from dsnnml.service import tpe_training_dispatch as training

                patch.setattr(training, "_training_worker", _completed_retry_without_training)
            final = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert final["status"] == "succeeded" and final["attempt"] == 3
        assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == final
        last_bill = final["tpe_publication_settlement"]
        assert last_bill["reserved_epochs"] == (3 if mode == "uncommitted" else 4)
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
