"""Real private single-target lifecycle; public Linux admission stays closed."""
import json
import sys

import pytest

from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.tpe_completion import load_completed_tpe_run
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _fail_export, _fail_publication, _setup

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owned lifecycle")


def _selection_returned_failure(context):
    from dsnnml.service.tpe_selection_supervision import _selection_worker
    from tests.service.test_tpe_delivery_dispatch import _without_training

    original = context.cancellation_token

    class FailedRead:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_delivery_verification_budget":
                raise OSError("owned selection input read failure")

    context.cancellation_token = FailedRead()
    return _without_training(_selection_worker, context)


def _selection_unresponsive(context):
    import time

    from dsnnml.service.tpe_selection_supervision import _selection_worker
    from tests.service.test_tpe_delivery_dispatch import _without_training

    original = context.cancellation_token

    class UnresponsiveRead:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_delivery_verification_budget":
                (context.runtime.local_workspace() / "selection-ready").write_text("ready")
                while True:
                    time.sleep(.05)

    context.cancellation_token = UnresponsiveRead()
    return _without_training(_selection_worker, context)


def _selection_wait_for_original_deadline(context):
    import hashlib

    root = context.runtime.local_workspace()
    snapshot = {name: hashlib.sha256(raw).hexdigest() for name, raw in _files(root / "tpe").items()}
    (root / "training-before-selection-deadline.json").write_text(json.dumps(snapshot), encoding="utf-8")
    return _selection_unresponsive(context)


@pytest.mark.parametrize("kind", ["root", "child"])
def test_default_selection_actual_deadline_closes_without_new_budget(tmp_path, monkeypatch, kind):
    import hashlib

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_delivery_recovery import (
        inspect_delivery_recovery,
        reserve_delivery_recovery,
    )

    repo, root = _setup(tmp_path)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        from tests.service.test_tpe_supervision import _partial_tpe_failure

        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "selection-deadline-child")
    monkeypatch.setattr(selection, "_selection_worker", _selection_wait_for_original_deadline)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "failed" and final == repo.get_run(root.name)
    bill = final["tpe_selection_settlement"]
    assert bill["phase"] == "interrupted" and bill["settlement_performed"]
    assert bill["time_budget_exhausted"] and bill["timed_out"]
    assert bill["remaining_seconds"] == 0 and bill["charged_seconds"] >= 120
    assert bill["reserved_epochs"] == (2 if kind == "root" else 3) and not bill["recovery_authorized"]
    receipt = json.loads((root / "tpe-selection-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    stopped = json.loads((stage / "stopped.json").read_text())
    assert stopped["reason"] == "deadline" and stopped["tree"]["active_processes"] == 0
    assert stopped["tree"]["exitcode"] != 0 and stopped["response_sha256"] is None
    assert not (root / "cancel-request.json").exists() and not (stage / "response.json").exists()
    snapshot = json.loads((root / "training-before-selection-deadline.json").read_text())
    assert {name: hashlib.sha256(raw).hexdigest() for name, raw in _files(root / "tpe").items()} == snapshot
    proof = selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
    assert proof["phase"] == "failed" and proof["remaining_seconds"] == 0
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "failed"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "selection-exhausted"})
        assert response.status_code == 503  # Public Linux admission is still closed.
    target = _queued_child(repo, tmp_path, root.name, "selection-no-budget")
    before, files = repo.get_run_with_order(target.name), _files(target)
    for operation, reason in ((inspect_delivery_recovery, "no remaining time"),
                              (reserve_delivery_recovery, "remaining budget")):
        with pytest.raises(ValueError, match=reason):
            operation(repo, tmp_path, root.name, target.name)
        assert repo.get_run_with_order(target.name) == before and _files(target) == files
    assert repo.get_run(root.name) == final and _files(root) == original
    stop_path, marker_path = stage / "stopped.json", stage / "recorded.json"
    originals = {path: path.read_bytes() for path in (stop_path, marker_path)}
    for fault in ("missing_stop", "missing_marker", "late_response", "late_cancel"):
        extra = None
        try:
            if fault == "missing_stop":
                stop_path.unlink()
            elif fault == "missing_marker":
                marker_path.unlink()
            else:
                extra = stage / "response.json" if fault == "late_response" else root / "cancel-request.json"
                extra.write_text("{}", encoding="utf-8")
            damaged = _files(root)
            with pytest.raises((ValueError, OSError, NodeWorkerError)):
                selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == damaged
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
            if extra is not None:
                extra.unlink()
    assert selection.inspect_closed_selection_failure(repo, tmp_path, root.name) == proof
    assert selection.close_selection_failure(repo, tmp_path, root.name, error=final["error"]) == (final, True)
    assert repo.get_run(root.name) == final and _files(root) == original
    if ancestor is not None:
        path, record, files = ancestor
        assert repo.get_run_with_order(path.name) == record and _files(path) == files


def _selection_cooperative_cancel(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cancellation import DurableTPECancellation, request_tpe_cancellation
    from dsnnml.service.tpe_selection_supervision import _selection_worker
    from tests.service.test_tpe_delivery_dispatch import _without_training

    root = context.runtime.local_workspace()
    repo = ProductionOrderRepository(root.parent)
    original = context.cancellation_token
    durable = DurableTPECancellation(repo, root.parent, root.name)

    class CooperativeRead:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_delivery_verification_budget":
                request_tpe_cancellation(repo, root.parent, root.name, reason="cancel owned selection")
            durable.raise_if_requested(point)

    context.cancellation_token = CooperativeRead()
    return _without_training(_selection_worker, context)


@pytest.mark.parametrize("kind", ["root", "child"])
def test_owned_selection_cooperative_cancellation_preserves_response_and_closes(tmp_path, monkeypatch, kind):
    import hashlib

    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.app import create_app
    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder

    budget = 120 if kind == "root" else 300
    repo, root = _setup(tmp_path, timeout_seconds=budget)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        from dsnnml.service.tpe_training_dispatch import execute_training_retry
        from tests.service.test_tpe_supervision import _partial_tpe_failure

        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "cooperative-selection-child")
        execute_training_retry(repo, tmp_path, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    request = selection._request_for(root, order)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker, TPERegisteredRootStopRecorder(repo, request, order), budget, None)
    monkeypatch.setattr(selection, "_selection_worker", _selection_cooperative_cancel)
    # The original owner consumes the actual cooperative response. No parent
    # cancellation polling is injected; forced termination has separate tests.
    with pytest.raises(CancellationRequested, match="cancel owned selection"):
        selection.execute_owned_selection(repo, request, order)
    bill = repo.get_run(root.name)["tpe_selection_settlement"]
    assert bill["phase"] == "canceled" and bill["settlement_performed"]
    assert bill["reserved_epochs"] == (2 if kind == "root" else 3)
    assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(budget)
    receipt = json.loads((root / "tpe-selection-exit.json").read_text())
    assert receipt["cancellation_request"] == json.loads((root / "cancel-request.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    stopped = json.loads((stage / "stopped.json").read_text())
    response = json.loads((stage / "response.json").read_text())
    assert stopped["reason"] == "completed" and stopped["tree"]["exitcode"] == 0
    assert response["status"] == "canceled" and response["reason"] == "cancel owned selection"
    assert response["safe_point"] == "tpe_delivery_verification_budget"
    assert bill["response_sha256"] == stopped["response_sha256"]
    assert bill["supervised_elapsed_seconds"] == receipt["stopped"]["elapsed_seconds"] > 0
    receipt_path, marker_path = root / "tpe-selection-exit.json", stage / "recorded.json"
    stop_path, response_path = stage / "stopped.json", stage / "response.json"
    originals = {path: path.read_bytes() for path in (receipt_path, marker_path, stop_path, response_path)}
    before, files = repo.get_run_with_order(root.name), _files(root)
    for field, value in (("reason", "different cancellation"), ("request_id", "different-request"),
                         ("status", "failed"), ("safe_point", ""), ("safe_point", []), ("safe_point", "x" * 201)):
        try:
            response_path.write_bytes(_bytes({**response, field: value}))
            changed_stop = {**stopped, "response_sha256": hashlib.sha256(response_path.read_bytes()).hexdigest()}
            stop_path.write_bytes(_bytes(changed_stop))
            changed_receipt = json.loads(originals[receipt_path])
            changed_receipt["stopped"]["linux"]["stopped_sha256"] = hashlib.sha256(encoded(changed_stop)).hexdigest()
            receipt_path.write_bytes(_bytes(changed_receipt))
            marker = json.loads(originals[marker_path])
            marker["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            marker_path.write_bytes(_bytes(marker))
            damaged = _files(root)
            with pytest.raises(ValueError, match="canceled response differs"):
                selection.inspect_selection_failure(repo, tmp_path, root.name)
            assert repo.get_run_with_order(root.name) == before and _files(root) == damaged
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
    assert _files(root) == files
    final, reused = selection.close_selection_failure(repo, tmp_path, root.name, error="cancel owned selection")
    assert not reused and final["status"] == "canceled"
    assert final["tpe_delivery_reservation"]["phase"] == "verifying"
    assert not any(key in final for key in ("tpe_export_settlement", "tpe_publication", "tpe_completion"))
    assert selection.inspect_closed_selection_failure(repo, tmp_path, root.name)["phase"] == "canceled"
    assert selection.close_selection_failure(repo, tmp_path, root.name, error="cancel owned selection") == (final, True)
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "cooperative-selection"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == original
    if ancestor is not None:
        source_root, record, source_files = ancestor
        assert repo.get_run_with_order(source_root.name) == record and _files(source_root) == source_files


@pytest.mark.parametrize("kind", ["root", "child"])
def test_default_selection_forced_cancellation_closes_without_retry(tmp_path, monkeypatch, kind):
    import hashlib

    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationToken
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.order_repository import OrderConflictError
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation

    budget = 120 if kind == "root" else 300
    repo, root = _setup(tmp_path, timeout_seconds=budget)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        from tests.service.test_tpe_supervision import _partial_tpe_failure

        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "selection-cancel-child")
    requests = []

    class CancelAtSelection(CancellationToken):
        @property
        def is_requested(self):
            if not requests and (root / "selection-ready").exists():
                requests.append(request_tpe_cancellation(repo, tmp_path, root.name,
                                                        reason="stop unresponsive selection"))
                self.request(requests[0]["request"]["reason"])
            return super().is_requested

    monkeypatch.setattr(selection, "_selection_worker", _selection_unresponsive)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=CancelAtSelection())
    assert final["status"] == "canceled" and final == repo.get_run(root.name)
    assert len(requests) == 1
    bill = final["tpe_selection_settlement"]
    assert bill["phase"] == "canceled" and bill["settlement_performed"]
    assert bill["reserved_epochs"] == (2 if kind == "root" else 3) and not bill["recovery_authorized"]
    assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(budget)
    receipt = json.loads((root / "tpe-selection-exit.json").read_text())
    assert receipt["cancellation_request"] == requests[0]["request"]
    assert bill["supervised_elapsed_seconds"] == receipt["stopped"]["elapsed_seconds"] > 0
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    stopped = json.loads((stage / "stopped.json").read_text())
    assert stopped["reason"] == "owner_cancel" and stopped["tree"]["exitcode"] != 0
    assert stopped["response_sha256"] is None and not (stage / "response.json").exists()
    assert final["tpe_delivery_reservation"]["phase"] == "verifying"
    assert not any(key in final for key in ("tpe_export_settlement", "tpe_publication", "tpe_completion"))
    proof = selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
    assert proof["phase"] == "canceled" and proof["charged_seconds"] == bill["charged_seconds"]
    original = _files(root)
    source = repo.get_run_with_order(root.name)
    proposal = child(source, "cannot-retry-canceled-selection")
    with pytest.raises((ValueError, OrderConflictError)):
        repo.reserve_retry(source=source, initial_run=proposal)
    assert repo.get_run(proposal["job_id"]) is None
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "selection-canceled"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == original
    receipt_path, marker_path = root / "tpe-selection-exit.json", stage / "recorded.json"
    cancel_path, stop_path = root / "cancel-request.json", stage / "stopped.json"
    originals = {path: path.read_bytes() for path in (receipt_path, marker_path, cancel_path, stop_path)}
    for fault in ("missing_request", "changed_reason", "missing_sealed_request", "wrong_binding", "missing_stop"):
        try:
            if fault == "missing_request":
                cancel_path.unlink()
            elif fault == "changed_reason":
                changed_request = json.loads(originals[cancel_path])
                changed_request["reason"] = "different later reason"
                cancel_path.write_text(json.dumps(changed_request), encoding="utf-8")
            elif fault == "missing_stop":
                stop_path.unlink()
            else:
                changed_receipt = json.loads(originals[receipt_path])
                if fault == "missing_sealed_request":
                    changed_receipt.pop("cancellation_request")
                else:
                    changed_receipt["cancellation_request"]["binding"]["run"]["job_id"] = "different-run"
                receipt_path.write_text(json.dumps(changed_receipt), encoding="utf-8")
                marker = json.loads(originals[marker_path])
                marker["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                marker_path.write_text(json.dumps(marker), encoding="utf-8")
            changed = _files(root)
            with pytest.raises((ValueError, OSError, NodeWorkerError)):
                selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == changed
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
    assert _files(root) == original
    assert selection.inspect_closed_selection_failure(repo, tmp_path, root.name) == proof
    replay, reused = selection.close_selection_failure(repo, tmp_path, root.name, error=final["error"])
    assert reused and replay == final and _files(root) == original
    if ancestor is not None:
        source_root, record, files = ancestor
        assert repo.get_run_with_order(source_root.name) == record and _files(source_root) == files


@pytest.mark.parametrize("damage", [False, True])
def test_default_cooperative_cancel_after_guardian_exit_requires_original_proof(tmp_path, monkeypatch, damage):
    import time

    from dsnnml.domain.cancellation import CancellationToken
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved

    repo, root = _setup(tmp_path)

    class ObserveAfterExit(CancellationToken):
        observed = False
        original_marker = None
        marker = None

        @property
        def is_requested(self):
            requested = super().is_requested
            if requested and not self.observed:
                # Inject a bounded owner scheduling delay, not a fabricated
                # exit. The independent guardian keeps its original deadline.
                binding = json.loads((root / "tpe-selection-start.json").read_text())
                stage = root / ".linux-tpe-stages" / _digest(binding)
                self.marker = stage / "recorded.json"
                guardian = json.loads((stage / "binding.json").read_text())["guardian"]
                deadline = time.monotonic() + 5
                while not self.marker.exists() or observe_pod_process(
                        guardian["identity"], expected_sha256=guardian["sha256"])["status"] != "stopped":
                    if time.monotonic() >= deadline:
                        raise AssertionError("original cooperative guardian did not stop")
                    time.sleep(.01)
                self.observed = True
                if damage:
                    self.original_marker = self.marker.read_bytes()
                    self.marker.write_bytes(b"{}")
            return requested

    token = ObserveAfterExit()
    monkeypatch.setattr(selection, "_selection_worker", _selection_cooperative_cancel)
    if damage:
        try:
            with pytest.raises(TPELifecycleUnresolved):
                execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
            assert token.observed and token.marker.read_bytes() == b"{}"
            final = repo.get_run(root.name)
            assert final["status"] == "running" and "tpe_selection_settlement" not in final
            assert not (root / "tpe-selection-failure-completion").exists()
        finally:
            if token.original_marker is not None:
                token.marker.write_bytes(token.original_marker)
    else:
        final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        assert token.observed and final["status"] == "canceled"
        bill = final["tpe_selection_settlement"]
        assert bill["phase"] == "canceled" and bill["response_sha256"]
        assert bill["reserved_epochs"] == 2
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(120)
        proof = selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
        assert proof["phase"] == "canceled" and not proof["recovery_authorized"]


def _selection_canceled_response_with_live_thread(context):
    import threading

    # A genuine canceled transport response is written by the original worker,
    # but process shutdown must still wait for this unresponsive owned thread.
    threading.Thread(target=threading.Event().wait, daemon=False).start()
    return _selection_cooperative_cancel(context)


@pytest.mark.parametrize("kind,fault", [("root", None), ("child", None), ("root", "truncated"), ("root", "failed")])
def test_default_selection_owner_cancel_after_response_uses_original_stop(tmp_path, monkeypatch, kind, fault):
    import hashlib
    import time

    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationToken
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.app import create_app
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved

    budget = 120 if kind == "root" else 300
    repo, root = _setup(tmp_path, timeout_seconds=budget)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        from tests.service.test_tpe_supervision import _partial_tpe_failure

        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "response-before-stop-child")

    class CancelAfterResponse(CancellationToken):
        observed = None
        training_files = None

        @property
        def is_requested(self):
            requested = super().is_requested
            if requested and self.observed is None:
                binding = json.loads((root / "tpe-selection-start.json").read_text())
                self.stage = root / ".linux-tpe-stages" / _digest(binding)
                response_path = self.stage / "response.json"
                deadline = time.monotonic() + 5
                while not response_path.exists():
                    if time.monotonic() >= deadline:
                        raise AssertionError("original cancellation response did not arrive")
                    time.sleep(.01)
                self.observed = response_path.read_bytes()
                assert json.loads(self.observed)["status"] == "canceled"
                self.training_files = _files(root / "tpe")
                if fault == "truncated":
                    response_path.write_bytes(b'{"schema_version":')
                elif fault == "failed":
                    response_path.write_text(json.dumps({**json.loads(self.observed), "status": "failed"}), encoding="utf-8")
                self.stopped_response = response_path.read_bytes()
            return requested

    token = CancelAfterResponse()
    monkeypatch.setattr(selection, "_selection_worker", _selection_canceled_response_with_live_thread)
    if fault is None:
        final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
    else:
        with pytest.raises(TPELifecycleUnresolved):
            execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        final = repo.get_run(root.name)
    assert token.observed is not None
    stopped = json.loads((token.stage / "stopped.json").read_text())
    assert stopped["reason"] == "owner_cancel" and stopped["tree"]["exitcode"] != 0
    assert stopped["response_sha256"] == hashlib.sha256(token.stopped_response).hexdigest()
    assert (token.stage / "response.json").read_bytes() == token.stopped_response
    assert _files(root / "tpe") == token.training_files
    if fault is not None:
        assert final["status"] == "running" and "tpe_selection_settlement" not in final
        assert not (token.stage / "recorded.json").exists()
        assert not (root / "tpe-selection-exit.json").exists()
        assert not (root / "tpe-selection-failure-completion").exists()
        return
    assert final["status"] == "canceled" and token.stopped_response == token.observed
    bill = final["tpe_selection_settlement"]
    assert bill["phase"] == "canceled" and bill["response_sha256"] == stopped["response_sha256"]
    assert bill["reserved_epochs"] == (2 if kind == "root" else 3) and not bill["recovery_authorized"]
    assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(budget)
    proof = selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
    assert proof["phase"] == "canceled" and proof["charged_seconds"] == bill["charged_seconds"]
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "response-before-stop"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == original
    if ancestor is not None:
        source_root, record, files = ancestor
        assert repo.get_run_with_order(source_root.name) == record and _files(source_root) == files


@pytest.mark.parametrize("kind", ["root", "child"])
def test_default_selection_returned_failure_closes_and_recovers_without_training(tmp_path, monkeypatch, kind):
    import hashlib

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerError
    from tests.service.test_linux_tpe_selection_supervision import _check_delivery_recovery

    repo, root = _setup(tmp_path, timeout_seconds=300)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        from tests.service.test_tpe_supervision import _partial_tpe_failure

        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "returned-selection-child")
    monkeypatch.setattr(selection, "_selection_worker", _selection_returned_failure)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "failed"
    bill = final["tpe_selection_settlement"]
    assert bill["phase"] == "failed" and bill["settlement_performed"]
    assert bill["reserved_epochs"] == (2 if kind == "root" else 3)
    assert bill["remaining_seconds"] + bill["charged_seconds"] == pytest.approx(300)
    receipt = json.loads((root / "tpe-selection-exit.json").read_text())
    assert receipt["worker_selection"] == final["tpe_delivery_reservation"]
    assert receipt["worker_selection"]["error_type"] == "OSError"
    assert bill["supervised_elapsed_seconds"] >= receipt["worker_selection"]["verification_elapsed_seconds"]
    proof = selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
    assert proof["charged_seconds"] == bill["charged_seconds"] and not proof["recovery_authorized"]
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "failed"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "selection-failed"})
        assert response.status_code == 503
    assert repo.get_run(root.name) == final and _files(root) == original
    for name in ("tpe-selection-exit.json", "tpe-selection-failure-completion/entry.json"):
        path = root / name
        raw = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            changed = _files(root)
            with pytest.raises((ValueError, OSError)):
                selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == changed
        finally:
            path.write_bytes(raw)
    receipt_path = root / "tpe-selection-exit.json"
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    marker_path, response_path = stage / "recorded.json", stage / "response.json"
    originals = {path: path.read_bytes() for path in (receipt_path, marker_path, response_path)}
    for fault in ("nan", "negative", "boolean", "error", "run_id", "missing_worker", "missing_response"):
        try:
            changed_receipt = json.loads(originals[receipt_path])
            worker = changed_receipt["worker_selection"]
            if fault in {"nan", "negative", "boolean"}:
                worker["verification_elapsed_seconds"] = {"nan": float("nan"), "negative": -1, "boolean": True}[fault]
            elif fault == "error":
                worker["error_type"] = "ValueError"
            elif fault == "run_id":
                worker["run_id"] = "different-run"
            elif fault == "missing_worker":
                changed_receipt.pop("worker_selection")
            else:
                response_path.unlink()
            receipt_path.write_text(json.dumps(changed_receipt), encoding="utf-8")
            marker = json.loads(originals[marker_path])
            marker["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            marker_path.write_text(json.dumps(marker), encoding="utf-8")
            changed = _files(root)
            expected_error = NodeWorkerError if fault == "missing_response" else (ValueError, OSError)
            with pytest.raises(expected_error):
                selection.inspect_closed_selection_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == changed
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
    assert _files(root) == original
    _check_delivery_recovery(repo, root, kind, bill_kind="selection_failure")
    if ancestor is not None:
        source, record, files = ancestor
        assert repo.get_run_with_order(source.name) == record and _files(source) == files


def test_default_lifecycle_uses_owned_selection_and_finalization(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from dsnnml.service.tpe_manager import load_owned_completion

    repo, root = _setup(tmp_path)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "succeeded"
    assert final["tpe_selection_settlement"]["phase"] == "selected"
    assert final["tpe_selection_settlement"]["settlement_performed"]
    completed = execute_owned_finalization(repo, tmp_path, root.name)
    assert completed["already_completed"] and completed["run"] == final
    assert completed["response_observed"]
    budget = completed["supervised_budget"]
    assert budget["reserved_epochs"] == 2
    assert budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(120)
    assert budget["charged_seconds"] >= final["tpe_finalization"]["charged_seconds"]
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    assert load_owned_completion(repo, tmp_path, root.name)["run"] == final
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    original = _files(root)
    receipt = root / "tpe-finalization-exit.json"
    raw = receipt.read_bytes()
    try:
        receipt.write_bytes(b"{}")
        changed = _files(root)
        with pytest.raises(ValueError):
            load_owned_completion(repo, tmp_path, root.name)
        assert repo.get_run(root.name) == final and _files(root) == changed
    finally:
        receipt.write_bytes(raw)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "succeeded"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "default-success"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == original


@pytest.mark.parametrize("mode", ["returned_failure", "worker_exit", "cancel"])
def test_default_finalization_terminal_uses_original_stop(tmp_path, monkeypatch, mode):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationToken
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import inspect_closed_tpe_finalization_failure
    from tests.service.test_linux_tpe_binding import (
        _CancelWhenFinalizerReady,
        _exhaust_finalization_after_card,
        _exit_after_finalization_card,
        _fail_finalization_after_card,
    )

    repo, root = _setup(tmp_path)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    worker = {"returned_failure": _fail_finalization_after_card,
              "worker_exit": _exit_after_finalization_card, "cancel": _exhaust_finalization_after_card}[mode]
    monkeypatch.setattr(supervision, "_finalization_worker", worker)
    trigger = _CancelWhenFinalizerReady(repo, root) if mode == "cancel" else None

    class CancelAtReady(CancellationToken):
        @property
        def is_requested(self):
            if trigger.is_requested:
                self.request(trigger.reason)
            return super().is_requested

    token = CancelAtReady() if trigger is not None else None
    final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
    status = "canceled" if mode == "cancel" else "failed"
    assert final["status"] == status and final == repo.get_run(root.name)
    cost = final["tpe_finalization"]
    assert cost["phase"] == status and cost["supervision"]
    assert cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(120)
    assert cost["charged_seconds"] > final["tpe_publication_settlement"]["charged_seconds"]
    assert set(cost["partial_files"]) == {"card.json"}
    proof = inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    assert proof["version"] == "tpe-finalization-failure-evidence-v1"
    for key in ("phase", "charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert proof[key] == cost[key]
    assert not proof["recovery_authorized"] and not proof["run_success_authorized"]
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    assert receipt["recovery_authorized"] is False
    if mode == "returned_failure":
        assert receipt["worker_finalization"]["error_type"] == "OSError"
    elif mode == "worker_exit":
        assert receipt["stopped"]["tree"]["exitcode"] == 96
    else:
        assert len(trigger.requests) == 1
        assert receipt["cancellation_request"] == trigger.requests[0]["request"]
        assert cost["error_type"] == "CancellationRequested"
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == status
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "default-" + mode})
        assert response.status_code == (409 if mode == "cancel" else 503)
    assert repo.get_run(root.name) == final and _files(root) == original


@pytest.mark.parametrize("mode", ["success", "export", "publication"])
def test_real_root_stage_settlement_and_terminal(tmp_path, monkeypatch, mode):
    repo, root = _setup(tmp_path)
    if mode != "success":
        monkeypatch.setattr(dispatch, "_" + mode + "_worker",
                            _fail_export if mode == "export" else _fail_publication)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == ("succeeded" if mode == "success" else "failed")
    assert final == repo.get_run(root.name)
    search = json.loads((root / "tpe-supervised-exit.json").read_text())
    assert search["stopped"]["tree"]["backend"] == "linux_tpe_subreaper"
    assert search["stopped"]["elapsed_seconds"] > 0
    assert search["recovery_authorized"] is False
    if mode == "success":
        assert load_completed_tpe_run(repo, tmp_path, root.name)["run"] == final
    else:
        bill = final["tpe_export_settlement" if mode == "export" else "tpe_publication_settlement"]
        assert bill["settlement_performed"] and bill["phase"] == "failed"
        assert bill["charged_seconds"] >= search["stopped"]["elapsed_seconds"]
    files = _files(root)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert _files(root) == files and repo.get_run(root.name) == final


def _queued_child(repo, jobs, source_id, key):
    source = repo.get_run_with_order(source_id)
    proposal = child(source, key)
    repo.reserve_retry(source=source, initial_run=proposal)
    root = jobs / proposal["job_id"]
    root.mkdir()
    (root / "order.json").write_text(json.dumps(source["order"]), encoding="utf-8")
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)), encoding="utf-8")
    result = transition_queued_tpe_run(repo, jobs, root.name, start=True)
    assert result["dispatch_authorized"] is True
    replay = transition_queued_tpe_run(repo, jobs, root.name, start=True)
    assert replay["dispatch_authorized"] is False and replay["reused"] is True
    return root


@pytest.mark.parametrize("mode", ["training", "delivery", "multigeneration", "training-failed-child"])
def test_real_retry_preserves_ancestors_and_cumulative_budget(tmp_path, monkeypatch, mode):
    from dsnnml.service import tpe_delivery_dispatch as delivery
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify
    from tests.service.test_tpe_supervision import _partial_tpe_failure
    training = mode in {"training", "training-failed-child"}
    repo, source_root = _setup(tmp_path, timeout_seconds=300)
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "_search_worker" if training else "_publication_worker",
                      _partial_tpe_failure if training else _fail_publication)
        final = execute_tpe_lifecycle(repo, tmp_path, source_root.name)
    assert final["status"] == "failed"
    ancestors = [(source_root, repo.get_run_with_order(source_root.name), _files(source_root))]
    if not training:
        # Any optimizer step in a delivery-only retry is a hard test failure.
        for name, function in (("verification", _verify), ("preparation", _prepare),
                               ("export", _export), ("publication", _publish)):
            monkeypatch.setattr(delivery, "_" + name + "_worker", function)
    target = _queued_child(repo, tmp_path, source_root.name, "generation-two")
    if mode == "training-failed-child":
        from dsnnml.service import tpe_training_dispatch as training_dispatch
        from tests.service.test_linux_tpe_child_takeover import _returned_failed_retry

        with monkeypatch.context() as patch:
            patch.setattr(training_dispatch, "_training_worker", _returned_failed_retry)
            failed = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert failed["status"] == "failed"
        assert failed["tpe_supervised_settlement"]["phase"] == "failed"
        # This same original service process remains alive during source reads
        # and next-generation continuation; no restart takeover is being granted.
        ancestors.append((target, repo.get_run_with_order(target.name), _files(target)))
        target = _queued_child(repo, tmp_path, target.name, "generation-three")
    if mode == "multigeneration":
        with monkeypatch.context() as patch:
            patch.setattr(delivery, "_publication_worker", _recovery_publication_failure)
            failed = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert failed["status"] == "failed"
        ancestors.append((target, repo.get_run_with_order(target.name), _files(target)))
        target = _queued_child(repo, tmp_path, target.name, "generation-three")
    result = execute_tpe_lifecycle(repo, tmp_path, target.name)
    assert result["status"] == "succeeded"
    assert result["attempt"] == len(ancestors) + 1
    assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == result
    charged = result["tpe_publication_settlement"]["charged_seconds"]
    source_stop = json.loads((source_root / "tpe-supervised-exit.json").read_text())
    assert charged > source_stop["stopped"]["elapsed_seconds"]
    remaining = result["tpe_publication_settlement"]["remaining_seconds"]
    assert 0 <= remaining <= 300
    assert remaining + charged == pytest.approx(300., rel=0, abs=1e-9)
    for root, record, files in ancestors:
        assert repo.get_run_with_order(root.name) == record and _files(root) == files


def _recovery_publication_failure(context):
    import torch

    from dsnnml.service import tpe_delivery_dispatch as delivery
    def forbidden(*args, **kwargs):
        raise AssertionError("delivery-only retry trained")
    torch.optim.Adam.step = forbidden
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"owned synthetic collision")
    return delivery._publication_worker(context)
