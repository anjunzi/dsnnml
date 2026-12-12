"""Original selection guardian survives owner death; exact cost, no recovery permit."""
import json
import multiprocessing
import sys
from pathlib import Path

import pytest

from tests.service.test_linux_tpe_owner_exit import _await, _wait

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux selection supervision")


def _selection_pause(context):
    import torch

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery

    def forbidden(*args, **kwargs):
        raise AssertionError("selection must not train or export")

    torch.optim.Adam.step = torch.optim.SGD.step = torch.onnx.export = forbidden

    class Pause:
        def raise_if_requested(self, point):
            if point == "tpe_delivery_verification_budget":
                _wait(context)  # The real verifying claim exists; no result yet.

    root = context.runtime.local_workspace()
    return reserve_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                cancellation_token=Pause())


def _selection_owner(directory, kind, outcome="interrupted"):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_selection_supervision import TPESelectionStopRecorder
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    jobs = Path(directory)
    repo, root = _setup(jobs, timeout_seconds=300)
    # The minimal executor fixture omits HTTP metadata. Supply it before any
    # original supervisor is armed, never patch an already-enrolled history.
    state = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(state)
    (root / "status.json").write_text(json.dumps(state), encoding="utf-8")
    if kind == "child":
        dispatch._search_worker = _partial_tpe_failure
        assert execute_tpe_lifecycle(repo, jobs, root.name)["status"] == "failed"
        root = _queued_child(repo, jobs, root.name, "selection-supervision")
        execute_training_retry(repo, jobs, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker,
                          TPERegisteredRootStopRecorder(repo, request, order), 300, None)
    recorder = TPESelectionStopRecorder(repo, request, order)
    (jobs / "selection-run.json").write_text(json.dumps(root.name))
    if outcome == "interrupted":
        worker = _selection_pause
    else:
        from tests.service.test_linux_tpe_lifecycle import (
            _selection_cooperative_cancel,
            _selection_returned_failure,
        )

        worker = {"failed": _selection_returned_failure, "canceled": _selection_cooperative_cancel}[outcome]
    try:
        dispatch._execute(request, worker, recorder, recorder.baseline["source"]["remaining_seconds"], None)
    except (CancellationRequested, NodeWorkerError):
        if outcome == "interrupted":
            raise
        # The original stage has really returned and been reaped. Pause this
        # service owner before settlement so the parent can test its real exit.
        assert recorder.recorded and "tpe_selection_settlement" not in repo.get_run(root.name)
        _wait(context)


def _returned_selection(context):
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery
    from tests.service.test_tpe_delivery_dispatch import _without_training

    def select(bound):
        root = bound.runtime.local_workspace()
        result = reserve_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                      cancellation_token=bound.cancellation_token)
        return NodeExecutionResult(outputs=result)

    return _without_training(select, context)


def _selected_export(context):
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery
    from tests.service.test_tpe_delivery_dispatch import _without_training

    def export(bound):
        root = bound.runtime.local_workspace()
        result = execute_reserved_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                               cancellation_token=bound.cancellation_token)
        return NodeExecutionResult(outputs=result["terminal"])

    return _without_training(export, context, export=True)


def _selected_publish(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_publication import publish_tpe_delivery
    from tests.service.test_tpe_delivery_dispatch import _without_training

    def publish(bound):
        root = bound.runtime.local_workspace()
        return publish_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                    cancellation_token=bound.cancellation_token)

    return _without_training(publish, context)


def _selected_publication_failure(context):
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"owned publication collision; retain this partial artifact")
    return _selected_publish(context)


def _selected_export_pause(context):
    import torch

    def pause(*args, **kwargs):
        _wait(context)  # Completed checkpoint imported; no export terminal yet.

    torch.onnx.export = pause
    return _selected_export(context)


def _selected_export_uncommitted(context, terminal_kind="exported"):
    original = context.cancellation_token

    class PauseBeforeCommit:
        def raise_if_requested(self, point):
            if point == "tpe_before_export_settlement_commit":
                _wait(context)  # Real terminal exists; SQLite transaction is still open.
            if original is not None:
                original.raise_if_requested(point)

    context.cancellation_token = PauseBeforeCommit()
    return {"exported": _selected_export, "failed": _selected_export_failure,
            "canceled": _selected_export_cancellation}[terminal_kind](context)


def _selected_export_uncommitted_failure(context):
    return _selected_export_uncommitted(context, "failed")


def _selected_export_uncommitted_cancellation(context):
    return _selected_export_uncommitted(context, "canceled")


def _export_owner(directory, kind, outcome="interrupted", reason_style=None, terminal_kind="exported", settle_success=False):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_selection_supervision import _request_for, execute_owned_selection
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    jobs = Path(directory)
    repo, root = _setup(jobs, timeout_seconds=300)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    if kind == "child":
        dispatch._search_worker = _partial_tpe_failure
        assert execute_tpe_lifecycle(repo, jobs, root.name)["status"] == "failed"
        root = _queued_child(repo, jobs, root.name, "export-owner-exit")
        execute_training_retry(repo, jobs, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    request = _request_for(root, order)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker, TPERegisteredRootStopRecorder(repo, request, order), 300, None)
    reserved, budget = execute_owned_selection(repo, request, order)
    owner = TPEExportStopRecorder(repo, request, order, reserved)
    (jobs / "export-run.json").write_text(json.dumps(root.name))
    worker = {"interrupted": _selected_export_pause, "failed": _selected_export_failure,
              "canceled": _selected_export_cancellation, "commit_uncertain": _selected_export_uncommitted,
              "exported": _selected_export}[outcome]
    if outcome == "commit_uncertain":
        worker = {"exported": _selected_export_uncommitted, "failed": _selected_export_uncommitted_failure,
                  "canceled": _selected_export_uncommitted_cancellation}[terminal_kind]
    if reason_style is not None:
        assert outcome == "canceled"
        worker = {"empty": _selected_export_empty_cancellation,
                  "whitespace": _selected_export_whitespace_cancellation}[reason_style]
    try:
        dispatch._execute(request, worker, owner, budget["remaining_seconds"], None)
    except (CancellationRequested, NodeWorkerError):
        if outcome in {"interrupted", "exported"}:
            raise
        assert owner.recorded and "tpe_export_settlement" not in repo.get_run(root.name)
        _wait(request)  # Original response and guardian stop exist; owner not settled yet.
    else:
        assert outcome == "exported" and owner.recorded
        assert repo.get_run(root.name)["tpe_delivery_reservation"]["phase"] == "exported"
        assert "tpe_export_settlement" not in repo.get_run(root.name)
        if settle_success:
            from dsnnml.service.tpe_export_supervision import settle_export_supervision

            settle_export_supervision(repo, request, order)
        _wait(request)  # Successful worker returned; original service is not yet settled.


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("settled", [False, True])
def test_successful_export_owner_exit_before_settlement_preserves_successful_work(
        tmp_path, monkeypatch, kind, settled, window="owner_exit"):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_export_supervision import inspect_export_settlement
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from dsnnml.service.tpe_selection_supervision import _request_for
    from tests.service.test_cnn_progress_inspection import _files

    owner = multiprocessing.get_context("spawn").Process(target=_export_owner,
        args=(str(tmp_path), kind, "exported", None, "exported", settled))
    owner.start()
    try:
        _await(lambda: (tmp_path / "export-run.json").exists(), limit=120)
        root = tmp_path / json.loads((tmp_path / "export-run.json").read_text())
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        repo = ProductionOrderRepository(tmp_path)
        before, files = repo.get_run_with_order(root.name), _files(root)
        assert before["run"]["tpe_delivery_reservation"]["phase"] == "exported"
        assert ("tpe_export_settlement" in before["run"]) == settled
        source = tmp_path / before["run"]["source_job_id"] if kind == "child" else None
        ancestor = (repo.get_run_with_order(source.name), _files(source)) if source is not None else None
        assert json.loads((root / "tpe-delivery/terminal.json").read_text())["phase"] == "exported"
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        reconcile_unstarted(manager, before["run"])
        assert repo.get_run_with_order(root.name) == before and _files(root) == files
        owner.kill()
        owner.join(5)
        assert owner.exitcode is not None
        from dsnnml.service.tpe_cancellation import request_tpe_cancellation

        # Exercise an actual maintainer-bound late request, not only a malformed
        # file. This branch must not silently reinterpret a successful export.
        # Remove only this isolated test injection, retaining its returned proof.
        cancel_path = root / "cancel-request.json"
        try:
            cancellation = request_tpe_cancellation(repo, tmp_path, root.name, reason="late after successful export")
            assert not cancellation["reused"]
            assert json.loads(cancel_path.read_text()) == cancellation["request"]
            state, requested = repo.get_run_with_order(root.name), _files(root)
            reconcile_unstarted(manager, state["run"])
            assert repo.get_run_with_order(root.name) == state and _files(root) == requested
        finally:
            cancel_path.unlink()
        intent = None
        if window != "owner_exit":
            from dsnnml.domain.cancellation import CancellationRequested
            from dsnnml.service.linux_tpe_postexport import close_postexport_gap
            from dsnnml.service.tpe_export_supervision import settle_export_supervision
            from tests.service.test_tpe_queue import _StopAt

            settle_export_supervision(repo, _request_for(root, before["order"]), before["order"])
            with pytest.raises(CancellationRequested):
                close_postexport_gap(repo, tmp_path, root.name, error="original owner stopped after export",
                                     cancellation_token=_StopAt("tpe_failure_" + window))
            assert repo.get_run(root.name)["status"] == ("failed" if window == "before_status_replace" else "running")
            assert (root / "status.json").read_bytes() == files["status.json"]
            intent = (root / "tpe-postexport-failure-completion/entry.json").read_bytes()
            if window == "before_commit":
                _check_selected_closure_transaction(repo, root, "original owner stopped after export",
                                                    close_failure=close_postexport_gap)
            if window == "before_status_replace":
                from dsnnml.service.linux_tpe_postexport import inspect_closed_postexport_gap

                state, pending = repo.get_run_with_order(root.name), _files(root)
                with pytest.raises(ValueError, match="committed lifecycle"):
                    inspect_closed_postexport_gap(repo, tmp_path, root.name)
                assert repo.get_run_with_order(root.name) == state and _files(root) == pending
        receipt = json.loads((root / "tpe-export-supervised-exit.json").read_text())
        stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
        terminal = json.loads((root / "tpe-delivery/terminal.json").read_text())
        faults = [(stage / "recorded.json", None), (stage / "response.json", b"{}"),
                  (root / "tpe-export-supervised-exit.json", b"{}"),
                  (root / "tpe-delivery/terminal.json", b"{}"),
                  (root / terminal["artifacts"]["model"]["path"], b"changed original exported model"),
                  (root / "tpe-selection-export-budget.json", b"{}")]
        if window == "before_status_replace":
            faults.extend((root / "tpe-postexport-failure-completion" / name, b"{}")
                          for name in ("entry.json", "run.json", "status.pending.json"))
            faults.append((root / "status.json", b"{}"))
        for path, damage in faults:
            raw = path.read_bytes()
            try:
                if damage is None:
                    path.unlink()
                else:
                    path.write_bytes(damage)
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                path.write_bytes(raw)
        for extra in (root / "cancel-request.json", root / "tpe-publication-supervision-start.json",
                      root / ".linux-tpe-stages/unrecognized-stage"):
            try:
                extra.write_bytes(b"{}")
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                extra.unlink()
        from dsnnml.service import linux_tpe_reconcile as reconciliation

        for observed in ("running", "unknown"):
            with monkeypatch.context() as patch:
                patch.setattr(reconciliation, "observe_pod_process", lambda *args, **kwargs: {"status": observed})
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
        if source is not None:
            try:
                repo.upsert_run({**ancestor[0]["run"], "changed_test_ancestor": True})
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, ancestor[0]["run"])
        if window == "before_status_replace":
            _check_export_replica_refusals(repo, root, postexport=True)
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "failed"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                                   json={"idempotency_key": "exported-owner-restart"})
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
            assert not app.state.manager._futures
        final = repo.get_run(root.name)
        from dsnnml.service.tpe_journal import _bytes

        assert (root / "status.json").read_bytes() == _bytes(final)
        if intent is not None:
            assert (root / "tpe-postexport-failure-completion/entry.json").read_bytes() == intent
        bill = final["tpe_export_settlement"]
        assert bill["phase"] == bill["terminal_phase"] == "exported"
        assert bill["settlement_performed"] and not bill["publication_authorized"]
        assert bill["reserved_epochs"] == (2 if kind == "root" else 3)
        if settled:
            assert bill == before["run"]["tpe_export_settlement"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300)
        assert bill["charged_seconds"] > before["run"]["tpe_selection_settlement"]["charged_seconds"]
        assert not any(key in final for key in ("tpe_publication", "tpe_publication_settlement", "tpe_completion"))
        proof = inspect_export_settlement(repo, _request_for(root, before["order"]), before["order"])
        assert {**proof, "settlement_performed": True} == bill
        after = _files(root)
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        reconcile_unstarted(manager, final)
        assert repo.get_run(root.name) == final and _files(root) == after
        if source is not None:
            assert (repo.get_run_with_order(source.name), _files(source)) == ancestor
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("window", ["before_commit", "before_status_replace"])
def test_successful_export_owner_exit_repairs_own_closure(tmp_path, monkeypatch, kind, window):
    test_successful_export_owner_exit_before_settlement_preserves_successful_work(
        tmp_path, monkeypatch, kind, False, window)


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("window", ["owner_exit", "before_commit", "before_status_replace"])
@pytest.mark.parametrize("outcome", ["interrupted", "failed", "canceled"])
def test_service_restart_consumes_original_export_stop(tmp_path, monkeypatch, kind, window, outcome, reason_style=None,
                                                      terminal_kind="exported"):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_delivery_failure import (
        inspect_closed_delivery_cancellation,
        inspect_closed_delivery_failure,
    )
    from dsnnml.service.tpe_export_supervision import settle_export_supervision
    from dsnnml.service.tpe_failure_completion import (
        close_delivery_cancellation,
        close_delivery_failure,
    )
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from dsnnml.service.tpe_selection_supervision import _request_for
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_queue import _StopAt

    canceled = outcome == "canceled" or (outcome == "commit_uncertain" and terminal_kind == "canceled")
    terminal = "canceled" if canceled else "failed"
    close = close_delivery_cancellation if canceled else close_delivery_failure
    closed_reader = inspect_closed_delivery_cancellation if canceled else inspect_closed_delivery_failure
    close_argument = {"reason" if canceled else "error": "original stopped export close"}
    directory = "tpe-delivery-cancellation-completion" if canceled else "tpe-delivery-failure-completion"
    owner = multiprocessing.get_context("spawn").Process(target=_export_owner,
        args=(str(tmp_path), kind, outcome, reason_style, terminal_kind))
    owner.start()
    try:
        _await(lambda: (tmp_path / "export-run.json").exists(), limit=120)
        root = tmp_path / json.loads((tmp_path / "export-run.json").read_text())
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        # The uncommitted worker holds SQLite's write transaction. Do not run
        # repository initialization/DDL until the original tree is proven stopped.
        repo = (ReadOnlyRunRepository(tmp_path / "control_plane.sqlite3") if outcome == "commit_uncertain"
                else ProductionOrderRepository(tmp_path))
        before, files = repo.get_run_with_order(root.name), _files(root)
        ancestor = None
        if kind == "child":
            source = tmp_path / before["run"]["source_job_id"]
            ancestor = source, repo.get_run_with_order(source.name), _files(source)
        assert before["run"]["tpe_delivery_reservation"]["phase"] == (
            "executing" if outcome in {"interrupted", "commit_uncertain"} else outcome)
        assert list((root / "tpe-delivery").rglob("*.pt"))
        assert (root / "tpe-delivery/terminal.json").exists() == (outcome != "interrupted")
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        reconcile_unstarted(manager, before["run"])
        assert repo.get_run_with_order(root.name) == before and _files(root) == files
        owner.kill()
        owner.join(5)
        assert owner.exitcode is not None

        def stopped():
            path = root / "tpe-export-supervised-exit.json"
            if not path.exists():
                return False
            receipt = json.loads(path.read_text())
            stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
            guardian = json.loads((stage / "binding.json").read_text())["guardian"]
            return ((stage / "recorded.json").exists()
                    and observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")

        _await(stopped)
        if outcome == "commit_uncertain":
            repo = ProductionOrderRepository(tmp_path)
            manager._orders = repo
            assert repo.get_run_with_order(root.name) == before  # Actual SQLite rollback, not a patched Run.
            assert json.loads((root / "tpe-delivery/terminal.json").read_text())["phase"] == terminal_kind
        original = _files(root)
        if window != "owner_exit":
            order = before["order"]
            settle_export_supervision(repo, _request_for(root, order), order, interrupted=outcome == "interrupted",
                                      uncommitted=outcome == "commit_uncertain")
            with pytest.raises(CancellationRequested):
                close(repo, tmp_path, root.name, **close_argument,
                      cancellation_token=_StopAt("tpe_failure_" + window))
            assert repo.get_run(root.name)["status"] == (terminal if window == "before_status_replace" else "running")
            assert (root / "status.json").read_bytes() == original["status.json"]
            intent = (root / directory / "entry.json").read_bytes()
        receipt = json.loads((root / "tpe-export-supervised-exit.json").read_text())
        stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
        faults = [(stage / "recorded.json", None), (stage / "stopped.json", None),
                  (root / "tpe-export-supervised-exit.json", b"{}"),
                  (root / "tpe-selection-export-budget.json", b"{}")]
        if outcome in {"failed", "canceled"}:
            faults.extend([(stage / "response.json", None), (stage / "response.json", b"{}"),
                           (root / "tpe-delivery/terminal.json", b"{}")])
        if outcome == "commit_uncertain":
            faults.append((root / "tpe-delivery/terminal.json", b"{}"))
            if terminal_kind == "exported":
                model = root / json.loads((root / "tpe-delivery/terminal.json").read_text())["artifacts"]["model"]["path"]
                faults.append((model, b"changed uncommitted model"))
        if canceled:
            faults.append((root / "cancel-request.json", None))
            rewritten = json.loads((root / "cancel-request.json").read_text())
            rewritten["reason"] += " changed after original stop"
            faults.append((root / "cancel-request.json", _bytes(rewritten)))
        for path, damage in faults:
            raw = path.read_bytes()
            try:
                if damage is None:
                    path.unlink()
                else:
                    path.write_bytes(damage)
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                path.write_bytes(raw)
        # A new/late response or unknown stage cannot turn interruption into
        # success, even when an original stop receipt is otherwise available.
        extras = [root / ".linux-tpe-stages/unrecognized-stage"]
        if outcome in {"interrupted", "commit_uncertain"}:
            extras.append(stage / "response.json")
        for extra in extras:
            try:
                extra.write_bytes(b"{}")
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                extra.unlink()
        from dsnnml.service import linux_tpe_reconcile as reconciliation

        for observed in ("running", "unknown"):
            with monkeypatch.context() as patch:
                patch.setattr(reconciliation, "observe_pod_process", lambda *args, **kwargs: {"status": observed})
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
        if outcome == "commit_uncertain" and terminal_kind in {"failed", "canceled"}:
            _check_uncommitted_observation_required(repo, root)
        if ancestor is not None:
            path, record, source_files = ancestor
            try:
                repo.upsert_run({**record["run"], "owned_test_change": True})
                state, damaged = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == damaged
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, record["run"])
            assert _files(path) == source_files
        if window == "before_status_replace":
            _check_export_replica_refusals(repo, root)
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == terminal
            assert (root / "status.json").read_bytes() == _bytes(repo.get_run(root.name))
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "export-restart"})
            assert response.status_code == (409 if canceled else 503)
            assert response.json()["error"]["code"] == (
                "TPE_RETRY_NOT_AVAILABLE" if canceled else "TPE_RUNTIME_UNAVAILABLE")
            assert not app.state.manager._futures
        final = repo.get_run(root.name)
        if reason_style is not None:
            expected_reason = "" if reason_style == "empty" else " \t\n "
            assert json.loads((root / "cancel-request.json").read_text())["reason"] == expected_reason
            assert json.loads((stage / "response.json").read_text())["reason"] == expected_reason
            assert final["error"] == "Linux original owner exited; guardian proved stopped export"
        bill = final["tpe_export_settlement"]
        assert bill["phase"] == outcome and bill["settlement_performed"]
        if outcome == "commit_uncertain":
            assert bill["terminal_phase"] == terminal_kind
            assert bool(bill["artifacts"]) == (terminal_kind == "exported")
            assert final["tpe_delivery_reservation"]["phase"] == "executing"
            assert not any(key in final for key in ("tpe_publication", "tpe_completion"))
        assert bill["reserved_epochs"] == (2 if kind == "root" else 3) and not bill["publication_authorized"]
        assert bill["charged_seconds"] > before["run"]["tpe_selection_settlement"]["charged_seconds"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300)
        # Local tiny-fixture performance guard, not a larger service deadline.
        # Setup/reconciliation is deliberately outside the measured read.
        import time

        started = time.monotonic()

        class HistoryReadDeadline:
            def raise_if_requested(self, point):
                if time.monotonic() - started > 20:
                    raise TimeoutError("tiny interrupted-export history exceeded 20 seconds")

        proof = closed_reader(repo, tmp_path, root.name,
                              cancellation_token=HistoryReadDeadline() if outcome == "interrupted" else None)
        if outcome == "interrupted":
            assert time.monotonic() - started < 20
        assert proof["phase"] == ("canceled" if canceled else outcome)
        assert not any(proof[key] for key in ("closure_authorized", "recovery_authorized", "writes_performed"))
        if window == "before_status_replace" and outcome == "interrupted":
            # A partial export is not an approved artifact, but all source bytes
            # must remain stable while a nested proof borrows the outer guard.
            import os

            partial = next((root / "tpe-delivery").rglob("*.pt"))
            raw, stat = partial.read_bytes(), partial.stat()

            class ChangePartial:
                changed = False

                def raise_if_requested(self, point):
                    if point == "tpe_interrupted_export_inspection" and not self.changed:
                        self.changed = True
                        partial.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                        os.utime(partial, ns=(stat.st_atime_ns, stat.st_mtime_ns))

            token = ChangePartial()
            try:
                with pytest.raises(ValueError, match="evidence changed"):
                    inspect_closed_delivery_failure(repo, tmp_path, root.name, cancellation_token=token)
                assert token.changed and partial.stat().st_size == len(raw)
                assert partial.stat().st_mtime_ns == stat.st_mtime_ns
            finally:
                partial.write_bytes(raw)
                os.utime(partial, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            assert inspect_closed_delivery_failure(repo, tmp_path, root.name) == proof
        after = _files(root)
        assert all(after[name] == raw for name, raw in original.items() if name != "status.json")
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        if window != "owner_exit":
            assert (root / directory / "entry.json").read_bytes() == intent
            assert final["error"] == "original stopped export close"
        reconcile_unstarted(manager, final)
        assert repo.get_run(root.name) == final and _files(root) == after
        if ancestor is not None:
            path, record, source_files = ancestor
            assert repo.get_run_with_order(path.name) == record and _files(path) == source_files
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("reason_style", ["empty", "whitespace"])
def test_returned_export_without_reason_keeps_original_cancellation(tmp_path, monkeypatch, kind, reason_style):
    test_service_restart_consumes_original_export_stop(
        tmp_path, monkeypatch, kind, "owner_exit", "canceled", reason_style=reason_style)


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("window", ["owner_exit", "before_commit", "before_status_replace"])
def test_uncommitted_export_is_failed_without_publishing_or_retraining(tmp_path, monkeypatch, kind, window):
    test_service_restart_consumes_original_export_stop(tmp_path, monkeypatch, kind, window, "commit_uncertain")


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("window", ["owner_exit", "before_commit", "before_status_replace"])
@pytest.mark.parametrize("terminal_kind", ["failed", "canceled"])
def test_uncommitted_failure_retains_its_original_outcome(tmp_path, monkeypatch, kind, window, terminal_kind):
    test_service_restart_consumes_original_export_stop(tmp_path, monkeypatch, kind, window, "commit_uncertain",
                                                      terminal_kind=terminal_kind)


def test_failed_export_observation_keeps_raw_stop_but_cannot_take_over(tmp_path):
    from types import SimpleNamespace

    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files

    owner = multiprocessing.get_context("spawn").Process(target=_export_owner,
        args=(str(tmp_path), "root", "commit_uncertain", None, "failed"))
    owner.start()
    root = tmp_path / "run"
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        repo = ReadOnlyRunRepository(tmp_path / "control_plane.sqlite3")
        before = repo.get_run_with_order(root.name)
        intent = root / "tpe-export-supervision-start.json"
        stage = root / ".linux-tpe-stages" / _digest(json.loads(intent.read_text()))
        guardian = json.loads((stage / "binding.json").read_text())["guardian"]
        intent.write_bytes(b"{}")  # Observation must fail without discarding tree-stop evidence.
        owner.kill()
        owner.join(5)
        _await(lambda: observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")
        assert (stage / "stopped.json").is_file()
        stopped = json.loads((stage / "stopped.json").read_text())
        assert stopped["reason"] == "owner_lost" and stopped["tree"]["active_processes"] == 0
        assert "export_observation" not in stopped
        assert not (stage / "recorded.json").exists() and not (root / "tpe-export-supervised-exit.json").exists()
        repo = ProductionOrderRepository(tmp_path)
        original = _files(root)
        reconcile_unstarted(SimpleNamespace(jobs_dir=tmp_path, _orders=repo), before["run"])
        assert repo.get_run_with_order(root.name) == before and _files(root) == original
        assert list((root / "tpe-delivery").rglob("*.pt"))
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _check_uncommitted_observation_required(repo, root):
    """An otherwise valid old-format stop cannot acquire new outcome proof."""
    import hashlib
    from types import SimpleNamespace

    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files

    receipt_path = root / "tpe-export-supervised-exit.json"
    receipt = json.loads(receipt_path.read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    paths = (stage / "stopped.json", receipt_path, stage / "recorded.json")
    originals = [path.read_bytes() for path in paths]
    stopped, marker = json.loads(originals[0]), json.loads(originals[2])
    assert stopped["export_observation"]["terminal_sha256"] == hashlib.sha256(
        (root / "tpe-delivery/terminal.json").read_bytes()).hexdigest()
    del stopped["export_observation"]
    receipt["stopped"]["linux"]["stopped_sha256"] = _digest(stopped)
    raw_receipt = _bytes(receipt)
    marker["receipt_sha256"] = hashlib.sha256(raw_receipt).hexdigest()
    before = repo.get_run_with_order(root.name)
    try:
        for path, raw in zip(paths, (encoded(stopped), raw_receipt, encoded(marker))):
            path.write_bytes(raw)
        damaged = _files(root)
        reconcile_unstarted(SimpleNamespace(jobs_dir=root.parent, _orders=repo), before["run"])
        assert repo.get_run_with_order(root.name) == before and _files(root) == damaged
    finally:
        for path, raw in zip(paths, originals):
            path.write_bytes(raw)


def _check_export_replica_refusals(repo, root, *, postexport=False):
    """Consistently rewritten closure metadata is not original stop accounting."""
    import copy
    import hashlib
    from types import SimpleNamespace

    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_failure_completion import (
        close_delivery_cancellation,
        close_delivery_failure,
    )
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files

    before, files = repo.get_run_with_order(root.name), _files(root)
    canceled = before["run"]["status"] == "canceled"
    close = close_delivery_cancellation if canceled else close_delivery_failure
    directory = root / ("tpe-delivery-cancellation-completion" if canceled else "tpe-delivery-failure-completion")
    if postexport:
        from dsnnml.service.linux_tpe_postexport import close_postexport_gap

        assert not canceled
        close = close_postexport_gap
        directory = root / "tpe-postexport-failure-completion"
    paths = [directory / name for name in ("entry.json", "run.json", "status.pending.json")]
    raw = [path.read_bytes() for path in paths]
    entry = json.loads(raw[0])
    changed = copy.deepcopy(entry)
    bill = changed["before_run"]["tpe_export_settlement"]
    bill["charged_seconds"] += 1
    bill["remaining_seconds"] -= 1
    ancestors = capture_delivery_authorities(repo, before)[:-1]
    original = (*ancestors, {"order": before["order"], "run": changed["before_run"]})
    changed["evidence"].update(charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
        bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), authority_sha256=hashlib.sha256(_bytes(original)).hexdigest())
    final = {**changed["before_run"], "status": before["run"]["status"],
             "finished_at": changed["finished_at"], "error": changed["error"]}
    try:
        for path, value in zip(paths, (changed, final, final)):
            path.write_bytes(_bytes(value))
        with repo._connect() as connection:
            repo._upsert_run(connection, final)
        damaged = _files(root)
        reconcile_unstarted(SimpleNamespace(jobs_dir=root.parent, _orders=repo), final)
        assert repo.get_run(root.name) == final and _files(root) == damaged
    finally:
        for path, value in zip(paths, raw):
            path.write_bytes(value)
        with repo._connect() as connection:
            repo._upsert_run(connection, before["run"])
    assert _files(root) == files
    receipt = json.loads((root / "tpe-export-supervised-exit.json").read_text())
    marker = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"] / "recorded.json"
    targets = [marker]
    if ((postexport or before["run"]["tpe_export_settlement"]["phase"] == "commit_uncertain")
            and before["run"]["tpe_export_settlement"]["artifacts"]):
        targets.append(root / before["run"]["tpe_export_settlement"]["artifacts"]["model"]["path"])
    for target in targets:
        original_target = target.read_bytes()

        class ChangeAtReplace:
            def raise_if_requested(self, point):
                if point == "tpe_failure_before_status_replace":
                    target.write_bytes(b"{}")

        try:
            with pytest.raises((ValueError, KeyError)):
                close(repo, root.parent, root.name, **{"reason" if canceled else "error": before["run"]["error"]},
                      cancellation_token=ChangeAtReplace())
            assert _files(root) == {**files, target.relative_to(root).as_posix(): b"{}"}
            assert repo.get_run_with_order(root.name) == before
        finally:
            target.write_bytes(original_target)
    assert _files(root) == files


def _selected_export_failure(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("owned supervised selection export failure")

    torch.onnx.export = fail
    return _selected_export(context)


def _selected_export_cancellation(context, reason="owned supervised selection export cancellation"):
    import torch

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation

    def cancel(*args, **kwargs):
        root = context.runtime.local_workspace()
        request_tpe_cancellation(ProductionOrderRepository(root.parent), root.parent, root.name, reason=reason)
        raise CancellationRequested(reason, "owned_onnx_export")

    torch.onnx.export = cancel
    return _selected_export(context)


def _selected_export_empty_cancellation(context):
    return _selected_export_cancellation(context, reason="")


def _selected_export_whitespace_cancellation(context):
    return _selected_export_cancellation(context, reason=" \t\n ")


def _selected_publication_cancellation(context):
    return _selected_publication_cancel_at(context, "tpe_before_publication_receipt")


def _selected_publication_during_files_cancellation(context):
    return _selected_publication_cancel_at(context, "cnn_publish")


def _selected_publication_after_files_cancellation(context):
    return _selected_publication_cancel_at(context, "cnn_after_publish")


def _selected_publication_rollback_failure(context):
    from dsnnml._paths import plain_path

    target = context.runtime.local_workspace() / "onnx/blackbox_step.onnx"
    unlink = Path.unlink

    def unavailable(path, *args, **kwargs):
        if plain_path(path) == plain_path(target):
            raise OSError("owned selected publication rollback cannot remove its partial model")
        return unlink(path, *args, **kwargs)

    Path.unlink = unavailable
    try:
        return _selected_publication_cancel_at(context, "cnn_publish")
    finally:
        Path.unlink = unlink


def _selected_publication_cancel_at(context, trigger):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_publication import _targets

    root = context.runtime.local_workspace()
    targets = [*_targets(root).values(), root / "card.json"]

    class StopPublication:
        count = 0

        def raise_if_requested(self, point):
            if point != trigger:
                return
            self.count += 1
            if trigger == "cnn_publish":
                if self.count != 2:
                    return
                assert targets[0].is_file() and not any(path.exists() for path in targets[1:])
            else:
                assert all(path.is_file() for path in targets)
            assert not (root / "tpe-publication.json").exists()
            reason = "owned supervised selection publication cancellation at " + point
            request_tpe_cancellation(ProductionOrderRepository(root.parent), root.parent, root.name, reason=reason)
            raise CancellationRequested(reason, point)

    context.cancellation_token = StopPublication()
    return _selected_publish(context)


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("outcome", ["success", "publication_failure", "export_failure", "export_canceled", "publication_canceled",
                                     "preexport_canceled", "bound_preexport_canceled", "prepublication_canceled", "postpublication_canceled",
                                     "publication_during_files_canceled", "publication_after_files_canceled", "publication_rollback_failure",
                                     "finalization_canceled", "finalization_failed"])
def test_supervised_selection_budget_reaches_completed_delivery(tmp_path, monkeypatch, kind, outcome):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
    from dsnnml.service.tpe_export_supervision import (
        TPEExportStopRecorder,
        settle_export_supervision,
    )
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_publication import (
        TPEPublicationStopRecorder,
        settle_publication_supervision,
    )
    from dsnnml.service.tpe_selection_supervision import (
        TPESelectionStopRecorder,
        load_selection_export_budget,
        prepare_selection_export_budget,
        settle_completed_selection,
    )
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    repo, root = _setup(tmp_path, timeout_seconds=300)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    ancestor = None
    if kind == "child":
        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        ancestor = root, repo.get_run_with_order(root.name), _files(root)
        root = _queued_child(repo, tmp_path, root.name, "selected-delivery")
        execute_training_retry(repo, tmp_path, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker, TPERegisteredRootStopRecorder(repo, request, order), 300, None)
    owner = TPESelectionStopRecorder(repo, request, order)
    dispatch._execute(request, _returned_selection, owner, owner.baseline["source"]["remaining_seconds"], None)
    selected = repo.get_run(root.name)["tpe_delivery_reservation"]
    bill, _ = settle_completed_selection(repo, request, order)
    if outcome in {"preexport_canceled", "bound_preexport_canceled"}:
        budget = prepare_selection_export_budget(repo, request, order)[0] if outcome == "bound_preexport_canceled" else None
        _check_selected_preexport_cancellation(repo, request, order, bill, budget=budget)
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    budget, _ = prepare_selection_export_budget(repo, request, order)
    originals = _files(root)
    # The prepared budget alone must not let a direct worker bypass its owner.
    from dsnnml.service.order_repository import OrderConflictError
    from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery

    with pytest.raises(OrderConflictError, match="selection"):
        execute_reserved_tpe_delivery(repo, root.parent, root.name)
    assert _files(root) == originals
    owner = TPEExportStopRecorder(repo, request, order, selected)
    if outcome in {"export_failure", "export_canceled"}:
        from dsnnml.domain.cancellation import CancellationRequested
        from dsnnml.service.node_worker import NodeWorkerError

        with pytest.raises(CancellationRequested if outcome == "export_canceled" else NodeWorkerError):
            worker = _selected_export_cancellation if outcome == "export_canceled" else _selected_export_failure
            dispatch._execute(request, worker, owner, budget["remaining_seconds"], None)
        assert owner.recorded
        failed_bill, _ = settle_export_supervision(repo, request, order)
        assert failed_bill["phase"] == ("canceled" if outcome == "export_canceled" else "failed")
        assert failed_bill["charged_seconds"] == pytest.approx(
            bill["charged_seconds"] + failed_bill["execution_seconds_upper_bound"])
        assert any((root / "tpe-delivery").rglob("*.pt"))
        assert not any(key in repo.get_run(root.name) for key in ("tpe_publication", "tpe_publication_settlement"))
        assert load_selection_export_budget(repo, request, order) == budget
        if outcome == "export_canceled":
            _check_selected_cancellation(repo, request, order, budget, failed_bill)
        else:
            _check_selected_delivery_recovery(repo, request, order, budget, failed_bill, stage="export")
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    dispatch._execute(request, _selected_export, owner, budget["remaining_seconds"], None)
    export_bill, _ = settle_export_supervision(repo, request, order)
    assert export_bill["charged_seconds"] == pytest.approx(
        bill["charged_seconds"] + export_bill["execution_seconds_upper_bound"])
    assert export_bill["reserved_epochs"] == bill["reserved_epochs"]
    assert load_selection_export_budget(repo, request, order) == budget
    if outcome == "prepublication_canceled":
        _check_selected_publication_gap_cancellation(repo, request, order, budget, export_bill)
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    owner = TPEPublicationStopRecorder(repo, request, order, export_bill)
    if outcome in {"publication_failure", "publication_canceled", "publication_during_files_canceled",
                   "publication_after_files_canceled", "publication_rollback_failure"}:
        from dsnnml.domain.cancellation import CancellationRequested
        from dsnnml.service.node_worker import NodeWorkerError

        canceled = outcome not in {"publication_failure", "publication_rollback_failure"}
        export_files = _files(root / "tpe-delivery")
        with pytest.raises(CancellationRequested if canceled else NodeWorkerError):
            worker = {"publication_failure": _selected_publication_failure,
                      "publication_canceled": _selected_publication_cancellation,
                      "publication_during_files_canceled": _selected_publication_during_files_cancellation,
                      "publication_after_files_canceled": _selected_publication_after_files_cancellation,
                      "publication_rollback_failure": _selected_publication_rollback_failure}[outcome]
            dispatch._execute(request, worker, owner, export_bill["remaining_seconds"], None)
        assert owner.recorded
        failed_bill, _ = settle_publication_supervision(repo, request, order, mode="canceled" if canceled else "failed")
        assert failed_bill["phase"] == ("canceled" if canceled else "failed")
        assert failed_bill["charged_seconds"] > export_bill["charged_seconds"]
        if canceled:
            from dsnnml.service.tpe_publication import _targets, load_published_tpe_delivery

            assert repo.get_run(root.name)["tpe_publication"]["artifacts_may_exist"] is True
            assert not (root / "tpe-publication.json").exists()
            targets = [*_targets(root).values(), root / "card.json"]
            retained = outcome == "publication_canceled"
            assert all(path.exists() == retained for path in targets)
            partials = {path: path.read_bytes() for path in targets if path.exists()}
            before, files = repo.get_run_with_order(root.name), _files(root)
            for read in (load_published_tpe_delivery, complete_tpe_run):
                with pytest.raises(ValueError):
                    read(repo, root.parent, root.name)
                assert repo.get_run_with_order(root.name) == before and _files(root) == files
            _check_selected_cancellation(repo, request, order, budget, failed_bill, stage="publication")
            assert all(path.read_bytes() == raw for path, raw in partials.items())
            assert all(path.exists() == retained for path in targets)
            assert _files(root / "tpe-delivery") == export_files
        else:
            retained = None
            if outcome == "publication_rollback_failure":
                from dsnnml.service.tpe_failure_completion import close_delivery_cancellation

                run = repo.get_run(root.name)
                assert run["tpe_publication"]["error_type"] == "_PublicationRollbackError"
                assert run["tpe_publication"]["artifacts_may_exist"] is True
                recovery = list(root.glob(".cnn-delivery-*/recovery.json"))
                assert len(recovery) == 1
                model = root / "onnx/blackbox_step.onnx"
                records = json.loads(recovery[0].read_text(encoding="utf-8"))["unrestored_files"]
                assert any(Path(item["destination"]) == model and item["backup"] is None for item in records)
                assert model.is_file() and not (root / "tpe-publication.json").exists()
                retained = recovery[0].parent, _files(recovery[0].parent), model.read_bytes()
                before, files = repo.get_run_with_order(root.name), _files(root)
                for operation in (
                        lambda: close_delivery_cancellation(repo, root.parent, root.name, reason="not cleanly canceled"),
                        lambda: complete_tpe_run(repo, root.parent, root.name)):
                    with pytest.raises(ValueError):
                        operation()
                    assert repo.get_run_with_order(root.name) == before and _files(root) == files
            _check_selected_delivery_recovery(repo, request, order, budget, failed_bill)
            if retained is not None:
                directory, files, model_bytes = retained
                assert _files(directory) == files and (root / "onnx/blackbox_step.onnx").read_bytes() == model_bytes
                assert _files(root / "tpe-delivery") == export_files
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    dispatch._execute(request, _selected_publish, owner, export_bill["remaining_seconds"], None)
    publication_bill, _ = settle_publication_supervision(repo, request, order)
    if outcome in {"finalization_canceled", "finalization_failed"}:
        _check_selected_finalization_cancellation(repo, request, order, budget, publication_bill,
                                                  canceled=outcome == "finalization_canceled")
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    if outcome == "postpublication_canceled":
        _check_selected_publication_gap_cancellation(repo, request, order, budget, publication_bill, after=True)
        if ancestor is not None:
            path, state, files = ancestor
            assert repo.get_run_with_order(path.name) == state and _files(path) == files
        return
    complete_tpe_run(repo, root.parent, root.name)
    final = load_completed_tpe_run(repo, root.parent, root.name)["run"]
    assert final["status"] == "succeeded" and final["tpe_selection_settlement"] == bill
    assert final["tpe_finalization"]["reserved_epochs"] == (2 if kind == "root" else 3)
    assert final["tpe_finalization"]["charged_seconds"] > export_bill["charged_seconds"]
    assert sum(final["tpe_finalization"][key] for key in ("charged_seconds", "remaining_seconds")) == pytest.approx(300)
    assert load_selection_export_budget(repo, request, order) == budget
    after = _files(root)
    assert all(after[name] == raw for name, raw in originals.items())
    _check_completed_selection_budget_refusals(repo, request, order, selected)
    from dsnnml.service.tpe_stage_cancellation import close_postpublication_cancellation

    before, files = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(ValueError):
        close_postpublication_cancellation(repo, root.parent, root.name, reason="too late after committed success")
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    if ancestor is not None:
        path, state, files = ancestor
        assert repo.get_run_with_order(path.name) == state and _files(path) == files


def _check_selected_finalization_cancellation(repo, request, order, budget, bill, *, canceled=True):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        complete_tpe_run,
        load_completed_tpe_run,
    )
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from dsnnml.service.tpe_stage_cancellation import close_postpublication_cancellation
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    published = _files(root)
    phase = "canceled" if canceled else "failed"

    class CancelBeforeCommit:
        reached = False

        def raise_if_requested(self, point):
            if point == "tpe_completion_before_commit":
                self.reached = True
                if canceled:
                    raise CancellationRequested("cancel before success commit", point)
                raise OSError("injected final success commit I/O failure")

    token = CancelBeforeCommit()
    with pytest.raises(CancellationRequested if canceled else OSError):
        complete_tpe_run(repo, root.parent, root.name, cancellation_token=token)
    assert token.reached
    before, files = repo.get_run_with_order(root.name), _files(root)
    cost = before["run"]["tpe_finalization"]
    assert before["run"]["status"] == "running" and "tpe_completion" not in before["run"]
    assert cost["phase"] == phase and cost["files_may_exist"] is True
    assert set(cost["partial_files"]) == {"card.json", "entry.json", "run.json"}
    assert cost["reserved_epochs"] == bill["reserved_epochs"]
    assert cost["charged_seconds"] > bill["charged_seconds"]
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    for operation in (
            lambda: close_postpublication_cancellation(repo, root.parent, root.name, reason="not an unstarted gap"),
            lambda: complete_tpe_run(repo, root.parent, root.name),
            lambda: load_completed_tpe_run(repo, root.parent, root.name)):
        with pytest.raises(ValueError):
            operation()
        assert repo.get_run_with_order(root.name) == before and _files(root) == files
    reason = "owned selected finalization " + phase
    def close(repo, jobs, key, *, reason, cancellation_token=None):
        return close_tpe_finalization_failure(repo, jobs, key, error=reason, cancellation_token=cancellation_token)

    _check_selected_closure_transaction(repo, root, reason, canceled=True, close_cancellation=close)
    final, reused = close_tpe_finalization_failure(repo, root.parent, root.name, error=reason)
    assert reused and final["status"] == phase
    assert final["tpe_finalization"] == cost and final["tpe_publication_settlement"] == bill
    assert close_tpe_finalization_failure(repo, root.parent, root.name, error=reason) == (final, True)
    assert load_selection_export_budget(repo, request, order) == budget
    _check_closed_selection_refusals(repo, request, order, directory="tpe-finalization-failure-completion",
        inspect=lambda: close_tpe_finalization_failure(repo, root.parent, root.name, error=reason))
    state = repo.get_run_with_order(root.name)
    for path in (root / "tpe-completion/card.json", root / "tpe-publication.json", root / "cnn/cnn_field.pt"):
        raw = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            damaged = _files(root)
            with pytest.raises(ValueError):
                close_tpe_finalization_failure(repo, root.parent, root.name, error=reason)
            assert _files(root) == damaged and repo.get_run_with_order(root.name) == state
        finally:
            path.write_bytes(raw)
    after = _files(root)
    for name, raw in {**published, **files}.items():
        if str(name).replace("\\", "/") != "status.json":
            assert after[name] == raw
    state, files = repo.get_run_with_order(root.name), _files(root)
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == phase
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "finalization-private"})
        if canceled:
            assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        else:
            assert response.status_code == 503
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
    assert repo.get_run_with_order(root.name) == state and _files(root) == files
    if not canceled:
        _recover_selected_finalization(repo, root, cost)


def _recover_selected_finalization(repo, root, cost):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_delivery_dispatch as delivery
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify

    original, files = repo.get_run_with_order(root.name), _files(root)
    target = _queued_child(repo, root.parent, root.name, "selected-finalization-recovery")
    evidence = inspect_delivery_recovery(repo, root.parent, root.name, target.name)
    assert evidence["bill_kind"] == "finalization" and not evidence["training_performed"]
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert evidence[key] == cost[key]
    with pytest.MonkeyPatch.context() as patch:
        for name, worker in (("verification", _verify), ("preparation", _prepare),
                             ("export", _export), ("publication", _publish)):
            patch.setattr(delivery, "_" + name + "_worker", worker)
        final = execute_tpe_lifecycle(repo, root.parent, target.name)
    assert final["status"] == "succeeded" and final["attempt"] == original["run"]["attempt"] + 1
    assert load_completed_tpe_run(repo, root.parent, target.name)["run"] == final
    final_cost = final["tpe_finalization"]
    assert final_cost["charged_seconds"] > cost["charged_seconds"]
    assert final_cost["charged_seconds"] + final_cost["remaining_seconds"] == pytest.approx(300)
    assert final_cost["reserved_epochs"] == cost["reserved_epochs"]
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        for key, status in ((root.name, "failed"), (target.name, "succeeded")):
            response = client.get("/jobs/" + key)
            assert response.status_code == 200 and response.json()["status"] == status
        assert client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                           json={"idempotency_key": "finalization-still-private"}).status_code == 503
    assert repo.get_run_with_order(root.name) == original and _files(root) == files


def _check_selected_delivery_recovery(repo, request, order, budget, failed_bill, *, stage="publication"):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_delivery_dispatch as delivery
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_delivery_failure import inspect_closed_delivery_failure
    from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
    from dsnnml.service.tpe_failure_completion import close_delivery_failure
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify

    root = request.runtime.local_workspace()
    reason = "owned supervised selection " + stage + " failure"
    _check_selected_closure_transaction(repo, root, reason)
    closed, reused = close_delivery_failure(repo, root.parent, root.name, error=reason)
    assert reused and closed["status"] == "failed"  # Reuse only the rolled-back immutable intent.
    assert close_delivery_failure(repo, root.parent, root.name, error=reason) == (closed, True)
    assert load_selection_export_budget(repo, request, order) == budget
    proof = inspect_closed_delivery_failure(repo, root.parent, root.name)
    assert proof["bill_field"] == "tpe_" + stage + "_settlement"
    assert proof["charged_seconds"] == failed_bill["charged_seconds"]
    _check_closed_selection_refusals(repo, request, order)
    original, files = repo.get_run_with_order(root.name), _files(root)
    target = _queued_child(repo, root.parent, root.name, "selected-publication-recovery")
    evidence = inspect_delivery_recovery(repo, root.parent, root.name, target.name)
    assert evidence["bill_kind"] == stage and not evidence["training_performed"]
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert evidence[key] == failed_bill[key]
    with pytest.MonkeyPatch.context() as patch:
        for name, worker in (("verification", _verify), ("preparation", _prepare),
                             ("export", _export), ("publication", _publish)):
            patch.setattr(delivery, "_" + name + "_worker", worker)
        final = execute_tpe_lifecycle(repo, root.parent, target.name)
    assert final["status"] == "succeeded" and final["attempt"] == closed["attempt"] + 1
    assert load_completed_tpe_run(repo, root.parent, target.name)["run"] == final
    cost = final["tpe_finalization"]
    assert cost["charged_seconds"] > failed_bill["charged_seconds"]
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert cost["reserved_epochs"] == failed_bill["reserved_epochs"]
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        for identifier, status in ((root.name, "failed"), (target.name, "succeeded")):
            response = client.get("/jobs/" + identifier)
            assert response.status_code == 200 and response.json()["status"] == status
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "still-private"})
        assert response.status_code == 503
    assert repo.get_run_with_order(root.name) == original and _files(root) == files


def _check_selected_cancellation(repo, request, order, budget, bill, *, stage="export"):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_delivery_failure import inspect_closed_delivery_cancellation
    from dsnnml.service.tpe_failure_completion import (
        close_delivery_cancellation,
        close_delivery_failure,
    )
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    reason = "owned supervised selection " + stage + " cancellation"
    before, files = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(ValueError):
        close_delivery_failure(repo, root.parent, root.name, error=reason)
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    _check_selected_closure_transaction(repo, root, reason, canceled=True)
    closed, reused = close_delivery_cancellation(repo, root.parent, root.name, reason=reason)
    assert reused and closed["status"] == "canceled"
    assert close_delivery_cancellation(repo, root.parent, root.name, reason=reason) == (closed, True)
    proof = inspect_closed_delivery_cancellation(repo, root.parent, root.name)
    assert proof["phase"] == "canceled" and proof["bill_field"] == "tpe_" + stage + "_settlement"
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert proof[key] == bill[key]
    assert load_selection_export_budget(repo, request, order) == budget
    _check_closed_selection_refusals(repo, request, order, directory="tpe-delivery-cancellation-completion")
    original, files = repo.get_run_with_order(root.name), _files(root)
    child = {**closed, "job_id": "canceled-source-retry", "source_job_id": root.name, "status": "pending"}
    with pytest.raises(ValueError, match="same failed source"):
        repo.reserve_retry(source=original, initial_run=child)
    assert repo.get_run(child["job_id"]) is None
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "still-private"})
        assert response.status_code == 409  # Canceled sources are refused before the Linux runtime gate.
        assert response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        if stage == "publication":
            for endpoint in ("card", "model"):
                assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
    assert repo.get_run_with_order(root.name) == original and _files(root) == files


def _check_selected_preexport_cancellation(repo, request, order, bill, *, budget=None):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from dsnnml.service.tpe_stage_cancellation import (
        close_preexport_cancellation,
        inspect_closed_preexport_cancellation,
        inspect_preexport_cancellation,
    )
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    budget_path = root / "tpe-selection-export-budget.json"
    original_budget = budget_path.read_bytes() if budget is not None else None
    reason = "owned selected preexport cancellation"
    request_tpe_cancellation(repo, root.parent, root.name, reason=reason)
    proof = inspect_preexport_cancellation(repo, root.parent, root.name)
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert proof[key] == bill[key]  # Never refund the original supervisor's full elapsed cost.
    assert proof["previous_phase"] == "selected" and proof["next_stage_started"] is False
    _check_selected_closure_transaction(repo, root, reason, canceled=True, close_cancellation=close_preexport_cancellation)
    closed, reused = close_preexport_cancellation(repo, root.parent, root.name, reason=reason)
    assert reused and closed["status"] == "canceled"
    assert close_preexport_cancellation(repo, root.parent, root.name, reason=reason) == (closed, True)

    def inspect():
        return inspect_closed_preexport_cancellation(repo, root.parent, root.name)

    historical = inspect()
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert historical[key] == proof[key]
    if budget is not None:
        assert load_selection_export_budget(repo, request, order) == budget
        assert budget_path.read_bytes() == original_budget
        from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery
        from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
        from dsnnml.service.tpe_selection_supervision import prepare_selection_export_budget

        state, files = repo.get_run_with_order(root.name), _files(root)
        for operation in (
                lambda: prepare_selection_export_budget(repo, request, order),
                lambda: TPEExportStopRecorder(repo, request, order, closed["tpe_delivery_reservation"]).arm(),
                lambda: execute_reserved_tpe_delivery(repo, root.parent, root.name)):
            with pytest.raises(ValueError):
                operation()
            assert _files(root) == files and repo.get_run_with_order(root.name) == state
        try:
            budget_path.write_bytes(b"{}")
            damaged = _files(root)
            with pytest.raises(ValueError):
                load_selection_export_budget(repo, request, order)
            assert _files(root) == damaged and repo.get_run_with_order(root.name) == state
        finally:
            budget_path.write_bytes(original_budget)
        assert _files(root) == files
    _check_closed_selection_refusals(repo, request, order,
        directory="tpe-preexport-cancellation-completion", inspect=inspect)
    assert not any((root / name).exists() for name in
                   ("tpe-export-supervision-start.json", "tpe-delivery", "tpe-publication.json", "onnx"))
    original, files = repo.get_run_with_order(root.name), _files(root)
    child = {**closed, "job_id": "preexport-canceled-retry", "source_job_id": root.name, "status": "pending"}
    with pytest.raises(ValueError, match="same failed source"):
        repo.reserve_retry(source=original, initial_run=child)
    assert repo.get_run(child["job_id"]) is None
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "still-private"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run_with_order(root.name) == original and _files(root) == files


def _check_selected_publication_gap_cancellation(repo, request, order, budget, bill, *, after=False):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_completion import complete_tpe_run
    from dsnnml.service.tpe_publication import TPEPublicationStopRecorder, publish_tpe_delivery
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from dsnnml.service.tpe_stage_cancellation import (
        close_postpublication_cancellation,
        close_prepublication_cancellation,
        inspect_closed_postpublication_cancellation,
        inspect_closed_prepublication_cancellation,
        inspect_postpublication_cancellation,
        inspect_prepublication_cancellation,
    )
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    exports = _files(root / "tpe-delivery")
    stage = "postpublication" if after else "prepublication"
    close = close_postpublication_cancellation if after else close_prepublication_cancellation
    inspect = inspect_postpublication_cancellation if after else inspect_prepublication_cancellation
    inspect_closed = inspect_closed_postpublication_cancellation if after else inspect_closed_prepublication_cancellation
    bill_field = "tpe_publication_settlement" if after else "tpe_export_settlement"
    artifacts = {name: (root / name).read_bytes() for name in
                 ("onnx/blackbox_step.onnx", "cnn/cnn_field.pt", "card.json", "tpe-publication.json")} if after else {}
    export_bill = repo.get_run(root.name)["tpe_export_settlement"]
    reason = "owned selection " + stage + " cancellation"
    request_tpe_cancellation(repo, root.parent, root.name, reason=reason)
    proof = inspect(repo, root.parent, root.name)
    assert proof["previous_phase"] == ("published" if after else "exported") and proof["next_stage_started"] is False
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert proof[key] == bill[key]
    _check_selected_closure_transaction(repo, root, reason, canceled=True, close_cancellation=close)
    closed, reused = close(repo, root.parent, root.name, reason=reason)
    assert reused and closed["status"] == "canceled"
    assert close(repo, root.parent, root.name, reason=reason) == (closed, True)
    historical = inspect_closed(repo, root.parent, root.name)
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert historical[key] == bill[key]
    assert closed[bill_field] == bill and load_selection_export_budget(repo, request, order) == budget
    _check_closed_selection_refusals(repo, request, order, directory="tpe-" + stage + "-cancellation-completion")
    assert _files(root / "tpe-delivery") == exports
    if after:
        assert closed["tpe_publication"]["phase"] == "published"
        assert all((root / name).read_bytes() == raw for name, raw in artifacts.items())
        assert not (root / "tpe-completion").exists() and "tpe_finalization" not in closed
        state, files = repo.get_run_with_order(root.name), _files(root)
        for name in (*artifacts, "tpe-publication-supervised-exit.json"):
            path = root / name
            original = path.read_bytes()
            try:
                path.write_bytes(b"{}")
                damaged = _files(root)
                with pytest.raises(ValueError):
                    inspect_closed(repo, root.parent, root.name)
                assert _files(root) == damaged and repo.get_run_with_order(root.name) == state
            finally:
                path.write_bytes(original)
        assert _files(root) == files
    else:
        assert not any((root / name).exists() for name in
            ("tpe-publication-supervision-start.json", "tpe-publication-supervised-exit.json", "tpe-publication.json", "card.json"))
    original, files = repo.get_run_with_order(root.name), _files(root)
    for operation in (
            lambda: TPEPublicationStopRecorder(repo, request, order, export_bill).arm(),
            lambda: publish_tpe_delivery(repo, root.parent, root.name),
            lambda: complete_tpe_run(repo, root.parent, root.name)):
        with pytest.raises(ValueError):
            operation()
        assert repo.get_run_with_order(root.name) == original and _files(root) == files
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "gap-still-private"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
    assert repo.get_run_with_order(root.name) == original and _files(root) == files


def _check_selected_closure_transaction(repo, root, reason, *, canceled=False, close_cancellation=None, close_failure=None):
    from dsnnml.service.tpe_failure_completion import (
        close_delivery_cancellation,
        close_delivery_failure,
    )

    before = repo.get_run_with_order(root.name)
    receipt = root / "tpe-selection-exit.json"
    original, replica = receipt.read_bytes(), (root / "status.json").read_bytes()

    class ChangeAtCommit:
        changed = False

        def raise_if_requested(self, point):
            if point == "tpe_failure_before_commit":
                receipt.write_bytes(b"{}")
                self.changed = True

    token = ChangeAtCommit()
    try:
        with pytest.raises(ValueError):
            if canceled:
                close = close_cancellation or close_delivery_cancellation
                close(repo, root.parent, root.name, reason=reason, cancellation_token=token)
            else:
                (close_failure or close_delivery_failure)(repo, root.parent, root.name,
                                                          error=reason, cancellation_token=token)
        assert token.changed
        assert receipt.read_bytes() == b"{}"  # No silent evidence repair.
        assert repo.get_run_with_order(root.name) == before
        assert (root / "status.json").read_bytes() == replica
    finally:
        receipt.write_bytes(original)  # Restore only this test's injected damage.


def _check_closed_selection_refusals(repo, request, order, *, directory="tpe-delivery-failure-completion", inspect=None):
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    before, files = repo.get_run_with_order(root.name), _files(root)
    entry_path = root / directory / "entry.json"
    entry = json.loads(entry_path.read_bytes())
    mutations = [(entry_path, _bytes({**entry, "evidence": {**entry["evidence"], "authority_sha256": "0" * 64}})),
                 (entry_path, _bytes({**entry, "evidence": {**entry["evidence"], "bill_sha256": "0" * 64}})),
                 *[(root / name, b"{}") for name in (directory + "/run.json",
                     "status.json", "tpe-selection-exit.json")]]
    for path, changed in mutations:
        original = path.read_bytes()
        try:
            path.write_bytes(changed)
            damaged = _files(root)
            with pytest.raises(ValueError):
                if inspect is None:
                    load_selection_export_budget(repo, request, order)
                else:
                    inspect()
            assert _files(root) == damaged and repo.get_run_with_order(root.name) == before
        finally:
            path.write_bytes(original)
    assert _files(root) == files


def _check_completed_selection_budget_refusals(repo, request, order, selected):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    before, files = repo.get_run_with_order(root.name), _files(root)
    budget_path = root / "tpe-selection-export-budget.json"
    original_budget = budget_path.read_bytes()
    budget = json.loads(original_budget)
    stage = next(path.parent for path in (root / ".linux-tpe-stages").glob("*/recorded.json")
                 if json.loads(path.read_text())["receipt_name"] == "tpe-selection-exit.json")
    response_path = stage / "response.json"
    original_response = response_path.read_bytes()
    mutations = ((budget_path, _bytes({**budget, "charged_seconds": selected["charged_seconds"],
                   "remaining_seconds": selected["remaining_seconds"]}), original_budget),
                 (response_path, b"{}", original_response))
    for path, changed, original in mutations:
        try:
            path.write_bytes(changed)
            damaged = _files(root)
            with pytest.raises((ValueError, NodeWorkerError)):
                load_selection_export_budget(repo, request, order)
            assert _files(root) == damaged and repo.get_run_with_order(root.name) == before
        finally:
            path.write_bytes(original)
    unknown = root / ".linux-tpe-stages/unrecognized-stage"
    unknown.mkdir()
    try:
        with pytest.raises(ValueError):
            load_selection_export_budget(repo, request, order)
        assert unknown.is_dir() and not any(unknown.iterdir())
    finally:
        unknown.rmdir()
    assert load_selection_export_budget(repo, request, order) == budget
    assert _files(root) == files and repo.get_run_with_order(root.name) == before


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("late_cancel", [True, False])
def test_returned_selection_accounts_original_stop_without_changing_result(tmp_path, monkeypatch, kind, late_cancel):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_selection_supervision import (
        TPESelectionStopRecorder,
        inspect_completed_selection,
        inspect_interrupted_selection,
        inspect_selection_stopped,
        prepare_selection_export_budget,
        settle_completed_selection,
    )
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    repo, root = _setup(tmp_path, timeout_seconds=300)
    if kind == "child":
        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
            assert execute_tpe_lifecycle(repo, tmp_path, root.name)["status"] == "failed"
        root = _queued_child(repo, tmp_path, root.name, "normal-selection")
        execute_training_retry(repo, tmp_path, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker, TPERegisteredRootStopRecorder(repo, request, order), 300, None)
    owner = TPESelectionStopRecorder(repo, request, order)
    dispatch._execute(request, _returned_selection, owner, owner.baseline["source"]["remaining_seconds"], None)
    before = repo.get_run_with_order(root.name)
    selected = before["run"]["tpe_delivery_reservation"]
    assert selected["phase"] == "reserved"
    _assert_supervised_selection_cannot_use_old_export(repo, request, order, selected)
    stopped = inspect_selection_stopped(repo, request, order)
    assert stopped["exitcode"] == 0 and not stopped["timed_out"]
    with pytest.raises(ValueError):
        inspect_interrupted_selection(repo, request, order)
    report = inspect_completed_selection(repo, request, order)
    with pytest.raises(ValueError):
        prepare_selection_export_budget(repo, request, order)
    assert not (root / "tpe-selection-export-budget.json").exists()
    assert report["phase"] == "selected" and not report["settlement_performed"]
    assert not report["recovery_authorized"] and not report["time_budget_exhausted"]
    assert report["charged_seconds"] == pytest.approx(
        owner.baseline["source"]["charged_seconds"] + stopped["elapsed_seconds_upper_bound"])
    assert report["charged_seconds"] >= selected["charged_seconds"]
    assert report["charged_seconds"] + report["remaining_seconds"] == pytest.approx(300)
    assert report["reserved_epochs"] == (2 if kind == "root" else 3)
    marker = root / "tpe-export-supervision-start.json"
    try:
        with pytest.raises(ValueError):
            settle_completed_selection(repo, request, order, _precommit_check=lambda: marker.write_text("{}"))
        assert repo.get_run_with_order(root.name) == before
    finally:
        marker.unlink(missing_ok=True)
    # A late cancellation must not erase already consumed supervised cost.
    if late_cancel:
        request_tpe_cancellation(repo, tmp_path, root.name, reason="stop after selected worker returns")
    original = _files(root)
    bill, reused = settle_completed_selection(repo, request, order)
    assert not reused and bill == {**report, "settlement_performed": True}
    assert settle_completed_selection(repo, request, order) == (bill, True)
    assert inspect_completed_selection(repo, request, order) == bill
    assert inspect_selection_stopped(repo, request, order) == stopped
    assert repo.get_run(root.name) == {**before["run"], "tpe_selection_settlement": bill}
    assert _files(root) == original and not (root / "tpe-delivery").exists()
    _assert_supervised_selection_cannot_use_old_export(repo, request, order, selected)
    stage = next(path.parent for path in (root / ".linux-tpe-stages").glob("*/recorded.json")
                 if json.loads(path.read_text())["receipt_name"] == "tpe-selection-exit.json")
    for path in (stage / "response.json", root / "tpe-selection-exit.json"):
        raw = path.read_bytes()
        try:
            path.write_text("{}")
            damaged = _files(root)
            with pytest.raises((ValueError, KeyError, NodeWorkerError)):
                inspect_completed_selection(repo, request, order)
            assert _files(root) == damaged and repo.get_run(root.name)["tpe_selection_settlement"] == bill
        finally:
            path.write_bytes(raw)
    assert inspect_completed_selection(repo, request, order) == bill and _files(root) == original
    if late_cancel:
        with pytest.raises(ValueError, match="cancel"):
            prepare_selection_export_budget(repo, request, order)
        assert _files(root) == original
    else:
        _check_selection_export_budget(repo, request, order, bill, selected)


def _check_selection_export_budget(repo, request, order, bill, selected):
    import hashlib

    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_selection_supervision import (
        inspect_selection_export_budget,
        load_selection_export_budget,
        prepare_selection_export_budget,
    )
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    original = _files(root)
    before = repo.get_run_with_order(root.name)
    budget = inspect_selection_export_budget(repo, request, order)
    assert not budget["export_authorized"]
    assert budget["selection_bill_sha256"] == hashlib.sha256(_bytes(bill)).hexdigest()
    assert budget["reservation_sha256"] == hashlib.sha256(_bytes(selected)).hexdigest()
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert budget[key] == bill[key]
    assert budget["charged_seconds"] >= selected["charged_seconds"]
    marker = root / "tpe-export-supervision-start.json"
    path = root / "tpe-selection-export-budget.json"
    try:
        with pytest.raises(ValueError):
            prepare_selection_export_budget(repo, request, order, _precommit_check=lambda: marker.write_text("{}"))
        assert not path.exists()
    finally:
        marker.unlink(missing_ok=True)
    assert _files(root) == original and repo.get_run_with_order(root.name) == before
    assert prepare_selection_export_budget(repo, request, order) == (budget, False)
    assert prepare_selection_export_budget(repo, request, order) == (budget, True)
    assert load_selection_export_budget(repo, request, order) == budget
    after = _files(root)
    assert set(after) - set(original) == {path.name}
    assert all(after[name] == raw for name, raw in original.items())
    raw = path.read_bytes()
    try:
        path.write_text("{}")
        damaged = _files(root)
        with pytest.raises(ValueError):
            load_selection_export_budget(repo, request, order)
        with pytest.raises(ValueError):
            prepare_selection_export_budget(repo, request, order)
        assert _files(root) == damaged
    finally:
        path.write_bytes(raw)
    request_tpe_cancellation(repo, root.parent, root.name, reason="cancel after budget binding")
    canceled_files = _files(root)
    with pytest.raises(ValueError, match="cancel"):
        prepare_selection_export_budget(repo, request, order)
    assert load_selection_export_budget(repo, request, order) == budget  # Reading is not dispatch.
    assert _files(root) == canceled_files and repo.get_run_with_order(root.name) == before
    _assert_supervised_selection_cannot_use_old_export(repo, request, order, selected)


def _assert_supervised_selection_cannot_use_old_export(repo, request, order, selected):
    from dsnnml.service.order_repository import OrderConflictError
    from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery
    from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    before = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(ValueError, match="selection"):
        TPEExportStopRecorder(repo, request, order, selected).arm()
    with pytest.raises(OrderConflictError, match="selection"):
        execute_reserved_tpe_delivery(repo, root.parent, root.name)
    assert (repo.get_run_with_order(root.name), _files(root)) == before


@pytest.mark.parametrize("kind", ["root", "child"])
@pytest.mark.parametrize("window", ["owner_exit", "before_commit", "before_status_replace"])
@pytest.mark.parametrize("outcome", ["interrupted", "failed", "canceled"])
def test_service_restart_consumes_original_selection_stop(tmp_path, monkeypatch, kind, window, outcome):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from dsnnml.service.tpe_selection_supervision import (
        _request_for,
        close_selection_failure,
        inspect_closed_selection_failure,
        settle_interrupted_selection,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_queue import _StopAt

    terminal = "canceled" if outcome == "canceled" else "failed"
    owner = multiprocessing.get_context("spawn").Process(target=_selection_owner, args=(str(tmp_path), kind, outcome))
    owner.start()
    try:
        _await(lambda: (tmp_path / "selection-run.json").exists(), limit=120)
        root = tmp_path / json.loads((tmp_path / "selection-run.json").read_text())
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        repo = ProductionOrderRepository(tmp_path)
        before, original = repo.get_run(root.name), _files(root)
        assert before["status"] == "running" and "tpe_selection_settlement" not in before
        ancestor = None
        if kind == "child":
            source = tmp_path / before["source_job_id"]
            ancestor = source, repo.get_run_with_order(source.name), _files(source)
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        reconcile_unstarted(manager, before)  # Live original owner cannot be taken over.
        assert repo.get_run(root.name) == before and _files(root) == original
        owner.kill()
        owner.join(5)
        assert owner.exitcode is not None

        def stopped():
            receipt_path = root / "tpe-selection-exit.json"
            if not receipt_path.exists():
                return False
            receipt = json.loads(receipt_path.read_text())
            stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
            guardian = json.loads((stage / "binding.json").read_text())["guardian"]
            return ((stage / "recorded.json").exists()
                    and observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")

        _await(stopped)
        preserved = _files(root)
        if window != "owner_exit":
            order = repo.get_run_with_order(root.name)["order"]
            settle_interrupted_selection(repo, _request_for(root, order), order)
            with pytest.raises(CancellationRequested):
                close_selection_failure(repo, tmp_path, root.name, error="original interrupted selection close",
                                        cancellation_token=_StopAt("tpe_failure_" + window))
            assert repo.get_run(root.name)["status"] == (terminal if window == "before_status_replace" else "running")
            assert (root / "status.json").read_bytes() == preserved["status.json"]
            intent = (root / "tpe-selection-failure-completion/entry.json").read_bytes()
        receipt = json.loads((root / "tpe-selection-exit.json").read_text())
        stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
        faults = [(stage / "recorded.json", None), (stage / "stopped.json", None),
                  (root / "tpe-selection-baseline.json", b"{}"), (root / "tpe-selection-exit.json", b"{}")]
        if outcome != "interrupted":
            faults.extend([(stage / "response.json", None), (stage / "response.json", b"{}")])
        if outcome == "canceled":
            faults.append((root / "cancel-request.json", None))
        for path, damage in faults:
            raw = path.read_bytes()
            try:
                if damage is None:
                    path.unlink()
                else:
                    path.write_bytes(damage)
                state, files = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == files
            finally:
                path.write_bytes(raw)
        from dsnnml.service import linux_tpe_reconcile as reconciliation

        for observed in ("running", "unknown"):
            with monkeypatch.context() as patch:
                patch.setattr(reconciliation, "observe_pod_process", lambda *args, **kwargs: {"status": observed})
                state, files = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == files
        if ancestor is not None:
            path, record, files = ancestor
            try:
                repo.upsert_run({**record["run"], "owned_test_change": True})
                state, current = repo.get_run_with_order(root.name), _files(root)
                reconcile_unstarted(manager, state["run"])
                assert repo.get_run_with_order(root.name) == state and _files(root) == current
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, record["run"])
            assert _files(path) == files
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == terminal
            assert (root / "status.json").read_bytes() == _bytes(repo.get_run(root.name))
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "selection-restart"})
            assert response.status_code == (409 if outcome == "canceled" else 503)
            assert response.json()["error"]["code"] == (
                "TPE_RETRY_NOT_AVAILABLE" if outcome == "canceled" else "TPE_RUNTIME_UNAVAILABLE")
            assert not app.state.manager._futures
        final = repo.get_run(root.name)
        bill = final["tpe_selection_settlement"]
        assert bill["phase"] == outcome and bill["settlement_performed"]
        assert bill["reserved_epochs"] == (2 if kind == "root" else 3) and not bill["recovery_authorized"]
        assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300)
        assert inspect_closed_selection_failure(repo, tmp_path, root.name)["phase"] == terminal
        after = _files(root)
        assert all(after[name] == raw for name, raw in preserved.items() if name != "status.json")
        assert all(after[name] == raw for name, raw in original.items() if name != "status.json")
        if window != "owner_exit":
            assert (root / "tpe-selection-failure-completion/entry.json").read_bytes() == intent
            assert final["error"] == "original interrupted selection close"
        reconcile_unstarted(manager, final)
        assert repo.get_run(root.name) == final and _files(root) == after
        if ancestor is not None:
            path, record, files = ancestor
            assert repo.get_run_with_order(path.name) == record and _files(path) == files
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("kind", ["root", "child"])
def test_selection_owner_exit_settles_and_closes_without_recovery_authority(tmp_path, kind):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_selection_supervision import (
        close_selection_failure,
        inspect_selection_stopped,
        settle_interrupted_selection,
    )
    from tests.service.test_cnn_progress_inspection import _files

    owner = multiprocessing.get_context("spawn").Process(target=_selection_owner, args=(str(tmp_path), kind))
    owner.start()
    try:
        _await(lambda: (tmp_path / "selection-run.json").exists(), limit=120)
        root = tmp_path / json.loads((tmp_path / "selection-run.json").read_text())
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        repo = ProductionOrderRepository(tmp_path)
        record = repo.get_run_with_order(root.name)
        order, run = record["order"], record["run"]
        context = prepare_tpe_order(order, root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        assert run["tpe_delivery_reservation"]["phase"] == "verifying"
        with pytest.raises((ValueError, OSError)):
            inspect_selection_stopped(repo, request, order)
        owner.kill()
        owner.join(5)

        def stopped():
            for path in (root / ".linux-tpe-stages").glob("*/recorded.json"):
                if json.loads(path.read_text())["receipt_name"] == "tpe-selection-exit.json":
                    guardian = json.loads((path.parent / "binding.json").read_text())["guardian"]
                    if observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped":
                        return path.parent
            return None

        _await(lambda: stopped() is not None)
        stage = stopped()
        report = inspect_selection_stopped(repo, request, order)
        assert report["exitcode"] != 0 and not report["timed_out"]
        assert report["elapsed_seconds_upper_bound"] > 0
        assert report["settlement_performed"] is False and report["recovery_authorized"] is False
        original = _files(root)
        for path in [root / name for name in ("tpe-selection-baseline.json", "tpe-selection-start.json",
                                              "tpe-selection-exit.json")] + [stage / "recorded.json", stage / "stopped.json"]:
            raw = path.read_bytes()
            try:
                path.write_text("{}")
                faulty = _files(root)
                with pytest.raises((ValueError, OSError, KeyError, NodeWorkerError)):
                    inspect_selection_stopped(repo, request, order)
                assert _files(root) == faulty and repo.get_run_with_order(root.name) == record
            finally:
                path.write_bytes(raw)
        if kind == "child":
            ancestor = repo.get_run(run["source_job_id"])
            try:
                repo.upsert_run({**ancestor, "owned_test_change": True})
                with pytest.raises(ValueError):
                    inspect_selection_stopped(repo, request, order)
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, ancestor)
        assert inspect_selection_stopped(repo, request, order) == report
        assert _files(root) == original and repo.get_run_with_order(root.name) == record
        assert "tpe_selection_settlement" not in run and not (root / "tpe-delivery").exists()
        _check_settlement(repo, request, order, record, original, report, settle_interrupted_selection)
        _check_closure(repo, request, order, close_selection_failure)
        _check_delivery_recovery(repo, root, kind)
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _check_delivery_recovery(repo, root, kind, *, bill_kind="selection_interruption"):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_delivery_dispatch as delivery
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify

    records = capture_delivery_authorities(repo, repo.get_run_with_order(root.name))
    original = {item["run"]["job_id"]: _files(root.parent / item["run"]["job_id"]) for item in records}
    bill = records[-1]["run"]["tpe_selection_settlement"]
    target = _queued_child(repo, root.parent, root.name, "selection-delivery-next")
    with pytest.raises(ValueError, match="delivery.*recovery"):
        plan_tpe_retry(repo, root.parent, root.name, target.name)
    _check_recovery_refusals(repo, root, target)
    evidence = inspect_delivery_recovery(repo, root.parent, root.name, target.name)
    assert evidence["bill_kind"] == bill_kind and not evidence["training_performed"]
    assert evidence["charged_seconds"] == bill["charged_seconds"]
    assert evidence["remaining_seconds"] == bill["remaining_seconds"]
    assert evidence["reserved_epochs"] == (2 if kind == "root" else 3)
    # These top-level worker functions install optimizer tripwires inside each
    # spawned process, not just in the parent test process.
    with pytest.MonkeyPatch.context() as patch:
        for name, worker in (("verification", _verify), ("preparation", _prepare),
                             ("export", _export), ("publication", _publish)):
            patch.setattr(delivery, "_" + name + "_worker", worker)
        final = execute_tpe_lifecycle(repo, root.parent, target.name)
    assert final["status"] == "succeeded" and final["attempt"] == len(records) + 1
    assert "tpe_recovery_reservation" not in final and "tpe_delivery_recovery" in final
    assert load_completed_tpe_run(repo, root.parent, target.name)["run"] == final
    last = final["tpe_publication_settlement"]
    assert last["reserved_epochs"] == bill["reserved_epochs"]
    assert last["charged_seconds"] > bill["charged_seconds"]
    assert last["charged_seconds"] + last["remaining_seconds"] == pytest.approx(300)
    app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + target.name)
        assert response.status_code == 200 and response.json()["status"] == "succeeded"
    for record in records:
        run_id = record["run"]["job_id"]
        assert repo.get_run_with_order(run_id) == record
        assert _files(root.parent / run_id) == original[run_id]


def _check_recovery_refusals(repo, source, target):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        TPEDeliveryPreparationStopRecorder,
    )
    from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from tests.service.test_cnn_progress_inspection import _files

    untouched = repo.get_run_with_order(target.name), _files(target)
    order = untouched[0]["order"]
    context = prepare_tpe_order(order, target, target.name)["context"]
    request = NodeExecutionRequest(f"{target.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    for name in ("tpe-selection-failure-completion/entry.json", "tpe-selection-baseline.json", "tpe-selection-exit.json"):
        path = source / name
        raw = path.read_bytes()
        try:
            path.write_text("{}")
            if name.endswith("entry.json"):
                with pytest.raises((ValueError, KeyError)):
                    TPEDeliveryPreparationStopRecorder(repo, request, order, stage="verification")
            with pytest.raises((ValueError, KeyError, NodeWorkerError)):
                inspect_delivery_recovery(repo, source.parent, source.name, target.name)
            assert (repo.get_run_with_order(target.name), _files(target)) == untouched
        finally:
            path.write_bytes(raw)
    saved = repo.get_run(source.name)
    for field, value in (("charged_seconds", 0), ("remaining_seconds", 300), ("reserved_epochs", 0)):
        try:
            with repo._connect() as connection:
                repo._upsert_run(connection, {**saved, "tpe_selection_settlement": {
                    **saved["tpe_selection_settlement"], field: value}})
            with pytest.raises(ValueError):
                inspect_delivery_recovery(repo, source.parent, source.name, target.name)
            assert (repo.get_run_with_order(target.name), _files(target)) == untouched
        finally:
            with repo._connect() as connection:
                repo._upsert_run(connection, saved)


def _check_settlement(repo, request, order, record, original, report, settle):
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_selection_supervision import inspect_interrupted_selection
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    run = record["run"]
    field = "tpe_selection_settlement"
    # Ordinary status writers cannot mint the new owned budget field.
    repo.upsert_run({**run, field: {"charged_seconds": 0}})
    assert repo.get_run_with_order(root.name) == record
    preview = inspect_interrupted_selection(repo, request, order)
    assert preview["settlement_performed"] is False and preview["recovery_authorized"] is False
    source = json.loads((root / "tpe-selection-baseline.json").read_text())["source"]
    assert preview["charged_seconds"] - source["charged_seconds"] == pytest.approx(report["elapsed_seconds_upper_bound"])
    assert preview["remaining_seconds"] + preview["charged_seconds"] == pytest.approx(300)
    assert preview["reserved_epochs"] == source["reserved_epochs"]
    assert preview["phase"] == "interrupted" and not preview["time_budget_exhausted"]

    request_tpe_cancellation(repo, root.parent, root.name, reason="owned test cancellation")
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order)
        assert repo.get_run_with_order(root.name) == record
    finally:
        (root / "cancel-request.json").unlink()

    # Later work appearing while the settlement lock is held must roll back.
    marker = root / "tpe-export-supervision-start.json"
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order, _precommit_check=lambda: marker.write_text("{}"))
        assert repo.get_run_with_order(root.name) == record
    finally:
        marker.unlink(missing_ok=True)
    extra = root / ".linux-tpe-stages/unexpected-stage"
    extra.mkdir()
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order)
    finally:
        extra.rmdir()
    assert _files(root) == original
    bill, reused = settle(repo, request, order)
    assert not reused and bill == {**preview, "settlement_performed": True}
    saved = {**run, field: bill}
    assert repo.get_run(root.name) == saved
    assert settle(repo, request, order) == (bill, True)
    assert inspect_interrupted_selection(repo, request, order) == bill
    repo.upsert_run({**saved, field: {**bill, "charged_seconds": 0}})
    assert repo.get_run(root.name) == saved
    try:
        with repo._connect() as connection:
            repo._upsert_run(connection, {**saved, field: {**bill, "charged_seconds": 0}})
        with pytest.raises(ValueError):
            settle(repo, request, order)
    finally:
        with repo._connect() as connection:
            repo._upsert_run(connection, saved)
    assert settle(repo, request, order) == (bill, True)
    assert _files(root) == original
    assert repo.get_run(root.name)["tpe_delivery_reservation"] == run["tpe_delivery_reservation"]


def _check_closure(repo, request, order, close):
    import torch
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_selection_supervision import (
        inspect_closed_selection_failure,
        inspect_selection_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    before = repo.get_run_with_order(root.name)
    ancestors = capture_delivery_authorities(repo, before)[:-1]
    original = _files(root)
    reason = "original selection owner exited before committing a result"
    marker = root / "tpe-export-supervision-start.json"
    proof = inspect_selection_failure(repo, root.parent, root.name)
    bill = before["run"]["tpe_selection_settlement"]
    assert proof["charged_seconds"] == bill["charged_seconds"]
    assert proof["remaining_seconds"] == bill["remaining_seconds"]
    assert proof["reserved_epochs"] == bill["reserved_epochs"]
    assert not proof["training_performed"] and not proof["recovery_authorized"]

    class ChangedAfterWrite:
        def raise_if_requested(self, point):
            if point == "tpe_failure_before_commit":
                marker.write_text("{}")

    def forbidden(*args, **kwargs):
        pytest.fail("selection closure must not train or export")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.optim.Adam, "step", forbidden)
        patch.setattr(torch.optim.SGD, "step", forbidden)
        patch.setattr(torch.onnx, "export", forbidden)
        try:
            with pytest.raises(ValueError):
                close(repo, root.parent, root.name, error=reason, cancellation_token=ChangedAfterWrite())
            assert repo.get_run_with_order(root.name) == before
        finally:
            marker.unlink(missing_ok=True)
        final, reused = close(repo, root.parent, root.name, error=reason)
        assert reused  # Reuse the rolled-back immutable intent, never delete it.
        assert final == repo.get_run(root.name) and final["status"] == "failed"
        assert final == {**before["run"], "status": "failed", "error": reason, "finished_at": final["finished_at"]}
        closed = inspect_closed_selection_failure(repo, root.parent, root.name)
        assert {k: v for k, v in closed.items() if k != "authority_sha256"} == {
            k: v for k, v in proof.items() if k != "authority_sha256"}
        assert close(repo, root.parent, root.name, error=reason) == (final, True)
        after = _files(root)
        assert all(after[name] == raw for name, raw in original.items() if name != "status.json")
        with pytest.raises(ValueError):
            inspect_selection_failure(repo, root.parent, root.name)
        with pytest.raises(ValueError):
            close(repo, root.parent, root.name, error="different failure")
        directory = root / "tpe-selection-failure-completion"
        for path in (directory / "entry.json", directory / "run.json", root / "status.json", root / "tpe-selection-exit.json"):
            raw = path.read_bytes()
            try:
                path.write_text("{}")
                damaged = _files(root)
                with pytest.raises((ValueError, OSError, KeyError, NodeWorkerError)):
                    inspect_closed_selection_failure(repo, root.parent, root.name)
                assert repo.get_run(root.name) == final and _files(root) == damaged
            finally:
                path.write_bytes(raw)
        app = create_app(jobs_dir=root.parent, tpe_data_roots=[root.parent], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "failed"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "selection-closed"})
            assert response.status_code == 503 and response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
            assert len(app.state.manager._orders.list_runs()) == len(ancestors) + 1 and not app.state.manager._futures
        assert inspect_closed_selection_failure(repo, root.parent, root.name) == closed
        assert repo.get_run(root.name) == final and _files(root) == after
        for ancestor in ancestors:
            assert repo.get_run_with_order(ancestor["run"]["job_id"]) == ancestor
