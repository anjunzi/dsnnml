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


def _selection_owner(directory, kind):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_runner import NodeExecutionRequest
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
    dispatch._execute(request, _selection_pause, recorder, recorder.baseline["source"]["remaining_seconds"], None)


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
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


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
