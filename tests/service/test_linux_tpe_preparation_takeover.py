"""Original owner exits during verification/import; no substitute credential."""
import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.service.test_linux_tpe_owner_exit import _await, _wait

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux preparation takeover")


def _claimed_verification(context):
    from dsnnml.service.tpe_training_dispatch import _verification_worker

    original = context.cancellation_token

    class PauseAfterClaim:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_retry_plan_time":
                _wait(context)

    context.cancellation_token = PauseAfterClaim()
    return _verification_worker(context)


def _claimed_preparation(context):
    from dsnnml.service.tpe_training_dispatch import _preparation_worker

    original = context.cancellation_token

    class PauseBeforeImportCommit:
        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_before_preparation_settlement":
                _wait(context)

    context.cancellation_token = PauseBeforeImportCommit()
    return _preparation_worker(context)


def _failed_stage(context, stage):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from tests.service.test_cnn_progress_inspection import _forbid_writes

    original = context.cancellation_token
    point = "tpe_retry_plan_time" if stage == "verification" else "tpe_checkpoint_import_after_validation"

    class FailAtBoundary:
        raised = False

        def raise_if_requested(self, observed):
            if original is not None:
                original.raise_if_requested(observed)
            if observed == point:
                self.raised = True
                raise OSError("owned preparation fault before lifecycle closure")

    token = FailAtBoundary()
    context.cancellation_token = token
    worker = dispatch._verification_worker if stage == "verification" else dispatch._preparation_worker
    with pytest.MonkeyPatch.context() as patch:
        _forbid_writes(patch)
        try:
            worker(context)
        except OSError as error:
            if not token.raised or str(error) != "owned preparation fault before lifecycle closure":
                raise
            # The actual worker has already persisted failure; never forge Run
            # state or stop evidence. Keep it alive until its real owner exits.
            _wait(context)
    raise AssertionError("preparation fault did not execute")


def _failed_verification(context):
    return _failed_stage(context, "verification")


def _failed_preparation(context):
    return _failed_stage(context, "preparation")


def _committed_stage(context, stage, *, worker_exit=False):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from tests.service.test_cnn_progress_inspection import _forbid_writes

    worker = dispatch._verification_worker if stage == "verification" else dispatch._preparation_worker
    with pytest.MonkeyPatch.context() as patch:
        _forbid_writes(patch)
        worker(context)  # Commit the real result, without claiming a normal stop.
        if worker_exit:
            import os
            os._exit(85)
        _wait(context)


def _committed_verification(context):
    return _committed_stage(context, "verification")


def _committed_preparation(context):
    return _committed_stage(context, "preparation")


def _exit_after_verification(context):
    return _committed_stage(context, "verification", worker_exit=True)


def _exit_after_preparation(context):
    return _committed_stage(context, "preparation", worker_exit=True)


def _preparation_owner(directory, run_id, stage, mode):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle

    root = Path(directory)
    if mode == "sealed_unstarted":
        import time

        name = "seal_retry_verification_success" if stage == "verification" else "seal_retry_import_success"
        original = getattr(dispatch, name)

        def pause_after_seal(*args, **kwargs):
            original(*args, **kwargs)
            (root / run_id / "worker-ready").write_text("sealed", encoding="utf-8")
            while True:
                time.sleep(.02)

        setattr(dispatch, name, pause_after_seal)
        execute_tpe_lifecycle(ProductionOrderRepository(root), root, run_id)
        return
    worker = _claimed_verification if stage == "verification" else _claimed_preparation
    if mode == "failed":
        worker = _failed_verification if stage == "verification" else _failed_preparation
    elif mode == "committed_unconfirmed":
        worker = _committed_verification if stage == "verification" else _committed_preparation
    setattr(dispatch, "_" + stage + "_worker", _wait if mode == "unclaimed" else worker)
    execute_tpe_lifecycle(ProductionOrderRepository(root), root, run_id)


def _stopped(root, stage):
    from dsnnml.service.pod_process_identity import observe_pod_process

    paths = [p for p in (root / ".linux-tpe-stages").glob("*/recorded.json")
             if json.loads(p.read_text())["receipt_name"] == "tpe-retry-" + stage + "-exit.json"]
    if len(paths) != 1:
        return False
    captured = json.loads((paths[0].parent / "binding.json").read_text())["guardian"]
    return observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "stopped"


@pytest.mark.parametrize("stage,mode,epochs", [
    ("verification", "unclaimed", 2), ("verification", "interrupted", 2),
    ("preparation", "interrupted", 3), ("preparation", "unclaimed", 3),
    ("verification", "failed", 2), ("preparation", "failed", 3),
    ("verification", "committed_unconfirmed", 3), ("preparation", "committed_unconfirmed", 3),
    ("verification", "sealed_unstarted", 3), ("preparation", "sealed_unstarted", 3)],
    ids=["verification-unclaimed", "verification-interrupted", "import-interrupted", "import-unclaimed",
         "verification-failed", "import-failed", "verification-committed", "import-committed",
         "verification-sealed-gap", "import-sealed-gap"])
def test_preparation_owner_loss_closes_and_continues_original_checkpoint(tmp_path, monkeypatch, stage, mode, epochs):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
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
    root = _queued_child(repo, tmp_path, source.name, "verification-owner-loss")
    owner = multiprocessing.get_context("spawn").Process(target=_preparation_owner,
                                                          args=(str(tmp_path), root.name, stage, mode))
    owner.start()
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        if mode == "sealed_unstarted":
            live, live_files = repo.get_run(root.name), _files(root)
            reconcile_unstarted(SimpleNamespace(jobs_dir=tmp_path, _orders=repo), live)
            assert owner.is_alive() and repo.get_run(root.name) == live and _files(root) == live_files
        owner.kill()
        owner.join(5)
        _await(lambda: _stopped(root, stage))
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        if stage == "verification" and mode == "unclaimed":
            assert "tpe_recovery_reservation" not in before
        else:
            phase = (stage + "_failed" if mode == "failed" else
                     ("reserved" if stage == "verification" else "prepared") if mode in {"committed_unconfirmed", "sealed_unstarted"} else
                     "verifying" if stage == "verification" else "reserved" if mode == "unclaimed" else "preparing")
            assert before["tpe_recovery_reservation"]["phase"] == phase
            if mode == "failed":
                assert before["tpe_recovery_reservation"]["error_type"] == "OSError"
        if stage == "preparation" and mode in {"interrupted", "committed_unconfirmed", "sealed_unstarted"}:
            assert (root / "tpe/trial-001").is_dir() and (root / "tpe/journal").is_dir()
            assert any(name.startswith("tpe/trial-001/") for name in files)
        elif stage == "preparation" and mode == "failed":
            assert (root / "tpe/trial-001").is_dir() and not (root / "tpe/journal").exists()
            assert any(name.startswith("tpe/trial-001/") for name in files)
        elif stage == "preparation":
            assert not (root / "tpe").exists()
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        if mode == "sealed_unstarted":
            ledger = before["tpe_retry_preparation_success"]
            assert set(ledger) == ({"verification"} if stage == "verification" else {"verification", "preparation"})
            next_start = root / ("tpe-retry-preparation-start.json" if stage == "verification"
                                 else "tpe-retry-supervision-start.json")
            assert not next_start.exists()
            try:
                next_start.write_text("{}", encoding="utf-8")
                changed_files = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == changed_files
            finally:
                next_start.unlink()  # Only this synthetic conflicting marker.
            unknown_stage = root / ".linux-tpe-stages" / "synthetic-next-stage"
            assert not unknown_stage.exists()
            unknown_stage.mkdir()
            try:
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == files
                assert unknown_stage.is_dir()
            finally:
                unknown_stage.rmdir()  # Only this owned, empty conflict directory.
            if stage == "preparation":
                checkpoint = next((root / "tpe/trial-001").rglob("*.pt"))
                original_bytes = checkpoint.read_bytes()
                try:
                    checkpoint.write_bytes(b"synthetic corrupted imported checkpoint")
                    changed_files = _files(root)
                    reconcile_unstarted(manager, before)
                    assert repo.get_run(root.name) == before and _files(root) == changed_files
                finally:
                    checkpoint.write_bytes(original_bytes)
            altered = {**before, "tpe_retry_preparation_success": {**ledger, stage: {"forged": True}}}
            try:
                with repo._connect() as connection:
                    repo._upsert_run(connection, altered)
                assert repo.get_run(root.name) == altered
                reconcile_unstarted(manager, altered)
                assert repo.get_run(root.name) == altered and _files(root) == files
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, before)
        if mode == "committed_unconfirmed":
            assert set(before.get("tpe_retry_preparation_success", {})) == (
                set() if stage == "verification" else {"verification"})
            for changed in ({"charged_seconds": 0}, {"reserved_epochs": 2},
                            {"version": "tpe-multi-retry-reservation-v1"},
                            {stage + "_elapsed_seconds": 301}, {"unknown_result": True}):
                altered = {**before, "tpe_recovery_reservation": {**before["tpe_recovery_reservation"], **changed}}
                try:
                    with repo._connect() as connection:
                        repo._upsert_run(connection, altered)
                    assert repo.get_run(root.name) == altered
                    reconcile_unstarted(manager, altered)
                    assert repo.get_run(root.name) == altered and _files(root) == files
                finally:
                    with repo._connect() as connection:
                        repo._upsert_run(connection, before)
        if mode == "failed":
            for changed in ({"error_type": "CancellationRequested"},
                            {stage + "_elapsed_seconds": -1},
                            {stage + "_elapsed_seconds": 301},
                            {"phase": "preparation_failed" if stage == "verification" else "verification_failed"}):
                altered = {**before, "tpe_recovery_reservation": {**before["tpe_recovery_reservation"], **changed}}
                try:
                    # Ordinary updates correctly protect this ledger. Inject
                    # corruption only in the owned synthetic database fixture.
                    with repo._connect() as connection:
                        repo._upsert_run(connection, altered)
                    assert repo.get_run(root.name) == altered
                    reconcile_unstarted(manager, altered)
                    assert repo.get_run(root.name) == altered and _files(root) == files
                finally:
                    with repo._connect() as connection:
                        repo._upsert_run(connection, before)
        if stage == "preparation" and mode == "unclaimed":
            start = root / "tpe-retry-preparation-start.json"
            withheld = start.with_name("withheld-" + start.name)
            start.rename(withheld)
            try:
                changed = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == changed
            finally:
                withheld.rename(start)
        markers = list((root / ".linux-tpe-stages").glob("*/recorded.json"))
        for path in markers + [root / ("tpe-retry-" + stage + "-exit.json")]:
            raw = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                changed = _files(root)
                reconcile_unstarted(manager, before)
                assert repo.get_run(root.name) == before and _files(root) == changed
            finally:
                path.write_bytes(raw)
        from fastapi.testclient import TestClient

        from dsnnml.service.app import create_app

        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
        with TestClient(app) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "failed"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                                   json={"idempotency_key": "verification-owner-loss-http"})
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
            assert len(app.state.manager._orders.list_runs()) == 2 and not app.state.manager._futures
        result = repo.get_run(root.name)
        assert result["status"] == "failed"
        bill = result["tpe_retry_preparation_settlement"]
        assert bill["stage"] == stage and bill["phase"] == mode
        if mode == "sealed_unstarted":
            original_cost = before["tpe_retry_preparation_success"][stage]["report"]
            assert bill["charged_seconds"] == original_cost["charged_seconds"]
            assert bill["remaining_seconds"] == original_cost["remaining_seconds"]
            assert bill["reserved_epochs"] == original_cost["reserved_epochs"]
            assert not bill["import_authorized"]
        if mode == "committed_unconfirmed":
            assert len(bill["committed_result_sha256"]) == 64
            assert 0 <= bill["stage_seconds_observed"] <= bill["stage_seconds_upper_bound"]
        if mode == "failed":
            assert bill["error_type"] == "OSError"
            assert 0 <= bill["stage_seconds_observed"] <= bill["stage_seconds_upper_bound"]
        assert bill["reserved_epochs"] == epochs and not bill["recovery_authorized"]
        assert bill["charged_seconds"] > 0
        assert bill["remaining_seconds"] + bill["charged_seconds"] == pytest.approx(300., abs=1e-9)
        after = _files(root)
        assert all(after[name] == raw for name, raw in files.items() if name != "status.json")
        reconcile_unstarted(manager, result)
        assert repo.get_run(root.name) == result and _files(root) == after
        target = _queued_child(repo, tmp_path, root.name, "verification-owner-loss-next")
        for path in markers + [root / "tpe-failure-completion/entry.json"]:
            raw = path.read_bytes()
            try:
                path.write_text("{}", encoding="utf-8")
                with pytest.raises(ValueError):
                    plan_tpe_retry(repo, tmp_path, root.name, target.name)
            finally:
                path.write_bytes(raw)
        plan = plan_tpe_retry(repo, tmp_path, root.name, target.name)
        assert plan["authority"]["checkpoint_source_run_id"] == source.name
        assert plan["candidates"][0]["progress"]["completed_epoch"] == 1
        final = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert final["status"] == "succeeded" and final["attempt"] == 3
        assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == final
        final_bill = final["tpe_publication_settlement"]
        assert final_bill["reserved_epochs"] == epochs + 1
        assert final_bill["charged_seconds"] > bill["charged_seconds"]
        assert final_bill["charged_seconds"] + final_bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
        assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
        assert repo.get_run(root.name) == result and _files(root) == after
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("stage", ["verification", "preparation"],
                         ids=["verification-worker-committed", "import-worker-committed"])
def test_worker_exit_after_commit_settles_without_restarting_preparation(tmp_path, monkeypatch, stage):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_root_dispatch as root_dispatch
    from dsnnml.service import tpe_training_dispatch as dispatch
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    repo, source = _setup(tmp_path, timeout_seconds=300)
    state = {**repo.get_run(source.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(state)
    (source / "status.json").write_text(json.dumps(state), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(root_dispatch, "_search_worker", _partial_tpe_failure)
        assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    source_before, source_files = repo.get_run_with_order(source.name), _files(source)
    root = _queued_child(repo, tmp_path, source.name, "committed-worker-exit")
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "_" + stage + "_worker",
                      _exit_after_verification if stage == "verification" else _exit_after_preparation)
        result = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert result["status"] == "failed"
    bill = result["tpe_retry_preparation_settlement"]
    assert bill["stage"] == stage and bill["phase"] == "committed_unconfirmed"
    assert bill["reserved_epochs"] == 3 and not bill["recovery_authorized"] and not bill["import_authorized"]
    assert bill["charged_seconds"] > 0
    assert bill["charged_seconds"] + bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
    receipt = json.loads((root / ("tpe-retry-" + stage + "-exit.json")).read_text())
    assert receipt["stopped"]["tree"]["exitcode"] == 85
    if stage == "preparation":
        assert (root / "tpe/trial-001").is_dir() and (root / "tpe/journal").is_dir()
    else:
        assert not (root / "tpe").exists()
    files = _files(root)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        assert client.get("/jobs/" + root.name).json()["status"] == "failed"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                               json={"idempotency_key": "worker-unconfirmed-http"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
        assert len(app.state.manager._orders.list_runs()) == 2 and not app.state.manager._futures
    target = _queued_child(repo, tmp_path, root.name, "worker-unconfirmed-next")
    plan = plan_tpe_retry(repo, tmp_path, root.name, target.name)
    assert plan["authority"]["checkpoint_source_run_id"] == source.name
    assert plan["candidates"][0]["progress"]["completed_epoch"] == 1
    final = execute_tpe_lifecycle(repo, tmp_path, target.name)
    assert final["status"] == "succeeded" and final["attempt"] == 3
    assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == final
    final_bill = final["tpe_publication_settlement"]
    assert final_bill["reserved_epochs"] == 4 and final_bill["charged_seconds"] > bill["charged_seconds"]
    assert final_bill["charged_seconds"] + final_bill["remaining_seconds"] == pytest.approx(300., abs=1e-9)
    assert repo.get_run(root.name) == result and _files(root) == files
    assert repo.get_run_with_order(source.name) == source_before and _files(source) == source_files
