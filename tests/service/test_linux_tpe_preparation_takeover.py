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


def _preparation_owner(directory, run_id, stage, mode):
    from dsnnml.service import tpe_training_dispatch as dispatch
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle

    root = Path(directory)
    worker = _claimed_verification if stage == "verification" else _claimed_preparation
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
    ("preparation", "interrupted", 3)],
    ids=["verification-unclaimed", "verification-interrupted", "import-interrupted"])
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
        owner.kill()
        owner.join(5)
        _await(lambda: _stopped(root, stage))
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        if mode == "unclaimed":
            assert "tpe_recovery_reservation" not in before
        else:
            assert before["tpe_recovery_reservation"]["phase"] == (
                "verifying" if stage == "verification" else "preparing")
        if stage == "preparation":
            assert (root / "tpe/trial-001").is_dir() and (root / "tpe/journal").is_dir()
            assert any(name.startswith("tpe/trial-001/") for name in files)
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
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
