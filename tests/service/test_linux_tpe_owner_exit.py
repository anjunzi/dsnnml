"""Original guardian handoff survives owner death; loose files never replace it."""
import json
import multiprocessing
from pathlib import Path
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owner exit")


def _wait(context):
    (context.runtime.local_workspace() / "worker-ready").write_text("ready", encoding="utf-8")
    while True:
        time.sleep(.02)


def _after_epoch(context):
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
    root = context.runtime.local_workspace()
    plan = prepare_tpe_order(json.loads((root / "order.json").read_text()), root, root.name)

    class PauseAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    _wait(context)

    plan["context"].cancellation_token = PauseAfterEpoch()
    execute_tpe_cnn_trials(plan["context"], plan["spec"], timeout_seconds=plan["timeout_seconds"],
                           max_reserved_epochs=plan["max_reserved_epochs"])


def _owner(directory, numerical=False, timeout_seconds=120):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from tests.service.test_tpe_root_dispatch import _setup
    root = Path(directory)
    repo, run = _setup(root, timeout_seconds=timeout_seconds)
    # The low-level fixture intentionally omits HTTP metadata; this suite also
    # reads the restarted Run through JobInfo, so supply its real required field.
    state = {**repo.get_run(run.name), "submitted_at": "2026-11-14T00:00:00+00:00"}
    repo.upsert_run(state)
    (run / "status.json").write_text(json.dumps(state), encoding="utf-8")
    dispatch._search_worker = _after_epoch if numerical else _wait
    execute_tpe_lifecycle(repo, root, run.name)


def _await(predicate, limit=20):
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("owned test did not reach expected observation")
        time.sleep(.03)


def _guardian_stopped(root):
    from dsnnml.service.pod_process_identity import observe_pod_process
    paths = list((root / ".linux-tpe-stages").glob("*/recorded.json"))
    if len(paths) != 1:
        return False
    captured = json.loads((paths[0].parent / "binding.json").read_text())["guardian"]
    return observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "stopped"


def test_owner_exit_records_formal_stop_but_missing_journal_refuses_closure(tmp_path):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_failure_completion import close_root_training_interruption
    from tests.service.test_cnn_progress_inspection import _files
    owner = multiprocessing.get_context("spawn").Process(target=_owner, args=(str(tmp_path),))
    owner.start()
    try:
        root = tmp_path / "run"
        _await(lambda: (root / "worker-ready").exists())
        owner.kill()
        owner.join(5)
        _await(lambda: _guardian_stopped(root))
        stops = list((root / ".linux-tpe-stages").glob("*/stopped.json"))
        assert len(stops) == 1
        stopped = json.loads(stops[0].read_text())
        assert stopped["reason"] == "owner_lost"
        assert stopped["tree"]["active_processes"] == 0
        assert stopped["recovery_authorized"] is False
        assert (root / "tpe-supervised-exit.json").exists()
        repo = ProductionOrderRepository(tmp_path)
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        with pytest.raises((ValueError, OSError)):
            close_root_training_interruption(repo, tmp_path, root.name, error="owner lost")
        assert repo.get_run(root.name) == before and _files(root) == files
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def test_handed_off_root_resumes_checkpoint_in_new_run_without_rewriting_source(tmp_path):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.linux_tpe_reconcile import reconcile_root_interruption
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_cnn_progress_inspection import _files
    owner = multiprocessing.get_context("spawn").Process(target=_owner, args=(str(tmp_path), True, 300))
    owner.start()
    try:
        root = tmp_path / "run"
        _await(lambda: (root / "worker-ready").exists())
        owner.kill()
        owner.join(5)
        _await(lambda: _guardian_stopped(root))
        repo = ProductionOrderRepository(tmp_path)
        assert reconcile_root_interruption(repo, tmp_path, root.name)["status"] == "failed"
        before, files = repo.get_run_with_order(root.name), _files(root)
        target = _queued_child(repo, tmp_path, root.name, "owner-exit-retry")
        marker = next((root / ".linux-tpe-stages").glob("*/recorded.json"))
        for path in (marker, root / "tpe-supervised-exit.json", root / "tpe-root-interruption-completion/entry.json"):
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
        result = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert result["status"] == "succeeded"
        assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == result
        bill = result["tpe_publication_settlement"]
        assert bill["reserved_epochs"] == 3
        assert bill["remaining_seconds"] + bill["charged_seconds"] == pytest.approx(300., rel=0, abs=1e-9)
        assert repo.get_run_with_order(root.name) == before and _files(root) == files
        assert not (root / "tpe/attempt-terminal.json").exists()
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("fault", [None, "missing_marker", "missing_receipt", "tampered", "owner_live", "unknown"])
def test_original_guardian_handoff_reconciles_only_proven_root(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace
    from dsnnml.service import linux_tpe_reconcile as reconciliation
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_manager import reconcile_unstarted
    from tests.service.test_cnn_progress_inspection import _files
    owner = multiprocessing.get_context("spawn").Process(target=_owner, args=(str(tmp_path), True))
    owner.start()
    try:
        root = tmp_path / "run"
        _await(lambda: (root / "worker-ready").exists())
        owner.kill()
        owner.join(5)
        _await(lambda: _guardian_stopped(root))
        repo = ProductionOrderRepository(tmp_path)
        stage = next((root / ".linux-tpe-stages").iterdir())
        if fault == "missing_marker":
            (stage / "recorded.json").rename(stage / "withheld-recorded.json")
        elif fault == "missing_receipt":
            (root / "tpe-supervised-exit.json").rename(root / "withheld-exit.json")
        elif fault == "tampered":
            (root / "tpe-supervised-exit.json").write_text("{}")
        elif fault in {"owner_live", "unknown"}:
            monkeypatch.setattr(reconciliation, "observe_pod_process",
                lambda *a, **k: {"status": "running" if fault == "owner_live" else "unknown"})
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        manager = SimpleNamespace(jobs_dir=tmp_path, _orders=repo)
        if fault is None:
            from fastapi.testclient import TestClient
            from dsnnml.service.app import create_app
            app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
            with TestClient(app) as client:
                assert client.get("/jobs/run").json()["status"] == "failed"
                response = client.post("/cnn/tpe/jobs/run/retry", json={"idempotency_key": "owner-loss"})
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
                assert len(app.state.manager._orders.list_runs()) == 1
                assert not app.state.manager._futures
        else:
            reconcile_unstarted(manager, before)
        after = repo.get_run(root.name)
        if fault:
            assert after == before and _files(root) == files
        else:
            assert after["status"] == "failed" and "guardian" in after["error"]
            # Only the existing closure writes lifecycle metadata. No old
            # journal/checkpoint/raw evidence or formal receipt is rewritten.
            remaining = _files(root)
            assert all(remaining[name] == raw for name, raw in files.items() if name != "status.json")
            entry = json.loads((root / "tpe-root-interruption-completion/entry.json").read_text())
            evidence = entry["evidence"]
            assert evidence["charged_seconds"] > 0 and evidence["reserved_epochs"] == 2
            assert evidence["charged_seconds"] + evidence["remaining_seconds"] == pytest.approx(120.)
            assert evidence["recovery_authorized"] is False
            reconcile_unstarted(manager, after)
            assert repo.get_run(root.name) == after and _files(root) == remaining
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()
