"""Seeded admission failure/restart controls; observation is stubbed, not training."""

import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service import tpe_data_preview as preview
from dsnnml.service.job_manager import JobManager, JobNotRetryableError
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_admission import prepared


@pytest.fixture
def observation(monkeypatch):
    calls = []
    monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
    def inspect(manager, order, **kwargs):
        assert kwargs.get("_seeded") is True
        calls.append(order["order_id"])
        return {**admission.preview(manager, order, _seeded=True), "data_validation": "observed_valid",
                "dataset_sha256": order["data_bindings"]["cnn.training_data"]["checksum"][7:]}
    monkeypatch.setattr(preview, "inspect_isolated", inspect)
    return calls


@pytest.mark.parametrize("stage", ["persist", "pool"])
def test_actual_queue_failure_and_restart_replay_never_redispatch(tmp_path, monkeypatch, observation, stage):
    manager = JobManager(tmp_path)
    order = prepared(tmp_path)
    try:
        def reject(*a, **k):
            raise RuntimeError("seeded enqueue interrupted")
        with monkeypatch.context() as scoped:
            scoped.setattr(manager if stage == "persist" else manager._pool,
                           "_persist" if stage == "persist" else "submit", reject)
            with pytest.raises(RuntimeError, match="seeded enqueue interrupted"):
                admission.submit(manager, order, idempotency_key="one", _seeded=True)
        runs = manager._orders.list_runs()
        assert len(runs) == len(observation) == 1
        run = runs[0]
        root = tmp_path / run["job_id"]
        assert run["status"] == "pending"
        assert (root / "status.json").exists() is (stage == "pool")
        files = _files(root)
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
    restarted = JobManager(tmp_path)
    try:
        monkeypatch.setattr(preview, "inspect_isolated", lambda *a, **k: pytest.fail("replay reobserved"))
        monkeypatch.setattr(restarted, "_enqueue_run", lambda *a, **k: pytest.fail("replay dispatched"))
        assert admission.submit(restarted, order, idempotency_key="one", _seeded=True) == (run, True)
        assert restarted._orders.list_runs() == runs and _files(root) == files
        assert restarted.runtime_observation(run["job_id"])["coordination_required"]
        assert not restarted._futures and not restarted._cancel_tokens
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("field,value", [("contract", "cnn-tpe-order-v1"),
    ("dataset_sha256", "0" * 64), ("order_fingerprint", "different"),
    ("dispatch_authorized", True), ("data_validation", "not_performed")])
def test_mismatched_observation_cannot_register(tmp_path, monkeypatch, observation, field, value):
    manager = JobManager(tmp_path)
    try:
        order = prepared(tmp_path)
        inspect = preview.inspect_isolated
        monkeypatch.setattr(preview, "inspect_isolated", lambda *a, **k: {**inspect(*a, **k), field: value})
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("invalid observation dispatched"))
        with pytest.raises(ValueError, match="observation differs"):
            admission.submit(manager, order, idempotency_key="invalid", _seeded=True)
        assert not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


def test_orphan_workspace_is_not_reused_or_deleted(tmp_path, monkeypatch, observation):
    manager = JobManager(tmp_path)
    try:
        order = prepared(tmp_path)
        report = admission.preview(manager, order, _seeded=True)
        root = tmp_path / ("seeded-tpe-" + report["order_fingerprint"][:24])
        root.mkdir()
        (root / "operator-evidence.txt").write_text("preserve")
        files = _files(root)
        with pytest.raises(OrderConflictError, match="without its root authority"):
            admission.submit(manager, order, idempotency_key="orphan", _seeded=True)
        assert _files(root) == files and not observation and not manager._orders.list_runs()
    finally:
        manager.shutdown()


def test_generic_retry_cannot_bypass_seeded_recovery_gate(tmp_path, monkeypatch):
    from tests.service.test_tpe_seed_root_execution import registered_root

    manager = JobManager(tmp_path)
    try:
        repo = registered_root(tmp_path)
        repo.upsert_run({**repo.get_run("run"), "status": "failed"})
        before, files = repo.list_runs(), _files(tmp_path / "run")
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("generic seeded retry dispatched"))
        with pytest.raises(JobNotRetryableError, match="专用来源"):
            manager.retry("run", idempotency_key="retry", reason="continue")
        assert repo.list_runs() == before and _files(tmp_path / "run") == files
        assert not manager._futures
    finally:
        manager.shutdown()
