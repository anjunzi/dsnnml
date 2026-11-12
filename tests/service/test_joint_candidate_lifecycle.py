"""Internal JobManager lifecycle; minimal authorized CPU and controlled faults."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import onnx  # noqa: F401 -- preserve known Windows Python 3.8 native import order
import pytest
import torch

from dsnnml.service import joint_candidate_lifecycle as lifecycle
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_joint_candidate_execution import progress, setup
from tests.service.test_joint_candidate_runtime import order_for
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401


def terminal(manager, job_id):
    # Wait on the actual submitted future; no polling sleeps or open-ended waits.
    future = manager._futures.get(job_id)
    if future is not None:
        future.result(timeout=50)
    value = manager._orders.get_run(job_id)
    assert value["status"] in {"succeeded", "failed", "canceled"}, value
    return value


@pytest.fixture
def case(tmp_path, joint_case):  # noqa: F811
    root = tmp_path / "jobs"
    root.mkdir()
    parent, recipe, ref = setup(root, joint_case[2])
    manager = JobManager(root)
    order = json.loads((parent / "order.json").read_text(encoding="utf-8"))
    order["order_id"] = "parent-order"
    run = {"job_id": "parent", "order_id": "parent-order", "status": "pending", "device": "cpu", "delivery_options": {}}
    manager._orders.reserve(order=order, job_id="parent", request_fingerprint="parent", idempotency_key=None, initial_run=run)
    manager.order_path("parent").write_text(json.dumps(order), encoding="utf-8")
    manager._persist({**run, "status": "succeeded"})
    try:
        yield manager, order_for(recipe, ref), parent
    finally:
        manager.shutdown()


def file_preflight(monkeypatch):
    # Fault scheduling tests isolate admission/dispatch; real numerical child is
    # exercised by the unpatched CPU tests, not claimed by these fixtures.
    monkeypatch.setattr(lifecycle, "_preflight", lambda manager, order: lifecycle._observe(manager, order)[0])


def test_real_numerical_preflight_manager_and_node_spawn(case):
    manager, order, parent = case
    before = file_bytes(parent)
    initial, oid, replayed = manager._submit_joint_candidate_order(order, idempotency_key="candidate")
    assert oid == order["order_id"] and not replayed
    done = terminal(manager, initial["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    assert done["internal_execution_contract"] == lifecycle.CONTRACT
    assert done["summary"]["resumed_from_epoch"] == 0
    stage, = StageManifestStore(manager._job_dir(initial["job_id"]) / "stages").list()
    assert stage["execution_runtime"]["executor"] == "node_process"
    assert stage["cache_reusable"] is False and manager.model_path(initial["job_id"]).is_file()
    again, _, replayed = manager._submit_joint_candidate_order(order, idempotency_key="candidate")
    assert replayed and again == done and len(manager._orders.list_runs()) == 2
    assert file_bytes(parent) == before
    # Public JobManager entry still compiles/rejects this candidate graph.
    with pytest.raises(ValueError):
        manager.submit_production_order(order=order)


def test_delivery_failure_direct_retry_and_retry_of_retry(case, monkeypatch):
    import dsnnml.service.joint_candidate_execution as module

    manager, order, parent = case
    before = file_bytes(parent)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", module.execute_joint_candidate))
    manager._runner = DefaultJobRunner(node_runners=registry)
    deliver = module._deliver

    def fail(*args, **kwargs):
        raise RuntimeError("controlled candidate delivery failure")

    monkeypatch.setattr(module, "_deliver", fail)
    initial, _, _ = manager._submit_joint_candidate_order(order)
    first = terminal(manager, initial["job_id"])
    assert first["status"] == "failed" and "controlled candidate delivery" in first["error"]
    assert progress(manager._job_dir(first["job_id"]))[3]["owner_run_id"] == first["job_id"]
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("final epoch repeated Adam update"))
    next_run, replayed = manager._retry_joint_candidate_order(first["job_id"], idempotency_key="one", reason="deliver again")
    assert not replayed
    second = terminal(manager, next_run["job_id"])
    assert second["status"] == "failed"
    assert progress(manager._job_dir(second["job_id"]))[3]["owner_run_id"] == second["job_id"]
    monkeypatch.setattr(module, "_deliver", deliver)
    last, _ = manager._retry_joint_candidate_order(second["job_id"], idempotency_key="two")
    third = terminal(manager, last["job_id"])
    assert third["status"] == "succeeded", third.get("error")
    assert third["attempt"] == 3 and third["root_job_id"] == first["job_id"]
    assert third["summary"]["resumed_from_epoch"] == 2
    assert third["summary"]["resume_source_job_id"] == second["job_id"]
    replay, is_replay = manager._retry_joint_candidate_order(second["job_id"], idempotency_key="two")
    assert is_replay and replay == third
    with pytest.raises(OrderConflictError):
        manager._retry_joint_candidate_order(second["job_id"], idempotency_key="two", reason="changed request")
    assert len(manager._orders.list()) == 2 and file_bytes(parent) == before


def test_real_spawn_retry_after_terminal_processing_failure(case, monkeypatch):
    from tests.training.test_joint_candidate import same_state

    manager, order, _ = case
    acceptance = manager._apply_acceptance

    def fail(**kwargs):
        raise RuntimeError("controlled post-worker failure")

    monkeypatch.setattr(manager, "_apply_acceptance", fail)
    run, _, _ = manager._submit_joint_candidate_order(order)
    first = terminal(manager, run["job_id"])
    assert first["status"] == "failed" and "post-worker failure" in first["error"]
    stage, = StageManifestStore(manager._job_dir(first["job_id"]) / "stages").list()
    expected = torch.load(stage["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
    monkeypatch.setattr(manager, "_apply_acceptance", acceptance)
    retry, replayed = manager._retry_joint_candidate_order(first["job_id"], idempotency_key="real-spawn-retry")
    assert not replayed
    done = terminal(manager, retry["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    assert done["summary"]["resumed_from_epoch"] == 2
    assert done["summary"]["resume_source_job_id"] == first["job_id"]
    restored, = StageManifestStore(manager._job_dir(done["job_id"]) / "stages").list()
    assert stage["execution_runtime"]["executor"] == restored["execution_runtime"]["executor"] == "node_process"
    actual = torch.load(restored["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
    same_state(expected["state_dict"], actual["state_dict"])
    assert actual["history"] == expected["history"]


@pytest.mark.parametrize("fault", ["dispatch", "directory"])
def test_admission_failure_is_durable_and_not_automatically_retried(case, monkeypatch, fault):
    manager, order, _ = case
    file_preflight(monkeypatch)

    def fail(*args, **kwargs):
        raise OSError("controlled dispatch failure")

    with monkeypatch.context() as patch:
        if fault == "dispatch":
            patch.setattr(manager._pool, "submit", fail)
        else:
            from pathlib import Path

            original = Path.mkdir

            def mkdir(path, *args, **kwargs):
                if path.parent == manager.jobs_dir and len(path.name) == 12:
                    fail()
                return original(path, *args, **kwargs)

            patch.setattr(Path, "mkdir", mkdir)
        with pytest.raises(OSError):
            manager._submit_joint_candidate_order(order, idempotency_key="failed-dispatch")
    failed, _, replayed = manager._submit_joint_candidate_order(order, idempotency_key="failed-dispatch")
    assert replayed and failed["status"] == "failed"
    assert not manager._futures and not manager._cancel_tokens
    with pytest.raises(ValueError):
        manager._retry_joint_candidate_order(failed["job_id"])
    assert len(manager._orders.list_runs()) == 2  # No epoch means no silent restart.


def test_committed_before_snapshot_restart_marks_failed_without_dispatch(case, monkeypatch):
    manager, order, _ = case
    file_preflight(monkeypatch)
    reserve = manager._orders.reserve

    def interrupted(**kwargs):
        reserve(**kwargs)
        raise SystemExit("interrupted after commit")

    with monkeypatch.context() as patch:
        patch.setattr(manager._orders, "reserve", interrupted)
        with pytest.raises(SystemExit):
            manager._submit_joint_candidate_order(order, idempotency_key="restart")
    job_id = manager._orders.get(order["order_id"])["latest_job_id"]
    assert manager._orders.get_run(job_id)["status"] == "pending"
    assert not manager._job_dir(job_id).exists()
    manager.shutdown()
    restarted = JobManager(manager.jobs_dir)
    try:
        current, _, replayed = restarted._submit_joint_candidate_order(order, idempotency_key="restart")
        assert replayed and current["status"] == "failed" and current["job_id"] == job_id
        assert not restarted._futures
        with pytest.raises((ValueError, RuntimeError)):
            restarted._retry_joint_candidate_order(job_id)
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("phase", ["before_reserve", "after_reserve"])
def test_authority_change_prevents_training(case, monkeypatch, phase):
    manager, order, _ = case
    file_preflight(monkeypatch)
    monkeypatch.setattr(manager._runner, "_run_joint_candidate_order", lambda ctx: pytest.fail("changed parent executed"))

    def change():
        parent = manager._orders.get_run("parent")
        manager._orders.upsert_run({**parent, "status": "failed"})

    if phase == "before_reserve":
        reserve = manager._orders.reserve

        def changed(**kwargs):
            change()
            return reserve(**kwargs)

        monkeypatch.setattr(manager._orders, "reserve", changed)
        with pytest.raises(AuthorityChangedError):
            manager._submit_joint_candidate_order(order)
        assert len(manager._orders.list_runs()) == 1
    else:
        enqueue = manager._enqueue_run

        def changed(*args, **kwargs):
            change()
            return enqueue(*args, **kwargs)

        monkeypatch.setattr(manager, "_enqueue_run", changed)
        run, _, _ = manager._submit_joint_candidate_order(order)
        assert terminal(manager, run["job_id"])["status"] == "failed"


def test_concurrent_replay_is_single_dispatch_and_pending_cancel_is_reused(case, monkeypatch):
    manager, order, _ = case
    file_preflight(monkeypatch)
    release, started = threading.Event(), threading.Event()

    def hold():
        started.set()
        assert release.wait(10)

    blocked = manager._pool.submit(hold)
    assert started.wait(5)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            values = list(pool.map(lambda _: manager._submit_joint_candidate_order(order, idempotency_key="same"), range(2)))
        assert sum(not value[2] for value in values) == 1
        job_id = values[0][0]["job_id"]
        assert len(manager._futures) == 1
        assert manager.cancel(job_id, reason="cancel pending candidate")["status"] == "canceled"
        again, _, replayed = manager._submit_joint_candidate_order(order, idempotency_key="same")
        assert replayed and again["status"] == "canceled"
    finally:
        release.set()
        blocked.result(timeout=5)


def test_preflight_rejection_creates_no_order_or_run(case):
    manager, order, _ = case
    changed = deepcopy(order)
    changed["data_bindings"]["joint.training_data"]["checksum"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError):
        manager._submit_joint_candidate_order(changed)
    assert len(manager._orders.list()) == len(manager._orders.list_runs()) == 1


def test_authority_change_during_execution_cannot_be_marked_success(case, monkeypatch):
    manager, order, _ = case
    file_preflight(monkeypatch)

    def change(ctx):
        parent = manager._orders.get_run("parent")
        manager._orders.upsert_run({**parent, "status": "failed"})
        return {}

    monkeypatch.setattr(manager._runner, "_run_joint_candidate_order", change)
    run, _, _ = manager._submit_joint_candidate_order(order)
    assert terminal(manager, run["job_id"])["status"] == "failed"


def test_changed_data_after_reservation_is_rejected_before_optimizer(case, monkeypatch):
    import dsnnml.service.joint_candidate_execution as module

    manager, order, _ = case
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", module.execute_joint_candidate))
    manager._runner = DefaultJobRunner(node_runners=registry)
    enqueue = manager._enqueue_run

    def change(*args, **kwargs):
        from dsnnml.domain.artifacts import ArtifactRef

        ArtifactRef.from_value(order["data_bindings"]["joint.training_data"]).local_path().write_bytes(b"changed data")
        return enqueue(*args, **kwargs)

    monkeypatch.setattr(manager, "_enqueue_run", change)
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("changed data reached optimizer"))
    run, _, _ = manager._submit_joint_candidate_order(order)
    result = terminal(manager, run["job_id"])
    assert result["status"] == "failed" and "checksum" in result["error"].lower()


@pytest.mark.parametrize("unsupported", ["process", "custom_runner"])
def test_unsupported_execution_mode_refused_before_preflight(case, monkeypatch, unsupported):
    manager, order, _ = case
    monkeypatch.setattr(lifecycle, "_preflight", lambda *a: pytest.fail("unsupported mode read parent"))
    if unsupported == "process":
        monkeypatch.setattr(manager, "_execution_mode", "process")
    else:
        monkeypatch.setattr(manager, "_runner", lambda ctx: {})
    with pytest.raises(ValueError):
        manager._submit_joint_candidate_order(order)
    assert len(manager._orders.list_runs()) == 1
