"""Parent authority and private child deadlines; tiny probes, no model training."""

import hashlib
import os
import pickle
import time

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor, NodeWorkerError, _WorkerBudgetDeadline
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_node_worker import _cancel_probe, _process_probe, _request

windows_budget_transport = pytest.mark.skipif(
    os.name != "nt", reason="budget transport requires Windows spawn parent containment"
)


@pytest.mark.skipif(os.name == "nt", reason="actual non-Windows fail-closed contract")
@pytest.mark.parametrize("start_method", ["spawn", "fork"])
@pytest.mark.parametrize("field,error,message", [
    ("remaining_budget", ValueError, "budget transport requires Windows spawn"),
    ("on_process_stopped", TypeError, "requires a trusted Windows callback"),
])
def test_unsupported_platform_rejects_before_context_hooks_or_launch(
        tmp_path, monkeypatch, start_method, field, error, message):
    import multiprocessing

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported transport must not invoke hooks or launch a worker")

    executor = NodeProcessExecutor()
    executor._mp_context = multiprocessing.get_context(start_method)
    monkeypatch.setattr(executor, "_context", forbidden)
    monkeypatch.setattr(executor._mp_context, "Process", forbidden)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    before = list(tmp_path.iterdir())
    with pytest.raises(error, match=message):
        executor.execute(registry, _request(tmp_path), before_process_start=forbidden,
                         **{field: forbidden})
    assert list(tmp_path.iterdir()) == before


def _child_budget_probe(context):
    first = context.remaining_budget()
    time.sleep(.03)
    second = context.remaining_budget()
    return NodeExecutionResult(metrics={"first": first, "second": second, "pid": os.getpid()})


@windows_budget_transport
def test_child_receives_fixed_deadline_not_parent_callable(tmp_path):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ChildBudgetProbe", _child_budget_probe))
    request = _request(tmp_path, component="ChildBudgetProbe")
    parent = os.getpid()
    started = time.monotonic()

    def remaining():
        assert os.getpid() == parent
        return 10 - (time.monotonic() - started)

    result = NodeProcessExecutor(timeout_seconds=10).execute(registry, request, remaining_budget=remaining)
    assert 0 < result.metrics["second"] < result.metrics["first"] < 10
    assert result.metrics["pid"] != parent
    assert "deadline" not in request.to_json() and "remaining_budget" not in request.to_json()


@windows_budget_transport
def test_budget_requires_containment_even_when_executor_default_is_false(tmp_path, monkeypatch):
    from dsnnml.service import node_worker as worker

    monkeypatch.setattr(worker, "create_windows_job", lambda process: (None, "injected containment failure"))
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    with pytest.raises(NodeExecutionError, match="parent-death containment"):
        NodeProcessExecutor(timeout_seconds=10).execute(
            registry, _request(tmp_path), remaining_budget=lambda: 10)
    assert not (tmp_path / "process-probe-count.txt").exists()


def test_child_deadline_never_resets_and_rejects_other_owner(monkeypatch):
    from dsnnml.service import node_worker as worker

    ticks = [1000000000]
    monkeypatch.setattr(worker.time, "monotonic_ns", lambda: ticks[0])
    bootstrap = {"deadline_ns": 2000000000, "request_sha256": hashlib.sha256(b"request").hexdigest()}
    clock = _WorkerBudgetDeadline(bootstrap, "request", os.getppid())
    assert clock() == 1
    bootstrap["deadline_ns"] = 999999999999  # detached after construction
    ticks[0] += 2000000000
    assert clock() == 0
    with pytest.raises(TypeError, match="another owner"):
        pickle.dumps(clock)
    ticks[0] -= 1
    with pytest.raises(NodeWorkerError, match="clock"):
        clock()
    monkeypatch.setattr(worker.os, "getppid", lambda: -1)
    with pytest.raises(NodeWorkerError, match="owner"):
        clock()


@pytest.mark.parametrize("bootstrap", [None, {}, {"deadline_ns": True, "request_sha256": "a" * 64},
    {"deadline_ns": 100, "request_sha256": "a" * 64}])
def test_child_rejects_invalid_or_wrong_request_bootstrap(bootstrap):
    with pytest.raises(NodeWorkerError, match="bootstrap"):
        _WorkerBudgetDeadline(bootstrap, "request", os.getppid())


@pytest.mark.parametrize("value", [0, -1, True, None, float("nan"), float("inf")])
@windows_budget_transport
def test_invalid_or_expired_budget_never_launches(tmp_path, value):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    with pytest.raises(NodeExecutionError, match="budget"):
        NodeProcessExecutor().execute(registry, _request(tmp_path), remaining_budget=lambda: value)
    assert not (tmp_path / "process-probe-count.txt").exists()


@windows_budget_transport
def test_failed_post_start_check_does_not_release_child(tmp_path):
    calls = []

    def remaining():
        calls.append(1)
        return 10 if len(calls) == 1 else 0

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    with pytest.raises(NodeExecutionError, match="budget exhausted"):
        NodeProcessExecutor(timeout_seconds=10).execute(
            registry, _request(tmp_path), remaining_budget=remaining)
    assert len(calls) == 2
    assert not (tmp_path / "process-probe-count.txt").exists()


@pytest.mark.parametrize("expired", [False, True])
@windows_budget_transport
def test_running_authority_failure_terminates_worker(tmp_path, expired):
    def remaining():
        if (tmp_path / "cancel-probe-started").exists():
            if expired:
                return 0
            raise ValueError("budget authority revoked")
        return 10

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CancelProbe", _cancel_probe))
    message = "budget exhausted" if expired else "authority revoked"
    with pytest.raises(NodeExecutionError, match=message) as failure:
        NodeProcessExecutor(timeout_seconds=10).execute(
            registry, _request(tmp_path, component="CancelProbe"), remaining_budget=remaining)
    assert failure.value.__cause__.process_termination


@windows_budget_transport
def test_result_cannot_be_accepted_after_budget_expires(tmp_path, monkeypatch):
    from dsnnml.service.node_runner import NodeExecutionResult

    decoded = []
    original = NodeExecutionResult.from_transport_dict

    def decode(value):
        result = original(value)
        decoded.append(True)
        return result

    monkeypatch.setattr(NodeExecutionResult, "from_transport_dict", staticmethod(decode))
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    with pytest.raises(NodeExecutionError, match="budget exhausted"):
        NodeProcessExecutor(timeout_seconds=10).execute(registry, _request(tmp_path),
            remaining_budget=lambda: 0 if decoded else 10)
    assert decoded == [True]


@windows_budget_transport
def test_budget_is_parent_local_and_restore_does_not_relaunch(tmp_path):
    pid = os.getpid()
    calls = []
    started = []

    def remaining():
        assert os.getpid() == pid and started == [True]
        calls.append(1)
        return 10

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    observer = StageManifestStore(tmp_path / "stages")
    executor = NodeProcessExecutor(timeout_seconds=10)
    result = executor.execute(registry, _request(tmp_path), observer=observer,
        before_process_start=lambda: started.append(True), remaining_budget=remaining)
    count = len(calls)
    assert result.metrics == {"process_count": 1} and count >= 3
    restored = executor.execute(registry, _request(tmp_path), observer=observer,
        before_process_start=lambda: pytest.fail("unexpected restart"), remaining_budget=remaining)
    assert restored.cache_hit and len(calls) == count


@windows_budget_transport
def test_real_reservation_clock_is_consumed_by_start_hook(tmp_path):
    from dsnnml.service.cnn_control_budget_clock import start_control_budget_clock
    from tests.service.test_cnn_control_budget import reserve, setup

    repo, plan = setup(tmp_path / "repository")
    reservation = reserve(repo, plan)
    clocks = []
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    result = NodeProcessExecutor(timeout_seconds=10).execute(
        registry, _request(tmp_path),
        before_process_start=lambda: clocks.append(start_control_budget_clock(repo, reservation)),
        remaining_budget=lambda: clocks[0]())
    assert result.metrics == {"process_count": 1}
    assert 0 < clocks[0]() < 10
    # Executor alone never settles or grants CNN training permission.
    assert repo.get_run("root")["cnn_control_budget"]["active"] == "op.1"
