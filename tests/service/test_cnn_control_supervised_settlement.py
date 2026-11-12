"""Actual node exit to persisted budget settlement; no CNN training."""

import os
import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.cnn_control_budget import FIELD, settle_control_budget
from dsnnml.service.cnn_control_budget_clock import start_control_budget_clock
from dsnnml.service.cnn_control_budget_exit import persist_control_budget_exit
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_cnn_control_request_binding import prepared, reservation
from tests.service.test_node_worker_budget import _child_budget_probe

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned-tree exit receipt and settlement")


def _fail(context):
    raise ValueError("probe failed without training")


def _wait(context):
    while True:
        time.sleep(.02)


@pytest.mark.parametrize("outcome", ["success", "failed", "timeout", "canceled"])
def test_owned_exit_persists_and_settles_actual_request(tmp_path, outcome):
    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    raw = request.to_json().encode("utf-8")
    clocks, observations = [], []
    token = CancellationToken()
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder",
        {"success": _child_budget_probe, "failed": _fail, "timeout": _wait, "canceled": _wait}[outcome]))

    def stopped(value):
        observations.append(value)
        persist_control_budget_exit(repo, "root", "op.1", raw, value)
        settle_control_budget(repo, "root", "op.1")

    def start():
        clocks.append(start_control_budget_clock(repo, reserved, request=request, plan=plan))
        if outcome == "canceled":
            token.request("test cancellation")

    def execute():
        return NodeProcessExecutor(timeout_seconds=.2 if outcome == "timeout" else 10,
            cancel_grace_seconds=.1).execute(registry, request, before_process_start=start,
                remaining_budget=lambda: clocks[0](), on_process_stopped=stopped, cancellation_token=token)

    if outcome == "success":
        assert execute().metrics["first"] > 0
    else:
        with pytest.raises(CancellationRequested if outcome == "canceled" else NodeExecutionError):
            execute()
    assert len(observations) == 1
    assert observations[0]["tree"]["active_processes"] == 0
    assert observations[0]["timed_out"] is (outcome == "timeout")
    ledger = repo.get_run("root")[FIELD]
    assert ledger["active"] is None and ledger["operations"]["op.1"]["state"] == "settled"
    assert ledger["charged_ms"] > 0
    assert settle_control_budget(repo, "root", "op.1")["replayed"] is True


@pytest.mark.parametrize("fault", ["callback", "proof"])
def test_missing_receipt_or_failed_persistence_never_returns_success(tmp_path, monkeypatch, fault):
    from dsnnml.service import node_worker

    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    clocks, calls = [], []
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _child_budget_probe))
    if fault == "proof":
        monkeypatch.setattr(node_worker, "observe_owned_windows_job_exit", lambda *a, **kw: None)

    def stopped(value):
        calls.append(value)
        raise OSError("injected receipt write failure")

    with pytest.raises(NodeExecutionError, match="unproven|write failure"):
        NodeProcessExecutor(timeout_seconds=10).execute(registry, request,
            before_process_start=lambda: clocks.append(start_control_budget_clock(
                repo, reserved, request=request, plan=plan)), remaining_budget=lambda: clocks[0](),
            on_process_stopped=stopped)
    assert len(calls) == (1 if fault == "callback" else 0)
    assert repo.get_run("root")[FIELD]["active"] == "op.1"


def test_failed_process_start_has_no_invented_tree_receipt(tmp_path, monkeypatch):
    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    clocks, calls = [], []
    executor = NodeProcessExecutor(timeout_seconds=10)
    original = executor._mp_context.Process

    def process(*args, **kwargs):
        result = original(*args, **kwargs)

        def fail():
            raise OSError("injected spawn failure")

        result.start = fail
        return result

    monkeypatch.setattr(executor._mp_context, "Process", process)
    with pytest.raises(NodeExecutionError, match="spawn failure"):
        executor.execute(NodeRunnerRegistry(), request,
            before_process_start=lambda: clocks.append(start_control_budget_clock(
                repo, reserved, request=request, plan=plan)), remaining_budget=lambda: clocks[0](),
            on_process_stopped=lambda value: calls.append(value))
    assert calls == []
    ledger = repo.get_run("root")[FIELD]
    assert ledger["active"] == "op.1" and ledger["charged_ms"] == 10000
    assert ledger["operations"]["op.1"]["state"] == "started"
