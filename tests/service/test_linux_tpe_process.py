"""Private Linux stage checks; these do not open TPE API or certify recovery."""
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import threading
import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import linux_tpe_process as stage
from dsnnml.service.node_runner import (
    FunctionNodeRunner, NodeExecutionEnvelope, NodeExecutionRequest,
    NodeExecutionResult, NodeRunnerRegistry, NodeRuntimeResources,
)
from dsnnml.service.node_worker import NodeWorkerError, NodeWorkerTimeoutError

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owned processes")


def _request(root, mode="success"):
    return NodeExecutionRequest(
        request_id="linux-tpe-probe", envelope=NodeExecutionEnvelope(
            graph_id="probe", component="Probe", node_id="probe", stage_id="search",
            parameters={"mode": mode}, execution_fingerprint="a" * 64),
        runtime=NodeRuntimeResources.from_local_workspace("probe", root, device="cpu"))


def _probe(context):
    root = context.runtime.local_workspace()
    (root / "worker.pid").write_text(str(os.getpid()), encoding="utf-8")
    mode = context.parameters["mode"]
    if mode == "error":
        raise ValueError("synthetic stage rejection")
    if mode == "exit":
        os._exit(7)
    if mode == "descendants":
        pid = os.fork()
        if pid == 0:
            os.setsid()
            child = os.fork()
            if child == 0:
                (root / "grandchild.pid").write_text(str(os.getpid()), encoding="utf-8")
                while True:
                    time.sleep(.05)
            while True:
                time.sleep(.05)
        deadline = time.monotonic() + 3
        while not (root / "grandchild.pid").exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("descendant not started")
            time.sleep(.01)
    if mode == "wait":
        while True:
            time.sleep(.02)  # deliberately uncooperative owned worker
    first = context.remaining_budget()
    time.sleep(.02)
    second = context.remaining_budget()
    return NodeExecutionResult(metrics={"first_budget": first, "second_budget": second,
                                       "pid": os.getpid()})


def _registry():
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("Probe", _probe))
    return registry


def _execute(root, mode="success", **kwargs):
    args = dict(directory=root / "stage", timeout_seconds=30,
                remaining_budget=lambda: 30., before_process_start=lambda: None)
    args.update(kwargs)
    return stage.execute(_registry(), _request(root, mode), **args)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _await(path, seconds=15):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() >= deadline:
            raise AssertionError("owned probe marker absent: %s" % path)
        time.sleep(.02)


def test_owned_success_and_deadline_transport(tmp_path):
    observations = []
    result = _execute(tmp_path, on_process_stopped=observations.append)
    assert 0 < result.metrics["second_budget"] < result.metrics["first_budget"] < 30
    assert result.metrics["pid"] != os.getpid()
    assert len(observations) == 1
    receipt = observations[0]
    assert receipt["reason"] == "completed"
    assert receipt["recovery_authorized"] is False
    assert receipt["tree"]["active_processes"] == 0
    assert receipt["tree"]["exitcode"] == 0
    assert not Path("/proc/%s" % result.metrics["pid"]).exists()


@pytest.mark.parametrize("mode,match", [("error", "synthetic stage rejection"),
                                        ("exit", "without successful completion")])
def test_worker_failure_is_not_success_or_relaunch(tmp_path, mode, match):
    observations = []
    with pytest.raises(NodeWorkerError, match=match):
        _execute(tmp_path, mode, on_process_stopped=observations.append)
    assert len(observations) == 1
    assert observations[0]["recovery_authorized"] is False
    assert (tmp_path / "stage" / "launch.json").exists()
    with pytest.raises(FileExistsError):
        _execute(tmp_path, mode)


def test_changed_response_after_stop_callback_is_refused(tmp_path):
    def change(_):
        path = tmp_path / "stage" / "response.json"
        response = _read(path)
        response["result"]["metrics"]["pid"] = 0
        path.write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(NodeWorkerError, match="changed before consumption"):
        _execute(tmp_path, on_process_stopped=change)


def test_timeout_reaps_uncooperative_worker(tmp_path):
    observations = []
    with pytest.raises(NodeWorkerTimeoutError, match="deadline"):
        _execute(tmp_path, "wait", timeout_seconds=6, on_process_stopped=observations.append)
    assert observations[0]["reason"] == "deadline"
    assert observations[0]["tree"]["active_processes"] == 0
    assert not Path("/proc/%s" % observations[0]["tree"]["child_pid"]).exists()


def test_cancellation_keeps_proof_not_retry_authority(tmp_path):
    token = CancellationToken()
    errors = []
    def cancel():
        try:
            _await(tmp_path / "worker.pid")
            token.request("test cancellation")
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=cancel)
    thread.start()
    try:
        with pytest.raises(CancellationRequested):
            _execute(tmp_path, "wait", cancellation_token=token)
    finally:
        thread.join(16)
    assert not thread.is_alive() and not errors
    receipt = _read(tmp_path / "stage" / "stopped.json")
    assert receipt["reason"] == "owner_cancel"
    assert receipt["recovery_authorized"] is False


def test_descendants_escaping_process_group_are_reaped(tmp_path):
    result = _execute(tmp_path, "descendants")
    receipt = _read(tmp_path / "stage" / "stopped.json")
    assert receipt["tree"]["reaped_processes"] >= 3
    assert not Path("/proc/%s" % result.metrics["pid"]).exists()
    assert not Path("/proc/%s" % (tmp_path / "grandchild.pid").read_text()).exists()


@pytest.mark.parametrize("file", ["request.json", "launch.json", "binding.json", "response.json"])
def test_changed_stage_files_are_rejected(tmp_path, file):
    _execute(tmp_path)
    directory = tmp_path / "stage"
    launch = _read(directory / "launch.json")
    pid = _read(directory / "stopped.json")["tree"]["supervisor_pid"]
    path = directory / file
    data = _read(path)
    data["unexpected"] = "changed"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NodeWorkerError):
        stage.inspect_stopped(directory, _request(tmp_path), launch, pid)


@pytest.mark.parametrize("remaining", [0, -1, float("nan"), float("inf"), True])
def test_invalid_remaining_budget_never_starts_worker(tmp_path, remaining):
    with pytest.raises(NodeWorkerTimeoutError):
        _execute(tmp_path, remaining_budget=lambda: remaining)
    assert not (tmp_path / "worker.pid").exists()
    assert not (tmp_path / "stage" / "launch.json").exists()


def test_start_callback_does_not_reset_budget(tmp_path):
    with pytest.raises(NodeWorkerTimeoutError):
        _execute(tmp_path, timeout_seconds=.05, before_process_start=lambda: time.sleep(.1))
    assert not (tmp_path / "worker.pid").exists()


def test_directory_escape_refused_before_start(tmp_path):
    with pytest.raises(ValueError, match="outside owned workspace"):
        _execute(tmp_path, directory=tmp_path.parent / "escape")


@pytest.mark.parametrize("fault", ["grant", "active", "bool_pid", "unknown", "missing", "identity"])
def test_invalid_stopped_claim_is_not_accepted(tmp_path, fault):
    _execute(tmp_path)
    directory = tmp_path / "stage"
    launch = _read(directory / "launch.json")
    stopped = _read(directory / "stopped.json")
    pid = stopped["tree"]["supervisor_pid"]
    if fault == "grant":
        stopped["recovery_authorized"] = True
    elif fault == "active":
        stopped["tree"]["active_processes"] = 1
    elif fault == "bool_pid":
        stopped["tree"]["child_pid"] = True
    elif fault == "unknown":
        stopped["extra"] = "not allowed"
    elif fault == "missing":
        (directory / "stopped.json").unlink()
    elif fault == "identity":
        binding = _read(directory / "binding.json")
        binding["worker"]["identity"]["created"] += 1
        (directory / "binding.json").write_bytes(stage.encoded(binding))
        stopped["binding_sha256"] = stage._hash(stage.encoded(binding))
    if fault != "missing":
        (directory / "stopped.json").write_bytes(stage.encoded(stopped))
    with pytest.raises((NodeWorkerError, ValueError, OSError)):
        stage.inspect_stopped(directory, _request(tmp_path), launch, pid)


def _real_tpe(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    order = _read(context.runtime.local_workspace().parent / "order.json")
    prepared = prepare_tpe_order(order, context.runtime.local_workspace(), context.runtime.run_id)
    assert prepared["context"].envelope == context.envelope
    result = execute_tpe_cnn_trials(context, prepared["spec"],
        timeout_seconds=prepared["timeout_seconds"], max_reserved_epochs=prepared["max_reserved_epochs"])
    return NodeExecutionResult(outputs=result["terminal"])


def test_one_real_cpu_candidate_in_owned_stage_preserves_budget_and_checkpoint(tmp_path):
    # No export/publication or retry here. Full lifecycle remains a separate gate.
    from tests.service.test_tpe_supervision import prepared
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    order, _, root = prepared(tmp_path, candidates=1, max_reserved_epochs=2, timeout_seconds=30)
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(epochs=1, channels=[2])
    parameters["hpo"]["max_reserved_epochs"] = 1
    compiled = prepare_tpe_order(order, root, "run")
    context = compiled["context"]
    request = NodeExecutionRequest("run:%s:%s" % (context.stage_id, context.node_id),
                                   context.envelope, context.runtime)
    (tmp_path / "order.json").write_text(json.dumps(order), encoding="utf-8")
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _real_tpe))
    result = stage.execute(registry, request, directory=root / "owned-stage", timeout_seconds=30,
                          remaining_budget=lambda: 30., before_process_start=lambda: None)
    assert result.outputs["phase"] == "trials_completed"
    assert result.outputs["reserved_epochs"] == 1
    assert result.outputs["recovery_authorized"] is False
    assert list(root.rglob("*.pt")), "trained checkpoint must remain"
    assert not list(root.rglob("*.onnx")), "search stage must not perform delivery"
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        stage.execute(registry, request, directory=root / "owned-stage", timeout_seconds=30,
                      remaining_budget=lambda: 30., before_process_start=lambda: None)
    assert {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def _owner(root):
    _execute(Path(root), "wait")


def test_real_owner_exit_leaves_observation_without_grant(tmp_path):
    owner = multiprocessing.get_context("spawn").Process(target=_owner, args=(str(tmp_path),))
    owner.start()
    try:
        _await(tmp_path / "worker.pid")
        owner.kill()
        owner.join(5)
        _await(tmp_path / "stage" / "stopped.json", 8)
        receipt = _read(tmp_path / "stage" / "stopped.json")
        assert receipt["reason"] == "owner_lost"
        assert receipt["recovery_authorized"] is False
        assert receipt["tree"]["active_processes"] == 0
        assert not Path("/proc/%s" % receipt["tree"]["child_pid"]).exists()
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def test_guardian_loss_refuses_stopped_claim(tmp_path):
    errors = []
    def kill_guardian():
        try:
            _await(tmp_path / "worker.pid")
            binding = _read(tmp_path / "stage" / "binding.json")
            os.kill(binding["guardian"]["identity"]["pid"], signal.SIGKILL)
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=kill_guardian)
    thread.start()
    try:
        with pytest.raises(NodeWorkerError, match="no trusted stopped"):
            _execute(tmp_path, "wait")
    finally:
        thread.join(16)
    assert not thread.is_alive() and not errors
    assert not (tmp_path / "stage" / "stopped.json").exists()
