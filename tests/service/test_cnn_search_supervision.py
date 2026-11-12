import hashlib
import json
import os
from dataclasses import replace

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_search_journal import SearchJournal
from dsnnml.service.cnn_search_supervision import record_abnormal_exit
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_cnn_resume import _data
from tests.service.test_cnn_search_partial import context


def request_for(ctx):
    return NodeExecutionRequest("supervised-test", NodeExecutionEnvelope(
        graph_id="cnn-grid", component=ctx.component, node_id=ctx.node_id,
        stage_id=ctx.stage_id, input_ports=("training_data",), output_ports=("predictions",),
        inputs=ctx.inputs, parameters=ctx.parameters, execution_fingerprint=ctx.execution_fingerprint,
    ), ctx.runtime)


def journal_for(tmp_path):
    data = _data(tmp_path / "data.npz")
    ctx = context(tmp_path / "source", data, batch=True)
    journal = SearchJournal(ctx.runtime.local_workspace() / "hpo" / ("a" * 32), ctx)
    return request_for(ctx), journal


def test_receipt_binds_exact_journal_and_never_authorizes(tmp_path):
    request, journal = journal_for(tmp_path)
    before = journal.path.read_bytes()
    path = record_abnormal_exit(request, 10., 23)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["journal_sha256"] == hashlib.sha256(before).hexdigest()
    assert receipt["journal_size_bytes"] == len(before)
    assert receipt["recovery_authorized"] is False
    assert receipt["elapsed_seconds_upper_bound"] == 10.
    assert journal.path.read_bytes() == before
    with pytest.raises(FileExistsError):
        record_abnormal_exit(request, 11., 23)


@pytest.mark.parametrize("elapsed", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_elapsed_rejected(tmp_path, elapsed):
    request, journal = journal_for(tmp_path)
    with pytest.raises(ValueError, match="elapsed time"):
        record_abnormal_exit(request, elapsed, 23)
    assert not (journal.attempt / "supervised-exit.json").exists()


@pytest.mark.parametrize("phase", ["failed", "canceled", "completed"])
def test_terminal_search_not_sealed(tmp_path, phase):
    request, journal = journal_for(tmp_path)
    journal.transition(phase)
    assert record_abnormal_exit(request, 10., 23) is None


@pytest.mark.parametrize("fault", ["identity", "time", "size", "ambiguous"])
def test_untrusted_journal_rejected(tmp_path, fault):
    request, journal = journal_for(tmp_path)
    if fault == "identity":
        journal.transition("initialized", run_id="different")
    elif fault == "time":
        state = json.loads(journal.path.read_text(encoding="utf-8"))
        state["elapsed_seconds_observed"] = 20
        journal.path.write_text(json.dumps(state), encoding="utf-8")
    elif fault == "size":
        journal.path.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    else:
        (journal.attempt.parent / ("b" * 32)).mkdir()
    with pytest.raises(ValueError):
        record_abnormal_exit(request, 10., 23)
    assert not (journal.attempt / "supervised-exit.json").exists()


def test_non_search_and_normal_exit_ignored(tmp_path):
    request, _ = journal_for(tmp_path)
    assert record_abnormal_exit(request, 10., 0) is None
    assert record_abnormal_exit(request, 10., None) is None
    ordinary = replace(request, envelope=replace(request.envelope, parameters={}))
    assert record_abnormal_exit(ordinary, 10., 23) is None


class _ExitAfterCheckpoint(CancellationToken):
    def raise_if_requested(self, safe_point=""):
        if safe_point == "cnn_batch_checkpoint_complete":
            os._exit(23)
        super().raise_if_requested(safe_point)


def _hard_exit_cnn(ctx):
    ctx.cancellation_token = _ExitAfterCheckpoint()
    return execute_cnn_field(ctx)


def _exit_without_search(ctx):
    os._exit(23)


def test_preexisting_search_cannot_be_attributed_to_new_worker(tmp_path):
    request, journal = journal_for(tmp_path)
    before = journal.path.read_bytes()
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _exit_without_search))
    with pytest.raises(NodeExecutionError, match="exitcode=23"):
        NodeProcessExecutor().execute(registry, request)
    assert not (journal.attempt / "supervised-exit.json").exists()
    assert journal.path.read_bytes() == before


def test_actual_worker_hard_exit_records_evidence_but_retry_stays_closed(tmp_path):
    data = _data(tmp_path / "data.npz")
    ctx = context(tmp_path / "source", data, batch=True)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _hard_exit_cnn))
    with pytest.raises(NodeExecutionError, match="exitcode=23"):
        NodeProcessExecutor().execute(registry, request_for(ctx))
    receipt_path, = (tmp_path / "source/hpo").glob("*/supervised-exit.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    state_path = receipt_path.with_name("search-state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["phase"] == "trial_running"
    assert state["active_checkpoint"]["checkpoint_pointer"]["manifest"]["completed_batches"] == 1
    assert receipt["elapsed_seconds_upper_bound"] >= state["elapsed_seconds_observed"]
    assert receipt["journal_sha256"] == hashlib.sha256(state_path.read_bytes()).hexdigest()
    from dsnnml.service.cnn_search_exit_evidence import inspect_supervised_exit

    inspected = inspect_supervised_exit(request_for(ctx), receipt_path.parent)
    assert inspected["evidence_status"] == "verified" and inspected["recovery_authorized"] is False
    assert inspected["elapsed_seconds_upper_bound"] == (
        state["prior_elapsed_seconds"] + receipt["elapsed_seconds_upper_bound"])
    assert inspected["reserved_epochs"] == state["reserved_epochs"]
    if os.name == "nt":
        assert receipt["schema_version"] == "1.1"
        assert inspected["tree_exit_status"] == "observed_empty_owned_job"
        assert receipt["tree_observation"]["active_processes"] == 0
        assert receipt_path.with_name("supervised-request.json").read_bytes() == request_for(ctx).to_json().encode("utf-8")
    with pytest.raises(ValueError, match="without a terminal budget record"):
        execute_cnn_field(context(tmp_path / "retry", data, "source", batch=True))


def test_receipt_failure_preserves_worker_exit_error(tmp_path, monkeypatch):
    import dsnnml.service.cnn_search_supervision as supervision

    def fail(*args, **kwargs):
        raise OSError("injected evidence write failure")

    monkeypatch.setattr(supervision, "record_abnormal_exit", fail)
    data = _data(tmp_path / "data.npz")
    ctx = context(tmp_path / "source", data, batch=True)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _hard_exit_cnn))
    with pytest.raises(NodeExecutionError, match="exitcode=23"):
        NodeProcessExecutor().execute(registry, request_for(ctx))
    assert not list((tmp_path / "source/hpo").glob("*/supervised-exit.json"))
