"""Actual finalization stop evidence, including committed but lost responses."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_seed_root_finalization_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization import ROOT_COMPLETION_FIELD, ROOT_FINALIZATION_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof, _paused_proof
from tests.service.test_tpe_seed_root_completion import published_root


def _controlled(context, crash):
    import torch

    from dsnnml.service import tpe_seed_root_finalization as finalization

    def forbidden(*args, **kwargs):
        raise AssertionError("finalization trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    if crash == "precommit":
        publish = finalization._publish

        def stop(path, value):
            publish(path, value)
            if path.name == "entry.json":
                os._exit(85)
        finalization._publish = stop
    result = supervision._root_finalization_worker(context)
    if crash == "postcommit":
        os._exit(85)
    return result


def _normal(context):
    return _controlled(context, None)


def _precommit(context):
    return _controlled(context, "precommit")


def _postcommit(context):
    return _controlled(context, "postcommit")


def _paused_after_claim(context):
    from dsnnml.service import tpe_seed_root_finalization as finalization

    finalization.inspect_root_completion_verification = lambda *args, **kwargs: _paused_proof(context)
    return _controlled(context, None)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned finalization controls")
@pytest.mark.parametrize("mode", ["cancel", "timeout", "stop_write_failure"])
def test_finalization_controls_preserve_state_without_fabricated_stop(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    files = _files(root)
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_finalization_worker",
                        _postcommit if mode == "stop_write_failure" else _paused_after_claim)
    if mode == "timeout":
        monkeypatch.setattr(supervision, "NodeProcessExecutor",
                            lambda **kwargs: NodeProcessExecutor(**{**kwargs, "timeout_seconds": 15}))
    attempts = []
    if mode == "stop_write_failure":
        publish = supervision._publish

        def fail_stop(path, value):
            if path.name in {"seeded-tpe-root-finalization-exit.json", "seeded-tpe-root-finalization-exit-recovered.json"}:
                attempts.append(path)
                raise OSError("injected finalization stop write failure")
            return publish(path, value)
        monkeypatch.setattr(supervision, "_publish", fail_stop)
    marker = root / "test-completion-proof-paused"
    token = _CancelAtProof(marker) if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        supervision.execute_owned_root_finalization(repository, tmp_path, "run", cancellation_token=token)
    current = repository.get_run("run")
    if mode == "stop_write_failure":
        assert len(attempts) == 2 and "exitcode=85" in str(failure.value)
        assert "injected finalization stop write failure" in str(failure.value.__cause__.exit_evidence_error)
        assert not hasattr(failure.value, "seeded_root_finalization_stopped")
        assert not (root / "seeded-tpe-root-finalization-exit.json").exists()
        assert not (root / "seeded-tpe-root-finalization-exit-recovered.json").exists()
        assert current["status"] == "succeeded" and ROOT_COMPLETION_FIELD in current
        assert current[ROOT_FINALIZATION_FIELD]["phase"] == "completed"
    else:
        assert marker.exists()
        stopped = failure.value.seeded_root_finalization_stopped
        bill = before["run"][supervision.ROOT_VERIFICATION_FIELD]
        assert stopped["tree_exit_status"] == "observed_empty_owned_job"
        assert stopped["timed_out"] == (mode == "timeout") and not stopped["run_success_authorized"]
        assert stopped["elapsed_seconds_upper_bound"] >= stopped["process_elapsed_seconds_upper_bound"] > 0
        assert stopped["charged_seconds"] == bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
        assert stopped["remaining_seconds"] == max(0., bill["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
        assert current["status"] == "running" and ROOT_COMPLETION_FIELD not in current
        assert current[ROOT_FINALIZATION_FIELD]["phase"] == ("canceled" if mode == "cancel" else "finalizing")
        assert not (root / "seeded-tpe-root-completion").exists()
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises((ValueError, FileNotFoundError)):
        complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned finalization")
@pytest.mark.parametrize("mode", ["normal", "precommit", "postcommit"])
def test_owned_finalization_preserves_stop_and_never_reexecutes(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    files = _files(root)
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_finalization_worker",
                        {"normal": _normal, "precommit": _precommit, "postcommit": _postcommit}[mode])
    if mode == "normal":
        result = supervision.execute_owned_root_finalization(repository, tmp_path, "run")
        assert not result["already_completed"]
        stopped = result["stopped"]
    else:
        with pytest.raises(NodeExecutionError, match="exitcode=85") as failure:
            supervision.execute_owned_root_finalization(repository, tmp_path, "run")
        stopped = failure.value.seeded_root_finalization_stopped
    assert stopped["exitcode"] == (0 if mode == "normal" else 85)
    assert not stopped["timed_out"] and not stopped["run_success_authorized"]
    assert stopped["tree_exit_status"] == "observed_empty_owned_job"
    assert stopped["elapsed_seconds_upper_bound"] >= stopped["process_elapsed_seconds_upper_bound"] > 0
    bill = before["run"][supervision.ROOT_VERIFICATION_FIELD]
    assert stopped["charged_seconds"] == bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert stopped["remaining_seconds"] == max(0., bill["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
    current = repository.get_run("run")
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    if mode == "precommit":
        assert current["status"] == "running" and ROOT_COMPLETION_FIELD not in current
        assert current[ROOT_FINALIZATION_FIELD]["phase"] == "finalizing"
        with pytest.raises(ValueError, match="consumed"):
            complete_seeded_root_run(repository, tmp_path, "run")
    else:
        assert current["status"] == "succeeded" and current["acceptance_status"] == "failed"
        assert complete_seeded_root_run(repository, tmp_path, "run") == (current, True)
    assert repository.get_run("run") == current and _files(root) == after
    context = prepare_seeded_tpe_order(before["order"], root, "run")["context"]
    request = supervision.NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    assert supervision.inspect_root_finalization_stopped(request, before) == stopped
    # A persisted start without its actual stop cannot authorize an observation.
    receipt = root / "seeded-tpe-root-finalization-exit.json"
    receipt.rename(root / "test-held-finalization-exit.json")
    with pytest.raises((ValueError, FileNotFoundError)):
        supervision.inspect_root_finalization_stopped(request, before)
    if mode != "precommit":
        with pytest.raises((ValueError, FileNotFoundError)):
            complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current
