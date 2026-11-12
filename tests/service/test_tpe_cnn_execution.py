"""Internal real TPE/CNN loop acceptance, not public HTTP or recovery acceptance."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_journal import TPEProposalJournal
from tests.service.test_cnn_resume import _context, _data, _Interrupt


def setup(tmp_path):
    pytest.importorskip("optuna")
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
                       parameters={"epochs": 1, "channels": [2]})
    spec = {"version": "finite-tpe-replay-v1", "optuna_version": "4.5.0",
            "space": {"lr": [0.003, 0.001]}, "seed": 7, "startup_trials": 2,
            "max_trials": 2, "max_suggestions": 8}
    return context, spec


def terminal(context):
    return json.loads((context.runtime.local_workspace() / "tpe/attempt-terminal.json").read_text())


def test_two_real_candidates_reserve_train_validate_and_settle(tmp_path, monkeypatch):
    context, spec = setup(tmp_path)
    calls = []
    original = torch.optim.Adam.step
    def counted(self, *a, **k):
        calls.append(1)
        return original(self, *a, **k)
    monkeypatch.setattr(torch.optim.Adam, "step", counted)
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("trial loop exported"))
    result = execute_tpe_cnn_trials(context, spec)
    assert len(calls) == 6  # 2 candidates * ceil(9 training rows / batch size 4).
    state = result["journal"]["state"]
    assert len(state["receipts"]) == 2 and state["epoch_budget"]["reserved"] == 2
    assert {r["record"]["parameters"]["lr"] for r in state["receipts"]} == {0.003, 0.001}
    receipt = terminal(context)
    assert receipt == result["terminal"]
    assert receipt["phase"] == "trials_completed" and receipt["recovery_authorized"] is False
    assert receipt["journal_sha256"] == result["journal"]["sha256"]
    assert receipt["elapsed_seconds_total"] == receipt["elapsed_seconds_observed"] > 0
    assert receipt["prior_elapsed_seconds"] == 0
    assert result["delivery_performed"] is False and not list(tmp_path.rglob("*.onnx"))
    before = (context.runtime.local_workspace() / "tpe/attempt-terminal.json").read_bytes()
    with pytest.raises(FileExistsError):
        execute_tpe_cnn_trials(context, spec)
    assert len(calls) == 6
    assert (context.runtime.local_workspace() / "tpe/attempt-terminal.json").read_bytes() == before


def test_training_cancel_settles_without_refunding_or_next_candidate(tmp_path):
    context, spec = setup(tmp_path)
    context.cancellation_token = _Interrupt("cnn_train_batch", 1)
    with pytest.raises(CancellationRequested):
        execute_tpe_cnn_trials(context, spec)
    receipt = terminal(context)
    assert receipt["phase"] == "canceled" and receipt["reserved_epochs"] == 1
    journal = TPEProposalJournal(context.runtime.local_workspace() / "tpe/journal", receipt["identity"])
    state = journal.read()["state"]
    assert len(state["history"]) == 1 and state["history"][-1]["kind"] == "pending"
    assert not state["receipts"]


def test_timeout_after_reservation_prevents_training_and_records_time(tmp_path, monkeypatch):
    import dsnnml.service.tpe_cnn_execution as execution

    context, spec = setup(tmp_path)
    elapsed = [0.]
    class Token:
        def raise_if_requested(self, point):
            if point == "tpe_before_candidate_training":
                elapsed[0] = 1.
    context.cancellation_token = Token()
    monkeypatch.setattr(execution._Deadline, "elapsed", lambda self: elapsed[0])
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("expired budget trained"))
    with pytest.raises(TimeoutError):
        execute_tpe_cnn_trials(context, spec, timeout_seconds=1)
    receipt = terminal(context)
    assert receipt["phase"] == "failed" and receipt["error_type"] == "TimeoutError"
    assert receipt["elapsed_seconds_total"] == 1 and receipt["reserved_epochs"] == 1


@pytest.mark.parametrize("value", [True, 0, float("nan"), float("inf"), 3601, 10**400])
def test_bad_timeout_does_not_allocate_attempt(tmp_path, value):
    context, spec = setup(tmp_path)
    with pytest.raises(ValueError, match="timeout_seconds"):
        execute_tpe_cnn_trials(context, spec, timeout_seconds=value)
    assert not (context.runtime.local_workspace() / "tpe").exists()


def test_invalid_choice_preflight_does_not_allocate_attempt(tmp_path):
    context, spec = setup(tmp_path)
    spec["space"] = {"batch_size": [4, -1]}
    with pytest.raises(ValueError):
        execute_tpe_cnn_trials(context, spec)
    assert not (context.runtime.local_workspace() / "tpe").exists()


def test_resume_metadata_cannot_start_fresh_attempt(tmp_path):
    context, spec = setup(tmp_path)
    context.runtime.metadata["resume_source_run_id"] = "failed-parent"
    with pytest.raises(ValueError, match="fresh"):
        execute_tpe_cnn_trials(context, spec)
    assert not (context.runtime.local_workspace() / "tpe").exists()


def test_training_failure_is_not_skipped_or_randomly_replaced(tmp_path, monkeypatch):
    import dsnnml.service.cnn_execution as cnn

    context, spec = setup(tmp_path)
    calls = []
    def fail(*a, **k):
        calls.append(1)
        raise OSError("simulated worker training failure")
    monkeypatch.setattr(cnn, "execute_cnn_field", fail)
    with pytest.raises(OSError):
        execute_tpe_cnn_trials(context, spec)
    assert len(calls) == 1
    receipt = terminal(context)
    assert receipt["phase"] == "failed" and receipt["reserved_epochs"] == 1


def test_suggestion_exhaustion_is_failed_not_a_completed_search(tmp_path):
    context, spec = setup(tmp_path)
    spec["startup_trials"] = 1
    with pytest.raises(RuntimeError, match="suggestion budget exhausted"):
        execute_tpe_cnn_trials(context, spec)
    receipt = terminal(context)
    journal = TPEProposalJournal(context.runtime.local_workspace() / "tpe/journal", receipt["identity"])
    assert receipt["phase"] == "failed" and receipt["reserved_epochs"] == 1
    assert len(journal.read()["state"]["receipts"]) == 1


def test_epoch_limit_stops_second_training_and_settles(tmp_path):
    context, spec = setup(tmp_path)
    with pytest.raises(TimeoutError, match="epoch budget exhausted"):
        execute_tpe_cnn_trials(context, spec, max_reserved_epochs=1)
    receipt = terminal(context)
    journal = TPEProposalJournal(context.runtime.local_workspace() / "tpe/journal", receipt["identity"])
    assert receipt["phase"] == "failed" and receipt["reserved_epochs"] == 1
    assert len(journal.read()["state"]["receipts"]) == 1


def test_real_child_exit_has_no_zero_time_fallback(tmp_path, monkeypatch):
    import optuna

    context, spec = setup(tmp_path)
    script = """
import os, sys, json
sys.path.append(sys.argv[1])
from pathlib import Path
from tests.service.test_cnn_resume import _context
import dsnnml.service.cnn_execution as cnn
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
root = Path(sys.argv[2])
context = _context(root / 'run', root / 'data.npz', parameters={'epochs': 1, 'channels': [2]})
def stop(*args, **kwargs):
    os._exit(84)
cnn.execute_cnn_field = stop
execute_tpe_cnn_trials(context, json.loads(sys.argv[3]))
"""
    child = subprocess.run([sys.executable, "-B", "-c", script,
                            str(Path(optuna.__file__).parent.parent), str(tmp_path), json.dumps(spec)],
                           capture_output=True, timeout=30)
    assert child.returncode == 84, child.stderr.decode(errors="replace")
    root = context.runtime.local_workspace() / "tpe"
    start = json.loads((root / "attempt-start.json").read_text())
    journal = TPEProposalJournal(root / "journal", start["identity"])
    assert journal.read()["state"]["epoch_budget"]["reserved"] == 1
    assert not (root / "attempt-terminal.json").exists()
    before = journal.read()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("abandoned attempt retrained"))
    with pytest.raises(FileExistsError):
        execute_tpe_cnn_trials(context, spec)
    assert journal.read() == before
    assert not (root / "attempt-terminal.json").exists()


def test_deadline_crossed_during_terminal_preparation_cannot_claim_success(tmp_path, monkeypatch):
    import dsnnml.service.tpe_cnn_execution as execution

    context, spec = setup(tmp_path)
    spec["max_trials"] = 1
    at_terminal = [False]
    readings = iter([119.9, 120., 120.])
    class Token:
        def raise_if_requested(self, point):
            if point == "tpe_terminal_verification":
                at_terminal[0] = True
    context.cancellation_token = Token()
    monkeypatch.setattr(execution._Deadline, "elapsed", lambda self: next(readings) if at_terminal[0] else 0.)
    with pytest.raises(TimeoutError, match="preparing terminal receipt"):
        execute_tpe_cnn_trials(context, spec)
    receipt = terminal(context)
    assert receipt["phase"] == "failed" and receipt["elapsed_seconds_total"] == 120
