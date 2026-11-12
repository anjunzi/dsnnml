"""Minimal CPU completion acceptance, not a production adaptive search run."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_journal import TPEProposalJournal
from tests.service.test_cnn_resume import _context, _data, _store


def prepared(tmp_path, train=True, *, reserve=True, max_reserved_epochs=256, startup_trials=1):
    pytest.importorskip("optuna")
    spec = {"version": "finite-tpe-replay-v1", "optuna_version": "4.5.0",
            "space": {"lr": [0.003, 0.001]}, "seed": 7, "startup_trials": startup_trials,
            "max_trials": 2, "max_suggestions": 8}
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    journal.initialize(spec, max_reserved_epochs=max_reserved_epochs)
    event = journal.propose(0)["event"]
    context = _context(tmp_path / "trial-001", _data(tmp_path / "data.npz"),
                       parameters={"epochs": 1, "channels": [2], **event["params"]})
    context.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(context))
    if reserve:
        journal.reserve_cnn(1, context)
    if train:
        execute_cnn_field(context, _selection_only=True)
    return journal, context


def forbid_training(monkeypatch):
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("completion retrained"))
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("completion exported"))


def test_real_checkpoint_completion_and_reopen(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    payload, status = _store(context).load(_store(context).root)
    assert status == "restored"
    forbid_training(monkeypatch)
    result = journal.complete_cnn(2, context)
    assert result["event"]["value"] == payload["best_val_loss"]
    assert result["revision"] == 3
    reopened = TPEProposalJournal(journal.directory, journal.identity)
    state = reopened.read()["state"]
    assert state["history"][-1]["kind"] == "completed"
    assert state["receipts"][0]["record"]["best_epoch"] == 1
    assert reopened.propose(3)["status"] == "append_event"
    assert not list(tmp_path.rglob("*.onnx"))
    with pytest.raises(ValueError, match="stale"):
        journal.complete_cnn(2, context)


@pytest.mark.parametrize("change", ["metric", "bytes", "data", "missing"])
def test_invalid_checkpoint_cannot_commit_observation(tmp_path, monkeypatch, change):
    journal, context = prepared(tmp_path, train=change != "missing")
    if change == "metric":
        store = _store(context)
        payload, status = store.load(store.root)
        assert status == "restored"
        payload["best_val_loss"] += 1
        store.save(payload, completed_epoch=payload["completed_epoch"])
    elif change == "bytes":
        next(context.runtime.local_workspace().rglob("*.pt")).write_bytes(b"corrupt")
    elif change == "data":
        with (tmp_path / "data.npz").open("ab") as stream:
            stream.write(b"changed")
    before = journal.read()
    forbid_training(monkeypatch)
    with pytest.raises(ValueError):
        journal.complete_cnn(2, context)
    assert journal.read() == before


@pytest.mark.parametrize("change", ["temporal", "gpu", "hpo", "parameters", "fingerprint"])
def test_unsupported_routes_rejected_before_executor(tmp_path, monkeypatch, change):
    from dataclasses import replace

    import dsnnml.service.cnn_execution as execution

    journal, context = prepared(tmp_path, train=False)
    if change == "temporal":
        context.runtime.metadata["execution_shape"] = "cnn_temporal_v1"
    elif change == "gpu":
        context.runtime = replace(context.runtime, device="cuda:0")
    elif change == "hpo":
        context.payload["parameters"]["hpo"] = {}
    elif change == "parameters":
        context.payload["parameters"]["lr"] = 0.04
    else:
        context.execution_fingerprint = "b" * 64
    monkeypatch.setattr(execution, "execute_cnn_field", lambda *a, **k: pytest.fail("unexpected executor"))
    with pytest.raises(ValueError):
        journal.complete_cnn(2, context)
    assert journal.read()["state"]["revision"] == 2


def test_publish_failure_keeps_pending_then_revalidates(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    forbid_training(monkeypatch)
    original = journal._publish
    def fail(state):
        raise OSError("completion publication failed")
    monkeypatch.setattr(journal, "_publish", fail)
    with pytest.raises(OSError):
        journal.complete_cnn(2, context)
    assert journal.read()["state"]["history"][-1]["kind"] == "pending"
    monkeypatch.setattr(journal, "_publish", original)
    journal.complete_cnn(2, context)
    path = journal.directory / "0003.json"
    state = json.loads(path.read_text())
    state["history"][-1]["value"] += 1
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="receipt"):
        journal.read()


@pytest.mark.parametrize("published", [False, True])
def test_real_child_exit_in_completion_commit_window(tmp_path, monkeypatch, published):
    import optuna

    journal, context = prepared(tmp_path)
    script = """
import os, sys, json
sys.path.append(sys.argv[1])
import torch
from pathlib import Path
from tests.service.test_cnn_resume import _context
from dsnnml.service.tpe_journal import TPEProposalJournal
root = Path(sys.argv[2])
context = _context(root / 'trial-001', root / 'data.npz',
    parameters=json.loads(sys.argv[3]), fingerprint=sys.argv[4])
def no_training(*args, **kwargs):
    raise AssertionError('completion retrained or exported')
torch.optim.Adam.step = no_training
torch.onnx.export = no_training
original = os.link
def interrupted(source, target):
    if sys.argv[5] == 'yes':
        original(source, target)
    os._exit(82)
os.link = interrupted
TPEProposalJournal(root / 'journal', 'a' * 64).complete_cnn(2, context)
"""
    result = subprocess.run([sys.executable, "-B", "-c", script,
                             str(Path(optuna.__file__).parent.parent), str(tmp_path),
                             json.dumps(context.parameters), context.execution_fingerprint,
                             "yes" if published else "no"], capture_output=True, timeout=30)
    assert result.returncode == 82, result.stderr.decode(errors="replace")
    reopened = TPEProposalJournal(journal.directory, journal.identity)
    state = reopened.read()["state"]
    assert state["revision"] == 2 + int(published)
    assert state["history"][-1]["kind"] == ("completed" if published else "pending")
    forbid_training(monkeypatch)
    if not published:
        reopened.complete_cnn(2, context)
    assert len(reopened.read()["state"]["receipts"]) == 1
    assert len(list(journal.directory.glob("*.json"))) == 4


def test_cancellation_before_completion_publication_keeps_pending(tmp_path, monkeypatch):
    from dsnnml.domain.cancellation import CancellationRequested
    from tests.service.test_cnn_resume import _Interrupt

    journal, context = prepared(tmp_path)
    before = journal.read()
    forbid_training(monkeypatch)
    context.cancellation_token = _Interrupt("tpe_before_completion_commit", 1)
    with pytest.raises(CancellationRequested):
        journal.complete_cnn(2, context)
    assert journal.read() == before


def test_competing_completion_cannot_replace_committed_receipt(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    forbid_training(monkeypatch)
    other = TPEProposalJournal(journal.directory, journal.identity)
    original = journal._publish
    def competing(state):
        other.complete_cnn(2, context)
        original(state)
    monkeypatch.setattr(journal, "_publish", competing)
    with pytest.raises(FileExistsError):
        journal.complete_cnn(2, context)
    state = other.read()["state"]
    assert state["revision"] == 3 and len(state["receipts"]) == 1
