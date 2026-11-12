"""Durable candidate epoch reservations; no elapsed-time or retry authorization."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service.cnn_execution import _parameters
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_journal import TPEProposalJournal
from tests.service.test_cnn_resume import _context
from tests.service.test_tpe_cnn_completion import forbid_training, prepared
from tests.service.test_tpe_journal import spec


def test_reservation_required_and_never_reissued_after_reopen(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path, train=False, reserve=False)
    forbid_training(monkeypatch)
    with pytest.raises(ValueError, match="reservation"):
        journal.complete_cnn(1, context)
    result = journal.reserve_cnn(1, context)
    assert result["reservation"]["parameters"]["epochs"] == 1
    reopened = TPEProposalJournal(journal.directory, journal.identity)
    before = reopened.read()
    assert before["state"]["epoch_budget"]["reserved"] == 1
    with pytest.raises(ValueError, match="already reserved"):
        reopened.reserve_cnn(2, context)
    assert reopened.read() == before


def test_full_parameters_cannot_change_after_reservation(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path, train=False)
    event = journal.read()["state"]["history"][-1]
    context.payload["parameters"]["channels"] = [3]
    context.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(context))
    forbid_training(monkeypatch)
    with pytest.raises(ValueError, match="unchanged epoch reservation"):
        journal.complete_cnn(2, context)


def test_initial_reservation_rejects_preexisting_training_state(tmp_path):
    journal, context = prepared(tmp_path, train=False, reserve=False)
    (context.runtime.local_workspace() / "events.jsonl").write_text("unaccounted prior attempt")
    before = journal.read()
    with pytest.raises(ValueError, match="empty candidate directory"):
        journal.reserve_cnn(1, context)
    assert journal.read() == before


def test_cancel_before_reserving_does_not_charge(tmp_path):
    from dsnnml.domain.cancellation import CancellationRequested
    from tests.service.test_cnn_resume import _Interrupt

    journal, context = prepared(tmp_path, train=False, reserve=False)
    before = journal.read()
    context.cancellation_token = _Interrupt("tpe_before_reservation_commit", 1)
    with pytest.raises(CancellationRequested):
        journal.reserve_cnn(1, context)
    assert journal.read() == before


def test_competing_reservation_is_charged_only_once(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path, train=False, reserve=False)
    other = TPEProposalJournal(journal.directory, journal.identity)
    original = journal._publish
    def competing(state):
        other.reserve_cnn(1, context)
        original(state)
    monkeypatch.setattr(journal, "_publish", competing)
    with pytest.raises(FileExistsError):
        journal.reserve_cnn(1, context)
    assert other.read()["state"]["epoch_budget"]["reserved"] == 1
    assert len(other.read()["state"]["epoch_budget"]["reservations"]) == 1


@pytest.mark.parametrize("limit", [True, 0, -1, 257, 1.0])
def test_bad_limit_rejected_before_directory(tmp_path, limit):
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    with pytest.raises(ValueError, match="epoch budget"):
        journal.initialize(spec(), max_reserved_epochs=limit)
    assert not journal.directory.exists()


@pytest.mark.parametrize("change", ["refund", "limit", "parameters", "duplicate"])
def test_corrupt_reservation_rejected_on_read(tmp_path, change):
    journal, context = prepared(tmp_path, train=False)
    path = journal.directory / "0002.json"
    state = json.loads(path.read_text())
    budget = state["epoch_budget"]
    if change == "refund":
        budget["reserved"] = 0
    elif change == "limit":
        budget["limit"] = 255
    elif change == "parameters":
        budget["reservations"][0]["parameters"]["epochs"] = 2
    else:
        budget["reservations"].append(budget["reservations"][0])
        budget["reserved"] = 2
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        journal.read()


def test_budget_exhaustion_preserves_pending_without_refund(tmp_path, monkeypatch):
    # Keep the second suggestion in the random startup phase: this test checks
    # epoch accounting, not a guarantee that adaptive TPE explores every choice.
    journal, context = prepared(tmp_path, max_reserved_epochs=1, startup_trials=2)
    forbid_training(monkeypatch)
    journal.complete_cnn(2, context)
    revision = 3
    # Real replay may emit duplicates; they must not consume epoch reservations.
    for _ in range(8):
        proposal = journal.propose(revision)
        revision = proposal["revision"]
        assert journal.read()["state"]["epoch_budget"]["reserved"] == 1
        if proposal["event"] is not None and proposal["event"]["kind"] == "pending":
            break
    else:
        pytest.fail("test seed must reach a second candidate within its bounded suggestion budget")
    event = proposal["event"]
    next_context = _context(tmp_path / f"trial-{event['number'] + 1:03d}", tmp_path / "data.npz",
                            parameters={"epochs": 1, "channels": [2], **event["params"]})
    next_context.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(next_context))
    before = journal.read()
    with pytest.raises(TimeoutError, match="epoch budget exhausted"):
        journal.reserve_cnn(revision, next_context)
    assert journal.read() == before


def test_duplicate_suggestion_exhaustion_never_refunds_epoch_cost(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    forbid_training(monkeypatch)
    journal.complete_cnn(2, context)
    revision = 3
    for _ in range(8):
        result = journal.propose(revision)
        revision = result["revision"]
        budget = journal.read()["state"]["epoch_budget"]
        assert budget["reserved"] == 1 and len(budget["reservations"]) == 1
        if result["status"] == "suggestion_budget_exhausted":
            break
        assert result["event"]["kind"] == "duplicate"
    assert result["status"] == "suggestion_budget_exhausted"


@pytest.mark.parametrize("published", [False, True])
def test_real_process_reservation_commit_window(tmp_path, published):
    import optuna

    journal, context = prepared(tmp_path, train=False, reserve=False)
    script = """
import os, sys, json
sys.path.append(sys.argv[1])
from pathlib import Path
from tests.service.test_cnn_resume import _context
from dsnnml.service.tpe_journal import TPEProposalJournal
root = Path(sys.argv[2])
context = _context(root / 'trial-001', root / 'data.npz',
    parameters=json.loads(sys.argv[3]), fingerprint=sys.argv[4])
original = os.link
def interrupted(source, target):
    if sys.argv[5] == 'yes':
        original(source, target)
    os._exit(83)
os.link = interrupted
TPEProposalJournal(root / 'journal', 'a' * 64).reserve_cnn(1, context)
"""
    child = subprocess.run([sys.executable, "-B", "-c", script,
                            str(Path(optuna.__file__).parent.parent), str(tmp_path),
                            json.dumps(context.parameters), context.execution_fingerprint,
                            "yes" if published else "no"], capture_output=True, timeout=30)
    assert child.returncode == 83, child.stderr.decode(errors="replace")
    reopened = TPEProposalJournal(journal.directory, journal.identity)
    assert reopened.read()["state"]["epoch_budget"]["reserved"] == int(published)
    if published:
        with pytest.raises(ValueError, match="already reserved"):
            reopened.reserve_cnn(2, context)
    else:
        reopened.reserve_cnn(1, context)
    assert reopened.read()["state"]["epoch_budget"]["reserved"] == 1
