import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service.tpe_journal import TPEProposalJournal


def spec():
    return {"version": "finite-tpe-replay-v1", "optuna_version": "4.5.0", "space": {"x": [1, 2]},
            "seed": 7, "startup_trials": 1, "max_trials": 2, "max_suggestions": 8}


def create(tmp_path):
    pytest.importorskip("optuna")
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    journal.initialize(spec())
    return journal


def test_persisted_proposal_reopens_without_new_sampling(tmp_path):
    journal = create(tmp_path)
    result = journal.propose(0)
    assert result["revision"] == 1
    reopened = TPEProposalJournal(journal.directory, "a" * 64)
    assert reopened.propose(1) == {**result, "status": "resume_pending"}
    assert len(list(journal.directory.glob("*.json"))) == 2
    with pytest.raises(ValueError, match="stale"):
        journal.propose(0)


def test_failed_publish_returns_no_proposal_and_retry_is_safe(tmp_path, monkeypatch):
    import dsnnml.service.tpe_journal as module
    journal = create(tmp_path)
    before = journal.read()
    original = module.os.link
    def fail(*args):
        raise OSError("simulated pre-publication failure")
    monkeypatch.setattr(module.os, "link", fail)
    with pytest.raises(OSError):
        journal.propose(0)
    assert journal.read() == before
    assert not list(journal.directory.glob(".pending-*"))
    monkeypatch.setattr(module.os, "link", original)
    assert journal.propose(0)["status"] == "append_event"


def test_competing_publication_does_not_replace_winner(tmp_path, monkeypatch):
    journal = create(tmp_path)
    other = TPEProposalJournal(journal.directory, "a" * 64)
    original = journal._publish
    def competing(state):
        other.propose(0)
        original(state)
    monkeypatch.setattr(journal, "_publish", competing)
    with pytest.raises(FileExistsError):
        journal.propose(0)
    assert other.propose(1)["status"] == "resume_pending"


@pytest.mark.parametrize("corruption", ["identity", "chain", "gap", "unknown"])
def test_corrupt_journal_fails_closed(tmp_path, corruption):
    journal = create(tmp_path)
    journal.propose(0)
    path = journal.directory / "0001.json"
    if corruption == "gap":
        path.rename(journal.directory / "0002.json")
    elif corruption == "unknown":
        (journal.directory / "unexpected").write_text("x")
    else:
        data = json.loads(path.read_text())
        data["identity" if corruption == "identity" else "previous_sha256"] = "b" * 64
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        journal.propose(1)


def test_cancellation_and_invalid_spec_do_not_create_directory(tmp_path):
    pytest.importorskip("optuna")
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    with pytest.raises(ValueError):
        journal.initialize({})
    class Token:
        def raise_if_requested(self, point):
            raise TimeoutError("cancel")
    with pytest.raises(TimeoutError):
        journal.initialize(spec(), cancellation_token=Token())
    assert not journal.directory.exists()


@pytest.mark.parametrize("published", [False, True])
def test_real_child_exit_in_proposal_commit_window(tmp_path, published):
    import optuna

    journal = create(tmp_path)
    script = """
import os, sys
sys.path.append(sys.argv[1])
from dsnnml.service.tpe_journal import TPEProposalJournal
original = os.link
def interrupted(source, target):
    if sys.argv[3] == 'yes':
        original(source, target)
    os._exit(81)
os.link = interrupted
TPEProposalJournal(sys.argv[2], 'a' * 64).propose(0)
"""
    result = subprocess.run([sys.executable, "-B", "-c", script,
                             str(Path(optuna.__file__).parent.parent), str(journal.directory),
                             "yes" if published else "no"], capture_output=True, timeout=30)
    assert result.returncode == 81, result.stderr.decode(errors="replace")
    reopened = TPEProposalJournal(journal.directory, journal.identity)
    assert reopened.read()["state"]["revision"] == int(published)
    result = reopened.propose(int(published))
    assert result["status"] == ("resume_pending" if published else "append_event")
    assert result["event"]["number"] == 0
    assert len(list(journal.directory.glob("*.json"))) == 2
    assert len(list(journal.directory.glob(".pending-*"))) == 1
