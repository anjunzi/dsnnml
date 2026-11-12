"""Real seed checkpoint persistence, without public search dispatch."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.tpe_seed_journal import TPESeedJournal
from tests.service.test_cnn_resume import _Interrupt
from tests.service.test_tpe_cnn_completion import forbid_training
from tests.service.test_tpe_seed_evidence import prepared


def setup(tmp_path, prior=0):
    spec, history, policy, first = prepared(tmp_path)
    _, _, _, second = prepared(tmp_path, seed=7)
    contexts = {3: first, 7: second}
    journal = TPESeedJournal(tmp_path / "journal", "a" * 64, spec, history, policy,
                             epochs=1, max_reserved_epochs=8, prior_reserved_epochs=prior)
    journal.initialize()
    return journal, contexts


def test_real_two_seed_ledger_reopen_and_no_double_charge(tmp_path, monkeypatch):
    journal, contexts = setup(tmp_path, prior=2)
    assert journal.advance(0, contexts.__getitem__)["reserved_epochs"] == 3
    with pytest.raises(ValueError, match="already reserved"):
        journal.advance(1, contexts.__getitem__)
    execute_cnn_field(contexts[3], _selection_only=True)
    first = journal.advance(1, contexts.__getitem__, complete=True)
    assert first["plan"]["event"] is None and first["reserved_epochs"] == 3
    reopened = TPESeedJournal(journal._storage.directory, "a" * 64,
        prior_reserved_epochs=2, **journal.contract)
    assert reopened.verify(contexts.__getitem__) == first
    assert reopened.advance(2, contexts.__getitem__)["reserved_epochs"] == 4
    execute_cnn_field(contexts[7], _selection_only=True)
    forbid_training(monkeypatch)
    final = reopened.advance(3, contexts.__getitem__, complete=True)
    assert final["plan"]["status"] == "completed" and final["reserved_epochs"] == 4
    assert journal.verify(contexts.__getitem__) == final
    with pytest.raises(ValueError, match="already completed"):
        journal.advance(4, contexts.__getitem__, complete=True)
    assert len(list(journal._storage.directory.glob("*.json"))) == 5


def test_failed_publication_revalidates_without_double_reservation(tmp_path, monkeypatch):
    journal, contexts = setup(tmp_path)
    journal.advance(0, contexts.__getitem__)
    execute_cnn_field(contexts[3], _selection_only=True)
    before = journal.read()
    with monkeypatch.context() as patch:
        def fail(state):
            raise OSError("simulated publication failure")
        patch.setattr(journal._storage, "_publish", fail)
        with pytest.raises(OSError):
            journal.advance(1, contexts.__getitem__, complete=True)
    assert journal.read() == before
    forbid_training(monkeypatch)
    assert journal.advance(1, contexts.__getitem__, complete=True)["reserved_epochs"] == 1


def test_prior_budget_stale_and_missing_checkpoint_reject_without_commit(tmp_path):
    journal, contexts = setup(tmp_path, prior=8)
    before = journal.read()
    with pytest.raises(ValueError, match="budget"):
        journal.advance(0, contexts.__getitem__)
    with pytest.raises(ValueError, match="stale"):
        journal.advance(True, contexts.__getitem__)
    with pytest.raises(ValueError, match="reservation"):
        journal.advance(0, contexts.__getitem__, complete=True)
    assert journal.read() == before


@pytest.mark.parametrize("change", ["bytes", "gap", "extra", "identity"])
def test_corruption_rejected(tmp_path, change):
    journal, contexts = setup(tmp_path)
    journal.advance(0, contexts.__getitem__)
    if change == "bytes":
        (journal._storage.directory / "0001.json").write_bytes(b"{}")
    elif change == "gap":
        (journal._storage.directory / "0000.json").unlink()
    elif change == "extra":
        (journal._storage.directory / "unexpected").write_text("x")
    else:
        journal._storage.identity = "b" * 64
    with pytest.raises(ValueError):
        journal.read()


def test_changed_committed_checkpoint_prevents_next_reservation(tmp_path, monkeypatch):
    journal, contexts = setup(tmp_path)
    journal.advance(0, contexts.__getitem__)
    execute_cnn_field(contexts[3], _selection_only=True)
    journal.advance(1, contexts.__getitem__, complete=True)
    before = journal.read()
    next(contexts[3].runtime.local_workspace().rglob("*.pt")).write_bytes(b"corrupt")
    forbid_training(monkeypatch)
    with pytest.raises((ValueError, OSError)):
        journal.advance(2, contexts.__getitem__)
    assert journal.read() == before


def test_cancel_before_commit_does_not_reserve(tmp_path):
    journal, contexts = setup(tmp_path)
    contexts[3].cancellation_token = _Interrupt("tpe_seed_before_commit", 1)
    before = journal.read()
    with pytest.raises(CancellationRequested):
        journal.advance(0, contexts.__getitem__)
    with pytest.raises(ValueError, match="boolean"):
        journal.advance(0, contexts.__getitem__, complete=1)
    assert journal.read() == before


@pytest.mark.parametrize("length", [240, 280])
@pytest.mark.parametrize("occupied", [False, True])
def test_long_seed_reservation_keeps_empty_check_and_budget(tmp_path, monkeypatch, length, occupied):
    from dataclasses import replace

    from dsnnml._paths import io_path
    from dsnnml.service.node_runner import NodeRuntimeResources

    original, contexts = setup(tmp_path, prior=2)
    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    io_path(root).mkdir()
    journal = TPESeedJournal(root / "journal", "a" * 64,
                             prior_reserved_epochs=2, **original.contract)
    journal.initialize()
    for seed, context in contexts.items():
        workspace = root / f"seed-{seed:010d}/trial-001"
        io_path(workspace).mkdir(parents=True)
        contexts[seed] = replace(context, runtime=NodeRuntimeResources.from_local_workspace(
            context.runtime.run_id, workspace, device="cpu", metadata=context.runtime.metadata))
    workspace = contexts[3].runtime.local_workspace()
    if occupied:
        io_path(workspace / "partial.pt").write_bytes(b"retain partial")
    before = journal.read()
    forbid_training(monkeypatch)
    if occupied:
        with pytest.raises(ValueError, match="empty workspace"):
            journal.advance(0, contexts.__getitem__)
        assert journal.read() == before
        assert io_path(workspace / "partial.pt").read_bytes() == b"retain partial"
    else:
        result = journal.advance(0, contexts.__getitem__)
        assert result["reserved_epochs"] == 3
        assert result["state"]["revision"] == 1
        assert not list(io_path(workspace).iterdir())
        with pytest.raises(ValueError, match="already reserved"):
            journal.advance(1, contexts.__getitem__)
        assert journal.read() == result
