"""Real interrupted seed progress; read-only cost is not execution authority."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_cnn_resume import _Interrupt
from tests.service.test_tpe_cnn_completion import forbid_training
from tests.service.test_tpe_seed_search import setup, train_candidate


def test_completed_seed_and_partial_next_seed_charge_unfinished_epoch(tmp_path, monkeypatch):
    search, context = setup(tmp_path, epochs=2, max_reserved_epochs=10)
    search.advance(0, context)
    journal = search.candidate(context)
    journal.advance(0, lambda s: context(journal, s))
    execute_cnn_field(context(journal, 3), _selection_only=True)
    journal.advance(1, lambda s: context(journal, s), complete=True)
    journal.advance(2, lambda s: context(journal, s))
    interrupted = context(journal, 7)
    interrupted.cancellation_token = _Interrupt("cnn_train_batch", 5)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(interrupted, _selection_only=True)
    interrupted.cancellation_token = None
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    plan = inspect_seed_replay_cost(search, context)
    assert [(s["seed"], s["additional_reserved_epochs"]) for s in plan["seeds"]] == [(3, 0), (7, 1)]
    assert plan["prior_reserved_epochs"] == 4 and plan["planned_reserved_epochs"] == 5
    assert not plan["recovery_authorized"] and not plan["reservation_performed"]
    inherited = inspect_seed_replay_cost(search, context, inherited_replay_reserved_epochs=2)
    assert inherited["prior_reserved_epochs"] == 4
    assert inherited["replay_reserved_epochs"] == 3
    assert inherited["planned_reserved_epochs"] == 7
    with pytest.raises(TimeoutError, match="budget"):
        inspect_seed_replay_cost(search, context, inherited_replay_reserved_epochs=6)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("value", [True, -1, 1.0, None, "1"])
def test_inherited_replay_reserve_requires_exact_nonnegative_integer(value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        inspect_seed_replay_cost(None, None, inherited_replay_reserved_epochs=value)


def test_missing_checkpoint_never_means_free_restart(tmp_path, monkeypatch):
    search, context = setup(tmp_path)
    search.advance(0, context)
    journal = search.candidate(context)
    journal.advance(0, lambda s: context(journal, s))
    before = _files(tmp_path)
    forbid_training(monkeypatch)
    with pytest.raises(ValueError):
        inspect_seed_replay_cost(search, context)
    assert _files(tmp_path) == before


def test_cancelled_cost_inspection_does_not_write(tmp_path):
    search, context = setup(tmp_path)
    before = _files(tmp_path)
    with pytest.raises(CancellationRequested):
        inspect_seed_replay_cost(search, context, cancellation_token=_Interrupt("tpe_seed_replay_cost", 1))
    assert _files(tmp_path) == before


def test_replay_cannot_exceed_fully_reserved_search_budget(tmp_path, monkeypatch):
    search, context = setup(tmp_path, epochs=2, max_reserved_epochs=8)
    search.advance(0, context)
    train_candidate(search, context)
    snapshot = search.advance(1, context)
    while snapshot["decision"]["status"] == "append_event":
        snapshot = search.advance(snapshot["state"]["revision"], context)
    assert snapshot["decision"]["status"] == "resume_pending"
    journal = search.candidate(context)
    journal.advance(0, lambda s: context(journal, s))
    execute_cnn_field(context(journal, 3), _selection_only=True)
    journal.advance(1, lambda s: context(journal, s), complete=True)
    journal.advance(2, lambda s: context(journal, s))
    interrupted = context(journal, 7)
    interrupted.cancellation_token = _Interrupt("cnn_train_batch", 5)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(interrupted, _selection_only=True)
    interrupted.cancellation_token = None
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    with pytest.raises(TimeoutError, match="budget"):
        inspect_seed_replay_cost(search, context)
    assert search.read()["reserved_epochs"] == 8 and _files(tmp_path) == before


@pytest.mark.parametrize("length", [240, 280])
def test_long_cost_retains_all_completed_seed_proofs_and_inherited_budget(tmp_path, monkeypatch, length):
    from dsnnml._paths import io_path
    from tests.service.test_tpe_seed_search import relocate_search

    search, context = setup(tmp_path, max_reserved_epochs=8)
    search.advance(0, context)
    train_candidate(search, context)
    search.advance(1, context)
    expected = inspect_seed_replay_cost(search, context, inherited_replay_reserved_epochs=2)
    relocated, relocated_context = relocate_search(tmp_path, search, context, length)
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    actual = inspect_seed_replay_cost(relocated, relocated_context, inherited_replay_reserved_epochs=2)
    assert actual == expected
    assert len(actual["seed_journal_pins"]) == 1 and len(actual["seeds"]) == 2
    assert actual["prior_reserved_epochs"] == 2 and actual["planned_reserved_epochs"] == 4
    assert _files(tmp_path) == before
    checkpoint = next(io_path(relocated._storage.directory.parent).rglob("*.pt"))
    checkpoint.write_bytes(b"tampered owned checkpoint")
    tampered = _files(tmp_path)
    with pytest.raises((ValueError, OSError)):
        inspect_seed_replay_cost(relocated, relocated_context, inherited_replay_reserved_epochs=2)
    assert _files(tmp_path) == tampered
