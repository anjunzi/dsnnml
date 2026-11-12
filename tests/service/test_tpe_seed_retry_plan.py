"""Actual supervised partial seeded training linked to SQLite retry authority."""

import json
import os

import pytest

from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_retry_plan import (
    open_seeded_search,
    plan_seeded_retry,
    seeded_candidate_context,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned


def _partial_seed_worker(context):
    return _seed_worker(context, complete_first=False)


def _completed_and_partial_seed_worker(context):
    return _seed_worker(context, complete_first=True)


def _seed_worker(context, *, complete_first):
    root = context.runtime.local_workspace()
    order = json.loads((root / "order.json").read_text())
    compiled = prepare_seeded_tpe_order(order, root, context.runtime.run_id)
    assert context.envelope == compiled["context"].envelope
    (root / "tpe").mkdir()
    search = open_seeded_search(compiled)
    search.initialize()
    def seed_context(journal, seed):
        return seeded_candidate_context(compiled, journal, seed)
    search.advance(0, seed_context)
    journal = search.candidate(seed_context)
    (journal._storage.directory.parent / "seed-0000000003/trial-001").mkdir(parents=True)
    journal.advance(0, lambda seed: seed_context(journal, seed))
    trial = seed_context(journal, 3)
    if complete_first:
        execute_cnn_field(trial, _selection_only=True)
        journal.advance(1, lambda seed: seed_context(journal, seed), complete=True)
        (journal._storage.directory.parent / "seed-0000000007/trial-001").mkdir(parents=True)
        journal.advance(2, lambda seed: seed_context(journal, seed))
        trial = seed_context(journal, 7)
    class FailAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    raise RuntimeError("owned partial seed failure")
    trial.cancellation_token = FailAfterEpoch()
    execute_cnn_field(trial, _selection_only=True)
    raise AssertionError("partial seed failure was not reached")


@pytest.mark.skipif(os.name != "nt", reason="Actual owned partial CPU worker")
def test_real_stopped_source_order_and_partial_seed_replay_plan(tmp_path, monkeypatch):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker)
    reader = ReadOnlyRunRepository(repository.db_path)
    records = [reader.get_run_with_order(k) for k in ("run", "child")]
    before = {k: _files(tmp_path / k) for k in ("run", "child")}
    _forbid_writes(monkeypatch)
    plan = plan_seeded_retry(reader, tmp_path, "run", "child")
    assert plan["cost"]["prior_reserved_epochs"] == 2
    assert plan["cost"]["replay_reserved_epochs"] == 1
    assert plan["cost"]["planned_reserved_epochs"] == 3
    assert plan["remaining_seconds_after_verification"] > 0
    assert plan["authority"]["stopped"]["tree_exit_status"] == "observed_empty_owned_job"
    assert not plan["recovery_authorized"] and not plan["reservation_performed"]
    assert {k: _files(tmp_path / k) for k in ("run", "child")} == before
    assert [reader.get_run_with_order(k) for k in ("run", "child")] == records
    # Byte-bound dataset mutation must not be accepted under the old journal.
    with (tmp_path / "data.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        plan_seeded_retry(reader, tmp_path, "run", "child")
