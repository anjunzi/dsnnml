"""Real dataset identity, synthetic checkpoint evidence, no training."""

import json

import pytest

from dsnnml.service.cnn_parallel_execution import parallel_search_identity
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.cnn_parallel_recovery import plan_parallel_recovery
from tests.service.test_cnn_parallel_journal import evidence
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def setup_source(tmp_path):
    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 2, "hpo": spec()}
    source = _context(tmp_path / "source", data, parameters=parameters)
    target = _context(tmp_path / "target", data, source="source", parameters=parameters)
    journal = ParallelSearchJournal(tmp_path / "source/hpo" / ("a" * 32), source)
    journal.bind_identity(parallel_search_identity(source))
    return source, target, journal


def test_completed_and_partial_actions_keep_source_budget_and_bytes(tmp_path):
    source, target, journal = setup_source(tmp_path)
    journal.reserve(1)
    evidence(journal, 1, epoch=1)
    journal.record_progress(1)
    journal.reserve(2)
    record, _ = evidence(journal, 2)
    journal.complete(2, record)
    journal.finish("failed")
    original = journal.path.read_bytes()
    plan = plan_parallel_recovery(target, source)
    assert [item["action"] for item in plan["actions"]] == ["resume", "reuse"]
    assert plan["actions"][0]["required_progress"] == [1, 0]
    assert plan["prior_reserved_epochs"] == 4 and plan["projected_reserved_epochs"] == 5
    assert plan["resume_authorized"] is False
    assert journal.path.read_bytes() == original
    assert not (tmp_path / "target/hpo").exists()


def test_pending_candidates_are_charged_before_future_start(tmp_path):
    source, target, journal = setup_source(tmp_path)
    journal.finish("failed")
    plan = plan_parallel_recovery(target, source)
    assert [item["action"] for item in plan["actions"]] == ["start", "start"]
    assert plan["prior_reserved_epochs"] == 0 and plan["projected_reserved_epochs"] == 4


def test_reserved_without_checkpoint_cannot_fall_back_to_fresh(tmp_path):
    source, target, journal = setup_source(tmp_path)
    journal.reserve(1)
    journal.finish("failed")
    with pytest.raises(ValueError, match="no recorded progress"):
        plan_parallel_recovery(target, source)


def test_exhausted_time_and_ambiguous_attempts_are_rejected(tmp_path):
    source, target, journal = setup_source(tmp_path)
    journal.finish("failed")
    state = journal.state
    state["elapsed_seconds"] = 120
    state["attempt_elapsed_seconds"] = 120
    journal.path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(TimeoutError, match="time budget"):
        plan_parallel_recovery(target, source)
    (journal.attempt.parent / ("b" * 32)).mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        plan_parallel_recovery(target, source)


def test_retry_of_retry_reaudits_ancestor_and_preserves_charges(tmp_path):
    source, target, first = setup_source(tmp_path)
    first.reserve(1)
    evidence(first, 1, epoch=1)
    first.record_progress(1)
    first.finish("failed")
    initial_plan = plan_parallel_recovery(target, source)
    second = ParallelSearchJournal(tmp_path / "target/hpo" / ("b" * 32), target)
    second.bind_identity(parallel_search_identity(target))
    second.inherit_budget(initial_plan)
    second.reserve(1)
    evidence(second, 1, epoch=1)
    second.record_progress(1)
    second.finish("failed")
    third = _context(tmp_path / "third", tmp_path / "data.npz", source="target",
                     parameters={"epochs": 2, "hpo": spec()})
    with pytest.raises(ValueError, match="ancestor"):
        plan_parallel_recovery(third, target)
    plan = plan_parallel_recovery(third, target, ancestor_contexts={"source": source})
    assert plan["prior_reserved_epochs"] == 3
    assert plan["projected_reserved_epochs"] == 6
    assert plan["prior_elapsed_seconds"] >= initial_plan["prior_elapsed_seconds"]
    modified = json.loads(first.path.read_bytes())
    modified["elapsed_seconds"] += 1
    modified["attempt_elapsed_seconds"] += 1
    first.path.write_text(json.dumps(modified), encoding="utf-8")
    with pytest.raises(ValueError, match="ancestor evidence"):
        plan_parallel_recovery(third, target, ancestor_contexts={"source": source})
