"""Tiny CPU first retry: stop at epoch one, then resume under a two-epoch cap."""

import hashlib
import json

import pytest

from dsnnml.service.cnn_parallel_execution import evaluate_cnn_candidates
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def test_first_retry_imports_recorded_epoch_and_preserves_source(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 2, "hpo": spec()}
    source = _context(tmp_path / "source", data, parameters=parameters)
    target = _context(tmp_path / "target", data, source="source", parameters=parameters)
    source_attempt = tmp_path / "source/hpo" / ("a" * 32)
    original = ParallelSearchJournal.record_progress
    def interrupt(self, number):
        original(self, number)
        raise RuntimeError("stop after recorded checkpoint")
    monkeypatch.setattr(ParallelSearchJournal, "record_progress", interrupt)
    with pytest.raises(RuntimeError, match="recorded checkpoint"):
        evaluate_cnn_candidates(source, source_attempt, max_workers=1)
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in source_attempt.rglob("*") if path.is_file()}
    monkeypatch.setattr(ParallelSearchJournal, "record_progress", original)
    journal, records = evaluate_cnn_candidates(target, tmp_path / "target/hpo" / ("b" * 32),
                                               max_workers=1, source_context=source)
    assert len(records) == 2
    assert journal.state["phase"] == "evaluated"
    assert journal.state["reserved_epochs"] == 5
    actions = journal.state["inherited_budget"]["actions"]
    assert [item["action"] for item in actions] == ["resume", "start"]
    assert actions[0]["required_progress"] == [1, 0]
    assert journal.state["elapsed_seconds"] >= journal.state["inherited_budget"]["prior_elapsed_seconds"]
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in source_attempt.rglob("*") if path.is_file()}
    assert after == before
    assert not list(journal.attempt.rglob("*.onnx"))


def test_completed_candidate_reuse_performs_no_new_epoch(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 1, "hpo": spec()}
    source = _context(tmp_path / "source", data, parameters=parameters)
    target = _context(tmp_path / "target", data, source="source", parameters=parameters)
    attempt = tmp_path / "source/hpo" / ("a" * 32)
    original = ParallelSearchJournal.complete
    def stop_after_completion(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("stop after completed candidate")
    monkeypatch.setattr(ParallelSearchJournal, "complete", stop_after_completion)
    with pytest.raises(RuntimeError, match="completed candidate"):
        evaluate_cnn_candidates(source, attempt, max_workers=1)
    source_state = json.loads((attempt / "parallel-search-state.json").read_bytes())
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in attempt.rglob("*") if p.is_file()}
    monkeypatch.setattr(ParallelSearchJournal, "complete", original)
    journal, records = evaluate_cnn_candidates(target, tmp_path / "target/hpo" / ("b" * 32),
                                               max_workers=2, source_context=source)
    assert [item["action"] for item in journal.state["inherited_budget"]["actions"]] == ["reuse", "start"]
    assert journal.state["reserved_epochs"] == 2
    assert records[0] == source_state["candidates"][0]["record"]
    pointer = source_state["candidates"][0]["checkpoint_pointer"]
    source_checkpoint = attempt / pointer["path"]
    filename = pointer["manifest"]["checkpoint_file"]
    assert (source_checkpoint.parent / filename).read_bytes() == (
        journal.attempt / "trial-001/checkpoints/in_progress" / filename).read_bytes()
    events = [json.loads(line) for line in (journal.attempt / "trial-001/events.jsonl").read_text().splitlines()]
    assert not any(event["event"] == "epoch" for event in events)
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in attempt.rglob("*") if p.is_file()} == before


def test_two_interrupted_attempts_keep_cumulative_budget_on_third(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 2, "hpo": spec()}
    source = _context(tmp_path / "source", data, parameters=parameters)
    second = _context(tmp_path / "second", data, source="source", parameters=parameters)
    third = _context(tmp_path / "third", data, source="second", parameters=parameters)
    original = ParallelSearchJournal.record_progress
    def interrupt(self, number):
        original(self, number)
        raise RuntimeError("stop at saved generation")
    monkeypatch.setattr(ParallelSearchJournal, "record_progress", interrupt)
    source_attempt = tmp_path / "source/hpo" / ("a" * 32)
    second_attempt = tmp_path / "second/hpo" / ("b" * 32)
    with pytest.raises(RuntimeError, match="saved generation"):
        evaluate_cnn_candidates(source, source_attempt, max_workers=1)
    with pytest.raises(RuntimeError, match="saved generation"):
        evaluate_cnn_candidates(second, second_attempt, max_workers=1, source_context=source)
    snapshots = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for root in (source_attempt, second_attempt) for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(ParallelSearchJournal, "record_progress", original)
    journal, records = evaluate_cnn_candidates(third, tmp_path / "third/hpo" / ("c" * 32),
        max_workers=1, source_context=second, ancestor_contexts={"source": source})
    assert len(records) == 2 and journal.state["reserved_epochs"] == 6
    assert journal.state["inherited_budget"]["prior_reserved_epochs"] == 3
    assert journal.state["inherited_budget"]["actions"][0]["required_progress"] == [1, 0]
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for root in (source_attempt, second_attempt) for p in root.rglob("*") if p.is_file()} == snapshots
