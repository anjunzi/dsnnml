"""Two tiny one-epoch CPU candidates; no export or production dispatch."""

import json
import multiprocessing
import sqlite3

import pytest

from dsnnml.service.cnn_parallel_execution import evaluate_cnn_candidates, parallel_search_identity
from dsnnml.service.cnn_parallel_source import inspect_parallel_source
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def test_shared_index_is_ready_before_any_worker_starts(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    attempt = tmp_path / "attempt"

    def inspect_before_spawn(*args, **kwargs):
        database = attempt / "checkpoint_index.sqlite3"
        assert database.is_file(), "shared index must be provisioned by the parent"
        with sqlite3.connect(str(database)) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("SELECT COUNT(*) FROM epoch_checkpoints").fetchone()[0] == 0
        raise RuntimeError("inspection complete without starting workers")

    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.evaluate_parallel_candidates", inspect_before_spawn)
    with pytest.raises(RuntimeError, match="inspection complete"):
        evaluate_cnn_candidates(context, attempt)
    state = json.loads((attempt / "parallel-search-state.json").read_bytes())
    assert state["reserved_epochs"] == 0 and state["phase"] == "failed"


def test_two_cpu_candidates_use_separate_checkpoints_without_export(tmp_path):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    before = {p.pid for p in multiprocessing.active_children()}
    journal, records = evaluate_cnn_candidates(context, tmp_path / "attempt")
    assert [r["trial"] for r in records] == [1, 2]
    assert all(r["best_epoch"] == 1 for r in records)
    assert journal.state["reserved_epochs"] == 2
    assert journal.state["phase"] == "evaluated"
    assert sorted(item["candidate"] for item in journal.state["worker_exits"]) == [0, 1]
    assert len(list(journal.attempt.glob("trial-*/checkpoints/in_progress/*-resume.json"))) == 2
    assert not list(journal.attempt.rglob("*.onnx"))
    assert inspect_parallel_source(journal.attempt, context,
        expected_identity=parallel_search_identity(context))["resume_authorized"] is False
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_retry_never_silently_starts_fresh(tmp_path):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"), source="parent",
        parameters={"epochs": 1, "hpo": spec()})
    with pytest.raises(ValueError, match="refusing fresh fallback"):
        evaluate_cnn_candidates(context, tmp_path / "attempt")
    assert not (tmp_path / "attempt").exists()


def test_preparation_failure_seals_without_training(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    def fail(*args):
        raise OSError("injected directory preparation failure")
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution._prepare_payloads", fail)
    with pytest.raises(OSError, match="preparation failure"):
        evaluate_cnn_candidates(context, tmp_path / "attempt")
    state = json.loads((tmp_path / "attempt/parallel-search-state.json").read_bytes())
    assert state["phase"] == "failed" and state["reserved_epochs"] == 0
    assert state["search_identity"]["dataset_sha256"]
    assert not list((tmp_path / "attempt").glob("trial-*"))


@pytest.mark.parametrize("exhaust_at", ["identity", "preparation", "neither"])
def test_preparation_time_is_not_given_back_to_candidate_budget(tmp_path, monkeypatch, exhaust_at):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    clock, prepared, dispatched = [0.], [], []
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.time.monotonic", lambda: clock[0])
    def identity(*args):
        clock[0] += 121 if exhaust_at == "identity" else 20
        return {"contract": "test-clock"}
    def prepare(*args):
        prepared.append(True)
        clock[0] += 121 if exhaust_at == "preparation" else 10
        return []
    def run(*args, **kwargs):
        dispatched.append(kwargs["timeout_seconds"])
        raise RuntimeError("stop before actual training")
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.parallel_search_identity", identity)
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution._prepare_payloads", prepare)
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.evaluate_parallel_candidates", run)
    expected = RuntimeError if exhaust_at == "neither" else TimeoutError
    with pytest.raises(expected):
        evaluate_cnn_candidates(context, tmp_path / "attempt")
    assert dispatched == ([90.] if exhaust_at == "neither" else [])
    assert prepared == ([] if exhaust_at == "identity" else [True])
    state = json.loads((tmp_path / "attempt/parallel-search-state.json").read_bytes())
    assert state["phase"] == "failed" and state["reserved_epochs"] == 0
    assert state["elapsed_seconds"] == clock[0]
