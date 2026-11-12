"""Service adapter wiring with synthetic authority, before worker dispatch."""

import json
import sqlite3

import pytest

from dsnnml.service.cnn_parallel_authority import reconstruct_parallel_contexts
from dsnnml.service.cnn_parallel_pipeline import execute_parallel_search
from tests.service.test_cnn_parallel_stopped_authority import prepared


def test_retry_missing_database_never_starts_fresh(tmp_path):
    repository, _, _, _ = prepared(tmp_path)
    child = reconstruct_parallel_contexts(repository, tmp_path, "child")["contexts"]["child"]
    with pytest.raises(sqlite3.OperationalError):
        execute_parallel_search(child)
    assert not (tmp_path / "child/hpo").exists()
    assert not (tmp_path / "control_plane.sqlite3").exists()


def test_retry_rechecks_authority_before_reserving_candidate(tmp_path, monkeypatch):
    repository, records, _, _ = prepared(tmp_path)
    child = reconstruct_parallel_contexts(repository, tmp_path, "child")["contexts"]["child"]
    monkeypatch.setattr("dsnnml.service.order_repository.ReadOnlyRunRepository", lambda path: repository)

    def change_before_spawn(*args, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 110.
        records["root"]["run"]["status"] = "running"
        kwargs["before_start"](0)
        pytest.fail("changed source must reject before starting a worker")

    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.evaluate_parallel_candidates", change_before_spawn)
    with pytest.raises(ValueError, match="failed ancestors"):
        execute_parallel_search(child)
    journal = next((tmp_path / "child/hpo").glob("*/parallel-search-state.json"))
    state = json.loads(journal.read_bytes())
    assert state["phase"] == "failed" and state["reserved_epochs"] == 0
    assert state["inherited_budget"]["prior_elapsed_seconds"] == 10.
