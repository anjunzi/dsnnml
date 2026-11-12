"""Synthetic multi-attempt time accounting; no training or process claims."""

import hashlib
import json

import pytest

from dsnnml.service.cnn_parallel_execution import evaluate_cnn_candidates, parallel_search_identity
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.cnn_parallel_recovery import (
    plan_parallel_recovery,
    prepare_parallel_service_recovery,
)
from tests.service.test_cnn_parallel_recovery import setup_source
from tests.service.test_cnn_parallel_stopped_authority import prepared
from tests.service.test_cnn_resume import _context
from tests.service.test_cnn_search import spec


def observation(journal, upper):
    digest = hashlib.sha256(journal.path.read_bytes()).hexdigest()
    return {"journal_sha256": digest,
            "receipt": {"journal_sha256": digest, "elapsed_seconds_upper_bound": upper}}


def test_two_retries_charge_each_supervised_attempt_once(tmp_path):
    source, target, first = setup_source(tmp_path)
    first.finish("failed")
    observations = {"source": observation(first, 10.)}
    plan = plan_parallel_recovery(target, source, supervised_sources=observations)
    assert plan["prior_elapsed_seconds"] == 10. and plan["remaining_seconds"] == 110.
    second = ParallelSearchJournal(tmp_path / "target/hpo" / ("b" * 32), target)
    second.bind_identity(parallel_search_identity(target))
    second.inherit_budget(plan)
    second.finish("failed")
    observations["target"] = observation(second, 20.)
    third = _context(tmp_path / "third", tmp_path / "data.npz", source="target",
        parameters={"epochs": 2, "hpo": spec()})
    before = first.path.read_bytes(), second.path.read_bytes()
    result = plan_parallel_recovery(third, target, ancestor_contexts={"source": source},
        supervised_sources=observations)
    assert result["prior_elapsed_seconds"] == 30. and result["remaining_seconds"] == 90.
    assert result["prior_reserved_epochs"] == 0 and result["projected_reserved_epochs"] == 4
    assert before == (first.path.read_bytes(), second.path.read_bytes())
    observations["source"]["receipt"]["elapsed_seconds_upper_bound"] = 11.
    with pytest.raises(ValueError, match="ancestor evidence"):
        plan_parallel_recovery(third, target, ancestor_contexts={"source": source}, supervised_sources=observations)


@pytest.mark.parametrize("fault", ["missing", "hash", "under", "nan", "exhausted"])
def test_bad_supervised_budget_never_falls_back_to_journal(tmp_path, fault):
    source, target, journal = setup_source(tmp_path)
    journal.finish("failed")
    observations = {"source": observation(journal, 10.)}
    if fault == "missing":
        observations.clear()
    elif fault == "hash":
        observations["source"]["journal_sha256"] = "0" * 64
    else:
        observations["source"]["receipt"]["elapsed_seconds_upper_bound"] = {
            "under": -1., "nan": float("nan"), "exhausted": 120.}[fault]
    with pytest.raises((ValueError, TimeoutError)):
        plan_parallel_recovery(target, source, supervised_sources=observations)


def test_service_adapter_charges_verified_supervision(tmp_path):
    repository, _, _, _ = prepared(tmp_path)
    result = prepare_parallel_service_recovery(repository, tmp_path, "child")
    assert result["plan"]["prior_elapsed_seconds"] == 10.
    assert result["plan"]["remaining_seconds"] == 110.
    assert not result["resume_authorized"]
    assert "supervised_cumulative_budget" not in result["pending_checks"]


def test_candidate_dispatch_receives_only_remaining_supervised_time(tmp_path, monkeypatch):
    source, target, journal = setup_source(tmp_path)
    journal.finish("failed")
    seen = []
    def stop_before_training(*args, **kwargs):
        seen.append(kwargs["timeout_seconds"])
        raise RuntimeError("stop before spawn")
    monkeypatch.setattr("dsnnml.service.cnn_parallel_execution.evaluate_parallel_candidates", stop_before_training)
    attempt = tmp_path / "target/hpo" / ("c" * 32)
    with pytest.raises(RuntimeError, match="stop before spawn"):
        evaluate_cnn_candidates(target, attempt, source_context=source,
            supervised_sources={"source": observation(journal, 10.)})
    assert len(seen) == 1 and 0 < seen[0] <= 110.
    state = json.loads((attempt / "parallel-search-state.json").read_bytes())
    assert state["inherited_budget"]["prior_elapsed_seconds"] == 10.
    assert state["elapsed_seconds"] >= 10.
    assert state["reserved_epochs"] == 0
