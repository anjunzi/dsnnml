"""Real isolated SQLite authority; not HTTP admission or stopped-worker proof."""

import copy
import json

import pytest

from dsnnml.service.order_repository import (
    ProductionOrderRepository,
    ReadOnlyRunRepository,
    _fingerprint,
)
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_order_contract import CONTRACT, prepare_tpe_order
from dsnnml.service.tpe_retry_authority import inspect_tpe_retry_authority
from tests.service.test_cnn_api import _dataset, _request


def owned(tmp_path, monkeypatch, *, real=False):
    pytest.importorskip("optuna")
    path = tmp_path / "data.npz"
    _dataset(path)
    order = {**_request(path), "order_id": "tpe-order", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, channels=[2], hpo={
        "sampler": "tpe", "search_space": {"lr": [.001, .003]}, "max_trials": 2,
        "timeout_seconds": 120, "seed": 7, "startup_trials": 2, "max_suggestions": 8,
        "max_reserved_epochs": 256})
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    source = {"job_id": "source", "order_id": order["order_id"], "status": "pending", "device": "cpu",
              "source_job_id": "", "root_job_id": "source", "attempt": 1,
              "internal_execution_contract": CONTRACT, "delivery_options": {}}
    repository.reserve(order=order, job_id="source", request_fingerprint=repository.request_fingerprint(
        order, device="cpu", delivery_options={}), idempotency_key=None, initial_run=source)
    (jobs / "source").mkdir()
    prepared = prepare_tpe_order(order, jobs / "source", "source")
    if real:
        class StopAfterFirst:
            calls = 0
            def raise_if_requested(self, point):
                if point == "tpe_before_suggestion":
                    self.calls += 1
                    if self.calls == 2:
                        raise RuntimeError("simulated failure after first real candidate")
        prepared["context"].cancellation_token = StopAfterFirst()
        expected = RuntimeError
    else:
        import dsnnml.service.cnn_execution as cnn
        def fail(*args, **kwargs):
            raise OSError("simulated training failure")
        monkeypatch.setattr(cnn, "execute_cnn_field", fail)
        expected = OSError
    with pytest.raises(expected):
        execute_tpe_cnn_trials(prepared["context"], prepared["spec"], timeout_seconds=prepared["timeout_seconds"],
                               max_reserved_epochs=prepared["max_reserved_epochs"])
    source["status"] = "failed"
    repository.upsert_run(source)
    child = {**source, "job_id": "child", "source_job_id": "source", "attempt": 2, "status": "pending",
             "retry_reason": "continue", "retry_idempotency_key": "",
             "retry_request_fingerprint": _fingerprint({"source_job_id": "source", "reason": "continue"})}
    repository.reserve_retry(source=repository.get_run_with_order("source"), initial_run=child)
    child["status"] = "running"
    repository.upsert_run(child)
    (jobs / "child").mkdir()
    for run in (source, child):
        (jobs / run["job_id"] / "order.json").write_text(json.dumps(order))
        (jobs / run["job_id"] / "status.json").write_text(json.dumps(run))
    return repository, jobs, order


def test_real_candidate_order_bound_failure_and_direct_child(tmp_path, monkeypatch):
    repository, jobs, order = owned(tmp_path, monkeypatch, real=True)
    before = {str(p.relative_to(jobs)): p.read_bytes() for p in jobs.rglob("*.json")}
    result = inspect_tpe_retry_authority(ReadOnlyRunRepository(repository.db_path), jobs, "source", "child")
    assert result["authority_status"] == "verified" and result["recovery_authorized"] is False
    assert result["order_id"] == order["order_id"] and result["reserved_epochs"] == 1
    assert result["remaining_seconds"] > 0 and "stopped_worker_ownership" in result["pending_checks"]
    assert {str(p.relative_to(jobs)): p.read_bytes() for p in jobs.rglob("*.json")} == before


@pytest.mark.parametrize("phase", ["verifying", "verification_failed", "reserved"])
def test_consumed_delivery_cannot_bypass_cost_via_training_retry(tmp_path, monkeypatch, phase):
    repository, jobs, _ = owned(tmp_path, monkeypatch)
    source = repository.get_run("source")
    # Simulate the owning delivery transaction, never an ordinary status writer.
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._upsert_run(connection, {**source, "tpe_delivery_reservation": {"phase": phase}})
    with pytest.raises(ValueError, match="separate delivery recovery"):
        inspect_tpe_retry_authority(repository, jobs, "source", "child")


@pytest.mark.parametrize("field,value", [
    ("source_job_id", "another"), ("root_job_id", "another"), ("attempt", 3), ("attempt", True),
    ("status", "pending"), ("device", "cuda:0"), ("internal_execution_contract", ""),
    ("delivery_options", {"changed": True}),
])
def test_invalid_child_authority_rejected_even_with_matching_disk(tmp_path, monkeypatch, field, value):
    repository, jobs, order = owned(tmp_path, monkeypatch)
    child = repository.get_run("child")
    child[field] = value
    repository.upsert_run(child)
    (jobs / "child/status.json").write_text(json.dumps(child))
    with pytest.raises(ValueError):
        inspect_tpe_retry_authority(ReadOnlyRunRepository(repository.db_path), jobs, "source", "child")


@pytest.mark.parametrize("change", ["disk_spec", "dataset", "source_status", "terminal"])
def test_source_scope_changes_are_not_accepted(tmp_path, monkeypatch, change):
    repository, jobs, order = owned(tmp_path, monkeypatch)
    if change == "disk_spec":
        altered = copy.deepcopy(order)
        altered["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["seed"] += 1
        (jobs / "source/order.json").write_text(json.dumps(altered))
    elif change == "dataset":
        with (tmp_path / "data.npz").open("ab") as stream:
            stream.write(b"modified")
    elif change == "source_status":
        run = repository.get_run("source")
        run["status"] = "succeeded"
        with pytest.raises(ValueError, match="owning completion"):
            repository.upsert_run(run)
        with repository._connect() as connection:
            repository._upsert_run(connection, run)
        (jobs / "source/status.json").write_text(json.dumps(run))
    else:
        (jobs / "source/tpe/attempt-terminal.json").unlink()
    with pytest.raises(ValueError):
        inspect_tpe_retry_authority(ReadOnlyRunRepository(repository.db_path), jobs, "source", "child")


def test_order_compilation_owns_inputs_and_does_not_open_public_tpe(tmp_path, monkeypatch):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    repository, jobs, order = owned(tmp_path, monkeypatch)
    before = copy.deepcopy(order)
    plan = prepare_tpe_order(order, jobs / "child", "child")
    plan["spec"]["space"]["lr"].append(.5)
    assert order == before
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    with pytest.raises(ValueError):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_authority_change_during_observation_rejected(tmp_path, monkeypatch):
    repository, jobs, order = owned(tmp_path, monkeypatch)
    class Changing:
        calls = 0
        def get_run_with_order(self, run_id):
            self.calls += 1
            record = repository.get_run_with_order(run_id)
            if self.calls > 2:
                record["run"]["attempt"] += 1
            return record
    with pytest.raises(ValueError):
        inspect_tpe_retry_authority(Changing(), jobs, "source", "child")


def test_dataset_changed_after_first_evidence_check_rejected(tmp_path, monkeypatch):
    import dsnnml.service.tpe_retry_authority as authority

    repository, jobs, order = owned(tmp_path, monkeypatch)
    original = authority.inspect_tpe_attempt
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with (tmp_path / "data.npz").open("ab") as stream:
            stream.write(b"changed after first check")
        return result
    monkeypatch.setattr(authority, "inspect_tpe_attempt", changed)
    with pytest.raises(ValueError, match="changed"):
        inspect_tpe_retry_authority(ReadOnlyRunRepository(repository.db_path), jobs, "source", "child")


@pytest.mark.parametrize("change", ["sampler", "missing", "epoch_limit", "startup", "space", "binding"])
def test_invalid_immutable_search_plan_rejected(tmp_path, monkeypatch, change):
    repository, jobs, order = owned(tmp_path, monkeypatch)
    altered = copy.deepcopy(order)
    spec = altered["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    if change == "sampler":
        spec["sampler"] = "random"
    elif change == "missing":
        del spec["max_suggestions"]
    elif change == "epoch_limit":
        spec["max_reserved_epochs"] = 1
    elif change == "startup":
        spec["startup_trials"] = True
    elif change == "space":
        spec["search_space"] = {"epochs": [1, 2]}
    else:
        altered["data_bindings"]["another.training_data"] = altered["data_bindings"].pop("cnn.training_data")
    with pytest.raises(ValueError):
        prepare_tpe_order(altered, jobs / "child", "child")
