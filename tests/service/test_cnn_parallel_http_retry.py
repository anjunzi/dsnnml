"""Two one-epoch CPU candidates, HTTP rejection/retry/idempotency and SQLite."""

import json
import os

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_parallel_sqlite_retry import _fail_publication


def _route(context):
    if context.runtime.metadata.get("resume_source_run_id"):
        return execute_cnn_field(context)
    return _fail_publication(context)


def _registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _route))
    return registry


@pytest.mark.skipif(os.name != "nt", reason="parallel recovery requires Windows supervision")
@pytest.mark.parametrize("selection_mode", ["single", "seeded_multi", "architecture_multi"])
def test_http_parallel_source_retry_preflight_and_delivery(tmp_path, monkeypatch, selection_mode):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1,
        hpo={"search_space": {"lr": [.001, .003]}, "max_trials": 2, "timeout_seconds": 120, "seed": 9, "workers": 2})
    if selection_mode == "seeded_multi":
        hpo = body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
        hpo.update(search_space={"lr": [.001]}, max_trials=1,
            repetitions={"training_seeds": [17, 29], "aggregation": "mean", "delivery_seed": 29, "max_evaluations": 2},
            multi_objective={"objectives": ["validation_standardized_mse", "trainable_parameter_count"],
                "selection": {"strategy": "lexicographic", "priority": ["validation_standardized_mse", "trainable_parameter_count"]}})
    if selection_mode == "architecture_multi":
        hpo = body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
        hpo.update(search_space={"channels": [[2], [4]]},
            multi_objective={"objectives": ["validation_standardized_mse", "trainable_parameter_count"],
                "selection": {"strategy": "lexicographic", "priority": ["trainable_parameter_count", "validation_standardized_mse"]}})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(execution_backends=backends))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        source_root = app.state.manager._job_dir(source)
        receipt = next((source_root / "hpo").glob("*/parallel-supervised-exit.json"))
        original = receipt.read_bytes()
        jobs_before = client.get("/jobs").json()
        try:
            receipt.write_text("{}", encoding="utf-8")
            invalid = client.post(f"/jobs/{source}/retry", json={})
            assert invalid.status_code == 409, invalid.text
            assert client.get("/jobs").json() == jobs_before
        finally:
            receipt.write_bytes(original)
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        repository = app.state.manager._orders
        source_record = repository.get_run(source)
        reserve = repository.reserve_retry
        attempts = []
        def changed_at_transaction(**kwargs):
            attempts.append(kwargs["initial_run"]["job_id"])
            changed = {**source_record, "error": "changed after numerical preflight"}
            repository.upsert_run(changed)
            try:
                return reserve(**kwargs)
            finally:
                repository.upsert_run(source_record)
        with monkeypatch.context() as scope:
            scope.setattr(repository, "reserve_retry", changed_at_transaction)
            conflict = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "changed-source"})
        assert conflict.status_code == 409, conflict.text
        assert len(attempts) == 1 and repository.get_run(attempts[0]) is None
        assert not (tmp_path / "jobs" / attempts[0]).exists()
        assert client.get("/jobs").json() == jobs_before
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "parallel-once"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        done = _wait(client, child)
        assert done["status"] == "succeeded", done
        root = app.state.manager._job_dir(child)
        state = json.loads(next((root / "hpo").glob("*/parallel-search-state.json")).read_bytes())
        assert state["phase"] == "delivered" and state["reserved_epochs"] == 2
        assert [action["action"] for action in state["inherited_budget"]["actions"]] == ["reuse", "reuse"]
        onnx.checker.check_model(onnx.load(str(root / "onnx/blackbox_step.onnx")))
        report = json.loads((root / "cnn/report.json").read_bytes())["hpo"]
        assert report["execution_mode"] == "parallel"
        assert report["recovery"]["source_run_id"] == source
        if selection_mode == "seeded_multi":
            assert report["strategy"] == "pareto_finite_candidates"
            assert report["selected_trial"] == 2 and report["delivery_seed"] == 29
            group = report["candidate_groups"][0]
            assert group["training_seeds"] == [17, 29]
            assert group["mean_validation_loss"] == pytest.approx(sum(group["validation_losses"]) / 2)
            assert report["pareto_candidates"] == [1]
            assert report["test_used_for_selection"] is False
        if selection_mode == "architecture_multi":
            assert report["strategy"] == "pareto_finite_candidates"
            groups = report["candidate_groups"]
            assert len(groups) == 2
            records = report["trials"]
            # Conv(2->w,3x3)+bias+BatchNorm affine+Linear(w->2).
            assert {row["trainable_parameter_count"] for row in records} == {48, 94}
            for row in records:
                assert row["trainable_parameter_count"] == 23 * row["parameters"]["channels"][0] + 2
            values = [g["objective_values"] for g in groups]
            names = ["validation_standardized_mse", "trainable_parameter_count"]
            expected_front = [g["candidate"] for g, v in zip(groups, values)
                if not any(all(other[n] <= v[n] for n in names) and any(other[n] < v[n] for n in names)
                           for other in values)]
            assert report["pareto_candidates"] == expected_front
            selected = records[report["selected_trial"] - 1]
            assert selected["parameters"]["channels"] == [2]
            assert report["selection_values"]["trainable_parameter_count"] == 48
            assert report["test_used_for_selection"] is False
        jobs_after = client.get("/jobs").json()
        replay = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "parallel-once"})
        assert replay.status_code in (200, 202) and replay.json()["job_id"] == child, replay.text
        assert client.get("/jobs").json() == jobs_after
