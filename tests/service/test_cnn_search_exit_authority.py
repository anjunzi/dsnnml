"""Owned HTTP failure + read-only authority checks; one CPU batch per source."""

import json
import os
from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_search_exit_authority import (
    inspect_hpo_exit_authority,
    inspect_hpo_recovery_files,
)
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_search_supervision import _hard_exit_cnn

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows owned Job receipt first version")


def crash_registry(component):
    assert component == "CNNFieldEncoder"
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _hard_exit_cnn))
    return registry


@pytest.fixture(scope="module", params=["runtime_policy", "fresh"])
def owned_failure(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("hpo-exit-authority")
    path = root / "data.npz"
    _dataset(path)
    body = _request(path)
    body["initialization_policy"] = request.param
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(checkpoint_interval_batches=1,
        hpo={"search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 120, "seed": 9})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(crash_registry))
    app = create_app(jobs_dir=root / "jobs", runner=DefaultJobRunner(execution_backends=backends))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        done = _wait(client, job_id)
        assert done["status"] == "failed", done
        manager = app.state.manager
        yield client, manager, job_id


def test_owned_failed_run_matches_supervised_request_and_stage(owned_failure):
    _, manager, job_id = owned_failure
    root = manager._job_dir(job_id)
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = inspect_hpo_exit_authority(manager._orders, manager.jobs_dir, job_id)
    assert result["authority_status"] == "verified" and not result["recovery_authorized"]
    assert result["tree_exit_status"] == "observed_empty_owned_job"
    assert result["order_id"] == manager.require_order_snapshot(job_id)["order_id"]
    assert result["reserved_epochs"] == 2 and "checkpoint_commit_window" in result["pending_checks"]
    files = inspect_hpo_recovery_files(manager._orders, manager.jobs_dir, job_id)
    assert files["checkpoint_window_status"] == "verified" and not files["recovery_authorized"]
    assert files["completed_trials"] == 0 and files["active_trial"] == 1
    assert files["replay_reserved_epochs"] == 1 and files["planned_total_reserved_epochs"] == 3
    assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["order", "status", "stage", "request", "metadata", "authority", "changing"])
def test_mismatched_source_never_grants_authority(owned_failure, fault):
    _, manager, job_id = owned_failure
    root = manager._job_dir(job_id)
    repository = manager._orders
    restore = None
    if fault in {"authority", "changing"}:
        original = repository.get_run_with_order(job_id)
        class Changed:
            calls = 0
            def get_run_with_order(self, requested):
                assert requested == job_id
                self.calls += 1
                record = deepcopy(original)
                if fault == "authority" or self.calls > 1:
                    record["run"]["status"] = "succeeded"
                return record
        repository = Changed()
    else:
        paths = {"order": root / "order.json", "status": root / "status.json",
                 "stage": next((root / "stages").glob("*.json")),
                 "request": next((root / "hpo").glob("*/supervised-request.json")),
                 "metadata": next((root / "hpo").glob("*/supervised-request.json"))}
        path = paths[fault]
        restore = path, path.read_bytes()
        value = json.loads(restore[1])
        if fault == "order":
            value["order_id"] = "other-order"
        elif fault == "status":
            value["source_job_id"] = "another-run"
        elif fault == "stage":
            value["execution_fingerprint"] = "0" * 64
        elif fault == "metadata":
            value["runtime"]["metadata"]["overrides"] = {"epochs": 99}
        else:
            value["request_id"] = "other-request"
        path.write_text(json.dumps(value), encoding="utf-8")
    try:
        with pytest.raises(ValueError):
            inspect_hpo_exit_authority(repository, manager.jobs_dir, job_id)
    finally:
        if restore:
            restore[0].write_bytes(restore[1])
