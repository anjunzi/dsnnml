"""Public HTTP three-generation recovery after two real owned node exits."""

import json
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_hard_exit_lifecycle import _fault_registry
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
def test_two_interrupted_generations_then_success_preserve_ancestors(tmp_path, mode, make_order):
    jobs, body = tmp_path / "jobs", make_order(tmp_path)
    sources, preserved = [], {}
    for generation, window in enumerate(("before_publish", "after_publish"), start=1):
        marker = tmp_path / ("exit-" + str(generation) + ".json")
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(partial(_fault_registry, marker=str(marker), window=window)))
        with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends), execution_mode=mode)) as client:
            if not sources:
                response = client.post("/production-orders", json=body)
            else:
                request = {"idempotency_key": "second-generation"}
                preview = client.post("/jobs/" + sources[-1]["job_id"] + "/retry/validate", json=request)
                assert preview.status_code == 200 and preview.json()["eligible"], preview.text
                response = client.post("/jobs/" + sources[-1]["job_id"] + "/retry", json=request)
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            result = _wait(client, identifier)
            assert result["status"] == "failed" and "exitcode=73" in str(result), result
            assert result["attempt"] == generation
            sources.append(result)
            assert client.get("/jobs/" + identifier + "/bundle").status_code != 200
            stage = client.get("/jobs/" + identifier + "/stages").json()
            assert len(stage) == 1 and stage[0]["status"] == "failed", stage
        evidence = json.loads(marker.read_text(encoding="utf-8"))
        assert evidence["run_id"] == identifier and evidence["window"] == window
        assert evidence["artifacts"], "fault must follow actual numerical work"
        preserved.update({path: Path(path).read_bytes() for path in evidence["artifacts"].values()})
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        request = {"idempotency_key": "third-generation"}
        middle = sources[-1]["job_id"]
        preview = client.post("/jobs/" + middle + "/retry/validate", json=request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "pod_stopped_lineage" in preview.json()["checked"]
        response = client.post("/jobs/" + middle + "/retry", json=request)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded" and result["attempt"] == 3, result
        assert result["root_job_id"] == sources[0]["job_id"] and result["source_job_id"] == middle
        assert client.get("/jobs/" + target + "/bundle").status_code == 200
        stage = client.get("/jobs/" + target + "/stages").json()
        assert len(stage) == 1 and stage[0]["status"] == "succeeded" and not stage[0].get("cache_origin"), stage
        assert client.post("/jobs/" + middle + "/retry", json=request).json()["job_id"] == target
        for source in sources:
            assert client.get("/jobs/" + source["job_id"]).json() == source
            assert client.get("/jobs/" + source["job_id"] + "/bundle").status_code != 200
        assert len(client.get("/jobs").json()["jobs"]) == 3
    assert {path: Path(path).read_bytes() for path in preserved} == preserved
