"""Tiny real CPU Runs; delivery failures/cancellation windows are injected."""

import json
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order


@pytest.mark.parametrize("fault", [None, "basis", "training", "evaluation", "bundle"])
def test_failed_delivery_restart_retry_rebuilds_and_preserves_source(tmp_path, monkeypatch, fault):
    request = order(tmp_path)
    jobs = tmp_path / "jobs"

    def fail(*args, **kwargs):
        raise RuntimeError("injected after real identification node")

    with monkeypatch.context() as patch:
        patch.setattr("dsnnml.service.run_delivery.finalize_run_delivery", fail)
        with TestClient(create_app(jobs_dir=jobs)) as client:
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert _wait(client, source)["status"] == "failed"
    stage = json.loads(next((jobs / source / "stages").glob("*.json")).read_text(encoding="utf-8"))
    assert stage["status"] == "succeeded" and stage["cache_reusable"] is False
    before = {name: Path(path).read_bytes() for name, path in stage["artifacts"].items()}
    if fault == "bundle":
        Path(stage["artifacts"]["bundle"]).write_bytes(b"damaged old result")
    elif fault:
        (tmp_path / (fault + ".npz")).write_bytes(b"changed source")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "retry-once"})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        result = _wait(client, retry)
        if fault in {"basis", "training", "evaluation"}:
            assert result["status"] == "failed", result
            assert client.get("/jobs/" + retry + "/bundle").status_code != 200
        else:
            assert result["status"] == "succeeded", result
            assert client.get("/jobs/" + retry + "/bundle").content == before["bundle"]
            target = json.loads(next((jobs / retry / "stages").glob("*.json")).read_text(encoding="utf-8"))
            assert target["cache_reusable"] is False and not target.get("cache_origin")
            assert target["cache_validation"]["reason"] == "pod_identification_rebuild_required"
            assert "node_process" in client.get("/jobs/" + retry + "/stages").text
            assert client.get("/jobs/" + retry + "/card").json()["job_id"] == retry
        assert client.post("/jobs/" + source + "/retry", json={"idempotency_key": "retry-once"}).json()["job_id"] == retry
    for name, path in stage["artifacts"].items():
        if name != fault:
            assert Path(path).read_bytes() == before[name]


def test_http_cancel_after_node_before_delivery_no_public_bundle(tmp_path, monkeypatch):
    from dsnnml.service import run_delivery

    entered, release = Event(), Event()
    finalize = run_delivery.finalize_run_delivery

    def gated(*args, **kwargs):
        entered.set()
        if not release.wait(15):
            raise RuntimeError("test gate not released")
        return finalize(*args, **kwargs)

    monkeypatch.setattr(run_delivery, "finalize_run_delivery", gated)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=order(tmp_path))
        assert response.status_code == 202, response.text
        identifier = response.json()["job_id"]
        try:
            assert entered.wait(15), "real node did not reach delivery gate"
            canceled = client.post("/jobs/" + identifier + "/cancel", json={"reason": "test cancellation"})
            assert canceled.status_code == 200, canceled.text
        finally:
            release.set()
        assert _wait(client, identifier)["status"] == "canceled"
        assert client.get("/jobs/" + identifier + "/bundle").status_code != 200
        assert client.post("/jobs/" + identifier + "/retry", json={"idempotency_key": "cancel-retry"}).status_code == 409


def test_graph_recovery_declaration_matches_rebuild_contract(tmp_path):
    recipe = order(tmp_path)["recipe_snapshot"]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/model-graphs/validate", json={"graph": recipe})
        assert result.status_code == 200, result.text
        capability = result.json()["training_capabilities"]
        retry = next(mode for mode in capability["modes"] if mode["operation"] == "retry")
        assert retry["initialization"] == "reexecution"
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
        from dsnnml.domain.recovery_capabilities import recovery_capabilities

        graph = ModelGraph.from_dict(recipe)
        recovery = recovery_capabilities(GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)))
        assert recovery["stage_reuse"] == "unsupported"
        assert recovery["possible_outcomes"] == ["reexecution", "recovery_rejected"]
        assert client.get("/jobs").json()["jobs"] == []
