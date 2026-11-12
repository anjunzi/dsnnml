"""A failed upstream fit is not lost GNN training progress."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.models.reduction import PODReducer
from dsnnml.service.app import create_app
from dsnnml.service.pretraining_retry import upstream_failure_precluded_node
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner, request
from tests.service.test_service_e2e import _wait_terminal


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
def test_retry_after_pod_failed_before_gnn_started(tmp_path, monkeypatch, family):
    body = (designed_request if family in {"sage", "gat"} else request)(
        tmp_path, pinn=family == "physics", aggregator=family if family in {"sage", "gat"} else "sage")
    body["initialization_policy"] = "fresh"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=inline_runner())) as client:
        def fail(*args, **kwargs):
            raise OSError("test upstream POD failure before GNN")

        with monkeypatch.context() as patch:
            patch.setattr(PODReducer, "fit", fail)
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait_terminal(client, source)
        assert failed["status"] == "failed" and "upstream POD failure" in failed["error"]
        stages = client.get(f"/jobs/{source}/stages").json()
        assert not any(stage["component"] == "GNNTopologyModel" for stage in stages)
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait_terminal(client, target)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 0


@pytest.mark.parametrize("mutation", ["none", "missing", "corrupt", "wrong_graph", "wrong_node",
                                     "wrong_name", "succeeded", "unrelated", "progress", "target_started"])
def test_pretraining_evidence_fails_closed(tmp_path, mutation):
    ns = SimpleNamespace
    profile = ns(graph=ns(graph_id="field", nodes=[ns(node_id=n, component=c) for n, c in
                     [("pod", "PODReducer"), ("network", "GNNTopologyModel"), ("other", "PODReducer")]],
                         edges=[ns(source_node="pod", target_node="network")]),
                 plan=ns(stages=[ns(stage_id="stage-1", node_ids=["pod", "other"]),
                                 ns(stage_id="stage-2", node_ids=["network"])]))
    stages = tmp_path / "stages"
    stages.mkdir()
    node = "other" if mutation == "unrelated" else "pod"
    value = {"node_id": node, "stage_id": "stage-1", "component": "PODReducer", "status": "failed",
             "execution_envelope": {"graph_id": "field", "node_id": node, "stage_id": "stage-1"}}
    if mutation == "wrong_graph":
        value["execution_envelope"]["graph_id"] = "another"
    if mutation == "wrong_node":
        value["execution_envelope"]["node_id"] = "another"
    if mutation == "succeeded":
        value["status"] = "succeeded"
    name = hashlib.sha256(f"stage-1\0{node}".encode()).hexdigest()[:20] + ".json"
    if mutation == "wrong_name":
        name = "wrong.json"
    if mutation != "missing":
        (stages / name).write_text("{" if mutation == "corrupt" else json.dumps(value), encoding="utf-8")
    if mutation == "progress":
        progress = tmp_path / "checkpoints/in_progress"
        progress.mkdir(parents=True)
        (progress / "opaque-progress.pt").write_bytes(b"test")
    if mutation == "target_started":
        name = hashlib.sha256(b"stage-2\0network").hexdigest()[:20] + ".json"
        (stages / name).write_text(json.dumps({"node_id": "network"}), encoding="utf-8")
    assert upstream_failure_precluded_node(tmp_path, profile, "network") is (mutation == "none")
