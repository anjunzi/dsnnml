"""Fresh orders isolate recovery identity; retries of that order retain progress."""

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest, initialization_policies
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service import test_anomaly_api, test_anomaly_resume_api
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume_api import _inline_runner, _run_start, _submit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path", sorted((ROOT / "sample_data").rglob("production_order*.json")),
                         ids=lambda path: path.parent.name + "/" + path.name)
def test_order_isolation_and_default_digest_for_every_shipped_graph(path):
    order = json.loads(path.read_text(encoding="utf-8"))
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    original = hashlib.sha256(json.dumps(graph.to_dict(), ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":")).encode()).hexdigest()
    assert execution_config_digest(profile, order) == original
    first = {**order, "initialization_policy": "fresh", "order_id": "fresh-a"}
    # Every shipped sample here supports fresh, including temporal/Joint/SAC.
    # Assert independently of the production policy predicate so a regression
    # cannot silently bypass the order-isolation checks below.
    assert "fresh" in initialization_policies(profile)
    digest = execution_config_digest(profile, first)
    assert digest != original
    assert execution_config_digest(profile, copy.deepcopy(first)) == digest
    assert execution_config_digest(profile, {**first, "order_id": "fresh-b"}) != digest
    with pytest.raises(ValueError):
        execution_config_digest(profile, {**first, "order_id": ""})


def test_policy_is_frozen_idempotent_and_described_in_capabilities(tmp_path):
    path = tmp_path / "grid.npz"
    _dataset(path)
    request = _request(path)
    request.update(initialization_policy="fresh", idempotency_key="fresh-same")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        first = client.post("/production-orders", json=request)
        assert first.status_code == 202, first.text
        repeat = client.post("/production-orders", json=request)
        assert repeat.json()["job_id"] == first.json()["job_id"]
        assert repeat.json()["idempotent_replay"]
        changed = client.post("/production-orders", json={**request, "initialization_policy": "runtime_policy"})
        assert changed.status_code == 409
        invalid = client.post("/production-orders", json={**request, "initialization_policy": "inherit"})
        assert invalid.status_code == 422
        graph = client.post("/model-graphs/validate", json={"graph": request["recipe_snapshot"]}).json()
        mode = graph["training_capabilities"]["modes"][0]
        assert mode["initialization_policies"] == ["runtime_policy", "fresh"]
        assert "initialization_policy" in mode["editable_fields"]


def test_fresh_rejects_parent_weight_initialization_before_submission(tmp_path):
    path = tmp_path / "grid.npz"
    _dataset(path)
    request = _request(path)
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"] = {
        "parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
        "model_sha256": "b" * 64, "reason": "test",
    }
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        graph = client.post("/model-graphs/validate", json={"graph": request["recipe_snapshot"]}).json()
        assert graph["training_capabilities"]["modes"][0]["initialization_policies"] == ["runtime_policy"]
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


def _pod_request(tmp_path):
    import numpy as np
    import pandas as pd

    data = tmp_path / "fields.parquet"
    pd.DataFrame(np.random.default_rng(42).normal(size=(30, 4)), columns=["a", "b", "c", "d"]).to_parquet(data)
    request = {"name": "POD fresh isolation", "recipe_snapshot": {
        "graph_id": "fresh-pod", "name": "POD", "nodes": [{
            "node_id": "pod", "component": "PODReducer", "kind": "reduction",
            "input_ports": ["snapshots"], "parameters": {"energy_threshold": 0.99},
        }], "output_node": "pod"}, "data_bindings": {"pod.snapshots": {
            "artifact_id": "same-fields", "uri": data.as_uri(), "format": "parquet", "kind": "dataset"}}}
    return request


def test_reduction_stage_card_remains_immutable_after_finalization(tmp_path):
    request = _pod_request(tmp_path)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("PODReducer"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        job = _submit(client, request)
        result = _wait(client, job)
        assert result["status"] == "succeeded", result.get("error")
        stage = client.get(f"/jobs/{job}/stages").json()[0]
        for name, path in stage["artifacts"].items():
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            assert digest == stage["artifact_integrity"][name]["sha256"], name


def test_fresh_reduction_does_not_reuse_another_orders_completed_stage(tmp_path):
    request = _pod_request(tmp_path)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("PODReducer"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        runs = []
        for policy in ("runtime_policy", "runtime_policy", "fresh", "fresh"):
            job = _submit(client, {**request, "initialization_policy": policy})
            result = _wait(client, job)
            assert result["status"] == "succeeded", result.get("error")
            card = client.get(f"/jobs/{job}/card").json()
            assert card["job_id"] == card["subject_id"] == job
            runs.append(client.get(f"/jobs/{job}/stages").json()[0])
        assert runs[1]["cache_validation"]["status"] == "hit", runs[1]["cache_validation"]
        assert runs[0]["execution_fingerprint"] == runs[1]["execution_fingerprint"]
        assert runs[2]["cache_hit_count"] == runs[3]["cache_hit_count"] == 0
        assert runs[2]["cache_validation"]["status"] == runs[3]["cache_validation"]["status"] == "miss"
        assert len({runs[i]["execution_fingerprint"] for i in (0, 2, 3)}) == 3


@pytest.mark.parametrize("key", ["pod", "dmd", "krylov", "balanced_truncation"])
def test_fresh_reduction_samples_keep_all_stage_artifact_digests(tmp_path, key):
    path = ROOT / "sample_data" / "minimal_reduction_rom" / f"production_order.{key}.local.json"
    request = json.loads(path.read_text(encoding="utf-8"))
    request["initialization_policy"] = "fresh"
    # The shipped .local.json was generated on Windows. Materialize only its
    # URI for this test host; keep the same bytes, checksum and recipe.
    data_path = path.parent / ("snapshots_minimal.parquet" if key in {"pod", "dmd"}
                               else "lti_system_minimal.npz")
    before = data_path.read_bytes()
    for artifact in request["data_bindings"].values():
        assert artifact["checksum"] == "sha256:" + hashlib.sha256(before).hexdigest()
        artifact["uri"] = data_path.as_uri()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        job = _submit(client, request)
        result = _wait(client, job)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["initialization_policy"] == "fresh"
        stage = client.get(f"/jobs/{job}/stages").json()[0]
        assert stage["execution_runtime"]["executor"] == "node_process"
        for name, value in stage["artifacts"].items():
            assert hashlib.sha256(Path(value).read_bytes()).hexdigest() == stage["artifact_integrity"][name]["sha256"]
        assert client.get(f"/jobs/{job}/card").json()["job_id"] == job
        assert client.get(f"/jobs/{job}/bundle").status_code == 200
    assert data_path.read_bytes() == before


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("algorithm", ["cnn", "anomaly"])
def test_fresh_orders_ignore_other_orders_but_retry_their_own_epoch(tmp_path, monkeypatch, device, algorithm):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "grid.npz"
    dataset = _dataset if algorithm == "cnn" else test_anomaly_api._dataset
    make_request = _request if algorithm == "cnn" else test_anomaly_api._request
    runner = _inline_runner if algorithm == "cnn" else test_anomaly_resume_api._inline_runner
    dataset(path)
    request = make_request(path)
    request["device"] = device
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
    jobs = tmp_path / "jobs"
    replace = os.replace

    def fail_second_epoch(source, destination, *args, **kwargs):
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            manifest = json.loads(Path(source).read_text(encoding="utf-8"))
            if manifest["completed_epoch"] == 2:
                raise OSError("injected storage outage")
        return replace(source, destination, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs, runner=runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail_second_epoch)
            old = _submit(client, request)
            assert _wait(client, old)["status"] == "failed"
            fresh_request = {**request, "initialization_policy": "fresh"}
            first = _submit(client, fresh_request)
            assert _wait(client, first)["status"] == "failed"
            assert _run_start(client, first)["resumed_from_epoch"] == 0
        source_files = {p: p.read_bytes() for p in (jobs / first / "checkpoints" / "in_progress").iterdir() if p.is_file()}
        second = _submit(client, fresh_request)
        result = _wait(client, second)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_epoch"] == 0
        assert result["summary"]["initialization_policy"] == "fresh"
        assert result["summary"]["initialization_scope"] == "production_order"
        card = client.get(f"/jobs/{second}/card").json()
        assert card["model_contract"]["initialization_policy"] == "fresh"
        retry = client.post(f"/jobs/{first}/retry", json={"idempotency_key": "own-fresh-retry"})
        assert retry.status_code == 202, retry.text
        target = retry.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_epoch"] == 1
        assert result["summary"]["resume_source_job_id"] == first
        identities = {job: client.get(f"/jobs/{job}/stages").json()[0]["execution_fingerprint"]
                      for job in (old, first, second, target)}
        assert len({identities[old], identities[first], identities[second]}) == 3
        assert identities[target] == identities[first]
        assert all(p.read_bytes() == data for p, data in source_files.items())
