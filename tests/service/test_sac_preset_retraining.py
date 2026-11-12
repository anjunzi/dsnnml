"""Preset SAC fresh/retrain: at most two CPU episodes of four steps per fit."""

import copy
import hashlib
import json

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.sac_execution import execute_sac
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service import test_sac_retraining as custom_contract
from tests.service.test_sac_retraining import (
    test_direct_fresh_order_with_real_node_spawn,  # noqa: F401
)
from tests.service.test_sac_simulation import environment, request, wait


def preset(artifact):
    body = request(artifact)
    body["device"] = "cpu"
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(episodes=2, horizon=4, batch_size=2, hidden=4)
    return body


@pytest.fixture(autouse=True)
def preset_spawn_request(monkeypatch):
    monkeypatch.setattr(custom_contract, "custom_request", preset)


@pytest.mark.parametrize("failure", [False, True])
def test_fresh_configuration_is_not_source_state(tmp_path, monkeypatch, failure):
    from dsnnml.training import sac_offline

    starts = []
    original_fit, original_save = sac_offline.fit_sac, RunCheckpointStore.save

    def fit(*args, **kwargs):
        starts.append((kwargs["training_id"], kwargs["resume"] is not None))
        return original_fit(*args, **kwargs)

    def save(store, payload, **kwargs):
        result = original_save(store, payload, **kwargs)
        if failure and len(starts) <= 2:
            raise RuntimeError("test failure after first durable episode")
        return result

    monkeypatch.setattr(sac_offline, "fit_sac", fit)
    monkeypatch.setattr(RunCheckpointStore, "save", save)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        body = preset(environment(tmp_path / "environment.npz"))
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        source_done = wait(client, source)
        assert source_done["status"] == ("failed" if failure else "succeeded"), source_done
        original = copy.deepcopy(app.state.manager.require_order_snapshot(source))
        response = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "preset-fresh"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        fresh_order = response.json()["order_id"]
        done = wait(client, fresh)
        assert done["status"] == ("failed" if failure else "succeeded"), done
        assert starts[:2] == [(original["order_id"], False), (fresh_order, False)]
        assert fresh_order != original["order_id"]
        target = fresh
        if failure:
            response = client.post(f"/jobs/{fresh}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            done = wait(client, target)
            assert done["status"] == "succeeded", done
            assert starts[-1] == (fresh_order, True)
            assert done["summary"]["resumed_from_episode"] == 1
        else:
            assert done["summary"]["history"] == source_done["summary"]["history"]
        assert done["summary"]["initialization_policy"] == "fresh"
        assert done["summary"]["updates"] == 7
        card = client.get(f"/jobs/{target}/card").json()
        assert "component_definition" not in card
        assert card["model_contract"]["initialization_policy"] == "fresh"
        root = tmp_path / "jobs" / target
        selected = torch.load(root / "sac/selected_weights.pt", weights_only=True)
        policy = torch.load(root / "sac/policy.pt", weights_only=True)
        assert policy["schema"] == "sac-policy-v1"
        assert selected["selected_episode"] == done["summary"]["best_episode"]
        assert selected["context"]["training_id"] == fresh_order
        assert selected["context"]["parameters"]["hidden"] == 4
        assert "component_definition" not in selected["context"]["parameters"]
        assert set(selected["networks"]) == {"actor", "q1", "q2", "q1_t", "q2_t"}
        assert all(torch.equal(value, policy["state_dict"]["actor." + key])
                   for key, value in selected["networks"]["actor"].items())
        stages = [json.loads(path.read_text(encoding="utf-8")) for path in (root / "stages").glob("*.json")]
        stage = next(item for item in stages if "selected_weights" in item["artifacts"])
        assert stage["artifact_integrity"]["selected_weights"]["sha256"] == hashlib.sha256(
            (root / "sac/selected_weights.pt").read_bytes()).hexdigest()
        assert client.get(f"/jobs/{target}/model").status_code == 200
        count = len(starts)
        replay = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "preset-fresh"})
        assert replay.json()["order_id"] == fresh_order and replay.json()["job_id"] == target
        assert len(starts) == count
        assert app.state.manager.require_order_snapshot(source) == original


@pytest.mark.parametrize("device", ["gpu", "cuda:0", "auto"])
def test_preset_fresh_rejects_nonexplicit_cpu_before_queue(tmp_path, monkeypatch, device):
    body = preset(environment(tmp_path / "environment.npz"))
    body.update(initialization_policy="fresh", device=device)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: pytest.fail("must not execute"))
    monkeypatch.setattr(app.state.manager._pool, "submit", lambda *a, **kw: pytest.fail("must not queue"))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.manager._orders.list() == []


def test_runtime_policy_device_contract_is_unchanged(tmp_path):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import validate_initialization_device
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    body = preset(environment(tmp_path / "environment.npz"))
    graph = ModelGraph.from_dict(body["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    # Pure validation: does not discover GPUs or execute a model.
    validate_initialization_device(profile, {"initialization_policy": "runtime_policy"}, "cuda:0")
    with pytest.raises(ValueError, match="显式CPU"):
        validate_initialization_device(profile, {"initialization_policy": "fresh"}, "cuda:0")


def test_preset_fresh_fmu_delivery_retry(tmp_path, monkeypatch):
    from dsnnml.fmu.packaging import available

    if not available():
        pytest.skip("existing optional FMU tooling is unavailable")
    body = preset(environment(tmp_path / "environment.npz"))
    body.update(initialization_policy="fresh", requested_delivery_format="fmu")
    app = create_app(jobs_dir=tmp_path / "jobs")
    original = app.state.manager._apply_acceptance
    reports = []

    def fail_first(**kwargs):
        reports.append(copy.deepcopy(kwargs["summary"]))
        if len(reports) == 1:
            raise RuntimeError("test failure after FMU delivery")
        return original(**kwargs)

    monkeypatch.setattr(app.state.manager, "_apply_acceptance", fail_first)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert wait(client, source)["status"] == "failed"
        assert client.get(f"/jobs/{source}/fmu").status_code == 409
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        done = wait(client, retry)
        assert done["status"] == "succeeded", done
        assert done["summary"]["resumed_from_episode"] == 2
        assert reports[0]["history"] == reports[1]["history"]
        assert reports[0]["updates"] == reports[1]["updates"] == 7
        assert client.get(f"/jobs/{retry}/fmu").status_code == 200
