"""Custom SAC fresh orders: tiny CPU only, two episodes of four steps per fit."""

import copy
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
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_simulation import environment, wait


@pytest.mark.parametrize("fail", [False, True])
def test_fresh_copies_configuration_not_source_state_and_owns_retry(tmp_path, monkeypatch, fail):
    from dsnnml.training import sac_offline

    fits, generations = [], []
    original_fit, original_save = sac_offline.fit_sac, RunCheckpointStore.save

    def fit(*args, **kwargs):
        fits.append((kwargs["training_id"], kwargs["resume"] is not None))
        return original_fit(*args, **kwargs)

    def save(store, payload, **kwargs):
        path = original_save(store, payload, **kwargs)
        generations.append((store.run_id, payload["sac_state"]["completed_episode"]))
        if fail and len(fits) <= 2:
            raise RuntimeError("injected first episode failure in source and new fresh order")
        return path

    monkeypatch.setattr(sac_offline, "fit_sac", fit)
    monkeypatch.setattr(RunCheckpointStore, "save", save)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        body = custom_request(environment(tmp_path / "environment.npz"))
        graph_result = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]}).json()
        modes = {mode["operation"]: mode for mode in graph_result["training_capabilities"]["modes"]}
        assert modes["retrain"]["status"] == "conditional"
        assert modes["new_training"]["initialization_policies"] == ["runtime_policy", "fresh"]
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        source_done = wait(client, source)
        assert source_done["status"] == ("failed" if fail else "succeeded"), source_done
        manager = app.state.manager
        original = copy.deepcopy(manager.require_order_snapshot(source))
        checkpoint_root = manager._job_dir(source) / "checkpoints/in_progress"
        source_bytes = {p.name: p.read_bytes() for p in checkpoint_root.glob("*") if p.is_file()} if fail else {}
        response = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "sac-fresh"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        fresh_order = manager.require_order_snapshot(fresh)
        assert fresh_order["order_id"] != original["order_id"] and fresh != source
        assert fresh_order["initialization_policy"] == "fresh"
        for key in ("recipe_snapshot", "data_bindings"):
            assert fresh_order[key] == original[key]
        assert fresh_order["configuration_source"]["job_id"] == source
        assert fresh_order["configuration_source"]["kind"] == "configuration_only"
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.initialization import execution_config_digest
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

        graph = ModelGraph.from_dict(fresh_order["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        assert execution_config_digest(profile, fresh_order) != execution_config_digest(profile, original)
        assert execution_config_digest(profile, fresh_order) != execution_config_digest(
            profile, {**fresh_order, "order_id": "another-fresh-order"})
        done = wait(client, fresh)
        assert done["status"] == ("failed" if fail else "succeeded"), done
        assert done["source_job_id"] == "" and done["root_job_id"] == fresh
        assert fits[:2] == [(original["order_id"], False), (fresh_order["order_id"], False)]
        replay = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "sac-fresh"})
        assert replay.status_code == 202 and replay.json()["job_id"] == fresh
        assert replay.json()["idempotent_replay"]
        conflict = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "sac-fresh", "name": "changed"})
        assert conflict.status_code == 409
        target = fresh
        if fail:
            assert generations[:2] == [(source, 1), (fresh, 1)]
            response = client.post(f"/jobs/{fresh}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            done = wait(client, target)
            assert done["status"] == "succeeded", done
            assert fits[2] == (fresh_order["order_id"], True)
            assert done["summary"]["resumed_from_episode"] == 1
            assert done["summary"]["resume_source_job_id"] == fresh
            assert source_bytes == {p.name: p.read_bytes() for p in checkpoint_root.glob("*") if p.is_file()}
        else:
            assert done["summary"]["resumed_from_episode"] == 0
            assert done["summary"]["resume_source_job_id"] == ""
            # Same seed is intentionally copied, not randomized to manufacture inequality.
            assert done["summary"]["history"] == source_done["summary"]["history"]
        assert done["summary"]["initialization_policy"] == "fresh"
        assert done["summary"]["updates"] == 7
        assert client.get(f"/jobs/{target}/model").status_code == 200
        card = client.get(f"/jobs/{target}/card").json()
        assert card["component_definition"] == body["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
        assert card["model_contract"]["initialization_policy"] == "fresh"
        selected = torch.load(manager._job_dir(target) / "sac/selected_weights.pt", weights_only=True)
        policy = torch.load(manager._job_dir(target) / "sac/policy.pt", weights_only=True)
        assert selected["context"]["training_id"] == fresh_order["order_id"]
        assert selected["selected_episode"] == done["summary"]["best_episode"]
        assert all(torch.equal(value, policy["state_dict"]["actor." + key])
                   for key, value in selected["networks"]["actor"].items())
        stages = [json.loads(path.read_text(encoding="utf-8"))
                  for path in (manager._job_dir(target) / "stages").glob("*.json")]
        assert any("selected_weights" in stage["artifacts"] for stage in stages)
        before_jobs = client.get("/jobs").json()
        invalid = copy.deepcopy(body["recipe_snapshot"])
        invalid["nodes"][0]["parameters"]["episodes"] = 257
        response = client.post(f"/jobs/{source}/retrain", json={"recipe_snapshot": invalid})
        assert response.status_code == 422
        assert client.get("/jobs").json() == before_jobs
        assert manager.require_order_snapshot(source) == original


@pytest.mark.parametrize("fault", ["preset", "gpu", "auto", "fmu", "hidden", "digest", "incremental", "budget"])
def test_fresh_revalidates_configuration_without_dispatch(tmp_path, monkeypatch, fault):
    body = custom_request(environment(tmp_path / "environment.npz"))
    body["initialization_policy"] = "fresh"
    raw = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if fault == "preset":
        raw.pop("component_definition")
        raw["hidden"] = 4
        body["device"] = "gpu"  # Preset fresh is CPU-only, no longer unsupported.
    elif fault in {"gpu", "auto"}:
        body["device"] = fault
    elif fault == "fmu":
        body["requested_delivery_format"] = "fmu"
    elif fault == "hidden":
        raw["hidden"] = 4
    elif fault == "digest":
        raw["component_definition"]["definition_sha256"] = "0" * 64
    elif fault == "incremental":
        raw["incremental"] = {"parent_job_id": "not-a-parent"}
    else:
        raw["episodes"] = 257

    def forbidden(*args, **kwargs):
        pytest.fail("invalid fresh SAC must not dispatch")

    app = create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)
    monkeypatch.setattr(app.state.manager._pool, "submit", forbidden)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.manager._orders.list() == []


def test_direct_fresh_order_with_real_node_spawn(tmp_path):
    body = custom_request(environment(tmp_path / "environment.npz"))
    from dsnnml.domain.sac_semantics import validate_control_semantics
    from tests.domain.test_sac_semantics import declaration

    semantics = declaration()
    semantics["state_variables"] = semantics["state_variables"][:1]
    body["data_bindings"]["agent.environment"]["metadata"]["control_semantics"] = semantics
    expected_semantics = validate_control_semantics(semantics, 1, 1)
    body["initialization_policy"] = "fresh"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        done = wait(client, job)
        assert done["status"] == "succeeded", done
        assert done["summary"]["initialization_policy"] == "fresh"
        assert done["summary"]["resumed_from_episode"] == 0
        assert done["summary"]["resume_source_job_id"] == ""
        assert "configuration_source" not in done["summary"]
        assert done["summary"]["control_semantics"] == expected_semantics
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["control_semantics"] == expected_semantics
        assert client.get(f"/jobs/{job}/model").status_code == 200
