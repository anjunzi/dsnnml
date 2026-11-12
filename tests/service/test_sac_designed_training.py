"""Authorized minimal CPU SAC acceptance; at most eight transitions per fit."""

import json

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.models.drl.sac import SACAgent, SACConfig
from dsnnml.service.app import create_app
from dsnnml.training.sac_offline import DeterministicSACPolicy, fit_sac, load_control_environment
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment, request, wait


def parameters():
    return dict(episodes=2, horizon=4, batch_size=2, seed=42)


def test_nonuniform_training_identity_and_test_split(tmp_path):
    data = load_control_environment(environment(tmp_path / "environment.npz").local_path())
    pinned = definition([4, 3], [5])
    raw = dict(parameters(), component_definition=pinned)
    first, before = fit_sac(data, raw)
    data["test_initial_states"] *= .5
    second, after = fit_sac(data, raw)
    assert before["updates"] == after["updates"] == 7
    assert before["history"] == after["history"] and before["test"] != after["test"]
    assert before["component_definition"] == before["parameters"]["component_definition"] == pinned
    assert "hidden" not in before["parameters"]
    assert not before["resume_supported"] and not before["production_approved"]
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name])
    output = first(torch.zeros(3, 1))
    assert output.shape == (3, 1) and torch.isfinite(output).all() and output.abs().max() <= 1


def test_equal_width_custom_preserves_preset_training(tmp_path):
    data = load_control_environment(environment(tmp_path / "environment.npz").local_path())
    preset, original = fit_sac(data, dict(parameters(), hidden=4))
    custom, designed = fit_sac(data, dict(parameters(), component_definition=definition([4, 4], [4, 4])))
    for key in ("history", "best_episode", "updates", "test"):
        assert original[key] == designed[key]
    assert all(torch.equal(tensor, custom.state_dict()[name]) for name, tensor in preset.state_dict().items())


def test_custom_cancellation_before_update(tmp_path):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    data = load_control_environment(environment(tmp_path / "environment.npz").local_path())
    token = CancellationToken()

    def check(point):
        if point == "sac_train_step":
            token.request("minimal acceptance stop")
        token.raise_if_requested(point)

    with pytest.raises(CancellationRequested):
        fit_sac(data, dict(parameters(), component_definition=definition([4], [5])), check=check)


def custom_request(artifact):
    body = request(artifact)
    body["device"] = "cpu"
    body["requested_delivery_format"] = "onnx"
    body["recipe_snapshot"]["nodes"][0]["parameters"] = dict(
        parameters(), component_definition=definition([4, 3], [5]))
    return body


def test_public_custom_cpu_chain_preserves_identity(tmp_path):
    artifact = environment(tmp_path / "environment.npz")
    body = custom_request(artifact)
    pinned = body["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        validated = client.post("/component-definitions/validate", json={"definition": pinned})
        assert validated.status_code == 200 and validated.json()["definition"] == pinned
        preflight = client.post("/datasets/validate", json={"contract_id": "offline-control-v1", "artifact": artifact.to_dict()})
        assert preflight.status_code == 200 and preflight.json()["valid"], preflight.text
        graph = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]})
        assert graph.json()["production_ready"], graph.text
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        created = response.json()
        assert created["delivery_capability"]["downloadable_formats"] == ["onnx"]
        job = created["job_id"]
        done = wait(client, job)
        assert done["status"] == "succeeded", done
        assert done["summary"]["updates"] == 7
        assert done["summary"]["component_definition"] == pinned
        assert done["summary"]["resume_supported"] and not done["summary"]["production_approved"]
        assert done["summary"]["resumed_from_episode"] == 0
        order = app.state.manager._orders.get_run_with_order(job)["order"]
        assert order["recipe_snapshot"] == ModelGraph.from_dict(body["recipe_snapshot"]).to_dict()
        card = client.get(f"/jobs/{job}/card").json()
        assert card["component_definition"] == card["training"]["component_definition"] == pinned
        root = app.state.manager._job_dir(job)
        report = json.loads((root / "sac/report.json").read_text(encoding="utf-8"))
        assert report["component_definition"] == pinned
        snapshot = torch.load(root / "sac/policy.pt", map_location="cpu", weights_only=True)
        assert snapshot["schema"] == "sac-designed-policy-v1"
        assert snapshot["component_definition"] == pinned
        assert snapshot["state_dim"] == snapshot["action_dim"] == 1
        # This is local verification of our own policy artifact, not a public resume loader.
        agent = SACAgent(SACConfig(1, 1, hidden=None, component_definition=pinned))
        policy = DeterministicSACPolicy(agent.actor).eval()
        policy.load_state_dict(snapshot["state_dict"])
        model = client.get(f"/jobs/{job}/model")
        assert model.status_code == 200
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        for batch in (1, 3):
            values = np.linspace(-.7, .7, batch, dtype=np.float32).reshape(batch, 1)
            actual = session.run(None, {"state": values})[0]
            with torch.no_grad():
                expected = policy(torch.from_numpy(values)).numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
            assert np.isfinite(actual).all() and np.abs(actual).max() <= 1
        assert client.get(f"/jobs/{job}/fmu").status_code == 404


@pytest.mark.parametrize("fault", ["hidden", "missing_digest", "bad_digest", "hpo", "incremental",
                                  "gpu", "cuda:0", "auto", "fmu"])
def test_public_rejections_never_probe_or_enqueue(tmp_path, monkeypatch, fault):
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*a, **k):
        pytest.fail("rejected custom SAC must not discover hardware or dispatch")

    body = custom_request(environment(tmp_path / "environment.npz"))
    raw = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if fault == "hidden":
        raw["hidden"] = 32
    elif fault in {"missing_digest", "bad_digest"}:
        raw["component_definition"].pop("definition_sha256")
        if fault == "bad_digest":
            raw["component_definition"]["definition_sha256"] = "0" * 64
    elif fault in {"hpo", "incremental"}:
        raw[fault] = {}
    elif fault in {"gpu", "cuda:0", "auto"}:
        body["device"] = fault
    elif fault == "fmu":
        body["requested_delivery_format"] = "fmu"
    monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)
    monkeypatch.setattr(app.state.manager._pool, "submit", forbidden)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.manager._orders.list() == []
