"""Authorized synthetic CPU acceptance for standalone derived algorithms."""
import copy
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import onnx  # Load before pandas: this Windows environment has a reproducible DLL ordering conflict.
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import CONTRACTS, validate_algorithm_definition
from dsnnml.service.app import create_app
from tests.domain.test_algorithm_definition import draft
from tests.service.test_rbf_execution import _dataset
from tests.service.test_service_e2e import _wait_terminal

RECIPES = dict(zip(CONTRACTS, ("reduction_pod", "reduction_dmd", "reduction_krylov", "reduction_balanced_truncation", "reconstruction_rbf")))
ROOT = Path(__file__).resolve().parents[2]


def request(root, component):
    graph = yaml.safe_load((ROOT / "configs/recipes" / (RECIPES[component] + ".yaml")).read_text("utf-8"))
    node = graph["nodes"][0]
    parameters = node["parameters"]
    if component in ("PODReducer", "DMDReducer"):
        path = root / "snapshots.parquet"
        t = np.arange(16, dtype=np.float32)
        pd.DataFrame({"time": t, "x": np.cos(t / 3), "y": np.sin(t / 3)}).to_parquet(path, index=False)
        parameters.update(columns=["x", "y"], time_column="time")
        port, fmt = "snapshots", "parquet"
    elif component == "RBFLifter":
        path = root / "rbf.npz"
        _dataset(path)
        port, fmt = "interpolation_data", "npz"
    else:
        path = root / "lti.npz"
        np.savez(path, A=-np.diag([1., 2., 3., 4.]), B=np.ones((4, 1)), C=np.ones((1, 4)), D=np.zeros((1, 1)))
        parameters["frequency_points"] = 16
        port, fmt = "lti_system", "npz"
    raw = draft(component)
    if component in ("PODReducer", "DMDReducer"):
        raw["configuration"]["n_modes"] = 2
    if component == "RBFLifter":
        raw["configuration"]["c"] = 1.
    definition = validate_algorithm_definition(raw, require_digest=False)
    for key in definition["configuration"]:
        parameters.pop(key, None)
    parameters["component_definition"] = definition
    return {"name": component, "device": "cpu", "initialization_policy": "fresh", "recipe_snapshot": graph,
            "requested_delivery_format": "onnx" if component == "RBFLifter" else "bundle",
            "data_bindings": {node["node_id"] + "." + port: {"artifact_id": "tiny", "uri": path.as_uri(), "kind": "dataset", "format": fmt}}}


def submit(client, body):
    response = client.post("/production-orders", json=body)
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    result = _wait_terminal(client, job)
    assert result["status"] == "succeeded", result.get("error")
    return job, client.get(f"/jobs/{job}/card").json()


@pytest.mark.parametrize("component", CONTRACTS)
def test_custom_cpu_fit_identity_equivalence_and_retrain(tmp_path, component):
    body = request(tmp_path, component)
    definition = body["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
    preset = copy.deepcopy(body)
    params = preset["recipe_snapshot"]["nodes"][0]["parameters"]
    params.pop("component_definition")
    params.update({k: v for k, v in definition["configuration"].items() if k != "contract"})
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        _, old = submit(client, preset)
        job, card = submit(client, body)
        assert card["extra"]["component_definition"] == definition
        assert card["evaluation"] == old["evaluation"]
        if component == "RBFLifter":
            assert card["evaluation"]["summary"]["loocv_error"] is None
            assert card["extra"]["fit_report"]["loocv_error"] is None
        if component != "RBFLifter":
            with zipfile.ZipFile(io.BytesIO(client.get(f"/jobs/{job}/bundle").content)) as archive:
                report = json.loads(archive.read("report.json"))
                assert report["parameters"]["component_definition"] == definition
        else:
            onnx.checker.check_model(onnx.load_from_string(client.get(f"/jobs/{job}/model").content))
        payload = torch.load(card["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
        assert payload["parameters"]["component_definition"] == definition
        response = client.post(f"/jobs/{job}/retrain", json={})
        assert response.status_code == 202, response.text
        result = _wait_terminal(client, response.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")
        assert client.get(f"/jobs/{result['job_id']}/card").json()["extra"]["component_definition"] == definition


@pytest.mark.parametrize("component", CONTRACTS)
def test_retry_failed_fitting_stage(tmp_path, monkeypatch, component):
    import dsnnml.service.rbf_execution as rbf
    import dsnnml.service.reduction_execution as reduction
    import dsnnml.service.rom_execution as rom
    from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry

    module = rbf if component == "RBFLifter" else reduction if component in ("PODReducer", "DMDReducer") else rom
    original = module._write_json

    def fail(*args, **kwargs):
        raise OSError("injected derived delivery failure")

    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry(component))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        monkeypatch.setattr(module, "_write_json", fail)
        response = client.post("/production-orders", json=request(tmp_path, component))
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "failed"
        monkeypatch.setattr(module, "_write_json", original)
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        result = _wait_terminal(client, response.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")


@pytest.mark.parametrize("mutation", ["conflict", "digest", "type", "gpu", "hpo"])
def test_invalid_definition_rejected_before_job(tmp_path, mutation):
    body = request(tmp_path, "PODReducer")
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if mutation == "conflict":
        params["n_modes"] = 2
    elif mutation == "digest":
        params["component_definition"]["definition_sha256"] = "0" * 64
    elif mutation == "type":
        params["component_definition"] = validate_algorithm_definition(draft("RBFLifter"), require_digest=False)
    elif mutation == "gpu":
        body["device"] = "cuda"
    else:
        params["hpo"] = {}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("component", CONTRACTS)
def test_dataset_validation_resolves_fixed_configuration(tmp_path, component):
    from dsnnml.service.dataset_validation import validate_dataset_artifact

    body = request(tmp_path, component)
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    contract = "field-snapshots-v1" if component in ("PODReducer", "DMDReducer") else (
        "rbf-interpolation-v1" if component == "RBFLifter" else "continuous-lti-v1")
    report = validate_dataset_artifact(contract, next(iter(body["data_bindings"].values())), params).to_dict()
    assert report["valid"], report


def test_same_configuration_new_version_changes_execution_identity(tmp_path):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    body = request(tmp_path, "PODReducer")
    identities = []
    for version in ("1", "2"):
        params = body["recipe_snapshot"]["nodes"][0]["parameters"]
        definition = copy.deepcopy(params["component_definition"])
        definition.pop("definition_sha256")
        definition["component_version"] = version
        params["component_definition"] = validate_algorithm_definition(definition, require_digest=False)
        graph = ModelGraph.from_dict(body["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        identities.append(execution_config_digest(profile, {"initialization_policy": "runtime_policy"}))
    assert identities[0] != identities[1]
