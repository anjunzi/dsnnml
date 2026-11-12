"""Minimal CPU ND production, resume, transfer and frozen composition checks."""

import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import cnn_parameter_count, validate_cnn_definition
from dsnnml.domain.cnn_geometry import check_activation_budget, layout
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from scripts.generate_cnn_nd_samples import SHAPES, arrays, generate, parameters
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_resume import _context, _interrupted, _same_training


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU only"))


def context(root, data, dimension, **kwargs):
    result = _context(root, data, **kwargs)
    result.payload["parameters"] = parameters(dimension)
    return result


@pytest.mark.parametrize("dimension", [1, 3])
@pytest.mark.parametrize("pool", ["avg", "max"])
def test_real_training_onnx_dynamic_batch_and_parameter_count(tmp_path, dimension, pool):
    path = tmp_path / "data.npz"
    values = arrays(dimension)
    np.savez_compressed(path, **values)
    ctx = context(tmp_path / "run", path, dimension)
    raw = ctx.parameters["component_definition"]
    raw.pop("definition_sha256")
    raw["architecture"]["global_pool"] = pool
    ctx.payload["parameters"]["component_definition"] = validate_cnn_definition(raw, require_digest=False)
    result = execute_cnn_field(ctx)
    snapshot = torch.load(result.artifacts["checkpoint"], weights_only=True)
    model = build_cnn_model(snapshot["parameters"]).eval()
    model.load_state_dict(snapshot["state_dict"])
    assert sum(p.numel() for p in model.parameters()) == cnn_parameter_count(ctx.parameters["component_definition"], 2, 2)
    assert isinstance(model.conv[0], getattr(torch.nn, f"Conv{dimension}d"))
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    for count in (1, 3, 5):
        batch = values["test_grids"][:count]
        with torch.no_grad():
            normalized = (torch.from_numpy(batch) - snapshot["input_mean"].reshape(1, 2, *([1] * dimension))) / snapshot["input_scale"].reshape(1, 2, *([1] * dimension))
            expected = model(normalized) * snapshot["output_scale"] + snapshot["output_mean"]
        actual = session.run(None, {"grids": batch.reshape(count, -1)})[0]
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["extra"]["flatten_order"] == layout(dimension)
    assert card["extra"]["input_shape"] == [None, 2, *SHAPES[dimension]]


@pytest.mark.parametrize("dimension", [1, 3])
@pytest.mark.parametrize("batch", [False, True])
def test_epoch_and_batch_resume_exact(tmp_path, dimension, batch):
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **arrays(dimension))
    def make(name, source=""):
        ctx = context(tmp_path / name, path, dimension, source=source)
        ctx.payload["parameters"]["checkpoint_interval_batches"] = int(batch)
        return ctx
    baseline = execute_cnn_field(make("baseline"))
    _interrupted(make("interrupted"), point="cnn_batch_checkpoint_complete" if batch else "cnn_epoch_complete", occurrence=1)
    restored = execute_cnn_field(make("restored", "interrupted"))
    assert restored.outputs["summary"]["resume_status"] == "restored"
    _same_training(baseline, restored)


@pytest.mark.parametrize("dimension", [1, 3])
def test_http_train_candidate_assessment_retrain_and_temporal_workers(tmp_path, dimension):
    root = generate(tmp_path / "sample", dimension)
    order = json.loads((root / "production_order.json").read_text(encoding="utf-8"))
    new_path = tmp_path / "new.npz"
    values = arrays(dimension)
    values["train_targets"] += .1
    np.savez_compressed(new_path, **values)
    params = parameters(dimension)
    def ref(path):
        return ArtifactRef.from_local_file(path.stem, path, format="npz", kind="dataset", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": path.stem,
            "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        status = _wait(client, parent)
        assert status["status"] == "succeeded", status
        body = {"artifact": ref(new_path), "reason": "ND CPU微调", "epochs": 1, "batch_size": 2,
                "cnn_update_policy": {"mode": "head_only", "batch_norm_statistics": "freeze"},
                "assessment": {"retention_data": ref(root / "grid_supervised.npz"), "adaptation_data": ref(new_path)}}
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        child = client.post(f"/jobs/{parent}/candidates", json=body)
        assert child.status_code == 202, child.text
        status = _wait(client, child.json()["job_id"])
        assert status["status"] == "succeeded", status
        assert client.get(f"/jobs/{parent}/model").status_code == 200
        before = torch.load(jobs / parent / "cnn/cnn_field.pt", weights_only=True)
        after = torch.load(jobs / child.json()["job_id"] / "cnn/cnn_field.pt", weights_only=True)
        assert all(torch.equal(value, after["state_dict"][name]) for name, value in before["state_dict"].items() if name.startswith("conv."))
        target = copy.deepcopy(params["component_definition"])
        target.pop("definition_sha256")
        target["component_version"] = "2"
        target["architecture"]["head"]["hidden_dims"] = [7]
        target = validate_cnn_definition(target, require_digest=False)
        transfer = {**body, "cnn_transfer": {"target_definition": target, "initialization": "pytorch_default_seeded",
            "module_mapping": [{"source": f"blocks.{i}", "target": f"blocks.{i}"} for i in range(2)]}}
        converted = client.post(f"/jobs/{parent}/candidates", json=transfer)
        assert converted.status_code == 202, converted.text
        converted_status = _wait(client, converted.json()["job_id"])
        assert converted_status["status"] == "succeeded", converted_status
        retrain = client.post(f"/jobs/{parent}/retrain", json={"idempotency_key": "nd-fresh"})
        assert retrain.status_code == 202, retrain.text
        assert _wait(client, retrain.json()["job_id"])["status"] == "succeeded"
        search = copy.deepcopy(order)
        search["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, hpo={
            "search_space": {"component_definition": [params["component_definition"], target]},
            "max_trials": 2, "timeout_seconds": 120, "seed": 31})
        search_response = client.post("/production-orders", json=search)
        assert search_response.status_code == 202, search_response.text
        search_status = _wait(client, search_response.json()["job_id"])
        assert search_status["status"] == "succeeded", search_status
        temporal = json.loads((root / "temporal_validation.json").read_text(encoding="utf-8"))
        source = client.post(f"/jobs/{parent}/cnn-temporal-source/validate", json=temporal)
        assert source.status_code == 200 and source.json()["valid"], source.text
        from tests.service.test_cnn_temporal_graph import recipe
        graph = recipe(parent, source.json()["report"]["source"]["source_identity"], temporal["parameters"])
        graph["nodes"][1]["parameters"] = {"epochs": 2, "hidden_dims": [3], "batch_size": 2}
        valid = client.post(f"/jobs/{parent}/cnn-temporal-graph/validate", json={"artifact": temporal["artifact"], "recipe_snapshot": graph})
        assert valid.status_code == 200 and valid.json()["valid"], valid.text
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_temporal_execution import run_cnn_temporal_graph
    from tests.service.test_cnn_temporal_execution import inline
    from tests.service.test_cnn_temporal_training import Interrupt
    workspace = jobs / "nd-temporal"
    workspace.mkdir()
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_graph(workspace, graph, temporal["artifact"], backend=inline(), cancellation_token=Interrupt())
    retry = jobs / "nd-temporal-retry"
    retry.mkdir()
    outcome = run_cnn_temporal_graph(retry, graph, temporal["artifact"], resume_source_run_id=workspace.name)
    assert outcome.execution_order == ("cnn", "lstm")
    assert outcome.output_result.outputs["summary"]["sample_count"] == 3
    assert run_cnn_temporal_graph(retry, graph, temporal["artifact"], resume_source_run_id=workspace.name).output_result.outputs["summary"]["delivery_reused"]


@pytest.mark.parametrize("dimension", [1, 3])
def test_invalid_dimensions_kernels_and_budget_rejected(dimension):
    params = parameters(dimension)
    for bad in (0, 4, True, "1"):
        raw = copy.deepcopy(params["component_definition"])
        raw.pop("definition_sha256")
        raw["architecture"]["spatial_dimension"] = bad
        with pytest.raises(ValueError):
            validate_cnn_definition(raw, require_digest=False)
    raw = copy.deepcopy(params["component_definition"])
    raw.pop("definition_sha256")
    raw["architecture"]["blocks"][0]["kernel_size"] = [3] * (dimension + 1)
    with pytest.raises(ValueError):
        validate_cnn_definition(raw, require_digest=False)
    with pytest.raises(ValueError, match="64 MiB"):
        check_activation_budget(params, (10000000,) * dimension)


@pytest.mark.parametrize("dimension", [1, 3])
@pytest.mark.parametrize("fault", ["rank", "extent", "split", "nonfinite", "bool_axis", "extra_axis", "missing_axis"])
def test_bad_data_and_axis_binding_fail_closed(tmp_path, dimension, fault):
    from dsnnml.domain.cnn_geometry import AXIS_FIELDS
    from dsnnml.training.cnn_data import load_cnn_dataset
    values, params = arrays(dimension), parameters(dimension)
    axis = AXIS_FIELDS[dimension][0]
    if fault == "rank":
        values["train_grids"] = values["train_grids"][..., None]
    elif fault == "extent":
        params[axis] += 1
    elif fault == "split":
        values["test_grids"] = values["test_grids"][..., :-1]
    elif fault == "nonfinite":
        values["test_grids"].flat[0] = np.nan
    elif fault == "bool_axis":
        params[axis] = True
    elif fault == "extra_axis":
        params["grid_depth" if dimension == 1 else "grid_length"] = 3
    else:
        params.pop(axis)
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, **values)
    with pytest.raises(ValueError):
        load_cnn_dataset(path, params)


def test_cross_dimension_transfer_and_hpo_are_rejected():
    from dsnnml.domain.cnn_search import plan_cnn_search
    from dsnnml.domain.cnn_transfer import validate_cnn_transfer
    source, target = parameters(1), parameters(3)
    target["incremental"] = {"update_policy": {"mode": "all", "batch_norm_statistics": "update_selected"}}
    spec = {"contract": "cnn-module-transfer-v1", "initialization": "pytorch_default_seeded",
            "module_mapping": [{"source": "head", "target": "head"}]}
    with pytest.raises(ValueError, match="cross spatial"):
        validate_cnn_transfer(spec, target, source)
    source["hpo"] = {"search_space": {"component_definition": [target["component_definition"]]},
                     "max_trials": 1, "timeout_seconds": 10, "seed": 0}
    with pytest.raises(ValueError):
        plan_cnn_search(source)


@pytest.mark.parametrize("dimension", [1, 3])
def test_repo_samples_and_public_contracts_are_consistent(tmp_path, dimension):
    from dsnnml.domain.cnn_geometry import ALL_AXES
    from dsnnml.service.cnn_temporal_validation import load_cnn_temporal_data
    from dsnnml.training.cnn_data import load_cnn_dataset
    root = Path(__file__).resolve().parents[2] / "examples" / "cnn_nd" / f"conv{dimension}d"
    order = json.loads((root / "production_order.json").read_text(encoding="utf-8"))
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    binding = order["data_bindings"]["cnn.training_data"]
    ref = ArtifactRef.from_value({**binding, "uri": (root / "grid_supervised.npz").as_uri()})
    # Test-only relocation keeps CI portable; actual bytes must match the saved checksum.
    assert ref.local_path() == root / "grid_supervised.npz"
    assert load_cnn_dataset(ref.local_path(), params).spatial_shape == SHAPES[dimension]
    temporal = json.loads((root / "temporal_validation.json").read_text(encoding="utf-8"))
    temporal["artifact"]["uri"] = (root / "grid_sequence.npz").as_uri()
    _, data = load_cnn_temporal_data(**temporal)
    assert data.report()["window_counts"] == {"train": 6, "validation": 3, "test": 3}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        component = next(c for c in client.get("/capabilities/components").json()["components"] if c["component"] == "CNNFieldEncoder")
        schema = component["parameter_schema"]
        assert schema["allOf"]
        assert all(schema["properties"][name]["description_zh"] for name in ALL_AXES)
        report = client.post("/model-graphs/validate", json={"graph": order["recipe_snapshot"]}).json()
        assert report["production_ready"], report
        structure = {k: v for k, v in params.items() if k in ALL_AXES | {"input_variables", "output_variables", "component_definition"}}
        report = client.post("/component-features/cnn/validate", json={"parameters": structure}).json()
        assert report["valid"] and report["feature_contract"]["input_layout"] == layout(dimension), report
        assert client.get("/jobs").json()["jobs"] == []


def test_3d_asymmetric_kernel_and_budget_before_construction(tmp_path, monkeypatch):
    params = parameters(3)
    raw = params["component_definition"]
    raw.pop("definition_sha256")
    raw["architecture"]["blocks"][0]["kernel_size"] = [3, 1, 5]
    params["component_definition"] = validate_cnn_definition(raw, require_digest=False)
    model = build_cnn_model(params)
    assert model.conv[0].weight.shape == (4, 2, 3, 1, 5)
    assert model(torch.zeros(2, 2, 2, 3, 4)).shape == (2, 2)
    assert sum(p.numel() for p in model.parameters()) == cnn_parameter_count(params["component_definition"], 2, 2)
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **arrays(3))
    ctx = context(tmp_path / "run", path, 3)
    ctx.payload["parameters"]["batch_size"] = 10000000
    monkeypatch.setattr("dsnnml.models.cnn_designed.build_cnn_model", lambda *a, **k: pytest.fail("allocated before budget guard"))
    with pytest.raises(ValueError, match="64 MiB"):
        execute_cnn_field(ctx)
