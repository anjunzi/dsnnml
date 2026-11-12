"""Actual file preflight, shared Shape kernels, no dispatch or training."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_production_order_preflight import _request, _write_dataset


def checked(client, body):
    response = client.post("/production-orders/validate", json=body)
    assert response.status_code == 200, response.text
    assert client.get("/production-orders").json()["orders"] == []
    assert client.get("/jobs").json()["jobs"] == []
    return response.json()


def test_cnn_reuses_single_data_inspection_and_design_kernel(tmp_path, monkeypatch):
    from dsnnml.models.cnn_field import CNNFieldEncoder
    from dsnnml.service import dataset_validation

    path = tmp_path / "grid.npz"
    _write_dataset(path)
    body = _request(path)
    before = path.read_bytes()
    calls = []
    validate = dataset_validation.validate_dataset_artifact

    def record(*args, **kwargs):
        calls.append(args[0])
        return validate(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Shape preflight must not construct a CNN")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        monkeypatch.setattr(dataset_validation, "validate_dataset_artifact", record)
        monkeypatch.setattr(CNNFieldEncoder, "__init__", forbidden)
        report = checked(client, body)
        assert report["valid"] and report["submission_ready"]
        shape = report["shape_validation"]
        assert shape["status"] == "passed" and shape["scope"] == "model"
        assert not shape["dispatch_authorized"] and not shape["side_effects"]
        assert shape["task_dimensions"] == {"spatial_shape": [4, 5]}
        assert shape["report"]["output_shapes"] == {"predictions": ["B", 2]}
        assert calls == ["grid-supervised-v1"]
        params = body["recipe_snapshot"]["nodes"][0]["parameters"]
        direct = client.post("/model-architectures/infer-shapes", json=dict(component="CNNFieldEncoder",
            parameters={k: v for k, v in params.items() if k not in shape["ignored_parameters"]["cnn"]},
            task_dimensions=shape["task_dimensions"]))
        assert direct.status_code == 200, direct.text
        for key, value in shape["report"].items():
            assert direct.json()[key] == value, key
        assert shape["dataset_evidence"][0]["artifact_checksum"] == report["dataset_validations"][0]["artifact_checksum"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("joint", [False, True])
def test_temporal_data_parameters_are_taken_from_actual_recipe_location(tmp_path, joint):
    from tests.service.test_joint_temporal import request as joint_request
    from tests.service.test_temporal_field_api import recipe
    from tests.service.test_temporal_field_execution import source

    ref = source(tmp_path)
    body = joint_request(ref) if joint else dict(name="temporal preflight", recipe_snapshot=recipe(),
        data_bindings={"pod.snapshots": ref.to_dict()}, device="cpu", requested_delivery_format="onnx")
    artifact = next(iter(body["data_bindings"].values()))
    artifact.setdefault("metadata", {}).update(contract_id="same-grid-temporal-v1", dataset_version="v1")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body)
        assert report["valid"] and report["submission_ready"], report
        assert report["dataset_validations"][0]["observed"]["snapshots_shape"] == [40, 3, 1]
        shape = report["shape_validation"]
        assert shape["status"] == "passed", shape
        assert shape["report"]["output_shapes"] == {"next_field": ["B", 3]}
        assert shape["report"]["window_counts"] == {"train": 25, "validation": 3, "test": 3}


@pytest.mark.parametrize("rows", [3, 4, 16])
def test_dmd_minimum_and_fit_partition_follow_actual_executor(tmp_path, rows):
    import pandas as pd

    from tests.service.test_algorithm_designed_chain import request

    body = request(tmp_path, "DMDReducer")
    path = tmp_path / "snapshots.parquet"
    t = np.arange(rows, dtype=np.float32)
    pd.DataFrame({"time": t, "x": np.cos(t / 3), "y": np.sin(t / 3)}).to_parquet(path, index=False)
    artifact = next(iter(body["data_bindings"].values()))
    artifact["metadata"] = dict(contract_id="field-snapshots-v1", dataset_version="v1")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body)
    assert report["valid"] is (rows >= 4), report
    assert report["submission_ready"] is (rows >= 4)
    shape = report["shape_validation"]
    if rows == 3:
        assert shape["status"] == "warning" and shape["report"] is None
        assert report["error_items"]
    else:
        assert shape["status"] == "passed", shape
        assert shape["task_dimensions"] == dict(features=2, fit_samples=max(3, int(rows * .8)), prediction_steps=rows)


def test_modal_preflight_reuses_observed_basis_without_a_second_load(tmp_path, monkeypatch):
    from dsnnml.service import modal_dataset
    from tests.domain.test_modal_production import graph
    from tests.service.test_modal_dataset import artifact

    ref = artifact(tmp_path)
    original = modal_dataset.load_modal_dataset
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(modal_dataset, "load_modal_dataset", counted)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, dict(name="modal preflight", recipe_snapshot=graph(),
            data_bindings={"modal.training_data": ref}, device="cpu", requested_delivery_format="onnx"))
    assert report["valid"] and report["submission_ready"], report
    assert calls == [1]
    assert report["dataset_validations"][0]["observed"]["basis_shape"] == [3, 3]
    assert report["shape_validation"]["task_dimensions"] == dict(features=3, pod_modes=3)
    assert report["shape_validation"]["status"] == "passed"


def test_shape_warning_is_not_a_new_dispatch_gate(tmp_path, monkeypatch):
    from dsnnml.domain import production_shapes

    path = tmp_path / "grid.npz"
    _write_dataset(path)
    original = production_shapes.production_shape_report

    def unresolved(*args):
        result = original(*args)
        result.update(status="warning", report=None, unresolved_fields=["test_only_static_limit"])
        return result

    # Explicit policy isolation, not evidence that this actual CNN is unsupported.
    monkeypatch.setattr(production_shapes, "production_shape_report", unresolved)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, _request(path))
    assert report["valid"] and report["submission_ready"]
    assert report["shape_validation"]["status"] == "warning"
    assert any(item["code"] == "SHAPE_PREFLIGHT_UNRESOLVED" for item in report["warning_items"])


def test_early_rejection_does_not_claim_shape_was_checked(tmp_path):
    path = tmp_path / "grid.npz"
    _write_dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["grid_height"] = -1
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body)
    assert not report["valid"] and report["shape_validation"] is None
    assert next(item for item in report["checks"] if item["name"] == "shape")["status"] == "not_applicable"


@pytest.mark.parametrize("wrong_grid", [False, True])
def test_metadata_cannot_replace_observed_shapes_or_authorize_submission(tmp_path, monkeypatch, wrong_grid):
    import copy
    import hashlib

    import torch

    path = tmp_path / "grid.npz"
    _write_dataset(path, wrong_grid=wrong_grid)
    body = _request(path)
    metadata = body["data_bindings"]["cnn.training_data"]["metadata"]
    # Claim the opposite of the real file: neither a fake success nor a fake
    # failure is an authoritative dataset observation supplied by the service.
    claimed_shape = [8, 2, 4, 5] if wrong_grid else [8, 2, 99, 99]
    metadata.update(observed={"members": {"train_grids": {"shape": claimed_shape}}},
                    shape_validation={"status": "passed", "dispatch_authorized": True},
                    submission_ready=True)
    original = copy.deepcopy(body)
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("preflight must not construct a model or dispatch training")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr("dsnnml.service.job_manager.JobManager.submit_production_order", forbidden)
        rng = torch.get_rng_state().clone()
        report = checked(client, body)
        assert report["valid"] is (not wrong_grid)
        assert report["submission_ready"] is (not wrong_grid)
        data = report["dataset_validations"][0]
        assert data["valid"] is (not wrong_grid)
        if wrong_grid:
            assert report["error_items"]
            assert next(item for item in report["checks"] if item["name"] == "datasets")["status"] == "failed"
        else:
            shape = report["shape_validation"]
            assert shape["status"] == "passed" and not shape["dispatch_authorized"]
            assert shape["task_dimensions"] == {"spatial_shape": [4, 5]}
            assert data["observed"]["members"]["train_grids"]["shape"] == [8, 2, 4, 5]
            assert shape["dataset_evidence"][0]["artifact_checksum"] == "sha256:" + hashlib.sha256(before).hexdigest()
        assert not report["side_effects"] and torch.equal(rng, torch.get_rng_state())
    assert body == original and path.read_bytes() == before
