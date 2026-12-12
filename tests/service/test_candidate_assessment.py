import copy
import hashlib

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.app import create_app
from dsnnml.service.candidate_assessment import compare_models
from tests.service.test_cnn_api import _dataset, _request, _wait


def model(path, bias):
    layer = torch.nn.Linear(4, 1).eval()
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(bias)
    torchscript_export(layer, torch.zeros(1, 4), str(path), input_names=["grids"], output_names=["predictions"],
                      dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    return path.read_bytes()


def artifact(path, target, parameters):
    values = {}
    for split in ("train", "validation", "test"):
        values[split + "_grids"] = np.ones((2, 1, 2, 2), dtype=np.float32)
        values[split + "_targets"] = np.full((2, 1), target, dtype=np.float32)
    np.savez(path, **values)
    return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
        "contract_id": "grid-supervised-v1", "dataset_version": path.stem,
        "input_variables": parameters["input_variables"], "output_variables": parameters["output_variables"]}).to_dict()


@pytest.fixture
def comparison(tmp_path):
    parameters = {"input_variables": ["input"], "output_variables": ["output"], "grid_height": 2, "grid_width": 2}
    spec = {"retention_data": artifact(tmp_path / "old.npz", 0, parameters),
            "adaptation_data": artifact(tmp_path / "new.npz", 1, parameters)}
    return model(tmp_path / "parent.onnx", 0), model(tmp_path / "child.onnx", 1), spec, parameters


def test_paired_comparison_reports_retention_loss_and_adaptation_gain(comparison, tmp_path):
    result = compare_models(*comparison, workspace=tmp_path)
    old = result["datasets"]["retention_data"]["comparison"]["output"]
    new = result["datasets"]["adaptation_data"]["comparison"]["output"]
    assert old["rmse_increase"] == 1 and old["relative_rmse_increase"] is None
    assert new["rmse_gain"] == 1 and new["observed_regression"] is False
    assert result["auto_publish"] is result["source_independence_verified"] is False
    assert result["datasets"]["retention_data"]["sample_count"] == 2
    assert not list(tmp_path.glob("cnn-data-*"))


@pytest.mark.parametrize("mutation", ["checksum", "axis", "version", "contract", "metadata", "unknown"])
def test_invalid_assessment_fails_closed(comparison, mutation):
    parent, child, spec, parameters = comparison
    if mutation == "checksum":
        spec["retention_data"]["checksum"] = "sha256:" + "0" * 64
    elif mutation == "axis":
        spec["retention_data"]["metadata"]["input_variables"] = ["wrong"]
    elif mutation == "version":
        spec["retention_data"]["metadata"].pop("dataset_version")
    elif mutation == "contract":
        spec["retention_data"]["metadata"]["contract_id"] = "other"
    elif mutation == "metadata":
        spec["retention_data"]["metadata"] = 42
    else:
        spec["unexpected"] = {}
    with pytest.raises(ValueError):
        compare_models(parent, child, spec, parameters)


def test_uppercase_checksum_is_supported(comparison):
    comparison[2]["retention_data"]["checksum"] = "sha256:" + comparison[2]["retention_data"]["checksum"][7:].upper()
    assert compare_models(*comparison)["status"] == "review_required"


def test_assessment_cancellation_cleans_scratch(comparison, tmp_path):
    token = CancellationToken()

    def check(point):
        if point == "candidate_assessment_batch":
            token.request("test cancellation")
        token.raise_if_requested(point)

    with pytest.raises(CancellationRequested):
        compare_models(*comparison, workspace=tmp_path, check=check)
    assert not list(tmp_path.glob("cnn-data-*"))


def test_assessment_does_not_use_train_or_validation_targets(comparison, tmp_path):
    parent, child, spec, parameters = comparison
    before = compare_models(*comparison)
    path = tmp_path / "old.npz"
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["train_targets"] += 100
    arrays["validation_targets"] -= 100
    np.savez(path, **arrays)
    spec["retention_data"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    after = compare_models(parent, child, spec, parameters)
    assert before["datasets"]["retention_data"]["comparison"] == after["datasets"]["retention_data"]["comparison"]


@pytest.mark.parametrize("sample_provenance", [False, True])
def test_candidate_api_assesses_without_changing_parent_or_model_selection(tmp_path, sample_provenance):
    data = tmp_path / "parent.npz"
    _dataset(data)
    with np.load(data) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["train_targets"] += .1
    np.savez(tmp_path / "candidate.npz", **arrays)
    new = ArtifactRef.from_local_file("new", tmp_path / "candidate.npz", kind="dataset", format="npz").to_dict()
    body = _request(data)
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]

    def declarations(prefix, path):
        with np.load(path) as source:
            return {"contract_id": "cnn-sample-provenance-v1", "namespace": "http-synthetic",
                "splits": {split: {"sample_ids": [prefix + split + str(i) for i in range(len(source[split + "_grids"]))],
                                   "group_ids": [prefix + split] * len(source[split + "_grids"])}
                           for split in ("train", "validation", "test")}}

    if sample_provenance:
        new.setdefault("metadata", {})["sample_provenance"] = declarations("candidate", tmp_path / "candidate.npz")

    def ref(path):
        return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": path.stem,
            "input_variables": parameters["input_variables"], "output_variables": parameters["output_variables"]}).to_dict()

    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        parent_bytes = client.get(f"/jobs/{parent}/model").content
        parent_check = client.get(f"/jobs/{parent}/candidate-parent-validation")
        assert parent_check.status_code == 200
        assert parent_check.json()["eligible"] is True
        assert parent_check.json()["parent_eligibility"] == "not_fully_evaluated"
        assert parent_check.json()["observed_hashes"]["model_sha256"] == hashlib.sha256(parent_bytes).hexdigest()
        request = {"artifact": new, "reason": "synthetic", "epochs": 1,
                   "assessment": {"retention_data": ref(data), "adaptation_data": ref(tmp_path / "candidate.npz")}}
        if sample_provenance:
            for role, reference in request["assessment"].items():
                path = data if role == "retention_data" else tmp_path / "candidate.npz"
                reference["metadata"]["sample_provenance"] = declarations(role, path)
            bad = copy.deepcopy(request)
            bad["assessment"]["retention_data"]["metadata"]["sample_provenance"]["splits"]["test"]["group_ids"][0] = "candidatetrain"
            rejected = client.post(f"/jobs/{parent}/candidates/validate", json=bad)
            assert rejected.status_code == 200 and not rejected.json()["eligible"]
            assert len(client.get("/jobs").json()["jobs"]) == 1
        count_before = len(client.get("/jobs").json()["jobs"])
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=request)
        assert preview.status_code == 200, preview.text
        assert preview.json()["eligible"], preview.text
        assert preview.json()["assessment_status"] == "files_validated"
        assert len(client.get("/jobs").json()["jobs"]) == count_before
        invalid = copy.deepcopy(request)
        invalid["assessment"]["retention_data"]["metadata"]["output_variables"] = ["wrong"]
        assert client.post(f"/jobs/{parent}/candidates", json=invalid).status_code == 422
        response = client.post(f"/jobs/{parent}/candidates", json=request)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        status = _wait(client, child)
        assert status["status"] == "succeeded", status
        report = status["summary"]["candidate_assessment"]
        assert report["sample_separation"]["status"] == ("declared_ids_disjoint" if sample_provenance else "not_provided")
        assert report["sample_separation"]["source_independence_verified"] is False
        assert report["model_sha256"]["parent"] == hashlib.sha256(parent_bytes).hexdigest()
        card = client.get(f"/jobs/{child}/card").json()
        assert card["evaluation"]["candidate_assessment"] == report
        assert report["used_for_training_or_selection"] is False
        assert client.get(f"/jobs/{parent}/model").content == parent_bytes
        request.pop("assessment")
        response = client.post(f"/jobs/{parent}/candidates", json=request)
        assert response.status_code == 202, response.text
        control = response.json()["job_id"]
        assert _wait(client, control)["status"] == "succeeded"
        assert client.get(f"/jobs/{control}/model").content == client.get(f"/jobs/{child}/model").content
