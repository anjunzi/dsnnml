"""Current sample inventory, portable requests and refusal without training."""

import hashlib
import json
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.domain.component_registry import component_catalog
from dsnnml.service.app import create_app
from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS
from scripts.generate_anomaly_search_sample import generate
from scripts.prepare_sample_data import ROOT, SAMPLES, collect, prepare


def test_prepared_operations_are_portable_and_never_grant_parent_or_stop_authority(tmp_path):
    from dsnnml.service.schemas import IncrementalCandidateSubmit

    target = tmp_path / "operations"
    report = prepare(target)
    workflows = json.loads((target / "operation_workflows.json").read_text("utf-8"))
    assert workflows["execution_authorized"] is False
    assert {item["id"] for item in workflows["operations"]} == {
        "design_component", "fresh", "inherit_weights", "retry", "delivery_only", "maintainer_stop"}
    assert report["operation_workflows"] == "operation_workflows.json"
    manual = (target / "WORKFLOWS.md").read_text(encoding="utf-8")
    assert "](../" not in manual
    assert "release/source/design/当前推进计划-20261124.md" in manual
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        paths = client.get("/openapi.json").json()["paths"]
        for operation in workflows["operations"]:
            for step in operation["steps"]:
                if "path" in step:
                    assert step["method"].lower() in paths[step["path"]]
        assert client.get("/jobs").json()["jobs"] == []
    for relative in workflows["candidate_request_examples"]:
        body = json.loads((target / relative).read_text("utf-8"))
        IncrementalCandidateSubmit.model_validate(body)
        assert body["artifact"]["kind"] == "dataset"
        assert target.as_uri() in body["artifact"]["uri"]
        assert set(body) <= {"artifact", "reason", "device", "epochs", "batch_size", "assessment"}
    relocated = tmp_path / "relocated"
    prepare(relocated, source=target)
    for relative in workflows["candidate_request_examples"]:
        body = json.loads((relocated / relative).read_text("utf-8"))
        assert relocated.as_uri() in body["artifact"]["uri"]
        assert target.as_uri() not in body["artifact"]["uri"]


def test_all_samples_cover_current_dataset_contracts():
    entries = collect()
    assert sum(x["kind"] == "production_order" for x in entries) == 17
    assert sum(x["kind"] == "dataset_preflight" for x in entries) == 4
    expected = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    assert {c["request"]["contract_id"] for x in entries for c in x["checks"]} == {
        item["contract_id"] for item in expected["contracts"]} - set(POD_DATASET_CONTRACTS)
    identities = {}
    for entry in entries:
        for check in entry["checks"]:
            artifact = check["request"]["artifact"]
            key = artifact["artifact_id"], artifact["version"]
            assert identities.setdefault(key, artifact["checksum"]) == artifact["checksum"]


def test_prepared_pack_real_readonly_http_and_no_source_changes(tmp_path):
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in SAMPLES.rglob("*") if p.is_file()}
    target = tmp_path / "中文 request pack"
    report = prepare(target)
    assert not report["training_executed"]
    entries = collect(target)
    # Use the same extended Windows file paths as the preparer. Artifact URIs
    # inside the requests remain plain, portable file:// identities.
    target = io_path(target)
    assert sum(x["kind"] == "production_order" for x in entries) == 19
    assert sum(x["kind"] == "dataset_preflight" for x in entries) == 5
    assert {node for item in report["samples"] for node in item["components"]} == {
        item.component for item in component_catalog() if item.status == "production"}
    contracts = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    assert {check["request"]["contract_id"] for entry in entries for check in entry["checks"]} == {
        item["contract_id"] for item in contracts["contracts"]}
    for workflow in report["source_dependent_workflows"]:
        parent = json.loads((target / workflow["parent_order"]).read_text(encoding="utf-8"))
        temporal = json.loads((target / workflow["source_validation_request"]).read_text(encoding="utf-8"))
        assert set(temporal) == {"artifact", "parameters"}
        parameters = parent["recipe_snapshot"]["nodes"][0]["parameters"]
        assert spatial_shape(parameters) == spatial_shape(temporal["parameters"])
        assert parameters["input_variables"] == temporal["parameters"]["input_variables"]
        assert (target / workflow["definition_validation_request"]).is_file()

    def forbidden(*args, **kwargs):
        pytest.fail("sample preflight must not execute a job")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        for entry in report["samples"]:
            directory = (target / entry["file"]).parent
            for result in entry["validation"]:
                body = json.loads((directory / result["request_file"]).read_text(encoding="utf-8"))
                response = client.post("/datasets/validate", json=body)
                assert response.status_code == 200, response.text
                assert response.json()["valid"], response.json()
                assert result["report"]["valid"]
            if entry["kind"] == "production_order":
                body = json.loads((target / entry["file"]).read_text(encoding="utf-8"))
                response = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]})
                assert response.status_code == 200, response.text
                assert response.json()["production_ready"], response.json()
                if directory.name in {"minimal_pod_projection", "minimal_pod_identification"}:
                    response = client.post("/production-orders/validate", json=body)
                    assert response.status_code == 200, response.text
                    assert response.json()["submission_ready"], response.json()
        for path in target.glob("*/component-validation.*.json"):
            response = client.post("/component-definitions/validate", json=json.loads(path.read_text(encoding="utf-8")))
            assert response.status_code == 200 and response.json()["valid"], response.text
        assert client.get("/jobs").json()["jobs"] == []
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}


def test_existing_output_and_changed_source_are_not_overwritten(tmp_path):
    root = tmp_path / "source"
    group = root / "minimal_cnn_field"
    shutil.copytree(SAMPLES / group.name, group)
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("user data", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare(existing, root)
    assert marker.read_text(encoding="utf-8") == "user data"
    data = group / "cnn_grids_minimal.npz"
    with data.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum differs"):
        prepare(tmp_path / "output", root)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("uri", ["https://example.invalid/data.npz", "file://server/share/a.npz", "file:///data%2Fa.npz"])
def test_sample_pack_never_downloads_or_follows_escaped_reference(tmp_path, uri):
    root = tmp_path / "source"
    group = root / "minimal_cnn_field"
    shutil.copytree(SAMPLES / group.name, group)
    path = group / "production_order.local.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["data_bindings"]["cnn.training_data"]["uri"] = uri
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError):
        prepare(tmp_path / "output", root)
    assert not (tmp_path / "output").exists()


def test_anomaly_search_generation_is_numeric_repeatable_and_never_overwrites(tmp_path):
    first, second = generate(tmp_path / "a"), generate(tmp_path / "b")
    with np.load(first / "anomaly_search.npz", allow_pickle=False) as a, np.load(second / "anomaly_search.npz", allow_pickle=False) as b:
        assert set(a.files) == {"train_windows", "validation_windows", "calibration_windows", "test_windows", "test_labels"}
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
        assert not np.array_equal(a["validation_windows"], a["calibration_windows"])
    with pytest.raises(FileExistsError):
        generate(first)
