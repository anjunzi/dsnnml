"""Public POD file checks and exchange contracts; no training or order dispatch."""

import copy
import hashlib
import json
from importlib import resources
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS
from examples.pod_dataset_preflight.prepare_requests import build_requests
from tests.contracts.test_file_contracts import _validate

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def requests_and_client(tmp_path, monkeypatch):
    requests = build_requests(tmp_path / "data")

    def forbidden(*args, **kwargs):
        pytest.fail("single-file validation must not construct, fit, project or dispatch")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr("dsnnml.models.reduction.pod.PODReducer.__init__", forbidden)
        monkeypatch.setattr("dsnnml.models.reduction.pod_projection.project_pod_lti", forbidden)
        monkeypatch.setattr("dsnnml.models.reduction.pod_identification.identify_pod_dynamics", forbidden)
        yield requests, client
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("contract", POD_DATASET_CONTRACTS)
def test_public_file_check_and_generated_exchange_example(requests_and_client, tmp_path, contract):
    requests, client = requests_and_client
    before = {p.name: p.read_bytes() for p in (tmp_path / "data").iterdir()}
    response = client.post("/datasets/validate", json=requests[contract])
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["valid"] and report["artifact_checksum"] == requests[contract]["artifact"]["checksum"]
    assert report["observed"]["validation_scope"] == "single_file_only"
    assert report["observed"]["single_file_verified"] is True
    for flag in ("whole_order_admission_verified", "numerical_admission_verified",
                 "projection_artifact_identity_verified", "physical_provenance_verified"):
        assert report["observed"][flag] is False
    assert report["summary"]["issue_count"] == 0 and report["summary"]["warning_count"] == 1
    assert report["findings"][0]["code"] == "POD_WHOLE_ORDER_NOT_VERIFIED"
    assert str(tmp_path) not in response.text
    _validate(json.loads((ROOT / "contracts/dataset-validation-report.schema.json").read_text(encoding="utf-8")), report)
    record = json.loads((tmp_path / "data" / (contract + ".dataset-version.json")).read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "contracts/dataset-version.schema.json").read_text(encoding="utf-8"))
    _validate(schema, record)
    assert record["status"] == "draft" and record["validation"]["status"] == "pending"
    assert record["shape_metadata"]["pod_metadata"] == requests[contract]["artifact"]["metadata"]
    raw = before[contract + ".npz"]
    assert record["artifact"]["checksum"] == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert record["artifact"]["size_bytes"] == len(raw)
    wrong = copy.deepcopy(record)
    wrong["artifact"]["format"] = "parquet"
    with pytest.raises(AssertionError):
        _validate(schema, wrong)
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "data").iterdir()}


@pytest.mark.parametrize("contract", POD_DATASET_CONTRACTS)
@pytest.mark.parametrize("fault", ["checksum", "remote", "metadata", "parameters"])
def test_invalid_public_inputs_return_sanitized_reports(requests_and_client, contract, fault):
    requests, client = requests_and_client
    body = copy.deepcopy(requests[contract])
    if fault == "checksum":
        body["artifact"]["checksum"] = "sha256:" + "f" * 64
    elif fault == "remote":
        body["artifact"]["uri"] = "https://private.invalid/secret-token"
    elif fault == "metadata":
        body["artifact"]["metadata"]["private-path-secret"] = True
    else:
        body["parameters"]["private-path-secret"] = True
    response = client.post("/datasets/validate", json=body)
    assert response.status_code == 200, response.text
    report = response.json()
    assert not report["valid"] and not report["observed"] and not report["artifact_checksum"]
    expected = "DATASET_VALIDATION_PARAMETER_INVALID" if fault == "parameters" else "POD_DATASET_INVALID"
    assert report["findings"][0]["code"] == expected
    assert "secret" not in response.text


def test_busy_does_not_read_or_queue_and_failure_releases_slot(requests_and_client, monkeypatch):
    from dsnnml.service import pod_dataset_inspection, pod_dataset_validation

    requests, client = requests_and_client
    body = requests["pod-fixed-basis-v1"]
    original = pod_dataset_inspection._read
    calls = []

    def read(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(pod_dataset_inspection, "_read", read)
    assert pod_dataset_validation._SLOT.acquire(blocking=False)
    try:
        report = client.post("/datasets/validate", json=body).json()
    finally:
        pod_dataset_validation._SLOT.release()
    assert report["findings"][0]["code"] == "POD_DATASET_VALIDATION_BUSY" and not report["valid"]
    assert not calls and not report["observed"]
    bad = copy.deepcopy(body)
    bad["artifact"]["checksum"] = "sha256:" + "0" * 64
    assert not client.post("/datasets/validate", json=bad).json()["valid"]
    assert client.post("/datasets/validate", json=body).json()["valid"]
    assert len(calls) == 2


@pytest.mark.parametrize("contract", ["pod-projection-trajectory-v1", "pod-identification-trajectory-v1"])
def test_missing_sampling_period_rejected_before_read(requests_and_client, monkeypatch, contract):
    requests, client = requests_and_client
    monkeypatch.setattr("dsnnml.service.pod_dataset_inspection._read", lambda *a: pytest.fail("must validate period first"))
    body = copy.deepcopy(requests[contract])
    body["parameters"] = {}
    report = client.post("/datasets/validate", json=body).json()
    assert not report["valid"] and report["findings"][0]["code"] == "DATASET_VALIDATION_PARAMETER_INVALID"


def test_catalog_request_and_report_schemas_have_identical_contracts(requests_and_client):
    from dsnnml.service.dataset_validation import CONTRACT_IDS

    _, client = requests_and_client
    ids = {row["contract_id"] for row in client.get("/capabilities/dataset-contracts").json()["contracts"]}
    assert ids == set(CONTRACT_IDS)
    spec = client.get("/openapi.json").json()
    assert set(spec["components"]["schemas"]["DatasetValidationRequest"]["properties"]["contract_id"]["enum"]) == ids
    for name in ("dataset-version.schema.json", "dataset-validation-report.schema.json"):
        assert set(json.loads((ROOT / "contracts" / name).read_text(encoding="utf-8"))["properties"]["contract_id"]["enum"]) == ids
    assert (ROOT / "contracts/dataset-contracts.json").read_bytes() == resources.read_binary("dsnnml.domain", "dataset-contracts.json")
    for path in ("/pod-projections/contracts", "/pod-identifications/contracts"):
        response = client.get(path)
        assert response.status_code == 200, response.text
        specialized = response.json()
        assert specialized["general_dataset_validation_supported"] is True
        assert specialized["general_dataset_validation_scope"] == "single_file_only"
        assert specialized["whole_order_admission_verified"] is False


def test_example_refuses_existing_output_directory(tmp_path):
    with pytest.raises(FileExistsError):
        build_requests(tmp_path)
