from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.dataset_validation import (
    CONTRACT_IDS,
    validate_dataset_artifact,
)

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize(
    ("contract_id", "relative_path", "parameters"),
    [
        (
            "timeseries-supervised-v1",
            "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet",
            {
                "input_variables": [
                    "N1",
                    "N2",
                    "Wf",
                    "P3",
                    "T3",
                    "P_inlet",
                    "T_inlet",
                ],
                "output_variables": ["F", "SFC", "T4"],
                "seq_len": 4,
            },
        ),
        (
            "field-snapshots-v1",
            "sample_data/minimal_reduction_rom/snapshots_minimal.parquet",
            {"component": "DMDReducer"},
        ),
        (
            "annulus-field-pairs-v1",
            "sample_data/minimal_field_chain/field_training_minimal.npz",
            {"n_rings": 2, "n_sectors": 4, "n_vars": 1},
        ),
        (
            "temporal-field-surrogate-v1",
            "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz",
            {},
        ),
        (
            "continuous-lti-v1",
            "sample_data/minimal_reduction_rom/lti_system_minimal.npz",
            {"component": "KrylovReducer"},
        ),
        (
            "rbf-interpolation-v1",
            "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz",
            {},
        ),
    ],
)
def test_all_public_dataset_contract_samples_pass(
    contract_id,
    relative_path,
    parameters,
):
    path = ROOT / relative_path
    report = validate_dataset_artifact(
        contract_id,
        {
            "artifact_id": f"sample-{contract_id}",
            "uri": str(path),
            "format": path.suffix.lstrip("."),
        },
        parameters,
    )

    assert report.valid, [item.to_dict() for item in report.findings]
    assert report.observed["size_bytes"] == path.stat().st_size
    assert report.observed["format"] in {"parquet", "npz"}
    payload = report.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["validator_version"].startswith("dsnnml-")
    assert payload["artifact_checksum"].startswith("sha256:")
    assert len(payload["artifact_checksum"]) == 71
    assert datetime.fromisoformat(payload["validated_at"])
    assert payload["summary"]["issue_count"] == 0


def test_contract_registry_and_validator_dispatch_are_kept_in_sync():
    assert len(CONTRACT_IDS) == 6


def test_validation_rejects_remote_uri_without_downloading():
    report = validate_dataset_artifact(
        "continuous-lti-v1",
        {
            "artifact_id": "remote-lti",
            "uri": "s3://private-bucket/data.npz",
            "format": "npz",
        },
    )

    assert not report.valid
    assert report.findings[0].code == "DATASET_ARTIFACT_NOT_LOCAL"


def test_validation_reports_checksum_mismatch():
    path = ROOT / "sample_data/minimal_reduction_rom/lti_system_minimal.npz"
    report = validate_dataset_artifact(
        "continuous-lti-v1",
        {
            "artifact_id": "bad-checksum",
            "uri": str(path),
            "format": "npz",
            "checksum": "sha256:" + "0" * 64,
        },
    )

    assert not report.valid
    assert report.findings[0].code == "DATASET_ARTIFACT_UNREADABLE"
    assert report.artifact_checksum == ""


def test_validation_rejects_contract_metadata_mismatch():
    path = ROOT / "sample_data/minimal_reduction_rom/lti_system_minimal.npz"
    report = validate_dataset_artifact(
        "continuous-lti-v1",
        {
            "artifact_id": "wrong-contract",
            "uri": str(path),
            "format": "npz",
            "metadata": {"contract_id": "rbf-interpolation-v1"},
        },
    )

    assert not report.valid
    assert {item.code for item in report.findings} == {"DATASET_CONTRACT_MISMATCH"}
    assert report.artifact_checksum.startswith("sha256:")


def test_invalid_training_fit_parameters_have_a_distinct_error_code():
    path = ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet"
    report = validate_dataset_artifact(
        "timeseries-supervised-v1",
        {"artifact_id": "bad-parameters", "uri": str(path), "format": "parquet"},
        {"seq_len": 0},
    )

    assert not report.valid
    assert report.findings[-1].code == "DATASET_VALIDATION_PARAMETER_INVALID"
    assert report.findings[-1].category == "training_fit"
    assert report.artifact_checksum.startswith("sha256:")


def test_malformed_rbf_scalar_returns_report_instead_of_raising(tmp_path):
    import numpy as np

    path = tmp_path / "malformed.npz"
    np.savez(
        path,
        source_coords=np.array(1.0),
        target_coords=np.array(1.0),
        fit_samples=np.array(1.0),
        validation_source_values=np.array(1.0),
        validation_target_values=np.array(1.0),
    )

    report = validate_dataset_artifact(
        "rbf-interpolation-v1",
        {"artifact_id": "malformed-rbf", "uri": str(path), "format": "npz"},
    )

    assert not report.valid
    assert {item.code for item in report.findings} == {"DATASET_COORDINATE_SHAPE_INVALID"}


def test_dataset_validation_http_contract_and_openapi_descriptions(tmp_path):
    path = ROOT / "sample_data/minimal_field_chain/field_training_minimal.npz"
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        response = client.post(
            "/datasets/validate",
            json={
                "contract_id": "annulus-field-pairs-v1",
                "artifact": {
                    "artifact_id": "field-v1",
                    "uri": str(path),
                    "format": "npz",
                },
                "parameters": {"n_rings": 2, "n_sectors": 4, "n_vars": 1},
            },
        )
        schema = client.get("/openapi.json").json()
        catalog = client.get("/capabilities/dataset-contracts")

    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert catalog.status_code == 200
    assert {item["contract_id"] for item in catalog.json()["contracts"]} == set(CONTRACT_IDS)
    request_schema = schema["components"]["schemas"]["DatasetValidationRequest"]
    assert request_schema["properties"]["contract_id"]["description"]
    assert request_schema["properties"]["artifact"]["description"]
