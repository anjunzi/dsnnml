from __future__ import annotations

import json
from datetime import datetime, timezone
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
    from dsnnml.service.dataset_validation import _VALIDATORS

    catalog = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    published = [item["contract_id"] for item in catalog["contracts"]]
    special_dispatch = {"cnn-grid-sequence-v1", "modal-supervision-npz-v1", "cifar100-train-subset-v1"}
    from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS
    special_dispatch.update(POD_DATASET_CONTRACTS)
    assert len(CONTRACT_IDS) == len(set(CONTRACT_IDS))
    assert len(published) == len(set(published))
    assert set(CONTRACT_IDS) == set(published) == set(_VALIDATORS) | special_dispatch
    assert all(callable(validator) for validator in _VALIDATORS.values())


@pytest.mark.parametrize("contract_id", ["cnn-grid-sequence-v1", "modal-supervision-npz-v1"])
def test_special_contract_dispatch_validates_parameters_before_file_access(contract_id):
    report = validate_dataset_artifact(contract_id, {"artifact_id": "no-file"}, {})
    assert not report.valid
    assert [finding.code for finding in report.findings] == ["DATASET_VALIDATION_PARAMETER_INVALID"]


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
    assert {item.code for item in report.findings if item.severity == "issue"} == {
        "DATASET_CONTRACT_MISMATCH"
    }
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


def test_temporal_field_preflight_checks_requested_window_against_real_splits():
    path = ROOT / "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz"
    artifact = {"artifact_id": "temporal-field", "uri": str(path), "format": "npz"}

    report = validate_dataset_artifact(
        "temporal-field-surrogate-v1", artifact, {"seq_len": 64}
    )

    assert not report.valid
    assert {item.code for item in report.findings} == {"TRAINING_SPLIT_TOO_SHORT"}
    assert report.observed["temporal_split_rows"] == {
        "train": 9, "validation": 2, "holdout": 3
    }
    assert validate_dataset_artifact(
        "temporal-field-surrogate-v1", artifact, {"seq_len": 2}
    ).valid


@pytest.mark.parametrize("parameters", [
    {"seq_len": 4, "stride": 0},
    {"seq_len": None},
    {"seq_len": 4, "train_ratio": "invalid"},
    {"seq_len": 4, "val_ratio": None},
    {"seq_len": 4, "train_ratio": float("nan")},
    {"train_ratio": "invalid"},
])
def test_timeseries_preflight_classifies_invalid_fit_parameters(parameters):
    path = ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet"
    report = validate_dataset_artifact(
        "timeseries-supervised-v1",
        {"artifact_id": "invalid-fit", "uri": str(path), "format": "parquet"},
        parameters,
    )

    assert not report.valid
    assert report.findings[-1].code == "DATASET_VALIDATION_PARAMETER_INVALID"
    assert report.findings[-1].category == "training_fit"


@pytest.mark.parametrize("parameters", [
    {"input_variables": []},
    {"output_variables": None},
    {"variable_mapping": False},
    {"variable_mapping": {"N1": 123}},
])
def test_timeseries_preflight_rejects_explicit_invalid_variable_bindings(parameters):
    path = ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet"
    report = validate_dataset_artifact(
        "timeseries-supervised-v1",
        {"artifact_id": "invalid-binding", "uri": str(path), "format": "parquet"},
        parameters,
    )

    assert not report.valid
    assert report.findings[-1].code == "DATASET_VALIDATION_PARAMETER_INVALID"


def test_annulus_preflight_rejects_invalid_partial_geometry():
    path = ROOT / "sample_data/minimal_field_chain/field_training_minimal.npz"
    report = validate_dataset_artifact(
        "annulus-field-pairs-v1",
        {"artifact_id": "partial-geometry", "uri": str(path), "format": "npz"},
        {"n_rings": 0},
    )

    assert not report.valid
    assert report.findings[-1].code == "DATASET_VALIDATION_PARAMETER_INVALID"


@pytest.mark.parametrize("order", [0, 8, 999, True, None])
def test_lti_preflight_rejects_order_outside_available_state_dimension(order):
    path = ROOT / "sample_data/minimal_reduction_rom/lti_system_minimal.npz"
    report = validate_dataset_artifact(
        "continuous-lti-v1",
        {"artifact_id": "lti-order", "uri": str(path), "format": "npz"},
        {"component": "KrylovReducer", "order": order},
    )

    assert not report.valid
    assert report.findings[-1].code == "DATASET_VALIDATION_PARAMETER_INVALID"
    assert report.findings[-1].category == "training_fit"


@pytest.mark.parametrize(("slow_eigenvalue", "valid"), [(-1e-10, False), (-1e-8, True)])
def test_lti_preflight_matches_production_stability_margin(tmp_path, slow_eigenvalue, valid):
    import numpy as np

    path = tmp_path / "near-marginal.npz"
    np.savez(
        path,
        A=np.diag([slow_eigenvalue, -1.0]),
        B=np.ones((2, 1)), C=np.ones((1, 2)), D=np.zeros((1, 1)),
    )
    report = validate_dataset_artifact(
        "continuous-lti-v1",
        {"artifact_id": "near-marginal", "uri": str(path), "format": "npz"},
        {"order": 1, "component": "KrylovReducer"},
    )

    assert report.valid is valid
    if not valid:
        assert {item.code for item in report.findings} == {"TRAINING_LTI_UNSTABLE"}


@pytest.mark.parametrize(("contract_id", "relative_path", "valid"), [
    (
        "temporal-field-surrogate-v1",
        "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz", False,
    ),
    (
        "continuous-lti-v1",
        "sample_data/minimal_reduction_rom/lti_system_minimal.npz", False,
    ),
    (
        "rbf-interpolation-v1",
        "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz", False,
    ),
    (
        "annulus-field-pairs-v1",
        "sample_data/minimal_field_chain/field_training_minimal.npz", True,
    ),
])
def test_npz_mime_alias_matches_the_contracts_production_loader(
    contract_id, relative_path, valid
):
    report = validate_dataset_artifact(
        contract_id,
        {"artifact_id": "mime-alias", "uri": str(ROOT / relative_path),
         "format": "application/npz"},
        {"seq_len": 2, "order": 1, "n_rings": 2, "n_sectors": 4, "n_vars": 1},
    )

    assert report.valid is valid
    if not valid:
        assert {item.code for item in report.findings} == {"DATASET_FORMAT_MISMATCH"}


def test_audit_timestamp_is_after_the_artifact_has_been_read(monkeypatch):
    import pandas as pd

    original_read = pd.read_parquet
    read_completed_at = []

    def read_with_timestamp(*args, **kwargs):
        frame = original_read(*args, **kwargs)
        read_completed_at.append(datetime.now(timezone.utc))
        return frame

    monkeypatch.setattr(pd, "read_parquet", read_with_timestamp)
    path = ROOT / "sample_data/minimal_reduction_rom/snapshots_minimal.parquet"
    report = validate_dataset_artifact(
        "field-snapshots-v1",
        {"artifact_id": "snapshot-time", "uri": str(path), "format": "parquet"},
    )

    assert report.valid
    assert datetime.fromisoformat(report.validated_at) >= read_completed_at[0]


@pytest.mark.parametrize(("contract_id", "relative_path", "warning_code"), [
    (
        "timeseries-supervised-v1",
        "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet",
        "TRAINING_WINDOW_NOT_PROVIDED",
    ),
    (
        "temporal-field-surrogate-v1",
        "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz",
        "TRAINING_WINDOW_NOT_PROVIDED",
    ),
    (
        "continuous-lti-v1",
        "sample_data/minimal_reduction_rom/lti_system_minimal.npz",
        "TRAINING_ORDER_NOT_PROVIDED",
    ),
])
def test_quality_only_preflight_exposes_omitted_training_fit_checks(
    contract_id, relative_path, warning_code
):
    path = ROOT / relative_path
    report = validate_dataset_artifact(
        contract_id,
        {"artifact_id": "quality-only", "uri": str(path), "format": path.suffix[1:]},
    )

    assert report.valid
    assert warning_code in {item.code for item in report.findings if item.severity == "warning"}


@pytest.mark.parametrize(("contract_id", "relative_path", "member", "empty_shape"), [
    (
        "annulus-field-pairs-v1",
        "sample_data/minimal_field_chain/field_training_minimal.npz",
        "fields", (12, 0),
    ),
    (
        "rbf-interpolation-v1",
        "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz",
        "fit_samples", (6, 9, 0),
    ),
])
def test_preflight_rejects_empty_required_array_axes(
    tmp_path, contract_id, relative_path, member, empty_shape
):
    import numpy as np

    with np.load(ROOT / relative_path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    arrays[member] = np.empty(empty_shape, dtype=np.float32)
    path = tmp_path / "empty-member.npz"
    np.savez(path, **arrays)
    report = validate_dataset_artifact(
        contract_id, {"artifact_id": "empty-member", "uri": str(path), "format": "npz"}
    )

    assert not report.valid
    assert ("DATASET_ARRAY_EMPTY", member) in {
        (item.code, item.field) for item in report.findings
    }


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
