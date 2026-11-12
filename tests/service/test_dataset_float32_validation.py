"""Dataset preflight respects the actual production numeric precision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.dataset_validation import validate_dataset_artifact
from dsnnml.service.field_surrogate_execution import execute_field_surrogate
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.service.rbf_execution import execute_rbf_lifter
from dsnnml.service.reduction_execution import execute_reduction
from dsnnml.service.rom_execution import execute_rom

ROOT = Path(__file__).resolve().parents[2]
FIELD_SAMPLE = (
    "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz"
)
ANNULUS_SAMPLE = "sample_data/minimal_field_chain/field_training_minimal.npz"
RBF_SAMPLE = "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz"


def _npz_with_value(tmp_path, relative_path, member, value):
    with np.load(ROOT / relative_path, allow_pickle=False) as source:
        arrays = {name: source[name].astype(np.float64) for name in source.files}
    arrays[member].flat[0] = value
    path = tmp_path / "numeric-range.npz"
    np.savez(path, **arrays)
    return path


def _artifact(path):
    return {"artifact_id": "numeric-range", "uri": str(path), "format": path.suffix[1:]}


def _context(tmp_path, component, port, path, parameters):
    workspace = tmp_path / "run"
    workspace.mkdir()
    return NodeExecutionContext(
        component=component,
        node_id="model",
        stage_id="stage-model",
        inputs={port: ArtifactRef.from_value(_artifact(path))},
        execution_fingerprint="numeric-range-test",
        payload={"parameters": parameters},
        runtime=NodeRuntimeResources.from_local_workspace("range-test", workspace),
    )


@pytest.mark.parametrize("value", [1e100, -1e100])
@pytest.mark.parametrize("member", [
    "conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords",
])
def test_field_preflight_rejects_finite_values_that_overflow_the_production_loader(
    tmp_path, value, member
):
    path = _npz_with_value(tmp_path, FIELD_SAMPLE, member, value)
    parameters = {"seq_len": 2}
    context = _context(tmp_path, "FieldSurrogate", "training_data", path, parameters)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite.*float32"):
        execute_field_surrogate(context)

    report = validate_dataset_artifact(
        "temporal-field-surrogate-v1", _artifact(path), parameters
    )

    assert not report.valid
    assert [(issue.code, issue.field) for issue in report.findings] == [
        ("DATASET_VALUE_OUT_OF_RANGE", member)
    ]


@pytest.mark.parametrize(("contract_id", "sample", "member", "parameters"), [
    ("annulus-field-pairs-v1", ANNULUS_SAMPLE, "conditions",
     {"n_rings": 2, "n_sectors": 4, "n_vars": 1}),
    ("annulus-field-pairs-v1", ANNULUS_SAMPLE, "fields",
     {"n_rings": 2, "n_sectors": 4, "n_vars": 1}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "fit_samples", {}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "source_coords", {}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "target_coords", {}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "validation_source_values", {}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "validation_target_values", {}),
])
def test_other_float32_npz_contracts_reject_overflow(
    tmp_path, contract_id, sample, member, parameters
):
    path = _npz_with_value(tmp_path, sample, member, 1e100)
    if contract_id == "rbf-interpolation-v1":
        context = _context(tmp_path, "RBFLifter", "interpolation_data", path, parameters)
        with pytest.raises(ValueError, match="NaN|infinite"):
            execute_rbf_lifter(context)

    report = validate_dataset_artifact(contract_id, _artifact(path), parameters)

    assert not report.valid
    assert [(issue.code, issue.field) for issue in report.findings] == [
        ("DATASET_VALUE_OUT_OF_RANGE", member)
    ]


@pytest.mark.parametrize(("contract_id", "column", "parameters"), [
    ("timeseries-supervised-v1", "input",
     {"input_variables": ["input"], "output_variables": ["target"], "seq_len": 2}),
    ("timeseries-supervised-v1", "target",
     {"input_variables": ["input"], "output_variables": ["target"], "seq_len": 2}),
    ("field-snapshots-v1", "input", {"component": "PODReducer"}),
    ("field-snapshots-v1", "target", {"component": "DMDReducer"}),
])
def test_float32_parquet_columns_reject_overflow(tmp_path, contract_id, column, parameters):
    import pandas as pd

    frame = pd.DataFrame({"input": np.arange(40.0), "target": np.sin(np.arange(40.0))})
    frame.loc[0, column] = 1e100
    path = tmp_path / "numeric-range.parquet"
    frame.to_parquet(path, index=False)
    if contract_id == "field-snapshots-v1":
        context = _context(tmp_path, parameters["component"], "snapshots", path, parameters)
        with pytest.raises(ValueError, match="NaN|infinite"):
            execute_reduction(context)

    report = validate_dataset_artifact(contract_id, _artifact(path), parameters)

    assert not report.valid
    assert [(issue.code, issue.field) for issue in report.findings] == [
        ("DATASET_VALUE_OUT_OF_RANGE", column)
    ]


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize(("contract_id", "sample", "member", "parameters"), [
    ("temporal-field-surrogate-v1", FIELD_SAMPLE, "conditions", {"seq_len": 2}),
    ("annulus-field-pairs-v1", ANNULUS_SAMPLE, "conditions",
     {"n_rings": 2, "n_sectors": 4, "n_vars": 1}),
    ("rbf-interpolation-v1", RBF_SAMPLE, "fit_samples", {}),
])
def test_finite_float32_boundary_is_not_rejected_by_quality_preflight(
    tmp_path, sign, contract_id, sample, member, parameters
):
    # Representability is not a guarantee that a model can fit extreme data.
    path = _npz_with_value(tmp_path, sample, member, sign * float(np.finfo(np.float32).max))

    report = validate_dataset_artifact(contract_id, _artifact(path), parameters)

    assert report.valid, [item.to_dict() for item in report.findings]
    assert report.observed["members"][member]["dtype"] == "float64"


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_existing_non_finite_error_classification_is_preserved(tmp_path, value):
    path = _npz_with_value(tmp_path, FIELD_SAMPLE, "conditions", value)

    report = validate_dataset_artifact(
        "temporal-field-surrogate-v1", _artifact(path), {"seq_len": 2}
    )

    assert not report.valid
    assert [(issue.code, issue.field) for issue in report.findings] == [
        ("DATASET_NON_FINITE_VALUE", "conditions")
    ]


@pytest.mark.parametrize(("contract_id", "parameters"), [
    ("timeseries-supervised-v1", {
        "input_variables": ["input"], "output_variables": ["target"], "seq_len": 2,
        "variable_mapping": {"raw_input": "input"},
    }),
    ("field-snapshots-v1", {"columns": ["raw_input", "target"], "time_column": "time"}),
])
def test_float32_range_only_applies_to_selected_training_columns(
    tmp_path, contract_id, parameters
):
    import pandas as pd

    frame = pd.DataFrame({
        "raw_input": np.arange(40.0), "target": np.sin(np.arange(40.0)),
        "time": np.linspace(1e100, 2e100, 40), "unselected": [1e100] * 40,
    })
    path = tmp_path / "selected.parquet"
    frame.to_parquet(path, index=False)

    report = validate_dataset_artifact(contract_id, _artifact(path), parameters)

    assert report.valid, [item.to_dict() for item in report.findings]


def test_lti_float64_range_is_preserved_through_preflight_and_production(tmp_path):
    path = tmp_path / "float64-lti.npz"
    # Input/output scales cancel. The stable transfer 1/(s+1) is well-defined,
    # even though the B matrix cannot be represented as finite float32 data.
    np.savez(path, A=np.diag([-1.0, -2.0]), B=np.array([[1e100], [0.0]]),
             C=np.array([[1e-100, 0.0]]), D=np.zeros((1, 1)))
    parameters = {"component": "KrylovReducer", "order": 1, "frequency_points": 16}

    report = validate_dataset_artifact("continuous-lti-v1", _artifact(path), parameters)

    assert report.valid, [item.to_dict() for item in report.findings]
    result = execute_rom(_context(tmp_path, "KrylovReducer", "lti_system", path, parameters))
    assert result.metrics["reduced_stable"] is True
    assert result.metrics["h2_relative_error"] < 1e-10
    with np.load(result.artifacts["matrices"], allow_pickle=False) as reduced:
        assert reduced["B"].dtype == np.float64
        assert abs(reduced["B"][0, 0]) == pytest.approx(1e100)
