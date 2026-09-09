"""The grid regression dataset contract shared by preflight and CNN training."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dsnnml.service.dataset_validation import validate_dataset_artifact
from dsnnml.training.cnn_data import CnnDatasetError, load_cnn_dataset


def _arrays():
    rng = np.random.default_rng(2026)
    values = {}
    for split, count in (("train", 6), ("validation", 4), ("test", 4)):
        grids = rng.normal(size=(count, 2, 4, 6))
        values[split + "_grids"] = grids
        values[split + "_targets"] = grids.mean(axis=(2, 3))
    return values


def _parameters():
    return {
        "input_variables": ["temperature", "pressure"],
        "output_variables": ["mean_temperature", "mean_pressure"],
        "grid_height": 4, "grid_width": 6,
    }


def test_cnn_loader_preserves_supplied_split_axis_order_and_returns_float32(tmp_path):
    path = tmp_path / "grids.npz"
    arrays = _arrays()
    np.savez_compressed(path, **arrays)

    dataset = load_cnn_dataset(path, _parameters())

    assert (dataset.in_channels, dataset.n_outputs, dataset.grid_height, dataset.grid_width) == (
        2, 2, 4, 6,
    )
    for name, expected in arrays.items():
        actual = getattr(dataset, name)
        assert actual.dtype == np.float32
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected.astype(np.float32))


@pytest.mark.parametrize(("member", "replacement", "code"), [
    ("train_grids", np.ones((6, 4, 6)), "DATASET_GRID_SHAPE_INVALID"),
    ("train_grids", np.ones((1, 2, 4, 6)), "DATASET_GRID_SHAPE_INVALID"),
    ("train_grids", np.ones((6, 0, 4, 6)), "DATASET_GRID_SHAPE_INVALID"),
    ("train_grids", np.ones((6, 2, 1, 6)), "DATASET_GRID_SHAPE_INVALID"),
    ("train_grids", np.ones((6, 2, 4, 1)), "DATASET_GRID_SHAPE_INVALID"),
    ("test_grids", np.ones((4, 3, 4, 6)), "DATASET_GRID_ALIGNMENT_INVALID"),
    ("validation_grids", np.ones((4, 2, 6, 4)), "DATASET_GRID_ALIGNMENT_INVALID"),
    ("train_targets", np.ones(6), "DATASET_TARGET_SHAPE_INVALID"),
    ("train_targets", np.ones((6, 0)), "DATASET_TARGET_SHAPE_INVALID"),
    ("train_targets", np.ones((5, 2)), "DATASET_ROW_ALIGNMENT_INVALID"),
    ("validation_targets", np.ones((4, 3)), "DATASET_TARGET_ALIGNMENT_INVALID"),
    ("train_grids", np.ones((6, 2, 4, 6), dtype=bool), "DATASET_ARRAY_NOT_REAL_NUMERIC"),
    ("train_targets", np.ones((6, 2), dtype=complex), "DATASET_ARRAY_NOT_REAL_NUMERIC"),
    ("test_grids", np.full((4, 2, 4, 6), "1.0"), "DATASET_ARRAY_NOT_REAL_NUMERIC"),
    ("train_targets", np.ones((6, 2), dtype="timedelta64[s]"), "DATASET_ARRAY_NOT_REAL_NUMERIC"),
    ("train_grids", np.full((6, 2, 4, 6), np.nan), "DATASET_NON_FINITE_VALUE"),
    ("test_targets", np.full((4, 2), np.inf), "DATASET_NON_FINITE_VALUE"),
    ("train_grids", np.full((6, 2, 4, 6), 1e100), "DATASET_VALUE_OUT_OF_RANGE"),
    ("validation_targets", np.full((4, 2), -1e100), "DATASET_VALUE_OUT_OF_RANGE"),
])
def test_cnn_loader_rejects_invalid_grid_target_content(tmp_path, member, replacement, code):
    arrays = _arrays()
    arrays[member] = replacement
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, **arrays)

    with pytest.raises(CnnDatasetError) as caught:
        load_cnn_dataset(path, _parameters())

    assert caught.value.code == code
    assert caught.value.field == member


def _npy(values, version=(1, 0)):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, values, version=version)
    return stream.getvalue()


@pytest.mark.parametrize("problem", [
    "missing", "duplicate", "extra", "traversal", "object", "header_eof",
    "payload_eof", "payload_extra", "oversized_shape", "version3", "unknown_version",
])
def test_cnn_loader_rejects_ambiguous_or_unsafe_npz_before_loading(tmp_path, problem):
    members = {name + ".npy": _npy(values) for name, values in _arrays().items()}
    if problem == "missing":
        members.pop("test_targets.npy")
    elif problem in {"extra", "traversal"}:
        members["extra.npy" if problem == "extra" else "../outside.npy"] = _npy(np.zeros(2))
    elif problem == "object":
        members["train_grids.npy"] = _npy(np.ones((6, 2, 4, 6), dtype=object))
    elif problem == "header_eof":
        members["train_grids.npy"] = b"\x93NUMPY\x01\x00\xff"
    elif problem == "payload_eof":
        members["train_grids.npy"] = members["train_grids.npy"][:-1]
    elif problem == "payload_extra":
        members["train_grids.npy"] += b"unaccounted data"
    elif problem == "oversized_shape":
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(stream, {
            "descr": "<f4", "fortran_order": False, "shape": (2**40, 2, 4, 6),
        })
        members["train_grids.npy"] = stream.getvalue()
    elif problem == "version3":
        members["train_grids.npy"] = _npy(_arrays()["train_grids"], version=(3, 0))
    elif problem == "unknown_version":
        members["train_grids.npy"] = b"\x93NUMPY\x09\x00" + members["train_grids.npy"][8:]
    path = tmp_path / "unsafe.npz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
        if problem == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr("train_grids.npy", members["train_grids.npy"])

    with pytest.raises(CnnDatasetError):
        load_cnn_dataset(path)

    assert not (tmp_path / "outside.npy").exists()


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_cnn_loader_accepts_fortran_arrays_without_transposing_axes(tmp_path, version):
    arrays = {name: np.asfortranarray(values) for name, values in _arrays().items()}
    path = tmp_path / "fortran.npz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, values in arrays.items():
            archive.writestr(name + ".npy", _npy(values, version=version))

    dataset = load_cnn_dataset(path)

    for name, expected in arrays.items():
        np.testing.assert_array_equal(getattr(dataset, name), expected.astype(np.float32))


def test_cnn_archive_budget_counts_all_members_and_headers(tmp_path, monkeypatch):
    import dsnnml.training.cnn_data as contract

    path = tmp_path / "grids.npz"
    np.savez_compressed(path, **_arrays())
    with zipfile.ZipFile(path) as archive:
        member_bytes = sum(member.file_size for member in archive.infolist())
    assert member_bytes > sum(value.nbytes for value in _arrays().values())
    # Exercise the exact boundary without allocating a 256 MiB smoke-test fixture.
    monkeypatch.setattr(contract, "MAX_UNCOMPRESSED_BYTES", member_bytes)
    load_cnn_dataset(path)
    monkeypatch.setattr(contract, "MAX_UNCOMPRESSED_BYTES", member_bytes - 1)
    with pytest.raises(CnnDatasetError) as caught:
        load_cnn_dataset(path)
    assert caught.value.code == "DATASET_ARTIFACT_TOO_LARGE"


@pytest.mark.parametrize(("key", "value", "code"), [
    ("input_variables", [], "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("output_variables", None, "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("input_variables", [" a", "a "], "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("output_variables", ["", "valid"], "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("grid_height", True, "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("grid_width", 1, "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("grid_width", 6.0, "DATASET_VALIDATION_PARAMETER_INVALID"),
    ("input_variables", ["one"], "TRAINING_INPUT_COUNT_MISMATCH"),
    ("output_variables", ["one"], "TRAINING_OUTPUT_COUNT_MISMATCH"),
    ("grid_height", 6, "TRAINING_GRID_HEIGHT_MISMATCH"),
    ("grid_width", 4, "TRAINING_GRID_WIDTH_MISMATCH"),
])
def test_cnn_model_bindings_are_validated_against_the_supplied_axes(tmp_path, key, value, code):
    path = tmp_path / "grids.npz"
    np.savez_compressed(path, **_arrays())
    parameters = {**_parameters(), key: value}

    with pytest.raises(CnnDatasetError) as caught:
        load_cnn_dataset(path, parameters)

    assert caught.value.code == code
    assert caught.value.category == "training_fit"
    assert caught.value.field == "parameters." + key


def _preflight(tmp_path, parameters, arrays=None, format_name="npz"):
    path = tmp_path / "cnn.npz"
    np.savez_compressed(path, **(_arrays() if arrays is None else arrays))
    artifact = {"artifact_id": "cnn-data", "uri": str(path), "format": format_name,
                "metadata": {"contract_id": "grid-supervised-v1"}}
    return validate_dataset_artifact("grid-supervised-v1", artifact, parameters).to_dict()


def test_cnn_preflight_records_axes_and_does_not_claim_semantic_validation(tmp_path):
    report = _preflight(tmp_path, _parameters())

    assert report["valid"] is True
    assert report["observed"]["split_samples"] == {"train": 6, "validation": 4, "test": 4}
    assert report["observed"]["members"]["train_grids"] == {
        "shape": [6, 2, 4, 6], "runtime_dtype": "float32",
    }
    assert report["artifact_checksum"].startswith("sha256:")
    assert report["findings"][0]["code"] == "DATASET_GRID_SEMANTICS_UNVERIFIED"
    assert report["findings"][0]["severity"] == "warning"


def test_cnn_preflight_quality_only_pass_explicitly_warns_missing_model_context(tmp_path):
    report = _preflight(tmp_path, None)

    assert report["valid"] is True
    assert {item["field"] for item in report["findings"] if item["category"] == "training_fit"} == {
        "parameters.input_variables", "parameters.output_variables",
        "parameters.grid_height", "parameters.grid_width",
    }


def test_cnn_preflight_accepts_the_supported_npz_mime_alias(tmp_path):
    assert _preflight(tmp_path, _parameters(), format_name="application/x-npz")["valid"] is True


@pytest.mark.parametrize("problem", ["overflow", "binding", "mime"])
def test_cnn_preflight_rejects_same_invalid_data_and_bindings_as_loader(tmp_path, problem):
    arrays, parameters, format_name = _arrays(), _parameters(), "npz"
    if problem == "overflow":
        arrays["test_targets"][0, 0] = 1e100
        expected = "DATASET_VALUE_OUT_OF_RANGE"
    elif problem == "binding":
        parameters["grid_width"] = 4
        expected = "TRAINING_GRID_WIDTH_MISMATCH"
    else:
        format_name = "application/npz"
        expected = "DATASET_FORMAT_MISMATCH"

    report = _preflight(tmp_path, parameters, arrays, format_name)

    assert report["valid"] is False
    assert expected in {item["code"] for item in report["findings"]}


def test_cnn_sample_generator_is_repeatable_and_has_no_precision_acceptance_claim(tmp_path):
    from scripts.generate_minimal_cnn_dataset import generate

    first = generate(tmp_path / "first")
    second = generate(tmp_path / "second")
    assert first["dataset"].read_bytes() == second["dataset"].read_bytes()
    request = json.loads(first["request"].read_text(encoding="utf-8"))
    manifest = json.loads(first["manifest"].read_text(encoding="utf-8"))
    report = json.loads(first["validation"].read_text(encoding="utf-8"))
    assert manifest["split_samples"] == {"train": 24, "validation": 8, "test": 8}
    assert request["recipe_snapshot"]["graph_id"] == "cnn-grid-regression-v1"
    assert request["acceptance_criteria"] == {}
    assert request["requested_delivery_format"] == "onnx"
    assert not request.get("overrides")
    metadata = request["data_bindings"]["cnn.training_data"]["metadata"]
    assert metadata["variable_units"] == manifest["variables"]["variable_units"]
    assert metadata["dataset_version"] == "v1"
    assert report["valid"] and report["summary"]["warning_count"] == 1
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    data = load_cnn_dataset(first["dataset"], parameters)
    for split in ("train", "validation", "test"):
        grids, targets = getattr(data, split + "_grids"), getattr(data, split + "_targets")
        expected = grids.mean(axis=(2, 3), dtype=np.float64).astype(np.float32)
        np.testing.assert_array_equal(targets, expected)


@pytest.mark.parametrize("seed", [True, False, -1, 2**32, 42.0, "42", None])
def test_cnn_sample_generator_rejects_invalid_seed_before_creating_files(tmp_path, seed):
    from scripts.generate_minimal_cnn_dataset import generate

    destination = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="seed"):
        generate(destination, seed=seed)
    assert not destination.exists()


def test_cnn_dataset_schemas_advertise_npz_and_input_output_bindings():
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "contracts/dataset-version.schema.json").read_text(encoding="utf-8"))
    condition = next(branch for branch in schema["allOf"] if branch["if"]["properties"].get(
        "contract_id", {}
    ).get("const") == "grid-supervised-v1")
    properties = condition["then"]["properties"]
    assert properties["artifact"]["properties"]["format"]["const"] == "npz"
    assert set(properties["variables"]["required"]) == {"inputs", "outputs", "variable_units"}
    report_schema = json.loads((root / "contracts/dataset-validation-report.schema.json")
                               .read_text(encoding="utf-8"))
    for value in (schema, report_schema):
        assert "grid-supervised-v1" in value["properties"]["contract_id"]["enum"]
