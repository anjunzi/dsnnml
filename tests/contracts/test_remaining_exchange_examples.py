"""Use the complete JSON Schema validator for published exchange examples."""

import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pytest
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "contracts"


def read(path):
    return json.loads(path.read_bytes())


def validator(name):
    schema = read(CONTRACTS / name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@pytest.mark.parametrize("path", sorted((CONTRACTS / "examples").glob("dataset-version.*.json")), ids=lambda p: p.name)
def test_all_shipped_dataset_versions_pass_full_schema(path):
    validator("dataset-version.schema.json").validate(read(path))


@pytest.mark.parametrize("field", ["version", "version_id"])
@pytest.mark.parametrize("value,accepted", [("v1-opaque-123", True), ("", False), (" \t\n", False)])
def test_draft_versions_require_non_whitespace_not_literal_backslash(field, value, accepted):
    example = read(CONTRACTS / "examples/object-storage-reference.draft.json")
    if field == "version_id":
        example["storage"][field] = value
    else:
        example[field] = value
    assert validator("object-storage-reference.draft.schema.json").is_valid(example) is accepted


def test_dimensionless_image_example_does_not_weaken_required_units():
    example = read(CONTRACTS / "examples/dataset-version.cifar100-train-subset-v1.json")
    schema = validator("dataset-version.schema.json")
    schema.validate(example)
    invalid = copy.deepcopy(example)
    invalid["variables"]["variable_units"] = {}
    assert not schema.is_valid(invalid)
    invalid = copy.deepcopy(example)
    invalid["artifact"]["format"] = "parquet"
    assert not schema.is_valid(invalid)


@pytest.mark.parametrize("count", [1, 2])
def test_identification_generator_binds_each_role_and_preserves_output(tmp_path, count):
    from dsnnml.domain.artifacts import ArtifactRef
    from examples.pod_identification_preflight.prepare_request import build_request

    destination = tmp_path / "new"
    request = build_request(destination, trajectories_per_role=count)
    before = {p.name: p.read_bytes() for p in destination.iterdir()}
    assert len(list(destination.glob("*.npz"))) == 1 + count * 2
    assert len(request["training"]) == len(request["evaluation"]) == count
    order = json.loads(before["production-order.json"])
    bindings = order["data_bindings"]
    assert len(bindings) == 1 + count * 2
    assert bindings["identify.basis"] == request["basis"]
    assert set(order["recipe_snapshot"]["nodes"][0]["input_ports"]) == {k.split(".")[1] for k in bindings}
    groups = []
    for role in ("training", "evaluation"):
        for index, ref in enumerate(request[role]):
            assert bindings["identify." + role + "_" + str(index)] == ref
            assert ref["metadata"]["role"] == role
            groups.append(ref["metadata"]["group_id"])
            with np.load(ArtifactRef.from_value(ref).local_path(), allow_pickle=False) as data:
                coefficients = data["states"][:, 0] - 3
                u = data["controls"][:, 0]
                np.testing.assert_allclose(coefficients[1:], .8 * coefficients[:-1] + .5 * u + .2)
                np.testing.assert_allclose(data["outputs"][:, 0], 2 * coefficients[:-1] + .4 * u + 7)
    assert len(groups) == len(set(groups))
    with pytest.raises(FileExistsError):
        build_request(destination, trajectories_per_role=count)
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == before


@pytest.mark.parametrize("count", [0, 3, True, 1.0, "2"])
def test_identification_invalid_count_has_no_output(tmp_path, count):
    from examples.pod_identification_preflight.prepare_request import build_request

    destination = tmp_path / "not-created"
    with pytest.raises(ValueError, match="one or two"):
        build_request(destination, trajectories_per_role=count)
    assert not destination.exists()


def test_shipped_image_uses_real_reader_without_training_or_uri_rewrite():
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.image_dataset import read_image_dataset

    source = ROOT / "sample_data/minimal_image_classifier"
    original_order = (source / "production_order.json").read_bytes()
    original_data = (source / "images.npz").read_bytes()
    ref = json.loads(original_order)["data_bindings"]["image.training_data"]
    assert ref["metadata"]["synthetic"] and not ref["metadata"]["source_provenance_verified"]
    ref["uri"] = (source / "images.npz").as_uri()  # in-memory host mapping only
    arrays, checksum, size = read_image_dataset(ArtifactRef.from_value(ref))
    assert size == len(original_data) == 30342
    assert checksum == "sha256:" + hashlib.sha256(original_data).hexdigest() == ref["checksum"]
    assert arrays["images"].shape == (1000, 3, 32, 32)
    assert np.bincount(arrays["split"]).tolist() == [800, 100, 100]
    assert (source / "production_order.json").read_bytes() == original_order
    assert (source / "images.npz").read_bytes() == original_data


def test_shipped_resnet_shape_request_matches_current_nonexecuting_inference():
    from dsnnml.domain.model_shapes import infer_model_shapes

    request = read(ROOT / "examples/api_integration/resnet18_model_shape_request.json")
    report = infer_model_shapes(**request)
    assert report["valid"]
    assert report["input_shapes"] == {"images": ["B", 3, 32, 32]}
    assert report["output_shapes"] == {"logits": ["B", 100]}


def test_historical_minio_manifest_identity_not_live_storage_approval():
    baseline = read(ROOT / "sample_data/MINIO_SAMPLE_BASELINE.json")
    files = baseline["files"]
    assert baseline["file_count"] == len(files) == 107
    assert sum(row["size_bytes"] for row in files) == baseline["total_bytes"]
    assert len({row["path"] for row in files}) == len(files)
    assert not any(baseline[key] for key in ("training_executed", "algorithm_s3_admission_granted", "production_approved"))
    rows = [{k: row[k] for k in ("path", "size_bytes", "sha256")} for row in files]
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == baseline["snapshot_sha256"]
    for row in files:
        uri = urlsplit(row["uri"])
        assert uri.scheme == "s3" and uri.netloc == baseline["bucket"]
        assert unquote(uri.path[1:]) == baseline["prefix"] + row["path"]
        assert parse_qs(uri.query) == {"versionId": [row["version_id"]]}
        assert row["version_id"] and row["version_id"] != "null"
