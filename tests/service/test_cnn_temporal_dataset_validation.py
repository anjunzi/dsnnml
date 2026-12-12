"""Generic/specialized data previews share bounded bytes and never train."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_geometry import AXIS_FIELDS
from dsnnml.service.app import create_app
from dsnnml.service.dataset_validation import validate_dataset_artifact
from scripts.generate_cnn_nd_samples import SHAPES, temporal_arrays

CONTRACT = "cnn-grid-sequence-v1"


def request(tmp_path, dimension=2):
    path = tmp_path / "sequence.npz"
    np.savez_compressed(path, **temporal_arrays(dimension))
    parameters = {"spatial_dimension": dimension, **dict(zip(AXIS_FIELDS[dimension], SHAPES[dimension])),
        "input_variables": ["temperature", "pressure"], "target_variables": ["next_temperature"],
        "sequence_length": 2, "sample_period_seconds": .5}
    artifact = ArtifactRef.from_local_file("preview-data", path, kind="dataset", format="npz", version="1",
        metadata={"contract_id": CONTRACT, "input_variables": parameters["input_variables"],
                  "target_variables": parameters["target_variables"]}).to_dict()
    return {"contract_id": CONTRACT, "artifact": copy.deepcopy(artifact), "parameters": parameters}


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_public_catalog_and_generic_preview_match_specialized_without_jobs(tmp_path, dimension, monkeypatch):
    import dsnnml.service.dataset_validation as validation
    payload = request(tmp_path, dimension)
    before = (tmp_path / "sequence.npz").read_bytes()
    monkeypatch.setattr(validation, "_sha256", lambda *a: pytest.fail("unbounded generic hash used"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        catalog = client.get("/capabilities/dataset-contracts").json()["contracts"]
        documented = json.loads((Path(__file__).parents[2] / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
        assert catalog == documented["contracts"]
        assert len({row["contract_id"] for row in catalog}) == len(catalog)
        row = next(row for row in catalog if row["contract_id"] == CONTRACT)
        assert set(row["required_members"]) == {"grids", "targets", "times", "trajectory_ids", "split"}
        generic = client.post("/datasets/validate", json=payload)
        specialized = client.post("/component-features/cnn/temporal-data/validate",
            json={key: payload[key] for key in ("artifact", "parameters")})
        assert generic.status_code == specialized.status_code == 200
        result = generic.json()
        assert result["valid"] and specialized.json()["valid"]
        assert result["observed"] == specialized.json()["report"]
        assert result["artifact_checksum"] == "sha256:" + hashlib.sha256(before).hexdigest()
        assert result["observed"]["window_counts"] == {"train": 6, "validation": 3, "test": 3}
        assert result["summary"]["warning_count"] == 2
        assert not result["observed"]["encoder_data_independence_verified"]
        assert client.get("/jobs").json()["jobs"] == []
        assert CONTRACT in client.get("/openapi.json").json()["components"]["schemas"]["DatasetValidationRequest"]["properties"]["contract_id"]["enum"]
    assert (tmp_path / "sequence.npz").read_bytes() == before


@pytest.mark.parametrize("fault", ["checksum", "no_checksum", "version", "contract", "axes", "format", "kind", "remote", "missing_parameters", "bad_window", "corrupt_zip"])
def test_generic_preflight_fails_closed(tmp_path, fault):
    payload = request(tmp_path)
    artifact = payload["artifact"]
    if fault == "checksum":
        artifact["checksum"] = "sha256:" + "0" * 64
    elif fault == "no_checksum":
        artifact.pop("checksum")
    elif fault == "version":
        artifact["version"] = ""
    elif fault == "contract":
        artifact["metadata"]["contract_id"] = "grid-supervised-v1"
    elif fault == "axes":
        artifact["metadata"]["input_variables"].reverse()
    elif fault in {"format", "kind"}:
        artifact[fault] = "parquet" if fault == "format" else "model"
    elif fault == "remote":
        artifact["uri"] = "https://example.invalid/no-download.npz"
    elif fault == "missing_parameters":
        payload["parameters"] = {}
    elif fault == "bad_window":
        payload["parameters"]["sequence_length"] = True
    else:
        path = tmp_path / "sequence.npz"
        path.write_bytes(b"not a zip")
        artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    result = validate_dataset_artifact(**{ "contract_id": CONTRACT, "artifact_value": artifact,
                                          "parameters": payload["parameters"]}).to_dict()
    assert not result["valid"] and result["summary"]["issue_count"] >= 1
    assert result["artifact_checksum"] == ""
    if fault in {"missing_parameters", "bad_window"}:
        assert result["findings"][0]["category"] == "training_fit"


def test_one_bounded_file_read_and_no_generic_checksum_pass(tmp_path, monkeypatch):
    payload = request(tmp_path)
    target = tmp_path / "sequence.npz"
    reads = []
    original = Path.open
    def track(path, *args, **kwargs):
        if plain_path(path) == target:
            reads.append(args[0] if args else kwargs.get("mode", "r"))
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", track)
    assert validate_dataset_artifact(CONTRACT, payload["artifact"], payload["parameters"]).valid
    assert reads == ["rb"]


def test_missing_temporal_axes_cannot_be_accepted_as_quality_only(tmp_path):
    payload = request(tmp_path, 3)
    params = copy.deepcopy(payload["parameters"])
    params.pop("grid_depth")
    result = validate_dataset_artifact(CONTRACT, payload["artifact"], params)
    assert not result.valid and result.findings[0].category == "training_fit"


def test_oversized_file_rejected_before_open_without_large_allocation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    payload = request(tmp_path)
    target = tmp_path / "sequence.npz"
    original_stat, original_open = Path.stat, Path.open
    def oversized(path, *args, **kwargs):
        actual = original_stat(path, *args, **kwargs)
        if plain_path(path) == target:
            return SimpleNamespace(st_mode=actual.st_mode, st_size=64 * 1024 * 1024 + 1)
        return actual
    def unopened(path, *args, **kwargs):
        if plain_path(path) == target:
            pytest.fail("oversized dataset was opened")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", oversized)
    monkeypatch.setattr(Path, "open", unopened)
    assert not validate_dataset_artifact(CONTRACT, payload["artifact"], payload["parameters"]).valid
