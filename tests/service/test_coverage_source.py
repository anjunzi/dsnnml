import copy
import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.coverage_source import evaluate_coverage_source
from dsnnml.service.sensitivity_source import _digest


def request(tmp_path, contract="annulus-field-pairs-v1", **arrays):
    values = dict(conditions=np.array([[0., 1.], [.5, .5], [1., 0.], [2., 0.]]))
    if contract == "annulus-field-pairs-v1":
        values["fields"] = np.zeros((4, 2))
    else:
        values.update(coarse_fields=np.zeros((4, 2)), dense_fields=np.zeros((4, 3)),
                      coarse_coords=np.zeros((2, 2)), dense_coords=np.zeros((3, 2)))
    values.update(arrays)
    path = tmp_path / "source.npz"
    np.savez(path, **values)
    return dict(artifact=ArtifactRef.from_local_file("source", path, kind="dataset", format="npz",
                metadata={"contract_id": contract}).to_dict(), columns=[1, 0], row_start=1, row_stop=4,
                parameters=dict(bounds=[[0, 1], [0, 1]], input_names=["b", "a"], input_units=["1", "1"], n_bins=2))


@pytest.mark.parametrize("contract", ["annulus-field-pairs-v1", "temporal-field-surrogate-v1"])
def test_actual_file_selected_rows_http(tmp_path, contract):
    value = request(tmp_path, contract)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/coverage/sources/evaluate", json=value)
        assert response.status_code == 200, response.text
        result = response.json()
        assert type(result["created_jobs"]) is int and type(result["coverage"]["created_jobs"]) is int
        assert result["source"]["columns"] == [1, 0]
        assert result["source"]["source_shape"] == [4, 2]
        assert result["coverage"]["submitted_rows"] == 3
        assert result["coverage"]["excluded_rows"] == 1
        assert result["coverage"]["outside_rows_per_input"] == [0, 1]
        assert result["report_sha256"] == _digest({k: v for k, v in result.items() if k != "report_sha256"})
        assert not result["training_split_verified"] and not result["dataset_contract_verified"]
        assert "uri" not in result["source"] and not result["persisted"]
        assert client.get("/jobs").json()["jobs"] == []
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("CoverageParameters", "CoverageArtifact", "CoverageSourceMetadata", "CoverageSourceRequest", "CoverageSourceEvidence", "CoverageSourceResponse"):
            assert all(prop.get("description") for prop in schemas[name]["properties"].values())


@pytest.mark.parametrize("change", [dict(columns=[0, 0]), dict(columns=[2]), dict(columns=[True]),
                                   dict(row_start=-1), dict(row_stop=5), dict(row_stop=1)])
def test_invalid_selection(tmp_path, change):
    value = request(tmp_path)
    value.update(change)
    with pytest.raises(ValueError):
        evaluate_coverage_source(**value)


@pytest.mark.parametrize("arrays", [dict(fields=np.zeros((3, 2))), dict(conditions=np.array([[object()]], dtype=object)),
                                   dict(conditions=np.array([[float("nan"), 1]])), dict(extra=np.zeros((1, 1)))])
def test_bad_npz_content(tmp_path, arrays):
    value = request(tmp_path, **arrays)
    with pytest.raises(ValueError):
        evaluate_coverage_source(**value)


def test_tamper_and_remote_fail_without_path_disclosure(tmp_path):
    value = request(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for uri in ("https://example.invalid/source.npz", "//server/source.npz", "relative.npz"):
            changed = copy.deepcopy(value)
            changed["artifact"]["uri"] = uri
            response = client.post("/coverage/sources/evaluate", json=changed)
            assert response.status_code == 422 and uri not in response.text
        (tmp_path / "source.npz").write_bytes(b"changed")
        assert client.post("/coverage/sources/evaluate", json=value).status_code == 422


def test_change_during_analysis_rejected(tmp_path, monkeypatch):
    from dsnnml.service import coverage_source

    value = request(tmp_path)
    original = coverage_source.coverage_report
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        (tmp_path / "source.npz").write_bytes(b"changed")
        return result
    monkeypatch.setattr(coverage_source, "coverage_report", changed)
    with pytest.raises(ValueError):
        evaluate_coverage_source(**value)


def test_compressed_archive_rejected(tmp_path):
    value = request(tmp_path)
    path = tmp_path / "source.npz"
    np.savez_compressed(path, conditions=np.zeros((4, 2)), fields=np.zeros((4, 2)))
    value["artifact"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        evaluate_coverage_source(**value)


def test_analysis_receipts_preserve_integer_zero():
    from dsnnml.service.sensitivity_api import SensitivityReportRef

    result = SensitivityReportRef(report_id="a" * 64, created_jobs=0, download_url="/report").model_dump()
    assert type(result["created_jobs"]) is int
    with pytest.raises(ValueError):
        SensitivityReportRef(report_id="a" * 64, created_jobs=False, download_url="/report")
