import copy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.coverage_parquet import evaluate_parquet_coverage
from dsnnml.service.sensitivity_source import _digest


def request(tmp_path, table=None):
    path = tmp_path / "timeseries.parquet"
    table = table if table is not None else pa.table({"time": [3, 1, 2, 0], "0": [30., 20., 10., 0.], "1": [3., 1., 2., 0.]})
    pq.write_table(table, path, row_group_size=2)
    artifact = ArtifactRef.from_local_file("series", path, kind="dataset", format="parquet",
                                         metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    return dict(artifact=artifact, columns=["1", "0"], row_start=1, row_stop=3,
                parameters=dict(bounds=[[0, 2], [0, 20]], input_names=["x", "y"], input_units=["1", "1"], n_bins=2))


def test_physical_order_column_order_and_report_reopen(tmp_path):
    value = request(tmp_path)
    original = copy.deepcopy(value)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/coverage/parquet/evaluate", json=value)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["source"]["columns"] == ["1", "0"]
        assert all(type(v) is str for v in result["source"]["columns"])
        assert result["source"]["member"] == "physical_rows" and result["source"]["source_shape"] == [4, 3]
        direct = client.post("/coverage/evaluate", json={**value["parameters"], "samples": [[1, 20], [2, 10]]}).json()
        assert result["coverage"]["report"] == direct["report"]
        assert result["report_sha256"] == _digest({k: v for k, v in result.items() if k != "report_sha256"})
        saved = client.post("/coverage/parquet/reports", json=value)
        assert saved.status_code == 201, saved.text
        saved = saved.json()
        assert saved["report_id"] == result["report_sha256"]
        assert client.get("/jobs").json()["jobs"] == []
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("ParquetCoverageMetadata", "ParquetCoverageArtifact", "ParquetCoverageRequest"):
            assert all(p.get("description") for p in schemas[name]["properties"].values())
    assert value == original
    (tmp_path / "timeseries.parquet").unlink()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(saved["download_url"]).json() == result


@pytest.mark.parametrize("column", [[None, 1., 2., 3.], [float("nan"), 1, 2, 3],
                                   [1e100, 1, 2, 3], ["a", "b", "c", "d"], [True, False, True, False]])
def test_bad_selected_column_rejected_even_outside_requested_rows(tmp_path, column):
    value = request(tmp_path, pa.table({"1": column, "0": [1., 2., 3., 4.]}))
    with pytest.raises(ValueError):
        evaluate_parquet_coverage(**value)


@pytest.mark.parametrize("change", [dict(columns=["missing"]), dict(columns=["1", "1"]),
                                   dict(columns=[1]), dict(row_start=3, row_stop=2), dict(row_stop=5)])
def test_invalid_selection_http(tmp_path, change):
    value = request(tmp_path)
    value.update(change)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/coverage/parquet/evaluate", json=value).status_code == 422


def test_oversized_footer_and_tamper_rejected(tmp_path):
    value = request(tmp_path)
    path = tmp_path / "timeseries.parquet"
    path.write_bytes(b"PAR1" + b"fake" + (999999).to_bytes(4, "little") + b"PAR1")
    with pytest.raises(ValueError):
        evaluate_parquet_coverage(**value)
    value["artifact"] = ArtifactRef.from_local_file("bad", path, kind="dataset", format="parquet",
        metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    with pytest.raises(ValueError, match="footer"):
        evaluate_parquet_coverage(**value)


def test_changed_source_during_analysis_rejected(tmp_path, monkeypatch):
    from dsnnml.service import coverage_parquet

    value = request(tmp_path)
    original = coverage_parquet.coverage_report
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        (tmp_path / "timeseries.parquet").write_bytes(b"changed")
        return result
    monkeypatch.setattr(coverage_parquet, "coverage_report", changed)
    with pytest.raises(ValueError):
        evaluate_parquet_coverage(**value)
