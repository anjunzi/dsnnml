import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def request():
    return dict(samples=[[0, 0], [1, 1], [-1, 0]], bounds=[[0, 1], [0, 1]],
                input_names=["温度", "压力"], input_units=["1", "1"], n_bins=2)


def test_report_excludes_entire_outside_rows_without_training(tmp_path):
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        response = client.post("/coverage/evaluate", json=request())
        assert response.status_code == 200, response.text
        result = response.json()
        assert type(result["created_jobs"]) is int
        assert result["submitted_rows"] == 3 and result["included_rows"] == 2
        assert result["excluded_rows"] == 1 and result["outside_rows_per_input"] == [1, 0]
        assert result["report"]["marginal_coverage"] == 1
        assert result["report"]["pairwise_coverage"] == .5
        assert result["report"]["boundary_coverage"] == 1
        assert result["created_jobs"] == 0 and not result["persisted"]
        assert not result["physical_semantics_verified"] and not result["training_performed"]
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.sensitivity_tasks is None
        schema = client.get("/openapi.json").json()
        for name in ("CoverageRequest", "CoverageResponse", "CoverageMetrics", "DimensionCoverage"):
            assert all(v.get("description") for v in schema["components"]["schemas"][name]["properties"].values())


@pytest.mark.parametrize("samples,expected", [([[-1], [2]], 0), ([[0], [1]], 1)])
def test_boundary_coverage_never_clamps_outliers(tmp_path, samples, expected):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        value = dict(samples=samples, bounds=[[0, 1]], input_names=["x"], input_units=["1"], n_bins=2)
        result = client.post("/coverage/evaluate", json=value).json()
        assert result["report"]["boundary_coverage"] == expected
        assert result["report"]["marginal_coverage"] == expected
        assert result["report"]["pairwise_coverage"] == expected


@pytest.mark.parametrize("change", [
    {"samples": []}, {"samples": [[True, 0]]}, {"samples": [[0]]},
    {"samples": [[0, 0]] * 4097}, {"bounds": [[1, 0], [0, 1]]},
    {"bounds": [[0, 0], [0, 1]]}, {"n_bins": True}, {"n_bins": 65},
    {"boundary_band": 0}, {"input_names": ["x", "x"]}, {"input_units": ["", "1"]},
    {"path": "private.npz"}, {"samples": [[10**400, 0]]},
])
def test_bad_requests_rejected(tmp_path, change):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        value = request()
        value.update(change)
        response = client.post("/coverage/evaluate", json=value)
        assert response.status_code == 422, response.text


def test_small_physical_ranges_and_input_immutability():
    from dsnnml.analysis.coverage_report import coverage_report

    value = dict(samples=[[0], [1e-15]], bounds=[[0, 1e-15]],
                 input_names=["x"], input_units=["m"], n_bins=4)
    original = copy.deepcopy(value)
    report = coverage_report(**value)
    assert value == original
    assert report["report"]["boundary_coverage"] == 1
    assert report["report"]["marginal_coverage"] == .5
    assert report["report"]["dims"][0]["empty_bins"][0] == pytest.approx([2.5e-16, 5e-16], abs=1e-30)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_internal_input_rejected(invalid):
    from dsnnml.analysis.coverage_report import coverage_report

    value = request()
    value["samples"][0][0] = invalid
    with pytest.raises(ValueError, match="finite"):
        coverage_report(**value)
