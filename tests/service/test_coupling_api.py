import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as connection:
        yield connection


def conservation(**changes):
    body = {
        "areas": [2.0, 3.0], "mass_flux": [1.0, 1.0],
        "enthalpy": [300000.0, 300000.0],
        "target_mass_flow": 10.0, "target_enthalpy": 350000.0,
    }
    return dict(body, **changes)


def time_request(**changes):
    body = {
        "source_times": [0.0, 1.0, 2.0, 3.0, 4.0],
        "values": [[2.0, 4.0]] * 5,
        "target_times": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
    }
    return dict(body, **changes)


def test_conservation_uses_absolute_area_and_does_not_create_jobs(client):
    before = client.get("/jobs").json()
    response = client.post("/coupling/conservation", json=conservation())
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == "corrected"
    assert result["mass_flux"] == pytest.approx([2.0, 2.0])
    assert result["actual_mass_flow"] == pytest.approx(10.0)
    assert result["actual_enthalpy"] == pytest.approx(350000.0)
    assert result["mass_residual_after"] < 1e-12
    assert result["energy_residual_after"] < 1e-12
    assert client.get("/jobs").json() == before


def test_conservation_reports_final_clipped_residual(client):
    result = client.post("/coupling/conservation", json=conservation(
        target_enthalpy=300000.0, lower_enthalpy=[400000.0, 400000.0],
    )).json()
    assert result["action"] == "recompute"
    assert "enthalpy_target_not_met" in result["reasons"]
    assert result["energy_residual_after"] == pytest.approx(1 / 3)
    assert result["actual_enthalpy"] == pytest.approx(400000)
    assert result["clipped_count"] == 2


def test_small_positive_flow_uses_true_mean_enthalpy(client):
    response = client.post("/coupling/conservation", json=conservation(
        areas=[10, 10], mass_flux=[1e-13, 1e-13], enthalpy=[300000, 300000],
        target_mass_flow=2e-12, target_enthalpy=30000,
    ))
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == "corrected"
    assert result["energy_corrected"] is True
    assert result["energy_residual_before"] == pytest.approx(9.0)
    assert result["enthalpy"] == pytest.approx([30000, 30000])
    assert result["actual_enthalpy"] == pytest.approx(30000)
    assert result["energy_residual_after"] == pytest.approx(0, abs=1e-12)


def test_small_flow_lower_bound_conflict_reports_true_final_residual(client):
    response = client.post("/coupling/conservation", json=conservation(
        areas=[10, 30], mass_flux=[1e-13, 1e-13], enthalpy=[200000, 400000],
        target_mass_flow=4e-12, target_enthalpy=30000, lower_enthalpy=[0, 0],
    ))
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == "recompute"
    assert "enthalpy_target_not_met" in result["reasons"]
    assert result["enthalpy"] == pytest.approx([0, 80000])
    assert result["actual_enthalpy"] == pytest.approx(60000)
    assert result["energy_residual_after"] == pytest.approx(1.0)


def test_zero_flux_does_not_claim_success(client):
    result = client.post("/coupling/conservation", json=conservation(mass_flux=[0, 0])).json()
    assert result["action"] == "recompute"
    assert result["mass_corrected"] is False
    assert result["actual_enthalpy"] is None
    assert result["energy_residual_after"] is None
    assert "mass_target_not_met" in result["reasons"]
    assert "zero_flow_energy_undefined" in result["reasons"]


def test_mach_mismatch_requires_recompute(client):
    result = client.post("/coupling/conservation", json=conservation(mach_pred=0.8, mach_reference=0.5)).json()
    assert result["action"] == "recompute"
    assert "mach_mismatch" in result["reasons"]


@pytest.mark.parametrize("changes,field", [
    ({"areas": [0, 1]}, "areas"),
    ({"areas": []}, "areas"),
    ({"areas": [1e13, 1]}, "areas"),
    ({"mass_flux": [-1, 1]}, "mass_flux"),
    ({"mass_flux": [1]}, "mass_flux"),
    ({"lower_enthalpy": [1]}, "lower_enthalpy"),
    ({"target_mass_flow": -1}, "target_mass_flow"),
    ({"mass_tol": 0}, "mass_tol"),
    ({"mach_pred": 1}, "mach_reference"),
])
def test_invalid_conservation_inputs_have_stable_errors(client, changes, field):
    response = client.post("/coupling/conservation", json=conservation(**changes))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "COUPLING_INPUT_INVALID"
    assert response.json()["error"]["location"]["field"] == field


@pytest.mark.parametrize("changes", [{"enthalpy": [float("nan"), 1]}, {"target_enthalpy": float("inf")}])
def test_nonfinite_numeric_inputs_return_json_error(client, changes):
    response = client.post("/coupling/conservation", content=json.dumps(conservation(**changes)),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "COUPLING_INPUT_INVALID"


def test_unknown_fields_not_silently_ignored_or_echoed(client):
    response = client.post("/coupling/conservation", content=json.dumps(conservation(device=float("nan"))),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
    assert "NaN" not in response.text


def test_redistribution_normalizes_ratios_and_checks_nonnegative_result(client):
    body = {"flows": [2, 3], "ratios": [1, 3], "target_total": 9}
    result = client.post("/coupling/redistribute", json=body).json()
    assert result["flows"] == pytest.approx([3, 6])
    assert result["action"] == "corrected"
    body.update(flows=[1, 9], ratios=[1, 0], target_total=0)
    result = client.post("/coupling/redistribute", json=body).json()
    assert result["action"] == "recompute"
    assert result["flows"] == [1, 9]
    assert "negative_flow_candidate" in result["reasons"]


def test_redistribution_rejects_zero_weights(client):
    response = client.post("/coupling/redistribute", json={"flows": [1, 2], "ratios": [0, 0], "target_total": 4})
    assert response.status_code == 422
    assert response.json()["error"]["location"]["field"] == "ratios"


def test_time_alignment_multichannel_integrals(client):
    response = client.post("/coupling/time-align", json=time_request())
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == "direct"
    assert result["values"] == [[2, 4]] * 6
    assert result["source_integrals"] == pytest.approx([8, 16])
    assert result["result_integrals"] == pytest.approx([8, 16])


def test_time_alignment_nonconservative_subwindow(client):
    result = client.post("/coupling/time-align", json=time_request(
        target_times=[1, 2, 3], conservative=False,
    )).json()
    assert result["action"] == "direct"
    assert result["cons_residual_after"] is None
    assert result["source_integrals"] is None


@pytest.mark.parametrize("changes,field", [
    ({"source_times": [0, 1]}, "source_times"),
    ({"source_times": [0, 1, 1, 3, 4]}, "source_times"),
    ({"target_times": [0, 3, 2, 4]}, "target_times"),
    ({"target_times": [-1, 4]}, "target_times"),
    ({"target_times": [1, 4]}, "target_times"),
    ({"values": [[1], [1, 2]]}, "values"),
    ({"values": [[1]] * 4}, "values"),
    ({"values": [[1] * 33] * 5}, "values"),
    ({"tol_direct": 0.1, "tol_scale": 0.01}, "tol_scale"),
])
def test_invalid_time_alignment_inputs(client, changes, field):
    response = client.post("/coupling/time-align", json=time_request(**changes))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "COUPLING_INPUT_INVALID"
    assert response.json()["error"]["location"]["field"] == field


def test_time_alignment_recompute_does_not_pretend_to_run_solver(client):
    result = client.post("/coupling/time-align", json={
        "source_times": [0, 0.5, 1], "values": [[0], [1], [0]],
        "target_times": [0, 0.25, 0.5, 0.75, 1],
        "tol_direct": 1e-4, "tol_scale": 1e-4,
    }).json()
    assert result["action"] == "recompute"
    assert result["cons_residual_after"] >= 1e-4
    assert "job_id" not in result


def test_zero_channel_does_not_block_other_channel_correction(client):
    response = client.post("/coupling/time-align", json={
        "source_times": [i / 8 for i in range(9)],
        "values": [[math.exp(i / 8), 0.0] for i in range(9)],
        "target_times": [i / 6 for i in range(7)],
        "tol_direct": 1e-6, "tol_scale": 1.0,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == "scaled"
    assert result["reasons"] == []
    assert [row[1] for row in result["values"]] == [0.0] * 7
    assert result["result_integrals"] == pytest.approx([1.7205185921643018, 0.0])
    assert result["cons_residual_after"] < 1e-6


def test_nonzero_channel_within_tolerance_is_not_rescaled(client):
    request = {
        "source_times": [i / 8 for i in range(9)],
        "values": [[math.exp(i / 8), 1 + 1e-7 * math.exp(i / 8)] for i in range(9)],
        "target_times": [i / 6 for i in range(7)],
        "tol_direct": 1e-6, "tol_scale": 1.0,
    }
    plain = client.post("/coupling/time-align", json=dict(request, conservative=False))
    corrected = client.post("/coupling/time-align", json=request)
    assert plain.status_code == corrected.status_code == 200
    result = corrected.json()
    assert result["action"] == "scaled"
    assert [row[1] for row in result["values"]] == [row[1] for row in plain.json()["values"]]
    assert result["cons_residual_after"] < 1e-6


@pytest.mark.parametrize("values,action", [
    ([[0.0], [0.0], [0.0]], "direct"),
    ([[0.0], [1.0], [0.0]], "recompute"),
])
def test_zero_destination_integral_is_only_accepted_if_already_conserved(client, values, action):
    response = client.post("/coupling/time-align", json={
        "source_times": [0, 0.5, 1], "values": values, "target_times": [0, 1],
        "tol_direct": 1e-6, "tol_scale": 1.0,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["action"] == action
    assert result["values"] == [[0.0], [0.0]]
    assert result["result_integrals"] == [0.0]


def test_time_alignment_scaled_result_passes_final_integral_check(client):
    result = client.post("/coupling/time-align", json={
        "source_times": [i / 8 for i in range(9)],
        "values": [[math.exp(i / 8)] for i in range(9)],
        "target_times": [i / 6 for i in range(7)],
        "tol_direct": 1e-6, "tol_scale": 1.0,
    }).json()
    assert result["action"] == "scaled"
    assert result["cons_residual_before"] > 1e-6
    assert result["cons_residual_after"] < 1e-6


@pytest.mark.parametrize("field", ["values", "target_times"])
def test_time_alignment_total_element_limit(client, field):
    count = 2049
    request = {
        "source_times": [0, 1, count - 1], "values": [[1] * 32] * 3,
        "target_times": [0, count - 1],
    }
    if field == "values":
        request.update(source_times=list(range(count)), values=[[1] * 32] * count)
    else:
        request["target_times"] = list(range(count))
    response = client.post("/coupling/time-align", json=request)
    assert response.status_code == 422
    assert response.json()["error"]["location"]["field"] == field


def test_checked_in_api_examples(client):
    from scripts.verify_coupling_api import verify

    def request(method, path, body):
        response = client.request(method, path, json=body)
        response.raise_for_status()
        return response.json()

    result = verify(request, Path(__file__).resolve().parents[2] / "sample_data/coupling_api/cases.json")
    assert result["passed"]
    assert len(result["cases"]) == 4


def test_degenerate_akima_input_has_stable_numerical_error(client):
    response = client.post("/coupling/time-align", json={
        "source_times": [0, 1e-310, 2e-310], "values": [[0], [1], [0]],
        "target_times": [0, 1e-310, 2e-310],
    })
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "COUPLING_NUMERICAL_FAILURE"


def test_openapi_describes_all_coupling_fields_and_errors(client):
    schema = client.get("/openapi.json").json()
    for path in ("conservation", "redistribute", "time-align"):
        endpoint = schema["paths"][f"/coupling/{path}"]["post"]
        assert "422" in endpoint["responses"]
    for name, model in schema["components"]["schemas"].items():
        if name.startswith(("Conservation", "Redistribution", "TimeAlignment")):
            assert all(field.get("description") for field in model["properties"].values())
