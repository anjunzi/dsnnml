"""One-epoch tiny CPU CNNs test real delivery -> automatic acceptance -> HTTP."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _dataset, _request, _wait


@pytest.mark.parametrize("scenario", ["constant_r2", "zero_mape", "optional_mape", "valid"])
def test_actual_card_eligibility_controls_acceptance_without_failing_training(tmp_path, scenario):
    data = tmp_path / "data.npz"
    arrays = _dataset(data)
    if scenario == "constant_r2":
        arrays["test_targets"][:, 0] = 123.
    if scenario in {"zero_mape", "optional_mape"}:
        arrays["test_targets"][0, 0] = 0.
    np.savez_compressed(data, **arrays)
    body = _request(data)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    r2 = dict(criterion_id="r2", metric="r2", operator="gte", threshold=-1e30,
              scope="end_to_end", unit="1", required=True)
    mape = dict(criterion_id="mape", metric="mape", operator="lte", threshold=1e30,
                scope="end_to_end", unit="1", required=True)
    body["acceptance_criteria"] = ([mape] if scenario == "zero_mape" else
                                   [r2, {**mape, "required": False}] if scenario == "optional_mape" else [r2])
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        catalog = client.get("/capabilities/acceptance-metrics").json()
        assert next(v for v in catalog["metrics"] if v["metric"] == "r2")["requires_metric_validity"] is True
        accepted = client.post("/production-orders", json=body)
        assert accepted.status_code == 202, accepted.text
        job = accepted.json()["job_id"]
        final = _wait(client, job)
        assert final["status"] == "succeeded", final.get("error")
        card = client.get(f"/jobs/{job}/card").json()
        validity = card["evaluation"]["metric_validity"]
        evidence = validity["per_variable"]["pressure_mean"]
        assert evidence["sample_count"] == 4
        assert evidence["target_constant"] is (scenario == "constant_r2")
        assert evidence["zero_target_count"] == (1 if "mape" in scenario else 0)
        acceptance = card["acceptance"]
        if scenario in {"constant_r2", "zero_mape"}:
            assert acceptance["status"] == "error" and not acceptance["publishable"]
            assert acceptance["criteria"][0]["reason"] == "metric_invalid_constituent"
        else:
            assert acceptance["status"] == "passed" and acceptance["publishable"]
        assert acceptance["optional_warning_count"] == (1 if scenario == "optional_mape" else 0)
        assert final["acceptance_status"] == acceptance["status"]
        saved = (jobs / job / "card.json").read_bytes()
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        reopened = client.get(f"/jobs/{job}/card")
        assert reopened.status_code == 200
        assert reopened.json()["evaluation"]["metric_validity"] == validity
        assert reopened.json()["acceptance"] == acceptance
    assert (jobs / job / "card.json").read_bytes() == saved
    assert json.loads(saved)["evaluation"]["metric_validity"] == validity
