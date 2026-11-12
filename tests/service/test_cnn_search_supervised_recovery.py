"""Real CPU direct retry after a supervised hard exit; each candidate <= 2 epochs."""

import json
import os

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_exit_authority import owned_failure  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows supervised source first version")


def test_supervised_retry_resumes_batch_and_matches_continuous_fit(owned_failure, monkeypatch):  # noqa: F811
    client, manager, source_id = owned_failure
    source_root = manager._job_dir(source_id)
    before = {str(p): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
    order = manager.require_order_snapshot(source_id)
    monkeypatch.setattr(manager, "_runner", DefaultJobRunner())
    response = client.post(f"/jobs/{source_id}/retry", json={"idempotency_key": "supervised-retry"})
    assert response.status_code == 202, response.text
    retry_id = response.json()["job_id"]
    done = _wait(client, retry_id)
    assert done["status"] == "succeeded", done
    summary = done["summary"]
    assert summary["resume_source_job_id"] == source_id
    assert summary["resumed_candidate"]["resumed_from_batch"] == 1
    assert summary["resumed_candidate"]["resumed_from_epoch"] == 0
    assert summary["search_budget"]["reserved_epochs"] == 3
    assert summary["supervised_exit_recovery"]["source_job_id"] == source_id
    receipt = json.loads(next((source_root / "hpo").glob("*/supervised-exit.json")).read_bytes())
    assert summary["search_budget"]["prior_elapsed_seconds"] >= receipt["elapsed_seconds_upper_bound"]
    assert before == {str(p): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
    assert client.get(f"/jobs/{retry_id}/model").status_code == 200
    # Replaying an accepted key retrieves its Run, not a new recovery admission.
    receipt_path = next((source_root / "hpo").glob("*/supervised-exit.json"))
    saved_receipt = receipt_path.read_bytes()
    try:
        receipt_path.write_bytes(b"corrupt-after-acceptance")
        replay = client.post(f"/jobs/{source_id}/retry", json={"idempotency_key": "supervised-retry"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == retry_id
        preview = client.post(f"/jobs/{source_id}/retry/validate",
                              json={"idempotency_key": "supervised-retry"}).json()
        assert preview["eligible"] and preview["idempotent_replay"]
        assert preview["checkpoint_eligibility"] == "not_evaluated"
    finally:
        receipt_path.write_bytes(saved_receipt)
    baseline_request = dict(name="continuous comparison", recipe_snapshot=order["recipe_snapshot"],
        data_bindings=order["data_bindings"], requested_delivery_format="onnx", device="cpu",
        initialization_policy=order["initialization_policy"], delivery_options=order["delivery_options"])
    baseline = client.post("/production-orders", json=baseline_request)
    assert baseline.status_code == 202, baseline.text
    baseline_id = baseline.json()["job_id"]
    assert _wait(client, baseline_id)["status"] == "succeeded"
    expected = torch.load(manager._job_dir(baseline_id) / "cnn/cnn_field.pt", weights_only=True)
    actual = torch.load(manager._job_dir(retry_id) / "cnn/cnn_field.pt", weights_only=True)
    assert all(torch.equal(value, actual["state_dict"][key]) for key, value in expected["state_dict"].items())
