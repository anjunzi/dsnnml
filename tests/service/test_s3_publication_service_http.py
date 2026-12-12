"""Existing HTTP acceptance on Linux; CPU LSTM and SDK simulation, no MinIO PUT."""

import hashlib

import onnx  # noqa: F401 -- retain native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_snapshot_api import _request
from tests.service.test_s3_publication_service_cpu import output_service


def test_existing_http_lstm_publication_retry_preserves_original_bytes(tmp_path):
    outputs, sdk = output_service()
    body = _request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as client:
        preflight = client.post("/production-orders/validate", json=body)
        assert preflight.status_code == 200, preflight.text
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        root = response.json()["job_id"]
        failed = _wait(client, root)
        assert failed["status"] == "failed", failed
        assert failed["publication"]["status"] == "failed"
        assert set(failed["publication"]["objects"]) == {"model"}
        model = (jobs / root / "onnx/blackbox_step.onnx").read_bytes()
        card = (jobs / root / "card.json").read_bytes()
        preview = client.post(f"/jobs/{root}/retry/validate", json={"idempotency_key": "publish-only"})
        assert preview.status_code == 200, preview.text
        assert preview.json()["issues"][0]["code"] == "S3_PUBLICATION_RETRY_RECHECK_REQUIRED"
        (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
        response = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "publish-only"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        result = _wait(client, child)
        assert result["status"] == "succeeded", result
        assert result["publication"]["status"] == "succeeded"
        assert result["publication"]["source_run_id"] == root
        assert result["publication"]["publication_only"] is True
        assert result["acceptance"] == failed["acceptance"]
        assert result["publication"]["objects"]["model"]["checksum"] == "sha256:" + hashlib.sha256(model).hexdigest()
        assert (jobs / root / "onnx/blackbox_step.onnx").read_bytes() == model
        assert (jobs / root / "card.json").read_bytes() == card
        assert sum(k.endswith("model.onnx") for k in sdk.puts) == 1
        assert len(sdk.objects) == 3
        replay = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "publish-only"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"] is True, replay.text
        listed = client.get("/jobs")
        assert listed.status_code == 200, listed.text
        assert "intent_json" not in listed.text and "s3_publication_execution" not in listed.text
        for url in ("/production-orders", "/production-orders/" + result["order_id"]):
            orders = client.get(url)
            assert orders.status_code == 200, orders.text
            assert "intent_json" not in orders.text
            assert "s3_publication_execution" not in orders.text
            assert "s3_publication_retry" not in orders.text
            assert '"publication"' in orders.text
        assert client.post(f"/jobs/{child}/cancel", json={}).status_code == 409
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        refused = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "other"})
        assert refused.status_code == 409, refused.text
        assert len(client.get("/jobs").json()["jobs"]) == 2
    outputs.store.close()
