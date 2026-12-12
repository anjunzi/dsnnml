"""Default isolated field node returns its real receipt across the process seam."""

import json

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_cnn_api import _wait
from tests.service.test_s3_fixed_field_output_http import (
    field_outputs,
    field_request,
    original_files,
)


def test_default_isolated_field_output_and_retry_preserve_original_node_receipt(tmp_path):
    outputs, sdk = field_outputs()
    body, data = field_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        # No injected runner, node registry or backend: the actual default path.
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            stages = StageManifestStore(jobs / root / "stages").list()
            assert len(stages) == 1
            assert stages[0]["execution_runtime"] == dict(run_id=root, device="cpu", executor="node_process")
            original = repository.get_run_with_order(root)
            intent = json.loads(original["run"]["s3_publication"]["intent_json"])
            receipt = stages[0]["outputs"]["inference_metadata"]
            assert intent["objects"]["inference_metadata"] == receipt
            files = original_files(jobs / root)
            data.rename(data.with_suffix(".unavailable"))
            retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "isolated-field-only-publish"})
            assert retry.status_code == 202, retry.text
            child = retry.json()["job_id"]
            done = _wait(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            assert done["publication"]["objects"]["inference_metadata"]["checksum"] == receipt["checksum"]
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == original
            assert original_files(jobs / root) == files
            assert StageManifestStore(jobs / child / "stages").list() == []
            assert not (jobs / child / "inference_metadata.json").exists()
            assert len(sdk.objects) == 4
    finally:
        outputs.store.close()
