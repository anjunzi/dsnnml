"""Explicit v6 candidate CPU/HTTP check of the real S3 windows' shared inputs."""

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.cnn_publication_samples import cnn_temporal_request, source_request
from tests.service.cnn_saved_lstm_output_acceptance import saved_outputs
from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as _verify_http,
)
from tests.service.test_s3_production_inputs import terminal


@pytest.mark.parametrize("variant", [None, "custom1d", "custom2d", "custom3d"])
def test_shared_saved_lstm_inputs_produce_v3_and_publication_only_retry(tmp_path, variant):
    body, data = source_request(tmp_path, variant, idempotency_key="saved-shared-source")
    assert data.is_file()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        submitted = api.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        source = tmp_path / "jobs" / submitted.json()["job_id"]
        completed = terminal(api, source.name)
        assert completed["status"] == "succeeded", completed
        request = cnn_temporal_request(api, source, tmp_path, variant, saved_lstm=True)
    _verify_http(source, tmp_path, request_body=request, output_factory=saved_outputs,
                 version="v6", metadata_version="v3", scope="cnn_saved_lstm")
