"""Explicit candidate CPU/HTTP check of inputs used by all real S3 windows."""

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.cnn_publication_samples import cnn_temporal_request, source_request
from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as _verify_http,
)
from tests.service.test_s3_production_inputs import terminal


@pytest.mark.parametrize("variant", ["custom1d", "custom2d", "custom3d", pytest.param(None, id="preset")])
def test_shared_real_acceptance_inputs_deliver_original_definition_and_retry(tmp_path, variant):
    request, data = source_request(tmp_path, variant, idempotency_key="shared-source")
    assert data.is_file()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        submitted = api.post("/production-orders", json=request)
        assert submitted.status_code == 202, submitted.text
        source = tmp_path / "jobs" / submitted.json()["job_id"]
        completed = terminal(api, source.name)
        assert completed["status"] == "succeeded", completed
        if variant is not None:
            body = cnn_temporal_request(api, source, tmp_path, variant)
    if variant is None:
        from tests.service.test_s3_cnn_temporal_output_http import (
            test_original_cnn_four_roles_and_retry_never_reload_cnn_or_training_data,
        )

        test_original_cnn_four_roles_and_retry_never_reload_cnn_or_training_data(source, tmp_path)
    else:
        _verify_http(source, tmp_path, request_body=body)
