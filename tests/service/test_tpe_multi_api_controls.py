"""Read-only discovery, independent flags and sanitized public errors."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_tpe_multi_public_admission import body_fixture


@pytest.mark.parametrize("flag", ["tpe_multi_submission_enabled", "tpe_multi_retry_enabled"])
@pytest.mark.parametrize("value,roots", [(True, False), (1, True), ("true", True), (None, True)])
def test_invalid_operator_configuration_is_rejected(tmp_path, flag, value, roots):
    with pytest.raises(ValueError, match="multi-objective TPE"):
        create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path] if roots else [], **{flag: value})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("root_enabled,retry_enabled", [(False, False), (True, False), (False, True), (True, True)])
def test_independent_flags_and_chinese_capability_contract(tmp_path, root_enabled, retry_enabled):
    def forbidden(*args, **kwargs):
        raise AssertionError("read-only query or unsupported runtime dispatched")

    app = create_app(jobs_dir=tmp_path, runner=forbidden, tpe_data_roots=[tmp_path],
                     tpe_multi_submission_enabled=root_enabled, tpe_multi_retry_enabled=retry_enabled)
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(app) as client:
        for _ in range(2):
            capability = client.get("/capabilities/cnn-tpe-multi").json()
            assert capability["training_submission_enabled"] is root_enabled
            assert capability["failure_retry_enabled"] is retry_enabled
            assert capability["runtime_checked"] is False
            assert capability["data_directories_configured"] is True
            assert all(field.get("description_zh") for field in capability["parameter_schema"]["properties"].values())
        props = client.get("/openapi.json").json()["components"]["schemas"]["TPEMultiCapabilities"]["properties"]
        assert all(field.get("description_zh") for field in props.values())
        assert "不重新训练" in props["failure_retry_supported"]["description_zh"]
        assert "累计" in props["retry_scope"]["description_zh"]
        assert "repetitions" not in capability["parameter_schema"]["properties"]
        root = client.post("/cnn/tpe/multi/orders", json=body)
        assert root.status_code == 503
        assert root.json()["error"]["code"] == ("TPE_RUNTIME_UNAVAILABLE" if root_enabled else "TPE_SUBMISSION_DISABLED")
        retry = client.post("/cnn/tpe/multi/jobs/missing/retry", json={"idempotency_key": "one"})
        assert retry.status_code == (404 if retry_enabled else 503)
        assert retry.json()["error"]["code"] == ("JOB_NOT_FOUND" if retry_enabled else "TPE_SUBMISSION_DISABLED")
        for endpoint in ("/capabilities/cnn-tpe", "/capabilities/cnn-tpe-seeded"):
            legacy = client.get(endpoint).json()
            assert legacy["training_submission_enabled"] is legacy["failure_retry_enabled"] is False
        assert client.get("/jobs").json()["jobs"] == [] and not app.state.manager._futures


@pytest.mark.parametrize("extra", [{"enabled": True}, {"allowed_roots": []}, {"epochs": 1},
                                   {"source_job_id": "other"}, {"attempt": 3}, {"idempotency_key": " "}])
def test_retry_body_cannot_override_authority_or_training(tmp_path, extra):
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_multi_retry_enabled=True)) as client:
        response = client.post("/cnn/tpe/multi/jobs/missing/retry", json={"idempotency_key": "one", **extra})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
