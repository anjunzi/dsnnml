"""A valid real production stage alone cannot replace dedicated stop evidence."""

from contextlib import closing

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_identification_recovery import prepare
from tests.service.test_s3_identification_stage import snapshot
from tests.service.test_s3_pod_identification import approved_identification
from tests.service.test_s3_pod_stage_retry import failed_delivery


def test_production_completed_stage_is_verifiable_but_not_a_retry_permit(tmp_path, monkeypatch):
    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        order_id = api.get(f"/jobs/{source}").json()["order_id"]
        frozen = api.get(f"/production-orders/{order_id}").json()["order"]
        claim = prepare(frozen, root.parent, source)
        assert claim["identification"]["artifact_id"] == source + "-identification"
        assert claim["origin_source_job_id"] is None
        stages = api.get(f"/jobs/{source}/stages").json()
        assert stages[0]["cache_reusable"] is False
        assert claim["identification"]["checksum"] == stages[0]["output_artifacts"]["identification"]["checksum"]
        # Synthetic persisted-state fault: do not forge a stop receipt merely
        # because the numerical stage is valid.
        repository = api.app.state.manager._orders
        with closing(repository._connect()) as connection, connection:
            record = repository._run_with_order(connection, source)
            record["run"].pop("pod_launch_authority")
            repository._upsert_run(connection, record["run"])
        before = snapshot(root)
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"] is False
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "not-qualified-by-stage-alone"})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "POD_RECOVERY_NOT_READY"
        assert snapshot(root) == before and len(api.get("/jobs").json()["jobs"]) == 1
