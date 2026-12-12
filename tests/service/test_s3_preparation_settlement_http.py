"""Restart closes recorded preparation without manufacturing retry permission."""

import onnx  # noqa: F401 -- preserve qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_preparation_settlement import stopped_preparation


@pytest.mark.parametrize("registered", [False, True])
def test_http_restart_closes_preparation_and_retry_remains_strict(tmp_path, registered):
    repository, _, source = stopped_preparation(tmp_path, registered)
    repository.upsert_run(dict(repository.get_run("source-run"), submitted_at="2026-11-27T12:00:00+08:00"))
    before = repository.get_run_with_order("source-run")
    with TestClient(create_app(jobs_dir=tmp_path)) as api:
        response = api.get("/jobs/source-run")
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "failed"
        assert response.json()["publication"]["status"] == "failed"
        assert "intent_json" not in response.text and "s3_publication_preparation" not in response.text
        closed = repository.get_run_with_order("source-run")
        assert closed["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
        assert "s3_publication_execution" not in closed["run"]
        result = api.post("/jobs/source-run/retry", json={"idempotency_key": "not-yet-admitted"})
        assert result.status_code == 409, result.text
        assert repository.get_run_with_order("source-run") == closed
        assert len(api.get("/jobs").json()["jobs"]) == 1
    assert closed["order"] == before["order"]
    assert closed["run"]["s3_publication_preparation"] == before["run"]["s3_publication_preparation"]
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert not (source / "_incomplete").exists()


def test_cpu_http_intent_commit_failure_closes_original_artifacts_without_upload(tmp_path):
    import hashlib
    import sqlite3
    from contextlib import closing

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
    from tests.service.test_cnn_api import _wait
    from tests.service.test_lstm_snapshot_api import _request
    from tests.service.test_s3_publication_service_cpu import output_service

    outputs, sdk = output_service()
    body = _request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    # Storage boundary fault after the original model/card have been frozen.
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_actual_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic intent commit failure'); END""")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            failed = _wait(api, job_id)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            assert failed["publication"]["objects"] == {}
            current = repository.get_run_with_order(job_id)
            assert current["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
            assert current["run"]["s3_publication_preparation"]["outcome"] == "exception"
            assert current["run"]["s3_publication_handoff"]["phase"] == "preparing"
            assert "s3_publication" not in current["run"] and "s3_publication_execution" not in current["run"]
            root = jobs / job_id
            files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in root.rglob("*") if p.is_file() and p.name != "status.json"}
            assert "onnx/blackbox_step.onnx" in files and "card.json" in files
            (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
            assert not sdk.puts and not sdk.objects and not (root / "_incomplete").exists()
        # Preparation retry now has its own positive qualification. Missing
        # maintainer output configuration must still refuse, never train.
        with TestClient(create_app(jobs_dir=jobs, runner=runner)) as api:
            response = api.post(f"/jobs/{job_id}/retry", json={"idempotency_key": "without-output-config"})
            assert response.status_code == 409, response.text
            assert repository.get_run_with_order(job_id) == current
            assert len(api.get("/jobs").json()["jobs"]) == 1
            assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files} == files
            assert not sdk.puts and not sdk.objects and not (root / "_incomplete").exists()
    finally:
        outputs.store.close()
