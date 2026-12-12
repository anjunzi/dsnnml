"""Existing HTTP retry, prepared original source and publication-only worker."""

import hashlib

import onnx  # noqa: F401 -- preserve qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.test_cnn_api import _wait
from tests.service.test_s3_preparation_retry import failed_prepared_source
from tests.service.test_s3_publication_service_cpu import MemoryS3


@pytest.mark.parametrize("registered", [False, True])
def test_http_recovers_preparer_exit_with_original_source_and_idempotence(tmp_path, registered):
    repository, config, source = failed_prepared_source(tmp_path, registered=registered, owner_exit=True)
    before = repository.get_run_with_order("source-run")
    originals = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    sdk = MemoryS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with TestClient(create_app(jobs_dir=tmp_path, s3_outputs=S3PublicationService(config, store))) as api:
            response = api.post("/jobs/source-run/retry", json={"idempotency_key": "prepare-exit"})
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded", result
            assert result["publication"]["publication_only"] is True
            assert result["publication"]["source_run_id"] == "source-run"
            again = api.post("/jobs/source-run/retry", json={"idempotency_key": "prepare-exit"})
            assert again.status_code == 202 and again.json()["idempotent_replay"] is True
            assert again.json()["job_id"] == child
            listed = api.get("/jobs")
            assert len(listed.json()["jobs"]) == 2
            assert "intent_json" not in listed.text and "s3_publication_preparation" not in listed.text
    assert repository.get_run_with_order("source-run") == before
    assert {name: (source / name).read_bytes() for name in originals} == originals
    assert len(sdk.objects) == 3 and len(sdk.puts) == 3


def test_http_prepared_source_tamper_refuses_without_new_run(tmp_path):
    repository, config, source = failed_prepared_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    (source / "step.onnx").write_bytes(b"corrupt after closure")
    sdk = MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with TestClient(create_app(jobs_dir=tmp_path, s3_outputs=S3PublicationService(config, store))) as api:
            response = api.post("/jobs/source-run/retry", json={"idempotency_key": "bad-source"})
            assert response.status_code == 409, response.text
            assert len(api.get("/jobs").json()["jobs"]) == 1
    assert repository.get_run_with_order("source-run") == before
    assert (source / "step.onnx").read_bytes() == b"corrupt after closure"
    assert not sdk.puts and not sdk.objects


def test_cpu_http_pre_intent_failure_retries_without_training_data_or_reexport(tmp_path):
    import sqlite3
    from contextlib import closing

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
    from tests.service.test_lstm_snapshot_api import _request
    from tests.service.test_s3_publication_service_cpu import output_service

    outputs, sdk = output_service()
    sdk.fail_card_once = False
    body = _request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_retry_source_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic intent commit failure'); END""")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root_id = response.json()["job_id"]
            failed = _wait(api, root_id)
            assert failed["status"] == "failed", failed
            original = repository.get_run_with_order(root_id)
            assert original["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
            assert "s3_publication" not in original["run"]
            root = jobs / root_id
            hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in root.rglob("*") if p.is_file() and p.name != "status.json"}
            assert "onnx/blackbox_step.onnx" in hashes and "card.json" in hashes
            (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("DROP TRIGGER fail_retry_source_intent")
            response = api.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "prepare-only"})
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded", result
            assert result["publication"]["publication_only"] is True
            assert result["summary"] == failed["summary"]
            assert result["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root_id) == original
            assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in hashes} == hashes
            assert not (jobs / child / "onnx").exists()
            assert len(sdk.objects) == 3 and len(sdk.puts) == 3
    finally:
        outputs.store.close()
