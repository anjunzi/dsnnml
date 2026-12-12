"""Fixed FieldSurrogate output through existing HTTP and simulated S3 SDK."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.field_acceptance_support import field_request
from tests.service.test_cnn_api import _wait
from tests.service.test_s3_publication_service_cpu import MemoryS3

ROOT = Path(__file__).resolve().parents[2]


def field_outputs(sdk=None):
    path = ROOT / "contracts/examples/s3-publication-field-service.json"
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def original_files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and p.name != "status.json"}


def test_fixed_field_original_metadata_survives_publication_only_http_retry(tmp_path):
    outputs, sdk = field_outputs()
    body, data = field_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            assert set(failed["publication"]["objects"]) == {"model"}
            source = repository.get_run_with_order(root)
            files = original_files(jobs / root)
            metadata = json.loads((jobs / root / "inference_metadata.json").read_bytes())
            assert metadata["source_run_id"] == root and metadata["order_id"] == source["order"]["order_id"]
            assert metadata["geometry"]["node_count"] == 9
            assert metadata["inference"]["inputs"][0] == dict(name="x_t", dtype="float32", shape=[1, 3])
            assert metadata["inference"]["inputs"][1]["shape"] == [1, 1, 8]
            assert "checkpoints/field_surrogate.pt" in files
            data.rename(data.with_suffix(".unavailable"))
            retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "field-publish-only"})
            assert retried.status_code == 202, retried.text
            child = retried.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded", result
            assert result["publication"]["publication_only"] is True
            assert result["publication"]["source_run_id"] == root
            assert set(result["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
            assert result["publication"]["objects"]["inference_metadata"]["checksum"] == "sha256:" + files["inference_metadata.json"]
            assert result["summary"] == failed["summary"] and result["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == source
            assert original_files(jobs / root) == files
            assert not (jobs / child / "onnx").exists()
            assert not (jobs / child / "inference_metadata.json").exists()
            manifest = json.loads(next(payload for key, payload in sdk.objects.items() if key.endswith("manifest.json")))
            assert manifest["schema_version"] == "s3-run-manifest-v2"
            assert manifest["component"] == "FieldSurrogate"
            assert len(sdk.objects) == 4 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            replay = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "field-publish-only"})
            assert replay.status_code == 202 and replay.json()["job_id"] == child
    finally:
        outputs.store.close()


def test_field_metadata_missing_or_changed_refuses_retry_then_multigeneration_only_publishes(tmp_path):
    class MetadataFailures(MemoryS3):
        remaining = 2

        def put_object(self, **request):
            if request["Key"].endswith("inference_metadata.json") and self.remaining:
                self.remaining -= 1
                self.puts.append(request["Key"])
                raise ClientError({"Error": {"Code": "AccessDenied"},
                                   "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = MetadataFailures()
    sdk.fail_card_once = False
    outputs, _ = field_outputs(sdk)
    body, data = field_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed", failed
            assert set(failed["publication"]["objects"]) == {"model", "model_card"}
            original = repository.get_run_with_order(root)
            files, objects, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            data.rename(data.with_suffix(".unavailable"))
            metadata = jobs / root / "inference_metadata.json"
            raw = metadata.read_bytes()
            held = metadata.with_suffix(".held")
            metadata.rename(held)
            try:
                missing = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing"})
                assert missing.status_code == 409, missing.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert sdk.objects == objects and sdk.puts == puts
            finally:
                held.rename(metadata)
            metadata.write_bytes(raw.replace(b"point_major", b"wrong_major"))
            try:
                damaged = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "changed"})
                assert damaged.status_code == 409, damaged.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert sdk.objects == objects and sdk.puts == puts
            finally:
                metadata.write_bytes(raw)
            assert repository.get_run_with_order(root) == original
            retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "second-metadata-failure"})
            assert retry.status_code == 202, retry.text
            second = retry.json()["job_id"]
            failed_again = _wait(api, second)
            assert failed_again["status"] == "failed" and failed_again["publication"]["publication_only"], failed_again
            second_evidence = repository.get_run_with_order(second)
            retry = api.post(f"/jobs/{second}/retry", json={"idempotency_key": "third-delivery"})
            assert retry.status_code == 202, retry.text
            third = retry.json()["job_id"]
            done = _wait(api, third)
            assert done["status"] == "succeeded" and done["attempt"] == 3, done
            third_evidence = repository.get_run_with_order(third)
            # Existing lineage contract is immediate parent first, root last.
            assert [item["run_id"] for item in third_evidence["run"]["s3_publication_retry"]["ancestors"]] == [second, root]
            assert third_evidence["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication"]["intent_json"]
            assert repository.get_run_with_order(root) == original
            assert repository.get_run_with_order(second) == second_evidence
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert original_files(jobs / root) == files
            assert len(sdk.objects) == 4
            assert all(sdk.objects[key] == value for key, value in objects.items())
            assert sum(key.endswith("model.onnx") for key in sdk.puts) == 1
            assert sum(key.endswith("model_card.json") for key in sdk.puts) == 1
            assert not (jobs / third / "inference_metadata.json").exists()
    finally:
        outputs.store.close()


def test_field_preparation_commit_failure_keeps_original_metadata_and_recovers_without_input(tmp_path):
    outputs, sdk = field_outputs()
    sdk.fail_card_once = False
    body, data = field_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_field_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic field intent failure'); END""")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            assert "s3_publication" not in original["run"]
            assert original["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
            assert not sdk.puts and not sdk.objects
            files = original_files(jobs / root)
            data.rename(data.with_suffix(".unavailable"))
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("DROP TRIGGER fail_field_intent")
            retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "field-preparation-only"})
            assert retry.status_code == 202, retry.text
            child = retry.json()["job_id"]
            done = _wait(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            target = repository.get_run_with_order(child)
            assert target["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication_preparation"]["intent_json"]
            assert repository.get_run_with_order(root) == original
            assert original_files(jobs / root) == files
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert not (jobs / child / "inference_metadata.json").exists() and len(sdk.objects) == 4
    finally:
        outputs.store.close()


def test_field_publication_budget_refuses_before_upload_and_never_retrains_on_retry(tmp_path):
    raw = json.loads((ROOT / "contracts/examples/s3-publication-field-service.json").read_text("utf-8"))
    raw["profile"].update(max_object_bytes=32768, max_publication_bytes=32768)
    path = tmp_path / "bounded-output-config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = MemoryS3()
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    body, data = field_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed" and failed["publication"]["objects"] == {}
            original = repository.get_run_with_order(root)
            assert "s3_publication_required" in original["run"]
            assert "s3_publication" not in original["run"] and "s3_publication_preparation" not in original["run"]
            assert "S3 publication intent rejected" in original["run"]["error"]
            files = original_files(jobs / root)
            assert "inference_metadata.json" in files and "checkpoints/field_surrogate.pt" in files
            data.rename(data.with_suffix(".unavailable"))
            refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "no-budget-reset"})
            assert refused.status_code == 409, refused.text
            assert len(api.get("/jobs").json()["jobs"]) == 1
            assert original_files(jobs / root) == files
            assert repository.get_run_with_order(root) == original
            assert not sdk.puts and not sdk.objects
    finally:
        outputs.store.close()


def test_fixed_s3_input_and_output_retry_never_reads_input_again(tmp_path):
    from tests.service.test_s3_field import approved_field

    outputs, sdk = field_outputs()
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    try:
        with approved_field(tmp_path) as (body, _, inputs, fixture):
            with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_inputs=inputs, s3_outputs=outputs)) as api:
                preflight = api.post("/production-orders/validate", json=body)
                assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
                submitted = api.post("/production-orders", json=body)
                assert submitted.status_code == 202, submitted.text
                root = submitted.json()["job_id"]
                failed = _wait(api, root)
                assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
                original = repository.get_run_with_order(root)
                assert original["order"]["s3_input_binding"]["source"] == body["data_bindings"]["surrogate.training_data"]
                local = ArtifactRef.from_value(original["order"]["data_bindings"]["surrogate.training_data"]).local_path()
                local.rename(local.with_suffix(".unavailable"))
                fixture.deny_prefix = "data/"
                reads = list(fixture.requests)
                files = original_files(jobs / root)
                retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "fixed-s3-no-input"})
                assert retried.status_code == 202, retried.text
                child = retried.json()["job_id"]
                done = _wait(api, child)
                assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                assert fixture.requests == reads
                assert repository.get_run_with_order(root) == original
                assert original_files(jobs / root) == files
                assert len(sdk.objects) == 4
                metadata = json.loads(next(raw for key, raw in sdk.objects.items() if key.endswith("inference_metadata.json")))
                source = body["data_bindings"]["surrogate.training_data"]
                assert metadata["source_data"]["artifact_id"] == source["artifact_id"]
                assert metadata["source_data"]["checksum"] == source["checksum"]
                assert metadata["source_data"]["version"] == source["version"]
    finally:
        outputs.store.close()


@pytest.mark.parametrize("excluded", ["gpu", "definition", "incremental", "hpo", "extra_node", "fmu", "control", "resume"])
def test_fixed_field_output_scope_does_not_grant_other_execution_routes(tmp_path, excluded):
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import JobContext

    body, _ = field_request(tmp_path)
    outputs, sdk = field_outputs()
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    jobs = tmp_path / "unused-jobs"
    manager = JobManager(jobs, runner=runner, s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", jobs, jobs / "events.jsonl", jobs / "card.json")
    try:
        assert outputs.matches(manager, context, body)
        parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
        if excluded == "gpu":
            context.device = "cuda:0"  # Selection only; no GPU operation.
        elif excluded in {"definition", "incremental", "hpo"}:
            parameters["component_definition" if excluded == "definition" else excluded] = {}
        elif excluded == "extra_node":
            body["recipe_snapshot"]["nodes"].append({"component": "PINNConstraint"})
        elif excluded == "fmu":
            body["requested_delivery_format"] = "fmu"
        elif excluded == "control":
            body["training_control"] = {"unqualified": True}
        else:
            body["initialization_policy"] = "reuse_if_available"
        # This is service scope selection, not a claim that malformed variants
        # pass production preflight or that a GPU/legacy model was executed.
        assert not outputs.matches(manager, context, body)
        assert manager.list() == [] and not sdk.puts and not sdk.objects
    finally:
        manager.shutdown()
        outputs.store.close()


def test_cli_help_distinguishes_fixed_field_from_unqualified_combinations():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
                            env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert "FieldSurrogate" in result.stdout and "CPU/fresh" in result.stdout
    assert "受控自定义" in result.stdout and "其它组合" in result.stdout
