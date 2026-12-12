"""Four original CNN/LSTM roles and publication-only recovery through HTTP."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import onnx  # noqa: F401 -- qualified native initialization order
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.cnn_publication_support import cnn_request
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_s3_fixed_field_output_http import original_files
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_service_cpu import MemoryS3

ROOT = Path(__file__).resolve().parents[2]
builtin = pytest.mark.parametrize("trained_source", [False], indirect=True, ids=["builtin"])


def cnn_outputs(root, *, sdk=None, budget=None):
    raw = json.loads((ROOT / "contracts/examples/s3-publication-cnn-temporal-service.json").read_text("utf-8"))
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "cnn-output-config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


@builtin
def test_original_cnn_four_roles_and_retry_never_reload_cnn_or_training_data(trained_source, tmp_path):
    outputs, sdk = cnn_outputs(tmp_path)
    jobs = trained_source.parent
    repository = ProductionOrderRepository(jobs)
    source_files = files(trained_source)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            request = cnn_request(api, trained_source, tmp_path)
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            assert set(failed["publication"]["objects"]) == {"model"}
            original = repository.get_run_with_order(root)
            before = original_files(jobs / root)
            lstm = next(s for s in StageManifestStore(jobs / root / "stages").list() if s["node_id"] == "lstm")
            intent = json.loads(original["run"]["s3_publication"]["intent_json"])
            assert intent["schema_version"] == "s3-publication-intent-v4"
            assert intent["execution_shape"] == "cnn_temporal_v1" and "component" not in intent
            assert intent["objects"]["inference_metadata"] == lstm["outputs"]["inference_metadata"]
            data = Path(unquote(urlsplit(request["data_bindings"]["cnn.training_data"]["uri"]).path))
            held_data = data.with_suffix(".held")
            held_source = trained_source.with_name(trained_source.name + "-held")
            data.rename(held_data)
            try:
                trained_source.rename(held_source)
                try:
                    retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "cnn-only-publish"})
                    assert retried.status_code == 202, retried.text
                    child = retried.json()["job_id"]
                    done = terminal(api, child)
                    assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                    assert done["publication"]["source_run_id"] == root
                    assert set(done["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
                    assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
                    assert repository.get_run_with_order(root) == original and original_files(jobs / root) == before
                    assert not StageManifestStore(jobs / child / "stages").list()
                    assert not (jobs / child / "onnx").exists()
                    assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
                    manifest = json.loads(next(v for k, v in sdk.objects.items() if k.endswith("manifest.json")))
                    assert manifest["schema_version"] == "s3-run-manifest-v4"
                    assert manifest["execution_shape"] == "cnn_temporal_v1" and "component" not in manifest
                    assert len(sdk.objects) == 4 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
                finally:
                    held_source.rename(trained_source)
            finally:
                held_data.rename(data)
        assert files(trained_source) == source_files
    finally:
        outputs.store.close()


@builtin
@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_cnn_three_publication_generations_keep_original_budget_and_refuse_tamper(
        trained_source, tmp_path, role, output_factory=cnn_outputs, request_factory=cnn_request):
    class FailTwice(MemoryS3):
        remaining = 2

        def put_object(self, **request):
            if request["Key"].endswith(role + ".json") and self.remaining:
                self.remaining -= 1
                self.puts.append(request["Key"])
                raise ClientError({"Error": {"Code": "AccessDenied"},
                                   "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = FailTwice()
    sdk.fail_card_once = False
    outputs, _ = output_factory(tmp_path, sdk=sdk)
    jobs = trained_source.parent
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            request = request_factory(api, trained_source, tmp_path)
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            before, partial, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            count = len(api.get("/jobs").json()["jobs"])
            metadata = jobs / root / "inference_metadata.json"
            payload = metadata.read_bytes()
            metadata.write_bytes(payload + b" ")
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "tampered"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == count and sdk.objects == partial and sdk.puts == puts
            finally:
                metadata.write_bytes(payload)
            held = metadata.with_suffix(".held")
            metadata.rename(held)
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == count and sdk.objects == partial and sdk.puts == puts
            finally:
                held.rename(metadata)
            response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "second"})
            assert response.status_code == 202, response.text
            second = response.json()["job_id"]
            again = terminal(api, second)
            assert again["status"] == "failed" and again["publication"]["publication_only"], again
            second_record = repository.get_run_with_order(second)
            response = api.post(f"/jobs/{second}/retry", json={"idempotency_key": "third"})
            assert response.status_code == 202, response.text
            third = response.json()["job_id"]
            done = terminal(api, third)
            assert done["status"] == "succeeded" and done["attempt"] == 3, done
            target = repository.get_run_with_order(third)
            assert [a["run_id"] for a in target["run"]["s3_publication_retry"]["ancestors"]] == [second, root]
            assert target["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication"]["intent_json"]
            assert repository.get_run_with_order(root) == original and repository.get_run_with_order(second) == second_record
            assert original_files(jobs / root) == before and all(sdk.objects[k] == v for k, v in partial.items())
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert len(sdk.objects) == 4 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            for child in (second, third):
                assert not StageManifestStore(jobs / child / "stages").list()
                assert not (jobs / child / "inference_metadata.json").exists()
                assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
    finally:
        outputs.store.close()


@builtin
def test_cnn_preparation_commit_failure_recovers_without_source_or_training(
        trained_source, tmp_path, output_factory=cnn_outputs, request_factory=cnn_request):
    outputs, sdk = output_factory(tmp_path)
    sdk.fail_card_once = False
    jobs = trained_source.parent
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            request = request_factory(api, trained_source, tmp_path)
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("""CREATE TRIGGER fail_cnn_intent BEFORE UPDATE ON training_runs
                    WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
                    BEGIN SELECT RAISE(ABORT, 'synthetic CNN intent failure'); END""")
            try:
                response = api.post("/production-orders", json=request)
                assert response.status_code == 202, response.text
                root = response.json()["job_id"]
                failed = terminal(api, root)
                assert failed["status"] == "failed", failed
                original = repository.get_run_with_order(root)
                assert "s3_publication" not in original["run"]
                assert original["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
                before = original_files(jobs / root)
                assert not sdk.puts and not sdk.objects
            finally:
                with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                    connection.execute("DROP TRIGGER fail_cnn_intent")
            held = trained_source.with_name(trained_source.name + "-held")
            trained_source.rename(held)
            try:
                response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "prepare-only"})
                assert response.status_code == 202, response.text
                child = response.json()["job_id"]
                done = terminal(api, child)
                assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                assert done["summary"] == failed["summary"] and len(sdk.objects) == 4
                assert repository.get_run_with_order(root) == original and original_files(jobs / root) == before
                assert not StageManifestStore(jobs / child / "stages").list()
                assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            finally:
                held.rename(trained_source)
    finally:
        outputs.store.close()


@builtin
@pytest.mark.parametrize("failure", ["budget", "stop_proof"])
def test_cnn_publication_refuses_budget_reset_or_invented_stop(
        trained_source, tmp_path, failure, output_factory=cnn_outputs, request_factory=cnn_request):
    outputs, sdk = output_factory(tmp_path, budget=32 if failure == "budget" else None)
    jobs = trained_source.parent
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            request = request_factory(api, trained_source, tmp_path)
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            before, partial, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            count = len(api.get("/jobs").json()["jobs"])
            if failure == "budget":
                assert failed["publication"]["status"] == "failed" and failed["publication"]["objects"] == {}
                assert "s3_publication_required" in original["run"]
                assert "s3_publication" not in original["run"] and "s3_publication_preparation" not in original["run"]
                assert not puts and not partial
            else:
                changed = json.loads(json.dumps(original["run"]))
                changed.pop("s3_publication_execution")
                with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                    connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(changed), root))
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "refuse-" + failure})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == count and sdk.objects == partial and sdk.puts == puts
                assert original_files(jobs / root) == before
                assert repository.get_run(root) == (original["run"] if failure == "budget" else changed)
            finally:
                if failure == "stop_proof":
                    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(original["run"]), root))
    finally:
        outputs.store.close()


@builtin
@pytest.mark.parametrize("excluded", ["gpu", "definition", "extra_node", "edge", "fmu", "control", "resume",
                                     "joint", "no_order", "unversioned", "checksum", "extra_binding"])
def test_cnn_output_selection_does_not_grant_other_routes(
        trained_source, tmp_path, excluded, output_factory=cnn_outputs, request_factory=cnn_request):
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext

    outputs, sdk = output_factory(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as api:
        request = request_factory(api, trained_source, tmp_path)
    request["order_id"] = "cnn-scope-check"
    manager = JobManager(trained_source.parent, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", tmp_path, tmp_path / "events.jsonl", tmp_path / "card.json")
    try:
        assert outputs.matches(manager, context, request)
        nodes = request["recipe_snapshot"]["nodes"]
        if excluded == "gpu":
            context.device = "cuda:0"  # Selection only, no CUDA initialization.
        elif excluded == "definition":
            nodes[1]["parameters"]["component_definition"] = {}
        elif excluded == "extra_node":
            nodes.append({"component": "LSTMBlackbox"})
        elif excluded == "edge":
            request["recipe_snapshot"]["edges"].pop()
        elif excluded == "fmu":
            request["requested_delivery_format"] = "fmu"
        elif excluded == "control":
            request["training_control"] = {"unqualified": True}
        elif excluded == "resume":
            request["initialization_policy"] = "runtime_policy"
        elif excluded == "joint":
            request["recipe_snapshot"]["training_mode"] = "joint"
        elif excluded == "no_order":
            request.pop("order_id")
        elif excluded == "extra_binding":
            request["data_bindings"]["lstm.extra"] = request["data_bindings"]["cnn.training_data"]
        else:
            request["data_bindings"]["cnn.training_data"].pop("version" if excluded == "unversioned" else "checksum")
        assert not outputs.matches(manager, context, request)
        assert not sdk.puts and not sdk.objects
    finally:
        manager.shutdown()
        outputs.store.close()


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom-source"])
def test_custom_cnn_source_stays_local_and_does_not_acquire_output_qualification(trained_source, tmp_path):
    outputs, sdk = cnn_outputs(tmp_path)
    try:
        with TestClient(create_app(jobs_dir=trained_source.parent, s3_outputs=outputs)) as api:
            request = cnn_request(api, trained_source, tmp_path)
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            run = response.json()["job_id"]
            done = terminal(api, run)
            assert done["status"] == "succeeded" and done.get("publication") is None, done
            description = json.loads((trained_source.parent / run / "inference_metadata.json").read_bytes())
            assert description["schema_version"] == "cnn-temporal-inference-metadata-v2"
            assert not sdk.puts and not sdk.objects
    finally:
        outputs.store.close()


def test_cli_help_names_separate_cnn_temporal_scope():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
                            env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert "cnn_temporal_v1" in result.stdout and "v4" in result.stdout
    assert "CNN/LSTM" in result.stdout and "默认关闭" in result.stdout
