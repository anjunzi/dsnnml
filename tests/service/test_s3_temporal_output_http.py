"""Original temporal delivery and publication-only recovery via existing HTTP."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import onnx  # noqa: F401 -- preserve qualified native initialization order
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.field_acceptance_support import temporal_request
from tests.service.test_s3_fixed_field_output_http import original_files
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_service_cpu import MemoryS3

ROOT = Path(__file__).resolve().parents[2]


def temporal_outputs(root, *, sdk=None, budget=None):
    raw = json.loads((ROOT / "contracts/examples/s3-publication-temporal-service.json").read_text("utf-8"))
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "temporal-output-config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def test_temporal_original_receipt_and_four_roles_survive_publication_only_http_retry(tmp_path):
    outputs, sdk = temporal_outputs(tmp_path)
    body, data = temporal_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            assert set(failed["publication"]["objects"]) == {"model"}
            original = repository.get_run_with_order(root)
            files = original_files(jobs / root)
            decoder = next(s for s in StageManifestStore(jobs / root / "stages").list() if s["node_id"] == "decoder")
            assert decoder["execution_runtime"] == dict(run_id=root, device="cpu", executor="node_process")
            intent = json.loads(original["run"]["s3_publication"]["intent_json"])
            assert intent["schema_version"] == "s3-publication-intent-v3"
            assert intent["execution_shape"] == "same_grid_temporal_v1" and "component" not in intent
            assert intent["objects"]["inference_metadata"] == decoder["outputs"]["inference_metadata"]
            metadata = json.loads((jobs / root / "inference_metadata.json").read_bytes())
            assert metadata["source_run_id"] == root and metadata["inference"]["state"] == "none"
            data.rename(data.with_suffix(".unavailable"))
            request = {"idempotency_key": "temporal-publish-only"}
            retried = api.post(f"/jobs/{root}/retry", json=request)
            assert retried.status_code == 202, retried.text
            child = retried.json()["job_id"]
            done = terminal(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            assert done["publication"]["source_run_id"] == root
            assert set(done["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
            assert not (jobs / child / "onnx").exists() and not (jobs / child / "inference_metadata.json").exists()
            assert not StageManifestStore(jobs / child / "stages").list()
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            manifest = json.loads(next(v for k, v in sdk.objects.items() if k.endswith("manifest.json")))
            assert manifest["schema_version"] == "s3-run-manifest-v3"
            assert manifest["execution_shape"] == "same_grid_temporal_v1" and "component" not in manifest
            assert len(sdk.objects) == 4 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            replay = api.post(f"/jobs/{root}/retry", json=request)
            assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
            assert len(api.get("/jobs").json()["jobs"]) == 2
    finally:
        outputs.store.close()


@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_temporal_three_generations_keep_budget_sources_and_partial_objects(tmp_path, role):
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
    outputs, _ = temporal_outputs(tmp_path, sdk=sdk)
    body, data = temporal_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            files, partial, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            data.rename(data.with_suffix(".unavailable"))
            metadata = jobs / root / "inference_metadata.json"
            original_metadata = metadata.read_bytes()
            held = metadata.with_suffix(".held")
            metadata.rename(held)
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == partial and sdk.puts == puts
            finally:
                held.rename(metadata)
            metadata.write_bytes(original_metadata + b" ")
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "tampered"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == partial and sdk.puts == puts
            finally:
                metadata.write_bytes(original_metadata)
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
            assert original_files(jobs / root) == files and all(sdk.objects[k] == v for k, v in partial.items())
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert len(sdk.objects) == 4
            assert sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            assert sum(k.endswith("model_card.json") for k in sdk.puts) == 1
            for child in (second, third):
                assert not StageManifestStore(jobs / child / "stages").list()
                assert not (jobs / child / "inference_metadata.json").exists()
                assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
    finally:
        outputs.store.close()


def test_temporal_preparation_commit_failure_recovers_without_input(tmp_path):
    outputs, sdk = temporal_outputs(tmp_path)
    sdk.fail_card_once = False
    body, data = temporal_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_temporal_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic temporal intent failure'); END""")
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            assert "s3_publication" not in original["run"]
            assert original["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
            files = original_files(jobs / root)
            assert not sdk.puts and not sdk.objects
            data.rename(data.with_suffix(".unavailable"))
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("DROP TRIGGER fail_temporal_intent")
            response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "temporal-preparation-only"})
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            done = terminal(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            assert done["summary"] == failed["summary"] and len(sdk.objects) == 4
            assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
            assert not StageManifestStore(jobs / child / "stages").list()
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
    finally:
        outputs.store.close()


def test_temporal_s3_input_and_output_retry_never_reads_input_again(tmp_path):
    from dsnnml.domain.artifacts import ArtifactRef
    from tests.service.test_s3_temporal_inputs import approved_temporal

    outputs, sdk = temporal_outputs(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with approved_temporal(tmp_path) as (body, _, inputs, fixture):
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, s3_outputs=outputs)) as api:
                preflight = api.post("/production-orders/validate", json=body)
                assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
                response = api.post("/production-orders", json=body)
                assert response.status_code == 202, response.text
                root = response.json()["job_id"]
                failed = terminal(api, root)
                assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
                original = repository.get_run_with_order(root)
                assert original["order"]["s3_input_binding"]["source"] == body["data_bindings"]["pod.snapshots"]
                local = ArtifactRef.from_value(original["order"]["data_bindings"]["pod.snapshots"]).local_path()
                local.rename(local.with_suffix(".unavailable"))
                fixture.deny_prefix = "data/"
                reads, files = list(fixture.requests), original_files(jobs / root)
                response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "temporal-no-input"})
                assert response.status_code == 202, response.text
                child = response.json()["job_id"]
                done = terminal(api, child)
                assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                assert fixture.requests == reads and not StageManifestStore(jobs / child / "stages").list()
                assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
                metadata = json.loads(next(raw for key, raw in sdk.objects.items() if key.endswith("inference_metadata.json")))
                assert metadata["source_data"]["pod.snapshots"] == {
                    k: body["data_bindings"]["pod.snapshots"][k] for k in ("artifact_id", "version", "checksum")}
                assert len(sdk.objects) == 4
    finally:
        outputs.store.close()


def test_temporal_output_budget_rejects_without_retraining_or_budget_reset(tmp_path):
    outputs, sdk = temporal_outputs(tmp_path, budget=32)
    body, data = temporal_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed" and failed["publication"]["objects"] == {}
            original = repository.get_run_with_order(root)
            assert "s3_publication_required" in original["run"]
            assert "s3_publication" not in original["run"] and "s3_publication_preparation" not in original["run"]
            files = original_files(jobs / root)
            assert "inference_metadata.json" in files and "onnx/blackbox_step.onnx" in files
            data.rename(data.with_suffix(".unavailable"))
            response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "no-budget-reset"})
            assert response.status_code == 409, response.text
            assert len(api.get("/jobs").json()["jobs"]) == 1 and not sdk.puts and not sdk.objects
            assert original_files(jobs / root) == files and repository.get_run_with_order(root) == original
    finally:
        outputs.store.close()


@pytest.mark.parametrize("excluded", ["gpu", "definition", "pod_definition", "incremental", "hpo", "architecture",
                                     "extra_node", "edge", "fmu", "control", "resume", "joint", "decoder_parameters",
                                     "no_order", "unversioned", "checksum", "extra_binding"])
def test_temporal_output_selection_does_not_grant_other_routes(tmp_path, excluded):
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext

    body, _ = temporal_request(tmp_path)
    body["order_id"] = "temporal-scope-check"
    outputs, sdk = temporal_outputs(tmp_path)
    jobs = tmp_path / "unused-jobs"
    manager = JobManager(jobs, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", jobs, jobs / "events.jsonl", jobs / "card.json")
    try:
        assert outputs.matches(manager, context, body)
        nodes = body["recipe_snapshot"]["nodes"]
        if excluded == "gpu":
            context.device = "cuda:0"  # Selection only; no CUDA initialization.
        elif excluded in {"definition", "incremental", "hpo", "architecture"}:
            nodes[1]["parameters"]["component_definition" if excluded == "definition" else excluded] = {}
        elif excluded == "pod_definition":
            nodes[0]["parameters"]["component_definition"] = {}
        elif excluded == "extra_node":
            nodes.append({"component": "LSTMBlackbox"})
        elif excluded == "edge":
            body["recipe_snapshot"]["edges"].pop()
        elif excluded == "fmu":
            body["requested_delivery_format"] = "fmu"
        elif excluded == "control":
            body["training_control"] = {"unqualified": True}
        elif excluded == "resume":
            body["initialization_policy"] = "reuse_if_available"
        elif excluded == "joint":
            body["recipe_snapshot"]["training_mode"] = "joint"
        elif excluded == "decoder_parameters":
            nodes[2]["parameters"] = {"unqualified": True}
        elif excluded == "no_order":
            body.pop("order_id")
        elif excluded == "extra_binding":
            body["data_bindings"]["network.extra"] = body["data_bindings"]["pod.snapshots"]
        else:
            body["data_bindings"]["pod.snapshots"].pop("version" if excluded == "unversioned" else "checksum")
        assert not outputs.matches(manager, context, body)
        assert manager.list() == [] and not sdk.objects and not sdk.puts
    finally:
        manager.shutdown()
        outputs.store.close()


def test_temporal_missing_stop_proof_is_not_recreated_by_http_retry(tmp_path):
    outputs, sdk = temporal_outputs(tmp_path)
    body, _ = temporal_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            files, partial, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            changed = json.loads(json.dumps(original["run"]))
            changed.pop("s3_publication_execution")
            # Corrupt only this test's disposable persistence boundary, not the
            # protected repository writer or any production source evidence.
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(changed), root))
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "no-invented-stop"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == partial and sdk.puts == puts
                assert repository.get_run(root) == changed and original_files(jobs / root) == files
            finally:
                with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                    connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(original["run"]), root))
    finally:
        outputs.store.close()


def test_cli_help_distinguishes_temporal_composition_from_single_components():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
                            env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert "same_grid_temporal_v1" in result.stdout and "POD/LSTM/PODDecoder" in result.stdout
    assert "v3" in result.stdout and "其它组合" in result.stdout and "默认关闭" in result.stdout


def test_temporal_multivariable_window_publishes_real_shapes_and_batch_parity(tmp_path):
    import numpy as np
    import onnxruntime as ort
    import torch

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.training.temporal_field_artifact import load_temporal_field_model

    outputs, sdk = temporal_outputs(tmp_path)
    sdk.fail_card_once = False
    body, data = temporal_request(tmp_path)
    with np.load(data, allow_pickle=False) as archive:
        times, fields = archive["times"].copy(), archive["snapshots"].copy()
    fields = np.concatenate([fields, fields * .2 + 3], axis=2).astype(np.float32)
    np.savez_compressed(data, times=times, snapshots=fields)
    body["recipe_snapshot"]["metadata"]["temporal_data"].update(
        field_variables=["pressure", "temperature"], sequence_length=4, stride=2)
    ref = body["data_bindings"]["pod.snapshots"]
    ref["checksum"] = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    ref["metadata"].update(variable_units={"pressure": "1", "temperature": "K"}, time_unit="s")
    jobs = tmp_path / "jobs"
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            done = terminal(api, root)
            assert done["status"] == "succeeded" and done["publication"]["status"] == "succeeded", done
            metadata = json.loads(next(raw for k, raw in sdk.objects.items() if k.endswith("inference_metadata.json")))
            assert metadata["variables"]["names"] == ["pressure", "temperature"]
            assert metadata["variables"]["units"] == ["1", "K"]
            assert metadata["temporal"]["time_unit"] == "s"
            assert metadata["temporal"]["training_window_stride"] == 2
            assert metadata["temporal"]["prediction_horizon_steps"] == 1
            assert metadata["inference"]["inputs"][0]["shape"] == ["batch", 24]
            assert metadata["inference"]["outputs"][0]["shape"] == ["batch", 6]
            network = next(s for s in StageManifestStore(jobs / root / "stages").list() if s["node_id"] == "network")
            checkpoint = ArtifactRef.from_value(network["output_artifacts"]["predicted_coefficients"])
            fit = load_temporal_field_model(checkpoint.local_path(), sha256=checkpoint.checksum.split(":")[-1],
                node_id=checkpoint.metadata["node_id"], execution_fingerprint=checkpoint.metadata["execution_fingerprint"])
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            exported = next(raw for k, raw in sdk.objects.items() if k.endswith("model.onnx"))
            session = ort.InferenceSession(exported, sess_options=options, providers=["CPUExecutionProvider"])
            histories = np.stack([fields[i:i + 4].reshape(-1) for i in range(4)])
            for batch in (1, 2, 4):
                with torch.no_grad():
                    expected = fit.model(torch.from_numpy(histories[:batch])).numpy()
                actual = session.run(["next_field"], {"history": histories[:batch]})[0]
                assert actual.shape == (batch, 6)
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            assert len(sdk.objects) == 4
    finally:
        outputs.store.close()
