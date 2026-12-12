"""Explicit field original artifacts and publication-only retry over HTTP."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import onnx  # noqa: F401 -- native import ordering
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.field_acceptance_support import graph_request
from tests.service.test_s3_fixed_field_output_http import original_files
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_service_cpu import MemoryS3

ROOT = Path(__file__).resolve().parents[2]


def graph_outputs(root, *, sdk=None, budget=None):
    raw = json.loads((ROOT / "contracts/examples/s3-publication-graph-field-service.json").read_text("utf-8"))
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "graph-output-config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def test_default_graph_original_receipt_survives_publication_only_http_retry(tmp_path):
    outputs, sdk = graph_outputs(tmp_path)
    body, data = graph_request(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
            assert set(failed["publication"]["objects"]) == {"model"}
            original = repository.get_run_with_order(root)
            files = original_files(jobs / root)
            stages = StageManifestStore(jobs / root / "stages").list()
            decoder = next(s for s in stages if s["node_id"] == "reconstruct")
            assert decoder["execution_runtime"] == dict(run_id=root, device="cpu", executor="node_process")
            intent = json.loads(original["run"]["s3_publication"]["intent_json"])
            assert intent["objects"]["inference_metadata"] == decoder["outputs"]["inference_metadata"]
            metadata = json.loads((jobs / root / "inference_metadata.json").read_bytes())
            assert metadata["source_run_id"] == root
            assert metadata["schema_version"] == "graph-field-inference-metadata-v1"
            assert metadata["topology"]["physical_coordinates"] is None
            data.rename(data.with_suffix(".unavailable"))
            request = {"idempotency_key": "graph-publication-only"}
            retry = api.post(f"/jobs/{root}/retry", json=request)
            assert retry.status_code == 202, retry.text
            child = retry.json()["job_id"]
            done = terminal(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            assert done["publication"]["source_run_id"] == root
            assert set(done["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
            assert not (jobs / child / "inference_metadata.json").exists()
            assert not StageManifestStore(jobs / child / "stages").list()
            manifest = json.loads(next(payload for key, payload in sdk.objects.items() if key.endswith("manifest.json")))
            assert manifest["component"] == "GNNTopologyModel" and manifest["schema_version"] == "s3-run-manifest-v2"
            assert len(sdk.objects) == 4
            replay = api.post(f"/jobs/{root}/retry", json=request)
            assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
            assert len(api.get("/jobs").json()["jobs"]) == 2
    finally:
        outputs.store.close()


def test_graph_metadata_multigeneration_retry_retains_ancestors_partial_objects_and_rejects_tamper(
        tmp_path, *, output_factory=graph_outputs, request_factory=graph_request, failure_role="inference_metadata"):
    class FailMetadataTwice(MemoryS3):
        failures = 2

        def put_object(self, **request):
            if request["Key"].endswith(failure_role + ".json") and self.failures:
                self.failures -= 1
                self.puts.append(request["Key"])
                raise ClientError({"Error": {"Code": "AccessDenied"},
                                   "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = FailMetadataTwice()
    sdk.fail_card_once = False
    outputs, _ = output_factory(tmp_path, sdk=sdk)
    body, data = request_factory(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            assert set(failed["publication"]["objects"]) == (
                {"model", "model_card", "inference_metadata"} if failure_role == "manifest" else {"model", "model_card"})
            original = repository.get_run_with_order(root)
            files, objects, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
            data.rename(data.with_suffix(".unavailable"))
            metadata = jobs / root / "inference_metadata.json"
            raw = metadata.read_bytes()
            held = metadata.with_suffix(".held")
            metadata.rename(held)
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == objects and sdk.puts == puts
            finally:
                held.rename(metadata)
            metadata.write_bytes(raw.replace(b"node_major", b"wrongmajor"))
            try:
                refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "tampered"})
                assert refused.status_code == 409, refused.text
                assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == objects and sdk.puts == puts
            finally:
                metadata.write_bytes(raw)
            retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "second"})
            assert retry.status_code == 202, retry.text
            second = retry.json()["job_id"]
            failed_again = terminal(api, second)
            assert failed_again["status"] == "failed" and failed_again["publication"]["publication_only"], failed_again
            second_evidence = repository.get_run_with_order(second)
            retry = api.post(f"/jobs/{second}/retry", json={"idempotency_key": "third"})
            assert retry.status_code == 202, retry.text
            third = retry.json()["job_id"]
            done = terminal(api, third)
            assert done["status"] == "succeeded" and done["attempt"] == 3, done
            target = repository.get_run_with_order(third)
            assert [a["run_id"] for a in target["run"]["s3_publication_retry"]["ancestors"]] == [second, root]
            assert target["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication"]["intent_json"]
            assert repository.get_run_with_order(root) == original
            assert repository.get_run_with_order(second) == second_evidence
            assert original_files(jobs / root) == files and all(sdk.objects[k] == v for k, v in objects.items())
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert len(sdk.objects) == 4
            assert sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            assert sum(k.endswith("model_card.json") for k in sdk.puts) == 1
            for child in (second, third):
                assert not StageManifestStore(jobs / child / "stages").list()
                assert not (jobs / child / "inference_metadata.json").exists()
    finally:
        outputs.store.close()


def test_graph_preparation_commit_failure_recovers_original_draft_without_input(
        tmp_path, *, output_factory=graph_outputs, request_factory=graph_request):
    outputs, sdk = output_factory(tmp_path)
    sdk.fail_card_once = False
    body, data = request_factory(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_graph_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic graph intent failure'); END""")
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            original = repository.get_run_with_order(root)
            assert "s3_publication" not in original["run"]
            assert original["run"]["s3_publication_preparation_settlement"]["stop_confirmed"] is True
            files = original_files(jobs / root)
            assert not sdk.puts and not sdk.objects
            data.rename(data.with_suffix(".unavailable"))
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("DROP TRIGGER fail_graph_intent")
            retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "graph-preparation-only"})
            assert retry.status_code == 202, retry.text
            child = retry.json()["job_id"]
            done = terminal(api, child)
            assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
            target = repository.get_run_with_order(child)
            assert target["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication_preparation"]["intent_json"]
            assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
            assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
            assert not StageManifestStore(jobs / child / "stages").list()
            assert not (jobs / child / "inference_metadata.json").exists() and len(sdk.objects) == 4
    finally:
        outputs.store.close()


def test_graph_total_publication_budget_refuses_before_intent_and_never_retrains(
        tmp_path, *, output_factory=graph_outputs, request_factory=graph_request):
    outputs, sdk = output_factory(tmp_path, budget=32768)
    body, data = request_factory(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed" and failed["publication"]["objects"] == {}
            original = repository.get_run_with_order(root)
            assert "s3_publication_required" in original["run"]
            assert "s3_publication" not in original["run"] and "s3_publication_preparation" not in original["run"]
            assert "S3 publication intent rejected" in original["run"]["error"]
            files = original_files(jobs / root)
            assert "inference_metadata.json" in files and "checkpoints/network-gnn.pt" in files
            data.rename(data.with_suffix(".unavailable"))
            refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "no-budget-reset"})
            assert refused.status_code == 409, refused.text
            assert len(api.get("/jobs").json()["jobs"]) == 1 and not sdk.puts and not sdk.objects
            assert original_files(jobs / root) == files and repository.get_run_with_order(root) == original
    finally:
        outputs.store.close()


def test_graph_s3_input_and_output_retry_never_reads_input_again(tmp_path):
    from dsnnml.domain.artifacts import ArtifactRef
    from tests.service.test_s3_field_chain import approved_chain

    outputs, sdk = graph_outputs(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    try:
        with approved_chain(tmp_path) as (body, _, inputs, fixture):
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, s3_outputs=outputs)) as api:
                response = api.post("/production-orders/validate", json=body)
                assert response.status_code == 200 and response.json()["submission_ready"], response.text
                submitted = api.post("/production-orders", json=body)
                assert submitted.status_code == 202, submitted.text
                root = submitted.json()["job_id"]
                failed = terminal(api, root)
                assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
                original = repository.get_run_with_order(root)
                assert len(original["order"]["s3_input_binding"]["bindings"]) == 2
                ref = original["order"]["data_bindings"]["pod.snapshots"]
                local = ArtifactRef.from_value(ref).local_path()
                local.rename(local.with_suffix(".unavailable"))
                fixture.deny_prefix = "data/"
                reads, files = list(fixture.requests), original_files(jobs / root)
                response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "graph-no-input"})
                assert response.status_code == 202, response.text
                child = response.json()["job_id"]
                done = terminal(api, child)
                assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                assert fixture.requests == reads and not StageManifestStore(jobs / child / "stages").list()
                assert repository.get_run_with_order(root) == original and original_files(jobs / root) == files
                metadata = json.loads(next(raw for key, raw in sdk.objects.items() if key.endswith("inference_metadata.json")))
                for key, value in metadata["source_data"].items():
                    assert value == {k: body["data_bindings"][key][k] for k in ("artifact_id", "version", "checksum")}
                assert len(sdk.objects) == 4
    finally:
        outputs.store.close()


@pytest.mark.parametrize("aggregator,pinn,n_vars", [("sage", False, 1), ("gat", True, 1), ("gat", False, 1), ("sage", False, 2)])
def test_graph_preset_variants_publish_actual_export_with_or_without_fixed_pinn(tmp_path, aggregator, pinn, n_vars):
    import numpy as np
    import onnxruntime as ort
    import torch

    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducer, PODReducerConfig

    outputs, sdk = graph_outputs(tmp_path)
    sdk.fail_card_once = False
    body, data = graph_request(tmp_path)
    body["recipe_snapshot"]["nodes"][1]["parameters"].update(aggregator=aggregator, n_heads=2)
    if not pinn:
        body["recipe_snapshot"]["nodes"] = [n for n in body["recipe_snapshot"]["nodes"] if n["component"] != "PINNConstraint"]
        body["acceptance_criteria"] = [c for c in body["acceptance_criteria"] if c["metric"] in {"r2", "relative_l2"}]
    if n_vars == 2:
        with np.load(data, allow_pickle=False) as archive:
            conditions, fields = archive["conditions"].copy(), archive["fields"].copy()
        # Two variables per node; not variable-major concatenation.
        expanded = np.stack([fields, fields * .2 + 3], axis=-1).reshape(len(fields), 16)
        np.savez_compressed(data, conditions=conditions, fields=expanded)
        body["recipe_snapshot"]["nodes"][1]["parameters"].update(n_vars=2, field_variables=["pressure", "temperature"])
        for ref in body["data_bindings"].values():
            ref["checksum"] = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
            ref["metadata"].update(field_columns=16, variable_units={"pressure": "Pa", "temperature": "K"})
    jobs = tmp_path / "jobs"
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            done = terminal(api, root)
            assert done["status"] == "succeeded" and done["publication"]["status"] == "succeeded", done
            assert len(done["publication"]["objects"]) == 4
            metadata = json.loads(next(raw for key, raw in sdk.objects.items() if key.endswith("inference_metadata.json")))
            if n_vars == 2:
                assert metadata["variables"]["outputs"] == ["pressure", "temperature"]
                assert metadata["variables"]["output_units"] == ["Pa", "K"]
                assert metadata["topology"]["layout"] == "node_major_variable_minor"
            payload = torch.load(jobs / root / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
            pod = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
            pod.load_state_dict(payload["pod"]["state_dict"])
            model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).attach_pod(pod).eval()
            model.load_state_dict(payload["state_dict"])
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            exported = next(raw for key, raw in sdk.objects.items() if key.endswith("model.onnx"))
            session = ort.InferenceSession(exported, sess_options=options, providers=["CPUExecutionProvider"])
            values = np.array([[.1, .2, .3, .4], [.3, -.1, .1, .5], [.4, .5, .2, .1], [.2, .1, -.1, .6]], dtype=np.float32)
            for batch in (1, 2, 4):
                with torch.no_grad():
                    expected = model.reconstruct(torch.from_numpy(values[:batch])).numpy()
                actual = session.run(["field"], {"cond": values[:batch]})[0]
                assert actual.shape == (batch, 8 * n_vars)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    finally:
        outputs.store.close()


def test_cli_help_distinguishes_explicit_field_optional_fixed_pinn():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
                            env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert "GNNTopologyModel" in result.stdout and "固定场PINN" in result.stdout
    assert "FieldSurrogate" in result.stdout and "其它组合" in result.stdout


@pytest.mark.parametrize("excluded", ["gpu", "definition", "pod_definition", "incremental", "hpo", "architecture",
                                     "extra_node", "edge", "fmu", "control", "resume", "adaptive_pinn", "decoder_parameters"])
def test_graph_output_selection_does_not_grant_other_routes(tmp_path, excluded):
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext

    body, _ = graph_request(tmp_path)
    outputs, sdk = graph_outputs(tmp_path)
    jobs = tmp_path / "unused-jobs"
    manager = JobManager(jobs, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", jobs, jobs / "events.jsonl", jobs / "card.json")
    try:
        assert outputs.matches(manager, context, body)
        nodes = body["recipe_snapshot"]["nodes"]
        if excluded == "gpu":
            context.device = "cuda:0"  # Selection only: never initializes CUDA.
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
        elif excluded == "adaptive_pinn":
            nodes[2]["parameters"]["weight_strategy"] = "adaptive"
        else:
            nodes[3]["parameters"] = {"unqualified": True}
        # Not a claim that malformed variants are valid production requests.
        assert not outputs.matches(manager, context, body)
        assert manager.list() == [] and not sdk.objects and not sdk.puts
    finally:
        manager.shutdown()
        outputs.store.close()
