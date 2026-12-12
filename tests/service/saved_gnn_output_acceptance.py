"""Explicit VAR-04 candidate only; not ordinary main-service admission tests."""

import hashlib
import json

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from tests.domain.test_gnn_architecture import draft
from tests.service.minio_field_publication_acceptance import variant_request
from tests.service.test_s3_fixed_field_output_http import original_files
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_service_cpu import MemoryS3
from tests.service.test_s3_saved_gnn_publication_contract import saved_gnn_configuration


def saved_outputs(root, *, sdk=None, budget=None):
    raw = saved_gnn_configuration()
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "saved-gnn-output.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def saved_request(root, variant="sage-no-pinn"):
    body, data, aggregator, _ = variant_request(root, variant)
    parameters = next(n["parameters"] for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    for key in STRUCTURAL_FIELDS:
        parameters.pop(key, None)
    parameters["component_definition"] = validate_gnn_definition(draft(aggregator), require_digest=False)
    return body, data


@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars"])
def test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training(
        tmp_path, variant, *, request_factory=saved_request, export_checker=None, metadata_checker=None,
        output_factory=saved_outputs, contract_version="v7", variant_scope="graph_saved_gnn", metadata_version="v2"):
    from tests.service.test_graph_field_saved_gnn_metadata import (
        test_saved_gnn_export_batches_match_original_checkpoint as check_numeric,
    )

    outputs, sdk = output_factory(tmp_path)
    body, data = request_factory(tmp_path, variant)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with outputs.store, TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
        preflight = api.post("/production-orders/validate", json=body)
        assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run = response.json()["job_id"]
        failed = terminal(api, run)
        assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
        assert set(failed["publication"]["objects"]) == {"model"}
        original = repository.get_run_with_order(run)
        files = original_files(jobs / run)
        stages = StageManifestStore(jobs / run / "stages").list()
        decoder = next(s for s in stages if s["node_id"] == "reconstruct")
        metadata = json.loads((jobs / run / "inference_metadata.json").read_bytes())
        definition = next(n["parameters"]["component_definition"] for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
        assert metadata["schema_version"] == "graph-field-inference-metadata-" + metadata_version
        assert metadata["gnn_definition"] == definition
        if metadata_checker is not None:
            metadata_checker(metadata, body)
        intent = json.loads(original["run"]["s3_publication"]["intent_json"])
        assert intent["schema_version"] == "s3-publication-intent-" + contract_version and intent["variant_scope"] == variant_scope
        assert intent["objects"]["inference_metadata"] == decoder["outputs"]["inference_metadata"]
        check_numeric((jobs / run, data, original["order"]))
        data.rename(data.with_suffix(".unavailable"))
        request = {"idempotency_key": "saved-gnn-publication-only"}
        retry = api.post(f"/jobs/{run}/retry", json=request)
        assert retry.status_code == 202, retry.text
        child = retry.json()["job_id"]
        done = terminal(api, child)
        assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
        assert done["publication"]["source_run_id"] == run
        assert set(done["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
        assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
        assert original_files(jobs / run) == files and repository.get_run_with_order(run) == original
        assert not StageManifestStore(jobs / child / "stages").list()
        assert not (jobs / child / "inference_metadata.json").exists()
        manifest = json.loads(next(raw for key, raw in sdk.objects.items() if key.endswith("manifest.json")))
        assert manifest["schema_version"] == "s3-run-manifest-" + contract_version and manifest["variant_scope"] == variant_scope
        assert manifest["component"] == "GNNTopologyModel" and len(sdk.objects) == 4
        exported = next(raw for key, raw in sdk.objects.items() if key.endswith("model.onnx"))
        assert exported == (jobs / run / intent["objects"]["model"]["path"]).read_bytes()
        if export_checker is not None:
            export_checker(exported, jobs / run)
        assert next(raw for key, raw in sdk.objects.items() if key.endswith("inference_metadata.json")) == (jobs / run / "inference_metadata.json").read_bytes()
        replay = api.post(f"/jobs/{run}/retry", json=request)
        assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        assert len(api.get("/jobs").json()["jobs"]) == 2


@pytest.mark.parametrize("excluded", ["gpu", "definition", "preset", "pod_definition", "shadow", "incremental", "hpo", "architecture",
                                     "extra_node", "edge", "fmu", "control", "resume", "decoder_parameters", "no_order",
                                     "unversioned", "checksum", "extra_binding", "source_identity", "boolean_alignment"])
def test_v7_selection_does_not_grant_other_routes(
        tmp_path, excluded, *, request_factory=saved_request, output_factory=saved_outputs):
    import copy

    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext

    body, _ = request_factory(tmp_path)
    body["order_id"] = "saved-gnn-scope"
    outputs, sdk = output_factory(tmp_path)
    jobs = tmp_path / "unused-jobs"
    manager = JobManager(jobs, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", jobs, jobs / "events.jsonl", jobs / "card.json")
    try:
        assert outputs.matches(manager, context, body)
        nodes = body["recipe_snapshot"]["nodes"]
        network = next(n for n in nodes if n["component"] == "GNNTopologyModel")
        if excluded == "gpu":
            context.device = "cuda:0"  # Selection only, no GPU initialization.
        elif excluded == "preset":
            definition = network["parameters"].pop("component_definition")
            network["parameters"].update({k: definition["architecture"][k] for k in STRUCTURAL_FIELDS})
        elif excluded in {"definition", "incremental", "hpo", "architecture"}:
            network["parameters"]["component_definition" if excluded == "definition" else excluded] = {}
        elif excluded == "shadow":
            network["parameters"]["n_layers"] = 1
        elif excluded == "pod_definition":
            next(n for n in nodes if n["component"] == "PODReducer")["parameters"]["component_definition"] = {}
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
        elif excluded == "decoder_parameters":
            next(n for n in nodes if n["component"] == "PODDecoder")["parameters"] = {"unqualified": True}
        elif excluded == "no_order":
            body.pop("order_id")
        elif excluded in {"unversioned", "checksum"}:
            for ref in body["data_bindings"].values():
                ref["version" if excluded == "unversioned" else "checksum"] = ""
        elif excluded == "extra_binding":
            body["data_bindings"]["other.data"] = copy.deepcopy(body["data_bindings"]["pod.snapshots"])
        elif excluded == "source_identity":
            body["data_bindings"]["network.conditions"]["version"] = "unrelated"
        else:
            body["data_bindings"]["pod.snapshots"]["metadata"]["n_vars"] = 1
            body["data_bindings"]["network.conditions"]["metadata"]["n_vars"] = True
        assert not outputs.matches(manager, context, body)
        assert manager.list() == [] and not sdk.puts and not sdk.objects
    finally:
        manager.shutdown()
        outputs.store.close()


@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_v7_multigeneration_keeps_partial_bytes_and_refuses_tamper(tmp_path, role):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_metadata_multigeneration_retry_retains_ancestors_partial_objects_and_rejects_tamper as verify,
    )

    verify(tmp_path, output_factory=saved_outputs, request_factory=saved_request, failure_role=role)


def test_v7_preparation_failure_recovers_original_files_without_training(tmp_path):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_preparation_commit_failure_recovers_original_draft_without_input as verify,
    )

    verify(tmp_path, output_factory=saved_outputs, request_factory=saved_request)


def test_v7_total_budget_refuses_retry_and_never_retrains(tmp_path):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_total_publication_budget_refuses_before_intent_and_never_retrains as verify,
    )

    verify(tmp_path, output_factory=saved_outputs, request_factory=saved_request)


def test_v7_missing_stop_proof_refuses_retry_and_preserves_original(
        tmp_path, *, request_factory=saved_request, output_factory=saved_outputs):
    import sqlite3
    from contextlib import closing

    outputs, sdk = output_factory(tmp_path)
    body, data = request_factory(tmp_path)
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with outputs.store, TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
        submitted = api.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        root = submitted.json()["job_id"]
        failed = terminal(api, root)
        assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
        original = repository.get_run_with_order(root)
        before, partial, puts = original_files(jobs / root), dict(sdk.objects), list(sdk.puts)
        data.rename(data.with_suffix(".unavailable"))
        changed = json.loads(json.dumps(original["run"]))
        changed.pop("s3_publication_execution")
        with closing(sqlite3.connect(repository.db_path)) as connection, connection:
            connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(changed), root))
        try:
            refused = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing-stop"})
            assert refused.status_code == 409, refused.text
            assert len(api.get("/jobs").json()["jobs"]) == 1 and sdk.objects == partial and sdk.puts == puts
            assert repository.get_run(root) == changed and original_files(jobs / root) == before
        finally:
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(original["run"]), root))
