"""Explicit real CNN output qualification; never collected by ordinary pytest.

New synthetic explicitly selected source and composition, one epoch each. The sole injected
fault discards an actual committed metadata response after self-revoking this
new output session. No old tasks, objects, bucket policies or deployment change.
"""

import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import onnx  # noqa: F401 -- qualified native initialization order
from botocore.exceptions import ConnectionClosedError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from scripts.verify_minio_publication import ENDPOINT, inventory, revoke, sdk
from tests.service.cnn_publication_samples import (
    cnn_temporal_request,
    source_request,
    validate_variant,
)
from tests.service.minio_publication_acceptance import preserved, publication_api
from tests.service.s3_recovery_support import terminal


def verify_http(*, output, config, config_path, common, writer, replacement, tag, owner, cnn_variant=None, cnn_saved_lstm=False):
    if sys.platform != "linux" or sys.version_info[:3] != (3, 8, 20):
        raise ValueError("Linux Python3.8.20 required for real CNN acceptance")
    validate_variant(config, cnn_variant, saved_lstm=cnn_saved_lstm)
    version = "v6" if cnn_saved_lstm else "v5" if cnn_variant else "v4"
    metadata_version = "v3" if cnn_saved_lstm else "v2" if cnn_variant else "v1"
    jobs = output / "jobs"
    source_body, source_data = source_request(output, cnn_variant, idempotency_key="real-cnn-output-source")
    with TestClient(create_app(jobs_dir=jobs)) as api:
        response = api.post("/production-orders", json=source_body)
        assert response.status_code == 202, response.text
        source_id = response.json()["job_id"]
        source_state = terminal(api, source_id)
        assert source_state["status"] == "succeeded", source_state
        source = jobs / source_id
        body = cnn_temporal_request(api, source, output, cnn_variant, saved_lstm=cnn_saved_lstm)
    source_files = preserved(source)
    body["idempotency_key"] = "real-cnn-output-root"
    data = Path(unquote(urlsplit(body["data_bindings"]["cnn.training_data"]["uri"]).path))
    repository = ProductionOrderRepository(jobs)
    source_record = repository.get_run_with_order(source_id)
    committed, checks = [], []
    with closing(sdk(common, writer)) as client:
        def lose_metadata_reply(model, parsed, context, **_):
            key = context.get("s3_redirect", {}).get("params", {}).get("Key", "")
            if model.name == "PutObject" and key.endswith("/inference_metadata.json") and not committed:
                assert parsed.get("VersionId"), "CNN metadata PUT did not commit"
                committed.append(dict(key=key, version_id=parsed["VersionId"]))
                revoke(config.profile, writer, tag)
                raise ConnectionClosedError(endpoint_url=ENDPOINT)

        client.meta.events.register("after-call.s3.PutObject", lose_metadata_reply)
        outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=client))
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders/validate", json=body)
            assert response.status_code == 200 and response.json()["submission_ready"], response.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert committed and failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            assert set(failed["publication"]["objects"]) == {"model", "model_card"}
            original = repository.get_run_with_order(root)
            before = preserved(jobs / root)
            assert "inference_metadata.json" in before
            # This executor stores resume.json -> immutable UUID-named .pt,
            # not a file literally named "checkpoint". Check the recorded
            # asset bytes, never mistake the inference model.pt for recovery.
            resumes = list((jobs / root / "cnn_temporal_training").glob("*-resume.json"))
            assert len(resumes) == 1
            resume = json.loads(resumes[0].read_bytes())
            checkpoint = resumes[0].parent / resume["checkpoint_file"]
            assert checkpoint.parent == resumes[0].parent and checkpoint.name == resume["checkpoint_file"]
            assert resume["completed_epoch"] == 1 and checkpoint.stat().st_size == resume["size_bytes"]
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == resume["sha256"]
            assert before[checkpoint.relative_to(jobs / root).as_posix()] == resume["sha256"]
            stages = StageManifestStore(jobs / root / "stages").list()
            assert all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
            receipt = next(s["outputs"]["inference_metadata"] for s in stages if s["node_id"] == "lstm")
            intent = json.loads(original["run"]["s3_publication"]["intent_json"])
            assert intent["schema_version"] == "s3-publication-intent-" + version
            if cnn_variant or cnn_saved_lstm:
                assert intent["variant_scope"] == config.variant_scope
            assert intent["objects"]["inference_metadata"] == receipt
            denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "revoked-cnn-output"})
            assert denied.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 2, denied.text
            assert repository.get_run_with_order(root) == original and preserved(jobs / root) == before
        client.meta.events.unregister("after-call.s3.PutObject", lose_metadata_reply)
    checks.extend(["actual_" + (cnn_variant or "preset") + "_CNN_and_frozen_combination_one_CPU_epoch_each",
                   "real_metadata_commit_then_only_new_session_revoked_and_SDK_reply_discarded",
                   "revoked_retry409_no_new_Run_original_worker_receipt_matches_" + version + "_intent"])
    partial = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
    assert len(partial) == 3 and any(r[0] == committed[0]["key"] and r[1] == committed[0]["version_id"] for r in partial)
    data.rename(data.with_suffix(".unavailable"))
    source_data.rename(source_data.with_suffix(".unavailable"))
    held_source = source.with_name(source.name + "-unavailable")
    source.rename(held_source)
    try:
        with publication_api(output, config_path, config.sha256, replacement) as api:
            response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "cnn-only-publication"})
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            succeeded = terminal(api, child)
            assert succeeded["status"] == "succeeded" and succeeded["publication"]["publication_only"], succeeded
            assert succeeded["publication"]["source_run_id"] == root
            assert set(succeeded["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
            assert succeeded["acceptance"] == failed["acceptance"] and succeeded["summary"] == failed["summary"]
            assert not source.exists() and not data.exists() and not source_data.exists()
            assert preserved(jobs / root) == before and repository.get_run_with_order(root) == original
            assert api.get(f"/jobs/{root}").json() == failed
            assert not StageManifestStore(jobs / child / "stages").list()
            assert not (jobs / child / "inference_metadata.json").exists() and not (jobs / child / "onnx").exists()
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            retry_record = repository.get_run_with_order(child)
            assert retry_record["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication"]["intent_json"]
            replay = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "cnn-only-publication"})
            assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
            assert len(api.get("/jobs").json()["jobs"]) == 3
            for route in ("/jobs", "/production-orders", "/production-orders/" + succeeded["order_id"]):
                response = api.get(route)
                assert response.status_code == 200
                assert all(value not in response.text for value in [*writer.values(), *replacement.values(), "intent_json"])
            with S3RemoteArtifactStore.connect(config.profile, **replacement) as store:
                for role, receipt in succeeded["publication"]["objects"].items():
                    with store.open_reader(receipt["uri"]) as stream:
                        payload = stream.read()
                    assert len(payload) == receipt["size_bytes"]
                    assert "sha256:" + hashlib.sha256(payload).hexdigest() == receipt["checksum"]
                    if role in {"model", "model_card", "inference_metadata"}:
                        name = {"model": "onnx/blackbox_step.onnx", "model_card": "card.json",
                                "inference_metadata": "inference_metadata.json"}[role]
                        assert payload == (jobs / root / name).read_bytes()
                    if role == "inference_metadata":
                        description = json.loads(payload)
                        assert description["schema_version"] == "cnn-temporal-inference-metadata-" + metadata_version
                        if cnn_variant:
                            assert description["cnn_source_evidence"]["structure"]["component_definition"] == source_body[
                                "recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
                        if cnn_saved_lstm:
                            assert description["lstm_definition"] == body["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"]
                            assert description["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
                        assert description["execution_shape"] == "cnn_temporal_v1" and "component" not in description
                        assert description["source_run_id"] == root and description["cnn_source"]["source_job_id"] == source_id
                        assert description["inference"]["state"] == "none"
                        binding = body["data_bindings"]["cnn.training_data"]
                        assert description["source_data"]["cnn.training_data"] == {
                            k: binding[k] for k in ("artifact_id", "version", "checksum")}
                    elif role == "manifest":
                        manifest = json.loads(payload)
                        assert manifest["schema_version"] == "s3-run-manifest-" + version
                        if cnn_variant or cnn_saved_lstm:
                            assert manifest["variant_scope"] == config.variant_scope
                        assert manifest["execution_shape"] == "cnn_temporal_v1" and "component" not in manifest
            final = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
            assert len(final) == 4 and all(row in final for row in partial)
    finally:
        held_source.rename(source)
    assert preserved(source) == source_files and repository.get_run_with_order(source_id) == source_record
    checks.extend(["independent_serve_HTTP_retry_without_original_CNN_or_either_training_input",
                   "original_model_card_metadata_checkpoints_source_CNN_and_Run_intent_budget_preserved",
                   "no_retry_training_new_stages_model_copy_or_metadata_backfill",
                   "four_roles_fixed_version_full_read_size_digest_identity_verified",
                   "committed_metadata_version_reused_no_duplicate_object_idempotent_retry"])
    return dict(checks=checks, root_job_id=root, retry_job_id=child, cnn_source_job_id=source_id,
                training_executed=True, training_epochs=1, cnn_source_training_epochs=1,
                retry_training_executed=False, algorithm_http_verified=True,
                http_transport="root_TestClient_default_node_process_retry_real_loopback_CLI",
                failed_run=failed, succeeded_run=succeeded, original_files=before, cnn_source_files=source_files,
                committed_metadata=committed[0])
