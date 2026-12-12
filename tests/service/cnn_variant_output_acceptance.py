"""Explicit VAR-02 candidate CPU/HTTP acceptance, not ordinary collection.

Use the separately recorded source candidate until real S3 admission is earned.
The external in-memory S3 adapter never replaces training or recovery services.
"""

import hashlib
import json

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_s3_cnn_temporal_output_http import cnn_request
from tests.service.test_s3_cnn_variant_publication_contract import variant_configuration
from tests.service.test_s3_fixed_field_output_http import original_files
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_service_cpu import MemoryS3


def variant_outputs(root, sdk=None, budget=None):
    path = root / "variant-output.json"
    raw = variant_configuration()
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
def test_v5_custom_cnn_original_receipt_and_publication_only_http_retry(
        trained_source, tmp_path, request_body=None, *, output_factory=variant_outputs,
        request_factory=cnn_request, version="v5", metadata_version="v2", scope="custom_cnn_preset_lstm"):
    outputs, sdk = output_factory(tmp_path)
    jobs, source_before = trained_source.parent, files(trained_source)
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            body = request_factory(api, trained_source, tmp_path) if request_body is None else request_body
            checked = api.post("/production-orders/validate", json=body)
            assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert failed["status"] == "failed" and failed.get("publication", {}).get("status") == "failed", failed
            assert set(failed["publication"]["objects"]) == {"model"}
            record = repository.get_run_with_order(root)
            before = original_files(jobs / root)
            intent = json.loads(record["run"]["s3_publication"]["intent_json"])
            assert intent["schema_version"] == "s3-publication-intent-" + version
            assert intent["variant_scope"] == scope
            stage = next(s for s in StageManifestStore(jobs / root / "stages").list() if s["node_id"] == "lstm")
            assert intent["objects"]["inference_metadata"] == stage["outputs"]["inference_metadata"]
            description = json.loads((jobs / root / "inference_metadata.json").read_bytes())
            assert description["schema_version"] == "cnn-temporal-inference-metadata-" + metadata_version
            definition = json.loads((trained_source / "order.json").read_bytes())["recipe_snapshot"]["nodes"][0]["parameters"].get("component_definition")
            assert description["cnn_source_evidence"]["structure"].get("component_definition") == definition
            if scope == "custom_cnn_preset_lstm":
                assert definition is not None
            if scope == "cnn_saved_lstm":
                assert description["lstm_definition"] == body["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"]
                assert description["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
            data = ArtifactRef.from_value(body["data_bindings"]["cnn.training_data"]).local_path(verify_checksum=False)
            held_data, held_source = data.with_suffix(".held"), trained_source.with_name(trained_source.name + "-held")
            data.rename(held_data)
            try:
                trained_source.rename(held_source)
                try:
                    retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "variant-publication-only"})
                    assert retried.status_code == 202, retried.text
                    child = retried.json()["job_id"]
                    done = terminal(api, child)
                    assert done["status"] == "succeeded" and done["publication"]["publication_only"], done
                    assert done["summary"] == failed["summary"] and done["acceptance"] == failed["acceptance"]
                    assert repository.get_run_with_order(root) == record and original_files(jobs / root) == before
                    assert not StageManifestStore(jobs / child / "stages").list()
                    assert not (jobs / child / "onnx").exists() and not (jobs / child / "inference_metadata.json").exists()
                    assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
                    manifest = json.loads(next(v for k, v in sdk.objects.items() if k.endswith("manifest.json")))
                    assert manifest["schema_version"] == "s3-run-manifest-" + version
                    assert manifest["variant_scope"] == scope
                    assert len(sdk.objects) == 4 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
                finally:
                    held_source.rename(trained_source)
            finally:
                held_data.rename(data)
        assert files(trained_source) == source_before
    finally:
        outputs.store.close()


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_v5_three_generations_preserve_ancestors_and_reject_changed_metadata(trained_source, tmp_path, role):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_three_publication_generations_keep_original_budget_and_refuse_tamper,
    )

    test_cnn_three_publication_generations_keep_original_budget_and_refuse_tamper(
        trained_source, tmp_path, role, output_factory=variant_outputs)


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
def test_v5_preparation_failure_recovers_without_training(trained_source, tmp_path):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_preparation_commit_failure_recovers_without_source_or_training,
    )

    test_cnn_preparation_commit_failure_recovers_without_source_or_training(
        trained_source, tmp_path, output_factory=variant_outputs)


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
@pytest.mark.parametrize("failure", ["budget", "stop_proof"])
def test_v5_budget_or_missing_stop_proof_refuses_retry(trained_source, tmp_path, failure):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_publication_refuses_budget_reset_or_invented_stop,
    )

    test_cnn_publication_refuses_budget_reset_or_invented_stop(
        trained_source, tmp_path, failure, output_factory=variant_outputs)


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
@pytest.mark.parametrize("excluded", ["gpu", "definition", "extra_node", "edge", "fmu", "control", "resume",
                                     "joint", "no_order", "unversioned", "checksum", "extra_binding"])
def test_v5_selection_does_not_grant_other_routes(trained_source, tmp_path, excluded):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_output_selection_does_not_grant_other_routes,
    )

    test_cnn_output_selection_does_not_grant_other_routes(
        trained_source, tmp_path, excluded, output_factory=variant_outputs)
