"""Custom single LSTM publication at existing HTTP and storage boundaries."""

import hashlib
import json
from contextlib import nullcontext
from unittest.mock import patch

import onnx  # noqa: F401 -- retain native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_designed_chain import request
from tests.service.test_s3_publication_service_cpu import output_service


def publication_request(root):
    body = request(root)
    body["data_bindings"]["network.training_data"] = ArtifactRef.from_local_file(
        "lstm-windows", root / "windows.parquet", kind="dataset", format="parquet",
        version="synthetic-v1", metadata={"contract_id": "timeseries-supervised-v1"},
    ).to_dict()
    return body


def test_custom_lstm_original_definition_and_artifacts_survive_publication_retry(tmp_path):
    import torch

    outputs, sdk = output_service()
    body = publication_request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["epochs"] = 1
    definition = parameters["component_definition"]
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            checked = api.post("/production-orders/validate", json=body)
            assert checked.status_code == 200, checked.text
            assert checked.json()["valid"] and checked.json()["submission_ready"], checked.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            failed = _wait(api, root)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            original = repository.get_run_with_order(root)
            assert original["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"] == definition
            snapshot = torch.load(jobs / root / "lstm/lstm_blackbox.pt", map_location="cpu", weights_only=True)
            assert snapshot["model_config"]["component_definition"] == definition
            card = json.loads((jobs / root / "card.json").read_text("utf-8"))
            assert card["job_id"] == root
            assert card["input_variables"] == ["speed", "fuel"] and card["output_variables"] == ["thrust"]
            files = {p.relative_to(jobs / root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / root).rglob("*") if p.is_file() and p.name != "status.json"}
            assert "checkpoints/best.pt" in files and "onnx/blackbox_step.onnx" in files
            (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
            retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "custom-publish-only"})
            assert retried.status_code == 202, retried.text
            child = retried.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded", result
            assert result["publication"]["publication_only"] is True and result["publication"]["source_run_id"] == root
            assert result["summary"] == failed["summary"] and result["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == original
            assert {name: hashlib.sha256((jobs / root / name).read_bytes()).hexdigest() for name in files} == files
            assert not (jobs / child / "onnx").exists()
            for role, local in [("model", "onnx/blackbox_step.onnx"), ("model_card", "card.json")]:
                receipt = result["publication"]["objects"][role]
                assert receipt["checksum"] == "sha256:" + files[local]
            assert len(sdk.objects) == 3 and sum(k.endswith("model.onnx") for k in sdk.puts) == 1
            assert api.post(f"/jobs/{root}/retry", json={"idempotency_key": "custom-publish-only"}).json()["job_id"] == child
    finally:
        outputs.store.close()


@pytest.mark.parametrize("fault", ["digest", "missing-digest", "structure", "hidden_dims", "dropout", "hpo", "variables", "budget", "gpu"])
def test_custom_output_configuration_does_not_bypass_production_admission(tmp_path, fault):
    from dsnnml.domain.lstm_architecture import validate_lstm_definition
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    outputs, sdk = output_service()
    body = request(tmp_path)
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    definition = parameters["component_definition"]
    if fault == "digest":
        definition["component_version"] = "changed-without-new-digest"
    elif fault == "missing-digest":
        definition.pop("definition_sha256")
    elif fault == "structure":
        definition["architecture"]["bidirectional"] = True
    elif fault in {"hidden_dims", "dropout", "hpo"}:
        parameters[fault] = {"hidden_dims": [8, 4], "dropout": 0, "hpo": {}}[fault]
    elif fault == "variables":
        parameters["input_variables"] = ["speed", "speed"]
    elif fault == "budget":
        definition.pop("definition_sha256")
        definition["architecture"]["hidden_dims"] = [1024] * 8
        parameters["component_definition"] = validate_lstm_definition(definition, require_digest=False)
    else:
        body["device"] = "cuda:0"
    try:
        discovery = (patch.object(ComputeDeviceRuntime, "catalog", side_effect=AssertionError("custom gate must precede hardware discovery"))
                     if fault == "gpu" else nullcontext())
        with discovery as probe, TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 422, response.text
            if fault == "gpu":
                assert response.json()["error"]["code"] == "COMPUTE_DEVICE_UNSUPPORTED", response.text
                assert "LSTM" in response.json()["error"]["message"] and "CPU" in response.json()["error"]["message"]
                probe.assert_not_called()
            assert api.get("/jobs").json()["jobs"] == []
            assert not sdk.objects and not sdk.puts
    finally:
        outputs.store.close()


def test_custom_output_preflight_is_ready_without_training(tmp_path):
    from dsnnml.service.job_manager import JobManager

    outputs, sdk = output_service()
    body = publication_request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    original = json.loads(json.dumps(body))
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    try:
        with patch.object(JobManager, "submit_production_order", side_effect=AssertionError("preflight must not submit")), \
                patch.object(DefaultJobRunner, "__call__", side_effect=AssertionError("preflight must not train")), \
                TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner, s3_outputs=outputs)) as api:
            checked = api.post("/production-orders/validate", json=body)
            assert checked.status_code == 200, checked.text
            assert checked.json()["valid"] and checked.json()["submission_ready"], checked.text
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert body == original and not sdk.objects and not sdk.puts
    finally:
        outputs.store.close()


def test_custom_preparation_failure_recovers_fixed_definition_only_after_source_recheck(tmp_path):
    import sqlite3
    from contextlib import closing

    outputs, sdk = output_service()
    sdk.fail_card_once = False
    body = request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_custom_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic custom intent commit failure'); END""")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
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
            files = {p.relative_to(jobs / root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / root).rglob("*") if p.is_file() and p.name != "status.json"}
            assert not sdk.objects and not sdk.puts
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("DROP TRIGGER fail_custom_intent")
            (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
            card, held = jobs / root / "card.json", jobs / root / "card.test-held"
            card.rename(held)
            try:
                denied = api.post(f"/jobs/{root}/retry", json={})
                assert denied.status_code == 409, denied.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert repository.get_run_with_order(root) == original
                assert not sdk.objects and not sdk.puts
            finally:
                held.rename(card)
            retried = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "custom-prepare-only"})
            assert retried.status_code == 202, retried.text
            child = retried.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded" and result["publication"]["publication_only"] is True, result
            assert result["summary"] == failed["summary"] and result["acceptance"] == failed["acceptance"]
            assert repository.get_run_with_order(root) == original
            updated = repository.get_run_with_order(child)
            assert updated["order"] == original["order"]
            assert updated["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication_preparation"]["intent_json"]
            assert [item["run_id"] for item in updated["run"]["s3_publication_retry"]["ancestors"]] == [root]
            assert {name: hashlib.sha256((jobs / root / name).read_bytes()).hexdigest() for name in files} == files
            assert not (jobs / child / "onnx").exists() and len(sdk.objects) == 3
    finally:
        outputs.store.close()
