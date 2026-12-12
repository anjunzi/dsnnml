"""Preparation stop facts alone never authorize existing HTTP retry."""

import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- retain qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from tests.service.test_s3_publication_preparation import required_source


def test_budget_failure_before_intent_is_publicly_failed_without_recovery_permission(tmp_path):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint
    from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_config import load_publication_config
    from dsnnml.service.s3_publication_intent import MANIFEST_BUDGET_BYTES, S3PublicationIntentError
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_lstm_snapshot_api import _request
    from tests.service.test_s3_production_inputs import terminal
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    raw = json.loads((Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json").read_bytes())
    # Original nonempty files plus the fixed 32 KiB manifest reservation exceed
    # this legal budget before any preparation intent or remote write exists.
    raw["profile"].update(max_object_bytes=32768, max_publication_bytes=32768)
    config_path = tmp_path / "output.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(config_path, sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    sdk = MemoryS3()
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    body = _request(tmp_path)
    body["data_bindings"]["network.training_data"] = ArtifactRef.from_local_file(
        "lstm-windows", tmp_path / "windows.parquet", kind="dataset", format="parquet", version="synthetic-v1",
        metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    body.update(initialization_policy="fresh", device="cpu")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    jobs = tmp_path / "jobs"
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            failed = terminal(api, job_id)
            assert failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed", failed
            assert failed["publication"]["objects"] == {} and not sdk.puts
            # Prove this is a budget rejection, not a prior training/export or
            # unrelated preparation failure which happens to share the status.
            root = jobs / job_id
            files = {"model": "onnx/blackbox_step.onnx", "model_card": "card.json"}
            original = {name: (root / name).read_bytes() for name in files.values()}
            assert all(0 < len(data) <= config.profile.max_object_bytes for data in original.values())
            onnx.checker.check_model(original[files["model"]])
            assert json.loads(original[files["model_card"]])["acceptance"] == failed["acceptance"]
            required = sum(len(data) for data in original.values()) + MANIFEST_BUDGET_BYTES
            assert required > config.profile.max_publication_bytes
            record = ProductionOrderRepository(jobs).get_run_with_order(job_id)
            args = dict(source_root=root.absolute(), source_run_id=job_id, order_id=record["order"]["order_id"],
                        order_checksum="sha256:" + _fingerprint(record["order"]), files=files)
            with pytest.raises(S3PublicationIntentError, match="intent rejected"):
                freeze_publication_intent(config=config, **args)
            # A separate test-only config changes just the total budget. It is
            # never installed on the service, persisted as a Run, or uploaded.
            enough = json.loads(config_path.read_text("utf-8"))
            enough["profile"]["max_publication_bytes"] = required
            comparison_path = tmp_path / "budget-comparison.json"
            comparison_path.write_text(json.dumps(enough), encoding="utf-8")
            comparison = load_publication_config(comparison_path, sha256=hashlib.sha256(comparison_path.read_bytes()).hexdigest())
            intent = freeze_publication_intent(config=comparison, **args)
            assert json.loads(intent.payload)["total_source_bytes"] == required - MANIFEST_BUDGET_BYTES
            assert ProductionOrderRepository(jobs).get_run_with_order(job_id) == record
            assert {name: (root / name).read_bytes() for name in original} == original
            listed = api.get("/jobs").json()["jobs"]
            assert len(listed) == 1 and listed[0]["publication"] == failed["publication"]
            orders = api.get("/production-orders").json()["orders"]
            assert len(orders) == 1
            assert orders[0]["job"]["publication"] == failed["publication"]
            retry = api.post(f"/jobs/{job_id}/retry", json={"idempotency_key": "no-preparation-proof"})
            assert retry.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 1
            assert api.get(f"/jobs/{job_id}").json() == failed and not sdk.puts
        # Restart is an observation only: no receipt may be invented by display.
        with TestClient(create_app(jobs_dir=jobs)) as api:
            reopened = api.get(f"/jobs/{job_id}").json()
            assert reopened["status"] == "failed" and reopened["publication"] == failed["publication"]
            assert api.post(f"/jobs/{job_id}/retry", json={"idempotency_key": "still-no-proof"}).status_code == 409
    finally:
        outputs.store.close()


@pytest.mark.parametrize("recorded", [False, True])
def test_failed_preparation_without_recovery_registration_is_refused_by_http(tmp_path, recorded):
    repository, _, run, args, source = required_source(tmp_path)
    repository.upsert_run(dict(run, submitted_at="2026-11-27T12:00:00+08:00"))
    before_preparation = repository.get_run("source-run")
    if recorded:
        with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                intent=freeze_publication_intent(**args), config=args["config"]):
            pass
    repository.upsert_run(dict(before_preparation, status="failed"))
    before = repository.get_run_with_order("source-run")
    with TestClient(create_app(jobs_dir=tmp_path)) as api:
        reconciled = repository.get_run_with_order("source-run")
        if recorded:
            assert reconciled["run"]["s3_publication_preparation_settlement"]["recovery_authorized"] is False
            assert reconciled["run"]["s3_publication_preparation"] == before["run"]["s3_publication_preparation"]
        else:
            assert reconciled == before
        result = api.post("/jobs/source-run/retry", json={"idempotency_key": "not-authorized-by-stop"})
        assert result.status_code == 409, result.text
        jobs = api.get("/jobs")
        assert jobs.status_code == 200, jobs.text
        assert [j["job_id"] for j in jobs.json()["jobs"]] == ["source-run"]
        assert "intent_json" not in jobs.text and "s3_publication_preparation" not in jobs.text
        assert api.get("/jobs/source-run").json()["status"] == "failed"
    assert repository.get_run_with_order("source-run") == reconciled
    assert (source / "step.onnx").read_bytes() == b"abc"


@pytest.mark.parametrize("terminal_status", ["failed", "canceled"])
def test_no_intent_negative_terminal_display_never_creates_recovery_evidence(tmp_path, terminal_status):
    repository, _, run, _, source = required_source(tmp_path)
    repository.upsert_run(dict(run, status=terminal_status, submitted_at="2026-11-28T12:00:00+08:00"))
    before = repository.get_run_with_order("source-run")
    with TestClient(create_app(jobs_dir=tmp_path)) as api:
        response = api.get("/jobs/source-run")
        assert response.status_code == 200, response.text
        public = response.json()
        assert public["status"] == public["publication"]["status"] == terminal_status
        assert public["publication"]["objects"] == {}
        assert api.get("/jobs").json()["jobs"][0]["publication"] == public["publication"]
        assert api.get("/production-orders/order-1").json()["job"]["publication"] == public["publication"]
        preview = api.post("/jobs/source-run/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert api.post("/jobs/source-run/retry", json={"idempotency_key": "not-authorized"}).status_code == 409
    assert repository.get_run_with_order("source-run") == before
    assert (source / "step.onnx").read_bytes() == b"abc"
