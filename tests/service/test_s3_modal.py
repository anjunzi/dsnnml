"""Fixed-basis modal S3 input and strict recovery at the production HTTP seam."""

import hashlib
import io
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

import onnx  # Qualified native import order before tensor/app imports.
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_modal(root, *, invalid_data=None):
    sample = ROOT / "sample_data/minimal_modal_compensation"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request.update(initialization_policy="fresh", idempotency_key="modal-s3-synthetic")
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, hidden=4, batch_size=2)
    ref = request["data_bindings"]["modal.training_data"]
    ref["uri"] = "s3://test-bucket/data/modal.npz?versionId=v1"
    content = (sample / "data.npz").read_bytes()
    if invalid_data:
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if invalid_data == "nan":
            arrays["snapshots"][0, 0] = np.nan
        elif invalid_data == "overlap":
            arrays["holdout_rows"][0] = arrays["train_rows"][0]
        elif invalid_data == "basis":
            arrays["basis"][:] = 0
        else:
            raise ValueError("unknown synthetic modal fault")
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        content = buffer.getvalue()
        ref["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/modal.npz", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"),
               "approved_sources": [{"artifact": ref, "size_bytes": len(content)}]}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_modal_s3_preflight_train_fresh_and_reopen(tmp_path):
    with approved_modal(tmp_path) as (request, _, inputs, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            model = api.get(f"/jobs/{job}/model").content
            onnx.checker.check_model(model)
            card = api.get(f"/jobs/{job}/card").json()
            assert card["input_variables"] == ["mode_0"]
            assert card["output_variables"] == ["mode_1", "mode_2"]
            assert card["evaluation"]["sample_count"] == 2
            assert card["evaluation"]["pod_fit_partition_verified"] is False
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["modal.training_data"]
            fresh = api.post(f"/jobs/{job}/retrain", json={
                "initialization_policy": "fresh", "idempotency_key": "modal-explicit-fresh"})
            assert fresh.status_code == 202, fresh.text
            new_id = fresh.json()["job_id"]
            new = terminal(api, new_id)
            assert new["status"] == "succeeded" and not new.get("source_job_id"), new
            assert api.get(f"/jobs/{new_id}/card").json()["training"]["resumed_from_epoch"] == 0
            assert api.get(f"/jobs/{job}/model").content == model
            assert api.get(f"/jobs/{job}/card").json() == card
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == job


@pytest.mark.parametrize("fault", ["valid", "checkpoint", "missing", "nan", "optimizer", "fingerprint", "permission", "stop-proof"])
def test_modal_s3_recorded_exit_resumes_only_remaining_epoch(tmp_path, fault):
    with approved_modal(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed", result
        pointer = next((jobs / source / "modal/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1
        if fault == "checkpoint":
            (pointer.parent / manifest["checkpoint_file"]).write_bytes(b"synthetic invalid checkpoint")
        elif fault == "missing":
            pointer.unlink()  # Only this test's newly created synthetic pointer.
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "stop-proof":
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                run = json.loads(connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source,)).fetchone()[0])
                run.pop("ordinary_launch_authority", None)
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), source))
        elif fault in {"nan", "optimizer", "fingerprint"}:
            from dsnnml.training.resume_checkpoint import RunCheckpointStore

            store = RunCheckpointStore(pointer.parent, component=manifest["component"], node_id=manifest["node_id"],
                                       execution_fingerprint=manifest["execution_fingerprint"], run_id=source)
            payload, status = store.load(pointer.parent)
            assert status == "restored"
            if fault == "nan":
                next(iter(payload["model_state_dict"].values())).view(-1)[0] = float("nan")
            elif fault == "optimizer":
                next(iter(payload["optimizer_state_dict"]["state"].values()))["exp_avg"].fill_(float("nan"))
            else:
                payload["data_fingerprint"] = {"synthetic": "foreign source"}
            store.save(payload, completed_epoch=1)
        preserved = {p: p.read_bytes() for p in (jobs / source).rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            body = {"idempotency_key": "modal-s3-strict-retry"}
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200, preview.text
            response = api.post(f"/jobs/{source}/retry", json=body)
            if fault in {"permission", "stop-proof"}:
                assert not preview.json()["eligible"]
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert {p: p.read_bytes() for p in (jobs / source).rglob("*") if p.is_file()} == preserved
                return
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            events = api.get(f"/jobs/{target}/events").json()
            if fault == "valid":
                assert result["status"] == "succeeded", result
                card = api.get(f"/jobs/{target}/card").json()
                assert card["training"]["resumed_from_epoch"] == 1
                assert card["training"]["resume_source_job_id"] == source
                assert [event["epoch"] for event in events if event["event"] == "epoch"] == [2]
                assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            else:
                assert result["status"] == "failed" and "required resume rejected" in result["error"], result
                assert not [event for event in events if event["event"] == "epoch"]
                assert api.get(f"/jobs/{target}/model").status_code != 200
        assert {p: p.read_bytes() for p in (jobs / source).rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["permission", "payload", "version", "metadata", "contract", "format", "custom", "candidate", "search"])
def test_modal_s3_unapproved_input_or_mode_cannot_create_run(tmp_path, fault):
    with approved_modal(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["modal.training_data"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"synthetic damaged object")
        elif fault == "version":
            ref["uri"] = ref["uri"].replace("v1", "v2")
        elif fault == "metadata":
            ref["metadata"]["basis_version"] = "unapproved-basis"
        elif fault == "contract":
            ref["metadata"]["contract_id"] = "grid-supervised-v1"
        elif fault == "format":
            ref["format"] = "parquet"
        else:
            request["recipe_snapshot"]["nodes"][0]["parameters"][
                {"custom": "component_definition", "candidate": "incremental", "search": "hpo"}[fault]] = {}
        preserved = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["nan", "overlap", "basis", "rank"])
def test_modal_s3_approved_bytes_do_not_bypass_numeric_contract(tmp_path, fault):
    with approved_modal(tmp_path, invalid_data=None if fault == "rank" else fault) as (request, _, inputs, _):
        if fault == "rank":
            request["recipe_snapshot"]["nodes"][0]["parameters"]["n_low"] = 3
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                job = response.json()["job_id"]
                result = terminal(api, job)
                assert result["status"] == "failed", result
                assert not [event for event in api.get(f"/jobs/{job}/events").json() if event["event"] == "epoch"]
                assert api.get(f"/jobs/{job}/model").status_code != 200


def test_modal_bounded_acceptance_entry(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_modal(tmp_path) as (request, config, _, _):
        result = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert result["status"] == "passed" and result["reopen_idempotency_verified"]
        assert result["component"] == "ModalTruncationCompensator"
