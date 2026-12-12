"""Strict POD stage reuse via existing production/retry/bundle HTTP routes."""

import hashlib
import json
import shutil
import zipfile
from concurrent.futures import Future
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_reduction import approved_pod


def failed_delivery(api, request, monkeypatch):
    original = shutil.copyfile

    def copy(source, destination, *args, **kwargs):
        if Path(source).name == "card.json" and Path(destination).name == "card.json" and Path(destination).parent.name != "reduction":
            raise OSError("synthetic delivery copy failure after completed POD stage")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", copy)
        response = api.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "failed" and "synthetic delivery copy failure" in result["error"], result
    return job


@pytest.mark.parametrize("n_modes", [2, None])
def test_s3_pod_retry_copies_owned_complete_stage_without_fitting(tmp_path, monkeypatch, n_modes):
    with approved_pod(tmp_path) as (request, _, inputs, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["n_modes"] = n_modes
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            source = failed_delivery(api, request, monkeypatch)
            stage = api.get(f"/jobs/{source}/stages").json()[0]
            assert stage["status"] == "succeeded"
            original_bundle = Path(stage["artifacts"]["bundle"]).read_bytes()
            original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (jobs / source).rglob("*") if p.is_file()}
            body = {"idempotency_key": "pod-completed-retry"}
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            response = api.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            restored = api.get(f"/jobs/{target}/stages").json()[0]
            assert restored["cache_validation"]["status"] == "hit"
            assert restored["cache_origin"]["source_job_id"] == source
            assert api.get(f"/jobs/{target}/bundle").content == original_bundle
            assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            assert original == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (jobs / source).rglob("*") if p.is_file()}


def resign_checkpoint(stage, manifest_path, fault):
    import torch

    checkpoint = Path(stage["artifacts"]["checkpoint"])
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if fault == "nan":
        payload["state_dict"]["basis"][0, 0] = float("nan")
    elif fault == "nonorthogonal":
        payload["state_dict"]["basis"] *= 2
    elif fault == "foreign_checkpoint":
        payload["execution_fingerprint"] = "f" * 64
    elif fault == "requested_rank":
        assert payload["parameters"]["n_modes"] == payload["config"]["n_modes"] == 2
        payload["config"]["n_modes"] = 1
        payload["state_dict"]["basis"] = payload["state_dict"]["basis"][:, :1].clone()
        payload["state_dict"]["explained_var"] = payload["state_dict"]["explained_var"][:1].clone()
        payload["fit_report"].update(n_modes=1,
            energy_captured=float(payload["state_dict"]["explained_var"].sum()),
            compress_ratio=1 / payload["config"]["field_dim"],
            singular_values=payload["fit_report"]["singular_values"][:1])
        report_path = Path(stage["artifacts"]["report"])
        report = json.loads(report_path.read_text("utf-8"))
        report["fit_report"] = payload["fit_report"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
    elif fault == "invalid_split":
        report_path = Path(stage["artifacts"]["report"])
        report = json.loads(report_path.read_text("utf-8"))
        report["split"]["holdout_snapshots"] = -1
        report_path.write_text(json.dumps(report), encoding="utf-8")
    elif fault == "invalid_fit_count":
        payload["fit_report"]["n_snapshots"] = -1
        report_path = Path(stage["artifacts"]["report"])
        report = json.loads(report_path.read_text("utf-8"))
        report["fit_report"] = payload["fit_report"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
    else:
        raise ValueError("unknown owned synthetic POD fault")
    torch.save(payload, checkpoint)
    bundle_path = Path(stage["artifacts"]["bundle"])
    with zipfile.ZipFile(bundle_path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["reducer.pt"] = checkpoint.read_bytes()
    members["report.json"] = Path(stage["artifacts"]["report"]).read_bytes()
    manifest = json.loads(members["manifest.json"])
    digest = hashlib.sha256(members["reducer.pt"]).hexdigest()
    manifest["files"]["reducer.pt"] = {"sha256": digest}
    manifest["files"]["report.json"] = {"sha256": hashlib.sha256(members["report.json"]).hexdigest()}
    members["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    stage["outputs"]["stage_state"]["checkpoint_sha256"] = digest
    for name in ("checkpoint", "bundle", "report"):
        path = Path(stage["artifacts"][name])
        stage["artifact_integrity"][name].update(size_bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest_path.write_text(json.dumps(stage), encoding="utf-8")


@pytest.mark.parametrize("fault", ["nan", "nonorthogonal", "foreign_checkpoint", "requested_rank", "invalid_split", "invalid_fit_count"])
def test_pod_retry_refuses_resigned_invalid_fitted_state(tmp_path, monkeypatch, fault):
    with approved_pod(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        manifest_path = next((root / "stages").glob("*.json"))
        stage = json.loads(manifest_path.read_text("utf-8"))
        resign_checkpoint(stage, manifest_path, fault)
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "bad-state"})
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "POD_RECOVERY_NOT_READY"
        preview = api.post(f"/jobs/{source}/retry/validate", json={"idempotency_key": "bad-state"})
        assert preview.status_code == 200 and preview.json()["issues"][0]["code"] == "POD_RECOVERY_NOT_READY"
        assert len(api.get("/jobs").json()["jobs"]) == 1
    # Preserve even the deliberately invalid source, through service shutdown.
    assert preserved == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["missing", "bytes", "fingerprint", "source_run", "descriptor", "permission", "stop_proof"])
def test_pod_stage_retry_refuses_missing_changed_or_unowned_source(tmp_path, monkeypatch, fault):
    with approved_pod(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        manifest_path = next((root / "stages").glob("*.json"))
        stage = json.loads(manifest_path.read_text("utf-8"))
        if fault == "missing":
            manifest_path.unlink()  # Owned synthetic file, never a historical task.
        elif fault == "bytes":
            Path(stage["artifacts"]["bundle"]).write_bytes(b"damaged synthetic bundle")
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "stop_proof":
            repository = api.app.state.manager._orders
            with repository._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                run = repository._run_with_order(connection, source)["run"]
                run.pop("ordinary_launch_authority")
                repository._upsert_run(connection, run)
        else:
            if fault == "fingerprint":
                stage["execution_fingerprint"] = "0" * 64
            elif fault == "source_run":
                stage["execution_runtime"]["run_id"] = "foreign-run"
            else:
                stage["outputs"]["stage_state"]["checkpoint_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(stage), encoding="utf-8")
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        preview = api.post(f"/jobs/{source}/retry/validate", json={"idempotency_key": "denied"})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert api.post(f"/jobs/{source}/retry", json={"idempotency_key": "denied"}).status_code == 409
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert preserved == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["manifest", "permission"])
def test_pod_queued_retry_rechecks_claim_without_refitting(tmp_path, monkeypatch, fault):
    with approved_pod(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        manager = api.app.state.manager
        pending = []

        def hold(fn, *args, **kwargs):
            pending.append((fn, args, kwargs))
            return Future()

        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", hold)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            assert api.get(f"/jobs/{target}").json()["status"] == "pending"
            if fault == "manifest":
                path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
                stage = json.loads(path.read_text("utf-8"))
                stage["changed_after_admission"] = True  # Still otherwise valid; claim must pin exact bytes.
                path.write_text(json.dumps(stage), encoding="utf-8")
            else:
                fixture.deny_prefix = "data/"
        root = tmp_path / "jobs" / source
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        assert len(pending) == 1
        fn, args, kwargs = pending[0]
        fn(*args, **kwargs)
        result = terminal(api, target)
        assert result["status"] == "failed", result
        assert api.get(f"/jobs/{target}/bundle").status_code == 409
        assert not list((tmp_path / "jobs" / target).rglob("reducer.pt"))
    assert preserved == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("receipt", ["valid", "stale_writer", "missing", "claim", "returned", "state", "scope", "processes", "ancestor_stop", "ancestor_stage"])
def test_pod_repeated_delivery_failure_requires_owned_no_child_receipt(tmp_path, monkeypatch, receipt):
    with approved_pod(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        original = shutil.copyfile

        def fail_card(source_path, destination, *args, **kwargs):
            if Path(destination).name == "card.json":
                raise OSError("synthetic repeated final card delivery failure")
            return original(source_path, destination, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", fail_card)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "failed-copy-again"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            assert terminal(api, middle)["status"] == "failed"
        stage = api.get(f"/jobs/{middle}/stages").json()[0]
        assert stage["cache_validation"]["status"] == "hit"
        if receipt == "stale_writer":
            repository = api.app.state.manager._orders
            saved = repository.get_run(middle)
            stale = json.loads(json.dumps(saved))
            stale["s3_pod_stage_claim"] = {"forged": True}
            stale.pop("ordinary_launch_authority")
            repository.upsert_run(stale)
            assert repository.get_run(middle) == saved
        elif receipt == "ancestor_stage":
            root_stage = api.get(f"/jobs/{source}/stages").json()[0]
            Path(root_stage["artifacts"]["bundle"]).write_bytes(b"damaged owned synthetic ancestor")
        elif receipt != "valid":
            repository = api.app.state.manager._orders
            with repository._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                run = repository._run_with_order(connection, source if receipt == "ancestor_stop" else middle)["run"]
                value = run["ordinary_launch_authority"]
                if receipt == "missing":
                    value.pop("stage_only", None)
                elif receipt == "claim":
                    value["stage_only"]["claim_sha256"] = "0" * 64
                elif receipt == "returned":
                    value["returned"] = False
                elif receipt == "state":
                    value["stage_only"]["state"] = "declared_no_child"
                elif receipt == "scope":
                    value["scope"] = "recorded_processes_only"
                elif receipt == "processes":
                    value["processes"]["untracked"] = {"state": "unknown"}
                else:
                    run.pop("ordinary_launch_authority")
                repository._upsert_run(connection, run)
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for ancestor in (source, middle) for p in (tmp_path / "jobs" / ancestor).rglob("*") if p.is_file()}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "third-closed"})
        if receipt not in {"valid", "stale_writer"}:
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert len(api.get("/jobs").json()["jobs"]) == 2
        else:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and result["attempt"] == 3, result
            assert result["root_job_id"] == source
            assert result["summary"]["recovery_mode"] == "completed_stage_only"
            assert api.get(f"/jobs/{target}/bundle").content == Path(stage["artifacts"]["bundle"]).read_bytes()
        assert preserved == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for ancestor in (source, middle) for p in (tmp_path / "jobs" / ancestor).rglob("*") if p.is_file()}
