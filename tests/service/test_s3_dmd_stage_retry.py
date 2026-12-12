"""Owned DMD completed-stage recovery through existing retry/stages/bundle API."""

import hashlib
import json
import shutil
import zipfile
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_dmd import approved_dmd
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def files(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_dmd_completed_stage_retry_keeps_original_bundle_without_refit(tmp_path, monkeypatch):
    with approved_dmd(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        before = files(tmp_path / "jobs" / source)
        stage = api.get(f"/jobs/{source}/stages").json()[0]
        bundle = Path(stage["artifacts"]["bundle"]).read_bytes()
        body = {"idempotency_key": "dmd-owned-stage"}
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "s3_dmd_fitted_state" in preview.json()["checked"]
        assert "execution_recheck" in preview.json()["pending_checks"]
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["recovery_mode"] == "completed_stage_only"
        assert result["summary"]["resume_source_job_id"] == source
        restored = api.get(f"/jobs/{target}/stages").json()[0]
        assert restored["cache_validation"]["status"] == "hit"
        assert restored["cache_origin"]["source_job_id"] == source
        assert api.get(f"/jobs/{target}/bundle").content == bundle
        assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
        assert before == files(tmp_path / "jobs" / source)


@pytest.mark.parametrize("fault", ["valid", "missing", "foreign_pod", "returned", "ancestor_stage", "stale_writer"])
def test_dmd_repeated_delivery_failure_needs_own_stage_receipt(tmp_path, monkeypatch, fault):
    with approved_dmd(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        original = shutil.copyfile

        def fail_card(src, dst, *args, **kwargs):
            if Path(dst).name == "card.json":
                raise OSError("synthetic DMD repeated final card failure")
            return original(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", fail_card)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "dmd-middle"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            assert terminal(api, middle)["status"] == "failed"
        stage = api.get(f"/jobs/{middle}/stages").json()[0]
        assert stage["cache_validation"]["status"] == "hit"
        repository = api.app.state.manager._orders
        if fault == "stale_writer":
            saved = repository.get_run(middle)
            stale = json.loads(json.dumps(saved))
            stale["s3_dmd_stage_claim"] = {"forged": True}
            stale.pop("ordinary_launch_authority")
            repository.upsert_run(stale)
            assert repository.get_run(middle) == saved
        elif fault == "ancestor_stage":
            root_stage = api.get(f"/jobs/{source}/stages").json()[0]
            Path(root_stage["artifacts"]["bundle"]).write_bytes(b"damaged owned ancestor")
        elif fault != "valid":
            with closing(repository._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                run = repository._run_with_order(connection, middle)["run"]
                proof = run["ordinary_launch_authority"]
                if fault == "missing":
                    proof.pop("stage_only", None)
                elif fault == "foreign_pod":
                    proof["stage_only"]["contract"] = "s3-pod-no-child-invocation-v1"
                else:
                    proof["returned"] = False
                repository._upsert_run(connection, run)
        preserved = {ancestor: files(tmp_path / "jobs" / ancestor) for ancestor in (source, middle)}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "dmd-third"})
        if fault in {"valid", "stale_writer"}:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and result["attempt"] == 3, result
            assert result["root_job_id"] == source
            assert api.get(f"/jobs/{target}/bundle").content == Path(stage["artifacts"]["bundle"]).read_bytes()
        else:
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert len(api.get("/jobs").json()["jobs"]) == 2
        assert all(files(tmp_path / "jobs" / ancestor) == identity for ancestor, identity in preserved.items())


def resign_state(stage, path, fault):
    import torch

    checkpoint = Path(stage["artifacts"]["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    if fault == "nan":
        state["modes"][0, 0] = complex(0, float("nan"))
    elif fault == "dt":
        state["dt"] *= 2
    elif fault == "omega":
        state["omega"] += 3
    elif fault == "dtype":
        state["amplitudes"] = state["amplitudes"].real
    elif fault == "shape":
        state["modes"] = state["modes"][:-1]
    elif fault == "zero_eigenvalue":
        state["eigenvalues"][0] = 0
    elif fault == "foreign":
        payload["execution_fingerprint"] = "f" * 64
    elif fault == "config_dt":
        payload["config"]["dt"] *= 2
    elif fault in {"frequency", "growth"}:
        key = "frequencies" if fault == "frequency" else "growth_rates"
        payload["fit_report"][key][0] += 1
        report_path, card_path = Path(stage["artifacts"]["report"]), Path(stage["artifacts"]["card"])
        report = json.loads(report_path.read_text("utf-8"))
        card = json.loads(card_path.read_text("utf-8"))
        report["fit_report"] = payload["fit_report"]
        card["extra"]["fit_report"] = payload["fit_report"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
        card_path.write_text(json.dumps(card), encoding="utf-8")
    else:
        raise ValueError("unknown owned synthetic DMD fault")
    torch.save(payload, checkpoint)
    bundle = Path(stage["artifacts"]["bundle"])
    with zipfile.ZipFile(bundle) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["reducer.pt"] = checkpoint.read_bytes()
    members["report.json"] = Path(stage["artifacts"]["report"]).read_bytes()
    manifest = json.loads(members["manifest.json"])
    digest = hashlib.sha256(members["reducer.pt"]).hexdigest()
    manifest["files"]["reducer.pt"] = {"sha256": digest}
    manifest["files"]["report.json"] = {"sha256": hashlib.sha256(members["report.json"]).hexdigest()}
    members["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    stage["outputs"]["stage_state"]["checkpoint_sha256"] = digest
    for name in ("checkpoint", "bundle", "report", "card"):
        artifact = Path(stage["artifacts"][name])
        stage["artifact_integrity"][name].update(size_bytes=artifact.stat().st_size,
            sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    path.write_text(json.dumps(stage), encoding="utf-8")


@pytest.mark.parametrize("fault", ["nan", "dt", "omega", "dtype", "shape", "zero_eigenvalue", "foreign", "config_dt", "frequency", "growth"])
def test_dmd_resigned_invalid_state_refuses_before_new_run(tmp_path, monkeypatch, fault):
    with approved_dmd(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
        resign_state(json.loads(path.read_text("utf-8")), path, fault)
        before = files(tmp_path / "jobs" / source)
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "dmd-bad-state"})
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "DMD_RECOVERY_NOT_READY"
        preview = api.post(f"/jobs/{source}/retry/validate", json={"idempotency_key": "dmd-bad-state"})
        assert preview.status_code == 200 and preview.json()["issues"][0]["code"] == "DMD_RECOVERY_NOT_READY"
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert before == files(tmp_path / "jobs" / source)


@pytest.mark.parametrize("fault", ["missing", "bytes", "source_run", "fingerprint", "permission", "stop_proof"])
def test_dmd_unowned_or_changed_source_refuses_without_refit(tmp_path, monkeypatch, fault):
    with approved_dmd(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
        stage = json.loads(path.read_text("utf-8"))
        if fault == "missing":
            path.unlink()  # Only this new synthetic source fixture.
        elif fault == "bytes":
            Path(stage["artifacts"]["bundle"]).write_bytes(b"owned synthetic corruption")
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "stop_proof":
            repository = api.app.state.manager._orders
            with closing(repository._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                run = repository._run_with_order(connection, source)["run"]
                run.pop("ordinary_launch_authority")
                repository._upsert_run(connection, run)
        else:
            if fault == "source_run":
                stage["execution_runtime"]["run_id"] = "foreign"
            else:
                stage["execution_fingerprint"] = "f" * 64
            path.write_text(json.dumps(stage), encoding="utf-8")
        before = files(tmp_path / "jobs" / source)
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "dmd-rejected-source"})
        assert response.status_code == 409, response.text
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert before == files(tmp_path / "jobs" / source)


@pytest.mark.parametrize("fault", ["manifest", "permission"])
def test_dmd_queued_retry_rechecks_before_stage_import(tmp_path, monkeypatch, fault):
    with approved_dmd(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        pending = []

        def hold(fn, *args, **kwargs):
            pending.append((fn, args, kwargs))
            return Future()

        with monkeypatch.context() as patch:
            patch.setattr(api.app.state.manager._pool, "submit", hold)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "dmd-queued"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            assert api.get(f"/jobs/{target}").json()["status"] == "pending"
            if fault == "manifest":
                path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
                stage = json.loads(path.read_text("utf-8"))
                stage["changed_after_admission"] = True
                path.write_text(json.dumps(stage), encoding="utf-8")
            else:
                fixture.deny_prefix = "data/"
        root = tmp_path / "jobs" / source
        preserved = files(root)
        assert len(pending) == 1
        fn, args, kwargs = pending[0]
        fn(*args, **kwargs)
        assert terminal(api, target)["status"] == "failed"
        assert api.get(f"/jobs/{target}/bundle").status_code == 409
        assert not list((tmp_path / "jobs" / target).rglob("reducer.pt"))
    assert files(root) == preserved
