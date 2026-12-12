"""ROM completed-stage retry at the existing HTTP boundary, never re-reduction."""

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
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rom import COMPONENTS, approved_rom


def files(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("component,fault", [
    ("KrylovReducer", None), ("BalancedTruncationReducer", None),
    ("KrylovReducer", "early_krylov"),
    ("BalancedTruncationReducer", "mimo"), ("BalancedTruncationReducer", "mimo_output"),
])
def test_rom_completed_stage_retry_keeps_original_bundle(tmp_path, monkeypatch, component, fault):
    with approved_rom(tmp_path, component, data_fault=fault) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        before = files(tmp_path / "jobs" / source)
        stage = api.get(f"/jobs/{source}/stages").json()[0]
        bundle = Path(stage["artifacts"]["bundle"]).read_bytes()
        body = {"idempotency_key": "rom-owned-stage"}
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "s3_rom_fitted_state" in preview.json()["checked"]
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


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("fault", ["valid", "missing", "foreign_dmd", "returned", "ancestor_stage", "stale_writer"])
def test_rom_three_generations_require_own_receipts(tmp_path, monkeypatch, component, fault):
    with approved_rom(tmp_path, component) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        original = shutil.copyfile

        def fail_card(src, dst, *args, **kwargs):
            if Path(dst).name == "card.json":
                raise OSError("synthetic ROM repeated final card failure")
            return original(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", fail_card)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rom-middle"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            assert terminal(api, middle)["status"] == "failed"
        stage = api.get(f"/jobs/{middle}/stages").json()[0]
        assert stage["cache_validation"]["status"] == "hit"
        repository = api.app.state.manager._orders
        if fault == "stale_writer":
            saved = repository.get_run(middle)
            stale = json.loads(json.dumps(saved))
            stale["s3_rom_stage_claim"] = {"forged": True}
            stale.pop("ordinary_launch_authority")
            repository.upsert_run(stale)
            assert repository.get_run(middle) == saved
        elif fault == "ancestor_stage":
            root_stage = api.get(f"/jobs/{source}/stages").json()[0]
            Path(root_stage["artifacts"]["bundle"]).write_bytes(b"damaged owned ROM ancestor")
        elif fault != "valid":
            with closing(repository._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                run = repository._run_with_order(connection, middle)["run"]
                proof = run["ordinary_launch_authority"]
                if fault == "missing":
                    proof.pop("stage_only", None)
                elif fault == "foreign_dmd":
                    proof["stage_only"]["contract"] = "s3-dmd-no-child-invocation-v1"
                else:
                    proof["returned"] = False
                repository._upsert_run(connection, run)
        preserved = {job: files(tmp_path / "jobs" / job) for job in (source, middle)}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "rom-third"})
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
        assert all(files(tmp_path / "jobs" / job) == identity for job, identity in preserved.items())


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("fault", ["manifest", "permission"])
def test_rom_queued_retry_rechecks_before_import(tmp_path, monkeypatch, component, fault):
    with approved_rom(tmp_path, component) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        pending = []

        def hold(fn, *args, **kwargs):
            pending.append((fn, args, kwargs))
            return Future()

        with monkeypatch.context() as patch:
            patch.setattr(api.app.state.manager._pool, "submit", hold)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rom-queued"})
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
        assert not list((tmp_path / "jobs" / target).rglob("rom.pt"))
    assert files(root) == preserved


def resign_rom(stage, path, fault):
    """Corrupt this test's files and update byte hashes, leaving semantics exposed."""
    import numpy as np
    import torch

    checkpoint = Path(stage["artifacts"]["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if fault == "projection_missing":
        payload.pop("projection")
    elif fault == "nan":
        payload["state_dict"]["B"][0, 0] = float("nan")
    elif fault == "projection_nan":
        payload["projection"]["right"][0, 0] = float("nan")
    elif fault == "projection_scaled":
        payload["projection"]["right"] *= 2
    elif fault == "matrix":
        payload["state_dict"]["B"] *= 2
    elif fault == "unstable":
        payload["state_dict"]["A"] = torch.eye(payload["config"]["n_states"], dtype=torch.float64)
    elif fault == "config":
        payload["config"]["n_inputs"] += 1
    elif fault == "foreign":
        payload["execution_fingerprint"] = "f" * 64
    elif fault not in {"evaluation", "card", "report"}:
        raise ValueError("unknown owned ROM fault")
    torch.save(payload, checkpoint)
    # Correlate NPZ with the modified checkpoint; hashes alone cannot detect this.
    np.savez(stage["artifacts"]["matrices"], **{k: v.numpy() for k, v in payload["state_dict"].items()})
    if fault in {"evaluation", "card"}:
        card_path = Path(stage["artifacts"]["card"])
        card = json.loads(card_path.read_text("utf-8"))
        if fault == "evaluation":
            card["evaluation"] = {}
        else:
            card["input_variables"] = ["foreign"]
        card_path.write_text(json.dumps(card), encoding="utf-8")
    if fault == "report":
        report_path = Path(stage["artifacts"]["report"])
        report = json.loads(report_path.read_text("utf-8"))
        report["frequency_grid"]["points"] += 1
        report_path.write_text(json.dumps(report), encoding="utf-8")
    bundle = Path(stage["artifacts"]["bundle"])
    with zipfile.ZipFile(bundle) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members["manifest.json"])
    for member, key in (("rom.pt", "checkpoint"), ("rom_matrices.npz", "matrices"), ("report.json", "report")):
        members[member] = Path(stage["artifacts"][key]).read_bytes()
        manifest["files"][member] = {"sha256": hashlib.sha256(members[member]).hexdigest()}
    members["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    stage["outputs"]["stage_state"]["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for key, name in stage["artifacts"].items():
        artifact = Path(name)
        stage["artifact_integrity"][key].update(size_bytes=artifact.stat().st_size,
                                              sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    path.write_text(json.dumps(stage), encoding="utf-8")


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("fault", ["projection_missing", "nan", "projection_nan", "projection_scaled",
                                   "matrix", "unstable", "config", "foreign", "evaluation", "card", "report"])
def test_rom_resigned_bad_state_is_rejected_before_new_run(tmp_path, monkeypatch, component, fault):
    with approved_rom(tmp_path, component) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
        resign_rom(json.loads(path.read_text("utf-8")), path, fault)
        before = files(tmp_path / "jobs" / source)
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rom-bad-state"})
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "ROM_RECOVERY_NOT_READY"
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"]
        assert preview.json()["issues"][0]["code"] == "ROM_RECOVERY_NOT_READY"
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert before == files(tmp_path / "jobs" / source)
