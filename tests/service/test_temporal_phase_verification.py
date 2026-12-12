"""Numerical and final-read boundaries for genuine mixed-phase ancestry."""

import json
import subprocess
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import completed_phase_retry


@pytest.fixture(scope="module")
def mixed_source(tmp_path_factory):
    from dsnnml.service.order_repository import ProductionOrderRepository

    jobs, _, _, _ = completed_phase_retry(tmp_path_factory.mktemp("mixed-phase-verification"))
    repository = ProductionOrderRepository(jobs)
    return jobs, repository, repository.get_run_with_order("source")["order"]


def test_mixed_chain_uses_one_bounded_numeric_request_without_launch_secrets(mixed_source, monkeypatch):
    jobs, repository, order = mixed_source
    original, requests, budgets = subprocess.run, [], []

    def observed(command, **kwargs):
        if "dsnnml.service.pod_projection_worker" in " ".join(command):
            requests.append(json.loads((Path(command[-1]) / "request.json").read_text("utf-8")))
            budgets.append(kwargs["timeout"])
        return original(command, **kwargs)

    before = snapshot(jobs)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", observed)
        guard = authority.prepare_recovery(repository, "pending-child", order)
        guard["recheck"]()
    assert budgets == [30] and snapshot(jobs) == before
    body = requests[0]["body"]
    assert [r["run"]["job_id"] for r in body["records"]] == ["pending-child", "source"]
    assert len(body["training_requests"]) == 1
    assert body["pretraining_ancestor"]["source_job_id"] == "source"
    for secret in ("ordinary_launch_authority", "ordinary_launch_token", "nonce", "processes", "maintainer_launch"):
        assert '"' + secret + '"' not in json.dumps(requests)


@pytest.mark.parametrize("fault", ["drop_phase", "change_phase", "optimizer_nan"])
def test_resigned_checkpoint_cannot_erase_failed_ancestor_or_hide_bad_state(mixed_source, fault):
    import hashlib

    import torch

    jobs, repository, order = mixed_source
    pointer = next((jobs / "pending-child/checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(pointer.read_text("utf-8"))
    path = pointer.parent / manifest["checkpoint_file"]
    old_pointer, saved = pointer.read_bytes(), path.read_bytes()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if fault == "drop_phase":
        payload["s3_temporal_checkpoint"].pop("source_pretraining")
    elif fault == "change_phase":
        payload["s3_temporal_checkpoint"]["source_pretraining"]["manifest_sha256"] = "0" * 64
    else:
        next(iter(payload["ordinary_state"]["optimizer_state_dict"]["state"].values()))["exp_avg"].fill_(float("nan"))
    try:
        torch.save(payload, path)
        manifest.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
        before = snapshot(jobs)
        with pytest.raises(RecoveryStopUnverifiedError) as error:
            authority.prepare_recovery(repository, "pending-child", order)
        assert error.value.__cause__.code == "TEMPORAL_LINEAGE_INSPECTION_INVALID"
        assert snapshot(jobs) == before
    finally:
        path.write_bytes(saved)
        pointer.write_bytes(old_pointer)  # Restore only this newly generated synthetic fault.


@pytest.mark.parametrize("fault", ["root_manifest", "root_progress", "root_status", "missing_phase_report"])
def test_mixed_chain_final_recheck_refuses_changes_after_numeric_worker(mixed_source, monkeypatch, fault):
    jobs, repository, order = mixed_source
    original = subprocess.run
    pointer = next((jobs / "source/stages").glob("*.json"))
    saved, root_run = pointer.read_bytes(), repository.get_run("source")
    residue = jobs / "source/checkpoints/in_progress/late.tmp"
    changed = []

    def after_worker(command, **kwargs):
        result = original(command, **kwargs)
        if "dsnnml.service.pod_projection_worker" not in " ".join(command):
            return result
        assert result.returncode == 0
        if fault == "root_manifest":
            pointer.write_bytes(saved + b" ")
        elif fault == "root_progress":
            residue.parent.mkdir(parents=True, exist_ok=True)
            residue.write_bytes(b"synthetic progress after worker")
        elif fault == "root_status":
            repository.upsert_run({**root_run, "status": "running"})
        else:
            report_path = Path(command[-1]) / "report.json"
            report = json.loads(report_path.read_text("utf-8"))
            report["observation"].pop("pretraining_ancestor")
            report_path.write_text(json.dumps(report), encoding="utf-8")
        changed.append(snapshot(jobs))
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", after_worker)
            with pytest.raises(RecoveryStopUnverifiedError):
                authority.prepare_recovery(repository, "pending-child", order)
        assert len(changed) == 1 and snapshot(jobs) == changed[0]
    finally:
        if fault == "root_manifest":
            pointer.write_bytes(saved)
        elif fault == "root_progress" and residue.exists():
            residue.unlink()
        elif fault == "root_status":
            repository.upsert_run(root_run)
