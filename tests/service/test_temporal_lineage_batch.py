"""Ordinary recovery must bound one complete lineage in one isolated batch."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_temporal_lineage import completed, pod_manifest
from tests.service.test_s3_temporal_training_lineage import recorded_chain


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    return recorded_chain(tmp_path_factory.mktemp("temporal-batch-chain"))


def test_all_generations_share_one_process_budget_without_source_writes(chain, monkeypatch):
    order, jobs, repository = chain
    original, invocations = subprocess.run, []

    def observed(command, *args, **kwargs):
        if "dsnnml.service.pod_projection_worker" in " ".join(command):
            invocations.append(kwargs["timeout"])
        return original(command, *args, **kwargs)

    before = snapshot(jobs)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", observed)
        guard = authority.prepare_recovery(repository, "final", order)
    assert invocations == [30], "do not renew the worker time budget for every ancestor"
    assert len(guard["ordinary_recovery"]["temporal_training"]) == 3
    assert snapshot(jobs) == before


def test_same_admission_recheck_reuses_numeric_work_but_not_file_checks(chain, monkeypatch):
    import torch

    order, jobs, repository = chain
    original, invocations = subprocess.run, []

    def observed(command, *args, **kwargs):
        if "dsnnml.service.pod_projection_worker" in " ".join(command):
            invocations.append(kwargs["timeout"])
        return original(command, *args, **kwargs)

    before, rng = snapshot(jobs), torch.get_rng_state().clone()
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", observed)
        guard = authority.prepare_recovery(repository, "final", order)
        guard["recheck"]()
    assert invocations == [30]
    assert torch.equal(rng, torch.get_rng_state())
    assert snapshot(jobs) == before


@pytest.mark.parametrize("fault", ["pointer", "payload", "pod", "run_status", "residue"])
def test_same_admission_recheck_still_refuses_changed_ancestor(chain, monkeypatch, fault):
    order, jobs, repository = chain
    guard = authority.prepare_recovery(repository, "final", order)
    original_run = repository.get_run("source")
    pointer = next((jobs / "source/checkpoints/in_progress").glob("*-resume.json"))
    path = (pointer.parent / json.loads(pointer.read_text("utf-8"))["checkpoint_file"] if fault == "payload"
            else pod_manifest(jobs) if fault == "pod" else pointer)
    saved = path.read_bytes()
    residue = pointer.with_name("." + pointer.name + ".synthetic.tmp")
    try:
        if fault == "run_status":
            repository.upsert_run({**original_run, "status": "running"})
        elif fault == "residue":
            residue.write_bytes(b"synthetic partial write after numerical observation")
        else:
            path.write_bytes(saved + b" ")
        before = snapshot(jobs / "source")
        with monkeypatch.context() as patch:
            def unexpected_process(*args, **kwargs):
                pytest.fail("changed admission must not obtain another numerical process budget")

            patch.setattr(subprocess, "run", unexpected_process)
            with pytest.raises(RecoveryStopUnverifiedError):
                guard["recheck"]()
        assert snapshot(jobs / "source") == before
    finally:
        if fault == "run_status":
            repository.upsert_run(original_run)
        elif fault == "residue":
            residue.unlink()  # Remove only the extra byte fixture created just above.
        else:
            path.write_bytes(saved)  # Restore only this batch's synthetic fault fixture.


@pytest.mark.parametrize("fault", ["timeout", "exit", "grant", "request_digest", "missing_report",
    "reordered_reports", "pod_identity", "late_payload"])
def test_bad_batch_result_is_refused_and_releases_shared_slot(chain, monkeypatch, fault):
    order, jobs, repository = chain
    pointer = next((jobs / "source/checkpoints/in_progress").glob("*-resume.json"))
    payload = pointer.parent / json.loads(pointer.read_text("utf-8"))["checkpoint_file"]
    saved, before = payload.read_bytes(), snapshot(jobs / "source")
    original = subprocess.run

    def failed(command, **kwargs):
        if "dsnnml.service.pod_projection_worker" not in " ".join(command):
            return original(command, **kwargs)
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if fault == "exit":
            return SimpleNamespace(returncode=1)
        result = original(command, **kwargs)
        assert result.returncode == 0
        if fault == "late_payload":
            payload.write_bytes(saved + b"synthetic late bytes")
            return result
        report_path = Path(command[-1]) / "report.json"
        report = json.loads(report_path.read_text("utf-8"))
        observation = report["observation"]
        if fault == "grant":
            observation["recovery_authorized"] = True
        elif fault == "request_digest":
            report["request_sha256"] = "0" * 64
        elif fault == "missing_report":
            observation["training"].pop()
        elif fault == "reordered_reports":
            observation["training"].reverse()
        else:
            observation["pod_stages"][0]["manifest_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", failed)
            with pytest.raises(RecoveryStopUnverifiedError) as error:
                authority.prepare_recovery(repository, "final", order)
        assert error.value.__cause__.code == "TEMPORAL_LINEAGE_INSPECTION_" + ("TIMEOUT" if fault == "timeout" else "INVALID")
    finally:
        if fault == "late_payload":
            payload.write_bytes(saved)
    assert snapshot(jobs / "source") == before
    assert len(authority.prepare_recovery(repository, "final", order)["records"]) == 3


def test_growing_pod_file_stops_at_declared_size_instead_of_reading_to_eof(tmp_path, monkeypatch):
    from dsnnml._paths import plain_path

    order, jobs, _ = completed(tmp_path, supervised=True)
    manifest = next(json.loads(path.read_text("utf-8")) for path in (jobs / "source/stages").glob("*.json")
                    if json.loads(path.read_text("utf-8"))["component"] == "PODReducer")
    checkpoint = Path(manifest["artifacts"]["checkpoint"])
    original, reads = Path.open, []

    class GrowingStream:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, amount):
            reads.append(amount)
            if len(reads) > 2:
                pytest.fail("continued reading after the declared bytes plus one excess byte")
            return self.stream.read(amount) or b"x"

    def opened(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return GrowingStream(stream) if plain_path(path) == checkpoint and args and args[0] == "rb" else stream

    before = snapshot(jobs / "source")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", opened)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
    assert reads and len(reads) <= 2
    assert snapshot(jobs / "source") == before


@pytest.mark.parametrize("fault", ["pod_nan", "optimizer_nan"])
def test_resigned_semantic_corruption_is_rejected_inside_whole_chain_batch(tmp_path, monkeypatch, fault):
    import torch

    order, jobs, _ = completed(tmp_path, supervised=True)
    root = jobs / "source"
    if fault == "pod_nan":
        pointer = next(path for path in (root / "stages").glob("*.json")
                       if json.loads(path.read_text("utf-8"))["component"] == "PODReducer")
        manifest = json.loads(pointer.read_text("utf-8"))
        path = Path(manifest["artifacts"]["checkpoint"])
    else:
        pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        path = pointer.parent / manifest["checkpoint_file"]
    saved, old_pointer, original_files = path.read_bytes(), pointer.read_bytes(), snapshot(root)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if fault == "pod_nan":
        payload["state_dict"]["field_mean"].fill_(float("nan"))
    else:
        next(iter(payload["ordinary_state"]["optimizer_state_dict"]["state"].values()))["exp_avg"].fill_(float("nan"))
    original, invocations = subprocess.run, []

    def observed(command, **kwargs):
        if "dsnnml.service.pod_projection_worker" in " ".join(command):
            invocations.append(kwargs["timeout"])
        return original(command, **kwargs)

    try:
        torch.save(payload, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if fault == "pod_nan":
            manifest["artifact_integrity"]["checkpoint"].update(sha256=digest, size_bytes=path.stat().st_size)
            manifest["output_artifacts"]["coefficients"]["checksum"] = "sha256:" + digest
            manifest["outputs"]["stage_state"]["checksum"] = "sha256:" + digest
        else:
            manifest.update(sha256=digest, size_bytes=path.stat().st_size)
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
        before = snapshot(root)
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", observed)
            with pytest.raises(RecoveryStopUnverifiedError) as error:
                authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
        assert invocations == [30]
        assert error.value.__cause__.code == "TEMPORAL_LINEAGE_INSPECTION_INVALID"
        assert snapshot(root) == before
    finally:
        path.write_bytes(saved)
        pointer.write_bytes(old_pointer)
    assert snapshot(root) == original_files
    assert len(authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)["records"]) == 1
