"""An empty temporary copy is failure evidence, never a restorable model."""

import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def empty_copy_failure(directory, monkeypatch):
    jobs = directory / "jobs"
    failed = jobs / "ready-pod-first-training"
    original, interrupted = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == failed / "restored":
            assert not interrupted and not temporary.exists()
            temporary.write_bytes(b"")
            interrupted.append(temporary)
            raise OSError("synthetic empty POD temporary copy")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic empty POD temporary copy"):
            deliver_ready_retry(directory, patch)
    assert len(interrupted) == 1 and interrupted[0].is_file() and interrupted[0].stat().st_size == 0
    repository = ProductionOrderRepository(jobs)
    record = repository.get_run_with_order(failed.name)
    journal = record["run"][authority.FIELD]
    assert journal["returned"] is True and journal["processes"] == {}
    assert journal["temporal_import"]["state"] == "failed"
    assert not list((failed / "checkpoints/in_progress").glob("*"))
    return repository, failed, record["order"], interrupted[0]


def test_owned_empty_temporary_copy_keeps_evidence_and_recovers_original_basis(tmp_path, monkeypatch):
    repository, failed, order, temporary = empty_copy_failure(tmp_path, monkeypatch)
    fact = repository.get_run(failed.name)[authority.FIELD]["temporal_import"]
    assert fact["contract"] == "temporal-ready-import-invocation-v2"
    assert fact["failure_snapshot"] == {
        "contract": "temporal-import-failure-files-v1",
        "copy": {"name": temporary.name, "size_bytes": 0,
                 "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        "stage": None,
    }
    jobs = failed.parent
    before = {name: snapshot(jobs / name) for name in (failed.name, "pod-completed-before-network")}
    guard = authority.prepare_recovery(repository, failed.name, order)
    observed = guard["ordinary_recovery"]["temporal_import_failure"]
    assert observed["failure_snapshot"] == fact["failure_snapshot"]
    assert observed["source_job_id"] == failed.name and observed["recovery_authorized"] is False
    assert "temporal_retry_fields" not in guard
    _, target, _ = run_unstarted_retry((repository, failed, order), "empty-copy-first-training")
    run = repository.get_run(target.name)
    assert run["status"] == "succeeded" and run["attempt"] == 3
    assert run["s3_temporal_pretraining_claim"] == observed
    assert "s3_temporal_checkpoint_claim" not in run
    assert temporary.is_file() and temporary.stat().st_size == 0
    assert all(snapshot(jobs / name) == files for name, files in before.items())
