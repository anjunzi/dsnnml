"""Owned failure before the first copy byte keeps absence distinct from missing proof."""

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


def test_owned_copy_failure_before_first_byte_recovers_verified_root_without_fake_progress(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    failed = jobs / "ready-pod-first-training"
    original, interrupted = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == failed / "restored":
            assert not interrupted and not temporary.exists()
            interrupted.append(temporary)
            raise OSError("synthetic failure before first POD copy byte")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic failure before first POD copy byte"):
            deliver_ready_retry(tmp_path, patch)
    assert len(interrupted) == 1 and not interrupted[0].exists()
    assert list(interrupted[0].parent.iterdir()) == []
    repository = ProductionOrderRepository(jobs)
    record = repository.get_run_with_order(failed.name)
    order, journal = record["order"], record["run"][authority.FIELD]
    assert journal["returned"] is True and journal["processes"] == {}
    fact = journal["temporal_import"]
    assert fact["state"] == "failed" and fact["contract"] == "temporal-ready-import-invocation-v2"
    assert fact["failure_snapshot"] == {"contract": "temporal-import-failure-files-v1", "copy": None, "stage": None}
    before = {name: snapshot(jobs / name) for name in (failed.name, "pod-completed-before-network")}
    guard = authority.prepare_recovery(repository, failed.name, order)
    observed = guard["ordinary_recovery"]["temporal_import_failure"]
    assert observed["failure_snapshot"] == fact["failure_snapshot"]
    assert observed["source_job_id"] == failed.name and observed["recovery_authorized"] is False
    assert "temporal_retry_fields" not in guard
    _, target, _ = run_unstarted_retry((repository, failed, order), "before-copy-first-training")
    run = repository.get_run(target.name)
    assert run["status"] == "succeeded" and run["attempt"] == 3
    assert run["s3_temporal_pretraining_claim"] == observed
    assert "s3_temporal_checkpoint_claim" not in run
    assert all(snapshot(jobs / name) == files for name, files in before.items())
