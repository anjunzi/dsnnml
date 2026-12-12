"""An owned import publication failure preserves basis bytes without training."""

import hashlib
import os
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def test_ready_import_failure_can_be_observed_without_inventing_a_child_process(tmp_path, monkeypatch):
    root = tmp_path / "jobs/ready-pod-first-training"
    original, failures = os.replace, []

    def replaced(source, destination, *args, **kwargs):
        if Path(destination).parent == root / "stages":
            failures.append(Path(destination))
            raise OSError("synthetic imported POD manifest publication failure")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replaced)
        with pytest.raises(NodeExecutionError, match="synthetic imported POD manifest publication failure"):
            deliver_ready_retry(tmp_path, patch)
    assert len(failures) == 1
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    run, order = record["run"], record["order"]
    assert run["status"] == "failed" and run[authority.FIELD]["returned"] is True
    assert run[authority.FIELD]["processes"] == {}
    partial = list((root / "restored").rglob("*.pt"))
    assert len(partial) == 1
    assert "sha256:" + hashlib.sha256(partial[0].read_bytes()).hexdigest() == (
        run["s3_temporal_pretraining_claim"]["pod_stage"]["projection"]["checksum"])
    assert not list(root.rglob("*-resume.json"))
    assert not list((root / "stages").glob("*.json"))
    before = {name: snapshot(root.parent / name) for name in (root.name, run["source_job_id"])}
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [entry["run"]["job_id"] for entry in guard["records"]] == [root.name, run["source_job_id"]]
    assert not guard["ordinary_recovery"].get("temporal_training")
    guard["recheck"]()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
