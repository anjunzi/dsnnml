"""An index-write failure must retain the committed imported POD and its proof."""

import hashlib
import json
import sqlite3
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def test_committed_import_survives_index_failure_and_recovers_without_refit(tmp_path, monkeypatch):
    failed = tmp_path / "jobs/ready-pod-first-training"
    original, interrupted = sqlite3.connect, []

    class FailingIndexConnection(sqlite3.Connection):
        def execute(self, statement, parameters=(), *args, **kwargs):
            if ("INSERT INTO stage_checkpoints" in statement and parameters
                    and parameters[0] == failed.name):
                manifest = failed / "stages" / parameters[1]
                body = manifest.read_bytes()
                assert not interrupted and json.loads(body)["status"] == "succeeded"
                interrupted.append((manifest, body))
                raise sqlite3.OperationalError("synthetic committed import index write failure")
            return super().execute(statement, parameters, *args, **kwargs)

    def connect(database, *args, **kwargs):
        if Path(database).name == "checkpoint_index.sqlite3":
            assert "factory" not in kwargs
            kwargs["factory"] = FailingIndexConnection
        return original(database, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        with pytest.raises(NodeExecutionError, match="synthetic committed import index write failure"):
            deliver_ready_retry(tmp_path, patch)
    assert len(interrupted) == 1
    manifest, committed_bytes = interrupted[0]
    assert manifest.read_bytes() == committed_bytes  # Never erase already committed progress.
    repository = ProductionOrderRepository(failed.parent)
    record = repository.get_run_with_order(failed.name)
    run, order = record["run"], record["order"]
    journal = run[authority.FIELD]
    assert run["status"] == "failed" and journal["returned"] is True and journal["processes"] == {}
    fact = journal["temporal_import"]
    assert fact["state"] == "failed"
    assert fact["failure_snapshot"]["stage"] == {
        "name": manifest.name, "size_bytes": len(committed_bytes),
        "sha256": hashlib.sha256(committed_bytes).hexdigest(),
    }
    assert not list((failed / "checkpoints/in_progress").glob("*-resume.json"))
    before = {name: snapshot(failed.parent / name) for name in (failed.name, "pod-completed-before-network")}
    guard = authority.prepare_recovery(repository, failed.name, order)
    assert guard["ordinary_recovery"]["temporal_import_failure"]["recovery_authorized"] is False
    guard["recheck"]()
    _, target, _ = run_unstarted_retry((repository, failed, order), "committed-import-first-training")
    actual = repository.get_run(target.name)
    assert actual["status"] == "succeeded" and actual["attempt"] == 3
    assert "s3_temporal_checkpoint_claim" not in actual
    assert all(snapshot(failed.parent / name) == files for name, files in before.items())


