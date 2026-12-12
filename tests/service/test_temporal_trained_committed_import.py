"""A trained-source committed POD import survives an index-write failure."""

import hashlib
import json
import sqlite3
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_trained_import_generations import (
    failed_import,  # noqa: F401 -- shared synthetic fixture
    retry_trained,
)


@pytest.fixture(scope="module")
def committed_import(failed_import):  # noqa: F811 -- new fixture, never old task evidence
    repository, source, order = failed_import
    root = source.parent / "trained-committed-index-failed"
    before = {name: snapshot(root.parent / name) for name in (source.name, "source")}
    original, interrupted = sqlite3.connect, []

    class FailingIndexConnection(sqlite3.Connection):
        def execute(self, statement, parameters=(), *args, **kwargs):
            if ("INSERT INTO stage_checkpoints" in statement and parameters
                    and parameters[0] == root.name):
                path = root / "stages" / parameters[1]
                body = path.read_bytes()
                assert not interrupted and json.loads(body)["status"] == "succeeded"
                interrupted.append((path, body))
                raise sqlite3.OperationalError("synthetic trained committed-import index failure")
            return super().execute(statement, parameters, *args, **kwargs)

    def connect(database, *args, **kwargs):
        if Path(database).name == "checkpoint_index.sqlite3":
            assert "factory" not in kwargs
            kwargs["factory"] = FailingIndexConnection
        return original(database, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        with pytest.raises(NodeExecutionError, match="synthetic trained committed-import index failure"):
            retry_trained(failed_import, root.name)
    assert len(interrupted) == 1
    manifest, committed_bytes = interrupted[0]
    assert manifest.read_bytes() == committed_bytes
    run = repository.get_run(root.name)
    journal = run[authority.FIELD]
    assert run["status"] == "failed" and journal["returned"] is True and journal["processes"] == {}
    assert run["source_job_id"] == source.name and run["root_job_id"] == "source" and run["attempt"] == 3
    fact = journal["temporal_import"]
    assert fact["contract"] == "temporal-trained-import-invocation-v1" and fact["state"] == "failed"
    assert fact["failure_snapshot"]["stage"] == {
        "name": manifest.name, "size_bytes": len(committed_bytes),
        "sha256": hashlib.sha256(committed_bytes).hexdigest()}
    assert fact["failure_snapshot"]["copy"]["name"] == "checkpoint.pt"
    assert run["s3_temporal_checkpoint_claim"]["completed_epoch"] == 2
    assert "s3_temporal_pretraining_claim" not in run
    assert not list((root / "checkpoints/in_progress").glob("*.pt"))
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [r["run"]["job_id"] for r in guard["records"]] == [root.name, source.name, "source"]
    assert set(guard["ordinary_recovery"]["temporal_trained_imports"]) == {root.name, source.name}
    assert [r["run_id"] for r in guard["ordinary_recovery"]["temporal_training"]] == ["source"]
    guard["recheck"]()
    return repository, root, order


def test_trained_committed_import_keeps_mixed_failed_windows_and_delivers_without_training(committed_import):
    repository, root, order = committed_import
    before = {name: snapshot(root.parent / name) for name in (
        root.name, "first-trained-import-failure", "source")}
    _, delivered, _ = retry_trained(committed_import, "trained-committed-final-delivery")
    run = repository.get_run(delivered.name)
    assert run["status"] == "succeeded" and run["attempt"] == 4
    assert run["source_job_id"] == root.name and run["root_job_id"] == "source"
    assert run["s3_temporal_checkpoint_claim"]["run_id"] == "source"
    assert run["s3_temporal_checkpoint_claim"]["completed_epoch"] == 2
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
