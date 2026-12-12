"""An interrupted strict POD import retains partial bytes, not a usable model."""

import hashlib
import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_retry import deliver_ready_retry


@pytest.mark.parametrize("snapshot_unavailable", [False, True], ids=["recorded", "unreadable"])
def test_incomplete_basis_copy_preserves_partial_bytes_and_source(tmp_path, monkeypatch, snapshot_unavailable):
    jobs = tmp_path / "jobs"
    parent = jobs / "pod-completed-before-network"
    target = jobs / "ready-pod-first-training"
    original, interrupted, before = shutil.copyfile, [], []
    original_open = Path.open

    def opened(path, mode="r", *args, **kwargs):
        if (snapshot_unavailable and interrupted and mode == "rb"
                and plain_path(path) == plain_path(interrupted[0][0])):
            raise OSError("synthetic failure evidence unreadable")
        return original_open(path, mode, *args, **kwargs)

    def interrupted_copy(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == target / "restored":
            assert not interrupted
            with Path(source).open("rb") as stream:
                prefix = stream.read(64)
            assert len(prefix) == 64
            before.append(snapshot(parent))
            temporary.write_bytes(prefix)
            interrupted.append((temporary, prefix))
            raise OSError("synthetic incomplete temporal basis copy")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", interrupted_copy)
        patch.setattr(Path, "open", opened)
        with pytest.raises(NodeExecutionError, match="synthetic incomplete temporal basis copy"):
            deliver_ready_retry(tmp_path, patch)
    assert len(interrupted) == 1 and snapshot(parent) == before[0]
    repository = ProductionOrderRepository(jobs)
    record = repository.get_run_with_order(target.name)
    run = record["run"]
    journal = run[authority.FIELD]
    assert run["status"] == "failed" and journal["returned"] is True
    assert journal["temporal_import"]["state"] == "failed" and journal["processes"] == {}
    assert not list((target / "checkpoints/in_progress").glob("*"))
    assert not (target / "card.json").exists() and not (target / "onnx/blackbox_step.onnx").exists()
    temporary, prefix = interrupted[0]
    assert temporary.is_file(), "Failed inline import must preserve its partial copy as evidence"
    assert temporary.read_bytes() == prefix
    fact = journal["temporal_import"]
    assert fact["contract"] == "temporal-ready-import-invocation-v2"
    expected_snapshot = {
        "contract": "temporal-import-failure-files-v1",
        "copy": {"name": temporary.name, "sha256": hashlib.sha256(prefix).hexdigest(), "size_bytes": 64},
        "stage": None,
    }
    assert fact["failure_snapshot"] == (None if snapshot_unavailable else expected_snapshot)
    # Missing owner evidence remains denied. The separate original-Run retry
    # test covers the recorded case; no caller may load the incomplete prefix.
    failed_before = snapshot(target)
    if snapshot_unavailable:
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, target.name, record["order"])
    assert snapshot(target) == failed_before and snapshot(parent) == before[0]
