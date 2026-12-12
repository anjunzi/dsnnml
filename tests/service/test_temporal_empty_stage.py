"""A failed empty stage is retained evidence, never a committed manifest."""

from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def test_owned_empty_temporary_stage_preserves_complete_basis_and_recovers(tmp_path, monkeypatch):
    failed = tmp_path / "jobs/ready-pod-first-training"
    original, interrupted = Path.write_text, []

    def written(path, data, *args, **kwargs):
        if path.parent == failed / "stages" and path.name.endswith(".tmp"):
            assert not interrupted and not path.exists()
            path.write_bytes(b"")
            interrupted.append(path)
            raise OSError("synthetic empty POD temporary stage")
        return original(path, data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(NodeExecutionError, match="synthetic empty POD temporary stage"):
            deliver_ready_retry(tmp_path, patch)
    assert len(interrupted) == 1 and interrupted[0].read_bytes() == b""
    repository = ProductionOrderRepository(failed.parent)
    record = repository.get_run_with_order(failed.name)
    run, order = record["run"], record["order"]
    journal = run[authority.FIELD]
    assert journal["returned"] is True and journal["processes"] == {}
    fact = journal["temporal_import"]
    assert fact["contract"] == "temporal-ready-import-invocation-v2" and fact["state"] == "failed"
    copied = list((failed / "restored").rglob("checkpoint.pt"))
    assert len(copied) == 1 and copied[0].stat().st_size > 0
    assert fact["failure_snapshot"] == {
        "contract": "temporal-import-failure-files-v1",
        "copy": {"name": "checkpoint.pt", "size_bytes": copied[0].stat().st_size,
                 "sha256": run["s3_temporal_pretraining_claim"]["pod_stage"]["projection"]["checksum"].split(":")[1]},
        "stage": {"name": interrupted[0].name, "size_bytes": 0,
                  "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    }
    before = {name: snapshot(failed.parent / name) for name in (failed.name, "pod-completed-before-network")}
    guard = authority.prepare_recovery(repository, failed.name, order)
    observed = guard["ordinary_recovery"]["temporal_import_failure"]
    assert observed["temporary_manifest"] == fact["failure_snapshot"]["stage"]
    assert observed["recovery_authorized"] is False and "temporal_retry_fields" not in guard
    guard["recheck"]()
    _, target, _ = run_unstarted_retry((repository, failed, order), "empty-stage-first-training")
    actual = repository.get_run(target.name)
    assert actual["status"] == "succeeded" and actual["attempt"] == 3
    assert actual["s3_temporal_pretraining_claim"] == observed
    assert "s3_temporal_checkpoint_claim" not in actual
    assert all(snapshot(failed.parent / name) == files for name, files in before.items())
