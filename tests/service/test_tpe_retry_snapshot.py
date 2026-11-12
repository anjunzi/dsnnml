"""Startup publication failure, not numerical candidate admission evidence."""

import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder, load_retry_prepared
from tests.service.test_tpe_supervision import prepared, simulated_stop


def test_snapshot_without_intent_is_not_reopened_or_accepted(tmp_path, monkeypatch):
    import dsnnml.service.tpe_retry_supervision as module

    order, request, root = prepared(tmp_path)
    repository = ProductionOrderRepository(tmp_path)
    # This fixture exercises publication only; real approved snapshots are
    # exercised by the supervised CPU worker tests, not this synthetic record.
    snapshot = {"phase": "prepared", "source_run_id": "source", "child_run_id": "run",
                "recovery_authorized": False}
    run = {"job_id": "run", "order_id": order["order_id"], "status": "pending", FIELD: snapshot}
    repository.reserve(order=order, job_id="run", request_fingerprint="snapshot-publication-test",
                       idempotency_key=None, initial_run=run)
    run["status"] = "running"
    repository.upsert_run(run)
    recorder = TPERetryStopRecorder(repository, request, order, snapshot)
    original = module._publish

    def failed_intent(path, value):
        if path.name == "tpe-retry-supervision-start.json":
            raise OSError("injected intent publication failure")
        original(path, value)

    monkeypatch.setattr(module, "_publish", failed_intent)
    with pytest.raises(OSError):
        recorder.arm()
    assert (root / "tpe-retry-prepared.json").is_file()
    assert not (root / "tpe-retry-supervision-start.json").exists()
    with pytest.raises((ValueError, OSError)):
        load_retry_prepared(repository, request, order)
    with pytest.raises(ValueError, match="armed"):
        recorder.record(simulated_stop())
    monkeypatch.setattr(module, "_publish", original)
    with pytest.raises(FileExistsError):
        TPERetryStopRecorder(repository, request, order, snapshot).arm()
    assert repository.get_run("run") == run
