"""Launch transactions must not defer their storage effects to garbage collection."""

import gc

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot


def test_finished_launch_transaction_does_not_change_storage_on_collection(tmp_path):
    # Pin collection timing, not a repository collaborator; no model is trained.
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        repository = ProductionOrderRepository(tmp_path / "jobs")
        order = {"order_id": "synthetic-launch", "recipe_snapshot": {
            "nodes": [{"node_id": "network", "component": "LSTMBlackbox", "parameters": {}}]}}
        run = dict(job_id="launch", order_id=order["order_id"], status="pending", device="cpu",
                   execution_mode="thread", source_job_id="", root_job_id="launch", attempt=1, delivery_options={})
        repository.reserve(order=order, job_id="launch", initial_run=run,
                           request_fingerprint="synthetic-launch", idempotency_key=None)
        repository.upsert_run({**run, "status": "running"})
        token = authority.begin(repository, "launch", order, "thread")
        authority.returned(token)
        record = repository.get_run_with_order("launch")
        before = snapshot(repository.jobs_dir)
        gc.collect()
        after = snapshot(repository.jobs_dir)
        assert after == before, "completed launch must close storage before unrelated read-only work"
        assert repository.get_run_with_order("launch") == record
    finally:
        gc.collect()
        if enabled:
            gc.enable()
