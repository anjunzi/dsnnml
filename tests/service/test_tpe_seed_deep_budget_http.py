"""Finite deep-lineage budget exhaustion through actual recovery HTTP."""

import os
import time
from pathlib import Path

import pytest

from tests.service.test_cnn_progress_inspection import _files


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows minimal CPU HTTP")
def test_six_run_import_exhaustion_never_replenishes_ancestor_budget(tmp_path, monkeypatch):
    from tests.service.test_tpe_seed_root_delivery_failure import (
        test_closed_root_delivery_recovers_via_http_without_training as recover,
    )

    class ExhaustionVerified(Exception):
        pass

    def exhaust(client, repository, root, parent, ancestors):
        assert len(ancestors) == 5
        records = {run_id: repository.get_run_with_order(run_id) for run_id in ancestors}
        clock, original_open = time.monotonic, Path.open
        offset = [0.]

        def slow_import(path, mode="r", *args, **kwargs):
            if mode == "xb" and path.suffix == ".pt" and "checkpoints" in path.parts:
                offset[0] = 3601.
            return original_open(path, mode, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(time, "monotonic", lambda: clock() + offset[0])
            fault.setattr(Path, "open", slow_import)
            response = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                   json={"idempotency_key": "exhaust-at-depth-six"})
            assert response.status_code == 202, response.text
            run_id = response.json()["job_id"]
            manager = client.app.state.manager
            with manager._lock:
                future = manager._futures.get(run_id)
            if future is not None:
                future.result(timeout=3600)
            assert client.get("/jobs/" + run_id).json()["status"] == "failed"
        bill = repository.get_run(run_id)["tpe_seed_delivery_recovery"]
        assert bill["phase"] == "import_failed" and bill["error_type"] == "TimeoutError"
        assert bill["remaining_seconds"] == 0 and bill["charged_seconds"] >= 3600
        assert bill["reserved_epochs"] == 8 and bill["training_performed"] is False
        assert len(repository.list_runs()) == 6
        closed_records = repository.list_runs()
        failed_files = _files(root / run_id)
        directories = {path.name for path in root.iterdir() if path.is_dir()}
        for _ in range(2):
            rejected = client.post("/cnn/tpe/seeded/jobs/" + run_id + "/retry",
                                   json={"idempotency_key": "must-not-reset-budget"})
            assert rejected.status_code == 422, rejected.text
            assert repository.list_runs() == closed_records
            assert _files(root / run_id) == failed_files
            assert {path.name for path in root.iterdir() if path.is_dir()} == directories
        for ancestor, snapshot in ancestors.items():
            assert _files(root / ancestor) == snapshot
            assert repository.get_run_with_order(ancestor) == records[ancestor]
        # Stop the shared success scenario only after all negative assertions.
        raise ExhaustionVerified()

    with pytest.raises(ExhaustionVerified):
        recover(tmp_path, monkeypatch, "export", "multigeneration",
                failure_stages=("import", "import", "export", "publication"),
                before_final_retry=exhaust)
