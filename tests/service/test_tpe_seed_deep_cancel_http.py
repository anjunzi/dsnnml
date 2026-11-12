"""Cancellation of a sixth registered Run cannot bypass lineage authority."""

import os
from threading import Event

import pytest

from tests.service.test_cnn_progress_inspection import _files


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows minimal CPU HTTP")
def test_sixth_run_http_cancel_keeps_ancestors_and_cannot_recover(tmp_path, monkeypatch):
    from tests.service.test_tpe_seed_root_delivery_failure import (
        test_closed_root_delivery_recovers_via_http_without_training as recover,
    )

    class CancellationVerified(Exception):
        pass

    def cancel(client, repository, root, parent, ancestors):
        assert len(ancestors) == 5
        records = {run_id: repository.get_run_with_order(run_id) for run_id in ancestors}
        manager = client.app.state.manager
        entered, release = Event(), Event()
        original = manager._run

        def wait_before_queue_start(*args):
            entered.set()
            assert release.wait(30), "sixth Run HTTP cancel did not release queued worker"
            return original(*args)

        with monkeypatch.context() as fault:
            fault.setattr(manager, "_run", wait_before_queue_start)
            try:
                response = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                       json={"idempotency_key": "cancel-at-depth-six"})
                assert response.status_code == 202, response.text
                run_id = response.json()["job_id"]
                assert entered.wait(30)
                with manager._lock:
                    future = manager._futures[run_id]
                canceled = client.post("/jobs/" + run_id + "/cancel", json={"reason": "stop deep child"})
                assert canceled.status_code == 200, canceled.text
                assert canceled.json()["status"] == "canceled"
            finally:
                release.set()
            future.result(timeout=30)
        assert client.get("/jobs/" + run_id).json()["status"] == "canceled"
        assert len(repository.list_runs()) == 6
        canceled_records = repository.list_runs()
        files = _files(root / run_id)
        assert not (root / run_id / "tpe").exists()
        rejected = client.post("/cnn/tpe/seeded/jobs/" + run_id + "/retry",
                               json={"idempotency_key": "cannot-recover-canceled"})
        assert rejected.status_code == 409, rejected.text
        assert repository.list_runs() == canceled_records and _files(root / run_id) == files
        for ancestor, snapshot in ancestors.items():
            assert _files(root / ancestor) == snapshot
            assert repository.get_run_with_order(ancestor) == records[ancestor]
        raise CancellationVerified()

    with pytest.raises(CancellationVerified):
        recover(tmp_path, monkeypatch, "export", "multigeneration",
                failure_stages=("import", "import", "import", "import"),
                before_final_retry=cancel)
