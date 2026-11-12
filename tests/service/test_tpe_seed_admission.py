"""Internal seeded admission; public schemas remain closed to repetitions."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service import tpe_data_preview as preview
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from tests.service.test_cnn_resume import _data
from tests.service.test_tpe_seed_order import order_fixture


def prepared(tmp_path):
    order = order_fixture(tmp_path)
    data = _data(tmp_path / "data.npz")
    order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    return order


@pytest.mark.skipif(os.name != "nt", reason="Actual bounded data observer")
@pytest.mark.parametrize("fault", [None, "checksum", "scope"])
def test_real_seeded_observation_never_registers_or_trains(tmp_path, fault):
    manager = JobManager(tmp_path)
    try:
        order = prepared(tmp_path)
        roots = [tmp_path]
        if fault == "checksum":
            order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + "0" * 64
        elif fault == "scope":
            roots = []
        if fault:
            with pytest.raises(ValueError):
                preview.inspect_isolated(manager, order, _seeded=True, allowed_roots=roots)
        else:
            result = preview.inspect_isolated(manager, order, _seeded=True, allowed_roots=roots)
            assert result["contract"] == SEEDED_CONTRACT and result["data_validation"] == "observed_valid"
            assert result["split_rows"] == {"train": 9, "validation": 5, "test": 5}
            assert result["process_observation"]["tree"]["active_processes"] == 0
            assert not result["dispatch_authorized"] and not result["persistent_state_modified"]
        assert manager._orders.list_runs() == [] and not manager._futures
        assert not list(tmp_path.rglob("*.onnx"))
    finally:
        manager.shutdown()


def test_seeded_concurrent_replay_observes_and_enqueues_only_once(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order = prepared(tmp_path)
        observed, dispatched = [], []
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        def inspect(manager, value, **kwargs):
            assert kwargs["_seeded"] is True
            observed.append(1)
            return {**admission.preview(manager, value, _seeded=True), "data_validation": "observed_valid",
                    "dataset_sha256": value["data_bindings"]["cnn.training_data"]["checksum"][7:]}
        def enqueue(run, value, *, reserved):
            assert reserved and value == order
            dispatched.append(run["job_id"])
            return run
        monkeypatch.setattr(preview, "inspect_isolated", inspect)
        monkeypatch.setattr(manager, "_enqueue_run", enqueue)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: admission.submit(manager, order, idempotency_key="same", _seeded=True), range(2)))
        assert len(observed) == len(dispatched) == len(manager._orders.list_runs()) == 1
        assert sorted(replayed for _, replayed in results) == [False, True]
        assert results[0][0] == results[1][0]
        assert results[0][0]["internal_execution_contract"] == SEEDED_CONTRACT
        assert dispatched[0].startswith("seeded-tpe-")
        monkeypatch.setattr(preview, "inspect_isolated", lambda *a, **k: pytest.fail("replay observed data"))
        assert admission.submit(manager, order, idempotency_key="same", _seeded=True)[1]
        monkeypatch.setattr(preview, "inspect_isolated", inspect)
        with pytest.raises(OrderConflictError):
            admission.submit(manager, {**order, "name": "changed"}, idempotency_key="same", _seeded=True)
        assert len(dispatched) == len(manager._orders.list_runs()) == 1
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual isolated observation and owned CPU training")
def test_real_seeded_submission_completes_and_replay_never_redispatches(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        initial, reused = admission.submit(manager, order, idempotency_key="real-seeded", allowed_roots=[tmp_path], _seeded=True)
        assert not reused and initial["status"] == "pending"
        run_id = initial["job_id"]
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=420)
        final = manager.get(run_id)
        assert final["status"] == "succeeded"
        assert (tmp_path / run_id / "onnx/blackbox_step.onnx").is_file()
        monkeypatch.setattr(preview, "inspect_isolated", lambda *a, **k: pytest.fail("replay observed data"))
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("replay dispatched"))
        assert admission.submit(manager, order, idempotency_key="real-seeded", allowed_roots=[tmp_path],
                                _seeded=True) == (final, True)
        assert len(manager._orders.list_runs()) == 1 and not manager._futures
    finally:
        manager.shutdown()
