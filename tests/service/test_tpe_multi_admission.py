"""Vector root admission with real owned CPU execution, not public routing."""

import copy
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.skipif(os.name != "nt", reason="Actual owned data preview and CPU execution require Windows Job handles")
def test_actual_vector_root_concurrent_admission_and_restart_replay(tmp_path):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    original = copy.deepcopy(order)
    manager = JobManager(tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: admission.submit_multi(
                manager, order, idempotency_key="same-vector-root", allowed_roots=[tmp_path]), range(2)))
        assert sorted(reused for _, reused in results) == [False, True]
        assert results[0][0]["job_id"] == results[1][0]["job_id"]
        run_id = results[0][0]["job_id"]
        assert run_id.startswith("multi-tpe-")
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=240)
        final = manager.get(run_id)
        assert final["status"] == "succeeded" and final["internal_execution_contract"] == MULTI_CONTRACT
        assert final["attempt"] == 1 and final["root_job_id"] == run_id
        assert final["tpe_finalization"]["reserved_epochs"] == 2
        assert final["tpe_finalization"]["remaining_seconds"] > 0
        assert len(manager.list()) == 1 and order == original
        files = _files(tmp_path / run_id)
    finally:
        manager.shutdown()
    # Replay is the original registration, not a fresh data-read permission.
    # Deliberately corrupt this test's source after completion: replay must not
    # observe it again or change any retained run artifact.
    (tmp_path / "data.npz").write_bytes(b"source changed after completed registration")
    manager = JobManager(tmp_path)
    try:
        assert admission.submit_multi(manager, order, idempotency_key="same-vector-root",
                                      allowed_roots=[tmp_path]) == (final, True)
        assert manager.get(run_id) == final and len(manager.list()) == 1
        assert _files(tmp_path / run_id) == files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned preview and runtime gate")
@pytest.mark.parametrize("fault,error,match", [
    ("checksum", ValueError, "canonical sha256"),
    ("scope", TPEDataAccessDenied, None),
    ("data", ValueError, "rejected input or failed"),
    ("scalar", ValueError, "unsupported internal TPE search"),
])
def test_actual_bad_vector_admission_never_registers_or_dispatches(tmp_path, fault, error, match):
    order, _, root = prepared(tmp_path)
    if fault != "scalar":
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
            specification()["multi_objective"])
    roots = [tmp_path]
    if fault == "checksum":
        order["data_bindings"]["cnn.training_data"]["checksum"] = "0" * 64
    elif fault == "scope":
        allowed = tmp_path / "unrelated"
        allowed.mkdir()
        roots = [allowed]
    elif fault == "data":
        (tmp_path / "data.npz").write_bytes(b"not the frozen dataset")
    before = _files(root)
    manager = JobManager(tmp_path)
    try:
        with pytest.raises(error, match=match):
            admission.submit_multi(manager, order, idempotency_key="bad-vector", allowed_roots=roots)
        assert manager.list() == [] and manager.list_orders() == []
        assert _files(root) == before and not list(tmp_path.glob("multi-tpe-*"))
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.parametrize("key", [None, "", " ", True, "x" * 129])
def test_invalid_vector_idempotency_key_is_rejected_before_runtime_or_writes(key):
    with pytest.raises(ValueError, match="nonblank bounded idempotency key"):
        admission.submit_multi(None, {}, idempotency_key=key)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned data observer before failed queue submission")
def test_actual_vector_queue_shutdown_retains_pending_and_restart_never_relaunches(tmp_path):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    manager.shutdown()  # Real executor shutdown, not a mocked queue/proof.
    with pytest.raises(RuntimeError, match="shutdown"):
        admission.submit_multi(manager, order, idempotency_key="queue-stopped", allowed_roots=[tmp_path])
    records = manager.list()
    assert len(records) == 1
    pending = records[0]
    run_id = pending["job_id"]
    assert pending["status"] == "pending" and pending["internal_execution_contract"] == MULTI_CONTRACT
    assert manager.runtime_observation(run_id)["coordination_required"]
    assert not manager._futures and not manager._cancel_tokens
    files = _files(tmp_path / run_id)
    assert not list((tmp_path / run_id).rglob("*.pt"))
    assert not list((tmp_path / run_id).rglob("*.onnx"))
    manager = JobManager(tmp_path)
    try:
        assert admission.submit_multi(manager, order, idempotency_key="queue-stopped",
                                      allowed_roots=[tmp_path]) == (pending, True)
        assert manager.list() == records and _files(tmp_path / run_id) == files
        assert manager.runtime_observation(run_id)["coordination_required"]
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
