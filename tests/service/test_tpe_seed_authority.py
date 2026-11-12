"""SQLite lineage gates; only the real_owned test proves actual process exit."""

import hashlib
import json
import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import (
    ProductionOrderRepository,
    ReadOnlyRunRepository,
    _fingerprint,
)
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import inspect_seeded_retry_source
from dsnnml.service.tpe_supervision import SeededTPEStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_cnn_resume import _data
from tests.service.test_tpe_seed_order import order_fixture
from tests.service.test_tpe_supervision import _failed, simulated_stop


def owned(tmp_path, *, real=False, worker=None, max_reserved_epochs=None):
    order = order_fixture(tmp_path)
    if max_reserved_epochs is not None:
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["max_reserved_epochs"] = max_reserved_epochs
    if worker is not None:
        path = _data(tmp_path / "data.npz")
        order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    repository = ProductionOrderRepository(tmp_path)
    source = dict(job_id="run", order_id=order["order_id"], status="pending", device="cpu",
                  source_job_id="", root_job_id="run", attempt=1,
                  internal_execution_contract=SEEDED_CONTRACT, delivery_options={})
    repository.reserve(order=order, job_id="run", request_fingerprint=repository.request_fingerprint(
        order, device="cpu", delivery_options={}), idempotency_key=None, initial_run=source)
    context = prepare_seeded_tpe_order(order, tmp_path / "run", "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    recorder = SeededTPEStopRecorder(request, order)
    (tmp_path / "run/order.json").write_text(json.dumps(order))
    if real:
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("CNNFieldEncoder", worker or _failed))
        with pytest.raises(NodeExecutionError) as error:
            NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
                registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
        if worker is not None:
            assert "owned partial seed failure" in str(error.value), str(error.value)
    else:
        recorder.arm()
        recorder.record(simulated_stop())  # Format/lineage fixture, not actual stopped proof.
    source["status"] = "failed"
    repository.upsert_run(source)
    child = {**source, "job_id": "child", "source_job_id": "run", "attempt": 2, "status": "pending",
             "retry_reason": "continue", "retry_idempotency_key": "",
             "retry_request_fingerprint": _fingerprint({"source_job_id": "run", "reason": "continue"})}
    repository.reserve_retry(source=repository.get_run_with_order("run"), initial_run=child)
    child["status"] = "running"
    repository.upsert_run(child)
    (tmp_path / "child").mkdir()
    for run in (source, child):
        (tmp_path / run["job_id"] / "order.json").write_text(json.dumps(order))
        (tmp_path / run["job_id"] / "status.json").write_text(json.dumps(run))
    return repository


@pytest.mark.skipif(os.name != "nt", reason="Real owned Windows exit")
def test_real_owned_exit_with_repository_lineage_is_readonly(tmp_path):
    repository = owned(tmp_path, real=True)
    reader = ReadOnlyRunRepository(repository.db_path)
    before = {name: _files(tmp_path / name) for name in ("run", "child")}
    records = [reader.get_run_with_order(name) for name in ("run", "child")]
    database = repository.db_path.read_bytes()
    result = inspect_seeded_retry_source(reader, tmp_path, "run", "child")
    assert result["authority_status"] == "verified_lineage_and_stop"
    assert result["remaining_seconds"] > 0 and not result["recovery_authorized"]
    # SQLite mode=ro may create WAL coordination sidecars; no authority mutation.
    assert {name: _files(tmp_path / name) for name in ("run", "child")} == before
    assert [reader.get_run_with_order(name) for name in ("run", "child")] == records
    assert repository.db_path.read_bytes() == database


@pytest.mark.parametrize("who,field,value", [("run", "status", "running"), ("child", "status", "pending"),
    ("child", "source_job_id", "another"), ("child", "root_job_id", "another"),
    ("child", "attempt", 3), ("child", "internal_execution_contract", "cnn-tpe-order-v1")])
def test_inconsistent_lifecycle_even_with_matching_disk_rejected(tmp_path, who, field, value):
    repository = owned(tmp_path)
    run = repository.get_run(who)
    run[field] = value
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    (tmp_path / who / "status.json").write_text(json.dumps(run))
    with pytest.raises(ValueError):
        inspect_seeded_retry_source(repository, tmp_path, "run", "child")


def test_missing_stop_does_not_allow_failed_run_recovery(tmp_path):
    repository = owned(tmp_path)
    (tmp_path / "run/tpe-supervised-exit.json").unlink()
    with pytest.raises(FileNotFoundError):
        inspect_seeded_retry_source(repository, tmp_path, "run", "child")
