"""Actual registered root, without a synthetic failed parent or retry Run."""

import hashlib
import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import AuthorityChangedError, ProductionOrderRepository
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_cnn_resume import _data
from tests.service.test_tpe_seed_order import order_fixture


def registered_root(tmp_path):
    order = order_fixture(tmp_path)
    path = _data(tmp_path / "data.npz")
    order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    repository = ProductionOrderRepository(tmp_path)
    run = dict(job_id="run", order_id=order["order_id"], status="pending", device="cpu",
        source_job_id="", root_job_id="run", attempt=1, internal_execution_contract=SEEDED_CONTRACT,
        delivery_options={})
    repository.reserve(order=order, job_id="run", request_fingerprint=repository.request_fingerprint(
        order, device="cpu", delivery_options={}), idempotency_key=None, initial_run=run)
    run["status"] = "running"
    repository.upsert_run(run)
    for name, value in (("order", order), ("status", run)):
        (tmp_path / "run" / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
    return repository


def _observed_root(context):
    import torch

    from dsnnml.service.tpe_seed_root_execution import _seeded_root_worker

    root = context.runtime.local_workspace()
    count, original = [0], torch.optim.Adam.step

    def step(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        count[0] += 1
        (root / "test-root-steps").write_text(str(count[0]))
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError("root training exported a model")

    torch.optim.Adam.step = step
    torch.onnx.export = forbidden
    return _seeded_root_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU root")
@pytest.mark.parametrize("mode", ["success", "cancel"])
def test_fresh_registered_root_trains_once_without_parent(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    monkeypatch.setattr(execution, "_seeded_root_worker", _observed_root)

    class CancelAfterTrainingStarts(CancellationToken):
        @property
        def is_requested(self):
            if (root / "test-root-steps").exists():
                self.request("cancel actual seeded root")
            return super().is_requested

    if mode == "success":
        result = execution.execute_owned_seeded_root(repository, tmp_path, "run")
        assert result["result"]["phase"] == "trials_completed"
        assert result["result"]["reserved_epochs"] == 8
        assert int((root / "test-root-steps").read_text()) == 24
        assert result["stopped"]["tree_exit_status"] == "observed_empty_owned_job"
        assert not result["run_success_authorized"] and not result["settlement_performed"]
        compiled = prepare_seeded_tpe_order(before["order"], root, "run")
        search = open_seeded_search(compiled)
        snapshot = search.verify(lambda journal, seed: seeded_candidate_context(compiled, journal, seed))
        assert snapshot["decision"]["status"] == "complete"
        assert len(snapshot["state"]["completed"]) == 2
        assert snapshot["sha256"] == result["result"]["journal_sha256"]
    else:
        with pytest.raises(CancellationRequested, match="cancel actual seeded root"):
            execution.execute_owned_seeded_root(repository, tmp_path, "run", cancellation_token=CancelAfterTrainingStarts())
        assert (root / "test-root-steps").exists()
        receipt = json.loads((root / "tpe-supervised-exit.json").read_text())
        assert receipt["stopped"]["tree"]["active_processes"] == 0
    assert repository.get_run_with_order("run") == before
    assert not (tmp_path / "child").exists() and not list(root.rglob("*.onnx"))
    files = _files(root)
    with pytest.raises(ValueError, match="consumed"):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    assert _files(root) == files and repository.get_run_with_order("run") == before


@pytest.mark.parametrize("change", [{"status": "failed"}, {"attempt": 2}, {"source_job_id": "other"},
                                   {"root_job_id": "other"}, {"tpe_seed_finalization": {}}])
def test_nonfresh_root_rejects_before_start(tmp_path, change):
    repository = registered_root(tmp_path)
    run = {**repository.get_run("run"), **change}
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = _files(tmp_path / "run")
    with pytest.raises(ValueError, match="fresh running authority"):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    assert _files(tmp_path / "run") == before


def test_root_arm_rechecks_concurrent_authority_before_writes(tmp_path):
    repository = registered_root(tmp_path)
    record = repository.get_run_with_order("run")
    context = prepare_seeded_tpe_order(record["order"], tmp_path / "run", "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = execution._RegisteredSeedRoot(repository, request, record["order"])
    changed = {**record["run"], "maintenance_note": "concurrent owner"}
    repository.upsert_run(changed)
    files = _files(tmp_path / "run")
    with pytest.raises(AuthorityChangedError):
        owner.arm()
    assert _files(tmp_path / "run") == files and repository.get_run("run") == changed


def test_root_rejects_stale_disk_replica_without_repair(tmp_path):
    repository = registered_root(tmp_path)
    path = tmp_path / "run/status.json"
    path.write_text(json.dumps({**repository.get_run("run"), "status": "pending"}))
    files = _files(tmp_path / "run")
    with pytest.raises(ValueError, match="replicas differ"):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    assert _files(tmp_path / "run") == files
