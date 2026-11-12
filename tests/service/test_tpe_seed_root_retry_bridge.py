"""Real root training failure to existing retry engine; lifecycle supplied explicitly."""

import json
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_execution import execute_seeded_retry
from dsnnml.service.tpe_seed_root_failure import (
    close_seeded_root_training_failure,
    inspect_closed_seeded_retry_source,
)
from tests.service import test_tpe_seed_root_execution as fixtures
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_nd_retry_api import _assert_checkpoint_state_equal
from tests.service.test_tpe_seed_retry_execution import continuous


def _partial_actual_root(context):
    from dsnnml.service import tpe_seed_root_execution as module

    original = module.execute_cnn_field

    class FailAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    raise RuntimeError("actual root partial seed failure")

    def partial(trial, **kwargs):
        trial.cancellation_token = FailAfterEpoch()
        return original(trial, **kwargs)

    module.execute_cnn_field = partial
    return module._seeded_root_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root")
@pytest.mark.parametrize("interruption", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_actual_root_failure_reuses_existing_retry_without_retraining_finished_epoch(tmp_path, monkeypatch, interruption):
    order_fixture = fixtures.order_fixture

    def expanded_budget(path):
        order = order_fixture(path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["max_reserved_epochs"] = 12
        return order

    monkeypatch.setattr(fixtures, "order_fixture", expanded_budget)
    repository = fixtures.registered_root(tmp_path)
    monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
    with pytest.raises(NodeExecutionError, match="actual root partial seed failure"):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    terminal = json.loads((tmp_path / "run/tpe/root-terminal.json").read_text())
    assert terminal["phase"] == "failed" and terminal["reserved_epochs"] == 2
    # Root closure is real; child admission remains explicit, not wired JobManager behavior.
    receipt = tmp_path / "run/tpe-supervised-exit.json"
    held = receipt.with_suffix(".held")
    receipt.rename(held)
    try:
        with pytest.raises(FileNotFoundError):
            close_seeded_root_training_failure(repository, tmp_path, "run", error="root training failed")
        assert repository.get_run("run")["status"] == "running"
        assert not (tmp_path / "run/seeded-tpe-root-failure-completion").exists()
    finally:
        held.rename(receipt)
    if interruption:
        class CancelClose(CancellationToken):
            def raise_if_requested(self, point=None):
                if point == interruption:
                    raise CancellationRequested("close interrupted", point)
                return super().raise_if_requested(point)

        with pytest.raises(CancellationRequested, match="close interrupted"):
            close_seeded_root_training_failure(repository, tmp_path, "run", error="root training failed",
                                              cancellation_token=CancelClose())
        assert repository.get_run("run")["status"] == (
            "running" if interruption == "tpe_failure_before_commit" else "failed")
        assert json.loads((tmp_path / "run/status.json").read_text())["status"] == "running"
    source, reused = close_seeded_root_training_failure(repository, tmp_path, "run", error="root training failed")
    assert source["status"] == "failed" and reused == bool(interruption)
    closed_files = _files(tmp_path / "run")
    assert close_seeded_root_training_failure(repository, tmp_path, "run", error="root training failed") == (source, True)
    assert _files(tmp_path / "run") == closed_files
    observed = inspect_closed_seeded_retry_source(repository, tmp_path, "run")
    assert observed["recovery_authorized"] is observed["writes_performed"] is False
    assert observed["evidence"]["phase"] == "failed"
    assert _files(tmp_path / "run") == closed_files and repository.get_run("run") == source
    closure_path = tmp_path / "run/seeded-tpe-root-failure-completion/entry.json"
    original_closure = closure_path.read_bytes()
    damaged = json.loads(original_closure)
    damaged["evidence"]["reserved_epochs"] += 1
    closure_path.write_text(json.dumps(damaged), encoding="utf-8")
    damaged_files = _files(tmp_path / "run")
    with pytest.raises(ValueError, match="evidence differs"):
        inspect_closed_seeded_retry_source(repository, tmp_path, "run")
    assert _files(tmp_path / "run") == damaged_files and repository.get_run("run") == source
    closure_path.write_bytes(original_closure)
    for path in (tmp_path / "run/tpe-supervised-exit.json",
                 tmp_path / "run/seeded-tpe-root-failure-completion/run.json",
                 tmp_path / "run/status.json"):
        saved = path.read_bytes()
        path.write_text("{}", encoding="utf-8")
        unchanged = _files(tmp_path / "run")
        try:
            with pytest.raises(ValueError):
                inspect_closed_seeded_retry_source(repository, tmp_path, "run")
            assert _files(tmp_path / "run") == unchanged and repository.get_run("run") == source
        finally:
            path.write_bytes(saved)
    child = {**source, "job_id": "child", "source_job_id": "run", "attempt": 2,
             "status": "pending", "retry_reason": "continue", "retry_idempotency_key": "",
             "retry_request_fingerprint": _fingerprint({"source_job_id": "run", "reason": "continue"})}
    repository.reserve_retry(source=repository.get_run_with_order("run"), initial_run=child)
    child["status"] = "running"
    repository.upsert_run(child)
    (tmp_path / "child").mkdir()
    order = repository.get_run_with_order("run")["order"]
    for run in (source, child):
        for name, value in (("order", order), ("status", run)):
            (tmp_path / run["job_id"] / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
    before, record = _files(tmp_path / "run"), repository.get_run_with_order("run")
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    calls, step = [], torch.optim.Adam.step

    def counted(self, *args, **kwargs):
        calls.append(1)
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted)
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("retry exported"))
    result = execute_seeded_retry(repository, tmp_path, "run", "child")
    assert result["phase"] == "trials_completed" and len(calls) == 21
    assert result["reserved_epochs"] == 9 and not result["delivery_performed"]
    assert repository.get_run("child")["status"] == "running"
    baseline, snapshot = continuous(tmp_path, order)
    assert snapshot["state"]["history"] == result["journal"]["state"]["history"]
    _assert_checkpoint_state_equal(baseline, tmp_path / "child", 4,
        pattern="tpe/candidate-*/seed-*/trial-*/checkpoints/in_progress/*resume.json")
    assert _files(tmp_path / "run") == before
    assert repository.get_run_with_order("run") == record
