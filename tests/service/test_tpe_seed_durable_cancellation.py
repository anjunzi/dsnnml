"""Actual seeded root observes a durable request through its parent token."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_cancellation as cancellation
from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.tpe_seed_root_lifecycle import execute_seeded_root_lifecycle
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_execution import _observed_root, registered_root


def _observed_child(context):
    import torch

    from dsnnml.service.tpe_seed_dispatch import _seeded_retry_worker

    original = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        (context.runtime.local_workspace() / "test-child-step").write_text("trained")
        return result

    torch.optim.Adam.step = step
    return _seeded_retry_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU owned child")
def test_actual_child_observes_durable_request_and_records_stop(tmp_path, monkeypatch):
    from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
    from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
    from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
    from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD
    from tests.service.test_tpe_seed_authority import owned
    from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker

    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    root = tmp_path / "child"
    source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
    monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _observed_child)
    requests = []

    class ObserveRequest(cancellation.DurableTPECancellation):
        @property
        def is_requested(self):
            if (root / "test-child-step").exists() and not requests:
                before = repository.get_run("child")
                requests.append(cancellation.request_tpe_cancellation(repository, tmp_path, "child", reason="child stop"))
                assert repository.get_run("child") == before and not self.token.is_requested
            return super().is_requested

    token = ObserveRequest(repository, tmp_path, "child")
    with pytest.raises(CancellationRequested, match="child stop"):
        execute_owned_seeded_retry(repository, tmp_path, "child", cancellation_token=token)
    assert len(requests) == 1
    stopped = json.loads((root / "seeded-tpe-retry-exit.json").read_text())
    assert stopped["stopped"]["tree"]["active_processes"] == 0
    assert repository.get_run("child")["status"] == "running"  # Closure is a separate owner.
    assert repository.get_run("child")[SETTLEMENT_FIELD]["phase"] in {"execution_canceled", "execution_interrupted"}
    assert not list(root.rglob("*.onnx"))
    assert cancellation.DurableTPECancellation(repository, tmp_path, "child").reason == "child stop"
    assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files


def test_child_request_is_pinned_idempotent_and_restart_visible(tmp_path):
    from dsnnml.service.tpe_queue import transition_queued_seeded_retry
    from tests.service.test_tpe_seed_queue import pending_child

    repository, root = pending_child(tmp_path)
    transition_queued_seeded_retry(repository, tmp_path, root.name, start=True)
    before, source_files = repository.get_run(root.name), _files(tmp_path / "run")
    first = cancellation.request_tpe_cancellation(repository, tmp_path, root.name, reason="child stop")
    assert "source_sha256" in first["request"]["binding"]
    assert cancellation.request_tpe_cancellation(repository, tmp_path, root.name, reason="later") == {
        "request": first["request"], "reused": True}
    token = cancellation.DurableTPECancellation(repository, tmp_path, root.name)
    with pytest.raises(CancellationRequested, match="child stop"):
        token.raise_if_requested("restarted_owner")
    assert repository.get_run(root.name) == before and _files(tmp_path / "run") == source_files
    repository.upsert_run({**repository.get_run("run"), "note": "changed source"})
    changed = _files(root)
    with pytest.raises(ValueError, match="binding"):
        cancellation.request_tpe_cancellation(repository, tmp_path, root.name)
    reopened = cancellation.DurableTPECancellation(repository, tmp_path, root.name)
    with pytest.raises(ValueError, match="binding"):
        reopened.raise_if_requested()
    assert not reopened.token.is_requested and _files(root) == changed


@pytest.mark.parametrize("fault", ["pending", "source_running", "source_delivery", "cross_root", "generation"])
def test_child_cancellation_invalid_ancestry_never_writes(tmp_path, fault):
    from dsnnml.service.tpe_queue import transition_queued_seeded_retry
    from tests.service.test_tpe_seed_queue import pending_child

    repository, root = pending_child(tmp_path)
    if fault != "pending":
        transition_queued_seeded_retry(repository, tmp_path, root.name, start=True)
    target = "run" if fault.startswith("source_") else root.name
    change = {"source_running": {"status": "running"}, "source_delivery": {"tpe_seed_root_delivery": {}},
              "cross_root": {"root_job_id": "other"}, "generation": {"attempt": 3}, "pending": {}}[fault]
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run(target), **change})
    before, files = repository.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        cancellation.request_tpe_cancellation(repository, tmp_path, root.name)
    if fault != "pending":
        with pytest.raises(ValueError):
            cancellation.DurableTPECancellation(repository, tmp_path, root.name)
    assert repository.get_run(root.name) == before and _files(root) == files


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU owned root")
def test_durable_request_stops_actual_root_without_requesting_inmemory_token(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    root = tmp_path / "run"
    monkeypatch.setattr(execution, "_seeded_root_worker", _observed_root)
    requests = []

    class ObserveRequest(cancellation.DurableTPECancellation):
        @property
        def is_requested(self):
            if (root / "test-root-steps").exists() and not requests:
                before = repository.get_run("run")
                requests.append(cancellation.request_tpe_cancellation(repository, tmp_path, "run",
                                                                      reason="durable seeded stop"))
                assert repository.get_run("run") == before
                assert not self.token.is_requested
            return super().is_requested

    token = ObserveRequest(repository, tmp_path, "run")
    with pytest.raises(CancellationRequested, match="durable seeded stop"):
        execute_seeded_root_lifecycle(repository, tmp_path, "run", cancellation_token=token)
    assert len(requests) == 1
    assert repository.get_run("run")["status"] == "canceled"
    assert cancellation.DurableTPECancellation(repository, tmp_path, "run").reason == "durable seeded stop"
    assert not list(root.rglob("*.onnx"))
    files, run = _files(root), repository.get_run("run")
    with pytest.raises(ValueError, match="actual running"):
        cancellation.request_tpe_cancellation(repository, tmp_path, "run", reason="too late")
    assert _files(root) == files and repository.get_run("run") == run


@pytest.mark.parametrize("change", [{"attempt": 2}, {"source_job_id": "parent"},
                                   {"root_job_id": "other"}, {"internal_execution_contract": "other"}])
def test_seeded_root_binding_rejects_other_lineage_without_writes(tmp_path, change):
    repository = registered_root(tmp_path)
    repository.upsert_run({**repository.get_run("run"), **change})
    before, files = repository.get_run("run"), _files(tmp_path / "run")
    with pytest.raises(ValueError):
        cancellation.request_tpe_cancellation(repository, tmp_path, "run", reason="stop")
    assert repository.get_run("run") == before and _files(tmp_path / "run") == files


@pytest.mark.parametrize("fault", ["run", "contract", "timestamp", "reason"])
def test_durable_reader_rejects_tampered_request_without_setting_token(tmp_path, fault):
    repository = registered_root(tmp_path)
    token = cancellation.DurableTPECancellation(repository, tmp_path, "run")
    cancellation.request_tpe_cancellation(repository, tmp_path, "run", reason="first")
    path = tmp_path / "run/cancel-request.json"
    value = json.loads(path.read_text())
    if fault == "run":
        value["binding"]["run"]["job_id"] = "other"
    elif fault == "contract":
        value["binding"]["run"]["internal_execution_contract"] = "cnn-tpe-order-v1"
    elif fault == "timestamp":
        value["requested_at"] = "2026-10-15T12:00:00"
    else:
        value["reason"] = "x" * 1025
    path.write_text(json.dumps(value), encoding="utf-8")
    before, files = repository.get_run("run"), _files(tmp_path / "run")
    with pytest.raises(ValueError):
        token.raise_if_requested("observe")
    assert not token.token.is_requested
    assert repository.get_run("run") == before and _files(tmp_path / "run") == files
