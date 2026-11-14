"""Real minimal CPU root orchestration; no HTTP admission is implied."""

import json
import os
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
from dsnnml.service.tpe_order_contract import CONTRACT
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_supervision import prepared


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_publication_owner_failure_never_reuses_export_stop(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path)
    calls = []

    def execute(request, worker, owner, seconds, token):
        calls.append(worker)
        owner.recorded = True

    def fail_owner(*args):
        raise ValueError("owned publication setup failure")

    monkeypatch.setattr(dispatch, "_execute", execute)
    monkeypatch.setattr(dispatch, "reserve_tpe_delivery", lambda *a, **k: {"remaining_seconds": 100.})
    monkeypatch.setattr(dispatch, "TPEExportStopRecorder", lambda *a: SimpleNamespace(recorded=False))
    monkeypatch.setattr(dispatch, "settle_export_supervision", lambda *a: ({"remaining_seconds": 90.}, False))
    monkeypatch.setattr(dispatch, "TPEPublicationStopRecorder", fail_owner)
    monkeypatch.setattr(dispatch, "_settle_failure", lambda *a: pytest.fail("previous owner's stop reused"))
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="publication setup failure") as raised:
        dispatch.execute_root_delivery(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    assert calls == [dispatch._search_worker, dispatch._export_worker]
    assert repo.get_run(root.name) == before and _files(root) == files


def _setup(tmp_path, *, timeout_seconds=120, max_reserved_epochs=256):
    order, _, root = prepared(tmp_path, timeout_seconds=timeout_seconds, max_reserved_epochs=max_reserved_epochs)
    repo = ProductionOrderRepository(tmp_path)
    run = {"job_id": "run", "order_id": order["order_id"], "status": "pending", "device": "cpu",
           "root_job_id": "run", "source_job_id": "", "attempt": 1,
           "delivery_options": {}, "internal_execution_contract": CONTRACT}
    repo.reserve(order=order, job_id="run", request_fingerprint="root-dispatch-test",
                 idempotency_key=None, initial_run=run)
    repo.upsert_run({**run, "status": "running"})
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(repo.get_run("run")))
    return repo, root


def _fail_export(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("owned root export failure")
    torch.onnx.export = fail
    return dispatch._export_worker(context)


def _fail_publication(context):
    # Use a deterministic target collision; the publication implementation owns
    # its error terminal and supervision, rather than faking a returned failure.
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"preexisting owned test artifact")
    return dispatch._publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", [None, "export", "publication"])
def test_real_root_orchestration_settles_stages_without_closing_run(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)
    if fault:
        monkeypatch.setattr(dispatch, "_export_worker" if fault == "export" else "_publication_worker",
                            _fail_export if fault == "export" else _fail_publication)
        from dsnnml.service.node_runner import NodeExecutionError

        with pytest.raises(NodeExecutionError) as raised:
            dispatch.execute_root_delivery(repo, tmp_path, "run")
        assert not hasattr(raised.value, "tpe_settlement_error")
        run = repo.get_run("run")
        bill = run["tpe_export_settlement" if fault == "export" else "tpe_publication_settlement"]
        assert bill["settlement_performed"] and bill["phase"] == "failed"
        assert bill["charged_seconds"] > 0 and bill["reserved_epochs"] == 2
        assert not (root / "tpe-completion").exists()
        if fault == "export":
            assert "tpe_publication" not in run
    else:
        output = dispatch.execute_root_delivery(repo, tmp_path, "run")
        assert output.outputs["summary"]["hpo"]["selected_trial"] == 1
        run = repo.get_run("run")
        assert run["tpe_publication_settlement"]["settlement_performed"]
        assert not run["tpe_publication_settlement"]["run_success_authorized"]
    assert run["status"] == "running"
    snapshot = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_root_delivery(repo, tmp_path, "run")
    assert _files(root) == snapshot
    if not fault:
        final, reused = complete_tpe_run(repo, tmp_path, "run")
        assert not reused and final["status"] == "succeeded"
        assert load_completed_tpe_run(ReadOnlyRunRepository(repo.db_path), tmp_path, "run")["run"] == final


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", ["cancel", "order", "status", "source", "attempt"])
def test_root_rejection_does_not_dispatch_or_write(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)
    token = CancellationToken()
    if fault == "cancel":
        token.request("stop before launch")
    elif fault == "order":
        (root / "order.json").write_text("{}")
    else:
        run = repo.get_run("run")
        run[{"status": "status", "source": "source_job_id", "attempt": "attempt"}[fault]] = {
            "status": "failed", "source": "other", "attempt": 2}[fault]
        repo.upsert_run(run)
    monkeypatch.setattr(dispatch, "_execute", lambda *a, **k: pytest.fail("invalid root dispatched"))
    snapshot = _files(root)
    before = repo.get_run("run")
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        dispatch.execute_root_delivery(repo, tmp_path, "run", cancellation_token=token)
    assert repo.get_run("run") == before and _files(root) == snapshot


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_cancel_after_real_export_keeps_bill_and_never_publishes(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path)
    token = CancellationToken()
    original = dispatch.settle_export_supervision

    def cancel_after_settlement(*args, **kwargs):
        result = original(*args, **kwargs)
        token.request("stop before publication")
        return result

    monkeypatch.setattr(dispatch, "settle_export_supervision", cancel_after_settlement)
    with pytest.raises(CancellationRequested):
        dispatch.execute_root_delivery(repo, tmp_path, "run", cancellation_token=token)
    run = repo.get_run("run")
    assert run["status"] == "running" and "tpe_publication" not in run
    assert run["tpe_export_settlement"]["phase"] == "exported"
    assert run["tpe_export_settlement"]["settlement_performed"]
    assert run["tpe_export_settlement"]["charged_seconds"] > 0
    assert not (root / "tpe-publication-supervision-start.json").exists()
    assert not (root / "tpe-completion").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage,expected", [("export", "interrupted"), ("publication", "commit_uncertain")])
def test_owned_hard_exit_is_classified_without_promoting_receipts(tmp_path, monkeypatch, stage, expected):
    from dsnnml.service.node_runner import NodeExecutionError
    from tests.service.test_tpe_delivery_reservation import (
        _export_worker_crashed,
        _publication_worker_commit_crashed,
    )

    repo, root = _setup(tmp_path)
    monkeypatch.setattr(dispatch, "_export_worker" if stage == "export" else "_publication_worker",
                        _export_worker_crashed if stage == "export" else _publication_worker_commit_crashed)
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_root_delivery(repo, tmp_path, "run")
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run("run")
    bill = run["tpe_export_settlement" if stage == "export" else "tpe_publication_settlement"]
    assert bill["phase"] == expected and bill["settlement_performed"]
    assert bill["charged_seconds"] > 0 and bill["reserved_epochs"] == 2
    assert run["status"] == "running" and "tpe_completion" not in run
    assert not (root / "tpe-completion").exists()
