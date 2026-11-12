"""Actual supervised delivery retries; no training is permitted in retry workers."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_dispatch as dispatch
from dsnnml.service import tpe_root_dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _fail_publication, _setup


def _without_training(function, context, export=False):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError("delivery retry must not update weights or export in a preparation stage")
    torch.optim.Adam.step = forbidden
    torch.optim.SGD.step = forbidden
    if not export:
        torch.onnx.export = forbidden
    return function(context)


def _verify(context):
    return _without_training(dispatch._verification_worker, context)


def _prepare(context):
    return _without_training(dispatch._preparation_worker, context)


def _export(context):
    return _without_training(dispatch._export_worker, context, export=True)


def _publish(context):
    return _without_training(dispatch._publication_worker, context)


def _source_and_retry(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path, timeout_seconds=300)
    with monkeypatch.context() as patch:
        patch.setattr(tpe_root_dispatch, "_publication_worker", _fail_publication)
        with pytest.raises(NodeExecutionError) as caught:
            tpe_root_dispatch.execute_root_delivery(repo, tmp_path, "run")
        assert not hasattr(caught.value, "tpe_settlement_error")
    # The test owns outer lifecycle closure; the dispatcher never invents it.
    run = {**repo.get_run("run"), "status": "failed", "finished_at": "2026-10-12T12:00:00+08:00",
           "error": "owned publication failure"}
    repo.upsert_run(run)
    (root / "status.json").write_text(json.dumps(run))
    source = repo.get_run_with_order("run")
    proposal = {key: value for key, value in child(source, "supervised-delivery").items() if not key.startswith("tpe_")}
    proposal.update(finished_at=None, error=None)
    repo.reserve_retry(source=source, initial_run=proposal)
    repo.upsert_run({**proposal, "status": "running"})
    target = tmp_path / proposal["job_id"]
    target.mkdir()
    (target / "order.json").write_text(json.dumps(source["order"]))
    (target / "status.json").write_text(json.dumps(repo.get_run(target.name)))
    return repo, root, target


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("cancel_after_verification", [False, True])
def test_real_supervised_delivery_retry_preserves_source_and_budget(tmp_path, monkeypatch, cancel_after_verification):
    repo, source, root = _source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source)
    source_run = repo.get_run(source.name)
    token = CancellationToken()
    for name, worker in (("verification", _verify), ("preparation", _prepare), ("export", _export), ("publication", _publish)):
        monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
    if cancel_after_verification:
        original = dispatch.seal_delivery_preparation_success

        def seal_then_cancel(*args, **kwargs):
            result = original(*args, **kwargs)
            token.request("stop before checkpoint import")
            return result

        monkeypatch.setattr(dispatch, "seal_delivery_preparation_success", seal_then_cancel)
        with pytest.raises(CancellationRequested):
            dispatch.execute_delivery_retry(repo, tmp_path, root.name, cancellation_token=token)
        run = repo.get_run(root.name)
        assert set(run["tpe_preparation_success"]) == {"verification"}
        assert not (root / "tpe-delivery-preparation-start.json").exists()
        assert not (root / "tpe-delivery-recovery").exists()
    else:
        result = dispatch.execute_delivery_retry(repo, tmp_path, root.name)
        assert result.outputs["summary"]["hpo"]["selected_trial"] == 1
        run = repo.get_run(root.name)
        assert set(run["tpe_preparation_success"]) == {"verification", "preparation"}
        bill = run["tpe_publication_settlement"]
        assert bill["charged_seconds"] > source_run["tpe_publication_settlement"]["charged_seconds"]
        assert bill["reserved_epochs"] == 2 and bill["settlement_performed"]
    assert run["status"] == "running" and repo.get_run(source.name) == source_run
    assert _files(source) == source_files

    snapshot = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_delivery_retry(repo, tmp_path, root.name)
    assert _files(root) == snapshot
    if not cancel_after_verification:
        final, replayed = complete_tpe_run(repo, tmp_path, root.name)
        assert not replayed and final["status"] == "succeeded"
        assert load_completed_tpe_run(ReadOnlyRunRepository(repo.db_path), tmp_path, root.name)["run"] == final
        assert _files(source) == source_files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage,expected", [("verification", "failed"), ("preparation", "interrupted")])
def test_failed_preparation_dispatch_retains_its_real_stop_bill(tmp_path, monkeypatch, stage, expected):
    from tests.service.test_tpe_delivery_reservation import (
        _preparation_crash_worker,
        _verification_failed_worker,
    )

    repo, source, root = _source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source)
    monkeypatch.setattr(dispatch, "_" + stage + "_worker",
                        _verification_failed_worker if stage == "verification" else _preparation_crash_worker)
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_delivery_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    bill = run["tpe_preparation_settlement"]
    assert bill["stage"] == stage and bill["phase"] == expected and bill["settlement_performed"]
    assert bill["charged_seconds"] > 0 and bill["reserved_epochs"] == 2
    assert run["status"] == "running" and "tpe_publication" not in run
    assert "tpe_recovery_export_settlement" not in run and "tpe_completion" not in run
    assert _files(source) == source_files
    _assert_failed_close(repo, root)
    assert _files(source) == source_files


def _assert_failed_close(repo, root):
    from dsnnml.service.tpe_delivery_failure import (
        inspect_closed_delivery_failure,
        inspect_delivery_failure,
    )
    from dsnnml.service.tpe_failure_completion import close_delivery_failure

    reader = ReadOnlyRunRepository(repo.db_path)
    evidence = inspect_delivery_failure(reader, root.parent, root.name)
    final, reused = close_delivery_failure(repo, root.parent, root.name, error="owned recovery failure")
    assert not reused and final["status"] == "failed"
    files = _files(root)
    assert inspect_closed_delivery_failure(reader, root.parent, root.name)["bill_sha256"] == evidence["bill_sha256"]
    assert close_delivery_failure(repo, root.parent, root.name, error="owned recovery failure") == (final, True)
    assert _files(root) == files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_failed_recovery_export_can_close_and_reload(tmp_path, monkeypatch):
    from tests.service.test_tpe_delivery_reservation import _recovery_export_worker_failed

    repo, source, root = _source_and_retry(tmp_path, monkeypatch)
    original, source_files = repo.get_run(source.name), _files(source)
    monkeypatch.setattr(dispatch, "_export_worker", _recovery_export_worker_failed)
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_delivery_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    _assert_failed_close(repo, root)
    assert repo.get_run(source.name) == original and _files(source) == source_files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", ["cancel", "order", "status", "source", "consumed"])
def test_invalid_delivery_retry_never_dispatches(tmp_path, monkeypatch, fault):
    from tests.service.test_tpe_delivery_preparation_supervision import setup

    repo, _, _, root = setup(tmp_path, "verification")
    record = repo.get_run_with_order(root.name)
    (root / "order.json").write_text(json.dumps(record["order"]))
    token = CancellationToken()
    if fault == "cancel":
        token.request("stop before verification")
    elif fault == "order":
        (root / "order.json").write_text("{}")
    elif fault == "consumed":
        (root / "tpe-delivery-verification-baseline.json").write_text("{}")
    else:
        run = record["run"]
        run["status" if fault == "status" else "source_job_id"] = "failed" if fault == "status" else "missing"
        repo.upsert_run(run)
    monkeypatch.setattr(dispatch, "_execute", lambda *a, **k: pytest.fail("invalid retry dispatched"))
    before, snapshot = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        dispatch.execute_delivery_retry(repo, tmp_path, root.name, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == snapshot


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_verification_deadline_uses_owner_pinned_source_not_earlier_snapshot(tmp_path, monkeypatch):
    from tests.service.test_tpe_delivery_preparation_supervision import setup

    repo, _, _, root = setup(tmp_path, "verification")
    (root / "order.json").write_text(json.dumps(repo.get_run_with_order(root.name)["order"]))
    original = dispatch._retry

    def changed_source(*args):
        result = original(*args)
        source = repo.get_run("run")
        source["tpe_export_settlement"].update(charged_seconds=80., remaining_seconds=40.)
        with repo._connect() as connection:
            repo._upsert_run(connection, source)
        return result

    def observe(request, worker, owner, seconds, token):
        assert owner.baseline["authorities"][-2]["run"]["tpe_export_settlement"]["remaining_seconds"] == 40.
        assert seconds == 40.
        raise RuntimeError("deadline checked without dispatch")

    monkeypatch.setattr(dispatch, "_retry", changed_source)
    monkeypatch.setattr(dispatch, "_execute", observe)
    with pytest.raises(RuntimeError, match="deadline checked"):
        dispatch.execute_delivery_retry(repo, tmp_path, root.name)
