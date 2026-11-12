"""Owned export cancellation closes without changing training or retry authority."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_failure as evidence
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_failure_completion import (
    close_delivery_cancellation,
    close_delivery_failure,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_failure import fixture
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("fault", [None, "phase", "missing_bill", "bill_phase", "unsettled", "publication", "preparation", "metadata", "replica"])
def test_canceled_recovery_history_requires_explicit_bound_stage(tmp_path, monkeypatch, fault):
    from dsnnml.service.tpe_delivery_preparation_supervision import _frozen_closed_status

    repo, root, field, _ = fixture(tmp_path, monkeypatch, phase="canceled", recovery=True)
    run = {**repo.get_run(root.name), "status": "canceled", "finished_at": "2026-10-14T00:00:00+08:00",
           "error": "owned stop", "tpe_delivery_recovery": {"phase": "canceled"}}
    if fault == "phase":
        run["tpe_delivery_recovery"]["phase"] = "exported"
    elif fault == "missing_bill":
        del run[field]
    elif fault == "bill_phase":
        run[field]["phase"] = "failed"
    elif fault == "unsettled":
        run[field]["settlement_performed"] = False
    elif fault == "publication":
        run["tpe_publication"] = {}
    elif fault == "preparation":
        run["tpe_preparation_settlement"] = {}
    elif fault == "metadata":
        run["finished_at"] = None
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    (root / "status.json").write_text(json.dumps({} if fault == "replica" else run))
    before, files = repo.get_run_with_order(root.name), _files(root)
    if fault:
        with pytest.raises(ValueError):
            _frozen_closed_status(repo, root, before)
    else:
        assert _frozen_closed_status(repo, root, before) == (root / "status.json").read_bytes()
    assert repo.get_run_with_order(root.name) == before and _files(root) == files


@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
@pytest.mark.parametrize("recovery", [False, True])
def test_cancel_close_replays_owned_intent(tmp_path, monkeypatch, point, recovery):
    repo, root, _, _ = fixture(tmp_path, monkeypatch, phase="canceled", recovery=recovery)

    class Stop:
        def raise_if_requested(self, phase):
            if phase == point:
                raise CancellationRequested("close interrupted", phase)

    if point:
        with pytest.raises(CancellationRequested):
            close_delivery_cancellation(repo, tmp_path, root.name, reason="stop", cancellation_token=Stop())
        assert repo.get_run(root.name)["status"] == ("running" if point.endswith("before_commit") else "canceled")
    final, reused = close_delivery_cancellation(repo, tmp_path, root.name, reason="stop")
    assert final["status"] == "canceled" and reused == bool(point)
    files = _files(root)
    assert evidence.inspect_closed_delivery_cancellation(repo, tmp_path, root.name)["phase"] == "canceled"
    assert close_delivery_cancellation(repo, tmp_path, root.name, reason="stop") == (final, True)
    assert _files(root) == files


@pytest.mark.parametrize("stage,phase,recovery", [
    ("export", "failed", False), ("export", "interrupted", False), ("export", "exported", False),
    ("export", "failed", True), ("publication", "failed", False), ("preparation", "failed", True),
])
def test_cancel_rejects_unproven_or_other_stages(tmp_path, monkeypatch, stage, phase, recovery):
    repo, root, _, _ = fixture(tmp_path, monkeypatch, stage, phase, recovery)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_delivery_cancellation(repo, tmp_path, root.name, reason="stop")
    assert repo.get_run(root.name) == before and _files(root) == files


def _cancel_export(context):
    import torch

    from dsnnml.service.tpe_root_dispatch import _export_worker

    def cancel(*args, **kwargs):
        raise CancellationRequested("owned export stop", "onnx_export")

    torch.onnx.export = cancel
    return _export_worker(context)


def _cancel_retry_export(context):
    import torch

    from dsnnml.service.tpe_training_dispatch import _export_worker

    def cancel(*args, **kwargs):
        raise CancellationRequested("owned export stop", "onnx_export")

    torch.onnx.export = cancel
    return _export_worker(context)


def _publication_cancel_token(context):
    class Stop:
        def raise_if_requested(self, point):
            if point == "tpe_publication_copy":
                raise CancellationRequested("owned publication stop", point)
    context.cancellation_token = Stop()


def _cancel_root_publication(context):
    from dsnnml.service.tpe_root_dispatch import _publication_worker

    _publication_cancel_token(context)
    return _publication_worker(context)


def _cancel_retry_publication(context):
    from dsnnml.service.tpe_training_dispatch import _publication_worker

    _publication_cancel_token(context)
    return _publication_worker(context)


def _cancel_recovery_publication(context):
    from dsnnml.service.tpe_delivery_dispatch import _publication_worker

    _publication_cancel_token(context)
    return _publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("retry", [False, True, "recovery"])
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_real_cpu_export_cancel_closes_and_reloads(tmp_path, monkeypatch, retry, stage):
    if retry == "recovery":
        from dsnnml.service import tpe_delivery_dispatch as dispatch
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry
        from tests.service.test_tpe_delivery_reservation import _recovery_export_worker_canceled

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
        source, source_files = repo.get_run_with_order("run"), _files(source_root)
        execute = dispatch.execute_delivery_retry
    elif retry:
        from dsnnml.service import tpe_training_dispatch as dispatch
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
        source, source_files = repo.get_run_with_order("run"), _files(source_root)
        execute = dispatch.execute_training_retry_delivery
    else:
        from dsnnml.service import tpe_root_dispatch as dispatch
        from tests.service.test_tpe_root_dispatch import _setup

        repo, root = _setup(tmp_path)
        execute = dispatch.execute_root_delivery
    if stage == "publication":
        monkeypatch.setattr(dispatch, "_publication_worker", _cancel_recovery_publication if retry == "recovery"
                            else _cancel_retry_publication if retry else _cancel_root_publication)
    else:
        monkeypatch.setattr(dispatch, "_export_worker", _recovery_export_worker_canceled if retry == "recovery"
                            else _cancel_retry_export if retry else _cancel_export)
    with pytest.raises(CancellationRequested) as raised:
        execute(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = evidence.inspect_delivery_cancellation(reader, tmp_path, root.name)
    assert proof["phase"] == "canceled" and proof["stage"] == stage and not proof["recovery_authorized"]
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_delivery_failure(repo, tmp_path, root.name, error="not failed")
    assert repo.get_run(root.name) == before and _files(root) == files
    final, reused = close_delivery_cancellation(repo, tmp_path, root.name, reason="owned export stop")
    assert final["status"] == "canceled" and not reused
    closed = evidence.inspect_closed_delivery_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert close_delivery_cancellation(repo, tmp_path, root.name, reason="owned export stop") == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    assert repo.get_run(root.name) == final and _files(root) == files
    if stage == "publication":
        assert final["tpe_publication"]["phase"] == "canceled"
        assert not (root / "tpe-publication.json").exists() and not (root / "card.json").exists()
    else:
        assert "tpe_publication" not in final and not list(root.rglob("*.onnx"))
    if retry:
        assert repo.get_run_with_order("run") == source and _files(source_root) == source_files
