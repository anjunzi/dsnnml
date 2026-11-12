"""Real owned cancellation during and after publication file placement."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_tpe_run
from dsnnml.service.tpe_delivery_failure import (
    inspect_closed_delivery_cancellation,
    inspect_delivery_cancellation,
)
from dsnnml.service.tpe_failure_completion import close_delivery_cancellation
from dsnnml.service.tpe_publication import _targets, load_published_tpe_delivery
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup


def _cancel_at(context, point):
    from dsnnml.service.order_repository import ProductionOrderRepository

    root = context.runtime.local_workspace()
    run = ProductionOrderRepository(root.parent).get_run(root.name)
    if "tpe_delivery_recovery" in run:
        from dsnnml.service.tpe_delivery_dispatch import _publication_worker
    elif run.get("source_job_id"):
        from dsnnml.service.tpe_training_dispatch import _publication_worker
    else:
        from dsnnml.service.tpe_root_dispatch import _publication_worker
    targets = [*_targets(root).values(), root / "card.json"]

    class Stop:
        count = 0

        def raise_if_requested(self, current):
            if current != point:
                return
            self.count += 1
            if point == "cnn_publish":
                if self.count != 2:
                    return
                assert targets[0].is_file() and not targets[1].exists()
            else:
                assert all(path.is_file() for path in targets)
            assert not (root / "tpe-publication.json").exists()
            raise CancellationRequested("owned partial publication stop", current)

    context.cancellation_token = Stop()
    return _publication_worker(context)


def _during_files(context):
    return _cancel_at(context, "cnn_publish")


def _after_files(context):
    return _cancel_at(context, "cnn_after_publish")


def _before_receipt(context):
    return _cancel_at(context, "tpe_before_publication_receipt")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("point", ["during", "after", "receipt"])
@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
def test_partial_publication_cancel_never_becomes_success(tmp_path, monkeypatch, point, kind):
    if kind == "training":
        from dsnnml.service import tpe_training_dispatch as active
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
        execute = active.execute_training_retry_delivery
    elif kind == "recovery":
        from dsnnml.service import tpe_delivery_dispatch as active
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
        execute = active.execute_delivery_retry
    else:
        active = dispatch
        repo, root = _setup(tmp_path)
        execute = active.execute_root_delivery
    if kind != "root":
        source, ancestor_files = repo.get_run_with_order(source_root.name), _files(source_root)
    worker = {"during": _during_files, "after": _after_files, "receipt": _before_receipt}[point]
    monkeypatch.setattr(active, "_publication_worker", worker)
    with pytest.raises(CancellationRequested) as raised:
        execute(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    assert run["status"] == "running" and run["tpe_publication"]["phase"] == "canceled"
    assert run["tpe_publication"]["artifacts_may_exist"] is True
    assert run["tpe_publication_settlement"]["phase"] == "canceled"
    bill_field = "tpe_recovery_export_settlement" if kind == "recovery" else "tpe_export_settlement"
    assert run[bill_field]["phase"] == "exported"
    targets = [*_targets(root).values(), root / "card.json"]
    assert all(path.exists() == (point == "receipt") for path in targets)
    assert not (root / "tpe-publication.json").exists()
    export_root = root / ("tpe-delivery-recovery" if kind == "recovery" else "tpe-delivery")
    source_files = _files(export_root)
    files = _files(root)
    for load in (load_published_tpe_delivery, complete_tpe_run):
        with pytest.raises(ValueError):
            load(repo, tmp_path, root.name)
        assert repo.get_run(root.name) == run and _files(root) == files
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = inspect_delivery_cancellation(reader, tmp_path, root.name)
    final, reused = close_delivery_cancellation(repo, tmp_path, root.name, reason="owned partial publication stop")
    assert not reused and final["status"] == "canceled"
    closed = inspect_closed_delivery_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert close_delivery_cancellation(repo, tmp_path, root.name, reason="owned partial publication stop") == (final, True)
    assert _files(root) == files and _files(export_root) == source_files
    assert all(path.exists() == (point == "receipt") for path in targets)
    if kind != "root":
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == ancestor_files
