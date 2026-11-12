"""Real owned publication process success, partial failure and hard exit."""

import copy
import os
from pathlib import Path

import pytest

from dsnnml._paths import plain_path
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_publication_inspection import load_published_seeded_delivery
from dsnnml.service.tpe_seed_publication_settlement import settle_seeded_publication
from dsnnml.service.tpe_seed_publication_supervision import inspect_seeded_publication_stopped
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import (
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker
from tests.service.test_tpe_supervision import _crashed


def _no_training_publication_worker(context):
    import torch

    from dsnnml.service.tpe_seed_publication_dispatch import _seeded_publication_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("publication trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    return _seeded_publication_worker(context)


def _partial_publication_worker(context):
    link = os.link
    def fail(source, target, *args, **kwargs):
        if plain_path(target) == context.runtime.local_workspace() / "cnn/cnn_field.pt":
            raise OSError("owned partial publication failure")
        return link(source, target, *args, **kwargs)
    os.link = fail
    return _no_training_publication_worker(context)


def _interrupted_publication_worker(context):
    link = os.link
    def stop(source, target, *args, **kwargs):
        result = link(source, target, *args, **kwargs)
        if plain_path(target) == context.runtime.local_workspace() / "onnx/blackbox_step.onnx":
            os._exit(85)
        return result
    os.link = stop
    return _no_training_publication_worker(context)


def _uncommitted_publication_worker(context):
    from dsnnml.service import tpe_seed_publication as publication

    publish = publication._publish
    def stop(path, value):
        result = publish(path, value)
        if Path(path).name == "seeded-tpe-publication.json":
            os._exit(85)
        return result
    publication._publish = stop
    return _no_training_publication_worker(context)


def _canceled_publication_worker(context):
    link = os.link
    def cancel(source, target, *args, **kwargs):
        if plain_path(target) == context.runtime.local_workspace() / "cnn/cnn_field.pt":
            raise CancellationRequested("test partial publication cancellation")
        return link(source, target, *args, **kwargs)
    os.link = cancel
    return _no_training_publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned publication")
@pytest.mark.parametrize("mode", ["success", "partial", "crashed", "interrupted", "uncommitted", "canceled"])
def test_owned_publication_stop_is_not_run_success(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserve_seeded_delivery(repository, tmp_path, "child")
    execute_owned_seeded_export(repository, tmp_path, "child")
    record = repository.get_run_with_order("child")
    bill = record["run"][EXPORT_SETTLEMENT_FIELD]
    root = tmp_path / "child"
    protected = [root / "tpe", root / "seeded-tpe-delivery", tmp_path / "run"]
    before = [_files(path) for path in protected]
    context = prepare_seeded_tpe_order(record["order"], root, "child")["context"]
    request = NodeExecutionRequest(f"child:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker",
        {"success": _no_training_publication_worker, "partial": _partial_publication_worker, "crashed": _crashed,
         "interrupted": _interrupted_publication_worker, "uncommitted": _uncommitted_publication_worker,
         "canceled": _canceled_publication_worker}[mode])
    if mode == "success":
        result = execute_owned_seeded_publication(repository, tmp_path, "child")
        assert result["settlement_performed"] and not result["run_success_authorized"]
        settlement = result["settlement"]
        assert settle_seeded_publication(repository, request, record["order"], bill) == settlement
        assert settlement["charged_seconds"] == bill["charged_seconds"] + settlement["publication_seconds_upper_bound"]
        assert settlement["remaining_seconds"] == bill["remaining_seconds"] - settlement["publication_seconds_upper_bound"]
        assert settlement["reserved_epochs"] == bill["reserved_epochs"] == 9
        loaded = load_published_seeded_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, "child")
        assert loaded.artifacts == result["result"].artifacts
    else:
        with pytest.raises((NodeExecutionError, CancellationRequested),
                           match="owned partial publication failure" if mode == "partial" else None) as failure:
            execute_owned_seeded_publication(repository, tmp_path, "child")
        phase = {"partial": "failed", "crashed": "preclaim_stopped", "interrupted": "interrupted",
                 "uncommitted": "commit_uncertain", "canceled": "canceled"}[mode]
        settlement = failure.value.seeded_publication_settlement
        assert settlement["phase"] == phase and not settlement["run_success_authorized"]
        assert settle_seeded_publication(repository, request, record["order"], bill,
                                         mode="uncommitted" if mode == "uncommitted" else phase) == settlement
        assert settlement["charged_seconds"] == bill["charged_seconds"] + settlement["publication_seconds_upper_bound"]
        assert settlement["reserved_epochs"] == 9
        if mode != "uncommitted":
            assert settlement["artifacts"] == {} and settlement["publication_sha256"] is None
        if mode in {"crashed", "interrupted"}:
            assert settlement["publication_seconds_observed"] is None
        with pytest.raises(ValueError):
            load_published_seeded_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, "child")
    stopped = inspect_seeded_publication_stopped(request, record["order"], bill)
    assert stopped["exitcode"] == (85 if mode in {"crashed", "interrupted", "uncommitted"} else 0)
    assert not stopped["timed_out"] and not stopped["run_success_authorized"]
    current = repository.get_run("child")
    assert current[PUBLICATION_SETTLEMENT_FIELD] == settlement
    assert current["status"] == "running"
    if mode == "crashed":
        assert PUBLICATION_FIELD not in current and not (root / "card.json").exists()
    else:
        state = current[PUBLICATION_FIELD]
        assert state["phase"] == {"success": "published", "partial": "failed", "canceled": "canceled",
                                  "interrupted": "publishing", "uncommitted": "publishing"}[mode]
        if mode not in {"interrupted", "uncommitted"}:
            assert stopped["elapsed_seconds_upper_bound"] >= state["publication_elapsed_seconds"]
        if mode in {"partial", "canceled"}:
            assert state["artifacts_may_exist"] and (root / "onnx/blackbox_step.onnx").is_file()
        if mode in {"interrupted", "uncommitted"}:
            assert (root / "onnx/blackbox_step.onnx").is_file()
            assert (root / "seeded-tpe-publication.json").exists() == (mode == "uncommitted")
    with pytest.raises((ValueError, NodeExecutionError)):
        execute_owned_seeded_publication(repository, tmp_path, "child")
    changed = copy.deepcopy(bill)
    changed["remaining_seconds"] += 1
    with pytest.raises(ValueError):
        inspect_seeded_publication_stopped(request, record["order"], changed)
    assert [_files(path) for path in protected] == before
    if mode == "success":
        # Privileged fixture reset only: cancellation after SQL must roll back.
        without_report = {k: v for k, v in repository.get_run("child").items() if k != PUBLICATION_SETTLEMENT_FIELD}
        with repository._connect() as connection:
            repository._upsert_run(connection, without_report)
        original_upsert = repository._upsert_run
        canceled = CancellationToken()
        def cancel_before_commit(connection, value):
            original_upsert(connection, value)
            if PUBLICATION_SETTLEMENT_FIELD in value:
                canceled.request("rollback publication settlement")
        with monkeypatch.context() as transaction_patch:
            transaction_patch.setattr(repository, "_upsert_run", cancel_before_commit)
            with pytest.raises(CancellationRequested, match="rollback publication settlement"):
                settle_seeded_publication(repository, request, record["order"], bill, cancellation_token=canceled)
        assert repository.get_run("child") == without_report
        assert settle_seeded_publication(repository, request, record["order"], bill) == settlement
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"changed")
        with pytest.raises(ValueError):
            settle_seeded_publication(repository, request, record["order"], bill)
        assert repository.get_run("child")[PUBLICATION_SETTLEMENT_FIELD] == settlement
    else:
        with pytest.raises(ValueError):
            settle_seeded_publication(repository, request, record["order"], bill)
        if mode == "uncommitted":
            with pytest.raises(ValueError):
                settle_seeded_publication(repository, request, record["order"], bill, mode="interrupted")
            model = root / "onnx/blackbox_step.onnx"
            model.write_bytes(model.read_bytes() + b"changed")
            with pytest.raises(ValueError):
                settle_seeded_publication(repository, request, record["order"], bill, mode="uncommitted")
            assert repository.get_run("child")[PUBLICATION_SETTLEMENT_FIELD] == settlement
