"""Real owned root publication success, handled failure and preclaim hard exit."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_publication_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_supervision import execute_owned_root_export
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_inspection import load_published_seeded_root_delivery
from dsnnml.service.tpe_seed_root_publication_settlement import (
    ROOT_PUBLICATION_SETTLEMENT_FIELD,
    settle_root_publication,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


def _no_train(context):
    import torch

    from dsnnml.service.tpe_seed_root_publication_supervision import _root_publication_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("publication must not train or export")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    return _root_publication_worker(context)


def _failed(context):
    from dsnnml.service import tpe_seed_root_publication as publication

    def fail(*args, **kwargs):
        raise RuntimeError("injected root publication failure")
    publication._stage_publish = fail
    return _no_train(context)


def _crash(context):
    os._exit(85)


def _claimed(context):
    from dsnnml.service import tpe_seed_root_publication as publication

    def exit_after_claim(*args, **kwargs):
        os._exit(85)
    publication.settle_root_export = exit_after_claim
    return _no_train(context)


def _partial(context):
    link = os.link

    def exit_after_model(source, target, *args, **kwargs):
        result = link(source, target, *args, **kwargs)
        if str(target).replace("\\", "/").endswith("/onnx/blackbox_step.onnx"):
            os._exit(85)
        return result
    os.link = exit_after_model
    return _no_train(context)


def _uncommitted(context):
    from dsnnml.service import tpe_seed_root_publication as publication

    publish = publication._publish

    def exit_after_receipt(path, value):
        publish(path, value)
        if path.name == "seeded-tpe-root-publication.json":
            os._exit(85)
    publication._publish = exit_after_receipt
    return _no_train(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned publication")
@pytest.mark.parametrize("mode", ["success", "failure", "crash", "claimed", "partial", "uncommitted"])
def test_root_publication_actual_stop_and_no_restart(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    execute_owned_root_export(repository, tmp_path, "run")
    root = tmp_path / "run"
    sources = _files(root / "tpe"), _files(root / "seeded-tpe-delivery")
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_publication_worker",
                        {"success": _no_train, "failure": _failed, "crash": _crash,
                         "claimed": _claimed, "partial": _partial, "uncommitted": _uncommitted}[mode])
    if mode == "success":
        result = supervision.execute_owned_root_publication(repository, tmp_path, "run")
        stopped = result["stopped"]
        assert result["settlement_performed"] and not result["run_success_authorized"]
        assert stopped["exitcode"] == 0
        loaded = load_published_seeded_root_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run")
        assert result["result"].artifacts == loaded.artifacts
        assert repository.get_run("run")[ROOT_PUBLICATION_FIELD]["phase"] == "published"
    else:
        with pytest.raises(NodeExecutionError) as failure:
            supervision.execute_owned_root_publication(repository, tmp_path, "run")
        stopped = failure.value.seeded_root_publication_stopped
        assert stopped["exitcode"] == (0 if mode == "failure" else 85)
        if mode == "crash":
            assert ROOT_PUBLICATION_FIELD not in repository.get_run("run")
        elif mode == "failure":
            assert repository.get_run("run")[ROOT_PUBLICATION_FIELD]["phase"] == "failed"
        else:
            assert repository.get_run("run")[ROOT_PUBLICATION_FIELD]["phase"] == "publishing"
        assert (root / "seeded-tpe-root-publication.json").exists() == (mode == "uncommitted")
        assert (root / "onnx/blackbox_step.onnx").exists() == (mode in {"partial", "uncommitted"})
        assert failure.value.seeded_root_publication_settlement == repository.get_run("run")[ROOT_PUBLICATION_SETTLEMENT_FIELD]
    assert stopped["tree_exit_status"] == "observed_empty_owned_job" and not stopped["timed_out"]
    assert stopped["elapsed_seconds_upper_bound"] >= stopped["process_elapsed_seconds_upper_bound"] > 0
    assert not stopped["run_success_authorized"]
    assert (_files(root / "tpe"), _files(root / "seeded-tpe-delivery")) == sources
    files, record = _files(root), repository.get_run("run")
    assert record["status"] == "running"
    with pytest.raises((ValueError, NodeExecutionError)):
        supervision.execute_owned_root_publication(repository, tmp_path, "run")
    assert _files(root) == files and repository.get_run("run") == record
    automatic = record[ROOT_PUBLICATION_SETTLEMENT_FIELD]
    # Private fixture removal retains explicit missing-ledger and rollback tests.
    record = {k: v for k, v in record.items() if k != ROOT_PUBLICATION_SETTLEMENT_FIELD}
    with repository._connect() as connection:
        repository._upsert_run(connection, record)
    reader = ReadOnlyRunRepository(repository.db_path)
    with pytest.raises(ValueError, match="committed settlement"):
        settle_root_publication(reader, tmp_path, "run", read_only=True)
    token = CancellationToken()
    upsert = repository._upsert_run

    def cancel_commit(connection, value):
        upsert(connection, value)
        if ROOT_PUBLICATION_SETTLEMENT_FIELD in value:
            token.request("cancel publication settlement commit")
    monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    with pytest.raises(CancellationRequested):
        settle_root_publication(repository, tmp_path, "run", cancellation_token=token)
    assert repository.get_run("run") == record
    monkeypatch.setattr(repository, "_upsert_run", upsert)
    report = settle_root_publication(repository, tmp_path, "run")
    assert report == automatic
    assert report["phase"] == {"success": "published", "failure": "failed", "crash": "preclaim_stopped",
                               "claimed": "publication_interrupted", "partial": "publication_interrupted",
                               "uncommitted": "commit_uncertain"}[mode]
    assert report["publication_seconds_upper_bound"] == stopped["elapsed_seconds_upper_bound"]
    assert report["reserved_epochs"] == 8 and not report["run_success_authorized"]
    assert settle_root_publication(repository, tmp_path, "run") == report
    assert settle_root_publication(reader, tmp_path, "run", read_only=True) == report
    assert repository.get_run("run") == {**record, ROOT_PUBLICATION_SETTLEMENT_FIELD: report}
    assert _files(root) == files
    if mode == "success":
        assert load_published_seeded_root_delivery(reader, tmp_path, "run").artifacts == result["result"].artifacts
    if mode in {"crash", "claimed", "partial"}:
        assert report["terminal_sha256"] is None and report["publication_seconds_observed"] is None
        assert not report["artifacts"] and report["receipt_sha256"] is None
    if mode in {"claimed", "partial"}:
        assert report["claim_sha256"] and report["artifacts_may_exist"]
        with pytest.raises(ValueError, match="committed published"):
            load_published_seeded_root_delivery(reader, tmp_path, "run")
    if mode == "uncommitted":
        assert report["claim_sha256"] and report["terminal_sha256"] and report["receipt_sha256"]
        assert report["terminal_phase"] == "published" and len(report["artifacts"]) == 5
        with pytest.raises(ValueError, match="committed published"):
            load_published_seeded_root_delivery(reader, tmp_path, "run")
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"changed uncommitted model")
        changed, state = _files(root), repository.get_run("run")
        with pytest.raises(ValueError, match="published artifact"):
            settle_root_publication(reader, tmp_path, "run", read_only=True)
        assert _files(root) == changed and repository.get_run("run") == state
