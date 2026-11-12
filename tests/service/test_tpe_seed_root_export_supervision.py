"""Actual owned root export success, export error and pre-claim hard exit."""

import os

import pytest

from dsnnml.service import tpe_seed_root_export_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD, reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_execution import registered_root


def _no_train_export(context):
    import torch

    from dsnnml.service.tpe_seed_root_export_supervision import _root_export_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("owned root export retrained")
    torch.optim.Adam.step = forbidden
    return _root_export_worker(context)


def _failed_export(context):
    import torch

    def fail(*args, **kwargs):
        raise RuntimeError("owned root export injected failure")
    torch.onnx.export = fail
    return _no_train_export(context)


def _crash(context):
    os._exit(85)


def _crash_at(context, name):
    from dsnnml.service import tpe_seed_root_delivery as delivery

    publish = delivery._publish
    def interrupted(path, value):
        publish(path, value)
        if path.name == name:
            os._exit(85)
    delivery._publish = interrupted
    return _no_train_export(context)


def _interrupted(context):
    return _crash_at(context, "reservation.json")


def _uncommitted(context):
    return _crash_at(context, "terminal.json")


def _claimed(context):
    from dsnnml.service import tpe_seed_root_delivery as delivery

    def exit_before_target(*args, **kwargs):
        os._exit(85)
    delivery.load_seeded_root_reservation = exit_before_target
    return _no_train_export(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned root export")
@pytest.mark.parametrize("mode", ["success", "failure", "crash", "claimed", "interrupted", "uncommitted"])
def test_root_export_records_actual_stop_and_never_restarts(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserved = reserve_seeded_root_delivery(repository, tmp_path, "run")
    root = tmp_path / "run"
    training = _files(root / "tpe")
    monkeypatch.setattr(supervision, "_root_export_worker",
                        {"success": _no_train_export, "failure": _failed_export, "crash": _crash,
                         "claimed": _claimed, "interrupted": _interrupted, "uncommitted": _uncommitted}[mode])
    if mode == "success":
        result = supervision.execute_owned_root_export(repository, tmp_path, "run")
        stopped = result["stopped"]
        assert result["settlement_performed"] and not result["publication_performed"]
        assert result["result"]["terminal"]["phase"] == "exported"
        assert stopped["exitcode"] == 0
    else:
        with pytest.raises(NodeExecutionError) as failure:
            supervision.execute_owned_root_export(repository, tmp_path, "run")
        stopped = failure.value.seeded_root_export_stopped
        if mode == "failure":
            # The worker reports a handled algorithm error, then exits normally.
            assert stopped["exitcode"] == 0
            assert "owned root export injected failure" in str(failure.value)
        else:
            assert stopped["exitcode"] == 85
            if mode in {"crash", "claimed"}:
                assert not (root / "seeded-tpe-delivery").exists()
        assert failure.value.seeded_root_export_settlement["phase"] == {
            "failure": "failed", "crash": "preclaim_stopped", "claimed": "claimed_unstarted",
            "interrupted": "export_interrupted", "uncommitted": "commit_uncertain"}[mode]
    assert stopped["tree_exit_status"] == "observed_empty_owned_job" and not stopped["timed_out"]
    assert stopped["elapsed_seconds_upper_bound"] >= stopped["process_elapsed_seconds_upper_bound"] > 0
    run = repository.get_run("run")
    assert run["status"] == "running"
    assert run[ROOT_DELIVERY_FIELD]["phase"] == {"success": "exported", "failure": "failed", "crash": "reserved",
                                               "claimed": "executing", "interrupted": "executing", "uncommitted": "executing"}[mode]
    if mode == "crash":
        assert run[ROOT_DELIVERY_FIELD] == reserved
    report = run[ROOT_EXPORT_SETTLEMENT_FIELD]
    inspection_mode = "interrupted" if mode in {"crash", "claimed", "interrupted"} else "uncommitted" if mode == "uncommitted" else "committed"
    assert settle_root_export(repository, tmp_path, "run", mode=inspection_mode) == report
    assert report["charged_seconds"] == reserved["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert not report["publication_authorized"]
    if inspection_mode == "interrupted":
        assert report["terminal_sha256"] is None and report["execution_seconds_observed"] is None and not report["artifacts"]
    assert _files(root / "tpe") == training
    files = _files(root)
    with pytest.raises((ValueError, NodeExecutionError)):
        supervision.execute_owned_root_export(repository, tmp_path, "run")
    assert repository.get_run("run") == run and _files(root) == files
