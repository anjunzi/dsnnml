"""Actual vector training controller, independent stage owners and lifecycle."""

import os
from functools import partial

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as dispatch
from dsnnml.service import tpe_retry_execution as execution
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_stage_cancellation import close_multi_training_stage_cancellation
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_delivery_dispatch import _guard
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _verify(context):
    return _guard(dispatch._verification_worker, context)


def _prepare(context):
    return _guard(dispatch._preparation_worker, context)


def _resume(context):
    import torch

    original = execution.execute_cnn_field
    calls = []
    def resume(trial, **kwargs):
        calls.append(kwargs.get("_required_progress"))
        assert calls == [(1, 0)] and kwargs["_selection_only"] is True
        return original(trial, **kwargs)
    def no_export(*args, **kwargs):
        raise AssertionError("training worker exported before independent delivery")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "execute_cnn_field", resume)
        patch.setattr(torch.onnx, "export", no_export)
        result = dispatch._training_worker(context)
        assert calls == [(1, 0)]
        return result


def _export(context):
    return _guard(dispatch._export_worker, context, export=True)


def _publish(context):
    return _guard(dispatch._publication_worker, context)


def source_and_retry(tmp_path, monkeypatch):
    repo, source_root = setup(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(root_dispatch, "_search_worker", partial(_stop, completed=False))
        with pytest.raises(NodeExecutionError):
            root_dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned first epoch stop")
    source = repo.get_run_with_order("run")
    proposal = child(source, "training-dispatch")
    repo.reserve_retry(source=source, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    _status(repo, root, proposal, "running")  # Dispatcher does not perform admission.
    return repo, source_root, root, source


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("cancel", [None, "preimport", "pretraining"])
def test_actual_vector_training_dispatch_and_stage_gap_cancel(tmp_path, monkeypatch, cancel):
    repo, source_root, root, source = source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source_root)
    token = CancellationToken()
    for name, worker in (("verification", _verify), ("preparation", _prepare), ("training", _resume),
                         ("export", _export), ("publication", _publish)):
        monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
    _forbid_writes(monkeypatch)  # Parent only reads/proves; spawned workers own computation.
    if cancel:
        name = "seal_multi_retry_verification_success" if cancel == "preimport" else "seal_multi_retry_import_success"
        seal = getattr(dispatch, name)
        def stop(*args, **kwargs):
            result = seal(*args, **kwargs)
            token.request("stop before next stage")
            return result
        monkeypatch.setattr(dispatch, name, stop)
        with pytest.raises(CancellationRequested) as raised:
            dispatch.execute_multi_training_retry_delivery(repo, tmp_path, root.name, cancellation_token=token)
        assert not hasattr(raised.value, "tpe_settlement_error")
        run = repo.get_run(root.name)
        assert "tpe_supervised_settlement" not in run and "tpe_retry_preparation_settlement" not in run
        assert not (root / ("tpe-retry-preparation-start.json" if cancel == "preimport" else "tpe-retry-supervision-start.json")).exists()
        final, reused = close_multi_training_stage_cancellation(repo, tmp_path, root.name, stage=cancel, reason=token.reason)
        assert not reused and final["status"] == "canceled"
    else:
        output = dispatch.execute_multi_training_retry_delivery(repo, tmp_path, root.name)
        run = repo.get_run(root.name)
        assert run["status"] == "running" and len(output.outputs["summary"]["hpo"]["selection_values"]) == 2
        bills = [run["tpe_retry_preparation_success"][key]["report"] for key in ("verification", "preparation")]
        bills += [run[key] for key in ("tpe_supervised_settlement", "tpe_export_settlement", "tpe_publication_settlement")]
        assert all(bill["reserved_epochs"] == 3 for bill in bills)
        assert all(a["charged_seconds"] < b["charged_seconds"] for a, b in zip(bills, bills[1:]))
        assert all(a["remaining_seconds"] > b["remaining_seconds"] for a, b in zip(bills, bills[1:]))
        files = _files(root)
        with pytest.raises(ValueError, match="relaunch"):
            dispatch.execute_multi_training_retry_delivery(repo, tmp_path, root.name)
        assert _files(root) == files and repo.get_run(root.name) == run
        final, reused = complete_multi_tpe_run(repo, tmp_path, root.name)
        assert not reused and final["status"] == "succeeded"
        assert load_completed_multi_tpe_run(repo, tmp_path, root.name)["run"] == final
        assert complete_multi_tpe_run(repo, tmp_path, root.name) == (final, True)
    assert repo.get_run_with_order("run") == source and _files(source_root) == source_files
