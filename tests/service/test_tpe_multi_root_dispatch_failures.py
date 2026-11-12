"""Owned CPU child faults exercise vector dispatch, not mocked settlement."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_root_dispatch import setup


def _export_failure(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("injected vector export failure")
    torch.onnx.export = fail
    return dispatch._export_worker(context)


def _export_crash(context):
    import torch

    def crash(*args, **kwargs):
        os._exit(88)  # Owned test child only; parent records its stopped state.
    torch.onnx.export = crash
    return dispatch._export_worker(context)


def _publication_failure(context):
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"test collision, must not overwrite")
    return dispatch._publication_worker(context)


def _publication_commit_crash(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, record):
        original(self, connection, record)
        if record.get("tpe_publication", {}).get("phase") == "published":
            os._exit(91)  # Owned child only, after receipt and before SQLite commit.
    ProductionOrderRepository._upsert_run = crash
    return dispatch._publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage,worker,phase", [
    ("export", _export_failure, "failed"),
    ("export", _export_crash, "interrupted"),
    ("publication", _publication_failure, "failed"),
    ("publication", _publication_commit_crash, "commit_uncertain"),
])
def test_actual_vector_dispatch_failure_keeps_owned_cost_and_partial_files(tmp_path, monkeypatch, stage, worker, phase):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_" + stage + "_worker", worker)
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run("run")
    bill = run["tpe_export_settlement" if stage == "export" else "tpe_publication_settlement"]
    assert bill["phase"] == phase and bill["settlement_performed"]
    assert bill["charged_seconds"] > 0 and bill["reserved_epochs"] == 2
    assert run["status"] == "running" and "tpe_completion" not in run
    assert not (root / "tpe-completion").exists()
    if stage == "export":
        assert "tpe_publication" not in run
    if phase == "commit_uncertain":
        assert (root / "tpe-publication.json").is_file()
    before = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    assert _files(root) == before and repo.get_run("run") == run


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_actual_vector_cancel_after_export_never_starts_publication(tmp_path, monkeypatch):
    repo, root = setup(tmp_path)
    token = CancellationToken()
    original = dispatch.settle_multi_export_supervision

    def cancel(*args, **kwargs):
        result = original(*args, **kwargs)
        token.request("stop after export")
        return result

    monkeypatch.setattr(dispatch, "settle_multi_export_supervision", cancel)
    with pytest.raises(CancellationRequested):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run", cancellation_token=token)
    run = repo.get_run("run")
    assert run["status"] == "running" and "tpe_publication" not in run
    assert run["tpe_export_settlement"]["phase"] == "exported"
    assert run["tpe_export_settlement"]["settlement_performed"]
    assert not (root / "tpe-publication-supervision-start.json").exists()
