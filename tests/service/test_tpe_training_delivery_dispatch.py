"""Real resumed CPU training through local export/publication, no HTTP admission."""

import os

import pytest

from dsnnml.service import tpe_training_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_training_dispatch import _source_and_retry


def _fail_export(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("owned resumed export failure")

    torch.onnx.export = fail
    return dispatch._export_worker(context)


def _fail_publication(context):
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"owned test collision")
    return dispatch._publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", [None, "export", "publication"])
def test_real_resumed_training_delivery(tmp_path, monkeypatch, fault):
    repo, source_root, root = _source_and_retry(tmp_path)
    source, snapshot = repo.get_run_with_order("run"), _files(source_root)
    if fault:
        monkeypatch.setattr(dispatch, "_export_worker" if fault == "export" else "_publication_worker",
                            _fail_export if fault == "export" else _fail_publication)
        with pytest.raises(NodeExecutionError) as raised:
            dispatch.execute_training_retry_delivery(repo, tmp_path, root.name)
        assert not hasattr(raised.value, "tpe_settlement_error")
        run = repo.get_run(root.name)
        bill = run["tpe_export_settlement" if fault == "export" else "tpe_publication_settlement"]
        assert bill["phase"] == "failed" and bill["settlement_performed"]
        if fault == "export":
            assert "tpe_publication" not in run
    else:
        output = dispatch.execute_training_retry_delivery(repo, tmp_path, root.name)
        run = repo.get_run(root.name)
        bill = run["tpe_publication_settlement"]
        assert bill["phase"] == "published" and bill["settlement_performed"]
        assert not bill["run_success_authorized"]
        assert output.outputs["summary"]["hpo"]["selected_trial"] == 1
        assert list((root / "onnx").glob("*.onnx"))
    assert bill["charged_seconds"] > run["tpe_supervised_settlement"]["charged_seconds"]
    assert run["status"] == "running" and not (root / "tpe-completion").exists()
    assert repo.get_run_with_order("run") == source and _files(source_root) == snapshot
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_training_retry_delivery(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
    if fault:
        from dsnnml.service.order_repository import ReadOnlyRunRepository
        from dsnnml.service.tpe_delivery_failure import (
            inspect_closed_delivery_failure,
            inspect_delivery_failure,
        )
        from dsnnml.service.tpe_failure_completion import close_delivery_failure

        reader = ReadOnlyRunRepository(repo.db_path)
        evidence = inspect_delivery_failure(reader, tmp_path, root.name)
        final, reused = close_delivery_failure(repo, tmp_path, root.name, error="owned delivery failure")
        assert not reused and final["status"] == "failed"
        closed_files = _files(root)
        closed = inspect_closed_delivery_failure(reader, tmp_path, root.name)
        assert closed["bill_sha256"] == evidence["bill_sha256"]
        assert closed["charged_seconds"] == evidence["charged_seconds"]
        assert close_delivery_failure(repo, tmp_path, root.name, error="owned delivery failure") == (final, True)
        assert _files(root) == closed_files
        assert repo.get_run_with_order("run") == source and _files(source_root) == snapshot
    if not fault:
        from dsnnml.service.order_repository import ReadOnlyRunRepository
        from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run

        final, reused = complete_tpe_run(repo, tmp_path, root.name)
        assert not reused and final["status"] == "succeeded"
        reader = ReadOnlyRunRepository(repo.db_path)
        closed_files = _files(root)
        assert load_completed_tpe_run(reader, tmp_path, root.name)["run"] == final
        assert complete_tpe_run(repo, tmp_path, root.name) == (final, True)
        assert _files(root) == closed_files
        assert repo.get_run_with_order("run") == source and _files(source_root) == snapshot
