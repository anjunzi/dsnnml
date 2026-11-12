"""Owned CPU lifecycle acceptance; delivery-only workers prohibit optimizer steps."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service.tpe_completion import load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved
from dsnnml.service.tpe_multi_lifecycle import execute_multi_tpe_lifecycle
from dsnnml.service.tpe_stage_cancellation import inspect_multi_stage_cancellation
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_multi_root_dispatch_failures import (
    _export_failure,
    _publication_failure,
)
from tests.service.test_tpe_supervision import _crashed


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("mode", ["root", "training", "recovery", "cancel", "unknown", "export", "publication"])
def test_actual_vector_lifecycle_closes_proven_outcome_or_keeps_unresolved(tmp_path, monkeypatch, mode):
    source_root = source = source_files = None
    if mode in {"training", "recovery"}:
        helpers = training_helpers if mode == "training" else recovery_helpers
        repo, source_root, root, source = helpers.source_and_retry(tmp_path, monkeypatch)
        source_files = _files(source_root)
        dispatch = training_dispatch if mode == "training" else recovery_dispatch
        for name, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                             ("export", helpers._export), ("publication", helpers._publish)):
            monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
        if mode == "training":
            monkeypatch.setattr(dispatch, "_training_worker", helpers._resume)
    else:
        repo, root = setup(tmp_path)
    _forbid_writes(monkeypatch)
    token = CancellationToken()
    if mode == "cancel":
        original = root_dispatch.settle_multi_export_supervision

        def cancel(*args, **kwargs):
            result = original(*args, **kwargs)
            token.request("cancel after owned export settlement")
            return result

        monkeypatch.setattr(root_dispatch, "settle_multi_export_supervision", cancel)
    elif mode in {"unknown", "export", "publication"}:
        worker = {"unknown": _crashed, "export": _export_failure, "publication": _publication_failure}[mode]
        monkeypatch.setattr(root_dispatch, "_" + ("search" if mode == "unknown" else mode) + "_worker", worker)
    if mode == "unknown":
        with pytest.raises(TPELifecycleUnresolved) as raised:
            execute_multi_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        assert raised.value.execution_error is not None and raised.value.closure_error is not None
        assert repo.get_run(root.name)["status"] == "running"
        assert (root / "tpe-supervised-exit.json").is_file()
        assert not list(root.glob("*completion*"))
    else:
        final = execute_multi_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        expected = "canceled" if mode == "cancel" else "failed" if mode in {"export", "publication"} else "succeeded"
        assert final == repo.get_run(root.name) and final["status"] == expected
        if expected == "succeeded":
            assert load_completed_multi_tpe_run(repo, tmp_path, root.name)["run"] == final
            assert final["tpe_finalization"]["reserved_epochs"] == (3 if mode == "training" else 2)
            assert final["tpe_finalization"]["remaining_seconds"] > 0
        elif expected == "failed":
            proof = inspect_multi_delivery_failure(repo, tmp_path, root.name, closed=True)
            assert proof["charged_seconds"] > 0 and proof["reserved_epochs"] == 2
            assert list(root.rglob("*.pt"))
            if mode == "publication":
                assert (root / "onnx/blackbox_step.onnx").read_bytes() == b"test collision, must not overwrite"
        else:
            proof = inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage="prepublication", closed=True)
            assert proof["charged_seconds"] > 0 and not proof["next_stage_started"]
            assert "tpe_publication" not in final
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
    if source_root:
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
