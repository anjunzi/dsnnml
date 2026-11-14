"""Real private single-target lifecycle; public Linux admission stays closed."""
import json
import sys

import pytest

from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.tpe_completion import load_completed_tpe_run
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _fail_export, _fail_publication, _setup

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owned lifecycle")


@pytest.mark.parametrize("mode", ["success", "export", "publication"])
def test_real_root_stage_settlement_and_terminal(tmp_path, monkeypatch, mode):
    repo, root = _setup(tmp_path)
    if mode != "success":
        monkeypatch.setattr(dispatch, "_" + mode + "_worker",
                            _fail_export if mode == "export" else _fail_publication)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == ("succeeded" if mode == "success" else "failed")
    assert final == repo.get_run(root.name)
    search = json.loads((root / "tpe-supervised-exit.json").read_text())
    assert search["stopped"]["tree"]["backend"] == "linux_tpe_subreaper"
    assert search["stopped"]["elapsed_seconds"] > 0
    assert search["recovery_authorized"] is False
    if mode == "success":
        assert load_completed_tpe_run(repo, tmp_path, root.name)["run"] == final
    else:
        bill = final["tpe_export_settlement" if mode == "export" else "tpe_publication_settlement"]
        assert bill["settlement_performed"] and bill["phase"] == "failed"
        assert bill["charged_seconds"] >= search["stopped"]["elapsed_seconds"]
    files = _files(root)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert _files(root) == files and repo.get_run(root.name) == final


def _queued_child(repo, jobs, source_id, key):
    source = repo.get_run_with_order(source_id)
    proposal = child(source, key)
    repo.reserve_retry(source=source, initial_run=proposal)
    root = jobs / proposal["job_id"]
    root.mkdir()
    (root / "order.json").write_text(json.dumps(source["order"]), encoding="utf-8")
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)), encoding="utf-8")
    result = transition_queued_tpe_run(repo, jobs, root.name, start=True)
    assert result["dispatch_authorized"] is True
    replay = transition_queued_tpe_run(repo, jobs, root.name, start=True)
    assert replay["dispatch_authorized"] is False and replay["reused"] is True
    return root


@pytest.mark.parametrize("mode", ["training", "delivery", "multigeneration", "training-failed-child"])
def test_real_retry_preserves_ancestors_and_cumulative_budget(tmp_path, monkeypatch, mode):
    from dsnnml.service import tpe_delivery_dispatch as delivery
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify
    from tests.service.test_tpe_supervision import _partial_tpe_failure
    training = mode in {"training", "training-failed-child"}
    repo, source_root = _setup(tmp_path, timeout_seconds=300)
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "_search_worker" if training else "_publication_worker",
                      _partial_tpe_failure if training else _fail_publication)
        final = execute_tpe_lifecycle(repo, tmp_path, source_root.name)
    assert final["status"] == "failed"
    ancestors = [(source_root, repo.get_run_with_order(source_root.name), _files(source_root))]
    if not training:
        # Any optimizer step in a delivery-only retry is a hard test failure.
        for name, function in (("verification", _verify), ("preparation", _prepare),
                               ("export", _export), ("publication", _publish)):
            monkeypatch.setattr(delivery, "_" + name + "_worker", function)
    target = _queued_child(repo, tmp_path, source_root.name, "generation-two")
    if mode == "training-failed-child":
        from dsnnml.service import tpe_training_dispatch as training_dispatch
        from tests.service.test_linux_tpe_child_takeover import _returned_failed_retry

        with monkeypatch.context() as patch:
            patch.setattr(training_dispatch, "_training_worker", _returned_failed_retry)
            failed = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert failed["status"] == "failed"
        assert failed["tpe_supervised_settlement"]["phase"] == "failed"
        # This same original service process remains alive during source reads
        # and next-generation continuation; no restart takeover is being granted.
        ancestors.append((target, repo.get_run_with_order(target.name), _files(target)))
        target = _queued_child(repo, tmp_path, target.name, "generation-three")
    if mode == "multigeneration":
        with monkeypatch.context() as patch:
            patch.setattr(delivery, "_publication_worker", _recovery_publication_failure)
            failed = execute_tpe_lifecycle(repo, tmp_path, target.name)
        assert failed["status"] == "failed"
        ancestors.append((target, repo.get_run_with_order(target.name), _files(target)))
        target = _queued_child(repo, tmp_path, target.name, "generation-three")
    result = execute_tpe_lifecycle(repo, tmp_path, target.name)
    assert result["status"] == "succeeded"
    assert result["attempt"] == len(ancestors) + 1
    assert load_completed_tpe_run(repo, tmp_path, target.name)["run"] == result
    charged = result["tpe_publication_settlement"]["charged_seconds"]
    source_stop = json.loads((source_root / "tpe-supervised-exit.json").read_text())
    assert charged > source_stop["stopped"]["elapsed_seconds"]
    remaining = result["tpe_publication_settlement"]["remaining_seconds"]
    assert 0 <= remaining <= 300
    assert remaining + charged == pytest.approx(300., rel=0, abs=1e-9)
    for root, record, files in ancestors:
        assert repo.get_run_with_order(root.name) == record and _files(root) == files


def _recovery_publication_failure(context):
    import torch

    from dsnnml.service import tpe_delivery_dispatch as delivery
    def forbidden(*args, **kwargs):
        raise AssertionError("delivery-only retry trained")
    torch.optim.Adam.step = forbidden
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"owned synthetic collision")
    return delivery._publication_worker(context)
