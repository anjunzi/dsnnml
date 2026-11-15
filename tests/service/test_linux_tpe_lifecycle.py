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


def test_default_lifecycle_uses_owned_selection_and_finalization(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from dsnnml.service.tpe_manager import load_owned_completion

    repo, root = _setup(tmp_path)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "succeeded"
    assert final["tpe_selection_settlement"]["phase"] == "selected"
    assert final["tpe_selection_settlement"]["settlement_performed"]
    completed = execute_owned_finalization(repo, tmp_path, root.name)
    assert completed["already_completed"] and completed["run"] == final
    assert completed["response_observed"]
    budget = completed["supervised_budget"]
    assert budget["reserved_epochs"] == 2
    assert budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(120)
    assert budget["charged_seconds"] >= final["tpe_finalization"]["charged_seconds"]
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    assert load_owned_completion(repo, tmp_path, root.name)["run"] == final
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    original = _files(root)
    receipt = root / "tpe-finalization-exit.json"
    raw = receipt.read_bytes()
    try:
        receipt.write_bytes(b"{}")
        changed = _files(root)
        with pytest.raises(ValueError):
            load_owned_completion(repo, tmp_path, root.name)
        assert repo.get_run(root.name) == final and _files(root) == changed
    finally:
        receipt.write_bytes(raw)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "succeeded"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "default-success"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == original


@pytest.mark.parametrize("mode", ["returned_failure", "worker_exit", "cancel"])
def test_default_finalization_terminal_uses_original_stop(tmp_path, monkeypatch, mode):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationToken
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import inspect_closed_tpe_finalization_failure
    from tests.service.test_linux_tpe_binding import (
        _CancelWhenFinalizerReady,
        _exhaust_finalization_after_card,
        _exit_after_finalization_card,
        _fail_finalization_after_card,
    )

    repo, root = _setup(tmp_path)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    worker = {"returned_failure": _fail_finalization_after_card,
              "worker_exit": _exit_after_finalization_card, "cancel": _exhaust_finalization_after_card}[mode]
    monkeypatch.setattr(supervision, "_finalization_worker", worker)
    trigger = _CancelWhenFinalizerReady(repo, root) if mode == "cancel" else None

    class CancelAtReady(CancellationToken):
        @property
        def is_requested(self):
            if trigger.is_requested:
                self.request(trigger.reason)
            return super().is_requested

    token = CancelAtReady() if trigger is not None else None
    final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
    status = "canceled" if mode == "cancel" else "failed"
    assert final["status"] == status and final == repo.get_run(root.name)
    cost = final["tpe_finalization"]
    assert cost["phase"] == status and cost["supervision"]
    assert cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(120)
    assert cost["charged_seconds"] > final["tpe_publication_settlement"]["charged_seconds"]
    assert set(cost["partial_files"]) == {"card.json"}
    proof = inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    assert proof["version"] == "tpe-finalization-failure-evidence-v1"
    for key in ("phase", "charged_seconds", "remaining_seconds", "reserved_epochs"):
        assert proof[key] == cost[key]
    assert not proof["recovery_authorized"] and not proof["run_success_authorized"]
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    assert receipt["recovery_authorized"] is False
    if mode == "returned_failure":
        assert receipt["worker_finalization"]["error_type"] == "OSError"
    elif mode == "worker_exit":
        assert receipt["stopped"]["tree"]["exitcode"] == 96
    else:
        assert len(trigger.requests) == 1
        assert receipt["cancellation_request"] == trigger.requests[0]["request"]
        assert cost["error_type"] == "CancellationRequested"
    original = _files(root)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == status
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "default-" + mode})
        assert response.status_code == (409 if mode == "cancel" else 503)
    assert repo.get_run(root.name) == final and _files(root) == original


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
