"""Linux owned evidence is stage-bound; JSON alone never grants recovery."""
import copy
import json
import sys

import pytest

from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import (
    TPERegisteredRootStopRecorder,
    _validate_stop,
    inspect_tpe_stopped,
)
from tests.service.test_tpe_root_dispatch import _setup
from tests.service.test_tpe_supervision import _success

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux stage binding")


def _published_selected_root(tmp_path, *, timeout_seconds=300):
    """Real selected/exported/published root, before any finalization claim."""
    from dsnnml.service.tpe_export_supervision import (
        TPEExportStopRecorder,
        settle_export_supervision,
    )
    from dsnnml.service.tpe_publication import (
        TPEPublicationStopRecorder,
        settle_publication_supervision,
    )
    from dsnnml.service.tpe_selection_supervision import (
        TPESelectionStopRecorder,
        prepare_selection_export_budget,
        settle_completed_selection,
    )
    from tests.service.test_linux_tpe_selection_supervision import (
        _returned_selection,
        _selected_export,
        _selected_publish,
    )

    repo, root = _setup(tmp_path, timeout_seconds=timeout_seconds)
    initial = {**repo.get_run(root.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (root / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    dispatch._execute(request, dispatch._search_worker, TPERegisteredRootStopRecorder(repo, request, order),
                      timeout_seconds, None)
    selection = TPESelectionStopRecorder(repo, request, order)
    dispatch._execute(request, _returned_selection, selection, selection.baseline["source"]["remaining_seconds"], None)
    settle_completed_selection(repo, request, order)
    budget, _ = prepare_selection_export_budget(repo, request, order)
    selected = repo.get_run(root.name)["tpe_delivery_reservation"]
    dispatch._execute(request, _selected_export, TPEExportStopRecorder(repo, request, order, selected),
                      budget["remaining_seconds"], None)
    bill, _ = settle_export_supervision(repo, request, order)
    dispatch._execute(request, _selected_publish, TPEPublicationStopRecorder(repo, request, order, bill),
                      bill["remaining_seconds"], None)
    settle_publication_supervision(repo, request, order)
    return repo, root, order, request


def _published_training_retry(tmp_path):
    from dsnnml.service.tpe_export_supervision import (
        TPEExportStopRecorder,
        settle_export_supervision,
    )
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_publication import (
        TPEPublicationStopRecorder,
        settle_publication_supervision,
    )
    from dsnnml.service.tpe_selection_supervision import (
        TPESelectionStopRecorder,
        prepare_selection_export_budget,
        settle_completed_selection,
    )
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_linux_tpe_selection_supervision import (
        _returned_selection,
        _selected_export,
        _selected_publish,
    )
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    repo, source = _setup(tmp_path, timeout_seconds=300)
    initial = {**repo.get_run(source.name), "submitted_at": "2026-11-15T00:00:00+00:00"}
    repo.upsert_run(initial)
    (source / "status.json").write_text(json.dumps(initial), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dispatch, "_search_worker", _partial_tpe_failure)
        assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    original, files = repo.get_run_with_order(source.name), _files(source)
    root = _queued_child(repo, tmp_path, source.name, "training-owned-finalization")
    execute_training_retry(repo, tmp_path, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPESelectionStopRecorder(repo, request, order)
    dispatch._execute(request, _returned_selection, owner, owner.baseline["source"]["remaining_seconds"], None)
    settle_completed_selection(repo, request, order)
    budget, _ = prepare_selection_export_budget(repo, request, order)
    selected = repo.get_run(root.name)["tpe_delivery_reservation"]
    dispatch._execute(request, _selected_export, TPEExportStopRecorder(repo, request, order, selected),
                      budget["remaining_seconds"], None)
    bill, _ = settle_export_supervision(repo, request, order)
    dispatch._execute(request, _selected_publish, TPEPublicationStopRecorder(repo, request, order, bill),
                      bill["remaining_seconds"], None)
    settle_publication_supervision(repo, request, order)
    assert repo.get_run_with_order(source.name) == original and _files(source) == files
    return repo, source, root


def test_training_retry_owned_finalization_preserves_ancestor_and_budget(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from tests.service.test_cnn_progress_inspection import _files

    repo, source, root = _published_training_retry(tmp_path)
    original, files = repo.get_run_with_order(source.name), _files(source)
    published = repo.get_run(root.name)
    assert published["tpe_supervised_settlement"]["phase"] == "trials_completed"
    assert published["tpe_selection_settlement"]["phase"] == "selected"
    assert "tpe_delivery_recovery" not in published
    monkeypatch.setattr(supervision, "_finalization_worker", _checked_finalization_success)
    result = supervision.execute_owned_finalization(repo, tmp_path, root.name)
    final, budget = result["run"], result["supervised_budget"]
    assert final["status"] == "succeeded" and final["attempt"] == 2 and final["source_job_id"] == source.name
    assert not result["already_completed"] and result["response_observed"]
    assert budget["reserved_epochs"] == 3 and budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(300)
    assert budget["charged_seconds"] >= final["tpe_finalization"]["charged_seconds"]
    assert budget["charged_seconds"] > published["tpe_publication_settlement"]["charged_seconds"]
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    current = _files(root)
    assert supervision.execute_owned_finalization(repo, tmp_path, root.name) == {**result, "already_completed": True}
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 7 and _files(root) == current
    for path in (root / "tpe-retry-supervised-exit.json", source / "tpe-supervised-exit.json"):
        raw = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            changed, changed_source = _files(root), _files(source)
            with pytest.raises(ValueError):
                supervision.execute_owned_finalization(repo, tmp_path, root.name)
            assert _files(root) == changed and _files(source) == changed_source
            assert repo.get_run(root.name) == final and repo.get_run_with_order(source.name) == original
        finally:
            path.write_bytes(raw)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        for path, status in ((source, "failed"), (root, "succeeded")):
            response = client.get("/jobs/" + path.name)
            assert response.status_code == 200 and response.json()["status"] == status
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "completed-training-retry"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run_with_order(source.name) == original and _files(source) == files
    assert repo.get_run(root.name) == final and _files(root) == current


def _published_delivery_retry(tmp_path, *, timeout_seconds=300):
    from dsnnml.service import tpe_delivery_dispatch as delivery
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_completion import close_tpe_finalization_failure
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify

    repo, source, order, request = _published_selected_root(tmp_path, timeout_seconds=timeout_seconds)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(supervision, "_finalization_worker", _exit_after_finalization_claim)
        with pytest.raises(NodeWorkerError, match="exited"):
            supervision.execute_owned_finalization(repo, tmp_path, source.name)
    supervision.settle_interrupted_finalization(repo, request, order)
    close_tpe_finalization_failure(repo, tmp_path, source.name, error="original finalization interrupted")
    original, files = repo.get_run_with_order(source.name), _files(source)
    target = _queued_child(repo, tmp_path, source.name, "owned-delivery-finalization")
    with pytest.MonkeyPatch.context() as patch:
        for name, worker in (("verification", _verify), ("preparation", _prepare),
                             ("export", _export), ("publication", _publish)):
            patch.setattr(delivery, "_" + name + "_worker", worker)
        delivery.execute_delivery_retry(repo, tmp_path, target.name)
    assert repo.get_run_with_order(source.name) == original and _files(source) == files
    return repo, source, target


def test_delivery_retry_owned_finalization_preserves_source_and_budget(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from tests.service.test_cnn_progress_inspection import _files

    repo, source, root = _published_delivery_retry(tmp_path)
    original, files = repo.get_run_with_order(source.name), _files(source)
    published = repo.get_run(root.name)
    assert published["tpe_delivery_recovery"]["phase"] == "exported" and "tpe_selection_settlement" not in published
    untouched = _files(root)
    for fault in ("mixed_selection", "recovery_source", "recovery_phase", "export_source", "missing_recovery"):
        changed = copy.deepcopy(published)
        if fault == "mixed_selection":
            changed["tpe_selection_settlement"] = {"phase": "selected", "settlement_performed": True}
        elif fault == "recovery_source":
            changed["tpe_delivery_recovery"]["source_run_id"] = root.name
        elif fault == "recovery_phase":
            changed["tpe_delivery_recovery"]["phase"] = "prepared"
        elif fault == "export_source":
            changed["tpe_recovery_export_settlement"]["source_run_id"] = root.name
        else:
            changed.pop("tpe_delivery_recovery")
        try:
            # Ordinary status updates intentionally preserve these protected fields.
            # Inject corruption only into this synthetic database, then prove it landed.
            with repo._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                repo._upsert_run(connection, changed)
            assert repo.get_run(root.name) == changed
            with pytest.raises(ValueError):
                supervision.execute_owned_finalization(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == changed and _files(root) == untouched
        finally:
            # Preserve any unexpected execution result rather than overwriting evidence.
            if repo.get_run(root.name) == changed:
                with repo._connect() as connection:
                    repo._upsert_run(connection, published)
    monkeypatch.setattr(supervision, "_finalization_worker", _checked_finalization_success)
    result = supervision.execute_owned_finalization(repo, tmp_path, root.name)
    final, budget = result["run"], result["supervised_budget"]
    assert final["status"] == "succeeded" and final["attempt"] == 2 and final["source_job_id"] == source.name
    assert not result["already_completed"] and result["response_observed"]
    assert budget["reserved_epochs"] == 2 and budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(300)
    assert budget["charged_seconds"] >= final["tpe_finalization"]["charged_seconds"]
    assert budget["charged_seconds"] > published["tpe_publication_settlement"]["charged_seconds"]
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    current = _files(root)
    replay = supervision.execute_owned_finalization(repo, tmp_path, root.name)
    assert replay == {**result, "already_completed": True} and _files(root) == current
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    for path in (root / "tpe-delivery-verification-exit.json", root / "tpe-recovery-export-exit.json",
                 root / "tpe-finalization-exit.json", source / "tpe-finalization-exit.json"):
        raw = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            changed, changed_source = _files(root), _files(source)
            with pytest.raises(ValueError):
                supervision.execute_owned_finalization(repo, tmp_path, root.name)
            assert _files(root) == changed and _files(source) == changed_source
            assert repo.get_run(root.name) == final and repo.get_run_with_order(source.name) == original
        finally:
            path.write_bytes(raw)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        for path, status in ((source, "failed"), (root, "succeeded")):
            response = client.get("/jobs/" + path.name)
            assert response.status_code == 200 and response.json()["status"] == status
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "completed-delivery"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run_with_order(source.name) == original and _files(source) == files
    assert repo.get_run(root.name) == final and _files(root) == current


def test_delivery_retry_finalization_exit_recovers_next_generation_without_training(tmp_path, monkeypatch):
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    repo, ancestor, root = _published_delivery_retry(tmp_path)
    original, files = repo.get_run_with_order(ancestor.name), _files(ancestor)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    monkeypatch.setattr(supervision, "_finalization_worker", _exit_after_finalization_card)
    with pytest.raises(NodeWorkerError, match="exited"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    partial = _files(root)
    cost, reused = supervision.settle_interrupted_finalization(repo, request, order)
    assert not reused and cost["phase"] == "failed" and cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert supervision.settle_interrupted_finalization(repo, request, order) == (cost, True) and _files(root) == partial
    final, reused = close_tpe_finalization_failure(repo, tmp_path, root.name, error="delivery finalizer exited")
    assert not reused and final["status"] == "failed"
    proof = inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    assert proof["charged_seconds"] == cost["charged_seconds"] and proof["reserved_epochs"] == 2
    assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="delivery finalizer exited") == (final, True)
    _recover_selected_finalization(repo, root, cost)
    assert repo.get_run_with_order(ancestor.name) == original and _files(ancestor) == files


def _exit_after_finalization_claim(context):
    import os

    import torch

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_completion import complete_tpe_run

    def forbidden(*args, **kwargs):
        raise AssertionError("finalization must not train or export")

    torch.optim.Adam.step = torch.optim.SGD.step = torch.onnx.export = forbidden

    class ExitAfterClaim:
        def raise_if_requested(self, point):
            if point == "tpe_completion_evidence":
                os._exit(94)

    root = context.runtime.local_workspace()
    complete_tpe_run(ProductionOrderRepository(root.parent), root.parent, root.name,
                     cancellation_token=ExitAfterClaim())
    raise AssertionError("hard exit was not reached")


def _checked_finalization_success(context):
    import torch

    from dsnnml.service.tpe_finalization_supervision import _finalization_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("finalization must not train or export")

    torch.optim.Adam.step = torch.optim.SGD.step = torch.onnx.export = forbidden
    return _finalization_worker(context)


def _exhaust_finalization_after_card(context):
    from tests.service.test_linux_tpe_owner_exit import _wait

    original = context.cancellation_token

    class WaitForOriginalDeadline:
        count = 0

        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_completion_publish":
                self.count += 1
                if self.count == 2:
                    _wait(context)  # Only the original guardian deadline may end this worker.

    context.cancellation_token = WaitForOriginalDeadline()
    return _checked_finalization_success(context)


@pytest.mark.parametrize("kind,timeout_seconds", [("root", 30), ("delivery", 120)])
def test_finalization_actual_deadline_closes_and_refuses_delivery_recovery(tmp_path, monkeypatch, kind, timeout_seconds):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerTimeoutError
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from dsnnml.service.tpe_delivery_recovery import (
        inspect_delivery_recovery,
        reserve_delivery_recovery,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_lifecycle import _queued_child

    ancestor = None
    if kind == "root":
        repo, root, order, request = _published_selected_root(tmp_path, timeout_seconds=timeout_seconds)
    else:
        repo, source, root = _published_delivery_retry(tmp_path, timeout_seconds=timeout_seconds)
        ancestor = source, repo.get_run_with_order(source.name), _files(source)
        order = repo.get_run_with_order(root.name)["order"]
        context = prepare_tpe_order(order, root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    published = repo.get_run(root.name)["tpe_publication_settlement"]
    assert 0 < published["remaining_seconds"] < timeout_seconds and published["reserved_epochs"] == 2
    monkeypatch.setattr(supervision, "_finalization_worker", _exhaust_finalization_after_card)
    with pytest.raises(NodeWorkerTimeoutError, match="deadline"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    before, files = repo.get_run_with_order(root.name), _files(root)
    assert (root / "worker-ready").read_text() == "ready"
    assert before["run"]["status"] == "running" and before["run"]["tpe_finalization"]["phase"] == "finalizing"
    assert {p.name for p in (root / "tpe-completion").iterdir()} == {"card.json"}
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    stopped = json.loads((stage / "stopped.json").read_text())
    assert stopped["reason"] == "deadline" and stopped["tree"]["active_processes"] == 0
    assert stopped["tree"]["exitcode"] != 0 and stopped["response_sha256"] is None
    assert not (stage / "response.json").exists()
    cost, reused = supervision.settle_interrupted_finalization(repo, request, order)
    assert not reused and cost["phase"] == "failed" and cost["remaining_seconds"] == 0
    assert cost["elapsed_seconds"] >= published["remaining_seconds"] and cost["charged_seconds"] >= timeout_seconds
    assert cost["charged_seconds"] == pytest.approx(published["charged_seconds"] + cost["elapsed_seconds"])
    assert cost["reserved_epochs"] == 2 and cost["partial_files"] and not cost["run_success_authorized"]
    assert _files(root) == files and supervision.settle_interrupted_finalization(repo, request, order) == (cost, True)
    final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="original finalization deadline")
    assert not replayed and final["status"] == "failed"
    proof = inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    assert proof["remaining_seconds"] == 0 and proof["charged_seconds"] == cost["charged_seconds"]
    assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="original finalization deadline") == (final, True)
    source, saved = repo.get_run_with_order(root.name), _files(root)
    target = _queued_child(repo, tmp_path, root.name, "no-finalization-time")
    target_before, target_files = repo.get_run_with_order(target.name), _files(target)
    with pytest.raises(ValueError, match="no remaining time"):
        inspect_delivery_recovery(repo, tmp_path, root.name, target.name)
    with pytest.raises(ValueError, match="remaining budget"):
        reserve_delivery_recovery(repo, tmp_path, root.name, target.name)
    assert repo.get_run_with_order(root.name) == source and _files(root) == saved
    assert repo.get_run_with_order(target.name) == target_before and _files(target) == target_files
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "failed"
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "exhausted-source"})
        assert response.status_code == 503  # Public Linux gate, not the private budget verdict above.
    assert repo.get_run_with_order(root.name) == source and _files(root) == saved
    if ancestor is not None:
        path, original, source_files = ancestor
        assert repo.get_run_with_order(path.name) == original and _files(path) == source_files


def _exit_after_finalization_commit(context):
    import os

    _checked_finalization_success(context)
    os._exit(95)


class _CancelWhenFinalizerReady:
    def __init__(self, repository, root):
        from dsnnml.service.tpe_cancellation import DurableTPECancellation

        self.repository, self.root = repository, root
        self.token = DurableTPECancellation(repository, root.parent, root.name)
        self.requests = []

    @property
    def is_requested(self):
        from dsnnml.service.tpe_cancellation import request_tpe_cancellation

        if not self.requests and (self.root / "worker-ready").exists():
            self.requests.append(request_tpe_cancellation(self.repository, self.root.parent, self.root.name,
                                                        reason="stop unresponsive finalization"))
        return self.token.is_requested

    @property
    def reason(self):
        return self.token.reason

    def raise_if_requested(self, point):
        if self.is_requested:
            self.token.raise_if_requested(point)


@pytest.mark.parametrize("kind", ["root", "delivery"])
def test_forced_finalization_cancellation_binds_request_and_closes(tmp_path, monkeypatch, kind):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files

    ancestor = None
    if kind == "root":
        repo, root, order, request = _published_selected_root(tmp_path)
    else:
        repo, source, root = _published_delivery_retry(tmp_path)
        ancestor = source, repo.get_run_with_order(source.name), _files(source)
        order = repo.get_run_with_order(root.name)["order"]
        context = prepare_tpe_order(order, root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    token = _CancelWhenFinalizerReady(repo, root)
    monkeypatch.setattr(supervision, "_finalization_worker", _exhaust_finalization_after_card)
    with pytest.raises(CancellationRequested, match="stop unresponsive finalization"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name, cancellation_token=token)
    assert len(token.requests) == 1 and not token.requests[0]["reused"]
    before, files = repo.get_run_with_order(root.name), _files(root)
    assert before["run"]["status"] == "running" and before["run"]["tpe_finalization"]["phase"] == "finalizing"
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    stopped = json.loads((stage / "stopped.json").read_text())
    assert stopped["reason"] == "owner_cancel" and stopped["tree"]["active_processes"] == 0
    assert stopped["tree"]["exitcode"] != 0 and stopped["response_sha256"] is None
    assert not (stage / "response.json").exists() and "worker_finalization" not in receipt
    assert receipt["cancellation_request"] == token.requests[0]["request"]
    assert {p.name for p in (root / "tpe-completion").iterdir()} == {"card.json"}
    stop = supervision.inspect_finalization_stopped(repo, request, order)
    assert not stop["timed_out"] and not stop["recovery_authorized"]
    cost, reused = supervision.settle_interrupted_finalization(repo, request, order)
    assert not reused and cost["phase"] == "canceled" and cost["error_type"] == "CancellationRequested"
    assert cost["elapsed_seconds"] == stop["elapsed_seconds_upper_bound"]
    assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert supervision.settle_interrupted_finalization(repo, request, order) == (cost, True) and _files(root) == files
    final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="stop unresponsive finalization")
    assert not replayed and final["status"] == "canceled" and final["tpe_finalization"] == cost
    assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["phase"] == "canceled"
    assert close_tpe_finalization_failure(repo, tmp_path, root.name,
                                        error="stop unresponsive finalization") == (final, True)
    for name in ("cancel-request.json", "tpe-finalization-exit.json", "tpe-completion/card.json"):
        path = root / name
        raw = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            changed = _files(root)
            with pytest.raises(ValueError):
                inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == changed
        finally:
            path.write_bytes(raw)
    observed = _files(root)
    for name, raw in files.items():
        if str(name).replace("\\", "/") != "status.json":
            assert observed[name] == raw
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "forced-cancel"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run(root.name) == final and _files(root) == observed
    if ancestor is not None:
        source, original, source_files = ancestor
        assert repo.get_run_with_order(source.name) == original and _files(source) == source_files


@pytest.fixture(scope="module")
def forced_finalization_canceled(tmp_path_factory):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder

    repo, root, order, request = _published_selected_root(tmp_path_factory.mktemp("forced-canceled-finalization"))
    owner = TPEFinalizationStopRecorder(repo, request, order)
    with pytest.raises(CancellationRequested, match="stop unresponsive finalization"):
        dispatch._execute(request, _exhaust_finalization_after_card, owner,
                          owner.baseline["authorities"][-1]["run"]["tpe_publication_settlement"]["remaining_seconds"],
                          _CancelWhenFinalizerReady(repo, root))
    assert owner.recorded
    return repo, root, order, request


@pytest.mark.parametrize("fault", ["missing_request", "request_reason", "request_scope", "missing_marker",
                                   "receipt_missing", "receipt_scope", "unexpected_response", "worker_snapshot"])
def test_forced_finalization_cancellation_rejects_changed_proof(forced_finalization_canceled, fault):
    import hashlib

    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from dsnnml.service.tpe_journal import _bytes
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = forced_finalization_canceled
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, receipt_path = root / "cancel-request.json", root / "tpe-finalization-exit.json"
    receipt = json.loads(receipt_path.read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    marker, response = stage / "recorded.json", stage / "response.json"
    originals = {p: p.read_bytes() for p in (path, receipt_path, marker)}
    assert not response.exists()
    try:
        if fault == "missing_request":
            path.unlink()
        elif fault == "missing_marker":
            marker.unlink()
        elif fault == "unexpected_response":
            response.write_bytes(b"{}")
        elif fault in {"request_reason", "request_scope"}:
            value = json.loads(originals[path])
            if fault == "request_reason":
                value["reason"] = "changed request"
            else:
                value["binding"]["run"]["job_id"] = "another-run"
            path.write_bytes(_bytes(value))
        else:
            if fault == "receipt_missing":
                receipt.pop("cancellation_request")
            elif fault == "receipt_scope":
                receipt["cancellation_request"]["binding"]["run"]["job_id"] = "another-run"
            else:
                receipt["worker_finalization"] = before["run"]["tpe_finalization"]
            receipt_path.write_bytes(_bytes(receipt))
            value = json.loads(originals[marker])
            value["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            marker.write_bytes(_bytes(value))  # Only corrupt this synthetic proof; never produce a grant.
        changed = _files(root)
        with pytest.raises((ValueError, OSError, NodeWorkerError)):
            settle_interrupted_finalization(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        if response.exists():
            response.unlink()
        for item, raw in originals.items():
            item.write_bytes(raw)
    assert _files(root) == files


@pytest.mark.parametrize("operation,name", [("observe", "cancel-request.json"),
    ("commit", "cancel-request.json"), ("commit", "tpe-finalization-exit.json"),
    ("commit", "tpe-completion/card.json")])
def test_forced_finalization_cancellation_rechecks_last_proof(forced_finalization_canceled, operation, name):
    from dsnnml.service.tpe_finalization_supervision import (
        inspect_finalization_stopped,
        settle_interrupted_finalization,
    )
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = forced_finalization_canceled
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, calls = root / name, []
    raw = path.read_bytes()
    target = "tpe_finalization_stop_observation" if operation == "observe" else "tpe_finalization_interruption_before_commit"

    class ChangeAtLastCheck:
        def raise_if_requested(self, point):
            if point == target:
                calls.append(point)
                if len(calls) == (2 if operation == "observe" else 1):
                    path.write_bytes(b"{}")

    try:
        function = inspect_finalization_stopped if operation == "observe" else settle_interrupted_finalization
        with pytest.raises(ValueError):
            function(repo, request, order, cancellation_token=ChangeAtLastCheck())
        assert len(calls) == (2 if operation == "observe" else 1) and path.read_bytes() == b"{}"
        assert repo.get_run_with_order(root.name) == before
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


def test_non_cancel_finalization_stop_cannot_be_promoted_by_late_request(stopped_finalization):
    import hashlib

    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from dsnnml.service.tpe_journal import _bytes
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    receipt_path = root / "tpe-finalization-exit.json"
    receipt = json.loads(receipt_path.read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    assert json.loads((stage / "stopped.json").read_text())["reason"] == "completed"
    marker = stage / "recorded.json"
    originals = {p: p.read_bytes() for p in (receipt_path, marker)}
    path = root / "cancel-request.json"
    assert not path.exists()
    try:
        receipt["cancellation_request"] = request_tpe_cancellation(
            repo, root.parent, root.name, reason="request after ordinary worker exit")["request"]
        receipt_path.write_bytes(_bytes(receipt))
        value = json.loads(originals[marker])
        value["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        marker.write_bytes(_bytes(value))
        changed = _files(root)
        with pytest.raises(ValueError, match="original unreturned owner stop"):
            settle_interrupted_finalization(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        path.unlink()
        for item, raw in originals.items():
            item.write_bytes(raw)
    assert _files(root) == files


def _fail_finalization_after_card(context):
    original = context.cancellation_token

    class FailAfterCard:
        count = 0

        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_completion_publish":
                self.count += 1
                if self.count == 2:
                    raise OSError("owned finalization persistence failure")

    context.cancellation_token = FailAfterCard()
    return _checked_finalization_success(context)


def _cancel_finalization_after_card(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cancellation import DurableTPECancellation, request_tpe_cancellation

    root = context.runtime.local_workspace()
    repo = ProductionOrderRepository(root.parent)
    original = context.cancellation_token

    class CancelAfterCard:
        count = 0

        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == "tpe_completion_publish":
                self.count += 1
                if self.count == 2:
                    request_tpe_cancellation(repo, root.parent, root.name, reason="cancel owned finalization")
                    DurableTPECancellation(repo, root.parent, root.name).raise_if_requested(point)

    context.cancellation_token = CancelAfterCard()
    return _checked_finalization_success(context)


def test_returned_finalization_cancellation_closes_without_retry(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = _published_selected_root(tmp_path)
    monkeypatch.setattr(supervision, "_finalization_worker", _cancel_finalization_after_card)
    with pytest.raises(CancellationRequested, match="cancel owned finalization"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    before, files = repo.get_run_with_order(root.name), _files(root)
    worker = before["run"]["tpe_finalization"]
    assert before["run"]["status"] == "running" and worker["phase"] == "canceled"
    assert worker["error_type"] == "CancellationRequested" and set(worker["partial_files"]) == {"card.json"}
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    assert receipt["worker_finalization"] == worker
    stop = supervision.inspect_finalization_stopped(repo, request, order)
    assert stop["exitcode"] == 0 and not stop["timed_out"]
    with pytest.raises(ValueError):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    cost, reused = supervision.settle_interrupted_finalization(repo, request, order)
    assert not reused and cost["phase"] == "canceled" and cost["error_type"] == "CancellationRequested"
    assert cost["elapsed_seconds"] == stop["elapsed_seconds_upper_bound"]
    assert cost["charged_seconds"] >= worker["charged_seconds"] and cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert _files(root) == files and supervision.settle_interrupted_finalization(repo, request, order) == (cost, True)
    final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="cancel owned finalization")
    assert not replayed and final["status"] == "canceled" and final["tpe_finalization"] == cost
    assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["phase"] == "canceled"
    assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="cancel owned finalization") == (final, True)
    for name in ("cancel-request.json", "tpe-finalization-exit.json", "tpe-completion/card.json"):
        path = root / name
        original = path.read_bytes()
        try:
            path.write_bytes(b"{}")
            damaged = _files(root)
            with pytest.raises(ValueError):
                inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
            assert repo.get_run(root.name) == final and _files(root) == damaged
        finally:
            path.write_bytes(original)
    observed = _files(root)
    for name, raw in files.items():
        if str(name).replace("\\", "/") != "status.json":
            assert observed[name] == raw
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "finalization-canceled"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
    assert repo.get_run(root.name) == final and _files(root) == observed


@pytest.fixture(scope="module")
def returned_finalization_canceled(tmp_path_factory):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder

    repo, root, order, request = _published_selected_root(tmp_path_factory.mktemp("returned-canceled-finalization"))
    owner = TPEFinalizationStopRecorder(repo, request, order)
    with pytest.raises(CancellationRequested, match="cancel owned finalization"):
        dispatch._execute(request, _cancel_finalization_after_card, owner,
                          owner.baseline["authorities"][-1]["run"]["tpe_publication_settlement"]["remaining_seconds"], None)
    assert owner.recorded
    return repo, root, order, request


@pytest.mark.parametrize("fault", ["missing", "reason", "scope", "timestamp", "receipt_missing",
                                   "receipt_reason", "failed_phase", "missing_response"])
def test_returned_finalization_canceled_proof_tampering_is_rejected(returned_finalization_canceled, fault):
    import hashlib

    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from dsnnml.service.tpe_journal import _bytes
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization_canceled
    before, files = repo.get_run_with_order(root.name), _files(root)
    path = root / "cancel-request.json"
    receipt_path = root / "tpe-finalization-exit.json"
    receipt = json.loads(receipt_path.read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    marker_path = stage / "recorded.json"
    response_path = stage / "response.json"
    originals = {item: item.read_bytes() for item in (path, receipt_path, marker_path, response_path)}
    value = json.loads(originals[path])
    try:
        if fault == "missing":
            path.unlink()
        elif fault in {"reason", "scope", "timestamp"}:
            if fault == "reason":
                value["reason"] = "different owner intent"
            elif fault == "scope":
                value["binding"]["run"]["job_id"] = "different-run"
            else:
                value["requested_at"] = "2026-11-15T00:00:00"  # No timezone.
            path.write_bytes(_bytes(value))
        elif fault == "missing_response":
            response_path.unlink()
        else:
            if fault == "receipt_missing":
                receipt.pop("cancellation_request")
            elif fault == "receipt_reason":
                value["reason"] = "changed request and receipt, not original response"
                path.write_bytes(_bytes(value))
                receipt["cancellation_request"] = value
            else:
                receipt["worker_finalization"]["phase"] = "failed"
                receipt["worker_finalization"]["error_type"] = "OSError"
            receipt_path.write_bytes(_bytes(receipt))
            marker = json.loads(originals[marker_path])
            marker["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            marker_path.write_bytes(_bytes(marker))  # Corrupt only this synthetic proof; never grant recovery.
        changed = _files(root)
        with pytest.raises((ValueError, OSError, NodeWorkerError)):
            settle_interrupted_finalization(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        for item, raw in originals.items():
            item.write_bytes(raw)
    assert _files(root) == files


@pytest.mark.parametrize("point", ["tpe_finalization_interrupted_binding_checked",
                                   "tpe_finalization_interruption_before_commit"])
def test_returned_finalization_canceled_request_is_rechecked(returned_finalization_canceled, point):
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization_canceled
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, calls = root / "cancel-request.json", []
    raw = path.read_bytes()

    class ChangeRequest:
        def raise_if_requested(self, current):
            if current == point:
                calls.append(current)
                path.write_bytes(b"{}")

    try:
        with pytest.raises(ValueError):
            settle_interrupted_finalization(repo, request, order, cancellation_token=ChangeRequest())
        assert calls == [point] and path.read_bytes() == b"{}"
        assert repo.get_run_with_order(root.name) == before
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


def test_returned_finalization_canceled_stop_rechecks_final_request(returned_finalization_canceled):
    from dsnnml.service.tpe_finalization_supervision import inspect_finalization_stopped
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization_canceled
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, calls = root / "cancel-request.json", []
    raw = path.read_bytes()

    class ChangeAtLastStopCheck:
        def raise_if_requested(self, point):
            if point == "tpe_finalization_stop_observation":
                calls.append(point)
                if len(calls) == 2:
                    path.write_bytes(b"{}")

    try:
        with pytest.raises(ValueError):
            inspect_finalization_stopped(repo, request, order, cancellation_token=ChangeAtLastStopCheck())
        assert len(calls) == 2 and path.read_bytes() == b"{}"
        assert repo.get_run_with_order(root.name) == before
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


def test_returned_finalization_failure_preserves_original_cost_and_recovers(tmp_path, monkeypatch):
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    repo, root, order, request = _published_selected_root(tmp_path)
    monkeypatch.setattr(supervision, "_finalization_worker", _fail_finalization_after_card)
    with pytest.raises(NodeWorkerError, match="owned finalization persistence failure"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    before, files = repo.get_run_with_order(root.name), _files(root)
    worker_cost = before["run"]["tpe_finalization"]
    assert before["run"]["status"] == "running" and worker_cost["phase"] == "failed"
    assert worker_cost["error_type"] == "OSError" and set(worker_cost["partial_files"]) == {"card.json"}
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    assert receipt["worker_finalization"] == worker_cost
    stopped = supervision.inspect_finalization_stopped(repo, request, order)
    assert stopped["exitcode"] == 0 and not stopped["timed_out"]
    with pytest.raises(ValueError):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    cost, reused = supervision.settle_interrupted_finalization(repo, request, order)
    assert not reused and cost["phase"] == "failed" and cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] >= worker_cost["charged_seconds"]
    assert cost["elapsed_seconds"] == stopped["elapsed_seconds_upper_bound"]
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert cost["partial_files"] == worker_cost["partial_files"]
    assert supervision.settle_interrupted_finalization(repo, request, order) == (cost, True)
    assert _files(root) == files  # Original worker accounting is preserved in the original receipt.
    final, reused = close_tpe_finalization_failure(repo, tmp_path, root.name, error="returned finalization failure")
    assert final["status"] == "failed" and not reused
    assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["charged_seconds"] == cost["charged_seconds"]
    _recover_selected_finalization(repo, root, cost)


@pytest.fixture(scope="module")
def returned_finalization(tmp_path_factory):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder

    repo, root, order, request = _published_selected_root(tmp_path_factory.mktemp("returned-finalization"))
    owner = TPEFinalizationStopRecorder(repo, request, order)
    with pytest.raises(NodeWorkerError, match="owned finalization persistence failure"):
        dispatch._execute(request, _fail_finalization_after_card, owner,
                          repo.get_run(root.name)["tpe_publication_settlement"]["remaining_seconds"], None)
    assert owner.recorded
    return repo, root, order, request


@pytest.mark.parametrize("fault", ["nan", "type", "source", "partial", "charged", "epochs", "canceled", "missing"])
def test_returned_finalization_resigned_worker_cost_is_still_rejected(returned_finalization, fault):
    import hashlib

    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    path = root / "tpe-finalization-exit.json"
    original = path.read_bytes()
    receipt = json.loads(original)
    marker = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"] / "recorded.json"
    original_marker = marker.read_bytes()
    worker = receipt["worker_finalization"]
    if fault == "nan":
        worker["elapsed_seconds"] = float("nan")
    elif fault == "type":
        worker["error_type"] = "ValueError"
    elif fault == "source":
        worker["before_run"]["job_id"] = "another-run"
    elif fault == "partial":
        worker["partial_files"]["card.json"] = "0" * 64
    elif fault == "charged":
        worker["charged_seconds"] -= 1
    elif fault == "epochs":
        worker["reserved_epochs"] = 0
    elif fault == "canceled":
        worker["phase"] = "canceled"
    else:
        receipt.pop("worker_finalization")
    try:
        # Negative-only corruption of this synthetic receipt, including its
        # digest marker: hashes alone must not authorize a false worker bill.
        raw = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
        path.write_bytes(raw)
        changed_marker = json.loads(original_marker)
        changed_marker["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
        marker.write_text(json.dumps(changed_marker, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        changed = _files(root)
        with pytest.raises(ValueError):
            settle_interrupted_finalization(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        path.write_bytes(original)
        marker.write_bytes(original_marker)
    assert _files(root) == files


@pytest.mark.parametrize("name", ["response.json", "recorded.json", "tpe-finalization-exit.json"])
def test_returned_finalization_missing_proof_is_not_reconstructed(returned_finalization, name):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    path = root / name if name.startswith("tpe-") else stage / name
    original = path.read_bytes()
    try:
        path.unlink()
        changed = _files(root)
        with pytest.raises((ValueError, OSError, NodeWorkerError)):
            settle_interrupted_finalization(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        path.write_bytes(original)
    assert _files(root) == files


@pytest.mark.parametrize("name", ["tpe-finalization-exit.json", "tpe-completion/card.json"])
def test_returned_finalization_settlement_rechecks_before_commit(returned_finalization, name):
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = returned_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, calls = root / name, []
    original = path.read_bytes()

    class ChangeBeforeCommit:
        def raise_if_requested(self, point):
            if point == "tpe_finalization_interruption_before_commit":
                calls.append(point)
                path.write_bytes(b"{}")

    try:
        with pytest.raises(ValueError):
            settle_interrupted_finalization(repo, request, order, cancellation_token=ChangeBeforeCommit())
        assert calls == ["tpe_finalization_interruption_before_commit"]
        assert repo.get_run_with_order(root.name) == before and path.read_bytes() == b"{}"
    finally:
        path.write_bytes(original)
    assert _files(root) == files


def _exit_during_finalization(context, target, occurrence):
    import os

    original = context.cancellation_token

    class ExitBeforeCommit:
        count = 0

        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == target:
                self.count += 1
                if self.count == occurrence:
                    os._exit(96)

    context.cancellation_token = ExitBeforeCommit()
    return _checked_finalization_success(context)


def _exit_before_finalization_commit(context):
    return _exit_during_finalization(context, "tpe_completion_before_commit", 1)


def _exit_after_finalization_card(context):
    return _exit_during_finalization(context, "tpe_completion_publish", 2)


def _exit_after_finalization_entry(context):
    return _exit_during_finalization(context, "tpe_completion_publish", 3)


@pytest.mark.parametrize("window", ["card", "entry", "transaction"])
def test_finalization_partial_exit_preserves_files_and_recovers_without_training(tmp_path, monkeypatch, window):
    import hashlib

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
        load_completed_tpe_run,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    repo, root, order, request = _published_selected_root(tmp_path)
    original, original_files = repo.get_run_with_order(root.name), _files(root)
    worker = {"card": _exit_after_finalization_card, "entry": _exit_after_finalization_entry,
              "transaction": _exit_before_finalization_commit}[window]
    monkeypatch.setattr(supervision, "_finalization_worker", worker)
    with pytest.raises(NodeWorkerError, match="exited"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    before, files = repo.get_run_with_order(root.name), _files(root)
    assert before["run"]["status"] == "running" and "tpe_completion" not in before["run"]
    assert before["run"]["tpe_finalization"]["phase"] == "finalizing"
    assert all(files[name] == raw for name, raw in original_files.items())
    directory = root / "tpe-completion"
    partial = {p.name: p.read_bytes() for p in directory.iterdir()}
    expected = {"card.json"}
    if window != "card":
        expected.add("entry.json")
    if window == "transaction":
        expected.add("run.json")
        assert json.loads(partial["run.json"])["status"] == "succeeded"  # File is not the committed Run.
    assert set(partial) == expected
    with pytest.raises(ValueError):
        load_completed_tpe_run(repo, tmp_path, root.name)
    with pytest.raises(ValueError):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
        response = client.get("/jobs/" + root.name)
        assert response.status_code == 200 and response.json()["status"] == "running"
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
        response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "uncommitted"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    stopped = supervision.inspect_finalization_stopped(repo, request, order)
    assert stopped["exitcode"] == 96 and not stopped["timed_out"]
    cost, replayed = supervision.settle_interrupted_finalization(repo, request, order)
    assert not replayed and cost["phase"] == "failed" and cost["files_may_exist"]
    assert cost["partial_files"] == {name: hashlib.sha256(raw).hexdigest() for name, raw in partial.items()}
    assert cost["elapsed_seconds"] == stopped["elapsed_seconds_upper_bound"]
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] > original["run"]["tpe_publication_settlement"]["charged_seconds"]
    assert supervision.settle_interrupted_finalization(repo, request, order) == (cost, True)
    assert _files(root) == files
    # The partial success-looking replica must remain bound after settlement.
    name = "run.json" if window == "transaction" else "entry.json" if window == "entry" else "card.json"
    path = directory / name
    try:
        path.write_bytes(b"{}")
        changed, settled = _files(root), repo.get_run_with_order(root.name)
        with pytest.raises(ValueError):
            close_tpe_finalization_failure(repo, tmp_path, root.name, error="transaction interrupted")
        assert _files(root) == changed and repo.get_run_with_order(root.name) == settled
        assert settled["run"]["status"] == "running"
    finally:
        path.write_bytes(partial[name])
    final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="transaction interrupted")
    assert final["status"] == "failed" and not replayed
    assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["charged_seconds"] == cost["charged_seconds"]
    assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="transaction interrupted") == (final, True)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == partial
    _recover_selected_finalization(repo, root, cost)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == partial


def _pause_during_finalization(context, target, occurrence):
    from tests.service.test_linux_tpe_owner_exit import _wait

    original = context.cancellation_token

    class WaitBeforeCommit:
        count = 0

        def raise_if_requested(self, point):
            if original is not None:
                original.raise_if_requested(point)
            if point == target:
                self.count += 1
                if self.count == occurrence:
                    _wait(context)

    context.cancellation_token = WaitBeforeCommit()
    return _checked_finalization_success(context)


def _pause_before_finalization_commit(context):
    return _pause_during_finalization(context, "tpe_completion_before_commit", 1)


def _pause_after_finalization_card(context):
    return _pause_during_finalization(context, "tpe_completion_publish", 2)


def _pause_after_finalization_entry(context):
    return _pause_during_finalization(context, "tpe_completion_publish", 3)


def _partial_finalization_owner(directory, window):
    from pathlib import Path

    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder

    repo, root, order, request = _published_selected_root(Path(directory))
    bill = repo.get_run(root.name)["tpe_publication_settlement"]
    worker = {"card": _pause_after_finalization_card, "entry": _pause_after_finalization_entry,
              "transaction": _pause_before_finalization_commit}[window]
    dispatch._execute(request, worker,
                      TPEFinalizationStopRecorder(repo, request, order), bill["remaining_seconds"], None)


@pytest.mark.parametrize("window", ["card", "entry", "transaction"])
def test_partial_finalization_service_exit_recovers_without_training(tmp_path, window):
    import hashlib
    import multiprocessing

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
        load_completed_tpe_run,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_owner_exit import _await
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    owner = multiprocessing.get_context("spawn").Process(target=_partial_finalization_owner, args=(str(tmp_path), window))
    owner.start()
    root = tmp_path / "run"
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=60)
        # Do not initialize a writing repository while the worker holds its uncommitted transaction.
        reader = ReadOnlyRunRepository(tmp_path / "control_plane.sqlite3")
        before, files = reader.get_run_with_order(root.name), _files(root)
        assert before["run"]["status"] == "running" and "tpe_completion" not in before["run"]
        assert before["run"]["tpe_finalization"]["phase"] == "finalizing"
        directory = root / "tpe-completion"
        partial = {p.name: p.read_bytes() for p in directory.iterdir()}
        expected = {"card.json"}
        if window != "card":
            expected.add("entry.json")
        if window == "transaction":
            expected.add("run.json")
            assert json.loads(partial["run.json"])["status"] == "succeeded"  # Not the committed authority.
        assert set(partial) == expected
        start = json.loads((root / "tpe-finalization-start.json").read_text())
        stage = root / ".linux-tpe-stages" / hashlib.sha256(encoded(start)).hexdigest()
        guardian = json.loads((stage / "binding.json").read_text())["guardian"]
        owner.kill()
        owner.join(5)
        assert not owner.is_alive() and owner.exitcode != 0
        _await(lambda: (stage / "recorded.json").exists() and
               observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")
        raw = json.loads((stage / "stopped.json").read_text())
        assert raw["reason"] == "owner_lost" and raw["tree"]["active_processes"] == 0
        assert raw["tree"]["exitcode"] != 0 and raw["response_sha256"] is None
        assert not (stage / "response.json").exists()
        repo = ProductionOrderRepository(tmp_path)
        assert repo.get_run_with_order(root.name) == before
        observed = _files(root)
        assert all(observed[name] == value for name, value in files.items())
        context = prepare_tpe_order(before["order"], root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        with pytest.raises(ValueError):
            load_completed_tpe_run(repo, tmp_path, root.name)
        with pytest.raises(ValueError):
            supervision.execute_owned_finalization(repo, tmp_path, root.name)
        with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "running"
            for endpoint in ("card", "model"):
                assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "owner-lost"})
            assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        assert repo.get_run_with_order(root.name) == before and _files(root) == observed
        # Loss of the original receipt must never be repaired from remaining loose files.
        receipt_path = root / "tpe-finalization-exit.json"
        receipt_raw = receipt_path.read_bytes()
        try:
            receipt_path.unlink()
            missing = _files(root)
            with pytest.raises((ValueError, OSError, NodeWorkerError)):
                supervision.settle_interrupted_finalization(repo, request, before["order"])
            assert repo.get_run_with_order(root.name) == before and _files(root) == missing
        finally:
            receipt_path.write_bytes(receipt_raw)
        stopped = supervision.inspect_finalization_stopped(repo, request, before["order"])
        cost, replayed = supervision.settle_interrupted_finalization(repo, request, before["order"])
        assert not replayed and cost["phase"] == "failed" and cost["error_type"] == "LinuxFinalizationInterrupted"
        assert cost["partial_files"] == {name: hashlib.sha256(value).hexdigest() for name, value in partial.items()}
        assert cost["elapsed_seconds"] == stopped["elapsed_seconds_upper_bound"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
        assert supervision.settle_interrupted_finalization(repo, request, before["order"]) == (cost, True)
        assert _files(root) == observed
        name = "run.json" if window == "transaction" else "entry.json" if window == "entry" else "card.json"
        path = directory / name
        settled = repo.get_run_with_order(root.name)
        try:
            path.write_bytes(b"{}")
            changed = _files(root)
            with pytest.raises(ValueError):
                close_tpe_finalization_failure(repo, tmp_path, root.name, error="changed partial file")
            assert repo.get_run_with_order(root.name) == settled and _files(root) == changed
        finally:
            path.write_bytes(partial[name])
        final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="service lost before commit")
        assert final["status"] == "failed" and not replayed
        assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["charged_seconds"] == cost["charged_seconds"]
        assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="service lost before commit") == (final, True)
        _recover_selected_finalization(repo, root, cost)
        assert {p.name: p.read_bytes() for p in directory.iterdir()} == partial
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _delivery_finalization_owner(directory, kind="delivery"):
    from pathlib import Path

    from dsnnml.service import tpe_finalization_supervision as supervision

    setup = _published_training_retry if kind == "training" else _published_delivery_retry
    repo, _, root = setup(Path(directory))
    # Test coordination only: this marker never enters Run or supervision authority.
    (Path(directory) / "delivery-target.json").write_text(json.dumps(root.name), encoding="utf-8")
    supervision._finalization_worker = _pause_before_finalization_commit
    supervision.execute_owned_finalization(repo, root.parent, root.name)


@pytest.mark.parametrize("kind", ["delivery", "training"])
def test_recovered_finalization_service_exit_before_commit_recovers_without_training(tmp_path, kind):
    import hashlib
    import multiprocessing

    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.app import create_app
    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_owner_exit import _await
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    owner = multiprocessing.get_context("spawn").Process(target=_delivery_finalization_owner, args=(str(tmp_path), kind))
    owner.start()
    marker = tmp_path / "delivery-target.json"
    try:
        # Root setup and recovery stay inside their existing 300-second order budget.
        # This wait observes both setup generations, not a new execution allowance.
        _await(lambda: marker.exists() or not owner.is_alive(), limit=300)
        assert marker.exists() and owner.is_alive()
        root = tmp_path / json.loads(marker.read_text(encoding="utf-8"))
        _await(lambda: (root / "worker-ready").exists() or not owner.is_alive(), limit=60)
        assert (root / "worker-ready").exists() and owner.is_alive()
        reader = ReadOnlyRunRepository(tmp_path / "control_plane.sqlite3")
        before = reader.get_run_with_order(root.name)
        source = tmp_path / before["run"]["source_job_id"]
        original, original_files = reader.get_run_with_order(source.name), _files(source)
        assert before["run"]["attempt"] == 2 and before["run"]["status"] == "running"
        assert before["run"]["tpe_finalization"]["phase"] == "finalizing"
        assert ("tpe_delivery_recovery" in before["run"]) == (kind == "delivery")
        directory = root / "tpe-completion"
        partial = {p.name: p.read_bytes() for p in directory.iterdir()}
        assert set(partial) == {"card.json", "entry.json", "run.json"}
        assert json.loads(partial["run.json"])["status"] == "succeeded"
        start = json.loads((root / "tpe-finalization-start.json").read_text())
        stage = root / ".linux-tpe-stages" / hashlib.sha256(encoded(start)).hexdigest()
        guardian = json.loads((stage / "binding.json").read_text())["guardian"]
        owner.kill()
        owner.join(5)
        assert not owner.is_alive() and owner.exitcode != 0
        _await(lambda: (stage / "recorded.json").exists() and
               observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")
        raw = json.loads((stage / "stopped.json").read_text())
        assert raw["reason"] == "owner_lost" and raw["tree"]["active_processes"] == 0
        assert raw["tree"]["exitcode"] != 0 and raw["response_sha256"] is None
        assert not (stage / "response.json").exists()
        repo = ProductionOrderRepository(tmp_path)
        assert repo.get_run_with_order(root.name) == before
        observed = _files(root)
        context = prepare_tpe_order(before["order"], root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "running"
            for endpoint in ("card", "model"):
                assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
            assert client.post("/cnn/tpe/jobs/" + root.name + "/retry",
                               json={"idempotency_key": "delivery-owner-lost"}).status_code == 409
        receipt = root / "tpe-finalization-exit.json"
        receipt_raw = receipt.read_bytes()
        try:
            receipt.unlink()
            missing = _files(root)
            with pytest.raises((ValueError, OSError, NodeWorkerError)):
                supervision.settle_interrupted_finalization(repo, request, before["order"])
            assert repo.get_run_with_order(root.name) == before and _files(root) == missing
        finally:
            receipt.write_bytes(receipt_raw)
        cost, reused = supervision.settle_interrupted_finalization(repo, request, before["order"])
        assert not reused and cost["phase"] == "failed" and cost["reserved_epochs"] == (3 if kind == "training" else 2)
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
        assert cost["charged_seconds"] > before["run"]["tpe_publication_settlement"]["charged_seconds"]
        assert supervision.settle_interrupted_finalization(repo, request, before["order"]) == (cost, True)
        assert _files(root) == observed
        final, reused = close_tpe_finalization_failure(repo, tmp_path, root.name, error="delivery service lost before commit")
        assert not reused and final["status"] == "failed"
        assert inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)["charged_seconds"] == cost["charged_seconds"]
        assert close_tpe_finalization_failure(repo, tmp_path, root.name,
            error="delivery service lost before commit") == (final, True)
        _recover_selected_finalization(repo, root, cost)
        assert {p.name: p.read_bytes() for p in directory.iterdir()} == partial
        assert repo.get_run_with_order(source.name) == original and _files(source) == original_files
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _pause_after_finalization_commit(context):
    from tests.service.test_linux_tpe_owner_exit import _wait

    _checked_finalization_success(context)
    _wait(context)


def _committed_finalization_owner(directory):
    from pathlib import Path

    from dsnnml.service import tpe_finalization_supervision as supervision

    repo, root, _, _ = _published_selected_root(Path(directory))
    supervision._finalization_worker = _pause_after_finalization_commit
    supervision.execute_owned_finalization(repo, root.parent, root.name)


def test_committed_finalization_service_exit_reloads_original_success(tmp_path):
    import hashlib
    import multiprocessing

    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_owner_exit import _await

    owner = multiprocessing.get_context("spawn").Process(target=_committed_finalization_owner, args=(str(tmp_path),))
    owner.start()
    root = tmp_path / "run"
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=60)
        repo = ProductionOrderRepository(tmp_path)
        before = repo.get_run_with_order(root.name)
        assert before["run"]["status"] == "succeeded"
        start = json.loads((root / "tpe-finalization-start.json").read_text())
        stage = root / ".linux-tpe-stages" / hashlib.sha256(encoded(start)).hexdigest()
        guardian = json.loads((stage / "binding.json").read_text())["guardian"]
        with pytest.raises((ValueError, OSError)):
            execute_owned_finalization(repo, tmp_path, root.name)
        owner.kill()
        owner.join(5)
        assert not owner.is_alive() and owner.exitcode != 0
        _await(lambda: (stage / "recorded.json").exists() and
               observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")
        raw = json.loads((stage / "stopped.json").read_text())
        assert raw["reason"] == "owner_lost" and raw["tree"]["active_processes"] == 0
        assert repo.get_run_with_order(root.name) == before
        files = _files(root)
        result = execute_owned_finalization(repo, tmp_path, root.name)
        assert result["run"] == before["run"] and result["already_completed"]
        assert not result["response_observed"] and result["stopped"]["exitcode"] != 0
        budget = result["supervised_budget"]
        assert budget["reserved_epochs"] == 2
        assert budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(300)
        assert budget["charged_seconds"] >= before["run"]["tpe_finalization"]["charged_seconds"]
        assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
        assert execute_owned_finalization(repo, tmp_path, root.name) == result
        with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "succeeded"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "already-completed"})
            assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        assert repo.get_run_with_order(root.name) == before and _files(root) == files
        assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def test_committed_finalization_response_loss_reloads_without_dispatch(tmp_path, monkeypatch):
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.node_worker import NodeWorkerError
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = _published_selected_root(tmp_path)
    source, source_files = repo.get_run_with_order(root.name), _files(root)
    monkeypatch.setattr(supervision, "_finalization_worker", _exit_after_finalization_commit)
    with pytest.raises(NodeWorkerError, match="exited"):
        supervision.execute_owned_finalization(repo, tmp_path, root.name)
    before, files = repo.get_run_with_order(root.name), _files(root)
    assert before["run"]["status"] == "succeeded"
    assert all(files[name] == raw for name, raw in source_files.items())
    result = supervision.execute_owned_finalization(repo, tmp_path, root.name)
    assert result["already_completed"] and not result["response_observed"]
    assert result["run"] == before["run"]
    assert result["stopped"]["exitcode"] == 95
    budget = result["supervised_budget"]
    assert budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(300)
    assert budget["reserved_epochs"] == 2
    assert budget["charged_seconds"] >= before["run"]["tpe_finalization"]["charged_seconds"]
    assert budget["charged_seconds"] > source["run"]["tpe_publication_settlement"]["charged_seconds"]
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    assert supervision.execute_owned_finalization(repo, tmp_path, root.name) == result
    assert repo.get_run_with_order(root.name) == before and _files(root) == files
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    with pytest.raises(ValueError):
        supervision.settle_interrupted_finalization(repo, request, order)


def test_owned_finalization_success_reloads_without_rewriting_completed_run(tmp_path, monkeypatch):
    from dsnnml.service import tpe_finalization_supervision as supervision
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = _published_selected_root(tmp_path)
    source, files = repo.get_run(root.name), _files(root)
    monkeypatch.setattr(supervision, "_finalization_worker", _checked_finalization_success)
    result = execute_owned_finalization(repo, tmp_path, root.name)
    assert result["run"]["status"] == "succeeded" and not result["already_completed"]
    assert result["response_observed"]
    budget = result["supervised_budget"]
    assert budget["charged_seconds"] + budget["remaining_seconds"] == pytest.approx(300)
    assert budget["reserved_epochs"] == 2
    assert budget["charged_seconds"] >= result["run"]["tpe_finalization"]["charged_seconds"]
    assert budget["charged_seconds"] > source["tpe_publication_settlement"]["charged_seconds"]
    assert budget["time_scope"] == "through_original_finalization_stop"
    assert not budget["run_cost_rewritten"] and not budget["recovery_authorized"]
    before, observed = repo.get_run_with_order(root.name), _files(root)
    for name, raw in files.items():
        assert observed[name] == raw
    assert result["run"] == before["run"]
    replay = execute_owned_finalization(repo, tmp_path, root.name)
    assert replay == {**result, "already_completed": True}
    assert repo.get_run_with_order(root.name) == before and _files(root) == observed
    assert len(list((root / ".linux-tpe-stages").iterdir())) == 5
    # Success is never eligible for failed-source accounting or retraining.
    with pytest.raises(ValueError):
        supervision.settle_interrupted_finalization(repo, request, order)


@pytest.fixture(scope="module", params=[False, True], ids=["returned", "response_lost"])
def completed_finalization(tmp_path_factory, request):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import (
        TPEFinalizationStopRecorder,
        execute_owned_finalization,
    )

    repo, root, order, invocation = _published_selected_root(tmp_path_factory.mktemp("completed"))
    owner = TPEFinalizationStopRecorder(repo, invocation, order)
    seconds = repo.get_run(root.name)["tpe_publication_settlement"]["remaining_seconds"]
    if request.param:
        with pytest.raises(NodeWorkerError, match="exited"):
            dispatch._execute(invocation, _exit_after_finalization_commit, owner, seconds, None)
    else:
        dispatch._execute(invocation, _checked_finalization_success, owner, seconds, None)
    result = execute_owned_finalization(repo, root.parent, root.name)
    assert result["already_completed"] and result["response_observed"] is not request.param
    return repo, root, result


@pytest.mark.parametrize("target,missing", [
    ("tpe-finalization-baseline.json", False), ("tpe-finalization-start.json", True),
    ("tpe-finalization-exit.json", False), ("recorded.json", True),
    ("stopped.json", False), ("response.json", False),
    ("tpe-completion/entry.json", False), ("tpe-completion/run.json", True),
    ("tpe-completion/card.json", False), ("card.json", False), ("model.onnx", False),
])
def test_completed_finalization_rejects_missing_or_changed_proof_readonly(completed_finalization, target, missing):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, _ = completed_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    path = stage / target if target in {"recorded.json", "stopped.json", "response.json"} else root / target
    if target == "model.onnx":
        paths = list(root.rglob("*.onnx"))
        assert paths
        path = paths[0]
    original = path.read_bytes() if path.exists() else None
    try:
        if missing:
            path.unlink()
        else:
            path.write_bytes(b"{}")
        changed = _files(root)
        with pytest.raises((ValueError, OSError, NodeWorkerError)):
            execute_owned_finalization(repo, root.parent, root.name)
        assert repo.get_run_with_order(root.name) == before and _files(root) == changed
    finally:
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)
    assert _files(root) == files


def test_completed_finalization_rejects_changed_run_without_repair(completed_finalization):
    from dsnnml.service.order_repository import OrderConflictError
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, _ = completed_finalization
    before, files = repo.get_run(root.name), _files(root)
    changed = {**before, "finished_at": "2026-11-15T01:02:03+08:00"}
    assert changed != before
    with pytest.raises(OrderConflictError, match="immutable"):
        repo.upsert_run(changed)
    assert repo.get_run(root.name) == before
    try:
        # Simulate storage corruption below the ordinary immutable status
        # writer, only in this test-owned database; never relax its protection.
        with repo._connect() as connection:
            repo._upsert_run(connection, changed)
        with pytest.raises(ValueError):
            execute_owned_finalization(repo, root.parent, root.name)
        assert repo.get_run(root.name) == changed and _files(root) == files
    finally:
        with repo._connect() as connection:
            repo._upsert_run(connection, before)


@pytest.mark.parametrize("target", ["tpe-finalization-exit.json", "tpe-completion/card.json"])
def test_completed_finalization_rechecks_mutation_during_full_history(completed_finalization, target):
    from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, _ = completed_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    path, calls = root / target, []
    original = path.read_bytes()

    class ChangeDuringHistory:
        def raise_if_requested(self, point):
            if point == "tpe_delivery_audit_snapshot" and not calls:
                calls.append(point)
                path.write_bytes(b"{}")

    try:
        with pytest.raises(ValueError):
            execute_owned_finalization(repo, root.parent, root.name, cancellation_token=ChangeDuringHistory())
        assert calls == ["tpe_delivery_audit_snapshot"]
        assert repo.get_run_with_order(root.name) == before and path.read_bytes() == b"{}"
    finally:
        path.write_bytes(original)
    assert _files(root) == files


@pytest.fixture(scope="module")
def stopped_finalization(tmp_path_factory):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request = _published_selected_root(tmp_path_factory.mktemp("finalization"))
    original, files = repo.get_run_with_order(root.name), _files(root)
    owner = TPEFinalizationStopRecorder(repo, request, order)
    bill = original["run"]["tpe_publication_settlement"]
    with pytest.raises(NodeWorkerError, match="exited"):
        dispatch._execute(request, _exit_after_finalization_claim, owner, bill["remaining_seconds"], None)
    assert owner.recorded
    return repo, root, order, request, original, files


def test_finalization_hard_exit_has_original_stop_but_no_recovery_grant(stopped_finalization):
    from dsnnml.service.tpe_completion import close_tpe_finalization_failure, complete_tpe_run
    from dsnnml.service.tpe_finalization_supervision import inspect_finalization_stopped
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, original, files = stopped_finalization
    bill = original["run"]["tpe_publication_settlement"]
    report = inspect_finalization_stopped(repo, request, order)
    assert report["exitcode"] == 94 and not report["timed_out"]
    assert report["elapsed_seconds_upper_bound"] > 0
    assert report["charged_seconds_upper_bound"] > bill["charged_seconds"]
    assert report["charged_seconds_upper_bound"] + report["remaining_seconds_lower_bound"] == pytest.approx(300)
    assert report["reserved_epochs"] == 2
    assert not any(report[key] for key in ("settlement_performed", "recovery_authorized", "run_success_authorized"))
    current = repo.get_run_with_order(root.name)
    assert current["run"]["status"] == "running"
    assert current["run"]["tpe_finalization"]["phase"] == "finalizing"
    assert current["run"]["tpe_finalization"]["before_run"] == original["run"]
    assert not (root / "tpe-completion").exists()
    observed = _files(root)
    for name, raw in files.items():
        assert observed[name] == raw
    with pytest.raises(ValueError):
        close_tpe_finalization_failure(repo, root.parent, root.name, error="not yet settled")
    with pytest.raises(ValueError):
        complete_tpe_run(repo, root.parent, root.name)
    assert inspect_finalization_stopped(repo, request, order) == report
    assert repo.get_run_with_order(root.name) == current and _files(root) == observed


@pytest.mark.parametrize("fault", ["baseline_shape", "baseline_run", "baseline_budget", "start", "receipt", "raw_stop", "marker"])
def test_finalization_stop_rejects_changed_evidence_readonly(stopped_finalization, fault):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_finalization_supervision import inspect_finalization_stopped
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    expected = inspect_finalization_stopped(repo, request, order)
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    stage = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"]
    path = (stage / ("stopped.json" if fault == "raw_stop" else "recorded.json")
            if fault in {"raw_stop", "marker"} else
            root / ("tpe-finalization-" + ("baseline" if fault.startswith("baseline") else
                                          "exit" if fault == "receipt" else "start") + ".json"))
    raw = path.read_bytes()
    changed = json.loads(raw)
    if fault == "baseline_shape":
        changed["authorities"][-1] = None
    elif fault == "baseline_run":
        changed["authorities"][-1]["run"] = None
    elif fault == "baseline_budget":
        changed["authorities"][-1]["run"]["tpe_publication_settlement"]["remaining_seconds"] += 1
    elif fault == "start":
        changed["baseline_sha256"] = "0" * 64
    elif fault == "receipt":
        changed["stopped"]["elapsed_seconds"] = 0
    elif fault == "raw_stop":
        changed["tree"]["active_processes"] = 1
    else:
        changed["receipt_sha256"] = "0" * 64
    try:
        path.write_text(json.dumps(changed), encoding="utf-8")
        mutated = _files(root)
        with pytest.raises((ValueError, NodeWorkerError)):
            inspect_finalization_stopped(repo, request, order)
        assert repo.get_run_with_order(root.name) == before and _files(root) == mutated
    finally:
        # Restore only this synthetic fault; never rewrite an actual task.
        path.write_bytes(raw)
    assert _files(root) == files and inspect_finalization_stopped(repo, request, order) == expected


@pytest.mark.parametrize("name", ["tpe-finalization-baseline.json", "tpe-finalization-start.json", "tpe-finalization-exit.json", "recorded.json"])
def test_finalization_stop_does_not_reconstruct_missing_proof(stopped_finalization, name):
    from dsnnml.service.tpe_finalization_supervision import inspect_finalization_stopped
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    path = (root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"] / name
            if name == "recorded.json" else root / name)
    raw = path.read_bytes()
    try:
        path.unlink()
        with pytest.raises((ValueError, OSError)):
            inspect_finalization_stopped(repo, request, order)
        assert not path.exists() and repo.get_run_with_order(root.name) == before
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


def test_finalization_stop_rechecks_authority_and_cannot_rearm(stopped_finalization):
    from dsnnml.service.tpe_finalization_supervision import (
        TPEFinalizationStopRecorder,
        inspect_finalization_stopped,
    )
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(ValueError):
        TPEFinalizationStopRecorder(repo, request, order)

    class ChangeAtExit:
        count = 0

        def raise_if_requested(self, point):
            if point == "tpe_finalization_stop_observation":
                self.count += 1
                if self.count == 2:
                    repo.upsert_run({**before["run"], "error": "synthetic authority change"})

    try:
        with pytest.raises(ValueError):
            inspect_finalization_stopped(repo, request, order, cancellation_token=ChangeAtExit())
        assert repo.get_run(root.name)["error"] == "synthetic authority change"
    finally:
        repo.upsert_run(before["run"])
    assert repo.get_run_with_order(root.name) == before and _files(root) == files


def _pause_after_finalization_claim(context):
    import torch

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_completion import complete_tpe_run
    from tests.service.test_linux_tpe_owner_exit import _wait

    def forbidden(*args, **kwargs):
        raise AssertionError("finalization must not train or export")

    torch.optim.Adam.step = torch.optim.SGD.step = torch.onnx.export = forbidden

    class PauseAfterClaim:
        def raise_if_requested(self, point):
            if point == "tpe_completion_evidence":
                _wait(context)

    root = context.runtime.local_workspace()
    complete_tpe_run(ProductionOrderRepository(root.parent), root.parent, root.name,
                     cancellation_token=PauseAfterClaim())


def _finalization_owner(directory):
    from pathlib import Path

    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder

    repo, root, order, request = _published_selected_root(Path(directory))
    bill = repo.get_run(root.name)["tpe_publication_settlement"]
    dispatch._execute(request, _pause_after_finalization_claim,
                      TPEFinalizationStopRecorder(repo, request, order), bill["remaining_seconds"], None)


@pytest.mark.parametrize("recover", [False, True])
def test_finalization_original_guardian_survives_service_exit_http_stays_fenced(tmp_path, recover):
    import hashlib
    import multiprocessing

    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.linux_search_supervision import encoded
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_completion import close_tpe_finalization_failure
    from dsnnml.service.tpe_finalization_supervision import inspect_finalization_stopped
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_owner_exit import _await

    owner = multiprocessing.get_context("spawn").Process(target=_finalization_owner, args=(str(tmp_path),))
    owner.start()
    root = tmp_path / "run"
    try:
        _await(lambda: (root / "worker-ready").exists(), limit=60)
        repo = ProductionOrderRepository(tmp_path)
        before, files = repo.get_run_with_order(root.name), _files(root)
        assert before["run"]["tpe_finalization"]["phase"] == "finalizing"
        start = json.loads((root / "tpe-finalization-start.json").read_text())
        stage = root / ".linux-tpe-stages" / hashlib.sha256(encoded(start)).hexdigest()
        guardian = json.loads((stage / "binding.json").read_text())["guardian"]
        owner.kill()
        owner.join(5)
        assert not owner.is_alive() and owner.exitcode != 0
        _await(lambda: (stage / "recorded.json").exists() and
               observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped")
        raw = json.loads((stage / "stopped.json").read_text())
        assert raw["reason"] == "owner_lost" and raw["tree"]["active_processes"] == 0
        context = prepare_tpe_order(before["order"], root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        proof = inspect_finalization_stopped(repo, request, before["order"])
        assert proof["exitcode"] != 0 and not proof["timed_out"]
        assert proof["charged_seconds_upper_bound"] + proof["remaining_seconds_lower_bound"] == pytest.approx(300)
        assert proof["reserved_epochs"] == 2 and proof["recovery_authorized"] is False
        with pytest.raises(ValueError):
            close_tpe_finalization_failure(repo, tmp_path, root.name, error="original stop is not settled")
        observed = _files(root)
        assert all(observed[name] == value for name, value in files.items())
        with TestClient(create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=True)) as client:
            response = client.get("/jobs/" + root.name)
            assert response.status_code == 200 and response.json()["status"] == "running"
            response = client.post("/cnn/tpe/jobs/" + root.name + "/retry", json={"idempotency_key": "unsettled-stop"})
            assert response.status_code == 409 and response.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
            for endpoint in ("card", "model"):
                assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
        assert repo.get_run_with_order(root.name) == before and _files(root) == observed
        assert inspect_finalization_stopped(repo, request, before["order"]) == proof
        if recover:
            from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
            from tests.service.test_linux_tpe_selection_supervision import (
                _recover_selected_finalization,
            )

            cost, replayed = settle_interrupted_finalization(repo, request, before["order"])
            assert not replayed and cost["elapsed_seconds"] == proof["elapsed_seconds_upper_bound"]
            final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="original service exited")
            assert final["status"] == "failed" and not replayed
            _recover_selected_finalization(repo, root, cost)
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


@pytest.mark.parametrize("target", ["tpe-finalization-exit.json", "card.json"])
def test_interruption_observation_rechecks_after_last_cancellation_hook(stopped_finalization, target):
    from dsnnml.service.tpe_finalization_supervision import inspect_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    path = root / target
    raw = path.read_bytes()

    class MutateAtExit:
        count = 0

        def raise_if_requested(self, point):
            if point == "tpe_finalization_interrupted_binding_checked":
                self.count += 1
                if self.count == 2:
                    path.write_text("{}", encoding="utf-8")

    try:
        with pytest.raises(ValueError):
            inspect_interrupted_finalization(repo, request, order, cancellation_token=MutateAtExit())
        assert repo.get_run_with_order(root.name) == before
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


@pytest.mark.parametrize("target", ["tpe-finalization-exit.json", "tpe-finalization-baseline.json", "card.json"])
def test_interruption_settlement_rolls_back_late_file_change(stopped_finalization, target):
    from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
    from tests.service.test_cnn_progress_inspection import _files

    repo, root, order, request, _, _ = stopped_finalization
    before, files = repo.get_run_with_order(root.name), _files(root)
    path = root / target
    raw = path.read_bytes()
    calls = []

    class ChangeBeforeCommit:
        def raise_if_requested(self, point):
            if point == "tpe_finalization_interruption_before_commit":
                calls.append(point)
                path.write_text("{}", encoding="utf-8")

    try:
        with pytest.raises(ValueError):
            settle_interrupted_finalization(repo, request, order, cancellation_token=ChangeBeforeCommit())
        assert calls == ["tpe_finalization_interruption_before_commit"]
        assert repo.get_run_with_order(root.name) == before
        assert path.read_bytes() == b"{}"  # No repair or cleanup of failing evidence.
    finally:
        path.write_bytes(raw)
    assert _files(root) == files


def _owned(tmp_path):
    repo, root = _setup(tmp_path)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)
    owner = TPERegisteredRootStopRecorder(repo, request, order)
    return repo, root, order, request, owner


def test_finalization_hard_exit_settles_closes_and_recovers_without_training(tmp_path):
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.tpe_completion import (
        close_tpe_finalization_failure,
        inspect_closed_tpe_finalization_failure,
    )
    from dsnnml.service.tpe_finalization_supervision import (
        TPEFinalizationStopRecorder,
        inspect_interrupted_finalization,
        settle_interrupted_finalization,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_linux_tpe_selection_supervision import _recover_selected_finalization

    repo, root, order, request = _published_selected_root(tmp_path)
    original, files = repo.get_run_with_order(root.name), _files(root)
    owner = TPEFinalizationStopRecorder(repo, request, order)
    with pytest.raises(NodeWorkerError, match="exited"):
        dispatch._execute(request, _exit_after_finalization_claim, owner,
                          original["run"]["tpe_publication_settlement"]["remaining_seconds"], None)
    observed = _files(root)
    proposed = inspect_interrupted_finalization(repo, request, order)
    assert not proposed["settlement_performed"] and not proposed["recovery_authorized"]
    assert _files(root) == observed
    cost, reused = settle_interrupted_finalization(repo, request, order)
    assert not reused and cost == proposed["finalization"]
    assert cost["phase"] == "failed" and cost["reserved_epochs"] == 2
    assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(300)
    assert cost["charged_seconds"] > original["run"]["tpe_publication_settlement"]["charged_seconds"]
    assert cost["error_type"] == "LinuxFinalizationInterrupted" and cost["run_success_authorized"] is False
    assert repo.get_run(root.name) == {**original["run"], "tpe_finalization": cost}
    assert _files(root) == observed  # Accounting changes only the protected Run.
    assert settle_interrupted_finalization(repo, request, order) == (cost, True)
    assert inspect_interrupted_finalization(repo, request, order)["settlement_performed"]
    final, replayed = close_tpe_finalization_failure(repo, tmp_path, root.name, error="original finalizer exited")
    assert final["status"] == "failed" and not replayed
    closed = inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    assert closed["charged_seconds"] == cost["charged_seconds"]
    assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="original finalizer exited") == (final, True)
    for name, value in files.items():
        if str(name).replace("\\", "/") != "status.json":
            assert _files(root)[name] == value
    # Re-reading a closed cost must still require its original guardian marker.
    receipt = json.loads((root / "tpe-finalization-exit.json").read_text())
    marker = root / ".linux-tpe-stages" / receipt["stopped"]["linux"]["binding_sha256"] / "recorded.json"
    raw = marker.read_bytes()
    try:
        marker.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            inspect_closed_tpe_finalization_failure(repo, tmp_path, root.name)
    finally:
        marker.write_bytes(raw)
    _recover_selected_finalization(repo, root, cost)


@pytest.mark.parametrize("fault", ["binding", "elapsed", "tree", "raw", "missing", "unbound"])
def test_tampered_or_unbound_stop_cannot_enter_settlement(tmp_path, fault):
    _, root, order, request, owner = _owned(tmp_path)
    dispatch._execute(request, _success, owner, 30, None)
    assert owner.recorded
    info = inspect_tpe_stopped(request, order)
    assert info["recovery_authorized"] is False
    value = json.loads((root / "tpe-supervised-exit.json").read_text())["stopped"]
    directory = root / ".linux-tpe-stages" / value["linux"]["binding_sha256"]
    if fault == "binding":
        value["linux"]["binding_sha256"] = "0" * 64
    elif fault == "elapsed":
        value["elapsed_seconds"] = 0
    elif fault == "tree":
        value["tree"]["active_processes"] = 1
    elif fault == "raw":
        data = json.loads((directory / "launch.json").read_text())
        data["deadline_ns"] += 1
        (directory / "launch.json").write_text(json.dumps(data))
    elif fault == "missing":
        (directory / "stopped.json").unlink()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        if fault == "unbound":
            _validate_stop(value)
        else:
            _validate_stop(value, binding=owner.binding, root=root)


def _lose_authority(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run(root.name)
    repository.upsert_run({**before, "status": "failed", "error": "owned test authority change"})
    return NodeExecutionResult()


def test_late_terminal_authority_refuses_receipt_without_removing_raw_proof(tmp_path):
    repo, root, _, request, owner = _owned(tmp_path)
    from dsnnml.service.node_worker import NodeWorkerError
    with pytest.raises(NodeWorkerError, match="guardian failed"):
        dispatch._execute(request, _lose_authority, owner, 30, None)
    assert repo.get_run(root.name)["status"] == "failed"
    assert not owner.recorded and not (root / "tpe-supervised-exit.json").exists()
    assert list((root / ".linux-tpe-stages").glob("*/stopped.json"))


def test_changed_ancestor_refuses_record_transaction(tmp_path):
    # The same transactional capture used by delivery verifies every ancestor;
    # an invalid root authority must fail before any node is released.
    repo, root, _, request, owner = _owned(tmp_path)
    before = copy.deepcopy(repo.get_run(root.name))
    repo.upsert_run({**before, "attempt": 2, "source_job_id": "missing"})
    with pytest.raises(ValueError):
        dispatch._execute(request, _success, owner, 30, None)
    assert not owner.armed and not owner.recorded
    assert not list((root / ".linux-tpe-stages").glob("*/binding.json"))


@pytest.mark.parametrize("field", ["boot_id", "pid_namespace"])
def test_proof_from_different_boot_or_namespace_is_refused(tmp_path, monkeypatch, field):
    from dsnnml.service import pod_process_identity as identity
    _, root, order, request, owner = _owned(tmp_path)
    dispatch._execute(request, _success, owner, 30, None)
    scope = identity._local_scope()
    changed = {**scope, field: "00000000-0000-0000-0000-000000000000" if field == "boot_id"
               else scope[field] + 1}
    monkeypatch.setattr(identity, "_local_scope", lambda: changed)
    with pytest.raises(ValueError, match="scope"):
        inspect_tpe_stopped(request, order)
