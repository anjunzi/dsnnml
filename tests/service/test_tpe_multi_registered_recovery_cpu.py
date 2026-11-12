"""New vector admission through owned recovery and existing HTTP observation.

No public vector POST is implied. Delivery workers reject optimizer updates;
all proofs, data observations and artifacts come from actual CPU execution.
"""

import os
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_admission import submit_multi
from dsnnml.service.tpe_completion import load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_manager import enqueue_registered_multi_retry
from dsnnml.service.tpe_multi_retry_admission import register_multi_retry
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.service.test_tpe_multi_delivery_dispatch_failures import _stage_fault
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_root_dispatch_failures import (
    _export_failure,
    _publication_failure,
)
from tests.training.test_tpe_multi_objective_replay import specification


def _completed_resume(context):
    # The interrupted parent saved the last epoch. Reconstruct its terminal
    # search evidence without performing another optimizer update or export.
    return recovery_helpers._guard(training_dispatch._training_worker, context)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
def test_registered_publication_recovery_delivers_without_retraining_and_preserves_parent(tmp_path, monkeypatch):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo = ProductionOrderRepository(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            root, reused = submit_multi(manager, order, idempotency_key="publication-root", allowed_roots=[tmp_path])
            assert not reused
            _wait(manager, root["job_id"])
        parent_root = tmp_path / root["job_id"]
        parent = _assert_http(client, manager, repo, parent_root, "failed")
        bill = parent["tpe_publication_settlement"]
        assert bill["phase"] == "failed" and bill["reserved_epochs"] == 2
        assert (parent_root / "onnx/blackbox_step.onnx").read_bytes() == b"test collision, must not overwrite"
        parent_files = _files(parent_root)
        pending, reused = register_multi_retry(manager, root["job_id"], idempotency_key="deliver-next",
                                               allowed_roots=[tmp_path])
        assert not reused and pending["status"] == "pending" and pending["attempt"] == 2
        assert not (tmp_path / pending["job_id"]).exists()
        with monkeypatch.context() as patch:
            for stage in ("verification", "preparation", "export", "publication"):
                worker = getattr(recovery_helpers, {"verification": "_verify", "preparation": "_prepare",
                                                   "export": "_export", "publication": "_publish"}[stage])
                patch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
            enqueue_registered_multi_retry(manager, pending["job_id"])
            _wait(manager, pending["job_id"])
        final = _assert_http(client, manager, repo, tmp_path / pending["job_id"], "succeeded")
        assert final["tpe_finalization"]["reserved_epochs"] == 2
        assert final["tpe_finalization"]["charged_seconds"] > bill["charged_seconds"]
        assert final["source_job_id"] == parent["job_id"] == final["root_job_id"]
        assert register_multi_retry(manager, parent["job_id"], idempotency_key="deliver-next",
                                    allowed_roots=[tmp_path]) == (final, True)
        assert manager.get(parent["job_id"]) == parent and _files(parent_root) == parent_files
        assert len(manager.list()) == 2
        assert not manager._futures and not manager._cancel_tokens


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
def test_registered_training_interruption_preserves_completed_progress_and_replay_credit(tmp_path, monkeypatch):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo = ProductionOrderRepository(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_search_worker", partial(_stop, completed=False))
            root, _ = submit_multi(manager, order, idempotency_key="partial-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        root = _assert_http(client, manager, repo, tmp_path / root["job_id"], "failed")
        originals = {root["job_id"]: (root, _files(tmp_path / root["job_id"]))}
        second, _ = register_multi_retry(manager, root["job_id"], idempotency_key="partial-second",
                                         allowed_roots=[tmp_path])
        with monkeypatch.context() as patch:
            patch.setattr(training_dispatch, "_training_worker", partial(_incomplete, mode="interrupted"))
            enqueue_registered_multi_retry(manager, second["job_id"])
            _wait(manager, second["job_id"])
        second = _assert_http(client, manager, repo, tmp_path / second["job_id"], "failed")
        bill = second["tpe_supervised_settlement"]
        assert bill["phase"] == "interrupted" and bill["reserved_epochs"] == 3
        originals[second["job_id"]] = (second, _files(tmp_path / second["job_id"]))
        third, reused = register_multi_retry(manager, second["job_id"], idempotency_key="partial-third",
                                              allowed_roots=[tmp_path])
        assert not reused and third["status"] == "pending" and third["attempt"] == 3
        for stage, worker in (("verification", training_helpers._verify), ("preparation", training_helpers._prepare),
                              ("training", _completed_resume), ("export", training_helpers._export),
                              ("publication", training_helpers._publish)):
            monkeypatch.setattr(training_dispatch, "_" + stage + "_worker", worker)
        enqueue_registered_multi_retry(manager, third["job_id"])
        _wait(manager, third["job_id"])
        final = _assert_http(client, manager, repo, tmp_path / third["job_id"], "succeeded")
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 3 and cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(
            bill["charged_seconds"] + bill["remaining_seconds"])
        assert final["source_job_id"] == second["job_id"] and final["root_job_id"] == root["job_id"]

        @audit_scope
        def guarded_observation():
            assert load_completed_multi_tpe_run(repo, tmp_path, third["job_id"])["run"] == final
            canceled = CancellationToken()
            canceled.request("cancel cached proof observation")
            with pytest.raises(CancellationRequested):
                load_completed_multi_tpe_run(repo, tmp_path, third["job_id"], cancellation_token=canceled)
            assert load_completed_multi_tpe_run(repo, tmp_path, third["job_id"])["run"] == final
            # Alter only this test's ancestor bytes without changing parsed
            # JSON. A warm proof must still reject the changed complete tree.
            path = tmp_path / root["job_id"] / "order.json"
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            try:
                with pytest.raises(ValueError, match="changed|differs"):
                    load_completed_multi_tpe_run(repo, tmp_path, third["job_id"])
            finally:
                path.write_bytes(original)

        guarded_observation()
        assert load_completed_multi_tpe_run(repo, tmp_path, third["job_id"])["run"] == final
        for name, (record, files) in originals.items():
            assert manager.get(name) == record and _files(tmp_path / name) == files
        assert len(manager.list()) == 3 and not manager._futures and not manager._cancel_tokens


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
@pytest.mark.parametrize("finalization_failure", [False, True])
def test_registered_delivery_recovers_after_import_failure_with_all_ancestors(tmp_path, monkeypatch, finalization_failure):
    class FailAfterFinalProof(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            super().raise_if_requested(safe_point)
            if safe_point == "tpe_completion_evidence_checked":
                raise OSError("test finalization failure after actual vector proof")

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo = ProductionOrderRepository(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_export_worker", _export_failure)
            root, _ = submit_multi(manager, order, idempotency_key="export-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        root = _assert_http(client, manager, repo, tmp_path / root["job_id"], "failed")
        originals = {root["job_id"]: (root, _files(tmp_path / root["job_id"]))}
        second, _ = register_multi_retry(manager, root["job_id"], idempotency_key="import-second",
                                         allowed_roots=[tmp_path])
        with monkeypatch.context() as patch:
            patch.setattr(recovery_dispatch, "_preparation_worker", partial(_stage_fault, stage="preparation"))
            enqueue_registered_multi_retry(manager, second["job_id"])
            _wait(manager, second["job_id"])
        second = _assert_http(client, manager, repo, tmp_path / second["job_id"], "failed")
        bill = second["tpe_preparation_settlement"]
        assert bill["phase"] == "interrupted" and bill["reserved_epochs"] == 2
        assert bill["charged_seconds"] > root["tpe_export_settlement"]["charged_seconds"]
        assert list((tmp_path / second["job_id"] / "tpe-delivery-recovery").rglob("*.pt"))
        originals[second["job_id"]] = (second, _files(tmp_path / second["job_id"]))

    # Restart between generations; use actual admission, never reserve directly.
    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        manager = client.app.state.manager
        assert not manager._futures
        third, reused = register_multi_retry(manager, second["job_id"], idempotency_key="third",
                                              allowed_roots=[tmp_path])
        assert not reused and third["attempt"] == 3 and third["status"] == "pending"
        for stage, worker in (("verification", recovery_helpers._verify), ("preparation", recovery_helpers._prepare),
                              ("export", recovery_helpers._export), ("publication", recovery_helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
        with monkeypatch.context() as patch:
            if finalization_failure:
                patch.setattr("dsnnml.service.tpe_manager.CancellationToken", FailAfterFinalProof)
            enqueue_registered_multi_retry(manager, third["job_id"])
            _wait(manager, third["job_id"])
        if finalization_failure:
            third = _assert_http(client, manager, repo, tmp_path / third["job_id"], "failed")
            latest = third["tpe_finalization"]
            assert latest["phase"] == "failed" and latest["partial_files"]
            assert third["tpe_publication_settlement"]["phase"] == "published"
            assert latest["charged_seconds"] > third["tpe_publication_settlement"]["charged_seconds"]
            assert latest["charged_seconds"] > bill["charged_seconds"]
            originals[third["job_id"]] = (third, _files(tmp_path / third["job_id"]))
            target, reused = register_multi_retry(manager, third["job_id"], idempotency_key="fourth",
                                                  allowed_roots=[tmp_path])
            assert not reused and target["attempt"] == 4 and target["status"] == "pending"
            enqueue_registered_multi_retry(manager, target["job_id"])
            _wait(manager, target["job_id"])
            bill = latest
        else:
            target = third
        final = _assert_http(client, manager, repo, tmp_path / target["job_id"], "succeeded")
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(
            bill["charged_seconds"] + bill["remaining_seconds"])
        assert final["source_job_id"] == (third if finalization_failure else second)["job_id"]
        assert final["root_job_id"] == root["job_id"]
        if finalization_failure:
            assert final["tpe_delivery_recovery"]["evidence"]["bill_kind"] == "finalization"
        evidence = final["tpe_delivery_recovery"]["evidence"]
        # A completed import owns a verified checkpoint copy. Search lineage
        # stays at the root; finalization recovery uses the direct parent's copy.
        assert evidence["search_run_id"] == root["job_id"]
        assert evidence["checkpoint_run_id"] == (third if finalization_failure else root)["job_id"]
        for name, (record, files) in originals.items():
            assert manager.get(name) == record and _files(tmp_path / name) == files
        assert len(manager.list()) == (4 if finalization_failure else 3)
        assert not manager._futures and not manager._cancel_tokens
