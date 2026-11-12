"""Actual vector manager + existing HTTP surfaces, not public vector admission.

Root/child registration is internal to this harness. Every numerical stage runs
in its real owned CPU worker. Delivery workers reject optimizer steps. HTTP tests
never pretend the still-closed multiobjective submit/retry routes are available.
"""
import os
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_completion import load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_failure import inspect_multi_training_retry_failure
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_manager import enqueue_registered_multi_retry
from dsnnml.service.tpe_stage_cancellation import inspect_multi_stage_exhaustion
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_delivery_dispatch_failures import _stage_fault
from tests.service.test_tpe_multi_queue import pending
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker
from tests.service.test_tpe_multi_root_dispatch_failures import _export_failure
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_supervision import _crashed


def _pending_http(tmp_path):
    repo, root = pending(tmp_path)
    run = {**repo.get_run(root.name), "submitted_at": "2026-10-24T00:00:00+08:00"}
    repo.upsert_run(run)
    (root / "status.json").write_bytes(_bytes(run))
    return repo, root


def _wait(manager, job_id):
    with manager._lock:
        future = manager._futures[job_id]
    future.result(timeout=240)
    assert job_id not in manager._futures and job_id not in manager._cancel_tokens


def _guard_generic(manager, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("vector manager fell through to generic acceptance or destructive cleanup")
    for name in ("_apply_acceptance", "_quarantine_final_artifacts", "_cleanup_succeeded_deferred_checkpoints"):
        monkeypatch.setattr(manager, name, forbidden)
    persist = manager._persist

    def pending_only(info):
        assert info["status"] == "pending" and not info.get("source_job_id")
        return persist(info)

    monkeypatch.setattr(manager, "_persist", pending_only)


def _assert_http(client, manager, repo, root, expected):
    run = repo.get_run(root.name)
    assert manager.get(root.name) == run and run["status"] == expected
    response = client.get("/jobs/" + root.name)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == expected
    jobs = client.get("/jobs")
    assert jobs.status_code == 200, jobs.text
    assert next(job for job in jobs.json()["jobs"] if job["job_id"] == root.name)["status"] == expected
    assert client.get("/jobs/" + root.name + "/events").status_code == 200
    assert client.get("/jobs/" + root.name + "/stages").status_code == 200
    if expected == "succeeded":
        proof = load_completed_multi_tpe_run(repo, root.parent, root.name)
        assert proof["run"] == run
        card = client.get("/jobs/" + root.name + "/card")
        assert card.status_code == 200, card.text
        model = client.get("/jobs/" + root.name + "/model")
        assert model.status_code == 200, model.text
        assert model.headers["content-type"] == "application/octet-stream"
        assert model.content == (root / "onnx/blackbox_step.onnx").read_bytes()
        assert run["tpe_finalization"]["remaining_seconds"] > 0
    else:
        for endpoint in ("card", "model"):
            assert client.get("/jobs/" + root.name + "/" + endpoint).status_code == 409
    assert client.get("/jobs/" + root.name + "/bundle").status_code == 404
    assert client.post("/jobs/" + root.name + "/retry", json={"idempotency_key": "no-generic-retry"}).status_code == 409
    return run


@pytest.mark.skipif(os.name != "nt", reason="Actual owned numerical lifecycle requires Windows Job handles")
@pytest.mark.parametrize("mode", [
    "root", "training", "recovery", "root_cancel", "training_cancel", "recovery_cancel", "unknown",
    "training_verification_failed", "training_preparation_failed",
    "training_verification_committed_unconfirmed", "training_preparation_committed_unconfirmed",
    "recovery_verification_failed",
    "recovery_preparation_interrupted",
    "recovery_preparation_failed",
    "recovery_verification_interrupted",
    "recovery_preimport_exhaustion",
    "recovery_recovery-preexport_exhaustion",
    "recovery_prepublication_exhaustion",
    "recovery_postpublication_exhaustion",
])
def test_actual_vector_manager_http_success_recovery_cancel_and_unknown(tmp_path, monkeypatch, mode):
    app = create_app(jobs_dir=tmp_path)
    source = source_root = source_files = None
    with TestClient(app) as client:
        manager = app.state.manager
        _guard_generic(manager, monkeypatch)
        repo, root = _pending_http(tmp_path)
        kind = mode.split("_")[0]
        if kind in {"training", "recovery"}:
            with monkeypatch.context() as patch:
                patch.setattr(root_dispatch, "_search_worker" if kind == "training" else "_export_worker",
                              partial(_stop, completed=False) if kind == "training" else _export_failure)
                manager._enqueue_run(repo.get_run(root.name), repo.get_run_with_order(root.name)["order"], reserved=True)
                _wait(manager, root.name)
            _assert_http(client, manager, repo, root, "failed")
            source_root, source, source_files = root, repo.get_run_with_order(root.name), _files(root)
            proposal = child(source, "actual-vector-manager")
            repo.reserve_retry(source=source, initial_run=proposal)
            root = tmp_path / proposal["job_id"]
            assert not root.exists()
            dispatch = training_dispatch if kind == "training" else recovery_dispatch
            helpers = training_helpers if kind == "training" else recovery_helpers
            for name, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                                 ("export", helpers._export), ("publication", helpers._publish)):
                monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
            if kind == "training":
                monkeypatch.setattr(dispatch, "_training_worker", helpers._resume)
        else:
            dispatch = root_dispatch
        if mode.endswith("_cancel"):
            name = "settle_multi_recovery_export_supervision" if kind == "recovery" else "settle_multi_export_supervision"
            settle = getattr(dispatch, name)

            def cancel_after_export(*args, **kwargs):
                result = settle(*args, **kwargs)
                canceled = client.post("/jobs/" + root.name + "/cancel", json={"reason": "HTTP cancel after export"})
                assert canceled.status_code == 200, canceled.text
                assert canceled.json()["cancel_requested"] and canceled.json()["status"] == "running"
                return result

            monkeypatch.setattr(dispatch, name, cancel_after_export)
        elif mode == "unknown":
            monkeypatch.setattr(root_dispatch, "_search_worker", _crashed)
        fault = mode.startswith(("training_verification_", "training_preparation_",
                                 "recovery_verification_", "recovery_preparation_"))
        if fault:
            _, stage, phase = mode.split("_", 2)
            monkeypatch.setattr(dispatch, "_" + stage + "_worker",
                                partial(_stage_fault, stage=stage, mode=phase) if kind == "recovery"
                                else partial(_fault_worker, stage=stage, mode=phase))
        exhaustion = mode.endswith("_exhaustion")
        if exhaustion:
            stage = mode.split("_")[1]
            worker_name = {"preimport": "verification", "recovery-preexport": "preparation",
                           "prepublication": "export", "postpublication": "publication"}[stage]
            target_worker, execute, observed = getattr(dispatch, "_" + worker_name + "_worker"), dispatch._execute, []

            def exhaust(request, worker, owner, seconds, token):
                if worker is target_worker:
                    record = owner.record

                    def elapsed_upper_bound(stopped):
                        assert stopped["tree"]["exitcode"] == 0 and not stopped["timed_out"]
                        observed.append(stopped["elapsed_seconds"])
                        # Inject conservative cleanup time BEFORE the original
                        # immutable receipt. Real worker/tree, not a timing SLA.
                        return record({**stopped, "elapsed_seconds": stopped["elapsed_seconds"] + 120.})

                    owner.record = elapsed_upper_bound
                return execute(request, worker, owner, seconds, token)

            monkeypatch.setattr(dispatch, "_execute", exhaust)
        if source is None:
            manager._enqueue_run(repo.get_run(root.name), repo.get_run_with_order(root.name)["order"], reserved=True)
        else:
            enqueue_registered_multi_retry(manager, root.name)
        _wait(manager, root.name)
        expected = ("failed" if fault or exhaustion else "running" if mode == "unknown" else
                    "canceled" if mode.endswith("_cancel") else "succeeded")
        final = _assert_http(client, manager, repo, root, expected)
        if exhaustion:
            assert len(observed) == 1 and observed[0] > 0
            proof = inspect_multi_stage_exhaustion(repo, tmp_path, root.name, stage=stage, closed=True)
            assert proof["budget_exhausted"] and proof["remaining_seconds"] == 0.
            assert proof["charged_seconds"] >= 120. and proof["reserved_epochs"] == 2
            assert not proof["next_stage_started"] and not proof["recovery_authorized"]
        if fault and kind == "recovery":
            bill = final["tpe_preparation_settlement"]
            assert bill["phase"] == phase and bill["settlement_performed"]
            assert bill["stage"] == stage and bill["reserved_epochs"] == 2
            assert bill["charged_seconds"] > source["run"]["tpe_export_settlement"]["charged_seconds"]
            assert bill["remaining_seconds"] < source["run"]["tpe_export_settlement"]["remaining_seconds"]
            assert not bill["recovery_authorized"]
            assert "tpe_recovery_export_settlement" not in final and not list(root.rglob("*.onnx"))
            if stage == "preparation":
                assert list((root / "tpe-delivery-recovery").rglob("*.pt"))
            proof = inspect_multi_delivery_failure(repo, tmp_path, root.name, closed=True)
            assert proof["charged_seconds"] == bill["charged_seconds"]
            assert not proof["recovery_authorized"]
        elif fault:
            bill = final["tpe_retry_preparation_settlement"]
            assert bill["phase"] == phase and bill["settlement_performed"]
            assert not bill["recovery_authorized"] and bill["charged_seconds"] > 0
            assert bill["reserved_epochs"] == (2 if stage == "verification" and phase == "failed" else 3)
            assert "tpe_delivery_reservation" not in final and not list(root.rglob("*.onnx"))
            if stage == "preparation":
                assert list(root.rglob("*.pt"))  # Partial imports must survive failed closure.
            proof = inspect_multi_training_retry_failure(repo, tmp_path, root.name, closed=True)
            assert proof["charged_seconds"] == bill["charged_seconds"]
            assert not proof["recovery_authorized"]
        if expected == "succeeded":
            assert final["tpe_finalization"]["reserved_epochs"] == (3 if kind == "training" else 2)
        if expected == "running":
            assert (root / "tpe-supervised-exit.json").is_file()
            assert client.get("/jobs/" + root.name).json()["runtime_observation"]["coordination_required"]
        before, files = repo.get_run(root.name), _files(root)
        if source:
            assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
    # Restart reads or reconciles existing authority; it must not redispatch.
    with TestClient(create_app(jobs_dir=tmp_path)) as restarted:
        renewed = restarted.app.state.manager
        assert not renewed._futures
        _assert_http(restarted, renewed, repo, root, expected)
        assert repo.get_run(root.name) == before and _files(root) == files
        if source:
            assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files


@pytest.mark.skipif(os.name != "nt", reason="Actual owned numerical lifecycle requires Windows Job handles")
def test_http_delivery_recovers_after_interrupted_import_in_new_generation(tmp_path, monkeypatch):
    # Reuse the fully executed manager/HTTP failure fixture, not a forged bill.
    with monkeypatch.context() as patch:
        test_actual_vector_manager_http_success_recovery_cancel_and_unknown(
            tmp_path, patch, "recovery_preparation_interrupted")
    repo = ProductionOrderRepository(tmp_path)
    parents = list(tmp_path.glob("retry-*"))
    assert len(parents) == 1
    parent = parents[0]
    source = repo.get_run_with_order(parent.name)
    bill = source["run"]["tpe_preparation_settlement"]
    ancestors = {name: (repo.get_run_with_order(name), _files(tmp_path / name)) for name in ("run", parent.name)}
    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        manager = client.app.state.manager
        _guard_generic(manager, monkeypatch)
        for name, worker in (("verification", recovery_helpers._verify), ("preparation", recovery_helpers._prepare),
                             ("export", recovery_helpers._export), ("publication", recovery_helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + name + "_worker", worker)
        proposal = child(source, "actual-vector-manager-next-generation")
        repo.reserve_retry(source=source, initial_run=proposal)
        target = tmp_path / proposal["job_id"]
        enqueue_registered_multi_retry(manager, target.name)
        _wait(manager, target.name)
        final = _assert_http(client, manager, repo, target, "succeeded")
        response = client.get("/jobs/" + target.name).json()
        assert response["attempt"] == 3 and response["source_job_id"] == parent.name
        assert response["root_job_id"] == "run"
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(
            bill["charged_seconds"] + bill["remaining_seconds"])
        assert final["tpe_delivery_recovery"]["evidence"]["checkpoint_run_id"] == "run"
        files = _files(target)
    with TestClient(create_app(jobs_dir=tmp_path)) as restarted:
        manager = restarted.app.state.manager
        assert not manager._futures
        assert _assert_http(restarted, manager, repo, target, "succeeded") == final
        assert _files(target) == files
        for name, (record, original_files) in ancestors.items():
            assert repo.get_run_with_order(name) == record and _files(tmp_path / name) == original_files
            assert restarted.get("/jobs/" + name).json()["status"] == "failed"


@pytest.mark.skipif(os.name != "nt", reason="Actual owned numerical lifecycle requires Windows Job handles")
def test_http_final_proof_failure_recovers_in_fourth_generation_without_training(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        test_actual_vector_manager_http_success_recovery_cancel_and_unknown(
            tmp_path, patch, "recovery_preparation_interrupted")
    repo = ProductionOrderRepository(tmp_path)
    parents = list(tmp_path.glob("retry-*"))
    assert len(parents) == 1
    parent = parents[0]
    source = repo.get_run_with_order(parent.name)
    originals = {name: (repo.get_run_with_order(name), _files(tmp_path / name)) for name in ("run", parent.name)}

    class FailAfterFinalProof(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            super().raise_if_requested(safe_point)
            if safe_point == "tpe_completion_evidence_checked":
                raise OSError("owned finalization fault after actual final proof")

    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        manager = client.app.state.manager
        _guard_generic(manager, monkeypatch)
        for name, worker in (("verification", recovery_helpers._verify), ("preparation", recovery_helpers._prepare),
                             ("export", recovery_helpers._export), ("publication", recovery_helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + name + "_worker", worker)
        proposal = child(source, "actual-vector-finalization-fault")
        repo.reserve_retry(source=source, initial_run=proposal)
        failed_root = tmp_path / proposal["job_id"]
        # Inject a filesystem-style error at the existing token checkpoint,
        # after real final proof and partial writes. No proof/ledger is mocked.
        with monkeypatch.context() as patch:
            patch.setattr("dsnnml.service.tpe_manager.CancellationToken", FailAfterFinalProof)
            enqueue_registered_multi_retry(manager, failed_root.name)
            _wait(manager, failed_root.name)
        failed = _assert_http(client, manager, repo, failed_root, "failed")
        bill = failed["tpe_finalization"]
        assert failed["attempt"] == 3 and bill["phase"] == "failed" and bill["partial_files"]
        assert failed["tpe_publication_settlement"]["phase"] == "published"
        assert "tpe_completion" not in failed
        assert bill["reserved_epochs"] == 2 and bill["remaining_seconds"] > 0
        assert bill["charged_seconds"] > source["run"]["tpe_preparation_settlement"]["charged_seconds"]
        originals[failed_root.name] = (repo.get_run_with_order(failed_root.name), _files(failed_root))

    # A new manager must observe the failed finalization, not promote published
    # partial files or repeat the consumed Run. Register a distinct next Run.
    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        manager = client.app.state.manager
        assert not manager._futures
        _guard_generic(manager, monkeypatch)
        assert _assert_http(client, manager, repo, failed_root, "failed") == failed
        source = repo.get_run_with_order(failed_root.name)
        proposal = child(source, "actual-vector-fourth-generation")
        repo.reserve_retry(source=source, initial_run=proposal)
        target = tmp_path / proposal["job_id"]
        enqueue_registered_multi_retry(manager, target.name)
        _wait(manager, target.name)
        final = _assert_http(client, manager, repo, target, "succeeded")
        response = client.get("/jobs/" + target.name).json()
        assert response["attempt"] == 4 and response["source_job_id"] == failed_root.name
        assert response["root_job_id"] == "run"
        assert final["tpe_delivery_recovery"]["evidence"]["bill_kind"] == "finalization"
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(
            bill["charged_seconds"] + bill["remaining_seconds"])
        for name, (record, files) in originals.items():
            assert repo.get_run_with_order(name) == record and _files(tmp_path / name) == files
            assert client.get("/jobs/" + name).json()["status"] == "failed"
