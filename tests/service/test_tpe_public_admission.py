"""Configured request mapping reaches actual scoped admission, not HTTP yet."""

import os

import pytest

from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_public_admission import TPESubmissionDisabled, submit_configured
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from tests.service.test_tpe_admission import prepared


@pytest.mark.parametrize("enabled,roots", [(False, "valid"), (1, "valid"), (True, "empty")])
def test_operator_gate_does_not_register_or_observe(tmp_path, monkeypatch, enabled, roots):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        body = TPEOrderSubmit.model_validate({**order, "idempotency_key": "one"})
        monkeypatch.setattr("dsnnml.service.tpe_public_admission.submit",
                            lambda *a, **k: pytest.fail("disabled admission reached submit"))
        with pytest.raises(TPESubmissionDisabled):
            submit_configured(manager, body, enabled=enabled, data_roots=[tmp_path] if roots == "valid" else [])
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual CPU scoped admission")
def test_outside_scope_rejected_before_registration(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        body = TPEOrderSubmit.model_validate({**order, "idempotency_key": "one"})
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.run_owned_preview",
                            lambda *a, **k: pytest.fail("outside source reached child"))
        with pytest.raises(TPEDataAccessDenied):
            submit_configured(manager, body, enabled=True, data_roots=[allowed])
        assert not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Minimal CPU real configured submission")
def test_real_configured_submission_retains_audit_and_replays_without_data(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        body = TPEOrderSubmit.model_validate({**order, "created_by": "external-user", "idempotency_key": "one"})
        initial, replayed = submit_configured(manager, body, enabled=True, data_roots=[tmp_path])
        assert not replayed
        with manager._lock:
            future = manager._futures[initial["job_id"]]
        future.result(timeout=180)
        final = manager.get(initial["job_id"])
        assert final["status"] == "succeeded"
        record = manager._orders.get_run_with_order(initial["job_id"])
        assert record["order"] == body.frozen_order() and record["order"]["created_by"] == "external-user"
        (tmp_path / "data.npz").unlink()
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay reopened data"))
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("replay dispatched"))
        assert submit_configured(manager, body, enabled=True, data_roots=[tmp_path]) == (final, True)
        assert len(manager._orders.list_runs()) == 1 and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["options", "explicit_null"])
def test_mutated_validated_body_is_revalidated(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        body = TPEOrderSubmit.model_validate({**order, "idempotency_key": "one"})
        if fault == "options":
            body.delivery_options["onnx_simplify"] = True
        else:
            body.training_control = None
        monkeypatch.setattr("dsnnml.service.tpe_public_admission.submit",
                            lambda *a, **k: pytest.fail("mutated request reached submit"))
        with pytest.raises(ValueError):
            submit_configured(manager, body, enabled=True, data_roots=[tmp_path])
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()
