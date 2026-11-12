"""Operator-gated vector request adapter; no new HTTP routes are enabled."""

import os

import pytest
from pydantic import ValidationError

from dsnnml.service import tpe_public_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("enabled", [False, None, 1, "true"])
def test_vector_submission_gate_rejects_before_manager_body_or_data_access(enabled):
    with pytest.raises(admission.TPESubmissionDisabled):
        admission.submit_multi_configured(None, None, enabled=enabled, data_roots=None)


def body_fixture(tmp_path):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    return MultiTPEOrderSubmit.model_validate({**order, "idempotency_key": "vector-gate", "created_by": "external-user"})


def test_empty_scope_and_unvalidated_body_cannot_reach_manager(tmp_path):
    with pytest.raises(admission.TPESubmissionDisabled):
        admission.submit_multi_configured(None, None, enabled=True, data_roots=[])
    with pytest.raises(TypeError, match="validated request model"):
        admission.submit_multi_configured(None, {}, enabled=True, data_roots=[tmp_path])


@pytest.mark.parametrize("fault", ["options", "explicit_null", "priority", "constructed", "budget"])
def test_vector_request_is_revalidated_before_admission(tmp_path, fault):
    body = body_fixture(tmp_path)
    if fault == "options":
        body.delivery_options["onnx_simplify"] = True
    elif fault == "explicit_null":
        body.training_control = None
    elif fault == "priority":
        body.recipe_snapshot["nodes"][0]["parameters"]["hpo"]["multi_objective"]["selection"]["priority"] = (
            ["validation_standardized_mse"] * 2)
    elif fault == "constructed":
        body = MultiTPEOrderSubmit.model_construct(**{**body.model_dump(), "device": "cuda:0"})
    else:
        body.recipe_snapshot["nodes"][0]["parameters"]["hpo"]["max_reserved_epochs"] = True
    with pytest.raises(ValidationError):
        admission.submit_multi_configured(None, body, enabled=True, data_roots=[tmp_path])


def test_scalar_and_seeded_gates_never_accept_vector_body(tmp_path):
    body = body_fixture(tmp_path)
    for operation in (admission.submit_configured, admission.submit_seeded_configured):
        with pytest.raises((ValidationError, TypeError)):
            operation(None, body, enabled=True, data_roots=[tmp_path])


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows-owned data preview and CPU dispatch")
def test_actual_configured_vector_root_preserves_audit_and_replays_without_data(tmp_path):
    body = body_fixture(tmp_path)
    frozen = body.frozen_order()
    manager = JobManager(tmp_path)
    try:
        initial, reused = admission.submit_multi_configured(manager, body, enabled=True, data_roots=[tmp_path])
        assert not reused and initial["internal_execution_contract"] == MULTI_CONTRACT
        run_id = initial["job_id"]
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=240)
        final = manager.get(run_id)
        assert final["status"] == "succeeded" and final["tpe_finalization"]["reserved_epochs"] == 2
        assert manager.get_order(body.order_id)["order"] == frozen
        assert frozen["created_by"] == "external-user"
        files = _files(tmp_path / run_id)
        (tmp_path / "data.npz").write_bytes(b"source changed after completion")
        assert admission.submit_multi_configured(manager, body, enabled=True, data_roots=[tmp_path]) == (final, True)
        assert len(manager.list()) == 1 and _files(tmp_path / run_id) == files
        assert not manager._futures and body.frozen_order() == frozen
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows runtime gate before directory authorization")
def test_actual_configured_vector_root_rejects_unauthorized_data_without_registration(tmp_path):
    body = body_fixture(tmp_path)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    manager = JobManager(tmp_path)
    try:
        with pytest.raises(TPEDataAccessDenied):
            admission.submit_multi_configured(manager, body, enabled=True, data_roots=[allowed])
        assert manager.list() == [] and manager.list_orders() == []
        assert not manager._futures and not list(tmp_path.glob("multi-tpe-*"))
    finally:
        manager.shutdown()
