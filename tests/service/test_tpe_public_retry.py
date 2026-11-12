"""Scoped retry preparation, before a public retry route is enabled."""

import os

import pytest
from pydantic import ValidationError

from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_public_admission import (
    TPESubmissionDisabled,
    retry_configured,
    submit_configured,
)
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit, TPERetryRequest
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


@pytest.mark.parametrize("raw", [{}, {"idempotency_key": " "}, {"idempotency_key": "x", "epochs": 2},
                                {"idempotency_key": "x", "allowed_roots": []}])
def test_retry_request_cannot_change_training_or_policy(raw):
    with pytest.raises(ValidationError):
        TPERetryRequest.model_validate(raw)


def test_retry_disabled_before_source_lookup(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        monkeypatch.setattr(manager._orders, "get_run_with_order", lambda *a: pytest.fail("disabled source lookup"))
        with pytest.raises(TPESubmissionDisabled):
            retry_configured(manager, "missing", TPERetryRequest(idempotency_key="x"), enabled=False, data_roots=[tmp_path])
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Real minimal CPU configured recovery")
def test_real_configured_retry_checks_scope_and_preserves_source(tmp_path, monkeypatch):
    from dsnnml.service import tpe_root_dispatch
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        monkeypatch.setattr(tpe_root_dispatch, "_search_worker", _partial_tpe_failure)
        root, _ = submit_configured(manager, TPEOrderSubmit.model_validate({**order, "idempotency_key": "root"}),
                                    enabled=True, data_roots=[tmp_path])
        with manager._lock:
            future = manager._futures[root["job_id"]]
        future.result(timeout=180)
        source = manager._orders.get_run_with_order(root["job_id"])
        assert source["run"]["status"] == "failed"
        files = _files(tmp_path / root["job_id"])
        body = TPERetryRequest(idempotency_key="retry", reason="continue")
        other = tmp_path / "other"
        other.mkdir()
        with pytest.raises(TPEDataAccessDenied):
            retry_configured(manager, root["job_id"], body, enabled=True, data_roots=[other])
        assert len(manager._orders.list_runs()) == 1
        child, replayed = retry_configured(manager, root["job_id"], body, enabled=True, data_roots=[tmp_path])
        assert not replayed and child["attempt"] == 2
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = manager.get(child["job_id"])
        assert final["status"] == "succeeded"
        assert manager._orders.get_run_with_order(root["job_id"]) == source
        assert _files(tmp_path / root["job_id"]) == files
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay inspected data"))
        assert retry_configured(manager, root["job_id"], body, enabled=True, data_roots=[tmp_path]) == (final, True)
        with pytest.raises(OrderConflictError):
            retry_configured(manager, root["job_id"], TPERetryRequest(idempotency_key="retry", reason="changed"),
                             enabled=True, data_roots=[tmp_path])
        assert not manager._futures and len(manager._orders.list_runs()) == 2
    finally:
        manager.shutdown()
