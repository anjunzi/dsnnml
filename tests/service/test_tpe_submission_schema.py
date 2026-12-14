"""Stable public-to-internal mapping without silently ignored options."""

import copy

import pytest
from pydantic import ValidationError

from dsnnml.service import tpe_admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from tests.service.test_tpe_admission import prepared


def test_stable_mapping_preserves_audit_and_does_not_create_identity(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        raw, _, _ = prepared(tmp_path)
        raw.update(created_by="platform-user", idempotency_key="stable")
        before = copy.deepcopy(raw)
        first = TPEOrderSubmit.model_validate(raw).frozen_order()
        second = TPEOrderSubmit.model_validate({**raw, "publication_required": False}).frozen_order()
        assert first == second and raw == before
        assert first["created_by"] == "platform-user" and first["order_id"] == raw["order_id"]
        assert "idempotency_key" not in first and "created_at" not in first
        assert "publication_required" not in first
        assert first["delivery_options"] == {}
        monkeypatch.setattr(tpe_admission, "require_tpe_runtime", lambda *a: {})
        assert tpe_admission.preview(manager, first)["configuration_valid"]
        first["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 99
        assert raw == before and second != first
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("field,value", [("order_id", None), ("idempotency_key", " "), ("name", " "),
    ("device", "cuda:0"), ("requested_delivery_format", "fmu"), ("initialization_policy", "import_onnx"),
    ("delivery_options", {"onnx_simplify": True}), ("delivery_options", {"fmu_readiness_check": False}),
    ("publication_required", True), ("dispatch_authorized", True),
    ("data_bindings", {}), ("data_bindings", {"other.training_data": {}})])
def test_unsupported_submission_fields_rejected(tmp_path, field, value):
    raw, _, _ = prepared(tmp_path)
    raw["idempotency_key"] = "stable"
    raw[field] = value
    with pytest.raises(ValidationError):
        TPEOrderSubmit.model_validate(raw)


@pytest.mark.parametrize("field", ["order_id", "idempotency_key", "requested_delivery_format", "data_bindings"])
def test_submission_identity_and_delivery_are_not_generated(tmp_path, field):
    raw, _, _ = prepared(tmp_path)
    raw["idempotency_key"] = "stable"
    raw.pop(field)
    with pytest.raises(ValidationError):
        TPEOrderSubmit.model_validate(raw)
