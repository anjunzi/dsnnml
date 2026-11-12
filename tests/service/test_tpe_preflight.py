"""Preflight reports no execution/data authority and sanitizes error output."""

import os

import pytest

from dsnnml.service import tpe_preflight as preflight
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_manager import TPERuntimeUnavailable
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


@pytest.mark.skipif(os.name != "nt", reason="Real owned data observation")
@pytest.mark.parametrize("fault", [None, "data", "busy"])
def test_real_data_preflight_is_observation_not_authority(tmp_path, fault):
    from dsnnml.service import tpe_data_preview

    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        files = _files(root)
        if fault == "data":
            (tmp_path / "data.npz").write_bytes(b"invalid")
        if fault == "busy":
            tpe_data_preview._SLOT.acquire()
        try:
            if fault:
                with pytest.raises(preflight.TPEPreflightError) as raised:
                    preflight.data_preflight(manager, order)
                assert raised.value.code == ("TPE_DATA_PREVIEW_BUSY" if fault == "busy" else "TPE_DATA_PREVIEW_REJECTED")
            else:
                result = preflight.data_preflight(manager, order)
                assert result["process_stopped"] and result["data_validation"] == "observed_valid"
                assert result["writes_performed"] and result["write_scope"] == "temporary_report_only"
                assert not result["dispatch_authorized"] and not result["data_identity_reserved"]
                assert not result["persistent_state_modified"] and "process_observation" not in result
                assert result["dataset_sha256"] == order["data_bindings"]["cnn.training_data"]["checksum"][7:]
        finally:
            if fault == "busy":
                tpe_data_preview._SLOT.release()
        assert _files(root) == files and not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault,code,status", [
    ("timeout", "TPE_DATA_PREVIEW_TIMEOUT", 504),
    ("cancel", "TPE_DATA_PREVIEW_CANCELED", 409),
    ("unknown", "TPE_PREVIEW_OWNERSHIP_UNKNOWN", 503),
    ("raw_timeout", "TPE_PREFLIGHT_FAILED", 500),
])
def test_data_preflight_stopping_errors_are_sanitized(tmp_path, monkeypatch, fault, code, status):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
    from dsnnml.service.tpe_data_preview import TPEPreviewTimeout

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(preflight, "configuration_preflight", lambda *a: {})
        error = {"timeout": TPEPreviewTimeout("private-path"), "raw_timeout": TimeoutError("private-path"),
                 "cancel": CancellationRequested("private-path", "test"),
                 "unknown": PreviewOwnershipUnknown("private-path")}[fault]

        def fail(*a, **k):
            raise error

        monkeypatch.setattr(preflight, "inspect_isolated", fail)
        with pytest.raises(preflight.TPEPreflightError) as raised:
            preflight.data_preflight(manager, order)
        assert raised.value.code == code and raised.value.status_code == status
        assert "private-path" not in str(raised.value.public_detail())
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["active", "timeout", "canceled", "identity", "boolean", "shape"])
def test_data_preflight_rejects_unproven_or_mismatched_report(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        config = {"contract": "cnn-tpe-order-v1", "configuration_valid": True,
                  "runtime_versions": dict.fromkeys(("optuna", "torch", "numpy", "onnx", "onnxruntime"), "test"),
                  "order_fingerprint": "a" * 64, "dispatch_authorized": False}
        report = {**config, "data_validation": "observed_valid", "writes_performed": True,
                  "dataset_sha256": "b" * 64, "split_rows": {"train": 2, "validation": 1, "test": 1},
                  "input_channels": 1, "output_variables": 1, "spatial_shape": [2, 2],
                  "data_identity_reserved": False, "inspection_mode": "owned_process",
                  "write_scope": "temporary_report_only", "persistent_state_modified": False,
                  "process_observation": {"tree": {"exitcode": 0, "active_processes": 0}, "timed_out": False}}
        if fault == "active":
            report["process_observation"]["tree"]["active_processes"] = 1
        elif fault in {"timeout", "canceled"}:
            report["process_observation"]["timed_out" if fault == "timeout" else "canceled"] = True
        elif fault == "identity":
            report["order_fingerprint"] = "c" * 64
        elif fault == "boolean":
            report["data_identity_reserved"] = 0
        else:
            report["spatial_shape"] = [0]
        monkeypatch.setattr(preflight, "configuration_preflight", lambda *a: config)
        monkeypatch.setattr(preflight, "inspect_isolated", lambda *a, **k: report)
        with pytest.raises(preflight.TPEPreflightError) as raised:
            preflight.data_preflight(manager, order)
        assert raised.value.code == "TPE_PREFLIGHT_FAILED"
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Real approved local runtime")
def test_real_configuration_preflight_without_data_or_registration(tmp_path):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        (tmp_path / "data.npz").unlink()
        files = _files(root)
        report = preflight.configuration_preflight(manager, order)
        assert report["configuration_valid"] is True
        assert report["data_validation"] == "not_performed"
        assert report["dispatch_authorized"] is report["writes_performed"] is False
        assert report["runtime_versions"]["optuna"] == "4.5.0"
        assert len(report["order_fingerprint"]) == 64
        assert not manager._orders.list_runs() and not manager._futures
        assert _files(root) == files and not (tmp_path / "tpe-preview").exists()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("error,code,status", [
    (TPERuntimeUnavailable("secret-local-path"), "TPE_RUNTIME_UNAVAILABLE", 503),
    (ValueError("secret-local-path"), "TPE_CONFIGURATION_INVALID", 422),
    (OSError("secret-local-path"), "TPE_PREFLIGHT_FAILED", 500),
])
def test_preflight_errors_have_stable_sanitized_details(tmp_path, monkeypatch, error, code, status):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)

        def fail(*a):
            raise error

        monkeypatch.setattr(preflight, "preview", fail)
        with pytest.raises(preflight.TPEPreflightError) as raised:
            preflight.configuration_preflight(manager, order)
        assert raised.value.status_code == status and raised.value.code == code
        assert raised.value.__cause__ is error
        assert "secret-local-path" not in str(raised.value.public_detail())
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("order", [None, {}, {"recipe_snapshot": {"nodes": []}}])
def test_malformed_shape_is_configuration_error_without_preview(tmp_path, monkeypatch, order):
    manager = JobManager(tmp_path)
    try:
        monkeypatch.setattr(preflight, "preview", lambda *a: pytest.fail("malformed input reached compiler"))
        with pytest.raises(preflight.TPEPreflightError) as raised:
            preflight.configuration_preflight(manager, order)
        assert raised.value.code == "TPE_CONFIGURATION_INVALID"
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("field,value", [("dispatch_authorized", True), ("writes_performed", 0),
                                         ("runtime_versions", {}), ("order_fingerprint", "wrong")])
def test_invalid_internal_report_is_not_configuration_error(tmp_path, monkeypatch, field, value):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        report = {"contract": "cnn-tpe-order-v1", "configuration_valid": True,
                  "runtime_versions": dict.fromkeys(("optuna", "torch", "numpy", "onnx", "onnxruntime"), "test"),
                  "order_fingerprint": "a" * 64, "data_validation": "not_performed",
                  "dispatch_authorized": False, "writes_performed": False}
        report[field] = value
        monkeypatch.setattr(preflight, "preview", lambda *a: report)
        with pytest.raises(preflight.TPEPreflightError) as raised:
            preflight.configuration_preflight(manager, order)
        assert raised.value.code == "TPE_PREFLIGHT_FAILED" and raised.value.status_code == 500
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()
