"""No production training: failed source admission must leave zero orders/Runs."""

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.training.onnx_import import OnnxImportError
from tests.service import test_onnx_import_order as fixtures
from tests.service.test_onnx_initialization_store import create_registration


@pytest.fixture(scope="module")
def registration(tmp_path_factory):
    # The only fit in this module: shared original two-row/one-step probe.
    return create_registration(tmp_path_factory.mktemp("admission-import"), 2)


@pytest.mark.parametrize("fault,code,status", [
    ("missing", "ONNX_INITIALIZATION_NOT_FOUND", 422),
    ("version", "ONNX_INITIALIZATION_INVALID", 422),
    ("corrupt", "ONNX_INITIALIZATION_INVALID", 422),
    ("busy", "ONNX_PREVIEW_BUSY", 503),
])
def test_rejected_source_is_sanitized_and_never_queued(tmp_path, registration, monkeypatch, fault, code, status):
    jobs, order = fixtures.order_for(tmp_path, registration)
    reference = order["initialization_source"]["artifact"]
    if fault == "missing":
        reference["artifact_id"] = "oni-" + "0" * 32
    elif fault == "version":
        reference["version"] = "unregistered-version"
    elif fault == "corrupt":
        (jobs / ".onnx-initializations" / reference["artifact_id"] / "initialization.zip").write_bytes(b"bad")
    else:
        def busy(*args, **kwargs):
            raise OnnxImportError("ONNX_PREVIEW_BUSY", "已有预检运行")
        monkeypatch.setattr(OnnxInitializationStore, "inspect_order", busy)
    app = create_app(jobs_dir=jobs, runner=lambda ctx: pytest.fail("rejected order must not run"))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == status, response.text
        error = response.json()["error"]
        assert error["code"] == code and error["location"]["field"] == "initialization_source"
        assert error["retryable"] is (fault == "busy")
        assert str(tmp_path) not in response.text and "Traceback" not in response.text
        assert app.state.manager.list() == [] and app.state.manager.list_orders() == []


def test_source_policy_pairing_and_retrain_fields():
    from pydantic import ValidationError

    from dsnnml.service.schemas import ProductionOrderSubmit, RetrainRequest

    with pytest.raises(ValidationError):
        ProductionOrderSubmit(name="missing source", recipe_snapshot={}, initialization_policy="import_onnx")
    assert "initialization_source" not in RetrainRequest.model_fields
    with pytest.raises(ValidationError):
        RetrainRequest(initialization_source={})


@pytest.mark.parametrize("fault", ["inputs", "outputs", "version", "checksum"])
def test_training_data_identity_rejected_before_source_preflight(tmp_path, registration, monkeypatch, fault):
    jobs, order = fixtures.order_for(tmp_path, registration)
    data = order["data_bindings"]["cnn.training_data"]
    if fault == "inputs":
        data["metadata"]["input_variables"].reverse()
    elif fault == "outputs":
        data["metadata"]["target_variables"].reverse()
    else:
        data.pop(fault)
    def forbidden(*args, **kwargs):
        pytest.fail("invalid declared data must fail before isolated source preflight")
    monkeypatch.setattr(OnnxInitializationStore, "inspect_order", forbidden)
    app = create_app(jobs_dir=jobs, runner=lambda ctx: pytest.fail("must not train"))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "ONNX_TRAINING_DATA_INVALID"
        assert response.json()["error"]["location"]["field"] == "data_bindings"
        assert app.state.manager.list() == [] and app.state.manager.list_orders() == []
