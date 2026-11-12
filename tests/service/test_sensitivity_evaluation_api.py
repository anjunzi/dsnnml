import pytest
from fastapi.testclient import TestClient

from dsnnml.service import sensitivity_execution as execution
from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401
from tests.service.test_sensitivity_source import Manager, checksum


@pytest.mark.usefixtures("registered")
def test_http_real_child_with_synthetic_success_record(tmp_path):
    manager = Manager(tmp_path)
    manager.model_path("source").write_bytes((tmp_path / "linear.onnx").read_bytes())
    app = create_app(jobs_dir=tmp_path / "jobs")
    app.state.manager = manager
    with TestClient(app) as client:
        response = client.post("/sensitivity/sources/source/evaluate", json={
            "model_sha256": checksum(manager), "analysis": request(), "selection": options()})
        assert response.status_code == 200, response.text
        value = response.json()
        digest = value.pop("report_sha256")
        assert digest == _digest(value)
        assert value["report"]["metrics"]["mu_star"] == pytest.approx([3, 1], abs=1e-5)
        assert not value["persisted"] and value["created_jobs"] == 0


def test_changed_source_after_worker_does_not_deliver(tmp_path, monkeypatch):
    manager = Manager(tmp_path)
    def changed(*args, **kwargs):
        manager.record["extra"] = "changed"
        return {}
    monkeypatch.setattr(execution, "analyze_isolated", changed)
    with pytest.raises(ValueError) as error:
        execution.evaluate_source(manager, "source", checksum(manager), request(), options())
    assert error.value.code == "SENSITIVITY_SOURCE_CHANGED"


@pytest.mark.parametrize("error,status,code", [(TimeoutError(), 504, "SENSITIVITY_TIMEOUT"),
    (ValueError(), 422, "SENSITIVITY_EVALUATION_INVALID")])
def test_http_failure_mapping(tmp_path, monkeypatch, error, status, code):
    def failed(*args, **kwargs):
        raise error
    monkeypatch.setattr(execution, "evaluate_source", failed)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/sensitivity/sources/source/evaluate", json={
            "model_sha256": "0" * 64, "analysis": request(), "selection": options()})
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert client.get("/jobs").json()["jobs"] == []
