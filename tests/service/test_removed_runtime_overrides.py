"""Legacy training keys fail before dispatch, cache reuse or worker transport."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from tests.service.test_current_training_contract import request

VALUES = [{"epochs": 2}, {}, None, [], False, 0, ""]


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("component", ["cnn", "anomaly", "search", "modal"])
def test_direct_executors_reject_before_data_or_training(tmp_path, value, component):
    if component == "cnn":
        from dsnnml.service.cnn_execution import execute_cnn_field as execute
        from tests.service.test_cnn_execution import _context
        context = _context(tmp_path / "run")
        message = "overrides"
    elif component == "anomaly":
        from dsnnml.service.anomaly_execution import execute_transformer_anomaly as execute
        from tests.service.test_anomaly_execution import _context
        context = _context(tmp_path / "run")
        message = "overrides"
    elif component == "search":
        from tests.service.test_anomaly_search_execution import context as make_context
        from dsnnml.service.anomaly_search_execution import execute_anomaly_search as execute
        context = make_context(tmp_path)
        message = "independent CPU Run"
    else:
        from dsnnml.service.modal_execution import execute_modal_compensator as execute
        context = SimpleNamespace(component="ModalTruncationCompensator", envelope=None,
            inputs={"training_data": None}, runtime=SimpleNamespace(device="cpu", metadata={}))
        message = "graph-owned parameters"
    context.runtime.metadata["overrides"] = value
    with pytest.raises(ValueError, match=message):
        execute(context)
    assert not list(tmp_path.rglob("events.jsonl"))
    assert not list(tmp_path.rglob("*.pt"))


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("boundary", ["validate", "serialize", "deserialize", "local"])
def test_runtime_rejects_removed_key(tmp_path, value, boundary):
    runtime = NodeRuntimeResources("run", tmp_path.as_uri(), metadata={"overrides": value})
    with pytest.raises(ValueError, match="overrides"):
        if boundary == "validate":
            runtime.validate()
        elif boundary == "serialize":
            runtime.to_dict()
        elif boundary == "deserialize":
            NodeRuntimeResources.from_dict(runtime.to_dict(validate=False))
        else:
            NodeRuntimeResources.from_local_workspace("run", tmp_path, metadata=runtime.metadata)


@pytest.mark.parametrize("value", VALUES)
def test_inline_rejects_mutated_runtime_before_cache_or_execution(tmp_path, value):
    runtime = NodeRuntimeResources.from_local_workspace("run", tmp_path)
    runtime.metadata["overrides"] = value
    envelope = NodeExecutionEnvelope("graph", "PODReducer", "pod", "stage")
    def forbidden(*args):
        pytest.fail("obsolete parameters must not reach cache or executor")
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", forbidden))
    observer = SimpleNamespace(restore=forbidden, started=forbidden)
    with pytest.raises(ValueError, match="overrides"):
        registry.execute_envelope(envelope, runtime=runtime, observer=observer)


def test_current_runtime_roundtrip_and_inline_dispatch(tmp_path):
    runtime = NodeRuntimeResources.from_local_workspace("run", tmp_path, metadata={"seed": 4})
    restored = NodeRuntimeResources.from_dict(runtime.to_dict())
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", lambda ctx: NodeExecutionResult(
        metrics={"seed": ctx.runtime.metadata["seed"]})))
    result = registry.execute_envelope(
        NodeExecutionEnvelope("graph", "PODReducer", "pod", "stage"), runtime=restored)
    assert result.metrics == {"seed": 4}


@pytest.mark.parametrize("value", VALUES)
def test_worker_rejects_before_process_creation(tmp_path, monkeypatch, value):
    from dsnnml.service.node_worker import NodeProcessExecutor
    runtime = NodeRuntimeResources("run", tmp_path.as_uri(), metadata={"overrides": value})
    job = NodeExecutionRequest("request", NodeExecutionEnvelope("graph", "PODReducer", "pod", "stage"), runtime)
    executor = NodeProcessExecutor()
    def forbidden(*args, **kwargs):
        pytest.fail("invalid request must not prepare a worker or run hooks")
    monkeypatch.setattr(executor, "_context", forbidden)
    with pytest.raises(ValueError, match="overrides"):
        executor.execute(NodeRunnerRegistry(), job, before_process_start=forbidden)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("endpoint", ["/production-orders", "/production-orders/validate",
    "/jobs/unknown/retry", "/jobs/unknown/retry/validate"])
def test_removed_key_rejected_at_http_boundary(tmp_path, value, endpoint):
    body = request() if endpoint.startswith("/production-orders") else {}
    body["overrides"] = value
    def forbidden(context):
        pytest.fail("invalid request must not execute")
    with TestClient(create_app(jobs_dir=tmp_path, runner=forbidden)) as client:
        response = client.post(endpoint, json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
