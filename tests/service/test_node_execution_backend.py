from __future__ import annotations

import pytest

from dsnnml.service.node_execution_backend import (
    InlineNodeExecutionBackend,
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
    build_local_node_execution_backends,
)
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)


def _probe(context):
    return NodeExecutionResult(
        metrics={"payload_value": context.payload.get("value")},
        outputs={"executor": context.runtime.metadata.get("executor")},
    )


def _request(tmp_path, *, executor="inline"):
    return NodeExecutionRequest(
        request_id="backend-request",
        envelope=NodeExecutionEnvelope(
            graph_id="backend-graph",
            component="BackendProbe",
            node_id="probe",
            stage_id="stage-1",
            execution_fingerprint="f" * 64,
        ),
        runtime=NodeRuntimeResources.from_local_workspace(
            "backend-run",
            tmp_path,
            metadata={"executor": executor},
        ),
    )


def _registry():
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("BackendProbe", _probe))
    return registry


class _InProcessProcessExecutor:
    """Test double that exercises the process backend contract without spawning."""

    def execute(
        self,
        registry,
        request,
        *,
        observer=None,
        cancellation_token=None,
    ):
        return registry.execute_request(
            request,
            observer=observer,
            cancellation_token=cancellation_token,
        )


def test_local_backend_registry_exposes_only_implemented_backends(tmp_path):
    backends = build_local_node_execution_backends(_registry(), lambda component: _registry())

    assert backends.kinds() == (
        NodeExecutorKind.INLINE,
        NodeExecutorKind.NODE_PROCESS,
    )
    with pytest.raises(ValueError, match="unsupported node execution backend"):
        backends.execute("remote", _request(tmp_path))


def test_inline_backend_preserves_local_payload(tmp_path):
    backends = NodeExecutionBackendRegistry()
    backends.register(InlineNodeExecutionBackend(_registry()))

    result = backends.execute(
        NodeExecutorKind.INLINE,
        _request(tmp_path),
        payload={"value": 42},
    )

    assert result.metrics == {"payload_value": 42}
    assert result.outputs == {"executor": "inline"}


def test_process_backend_uses_component_registry_and_serial_request(tmp_path):
    seen = []

    def registry_factory(component):
        seen.append(component)
        return _registry()

    backends = NodeExecutionBackendRegistry()
    backends.register(
        NodeProcessExecutionBackend(
            registry_factory,
            executor_factory=_InProcessProcessExecutor,
        )
    )

    result = backends.execute(
        NodeExecutorKind.NODE_PROCESS,
        _request(tmp_path, executor="node_process"),
    )

    assert seen == ["BackendProbe"]
    assert result.metrics == {"payload_value": None}
    assert result.outputs == {"executor": "node_process"}


def test_process_backend_rejects_local_payload_before_dispatch(tmp_path):
    backend = NodeProcessExecutionBackend(
        lambda component: _registry(),
        executor_factory=_InProcessProcessExecutor,
    )

    with pytest.raises(ValueError, match="cannot receive local payload"):
        backend.execute(_request(tmp_path, executor="node_process"), payload={"value": 1})


def test_backend_registry_rejects_duplicate_and_missing_backends(tmp_path):
    backends = NodeExecutionBackendRegistry()
    backends.register(InlineNodeExecutionBackend(_registry()))

    with pytest.raises(ValueError, match="already registered"):
        backends.register(InlineNodeExecutionBackend(_registry()))
    with pytest.raises(ValueError, match="is not registered"):
        backends.execute(NodeExecutorKind.NODE_PROCESS, _request(tmp_path))


@pytest.mark.parametrize("payload", [{}, {"value": 1}])
def test_even_empty_local_payload_is_rejected_before_factories(tmp_path, payload):
    def forbidden(*args):
        pytest.fail("local payload must be rejected before registry/executor construction")

    backend = NodeProcessExecutionBackend(forbidden, executor_factory=forbidden)
    request = _request(tmp_path, executor="node_process")
    before = request.to_dict()
    with pytest.raises(ValueError, match="cannot receive local payload"):
        backend.execute(request, payload=payload)
    assert request.to_dict() == before
