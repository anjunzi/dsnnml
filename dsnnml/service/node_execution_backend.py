"""Pluggable dispatch backends for versioned node-execution requests."""

from __future__ import annotations

from typing import Any, Callable, Protocol

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.node_runner import (
    NodeExecutionObserver,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor


class NodeExecutionBackend(Protocol):
    """Execute one request using a selected local or future remote backend."""

    kind: NodeExecutorKind

    def execute(
        self,
        request: NodeExecutionRequest,
        *,
        observer: NodeExecutionObserver | None = None,
        payload: dict[str, Any] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> NodeExecutionResult: ...


class InlineNodeExecutionBackend:
    """Run a request in the current process using the service-owned registry."""

    kind = NodeExecutorKind.INLINE

    def __init__(self, registry: NodeRunnerRegistry) -> None:
        self._registry = registry

    def execute(
        self,
        request: NodeExecutionRequest,
        *,
        observer: NodeExecutionObserver | None = None,
        payload: dict[str, Any] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> NodeExecutionResult:
        return self._registry.execute_request(
            request,
            observer=observer,
            payload=payload,
            cancellation_token=cancellation_token,
        )


class NodeProcessExecutionBackend:
    """Run one serialized request in a supervised spawned worker process."""

    kind = NodeExecutorKind.NODE_PROCESS

    def __init__(
        self,
        registry_factory: Callable[[str], NodeRunnerRegistry],
        *,
        executor_factory: Callable[[], NodeProcessExecutor] = NodeProcessExecutor,
    ) -> None:
        self._registry_factory = registry_factory
        self._executor_factory = executor_factory

    def execute(
        self,
        request: NodeExecutionRequest,
        *,
        observer: NodeExecutionObserver | None = None,
        payload: dict[str, Any] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> NodeExecutionResult:
        request.validate()
        if payload is not None:
            raise ValueError("node_process backend cannot receive local payload")
        registry = self._registry_factory(request.envelope.component)
        return self._executor_factory().execute(
            registry,
            request,
            observer=observer,
            cancellation_token=cancellation_token,
        )


class NodeExecutionBackendRegistry:
    """Resolve a policy result to exactly one service-owned dispatch backend."""

    def __init__(self) -> None:
        self._backends: dict[NodeExecutorKind, NodeExecutionBackend] = {}

    def register(self, backend: NodeExecutionBackend) -> None:
        try:
            kind = NodeExecutorKind(backend.kind)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("node execution backend kind is invalid") from exc
        if kind in self._backends:
            raise ValueError(f"node execution backend already registered: {kind.value}")
        self._backends[kind] = backend

    def kinds(self) -> tuple[NodeExecutorKind, ...]:
        return tuple(self._backends)

    def execute(
        self,
        kind: NodeExecutorKind,
        request: NodeExecutionRequest,
        *,
        observer: NodeExecutionObserver | None = None,
        payload: dict[str, Any] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> NodeExecutionResult:
        try:
            normalized = NodeExecutorKind(kind)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported node execution backend: {kind}") from exc
        backend = self._backends.get(normalized)
        if backend is None:
            raise ValueError(f"node execution backend is not registered: {normalized.value}")
        return backend.execute(
            request,
            observer=observer,
            payload=payload,
            cancellation_token=cancellation_token,
        )


def build_local_node_execution_backends(
    inline_registry: NodeRunnerRegistry,
    process_registry_factory: Callable[[str], NodeRunnerRegistry],
) -> NodeExecutionBackendRegistry:
    """Build the two implemented backends without implying remote support."""
    registry = NodeExecutionBackendRegistry()
    registry.register(InlineNodeExecutionBackend(inline_registry))
    registry.register(NodeProcessExecutionBackend(process_registry_factory))
    return registry
