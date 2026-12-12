"""Pluggable dispatch backends for versioned node-execution requests."""

from __future__ import annotations

import typing as _typing
from typing import Any, Protocol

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
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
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
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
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
        registry_factory: _typing.Callable[[str], NodeRunnerRegistry],
        *,
        executor_factory: _typing.Callable[[], NodeProcessExecutor] = NodeProcessExecutor,
    ) -> None:
        self._registry_factory = registry_factory
        self._executor_factory = executor_factory

    def execute(
        self,
        request: NodeExecutionRequest,
        *,
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
    ) -> NodeExecutionResult:
        request.validate()
        if payload is not None:
            raise ValueError("node_process backend cannot receive local payload")
        registry = self._registry_factory(request.envelope.component)
        executor = self._executor_factory()
        from dsnnml.domain.temporal_graph import SHAPE

        if (request.envelope.component == "PODDecoder"
                and request.runtime.metadata.get("execution_shape") == SHAPE
                and request.runtime.metadata.get("s3_strict_resume") is True):
            import math

            if not isinstance(executor, NodeProcessExecutor):
                raise ValueError("strict temporal delivery requires its supervised process executor")
            limit = executor.timeout_seconds
            if limit is not None and (type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0):
                raise ValueError("strict temporal delivery deadline is invalid")
            # Training nodes retain their existing policy. A stricter owner
            # deadline is preserved; the delivery worker never gains time.
            executor.timeout_seconds = 30.0 if limit is None else min(limit, 30.0)
        return executor.execute(
            registry,
            request,
            observer=observer,
            cancellation_token=cancellation_token,
        )


class NodeExecutionBackendRegistry:
    """Resolve a policy result to exactly one service-owned dispatch backend."""

    def __init__(self) -> None:
        self._backends: _typing.Dict[NodeExecutorKind, NodeExecutionBackend] = {}

    def register(self, backend: NodeExecutionBackend) -> None:
        try:
            kind = NodeExecutorKind(backend.kind)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("node execution backend kind is invalid") from exc
        if kind in self._backends:
            raise ValueError(f"node execution backend already registered: {kind.value}")
        self._backends[kind] = backend

    def kinds(self) -> _typing.Tuple[NodeExecutorKind, ...]:
        return tuple(self._backends)

    def execute(
        self,
        kind: NodeExecutorKind,
        request: NodeExecutionRequest,
        *,
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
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
    process_registry_factory: _typing.Callable[[str], NodeRunnerRegistry],
) -> NodeExecutionBackendRegistry:
    """Build the two implemented backends without implying remote support."""
    registry = NodeExecutionBackendRegistry()
    registry.register(InlineNodeExecutionBackend(inline_registry))
    registry.register(NodeProcessExecutionBackend(process_registry_factory))
    return registry
