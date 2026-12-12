"""Per-node preparation and completion hooks for generic DAG execution."""

from __future__ import annotations

import json
import typing as _typing
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, MutableMapping, Protocol

from dsnnml.domain.model_graph import ComponentNode
from dsnnml.service.node_runner import NodeExecutionResult


@dataclass(frozen=True)
class NodeAdapterContext:
    """Inputs available while adapting one planned graph node."""

    node: ComponentNode
    profile: Any
    job_context: Any
    state: MutableMapping[str, Any]
    upstream_results: Mapping[str, NodeExecutionResult] = field(
        default_factory=dict
    )

    def validate(self) -> None:
        for node_id, result in self.upstream_results.items():
            if result.node_id != node_id:
                raise ValueError(
                    "upstream result identity does not match adapter context: "
                    f"{node_id}"
                )


@dataclass(frozen=True)
class NodeExecutionSpec:
    """Transport-safe runtime inputs produced before node dispatch."""

    runtime_metadata: _typing.Dict[str, Any] = field(default_factory=dict)
    dependency_artifacts: _typing.Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.runtime_metadata, dict):
            raise TypeError("node adapter runtime_metadata must be an object")
        try:
            json.dumps(
                self.runtime_metadata,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "node adapter runtime_metadata must be JSON serializable"
            ) from exc
        _validate_artifact_digests(
            self.dependency_artifacts,
            "node adapter dependency_artifacts",
        )


@dataclass(frozen=True)
class NodeExecutionCompletion:
    """Cache dependencies learned after a node has completed."""

    dependency_artifacts: _typing.Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        _validate_artifact_digests(
            self.dependency_artifacts,
            "node adapter completion dependency_artifacts",
        )


def _validate_artifact_digests(values: _typing.Dict[str, str], label: str) -> None:
    if not isinstance(values, dict):
        raise TypeError(f"{label} must be an object")
    for name, digest in values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} keys must be non-empty strings")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{label} contains an invalid SHA-256 digest: {name}")


class NodeExecutionAdapter(Protocol):
    """Prepare and finalize one graph-node execution."""

    def prepare(self, context: NodeAdapterContext) -> NodeExecutionSpec: ...

    def complete(
        self,
        context: NodeAdapterContext,
        result: NodeExecutionResult,
    ) -> NodeExecutionCompletion: ...


def _empty_completion(
    _context: NodeAdapterContext,
    _result: NodeExecutionResult,
) -> NodeExecutionCompletion:
    """Pickle-safe default completion hook for Windows spawn workers."""
    return NodeExecutionCompletion()


@dataclass(frozen=True)
class FunctionNodeExecutionAdapter:
    """Small adapter backed by testable preparation/completion functions."""

    prepare_function: Callable[[NodeAdapterContext], NodeExecutionSpec]
    complete_function: Callable[
        [NodeAdapterContext, NodeExecutionResult], NodeExecutionCompletion
    ] = _empty_completion

    def prepare(self, context: NodeAdapterContext) -> NodeExecutionSpec:
        return self.prepare_function(context)

    def complete(
        self,
        context: NodeAdapterContext,
        result: NodeExecutionResult,
    ) -> NodeExecutionCompletion:
        return self.complete_function(context, result)


class NodeExecutionAdapterRegistry:
    """Resolve node-specific adapters before component-level fallbacks."""

    def __init__(self) -> None:
        self._by_node_id: _typing.Dict[str, NodeExecutionAdapter] = {}
        self._by_component: _typing.Dict[str, NodeExecutionAdapter] = {}

    def register_node(
        self,
        node_id: str,
        adapter: NodeExecutionAdapter,
    ) -> None:
        self._register(self._by_node_id, node_id, adapter, "node_id")

    def register_component(
        self,
        component: str,
        adapter: NodeExecutionAdapter,
    ) -> None:
        self._register(
            self._by_component,
            component,
            adapter,
            "component",
        )

    @staticmethod
    def _register(target, key, adapter, label) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"node adapter {label} is required")
        if key in target:
            raise ValueError(f"node adapter already registered for {label}: {key}")
        target[key] = adapter

    def resolve(self, node: ComponentNode) -> NodeExecutionAdapter:
        adapter = self._by_node_id.get(node.node_id)
        if adapter is None:
            adapter = self._by_component.get(node.component)
        if adapter is None:
            raise KeyError(
                "no node execution adapter registered for "
                f"{node.node_id} ({node.component})"
            )
        return adapter

    def prepare(self, context: NodeAdapterContext) -> NodeExecutionSpec:
        context.validate()
        spec = self.resolve(context.node).prepare(context)
        if not isinstance(spec, NodeExecutionSpec):
            raise TypeError(
                "node execution adapter prepare() must return NodeExecutionSpec"
            )
        spec.validate()
        return spec

    def complete(
        self,
        context: NodeAdapterContext,
        result: NodeExecutionResult,
    ) -> NodeExecutionCompletion:
        if (
            result.node_id != context.node.node_id
            or result.component != context.node.component
        ):
            raise ValueError(
                "node result identity does not match adapter context: "
                f"{context.node.node_id}"
            )
        completion = self.resolve(context.node).complete(context, result)
        if not isinstance(completion, NodeExecutionCompletion):
            raise TypeError(
                "node execution adapter complete() must return "
                "NodeExecutionCompletion"
            )
        completion.validate()
        return completion
