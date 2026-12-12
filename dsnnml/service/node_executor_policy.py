"""Service-owned selection policy for graph-node execution backends."""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from dsnnml.service.node_runner import NodeExecutionEnvelope

PROCESS_CAPABLE_COMPONENTS = frozenset(
    {
        "PODReducer",
        "PODProjection",
        "PODIdentification",
        "DMDReducer",
        "KrylovReducer",
        "BalancedTruncationReducer",
        "FieldSurrogate",
        "GNNTopologyModel",
        "PODDecoder",
        "LSTMBlackbox",
        "RBFLifter",
        "TransformerAnomalyDetector",
        "ModalTruncationCompensator",
        "CNNFieldEncoder",
        "JointTemporalField",
        "SACAgent",
    }
)


class NodeExecutorKind(str, Enum):  # noqa: UP042 -- Preserve qualified Python display and plain JSON value.
    """Execution backends that are implemented by the service today."""

    def __format__(self, format_spec):
        # Python 3.8 otherwise formats the str mixin value, unlike Python 3.12.
        return format(str(self), format_spec)

    INLINE = "inline"
    NODE_PROCESS = "node_process"


@dataclass(frozen=True)
class NodeExecutorSelection:
    """Deterministic executor choice plus a stable internal reason."""

    executor: NodeExecutorKind
    reason: str


class NodeExecutorPolicy:
    """Choose an executor without trusting graph-supplied routing hints.

    Local live payloads and disabled process isolation are hard safety
    constraints.  Service-owned node overrides are considered only after
    those checks, followed by the component-level production default.
    """

    def __init__(
        self,
        *,
        process_components: _typing.FrozenSet[str] = PROCESS_CAPABLE_COMPONENTS,
        node_overrides: _typing.Union[Mapping[str, _typing.Union[NodeExecutorKind, str]], None] = None,
    ) -> None:
        components = frozenset(process_components)
        if not all(
            isinstance(component, str) and component.strip()
            for component in components
        ):
            raise ValueError(
                "process-capable components must be non-empty strings"
            )
        unsupported = sorted(components - PROCESS_CAPABLE_COMPONENTS)
        if unsupported:
            raise ValueError(
                "process-capable components do not have spawn-safe handlers: "
                + ", ".join(unsupported)
            )
        overrides: _typing.Dict[str, NodeExecutorKind] = {}
        for node_id, raw_executor in dict(node_overrides or {}).items():
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError("node executor override node_id is required")
            try:
                overrides[node_id] = NodeExecutorKind(raw_executor)
            except ValueError as exc:
                raise ValueError(
                    f"unsupported node executor override for {node_id}: "
                    f"{raw_executor}"
                ) from exc
        self.process_components = components
        self.node_overrides = overrides

    def select(
        self,
        envelope: NodeExecutionEnvelope,
        *,
        process_isolation_enabled: bool,
        has_local_payload: bool,
    ) -> NodeExecutorSelection:
        """Select one implemented backend for a validated node envelope."""
        envelope.validate()
        if not isinstance(process_isolation_enabled, bool):
            raise TypeError("process_isolation_enabled must be a boolean")
        if not isinstance(has_local_payload, bool):
            raise TypeError("has_local_payload must be a boolean")
        if not process_isolation_enabled:
            return NodeExecutorSelection(
                NodeExecutorKind.INLINE,
                "process_isolation_disabled",
            )
        if has_local_payload:
            return NodeExecutorSelection(
                NodeExecutorKind.INLINE,
                "local_payload_requires_inline",
            )

        override = self.node_overrides.get(envelope.node_id)
        if override is NodeExecutorKind.INLINE:
            return NodeExecutorSelection(
                NodeExecutorKind.INLINE,
                "node_override_inline",
            )
        if override is NodeExecutorKind.NODE_PROCESS:
            if envelope.component not in self.process_components:
                raise ValueError(
                    "node override requests node_process for a component "
                    "without a spawn-safe handler: "
                    f"{envelope.node_id} ({envelope.component})"
                )
            return NodeExecutorSelection(
                NodeExecutorKind.NODE_PROCESS,
                "node_override_node_process",
            )

        if envelope.component in self.process_components:
            return NodeExecutorSelection(
                NodeExecutorKind.NODE_PROCESS,
                "component_process_capable",
            )
        return NodeExecutorSelection(
            NodeExecutorKind.INLINE,
            "component_inline_only",
        )
