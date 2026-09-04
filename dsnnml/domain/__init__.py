"""Product-domain contracts shared by the API, orchestration, and UI."""

from dsnnml.domain.artifacts import (
    ArtifactBindingSet,
    ArtifactRef,
    GraphArtifactFlow,
)
from dsnnml.domain.component_registry import (
    COMPONENT_CATALOG_SCHEMA_VERSION,
    ComponentCapability,
    NodeContractCapability,
    PortCapability,
    component_catalog,
)
from dsnnml.domain.execution import (
    ExecutionShape,
    GraphExecutionProfile,
    ProductionReadinessError,
)
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlan,
    ExecutionPlanner,
    GraphEdge,
    GraphValidationError,
    LegacyModelGraphAdapter,
    ModelGraph,
    ProductionOrder,
    TrainingMode,
)

__all__ = [
    "ArtifactBindingSet",
    "ArtifactRef",
    "COMPONENT_CATALOG_SCHEMA_VERSION",
    "GraphArtifactFlow",
    "ComponentCapability",
    "ComponentKind",
    "ComponentNode",
    "NodeContractCapability",
    "PortCapability",
    "ExecutionPlan",
    "ExecutionPlanner",
    "ExecutionShape",
    "GraphEdge",
    "GraphValidationError",
    "GraphExecutionProfile",
    "LegacyModelGraphAdapter",
    "ModelGraph",
    "ProductionOrder",
    "ProductionReadinessError",
    "TrainingMode",
    "component_catalog",
]
