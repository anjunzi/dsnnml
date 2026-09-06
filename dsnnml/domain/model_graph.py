"""Unified one-order/one-model recipe graph.

Legacy YAML files still describe primary/auxiliary tracks.  The adapter in
this module presents them as a single model graph, allowing the API and future
UI to move to the new contract without breaking existing training jobs.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ComponentKind(str, Enum):
    NEURAL_NETWORK = "neural_network"
    PHYSICS_CONSTRAINT = "physics_constraint"
    REDUCTION = "reduction"
    RECONSTRUCTION = "reconstruction"
    TRANSFORM = "transform"
    OUTPUT = "output"


class TrainingMode(str, Enum):
    STAGED = "staged"
    JOINT = "joint"


@dataclass(frozen=True)
class ComponentNode:
    node_id: str
    component: str
    kind: ComponentKind
    trainable: bool = False
    parameters: dict[str, Any] = field(default_factory=dict)
    input_ports: tuple[str, ...] = ()
    output_ports: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ComponentNode:
        return cls(
            node_id=str(raw["node_id"]),
            component=str(raw["component"]),
            kind=ComponentKind(raw["kind"]),
            trainable=bool(raw.get("trainable", False)),
            parameters=dict(raw.get("parameters", {})),
            input_ports=tuple(raw.get("input_ports", ())),
            output_ports=tuple(raw.get("output_ports", ())),
            metadata=dict(raw.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["input_ports"] = list(self.input_ports)
        data["output_ports"] = list(self.output_ports)
        return data


@dataclass(frozen=True)
class GraphEdge:
    source_node: str
    target_node: str
    source_port: str = "output"
    target_port: str = "input"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GraphEdge:
        return cls(
            source_node=str(raw["source_node"]),
            target_node=str(raw["target_node"]),
            source_port=str(raw.get("source_port", "output")),
            target_port=str(raw.get("target_port", "input")),
        )


class GraphValidationError(ValueError):
    def __init__(self, issues: Iterable[str]):
        self.issues = list(issues)
        super().__init__("; ".join(self.issues))


@dataclass(frozen=True)
class ModelGraph:
    graph_id: str
    name: str
    nodes: tuple[ComponentNode, ...]
    edges: tuple[GraphEdge, ...] = ()
    output_node: str = ""
    training_mode: TrainingMode = TrainingMode.STAGED
    schema_version: str = "1.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelGraph:
        graph = cls(
            graph_id=str(raw.get("graph_id", "")),
            name=str(raw.get("name", "")),
            nodes=tuple(ComponentNode.from_dict(n) for n in raw.get("nodes", ())),
            edges=tuple(GraphEdge.from_dict(e) for e in raw.get("edges", ())),
            output_node=str(raw.get("output_node", "")),
            training_mode=TrainingMode(raw.get("training_mode", "staged")),
            schema_version=str(raw.get("schema_version", "1.0")),
            metadata=dict(raw.get("metadata", {})),
        )
        graph.validate()
        return graph

    def validate(self) -> None:
        issues: list[str] = []
        if not self.graph_id:
            issues.append("graph_id is required")
        if not self.name:
            issues.append("name is required")
        if not self.nodes:
            issues.append("at least one node is required")
            raise GraphValidationError(issues)

        node_by_id: dict[str, ComponentNode] = {}
        for node in self.nodes:
            if not node.node_id:
                issues.append("node_id is required")
            elif node.node_id in node_by_id:
                issues.append(f"duplicate node_id: {node.node_id}")
            else:
                node_by_id[node.node_id] = node

        incoming_ports: set[tuple[str, str]] = set()
        adjacency = {node_id: [] for node_id in node_by_id}
        indegree = {node_id: 0 for node_id in node_by_id}
        for edge in self.edges:
            if edge.source_node not in node_by_id:
                issues.append(f"edge source does not exist: {edge.source_node}")
                continue
            if edge.target_node not in node_by_id:
                issues.append(f"edge target does not exist: {edge.target_node}")
                continue
            if edge.source_node == edge.target_node:
                issues.append(f"self-loop is not allowed: {edge.source_node}")
                continue
            source = node_by_id[edge.source_node]
            target = node_by_id[edge.target_node]
            if source.output_ports and edge.source_port not in source.output_ports:
                issues.append(
                    f"unknown source port: {edge.source_node}.{edge.source_port}"
                )
            if target.input_ports and edge.target_port not in target.input_ports:
                issues.append(
                    f"unknown target port: {edge.target_node}.{edge.target_port}"
                )
            port_key = (edge.target_node, edge.target_port)
            if port_key in incoming_ports:
                issues.append(
                    f"target port has multiple inputs: {edge.target_node}.{edge.target_port}"
                )
            incoming_ports.add(port_key)
            adjacency[edge.source_node].append(edge.target_node)
            indegree[edge.target_node] += 1

        if self.output_node not in node_by_id:
            issues.append(f"output_node does not exist: {self.output_node}")
        elif adjacency.get(self.output_node):
            issues.append("output_node must be a sink")
        else:
            reverse = {node_id: [] for node_id in node_by_id}
            for source_id, targets in adjacency.items():
                for target_id in targets:
                    reverse[target_id].append(source_id)
            reaches_output: set[str] = set()
            stack = [self.output_node]
            while stack:
                node_id = stack.pop()
                if node_id in reaches_output:
                    continue
                reaches_output.add(node_id)
                stack.extend(reverse[node_id])
            orphaned = sorted(
                node.node_id
                for node in self.nodes
                if node.kind is not ComponentKind.PHYSICS_CONSTRAINT
                and node.node_id not in reaches_output
            )
            if orphaned:
                issues.append(
                    f"nodes do not contribute to output_node: {', '.join(orphaned)}"
                )

        constraints = [
            node for node in self.nodes if node.kind is ComponentKind.PHYSICS_CONSTRAINT
        ]
        for constraint in constraints:
            target_id = constraint.parameters.get("target_node")
            target = node_by_id.get(str(target_id))
            if target is None:
                issues.append(
                    f"constraint {constraint.node_id} target_node does not exist: {target_id}"
                )
            elif not target.trainable:
                issues.append(
                    f"constraint {constraint.node_id} must target a trainable node"
                )

        queue = [node_id for node_id, degree in indegree.items() if degree == 0]
        visited = 0
        while queue:
            node_id = queue.pop(0)
            visited += 1
            for target_id in adjacency[node_id]:
                indegree[target_id] -= 1
                if indegree[target_id] == 0:
                    queue.append(target_id)
        if visited != len(node_by_id):
            issues.append("model graph must be acyclic")

        if issues:
            raise GraphValidationError(issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph_id": self.graph_id,
            "name": self.name,
            "training_mode": self.training_mode.value,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
            "output_node": self.output_node,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TrainingStage:
    stage_id: str
    node_ids: tuple[str, ...]
    trainable: bool
    cacheable: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["node_ids"] = list(self.node_ids)
        return data


@dataclass(frozen=True)
class ExecutionPlan:
    graph_id: str
    training_mode: TrainingMode
    stages: tuple[TrainingStage, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "training_mode": self.training_mode.value,
            "stages": [stage.to_dict() for stage in self.stages],
        }


class ExecutionPlanner:
    @staticmethod
    def build(graph: ModelGraph) -> ExecutionPlan:
        graph.validate()
        computational = [
            n for n in graph.nodes if n.kind is not ComponentKind.PHYSICS_CONSTRAINT
        ]
        if graph.training_mode is TrainingMode.JOINT:
            return ExecutionPlan(
                graph_id=graph.graph_id,
                training_mode=graph.training_mode,
                stages=(
                    TrainingStage(
                        stage_id="joint",
                        node_ids=tuple(node.node_id for node in computational),
                        trainable=any(node.trainable for node in computational),
                        cacheable=False,
                    ),
                ),
            )

        node_by_id = {node.node_id: node for node in computational}
        adjacency = {node_id: [] for node_id in node_by_id}
        indegree = {node_id: 0 for node_id in node_by_id}
        for edge in graph.edges:
            if edge.source_node in node_by_id and edge.target_node in node_by_id:
                adjacency[edge.source_node].append(edge.target_node)
                indegree[edge.target_node] += 1

        ready = [node_id for node_id, degree in indegree.items() if degree == 0]
        stages: list[TrainingStage] = []
        stage_number = 1
        while ready:
            current = tuple(ready)
            nodes = [node_by_id[node_id] for node_id in current]
            stages.append(
                TrainingStage(
                    stage_id=f"stage-{stage_number}",
                    node_ids=current,
                    trainable=any(node.trainable for node in nodes),
                    cacheable=all(not node.trainable for node in nodes),
                )
            )
            next_ready: list[str] = []
            for node_id in current:
                for target_id in adjacency[node_id]:
                    indegree[target_id] -= 1
                    if indegree[target_id] == 0:
                        next_ready.append(target_id)
            ready = next_ready
            stage_number += 1

        return ExecutionPlan(
            graph_id=graph.graph_id,
            training_mode=graph.training_mode,
            stages=tuple(stages),
        )


@dataclass(frozen=True)
class ProductionOrder:
    order_id: str
    name: str
    recipe_snapshot: ModelGraph
    data_bindings: dict[str, Any]
    acceptance_criteria: Any = field(default_factory=dict)
    created_by: str = ""
    schema_version: str = "1.0"

    def validate(self) -> None:
        from dsnnml.domain.artifacts import ArtifactBindingSet

        if not self.order_id:
            raise ValueError("order_id is required")
        if not self.name:
            raise ValueError("name is required")
        self.recipe_snapshot.validate()
        ArtifactBindingSet.from_raw(self.recipe_snapshot, self.data_bindings)

    def to_dict(self) -> dict[str, Any]:
        from dsnnml.domain.artifacts import ArtifactBindingSet

        self.validate()
        bindings = ArtifactBindingSet.from_raw(
            self.recipe_snapshot,
            self.data_bindings,
        )
        return {
            "schema_version": self.schema_version,
            "order_id": self.order_id,
            "name": self.name,
            "recipe_snapshot": self.recipe_snapshot.to_dict(),
            "data_bindings": bindings.to_dict(),
            "acceptance_criteria": copy.deepcopy(self.acceptance_criteria),
            "created_by": self.created_by,
            "output_asset_count": 1,
        }


class LegacyModelGraphAdapter:
    """Convert the old primary/auxiliary config into one canonical model graph."""

    @staticmethod
    def from_training_config(cfg: Any) -> ModelGraph:
        nodes: list[ComponentNode] = []
        edges: list[GraphEdge] = []
        outputs: list[str] = []

        primary = getattr(cfg.model, "primary", None)
        if primary is not None:
            nodes.append(
                ComponentNode(
                    node_id="primary_network",
                    component=primary.architecture,
                    kind=ComponentKind.NEURAL_NETWORK,
                    trainable=True,
                    parameters=dict(primary.config or {}),
                    metadata={"legacy_role": "primary"},
                )
            )
            outputs.append("primary_network")

        auxiliary = getattr(cfg.model, "auxiliary", None)
        if auxiliary is not None:
            nodes.extend(
                [
                    ComponentNode(
                        node_id="auxiliary_reducer",
                        component="PODReducer",
                        kind=ComponentKind.REDUCTION,
                        parameters={
                            "n_modes": (auxiliary.config or {}).get("pod_modes")
                        },
                        metadata={"legacy_role": "auxiliary"},
                    ),
                    ComponentNode(
                        node_id="auxiliary_network",
                        component=auxiliary.architecture,
                        kind=ComponentKind.NEURAL_NETWORK,
                        trainable=True,
                        parameters=dict(auxiliary.config or {}),
                        metadata={"legacy_role": "auxiliary"},
                    ),
                    ComponentNode(
                        node_id="auxiliary_reconstruction",
                        component="PODDecoder",
                        kind=ComponentKind.RECONSTRUCTION,
                        metadata={"legacy_role": "auxiliary"},
                    ),
                ]
            )
            edges.extend(
                [
                    GraphEdge("auxiliary_reducer", "auxiliary_network"),
                    GraphEdge("auxiliary_network", "auxiliary_reconstruction"),
                ]
            )
            outputs.append("auxiliary_reconstruction")

        pinn = getattr(cfg.model, "pinn", None)
        if pinn is not None and pinn.enabled:
            target = "auxiliary_network" if auxiliary is not None else "primary_network"
            nodes.append(
                ComponentNode(
                    node_id="physics_constraints",
                    component="PINNConstraint",
                    kind=ComponentKind.PHYSICS_CONSTRAINT,
                    parameters={
                        "target_node": target,
                        "equations": list(pinn.equations),
                        "lambda_pde": pinn.lambda_pde,
                        "lambda_bc": pinn.lambda_bc,
                        "weight_strategy": pinn.weight_strategy,
                    },
                    metadata={"training_only": True},
                )
            )

        if len(outputs) == 1:
            output_node = outputs[0]
        else:
            output_node = "model_output"
            nodes.append(
                ComponentNode(
                    node_id=output_node,
                    component="LegacyCompositeOutput",
                    kind=ComponentKind.OUTPUT,
                    metadata={
                        "compatibility_bridge": True,
                        "warning": "Legacy primary/auxiliary package; migrate to an explicit recipe.",
                    },
                )
            )
            for index, source in enumerate(outputs):
                edges.append(
                    GraphEdge(source, output_node, target_port=f"input_{index}")
                )

        graph = ModelGraph(
            graph_id=f"legacy-{getattr(cfg, 'subject_id', '') or 'model'}",
            name=getattr(cfg, "subject_name", "") or "Legacy model recipe",
            nodes=tuple(nodes),
            edges=tuple(edges),
            output_node=output_node,
            training_mode=TrainingMode.STAGED,
            metadata={
                "source": "legacy_config",
                "deprecated_terms": ["subject", "primary", "auxiliary"],
            },
        )
        graph.validate()
        return graph
