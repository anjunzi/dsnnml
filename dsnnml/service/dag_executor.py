"""Deterministic staged execution for typed model-graph DAGs."""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass
from typing import Callable, Mapping

from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlan,
    ModelGraph,
    TrainingMode,
)
from dsnnml.service.node_runner import NodeExecutionResult


class DagExecutionPlanError(ValueError):
    """The supplied execution plan cannot safely execute the graph."""


@dataclass(frozen=True)
class DagExecutionOutcome:
    """Ordered node results plus the graph's declared output result."""

    execution_order: _typing.Tuple[str, ...]
    results: _typing.Dict[str, NodeExecutionResult]
    output_node: str

    @property
    def output_result(self) -> NodeExecutionResult:
        return self.results[self.output_node]


class StagedDagExecutor:
    """Execute a validated staged DAG without component-specific routing.

    Nodes in the same planner stage are currently dispatched serially in plan
    order.  This is intentional: the boundary is ready for a future parallel
    or remote executor, while today's artifact publication remains fully
    deterministic.
    """

    def __init__(self, graph: ModelGraph, plan: ExecutionPlan) -> None:
        self.graph = graph
        self.plan = plan
        self._nodes = {node.node_id: node for node in graph.nodes}
        self._computational = {
            node.node_id: node
            for node in graph.nodes
            if node.kind is not ComponentKind.PHYSICS_CONSTRAINT
        }
        self._validate()

    def _validate(self) -> None:
        self.graph.validate()
        if self.plan.graph_id != self.graph.graph_id:
            raise DagExecutionPlanError("execution plan does not belong to graph")
        if self.plan.training_mode is not TrainingMode.STAGED:
            raise DagExecutionPlanError("generic DAG execution requires staged mode")

        planned = [
            node_id
            for stage in self.plan.stages
            for node_id in stage.node_ids
        ]
        if len(planned) != len(set(planned)):
            raise DagExecutionPlanError("execution plan contains duplicate nodes")
        expected = set(self._computational)
        received = set(planned)
        if received != expected:
            missing = sorted(expected - received)
            unknown = sorted(received - expected)
            details = []
            if missing:
                details.append("missing=" + ",".join(missing))
            if unknown:
                details.append("unknown=" + ",".join(unknown))
            raise DagExecutionPlanError(
                "execution plan node set is invalid: " + "; ".join(details)
            )

        stage_by_node = {
            node_id: stage.stage_id
            for stage in self.plan.stages
            for node_id in stage.node_ids
        }

        for edge in self.graph.edges:
            source = self._nodes[edge.source_node]
            target = self._nodes[edge.target_node]
            if (
                source.kind is ComponentKind.PHYSICS_CONSTRAINT
                or target.kind is ComponentKind.PHYSICS_CONSTRAINT
            ):
                continue
            if stage_by_node[edge.source_node] == stage_by_node[edge.target_node]:
                raise DagExecutionPlanError(
                    "dependent DAG nodes cannot share a planner stage: "
                    f"{edge.source_node} -> {edge.target_node}"
                )
            if not source.output_ports or not target.input_ports:
                raise DagExecutionPlanError(
                    "generic DAG edges require declared source and target ports: "
                    f"{edge.source_node}.{edge.source_port} -> "
                    f"{edge.target_node}.{edge.target_port}"
                )

    def execute(
        self,
        execute_node: Callable[
            [ComponentNode, Mapping[str, NodeExecutionResult]],
            NodeExecutionResult,
        ],
        *,
        check_cancellation: _typing.Union[Callable[[str], None], None] = None,
    ) -> DagExecutionOutcome:
        """Dispatch every planned node and prove edge artifacts are present."""
        results: _typing.Dict[str, NodeExecutionResult] = {}
        execution_order: _typing.List[str] = []
        incoming = {
            node_id: {
                edge.source_node
                for edge in self.graph.edges
                if edge.target_node == node_id
                and edge.source_node in self._computational
            }
            for node_id in self._computational
        }
        outgoing = {
            node_id: [
                edge
                for edge in self.graph.edges
                if edge.source_node == node_id
                and edge.target_node in self._computational
            ]
            for node_id in self._computational
        }

        for stage in self.plan.stages:
            if check_cancellation is not None:
                check_cancellation(f"before_dag_stage:{stage.stage_id}")
            stage_nodes = set(stage.node_ids)
            for node_id in stage.node_ids:
                unresolved = incoming[node_id] - set(results)
                if unresolved:
                    if unresolved & stage_nodes:
                        reason = "same planner stage"
                    else:
                        reason = "an earlier planner stage"
                    raise DagExecutionPlanError(
                        f"node {node_id} requires upstream nodes from {reason}: "
                        + ", ".join(sorted(unresolved))
                    )
                if check_cancellation is not None:
                    check_cancellation(f"before_dag_node:{node_id}")
                node = self._computational[node_id]
                upstream_results = {
                    source_id: results[source_id]
                    for source_id in sorted(incoming[node_id])
                }
                result = execute_node(node, upstream_results)
                if not isinstance(result, NodeExecutionResult):
                    raise TypeError(
                        f"DAG node {node_id} returned "
                        f"{type(result).__name__}, expected NodeExecutionResult"
                    )
                if (
                    result.node_id != node_id
                    or result.component != node.component
                    or result.stage_id != stage.stage_id
                ):
                    raise DagExecutionPlanError(
                        f"DAG node result identity is invalid: {node_id}"
                    )
                required_ports = {
                    edge.source_port for edge in outgoing[node_id]
                }
                missing_ports = sorted(
                    required_ports - set(result.output_artifacts)
                )
                if missing_ports:
                    raise DagExecutionPlanError(
                        f"DAG node {node_id} did not publish required output "
                        "artifacts: " + ", ".join(missing_ports)
                    )
                results[node_id] = result
                execution_order.append(node_id)
                if check_cancellation is not None:
                    check_cancellation(f"after_dag_node:{node_id}")

        if self.graph.output_node not in results:
            raise DagExecutionPlanError(
                "graph output_node is not an executable DAG node: "
                f"{self.graph.output_node}"
            )
        return DagExecutionOutcome(
            execution_order=tuple(execution_order),
            results=results,
            output_node=self.graph.output_node,
        )
