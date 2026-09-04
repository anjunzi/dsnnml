from __future__ import annotations

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlan,
    ExecutionPlanner,
    GraphEdge,
    ModelGraph,
    TrainingMode,
    TrainingStage,
)
from dsnnml.service.dag_executor import (
    DagExecutionPlanError,
    StagedDagExecutor,
)
from dsnnml.service.node_runner import NodeExecutionResult


def _branched_graph() -> ModelGraph:
    return ModelGraph(
        graph_id="generic-branch",
        name="Generic branch",
        nodes=(
            ComponentNode(
                "left",
                "LeftReducer",
                ComponentKind.REDUCTION,
                output_ports=("left_features",),
            ),
            ComponentNode(
                "right",
                "RightReducer",
                ComponentKind.REDUCTION,
                output_ports=("right_features",),
            ),
            ComponentNode(
                "sink",
                "CombinedModel",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
                input_ports=("left_input", "right_input"),
                output_ports=("model",),
            ),
        ),
        edges=(
            GraphEdge(
                "left",
                "sink",
                "left_features",
                "left_input",
            ),
            GraphEdge(
                "right",
                "sink",
                "right_features",
                "right_input",
            ),
        ),
        output_node="sink",
    )


def _result(node, stage_id, tmp_path, *, publish=True):
    output_artifacts = {}
    if publish and node.node_id != "sink":
        port = node.output_ports[0]
        path = tmp_path / f"{node.node_id}.json"
        path.write_text(node.node_id, encoding="utf-8")
        output_artifacts[port] = ArtifactRef.from_local_file(
            f"generic-branch:{node.node_id}:{port}",
            path,
            format="application/json",
        )
    result = NodeExecutionResult(
        output_artifacts=output_artifacts,
        outputs={"summary": {"node_id": node.node_id}},
    )
    result.component = node.component
    result.node_id = node.node_id
    result.stage_id = stage_id
    return result


def test_staged_dag_executor_routes_branched_graph_in_plan_order(tmp_path):
    graph = _branched_graph()
    plan = ExecutionPlanner.build(graph)
    stage_by_node = {
        node_id: stage.stage_id
        for stage in plan.stages
        for node_id in stage.node_ids
    }
    seen_completed = []

    def execute(node, completed):
        seen_completed.append((node.node_id, tuple(completed)))
        return _result(node, stage_by_node[node.node_id], tmp_path)

    outcome = StagedDagExecutor(graph, plan).execute(execute)

    assert outcome.execution_order == ("left", "right", "sink")
    assert seen_completed == [
        ("left", ()),
        ("right", ()),
        ("sink", ("left", "right")),
    ]
    assert outcome.output_result.outputs["summary"] == {"node_id": "sink"}


def test_staged_dag_executor_rejects_missing_edge_artifact(tmp_path):
    graph = _branched_graph()
    plan = ExecutionPlanner.build(graph)
    stage_by_node = {
        node_id: stage.stage_id
        for stage in plan.stages
        for node_id in stage.node_ids
    }

    def execute(node, _completed):
        return _result(
            node,
            stage_by_node[node.node_id],
            tmp_path,
            publish=node.node_id != "left",
        )

    with pytest.raises(
        DagExecutionPlanError,
        match="left did not publish required output artifacts: left_features",
    ):
        StagedDagExecutor(graph, plan).execute(execute)


def test_staged_dag_executor_rejects_dependency_in_same_stage(tmp_path):
    graph = _branched_graph()
    plan = ExecutionPlan(
        graph_id=graph.graph_id,
        training_mode=TrainingMode.STAGED,
        stages=(
            TrainingStage(
                stage_id="invalid",
                node_ids=("left", "right", "sink"),
                trainable=True,
                cacheable=False,
            ),
        ),
    )

    with pytest.raises(
        DagExecutionPlanError,
        match="dependent DAG nodes cannot share a planner stage",
    ):
        StagedDagExecutor(graph, plan)


def test_staged_dag_executor_requires_typed_edge_ports():
    graph = ModelGraph(
        graph_id="untyped",
        name="Untyped",
        nodes=(
            ComponentNode("source", "Source", ComponentKind.REDUCTION),
            ComponentNode("sink", "Sink", ComponentKind.RECONSTRUCTION),
        ),
        edges=(GraphEdge("source", "sink"),),
        output_node="sink",
    )

    with pytest.raises(
        DagExecutionPlanError,
        match="generic DAG edges require declared source and target ports",
    ):
        StagedDagExecutor(graph, ExecutionPlanner.build(graph))
