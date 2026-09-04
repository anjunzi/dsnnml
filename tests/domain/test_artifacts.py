from __future__ import annotations

import hashlib

import pytest

from dsnnml.domain.artifacts import (
    ArtifactBindingSet,
    ArtifactRef,
    GraphArtifactFlow,
)
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    GraphEdge,
    ModelGraph,
)


def _graph() -> ModelGraph:
    return ModelGraph(
        graph_id="artifact-graph",
        name="artifact graph",
        nodes=(
            ComponentNode(
                "pod",
                "PODReducer",
                ComponentKind.REDUCTION,
                input_ports=("snapshots",),
                output_ports=("coefficients",),
            ),
            ComponentNode(
                "network",
                "GNNTopologyModel",
                ComponentKind.NEURAL_NETWORK,
                input_ports=("coefficients",),
            ),
        ),
        edges=(
            GraphEdge(
                "pod",
                "network",
                source_port="coefficients",
                target_port="coefficients",
            ),
        ),
        output_node="network",
    )


def test_legacy_binding_roundtrips_without_response_shape_change():
    bindings = ArtifactBindingSet.from_raw(
        ModelGraph(
            graph_id="legacy",
            name="legacy",
            nodes=(
                ComponentNode(
                    "network",
                    "LSTMBlackbox",
                    ComponentKind.NEURAL_NETWORK,
                ),
            ),
            output_node="network",
        ),
        {"training_data": "dataset-v2"},
    )

    assert bindings.to_dict() == {"training_data": "dataset-v2"}


def test_graph_ports_require_external_binding_and_reject_conflicts():
    with pytest.raises(ValueError, match="missing data bindings"):
        ArtifactBindingSet.from_raw(_graph(), {})
    with pytest.raises(ValueError, match="conflicts with graph edge"):
        ArtifactBindingSet.from_raw(
            _graph(),
            {
                "pod.snapshots": "dataset",
                "network.coefficients": "illegal-external-input",
            },
        )


def test_structured_binding_resolves_local_file_and_verifies_checksum(tmp_path):
    source = tmp_path / "dataset.parquet"
    source.write_bytes(b"immutable-dataset")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    bindings = ArtifactBindingSet.from_raw(
        _graph(),
        {
            "pod.snapshots": {
                "artifact_id": "dataset-v3",
                "uri": source.as_uri(),
                "format": "parquet",
                "checksum": f"sha256:{digest}",
            }
        },
    )

    artifact = bindings.for_node("pod")["snapshots"]
    assert artifact.local_path() == source
    assert bindings.to_dict()["pod.snapshots"]["artifact_id"] == "dataset-v3"


def test_artifact_never_materializes_remote_uri():
    artifact = ArtifactRef.from_value(
        {"artifact_id": "remote-v1", "uri": "https://example.test/data.parquet"}
    )
    assert artifact.local_path() is None


def test_invalid_checksum_is_rejected():
    with pytest.raises(ValueError, match="SHA-256"):
        ArtifactRef.from_value({"artifact_id": "bad", "checksum": "1234"})


def test_graph_artifact_flow_resolves_external_and_upstream_ports(tmp_path):
    source = tmp_path / "snapshots.parquet"
    source.write_bytes(b"source")
    checkpoint = tmp_path / "pod.pt"
    checkpoint.write_bytes(b"pod-state")
    bindings = ArtifactBindingSet.from_raw(
        _graph(),
        {
            "pod.snapshots": {
                "artifact_id": "dataset-v1",
                "uri": source.as_uri(),
            }
        },
    )
    flow = GraphArtifactFlow(_graph(), bindings)

    assert flow.inputs_for_node("pod")["snapshots"].artifact_id == "dataset-v1"
    with pytest.raises(ValueError, match="has not been published"):
        flow.inputs_for_node("network")

    produced = ArtifactRef.from_local_file(
        "artifact-graph:pod:coefficients",
        checkpoint,
        format="application/x-pytorch",
    )
    flow.publish("pod", {"coefficients": produced})

    assert flow.inputs_for_node("network") == {"coefficients": produced}
    assert flow.to_dict()["pod.coefficients"]["checksum"].startswith("sha256:")


def test_graph_artifact_flow_rejects_unknown_output_port(tmp_path):
    source = tmp_path / "snapshots.parquet"
    source.write_bytes(b"source")
    output = tmp_path / "pod.pt"
    output.write_bytes(b"pod-state")
    flow = GraphArtifactFlow(
        _graph(),
        ArtifactBindingSet.from_raw(
            _graph(),
            {"pod.snapshots": {"artifact_id": "dataset", "uri": source.as_uri()}},
        ),
    )

    with pytest.raises(ValueError, match="unknown artifact output port"):
        flow.publish(
            "pod",
            {
                "wrong": ArtifactRef.from_local_file(
                    "wrong-output",
                    output,
                )
            },
        )


def test_stage_output_fingerprint_ignores_materialization_path(tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"same-stage-state")
    second.write_bytes(first.read_bytes())

    first_ref = ArtifactRef.from_local_file("pod:coefficients", first)
    second_ref = ArtifactRef.from_local_file("pod:coefficients", second)

    assert first_ref.to_dict()["uri"] != second_ref.to_dict()["uri"]
    assert first_ref.fingerprint_dict() == second_ref.fingerprint_dict()


def test_graph_artifact_flow_ignores_legacy_untyped_edges():
    graph = ModelGraph(
        graph_id="legacy-flow",
        name="legacy flow",
        nodes=(
            ComponentNode(
                "pod",
                "PODReducer",
                ComponentKind.REDUCTION,
            ),
            ComponentNode(
                "network",
                "GNNTopologyModel",
                ComponentKind.NEURAL_NETWORK,
            ),
        ),
        edges=(GraphEdge("pod", "network"),),
        output_node="network",
    )
    flow = GraphArtifactFlow(
        graph,
        ArtifactBindingSet.from_raw(graph, {}),
    )

    assert flow.inputs_for_node("network") == {}
