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


@pytest.mark.parametrize("raw", [
    "dataset-v2", {"id": "dataset-v2"},
    {"artifact_id": "dataset-v2", "id": "other"},
    {"artifact_id": 123}, {"artifact_id": " "},
    {"artifact_id": "dataset-v2", "metadata": []},
    {"artifact_id": "dataset-v2", "uri": None},
    {"artifact_id": "dataset-v2", "extra": True},
])
def test_ambiguous_artifact_references_are_rejected(raw):
    with pytest.raises(ValueError):
        ArtifactRef.from_value(raw)


@pytest.mark.parametrize("name", ["training_data", "unknown.snapshots", "pod.unknown"])
def test_binding_requires_declared_node_and_port(name):
    with pytest.raises(ValueError):
        ArtifactBindingSet.from_raw(_graph(), {name: {"artifact_id": "dataset-v2"}})


def test_binding_cannot_invent_input_for_node_without_ports():
    graph = ModelGraph(
        graph_id="no-input", name="no input",
        nodes=(ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION),),
        output_node="pod",
    )
    with pytest.raises(ValueError, match="unknown data input port"):
        ArtifactBindingSet.from_raw(graph, {"pod.snapshots": {"artifact_id": "dataset"}})


def test_graph_ports_require_external_binding_and_reject_conflicts():
    with pytest.raises(ValueError, match="missing data bindings"):
        ArtifactBindingSet.from_raw(_graph(), {})
    with pytest.raises(ValueError, match="conflicts with graph edge"):
        ArtifactBindingSet.from_raw(
            _graph(),
            {
                "pod.snapshots": {"artifact_id": "dataset"},
                "network.coefficients": {"artifact_id": "illegal-external-input"},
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


@pytest.mark.parametrize("length", [240, 280])
@pytest.mark.parametrize("operation", ["create", "read"])
def test_long_local_artifact_keeps_plain_identity_and_checksum(tmp_path, length, operation):
    from dsnnml._paths import io_path

    directory = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    io_path(directory).mkdir()
    path = directory / "published-model-with-checksum.onnx"
    payload = b"synthetic artifact bytes"
    io_path(path).write_bytes(payload)
    expected = "sha256:" + hashlib.sha256(payload).hexdigest()
    if operation == "create":
        artifact = ArtifactRef.from_local_file("model", path, kind="model", format="onnx")
        assert artifact.uri == path.as_uri() and artifact.checksum == expected
    else:
        artifact = ArtifactRef("model", uri=path.as_uri(), checksum=expected)
    assert artifact.local_path() == path
    assert ArtifactRef.from_value(artifact.to_dict()).local_path() == path
    io_path(path).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        artifact.local_path()
    assert artifact.local_path(verify_checksum=False) == path
    assert io_path(path).read_bytes() == b"tampered"
    with pytest.raises(FileNotFoundError):
        ArtifactRef.from_local_file("missing", directory / "missing")
