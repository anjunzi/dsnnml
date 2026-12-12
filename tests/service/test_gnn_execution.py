from __future__ import annotations

import typing as _typing
from pathlib import Path

import numpy as np
import pytest
import yaml

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.gnn_execution import build_graph_native_field_snapshot

_ROOT = Path(__file__).parent.parent.parent


def _profile() -> GraphExecutionProfile:
    raw = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "field_surrogate_staged.yaml")
        .read_text(encoding="utf-8")
    )
    network = next(
        node for node in raw["nodes"] if node["node_id"] == "network"
    )
    network["parameters"].update(
        {
            "n_rings": 2,
            "n_sectors": 4,
            "hidden_dim": 8,
            "n_layers": 1,
        }
    )
    graph = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def _write_npz(path: Path, *, field_dim: int = 8) -> Path:
    rng = np.random.default_rng(7)
    conditions = rng.standard_normal((40, 4)).astype("float32")
    fields = rng.standard_normal((40, field_dim)).astype("float32")
    np.savez(path, conditions=conditions, fields=fields)
    return path


def _bindings(profile, snapshots: Path, conditions: _typing.Union[Path, None] = None):
    conditions = conditions or snapshots
    return ArtifactBindingSet.from_raw(
        profile.graph,
        {
            "pod.snapshots": {
                "artifact_id": "field-data-v1",
                "uri": snapshots.as_uri(),
                "format": "npz",
            },
            "network.conditions": {
                "artifact_id": "field-data-v1",
                "uri": conditions.as_uri(),
                "format": "npz",
            },
        },
    )


def test_build_graph_native_field_snapshot(tmp_path):
    profile = _profile()
    source = _write_npz(tmp_path / "field.npz")

    snapshot = build_graph_native_field_snapshot(
        profile,
        _bindings(profile, source),
    )

    assert snapshot.conditions.shape == (40, 4)
    assert snapshot.fields.shape == (40, 8)
    assert snapshot.n_rings == 2
    assert snapshot.n_sectors == 4
    assert snapshot.pinn is not None
    assert snapshot.pinn.equations == [
        "mass_conservation",
        "momentum_conservation",
    ]
    assert snapshot.source_path == source


@pytest.mark.parametrize("changed", [
    {"equations": ["unknown"]}, {"equations": ["mass_conservation", "mass_conservation"]},
    {"equations": ["momentum_conservation", "momentum_smoothness"]},
    {"weight_strategy": "gradnorm"}, {"weight_strategy": "learnable"},
])
def test_graph_field_physics_rejects_ignored_or_duplicated_rules(tmp_path, changed):
    profile = _profile()
    constraint = next(node for node in profile.graph.nodes if node.component == "PINNConstraint")
    constraint.parameters.update(changed)
    source = _write_npz(tmp_path / "field.npz")
    with pytest.raises(ValueError):
        build_graph_native_field_snapshot(profile, _bindings(profile, source))


def test_graph_native_field_requires_one_aligned_npz(tmp_path):
    profile = _profile()
    snapshots = _write_npz(tmp_path / "snapshots.npz")
    conditions = _write_npz(tmp_path / "conditions.npz")

    with pytest.raises(ValueError, match="same NPZ"):
        build_graph_native_field_snapshot(
            profile,
            _bindings(profile, snapshots, conditions),
        )


def test_graph_native_field_validates_topology_dimension(tmp_path):
    profile = _profile()
    source = _write_npz(tmp_path / "field.npz", field_dim=7)

    with pytest.raises(ValueError, match="n_rings"):
        build_graph_native_field_snapshot(
            profile,
            _bindings(profile, source),
        )


def test_graph_native_field_rejects_complex_arrays(tmp_path):
    profile = _profile()
    source = tmp_path / "complex.npz"
    np.savez(
        source,
        conditions=np.ones((40, 4), dtype=np.complex64),
        fields=np.ones((40, 8), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="real-valued"):
        build_graph_native_field_snapshot(
            profile,
            _bindings(profile, source),
        )
