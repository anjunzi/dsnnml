from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.blackbox_execution import (
    build_graph_native_blackbox_config,
)
from dsnnml.training.config import (
    training_config_from_snapshot,
    training_config_snapshot,
)


def _profile(*, parameters=None, constraints=()):
    raw = {
        "graph_id": "graph-native-lstm",
        "name": "Graph-native LSTM",
        "nodes": [
            {
                "node_id": "network",
                "component": "LSTMBlackbox",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["predictions"],
                "parameters": parameters
                or {
                    "input_variables": ["speed", "fuel"],
                    "output_variables": ["thrust"],
                    "hidden_dims": [16, 8],
                    "seq_len": 12,
                    "stride": 3,
                    "epochs": 5,
                    "batch_size": 7,
                    "lr": 0.001,
                },
            },
            *constraints,
        ],
        "output_node": "network",
    }
    graph = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(
        graph,
        ExecutionPlanner.build(graph),
    )


def _bindings(profile, parquet_path: Path):
    return ArtifactBindingSet.from_raw(
        profile.graph,
        {
            "network.training_data": {
                "artifact_id": "blackbox-data-v1",
                "uri": parquet_path.as_uri(),
                "format": "parquet",
            }
        },
    )


def test_build_graph_native_blackbox_training_snapshot(tmp_path):
    data = tmp_path / "training.parquet"
    data.write_bytes(b"placeholder")
    profile = _profile(
        constraints=(
            {
                "node_id": "physics",
                "component": "PINNConstraint",
                "kind": "physics_constraint",
                "parameters": {
                    "target_node": "network",
                    "equations": ["mass_conservation"],
                    "lambda_pde": 0.25,
                },
            },
        )
    )

    cfg = build_graph_native_blackbox_config(
        profile,
        _bindings(profile, data),
        job_id="job-1",
        job_dir=tmp_path / "job-1",
    )

    assert cfg.job_id == "job-1"
    assert cfg.subject_id == "graph-native-lstm"
    assert cfg.data_pipeline.reader.source_path == str(data)
    assert cfg.data_pipeline.windower.seq_len == 12
    assert cfg.data_pipeline.windower.stride == 3
    assert cfg.training.epochs == 5
    assert cfg.training.batch_size == 7
    assert cfg.training.lr == pytest.approx(0.001)
    assert [v.name for v in cfg.model.primary.input_spec.variables] == [
        "speed",
        "fuel",
    ]
    assert [v.name for v in cfg.model.primary.output_spec.variables] == ["thrust"]
    assert cfg.model.pinn.enabled is True
    assert cfg.model.pinn.equations == ["mass_conservation"]
    assert cfg.model.pinn.lambda_pde == pytest.approx(0.25)
    restored = training_config_from_snapshot(training_config_snapshot(cfg))
    assert restored == cfg


@pytest.mark.parametrize("seed", [0, 19, 2**32 - 1])
def test_graph_native_blackbox_seed_is_preserved(tmp_path, seed):
    (tmp_path / "data.parquet").write_bytes(b"placeholder")
    profile = _profile(parameters={"input_variables": ["speed"], "output_variables": ["thrust"], "seed": seed})
    config = build_graph_native_blackbox_config(
        profile, _bindings(profile, tmp_path / "data.parquet"), job_id="job", job_dir=tmp_path / "job",
    )
    assert config.model.primary.config["seed"] == seed


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5, "19", None])
def test_graph_native_blackbox_rejects_invalid_seed(tmp_path, seed):
    (tmp_path / "data.parquet").write_bytes(b"placeholder")
    with pytest.raises((TypeError, ValueError), match="seed"):
        profile = _profile(parameters={"input_variables": ["speed"], "output_variables": ["thrust"], "seed": seed})
        build_graph_native_blackbox_config(
            profile, _bindings(profile, tmp_path / "data.parquet"), job_id="job", job_dir=tmp_path / "job",
        )


def test_graph_native_blackbox_rejects_invalid_split(tmp_path):
    data = tmp_path / "training.parquet"
    data.write_bytes(b"placeholder")
    profile = _profile(
        parameters={
            "input_variables": ["speed"],
            "output_variables": ["thrust"],
            "train_ratio": 0.8,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
        }
    )

    with pytest.raises(ValueError, match="must sum to 1"):
        build_graph_native_blackbox_config(
            profile,
            _bindings(profile, data),
            job_id="job-1",
            job_dir=tmp_path / "job-1",
        )


def test_graph_native_blackbox_rejects_remote_artifact():
    profile = _profile()
    bindings = ArtifactBindingSet.from_raw(
        profile.graph,
        {
            "network.training_data": {
                "artifact_id": "remote-data",
                "uri": "s3://bucket/training.parquet",
                "format": "parquet",
            }
        },
    )

    with pytest.raises(ValueError, match="cannot materialize remote"):
        build_graph_native_blackbox_config(
            profile,
            bindings,
            job_id="job-1",
            job_dir=Path("job-1"),
        )
