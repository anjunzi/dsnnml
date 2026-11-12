"""Temporal derived design is read-only and respects production split rules."""
import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.temporal_design import plan_temporal_design
from dsnnml.service.app import create_app
from dsnnml.training.temporal_windows import plan_temporal_splits
from tests.domain.test_algorithm_definition import draft as pod_draft
from tests.domain.test_execution import _recipe
from tests.domain.test_lstm_architecture import draft as lstm_draft


def recipe(modes=2):
    graph, _ = _recipe("same_grid_temporal_staged.yaml")
    raw = graph.to_dict()
    draft = pod_draft("PODReducer")
    draft["configuration"]["n_modes"] = modes
    raw["nodes"][0]["parameters"] = {"component_definition": validate_algorithm_definition(draft, require_digest=False)}
    raw["nodes"][1]["parameters"] = {"component_definition": validate_lstm_definition(lstm_draft(), require_digest=False),
                                       "epochs": 2, "batch_size": 8, "lr": .001, "seed": 42}
    return raw


@pytest.mark.parametrize("rows,stride,modes", [(40, 1, 2), (41, 2, None), (80, 3, 1)])
def test_plan_matches_real_split_rules_without_mutation(rows, stride, modes):
    raw = recipe(modes)
    raw["metadata"]["temporal_data"]["stride"] = stride
    before = copy.deepcopy(raw)
    plan = plan_temporal_design(raw, rows)
    actual = plan_temporal_splits(np.arange(rows), sequence_length=3, stride=stride)
    for name, split in actual.items():
        assert plan["splits"][name] == {"start": split.start, "stop": split.stop,
                                        "rows": split.stop - split.start, "windows": len(split)}
    assert plan["pod_modes"] == (modes or 3)
    assert plan["network"]["layers"][0]["input_dim"] == plan["pod_modes"]
    assert plan["pod_modes_is_upper_bound"] == (modes is None)
    assert raw == before
    graph = ModelGraph.from_dict(raw)
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


@pytest.mark.parametrize("problem", ["digest", "duplicate", "rank", "window", "axis", "decoder", "candidate", "missing"])
def test_reject_invalid_design(tmp_path, problem):
    raw = recipe(4 if problem == "rank" else 2)
    if problem == "digest":
        raw["nodes"][0]["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif problem == "duplicate":
        raw["nodes"][1]["parameters"]["hidden_dims"] = [8]
    elif problem == "window":
        raw["metadata"]["temporal_data"]["sequence_length"] = 6
    elif problem == "axis":
        raw["metadata"]["temporal_data"]["point_ids"] = ["a", "a"]
    elif problem == "decoder":
        raw["nodes"][2]["parameters"] = {"basis": "file.pt"}
    elif problem == "candidate":
        raw["nodes"][1]["parameters"]["incremental"] = {}
    elif problem == "missing":
        raw["nodes"][1]["parameters"].pop("component_definition")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/composition-designs/pod-lstm/plan", json={"recipe_snapshot": raw, "total_rows": 40})
        assert response.status_code == 200 and not response.json()["valid"], response.text
        assert response.json()["error_items"]
        assert client.get("/jobs").json()["jobs"] == []


def test_http_never_fits_or_constructs_network(tmp_path, monkeypatch):
    from dsnnml.models.lstm_blackbox import LSTMBlackbox
    from dsnnml.models.reduction import PODReducer

    def forbidden(*args, **kwargs):
        pytest.fail("read-only design must not fit or construct models")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    monkeypatch.setattr(LSTMBlackbox, "__init__", forbidden)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = {"recipe_snapshot": recipe(), "total_rows": 40}
        result = client.post("/composition-designs/pod-lstm/plan", json=body)
        assert result.status_code == 200 and result.json()["valid"], result.text
        assert result.json()["production_training_supported"] and not result.json()["persisted"]
        for value in (True, "40", 1, 4.5):
            assert client.post("/composition-designs/pod-lstm/plan", json=dict(body, total_rows=value)).status_code == 422
        assert client.post("/composition-designs/pod-lstm/plan", json=dict(body, train=True)).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_existing_preset_still_compiles():
    graph, plan = _recipe("same_grid_temporal_staged.yaml")
    GraphExecutionProfile.compile(graph, plan)


@pytest.mark.parametrize("rows,stride,modes", [(40, 1, 2), (41, 2, None), (80, 3, 1)])
def test_design_and_shape_http_agree_without_promoting_rank_bound(tmp_path, monkeypatch, rows, stride, modes):
    import torch

    from dsnnml.models.reduction import PODReducer

    def forbidden(*args, **kwargs):
        pytest.fail("static planning must not construct, fit or schedule a model")

    raw = recipe(modes)
    raw["metadata"]["temporal_data"]["stride"] = stride
    original = copy.deepcopy(raw)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(PODReducer, "fit", forbidden)
        before_rng = torch.get_rng_state().clone()
        before_files = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        planned = client.post("/composition-designs/pod-lstm/plan", json={"recipe_snapshot": raw, "total_rows": rows})
        shaped = client.post("/model-graphs/infer-shapes", json={"graph": raw,
            "task_dimensions": {"batch": 2}, "input_shapes": {"pod.snapshots.times": [rows]}})
        assert planned.status_code == shaped.status_code == 200
        envelope, shape = planned.json(), shaped.json()
        assert envelope["valid"] and shape["valid"], (envelope, shape)
        assert not envelope["persisted"] and not shape["dispatch_authorized"]
        plan = envelope["plan"]
        assert shape["split_sizes"] == {name: split["rows"] for name, split in plan["splits"].items()}
        assert shape["window_counts"] == {name: split["windows"] for name, split in plan["splits"].items()}
        assert shape["output_shapes"] == {"next_field": [2, plan["field_features"]]}
        if modes is None:
            assert plan["pod_modes_is_upper_bound"]
            assert plan["network"]["parameter_count"] > 0
            assert shape["shape_status"] == "data_dependent" and shape["parameter_count"] is None
            assert shape["nodes"][1]["call"]["parameter_count"] is None
        else:
            assert not plan["pod_modes_is_upper_bound"] and plan["pod_modes"] == modes
            assert shape["shape_status"] == "exact"
            assert shape["parameter_count"] == plan["network"]["parameter_count"]
        assert raw == original and torch.equal(before_rng, torch.get_rng_state())
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
        assert before_files == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_fresh_order_identity_and_candidate_exclusion():
    from dsnnml.domain.initialization import execution_config_digest, initialization_policies

    graph = ModelGraph.from_dict(recipe())
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    first = {"initialization_policy": "fresh", "order_id": "first"}
    second = dict(first, order_id="second")
    assert "fresh" in initialization_policies(profile)
    assert execution_config_digest(profile, first) == execution_config_digest(profile, dict(first))
    assert execution_config_digest(profile, first) != execution_config_digest(profile, second)
    graph.nodes[1].parameters["incremental"] = {}
    assert initialization_policies(profile) == ["runtime_policy"]
    with pytest.raises(ValueError, match="fresh"):
        execution_config_digest(profile, first)
    preset, plan = _recipe("same_grid_temporal_staged.yaml")
    assert initialization_policies(GraphExecutionProfile.compile(preset, plan)) == ["runtime_policy", "fresh"]
