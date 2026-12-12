import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.recovery_capabilities import EPOCH_COMPONENTS, recovery_capabilities
from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import _EPOCH_COMPONENTS
from tests.service.test_cnn_api import _recipe

ROOT = Path(__file__).resolve().parents[2]


def compile_graph(raw):
    graph = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_epoch_declarations_match_registered_runtime_paths():
    assert EPOCH_COMPONENTS | {"CNNFieldEncoder"} == _EPOCH_COMPONENTS


@pytest.mark.parametrize("batch,hpo,incremental,expected,status", [
    (0, False, False, ["completed_epoch"], "conditional"),
    (1, False, False, ["completed_batch"], "conditional"),
    (0, True, False, ["completed_candidate", "candidate_epoch"], "conditional"),
    (1, True, False, ["completed_candidate", "candidate_batch"], "conditional"),
    (0, False, True, [], "not_evaluated"),
])
def test_cnn_variants_are_not_conflated(batch, hpo, incremental, expected, status):
    graph = _recipe()
    parameters = graph["nodes"][0]["parameters"]
    if batch:
        parameters["checkpoint_interval_batches"] = batch
    if hpo:
        parameters["hpo"] = {"max_trials": 1, "timeout_seconds": 60, "seed": 42,
                             "search_space": {"lr": [0.001]}}
    if incremental:
        parameters["incremental"] = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
                                     "model_sha256": "b" * 64, "reason": "test"}
    report = recovery_capabilities(compile_graph(graph))
    assert report["checkpoint_eligibility"] == "not_evaluated"
    requirements = " ".join(report["requirements_zh"])
    assert "不读取订单级training_control" in requirements
    assert "预检不是执行许可" in requirements
    node = report["nodes"][0]
    assert node["internal_progress_status"] == status
    assert node["granularities"] == expected
    if hpo:
        assert "受监督CPU直接失败Run" in node["description_zh"]
        assert "缺失或损坏证据拒绝" in node["description_zh"]
    elif not incremental:
        assert "显式失败retry" in node["description_zh"]
        assert "不改用其它索引来源或从头训练" in node["description_zh"]
        assert "fresh/retrain" in node["description_zh"]


@pytest.mark.parametrize("path", sorted((ROOT / "sample_data").rglob("production_order*.json")),
                         ids=lambda path: path.parent.name + "/" + path.name)
def test_every_shipped_graph_has_conservative_node_declarations(tmp_path, path):
    graph = json.loads(path.read_text(encoding="utf-8"))["recipe_snapshot"]
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/model-graphs/validate", json={"graph": graph}).json()
        assert response["production_ready"], response
        recovery = response["training_capabilities"]["recovery"]
        assert {node["node_id"] for node in recovery["nodes"]} == {node["node_id"] for node in graph["nodes"]}
        assert recovery["checkpoint_eligibility"] == "not_evaluated"
        if response["execution_shape"] == "image_classification_v1":
            assert recovery["stage_reuse"] == "unsupported"
            assert recovery["possible_outcomes"] == ["recovery_rejected"]
            assert len(recovery["nodes"]) == 1
            assert recovery["nodes"][0]["internal_progress_status"] == "unsupported"
            assert recovery["nodes"][0]["granularities"] == []
        for node in recovery["nodes"]:
            if response["execution_shape"] == "same_grid_temporal_v1" and node["component"] == "LSTMBlackbox":
                assert node["internal_progress_status"] == "conditional"
                assert node["granularities"] == ["completed_epoch"]
                assert "仅CPU" in node["description_zh"]
            elif response["execution_shape"] == "joint_temporal_v1":
                assert node["internal_progress_status"] == "conditional"
                assert node["granularities"] == ["completed_epoch"]
            elif response["execution_shape"] == "sac_simulation_v1":
                assert node["internal_progress_status"] == "conditional"
                assert node["granularities"] == ["completed_episode"]
                assert "仅CPU" in node["description_zh"]
            elif response["execution_shape"] == "same_grid_temporal_v1":
                assert node["internal_progress_status"] == "unsupported"
                assert not node["granularities"]
            elif node["component"] in EPOCH_COMPONENTS:
                assert node["granularities"] == ["completed_epoch"]
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("key,value", [("epochs", 257), ("batch_size", 1025)])
def test_temporal_large_budget_does_not_advertise_epoch_recovery(key, value):
    from tests.service.test_temporal_field_api import recipe

    graph = recipe()
    graph["nodes"][1]["parameters"][key] = value
    node = recovery_capabilities(compile_graph(graph))["nodes"][1]
    assert node["internal_progress_status"] == "unsupported"


def test_global_catalog_requires_graph_and_aggregate_stays_consistent(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        modes = client.get("/capabilities/training-modes").json()
        report = modes["recovery"]
        assert report["scope"] == "service" and report["nodes"] == []
        assert report["stage_reuse"] == "runtime_verification_required"
        assert "recovery_rejected" in report["possible_outcomes"]
        requirements = " ".join(report["requirements_zh"])
        assert "GET /capabilities/cnn-training-control" in requirements
        assert "POST /jobs/{job_id}/retry/validate" in requirements
        assert "同根剩余预算" in requirements
        aggregate = client.get("/capabilities/training-parameters").json()
        assert aggregate["training_capabilities"] == modes
        invalid = client.post("/model-graphs/validate", json={"graph": {}}).json()
        assert invalid["training_capabilities"] is None
