"""Draft definitions do not open production execution or require training."""

import copy

import pytest

from dsnnml.domain.lstm_architecture import (
    lstm_architecture_plan,
    lstm_definition_schema,
    validate_lstm_definition,
)


def draft():
    return {"schema_version": "1.0", "component_id": "custom:lstm-small",
            "component_version": "1", "display_name": "小型时序组件",
            "base_component": "LSTMBlackbox", "architecture": {
                "contract": "lstm-stacked-v1", "hidden_dims": [8, 4], "dropout": 0}}


def test_identity_owned_and_canonical():
    raw = draft()
    before = copy.deepcopy(raw)
    pinned = validate_lstm_definition(raw, require_digest=False)
    assert raw == before
    assert validate_lstm_definition(pinned) == pinned
    raw["architecture"]["dropout"] = 0.0
    assert validate_lstm_definition(raw, require_digest=False) == pinned
    pinned["architecture"]["hidden_dims"][0] = 9
    assert raw == before
    with pytest.raises(ValueError, match="mismatch"):
        validate_lstm_definition(pinned, require_digest=False)
    with pytest.raises(ValueError):
        validate_lstm_definition(raw)


@pytest.mark.parametrize("value", [[], [True], [1.5], [0], [1025], [1] * 9, "8"])
def test_bad_widths(value):
    raw = draft()
    raw["architecture"]["hidden_dims"] = value
    with pytest.raises(ValueError, match="hidden_dims"):
        validate_lstm_definition(raw, require_digest=False)


@pytest.mark.parametrize("value", [True, -0.1, 1, float("nan"), float("inf"), "0.1"])
def test_bad_dropout(value):
    raw = draft()
    raw["architecture"]["dropout"] = value
    with pytest.raises(ValueError, match="dropout"):
        validate_lstm_definition(raw, require_digest=False)


@pytest.mark.parametrize("key,value", [("bidirectional", True), ("attention_heads", 4), ("code", "x")])
def test_no_unsupported_architecture_fields(key, value):
    raw = draft()
    raw["architecture"][key] = value
    with pytest.raises(ValueError):
        validate_lstm_definition(raw, require_digest=False)


def test_budget_and_identity_changes():
    raw = draft()
    pinned = validate_lstm_definition(raw, require_digest=False)
    plan = lstm_architecture_plan(pinned, 3, 2)
    assert plan["parameter_count"] == 4 * 8 * (3 + 8 + 2) + 4 * 4 * (8 + 4 + 2) + 4 * 2 + 2
    assert plan["production_training_supported"] is True
    for field in ("component_version", "display_name"):
        changed = copy.deepcopy(raw)
        changed[field] += "2"
        assert validate_lstm_definition(changed, require_digest=False)["definition_sha256"] != pinned["definition_sha256"]
    raw["architecture"]["hidden_dims"] = [1024] * 8
    with pytest.raises(ValueError, match="budget"):
        lstm_architecture_plan(validate_lstm_definition(raw, require_digest=False), 3, 2)
    with pytest.raises(ValueError, match="dimensions"):
        lstm_architecture_plan(pinned, True, 2)


def test_schema_is_owned_and_chinese():
    schema = lstm_definition_schema()
    assert all(p["description_zh"] for p in schema["properties"].values())
    schema["properties"].clear()
    assert lstm_definition_schema()["properties"]


def test_parameter_plan_matches_existing_cpu_model_without_training():
    import torch

    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig

    pinned = validate_lstm_definition(draft(), require_digest=False)
    with torch.random.fork_rng(devices=[]):
        model = LSTMBlackbox(LSTMBlackboxConfig(
            input_dim=3, output_dim=2, hidden_dims=[8, 4], dropout=0.0))
    assert lstm_architecture_plan(pinned, 3, 2)["parameter_count"] == sum(
        parameter.numel() for parameter in model.parameters())
    assert model.attention is None


def test_executor_rejects_incomplete_custom_lstm():
    from dsnnml.domain.execution import GraphExecutionProfile, ProductionReadinessError
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    graph = ModelGraph.from_dict({"graph_id": "draft", "name": "Draft", "training_mode": "staged",
        "nodes": [{"node_id": "lstm", "component": "LSTMBlackbox", "kind": "neural_network",
                   "trainable": True, "parameters": {"component_definition":
                       validate_lstm_definition(draft(), require_digest=False)}}],
        "edges": [], "output_node": "lstm"})
    with pytest.raises(ProductionReadinessError, match="standalone"):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_version_identity_changes_execution_digest_without_changing_dimensions():
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.stage_manifest import stage_fingerprint

    raw = draft()
    digests, stages = [], []
    for version in ("1", "2"):
        raw["component_version"] = version
        graph = ModelGraph.from_dict({"graph_id": "custom-lstm", "name": "custom", "training_mode": "staged",
            "nodes": [{"node_id": "lstm", "component": "LSTMBlackbox", "kind": "neural_network", "trainable": True,
                "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": {
                    "input_variables": ["x"], "output_variables": ["y"],
                    "component_definition": validate_lstm_definition(raw, require_digest=False)}}],
            "edges": [], "output_node": "lstm"})
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        digest = execution_config_digest(profile, {})
        digests.append(digest)
        stages.append(stage_fingerprint(profile, "LSTMBlackbox", inputs={}, execution_parameters={}, config_digest=digest))
    assert digests[0] != digests[1]
    assert stages[0] != stages[1]
