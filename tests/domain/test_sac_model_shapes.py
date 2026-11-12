"""Static SAC views match actual calls and parameter ownership, never training."""

import copy
import json
from pathlib import Path

import onnx  # noqa: F401 -- existing Windows native import order
import pytest

from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.sac_architecture import validate_sac_definition
from dsnnml.domain.sac_contract import sac_parameters

COMPONENT = "SACAgent"


def parameters(designed=False, depth=2):
    if not designed:
        return {"hidden": 8}
    definition = dict(schema_version="1.0", component_id="custom:sac-shape", component_version="1",
        display_name="策略结构验收", base_component=COMPONENT,
        architecture=dict(contract="sac-mlp-v1", actor_hidden_dims=[7, 5, 3, 2][:depth],
                          critic_hidden_dims=[9, 6, 4, 2][:depth], activation="relu"))
    return {"component_definition": validate_sac_definition(definition, require_digest=False)}


@pytest.mark.parametrize("mode", ["policy", "networks"])
@pytest.mark.parametrize("designed,depth", [(False, 2), (True, 1), (True, 2), (True, 4)])
@pytest.mark.parametrize("states,actions", [(1, 1), (2, 3), (16, 16)])
def test_actual_calls_layers_branches_and_parameter_ownership(mode, designed, depth, states, actions):
    import torch

    from dsnnml.models.drl.sac import SACAgent, SACConfig
    from dsnnml.training.sac_offline import DeterministicSACPolicy

    params = parameters(designed, depth)
    original = copy.deepcopy(params)
    report = infer_model_shapes(COMPONENT, params, dict(batch=2, state_dim=states, action_dim=actions), mode=mode)
    assert report["valid"], report
    assert report["execution_scope"] == ("single_call" if mode == "policy" else "network_inventory")
    agent = SACAgent(SACConfig(states, actions, hidden=params.get("hidden"),
                               component_definition=params.get("component_definition")))
    roots = {name: getattr(agent, name) for name in ("actor", "q1", "q2", "q1_t", "q2_t")}
    snapshots = {name: {k: v.clone() for k, v in model.state_dict().items()} for name, model in roots.items()}
    observed, handles = [], []
    captured = {}
    for root, model in roots.items():
        for path, module in model.named_modules():
            if not list(module.children()):
                def hook(module, inputs, output, path=root + "." + path):
                    observed.append((path, type(module).__name__, list(inputs[0].shape), list(output.shape),
                                     sum(v.numel() for v in module.parameters(recurse=False))))
                    captured[path] = (inputs[0].clone(), output.clone())
                handles.append(module.register_forward_hook(hook))
    state = torch.arange(2 * states, dtype=torch.float32).reshape(2, states) / 10
    action = torch.ones(2, actions) / 3
    try:
        with torch.no_grad():
            if mode == "policy":
                output = DeterministicSACPolicy(agent.actor)(state)
                outputs = {"action": list(output.shape)}
                assert torch.equal(output, torch.tanh(captured["actor.mean"][1]))
            else:
                mean, log_std = agent.actor(state)
                outputs = {"actor_mean": list(mean.shape), "actor_log_std": list(log_std.shape)}
                assert torch.equal(log_std, captured["actor.log_std"][1].clamp(-20, 2))
                for name in ("q1", "q2", "q1_t", "q2_t"):
                    outputs[name] = list(roots[name](state, action).shape)
                    assert torch.equal(captured[name + ".net.0"][0], torch.cat([state, action], dim=-1))
                outputs["alpha"] = list(agent.alpha.shape)
    finally:
        for handle in handles:
            handle.remove()
    assert observed == [(row["module_path"], row["operation"], row["input_shape"], row["output_shape"], row["parameter_count"])
                        for row in report["layers"] if row["operation_kind"] == "module"]
    assert outputs == report["output_shapes"]
    summary = report["parameter_summary"]
    counts = {name: sum(v.numel() for v in model.parameters()) for name, model in roots.items()}
    assert summary["actor_parameter_count"] == counts["actor"] == summary["policy_module_parameter_count"]
    assert summary["critic_parameter_count"] == counts["q1"] == counts["q2"] == counts["q1_t"] == counts["q2_t"]
    assert summary["temperature_parameter_count"] == agent.log_alpha.numel() == 1
    assert summary["total_network_parameter_count"] == sum(counts.values()) + 1
    assert summary["target_parameter_count"] == counts["q1_t"] + counts["q2_t"]
    owned = {id(v): v for opt in (agent.actor_opt, agent.q_opt, agent.alpha_opt)
             for group in opt.param_groups for v in group["params"]}
    assert summary["optimizer_parameter_count"] == sum(v.numel() for v in owned.values())
    assert not any(id(v) in owned for model in (agent.q1_t, agent.q2_t) for v in model.parameters())
    assert summary["deterministic_path_parameter_count"] == counts["actor"] - sum(v.numel() for v in agent.actor.log_std.parameters())
    assert report["parameter_count"] == sum(v["parameter_count"] for v in report["layers"])
    assert report["parameter_count"] == (counts["actor"] if mode == "policy" else sum(counts.values()) + 1)
    values = {"input_shapes." + key: value for key, value in report["input_shapes"].items()}
    values.update({"parameter_shapes." + key: value for key, value in report["parameter_shapes"].items()})
    for row in report["layers"]:
        assert row["input_shape"] == values[row["input_source"]]
        for key, ref in row["side_input_sources"].items():
            assert row["side_input_shapes"][key] == values[ref]
        values[f'layers[{row["index"]}].output_shape'] = row["output_shape"]
    for name, model in roots.items():
        assert all(torch.equal(value, snapshots[name][key]) for key, value in model.state_dict().items())
    assert all(not opt.state for opt in (agent.actor_opt, agent.q_opt, agent.alpha_opt))
    assert params == original


def test_production_defaults_symbols_identity_and_published_examples():
    params = sac_parameters({})
    report = infer_model_shapes(COMPONENT, {}, dict(state_dim=2, action_dim=1), mode="networks")
    assert report["valid"] and report["shape_status"] == "symbolic"
    assert report["layers"][0]["output_shape"] == ["B", params["hidden"]] == ["B", 32]
    assert report["parameter_count"] == 6087 and report["parameter_summary"]["optimizer_parameter_count"] == 3653
    assert report["output_shapes"]["alpha"] == [1]
    assert report["definition_sha256"] is None
    assert infer_model_shapes(COMPONENT, {}, dict(state_dim=2, action_dim=1), mode="policy")["request_sha256"] != report["request_sha256"]
    for mode in ("networks", "policy"):
        request = json.loads((Path(__file__).resolve().parents[2] / f"examples/api_integration/sac_{mode}_shape_request.json").read_text(encoding="utf-8"))
        result = infer_model_shapes(request["component"], request["parameters"], request["task_dimensions"], mode=request["mode"])
        assert result["valid"] and result["parameter_count"] == (567 if mode == "networks" else 114)


@pytest.mark.parametrize("field", ["state_dim", "action_dim"])
@pytest.mark.parametrize("value", [None, True, 0, 17, "2", 2., "S", float("nan")])
def test_dimensions_are_explicit_and_strict(field, value):
    dimensions = dict(state_dim=2, action_dim=1)
    dimensions[field] = value
    result = infer_model_shapes(COMPONENT, {}, dimensions, mode="policy")
    assert not result["valid"] and result["error_items"][0]["field"] == "task_dimensions." + field


@pytest.mark.parametrize("params", [{"hidden": v} for v in (True, 0, 257, 8., "8", None, [8])]
    + [{name: 1} for name in ("lr", "episodes", "gamma", "action_low", "state_dim", "actor_hidden_dims", "environment", "device")])
def test_non_structure_or_invalid_parameters_fail_closed(params):
    result = infer_model_shapes(COMPONENT, params, dict(state_dim=2, action_dim=1), mode="networks")
    assert not result["valid"] and result["shape_status"] == "unresolved"
    assert result["layers"] == [] and result["parameter_count"] is None
    assert result["error_items"][0]["field"].startswith("parameters.")


def test_identity_conflicts_and_mode_dimension_boundaries():
    params = parameters(True)
    for change in ({"hidden": 8}, {"component_definition": {**params["component_definition"], "definition_sha256": "0" * 64}}):
        result = infer_model_shapes(COMPONENT, {**params, **change}, dict(state_dim=2, action_dim=1), mode="policy")
        assert not result["valid"] and result["error_items"][0]["field"] == "parameters.component_definition"
    for mode in ("forward", "step", "sample", "update"):
        result = infer_model_shapes(COMPONENT, {}, dict(state_dim=2, action_dim=1), mode=mode)
        assert not result["valid"] and result["error_items"][0]["field"] == "mode"
    for key in ("sequence_length", "pod_modes", "spatial_shape"):
        result = infer_model_shapes(COMPONENT, {}, dict(state_dim=2, action_dim=1, **{key: 2}), mode="policy")
        assert not result["valid"] and result["error_items"][0]["field"] == "task_dimensions"
    for component in ("CNNFieldEncoder", "LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel"):
        result = infer_model_shapes(component, {}, mode="policy")
        assert not result["valid"] and result["error_items"][0]["field"] == "mode"


def test_maximum_architecture_large_batch_is_arithmetic_only():
    params = parameters(True, 4)
    definition = params["component_definition"]
    definition.pop("definition_sha256")
    definition["architecture"].update(actor_hidden_dims=[256]*4, critic_hidden_dims=[256]*4)
    params["component_definition"] = validate_sac_definition(definition, require_digest=False)
    result = infer_model_shapes(COMPONENT, params, dict(batch=1000000, state_dim=16, action_dim=16), mode="networks")
    assert result["valid"] and result["parameter_count"] == 1034277
    assert result["parameter_summary"]["optimizer_parameter_count"] == 622115
    assert result["definition_sha256"] == params["component_definition"]["definition_sha256"]


@pytest.mark.parametrize("bias,bound", [(-100., -20.), (100., 2.)])
def test_actor_clamp_and_policy_discards_log_std_without_sampling(bias, bound, monkeypatch):
    import torch

    from dsnnml.models.drl.sac import SquashedGaussianActor
    from dsnnml.training.sac_offline import DeterministicSACPolicy

    actor = SquashedGaussianActor(2, 1, 8)
    with torch.no_grad():
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(bias)
        mean, log_std = actor(torch.zeros(2, 2))
        assert torch.equal(log_std, torch.full((2, 1), bound))
        monkeypatch.setattr(actor, "sample", lambda *args: pytest.fail("policy must not sample"))
        assert torch.equal(DeterministicSACPolicy(actor)(torch.zeros(2, 2)), torch.tanh(mean))
    report = infer_model_shapes(COMPONENT, {"hidden": 8}, dict(state_dim=2, action_dim=1), mode="policy")
    assert report["layers"][-2]["operation"] == "ClampLogStd[-20,2]"
    assert report["layers"][-1]["input_source"] != f'layers[{report["layers"][-2]["index"]}].output_shape'
