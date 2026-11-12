"""Static LSTM call shapes against the real CPU model, including explicit state."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.domain.model_shapes import infer_model_shapes


def parameters(designed=False, widths=None, dropout=.2):
    widths = [8, 4] if widths is None else widths
    params = {"input_variables": ["p", "t"], "output_variables": ["f", "e"]}
    if designed:
        params["component_definition"] = validate_lstm_definition({
            "schema_version": "1.0", "component_id": "custom:shape-lstm", "component_version": "1",
            "display_name": "时序结构", "base_component": "LSTMBlackbox", "architecture": {
                "contract": "lstm-stacked-v1", "hidden_dims": widths, "dropout": dropout}}, require_digest=False)
    else:
        params.update(hidden_dims=widths, dropout=dropout)
    return params


@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("widths", [[3], [8, 4], [2] * 8])
@pytest.mark.parametrize("mode", ["forward", "step"])
@pytest.mark.parametrize("dropout", [0., .2])
def test_all_layers_states_counts_and_normalized_outputs_match_cpu(designed, widths, mode, dropout):
    import torch

    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    from dsnnml.models.lstm_designed import build_designed_lstm

    params = parameters(designed, widths, dropout)
    stats = dict(input_mean=[3., 4.], input_std=[2., 3.], output_mean=[5., 6.], output_std=[3., 4.])
    if designed:
        model = build_designed_lstm(params["component_definition"], input_variables=params["input_variables"],
            output_variables=params["output_variables"], seq_len=3, statistics=stats)
    else:
        model = LSTMBlackbox(LSTMBlackboxConfig(input_dim=2, output_dim=2, hidden_dims=widths,
            dropout=dropout, seq_len=3, **stats))
    model.eval()
    dims = {"batch": 2, "sequence_length": 3} if mode == "forward" else {}
    report = infer_model_shapes("LSTMBlackbox", params, dims, mode=mode)
    assert report["valid"] and report["shape_status"] == "exact", report
    assert model.attention is None
    observed, handles = [], []
    for path, module in model.named_modules():
        if path and not list(module.children()):
            def hook(module, inputs, output, path=path):
                state_in, state_out = {}, {}
                if isinstance(module, torch.nn.LSTM):
                    index = int(path.rsplit(".", 1)[1])
                    tensor, state = output
                    state_out = {f"state.h[{index}]": list(state[0].shape),
                                 f"state.c[{index}]": list(state[1].shape)}
                    if len(inputs) == 2:
                        state_in = {f"state.h[{index}]": list(inputs[1][0].shape),
                                    f"state.c[{index}]": list(inputs[1][1].shape)}
                else:
                    tensor = output
                observed.append((path, type(module).__name__, list(inputs[0].shape), list(tensor.shape),
                                 sum(p.numel() for p in module.parameters(recurse=False)), state_in, state_out))
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        if mode == "forward":
            prediction = model(torch.ones(2, 3, 2))
            assert list(report["output_shapes"]) == ["predictions"]
        else:
            state = model.init_inference_state(torch.device("cpu"))
            prediction, new_state = model.step(torch.ones(1, 2), state)
            for side, actual in (("input_shapes", state), ("output_shapes", new_state)):
                for i, (h, c) in enumerate(zip(actual.h, actual.c)):
                    assert report[side][f"state.h[{i}]"] == list(h.shape)
                    assert report[side][f"state.c[{i}]"] == list(c.shape)
                assert report[side]["state.kv_cache"] == list(actual.kv_cache.shape)
            assert new_state.kv_cache is state.kv_cache
    for handle in handles:
        handle.remove()
    expected = [(x["module_path"], x["operation"], x["input_shape"], x["output_shape"], x["parameter_count"],
                 x["state_input_shapes"], x["state_output_shapes"])
                for x in report["layers"] if x["operation_kind"] == "module"]
    assert expected == observed
    assert report["output_shapes"]["predictions"] == list(prediction.shape)
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert report["parameter_count"] == sum(x["parameter_count"] for x in report["layers"])
    assert report["layers"][0]["operation"] == "NormalizeInput"
    assert report["layers"][-1]["operation"] == "DenormalizeOutput"
    for left, right in zip(report["layers"], report["layers"][1:]):
        assert left["output_shape"] == right["input_shape"]
    with torch.no_grad():
        x = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
        whole = model(x)
        state = model.init_inference_state(torch.device("cpu"))
        steps = []
        for i in range(3):
            y, state = model.step(x[:, i, :], state)
            steps.append(y)
        assert torch.allclose(whole, torch.stack(steps, dim=1), atol=1e-6)


def test_symbolic_defaults_and_digest_ownership():
    params = parameters(True)
    before = copy.deepcopy(params)
    report = infer_model_shapes("LSTMBlackbox", params)
    assert report["valid"] and report["input_shapes"]["input"] == ["B", "T", 2]
    assert report["output_shapes"]["predictions"] == ["B", "T", 2]
    assert set(report["symbols"]) == {"B", "T"}
    assert report["definition_sha256"] == params["component_definition"]["definition_sha256"]
    assert report == infer_model_shapes("LSTMBlackbox", params) and params == before
    step = infer_model_shapes("LSTMBlackbox", params, mode="step")
    assert step["valid"] and step["request_sha256"] != report["request_sha256"]
    assert step["definition_sha256"] == report["definition_sha256"]
    params["seq_len"] = 3
    assert infer_model_shapes("LSTMBlackbox", params)["input_shapes"]["input"] == ["B", 3, 2]
    assert infer_model_shapes("LSTMBlackbox", params, mode="step")["input_shapes"]["input"] == [1, 2]


@pytest.mark.parametrize("mutation,dims,mode", [
    ({"hidden_dims": []}, {}, "forward"), ({"hidden_dims": [True]}, {}, "forward"),
    ({"hidden_dims": [1025]}, {}, "forward"), ({"hidden_dims": [2] * 9}, {}, "forward"),
    ({"dropout": True}, {}, "forward"), ({"dropout": .9}, {}, "forward"),
    ({"dropout": float("nan")}, {}, "forward"), ({"dropout": float("inf")}, {}, "forward"),
    ({"attention_heads": 4}, {}, "forward"), ({"epochs": 1}, {}, "forward"),
    ({"input_variables": ["a", " a"]}, {}, "forward"), ({"input_variables": ["\ud800"]}, {}, "forward"),
    ({"seq_len": True}, {}, "forward"), ({"seq_len": 0}, {}, "forward"),
    ({"seq_len": None}, {}, "forward"), ({"seq_len": 3}, {"sequence_length": 4}, "forward"),
    ({}, {"sequence_length": True}, "forward"), ({}, {"sequence_length": "3"}, "forward"),
    ({}, {"sequence_length": 1000001}, "forward"), ({}, {"spatial_shape": [3]}, "forward"),
    ({}, {"sequence_length": 1}, "step"), ({}, {"batch": "B"}, "step"),
    ({}, {"batch": 2}, "step"), ({}, {}, "unknown"),
])
def test_bad_or_irrelevant_parameters_fail_closed(mutation, dims, mode):
    params = parameters()
    params.update(mutation)
    report = infer_model_shapes("LSTMBlackbox", params, dims, mode=mode)
    assert not report["valid"] and report["shape_status"] == "unresolved"
    assert report["error_items"] and not report["layers"] and report["parameter_count"] is None


def test_parameter_budget_tampering_and_sole_structure_authority():
    params = parameters(widths=[1024] * 8)
    report = infer_model_shapes("LSTMBlackbox", params)
    assert report["error_items"][0]["code"] == "SHAPE_PARAMETER_BUDGET"
    for field, value in (("hidden_dims", [3]), ("dropout", 0)):
        params = parameters(True)
        params[field] = value
        assert not infer_model_shapes("LSTMBlackbox", params)["valid"]
    params = parameters(True)
    params["component_definition"]["architecture"]["dropout"] = .3
    assert not infer_model_shapes("LSTMBlackbox", params)["valid"]


@pytest.mark.parametrize("mode", ["forward", "step"])
def test_published_examples(mode):
    filename = "lstm_shape_request.json" if mode == "forward" else "lstm_step_shape_request.json"
    body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / filename).read_text("utf-8"))
    report = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
    assert report["valid"] and report["parameter_count"] == 618
    assert len(report["layers"]) == (7 if mode == "forward" else 9)


def test_builtin_defaults_and_huge_dimensions_are_only_arithmetic():
    params = {"input_variables": ["x"], "output_variables": ["y"]}
    report = infer_model_shapes("LSTMBlackbox", params, {"batch": 1000000, "sequence_length": 1000000})
    assert report["valid"] and report["input_shapes"]["input"] == [1000000, 1000000, 1]
    assert [x["output_shape"][-1] for x in report["layers"] if x["operation"] == "LSTM"] == [256, 128, 64]
    assert report["parameter_count"] == 4 * 256 * 259 + 4 * 128 * 386 + 4 * 64 * 194 + 65
