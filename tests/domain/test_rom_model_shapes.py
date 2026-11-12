"""ROM stages and frequency-loop templates against minimal actual CPU reductions."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.algorithm_definition import CONTRACTS, validate_algorithm_definition
from dsnnml.domain.model_shapes import infer_model_shapes


def parameters(component, designed=False, order=2):
    config = dict(order=order)
    if component == "KrylovReducer":
        config["expansion_point"] = 0.
    if not designed:
        return config
    raw = dict(schema_version="1.0", component_id="custom:rom-shape", component_version="1", display_name="降阶结构",
               base_component=component, configuration=dict(config, contract=CONTRACTS[component]))
    return {"component_definition": validate_algorithm_definition(raw, require_digest=False)}


def system(m=1, p=1, early=False):
    import torch

    from dsnnml.models.reduction.state_space import StateSpaceModel

    n = 4
    a = -torch.eye(n, dtype=torch.float64) if early else -torch.diag(torch.arange(1, n + 1, dtype=torch.float64))
    b = torch.arange(1, n * m + 1, dtype=torch.float64).reshape(n, m) / 10
    c = torch.arange(1, p * n + 1, dtype=torch.float64).reshape(p, n) / 10
    return StateSpaceModel(a, b, c, torch.zeros(p, m, dtype=torch.float64))


def assert_references(report):
    values = {**{"input_shapes." + k: v for k, v in report["input_shapes"].items()},
              **{"buffer_shapes." + k: v for k, v in report["buffer_shapes"].items()}}
    for row in report["layers"]:
        if row["input_source"]:
            assert row["input_shape"] == values[row["input_source"]]
        for key, ref in row["side_input_sources"].items():
            assert row["side_input_shapes"][key] == values[ref]
        values[f'layers[{row["index"]}].output_shape'] = row["output_shape"]
        for key, shape in row.get("additional_output_shapes", {}).items():
            values[f'layers[{row["index"]}].additional_output_shapes.{key}'] = shape
        assert row["parameter_count"] == 0 and row["module_path"] is None
        if row["operation_kind"] == "algorithm":
            assert row["description_zh"]


@pytest.mark.parametrize("component,m,p,early", [
    ("KrylovReducer", 1, 1, False), ("KrylovReducer", 1, 1, True),
    ("BalancedTruncationReducer", 1, 1, False), ("BalancedTruncationReducer", 2, 3, False)])
@pytest.mark.parametrize("designed", [False, True])
def test_reduction_and_frequency_call(component, m, p, early, designed):
    import torch
    from torch.overrides import TorchFunctionMode

    from dsnnml.models.reduction import BalancedTruncationReducer, KrylovReducer

    full = system(m, p, early)
    original = {k: v.clone() for k, v in full.named_buffers()}
    reducer = KrylovReducer if component == "KrylovReducer" else BalancedTruncationReducer
    reduced, fit = reducer.reduce(full, order=2)
    rank = fit.reduced_order
    assert rank == (1 if early else 2)
    params = parameters(component, designed)
    before = copy.deepcopy(params)
    dims = dict(states=4, inputs=m, outputs=p, reduced_order=rank)
    result = infer_model_shapes(component, params, dims, mode="reduce")
    assert result["valid"] and result["shape_status"] == "exact" and result["execution_scope"] == "algorithm_stages"
    assert result["output_shapes"] == {k: list(v.shape) for k, v in reduced.named_buffers()}
    assert result["input_shapes"] == {k: list(v.shape) for k, v in full.named_buffers()}
    assert all(v == "float64" for v in result["output_dtypes"].values())
    assert_references(result)
    for count in (1, 3):
        report = infer_model_shapes(component, params, dict(dims, frequency_points=count), mode="transfer_function")
        s = torch.arange(1, count + 1, dtype=torch.float64).to(torch.complex128) * 1j
        calls = []

        class Capture(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                output = func(*args, **(kwargs or {}))
                if isinstance(output, torch.Tensor):
                    calls.append((func.__name__, list(output.shape), str(output.dtype).split(".")[-1]))
                return output

        with torch.no_grad(), Capture():
            actual = reduced.transfer_function(s)
        names = dict(AsComplexFrequency="as_tensor", FlattenFrequency="flatten", ToComplexA="to", ToComplexB="to",
                     ToComplexC="to", ToComplexD="to", ComplexIdentity="eye", ScaleIdentity="mul",
                     SubtractStateMatrix="sub", SolveFrequencySystem="linalg_solve", ApplyOutputMatrix="matmul",
                     AddFeedthrough="add", StackFrequencyResponses="stack")
        prefix, body, suffix = [], [], []
        for row in report["layers"]:
            if row["operation"] == "IterateFrequency":
                assert row["repeat_count"] == count and row["output_shape"] == []
                continue
            item = (names[row["operation"]], row["output_shape"], row["output_dtype"])
            (body if row.get("loop_group") else suffix if row["operation"] == "StackFrequencyResponses" else prefix).append(item)
        assert calls == prefix + body * count + suffix
        assert report["output_shapes"] == {"response": list(actual.shape)} == {"response": [count, p, m]}
        assert report["buffer_shapes"] == result["output_shapes"]
        assert report["output_dtypes"] == {"response": "complex128"}
        assert_references(report)
    assert params == before and sum(v.numel() for v in reduced.parameters()) == 0
    assert all(torch.equal(original[k], v) for k, v in full.named_buffers())


def test_bt_stages_match_actual_scipy_svd_and_projection(monkeypatch):
    import numpy as np

    from dsnnml.models.reduction import balanced_truncation as module

    seen = {"gramians": [], "cholesky": [], "svd": []}
    for name, destination, target in (("solve_continuous_lyapunov", "gramians", module),
                                      ("cholesky", "cholesky", module), ("svd", "svd", np.linalg)):
        original = getattr(target, name)

        def wrapped(*args, _original=original, _destination=destination, **kwargs):
            out = _original(*args, **kwargs)
            seen[_destination].append(out)
            return out

        monkeypatch.setattr(target, name, wrapped)
    full = system(2, 3)
    reduced, _ = module.BalancedTruncationReducer.reduce(full, 2)
    report = infer_model_shapes("BalancedTruncationReducer", {"order": 2}, dict(states=4, inputs=2, outputs=3), mode="reduce")
    rows = {r["operation"]: r for r in report["layers"]}
    assert [list(v.shape) for v in seen["gramians"]] == [[4, 4], [4, 4]]
    lc, lo = seen["cholesky"]
    u, sv, vh = seen["svd"][0]
    assert rows["SingularValueDecomposition"]["output_shape"] == list(sv.shape)
    assert rows["SingularValueDecomposition"]["additional_output_shapes"] == dict(U=list(u.shape), Vh=list(vh.shape))
    scale = np.diag(1 / np.sqrt(sv[:2]))
    tr, tl = lc @ vh.T[:, :2] @ scale, lo @ u[:, :2] @ scale
    assert rows["RightBalancingTransform"]["output_shape"] == list(tr.shape)
    assert rows["LeftBalancingTransform"]["output_shape"] == list(tl.shape)
    assert np.allclose(reduced.A.numpy(), tl.T @ full.A.numpy() @ tr)
    assert np.allclose(reduced.B.numpy(), tl.T @ full.B.numpy())
    assert np.allclose(reduced.C.numpy(), full.C.numpy() @ tr)


def test_krylov_basis_actual_rank_and_projected_matrices(monkeypatch):
    import torch

    from dsnnml.models.reduction import krylov as module

    original, bases = torch.cat, []

    def capture(items, *args, **kwargs):
        out = original(items, *args, **kwargs)
        if kwargs.get("dim") == 1:
            bases.append(out)
        return out

    monkeypatch.setattr(torch, "cat", capture)
    full = system(early=True)
    reduced, _ = module.KrylovReducer.reduce(full, 3)
    basis = bases[0]
    unknown = infer_model_shapes("KrylovReducer", {"order": 3}, dict(states=4, inputs=1, outputs=1), mode="reduce")
    assert unknown["output_shapes"]["A"] == ["R", "R"] and unknown["shape_status"] == "data_dependent"
    known = infer_model_shapes("KrylovReducer", {"order": 3}, dict(states=4, inputs=1, outputs=1, reduced_order=basis.shape[1]), mode="reduce")
    row = next(r for r in known["layers"] if r["operation"] == "ArnoldiBasis")
    assert row["output_shape"] == list(basis.shape) == [4, 1]
    assert torch.allclose(reduced.A, basis.T @ full.A @ basis)
    assert torch.allclose(reduced.B, basis.T @ full.B) and torch.allclose(reduced.C, full.C @ basis)


@pytest.mark.parametrize("component,params,dims,mode,field", [
    ("KrylovReducer", {}, {}, "forward", "mode"),
    ("KrylovReducer", {}, {}, "reduce", "parameters.order"),
    ("KrylovReducer", {"order": True}, {}, "reduce", "parameters.order"),
    ("KrylovReducer", {"order": 4097}, {}, "reduce", "parameters.order"),
    ("KrylovReducer", {"order": 2, "tol": 1e-6}, {}, "reduce", "parameters.tol"),
    ("KrylovReducer", {"order": 2, "expansion_point": float("nan")}, {}, "reduce", "parameters.expansion_point"),
    ("KrylovReducer", {"order": 4}, dict(states=4, inputs=1, outputs=1), "reduce", "parameters.order"),
    ("KrylovReducer", {"order": 2}, dict(states=4, inputs=2, outputs=1), "reduce", "task_dimensions"),
    ("KrylovReducer", {"order": 2}, dict(states=4, inputs=1, outputs=2), "reduce", "task_dimensions"),
    ("KrylovReducer", {"order": 2}, dict(states=4, inputs=1, outputs=1, reduced_order=3), "reduce", "task_dimensions.reduced_order"),
    ("KrylovReducer", {"order": 2}, dict(states=4, inputs=1, outputs=1, frequency_points=0), "transfer_function", "task_dimensions.frequency_points"),
    ("KrylovReducer", {"order": 2}, dict(states=4, inputs=1, outputs=1, frequency_points=3), "reduce", "task_dimensions"),
    ("BalancedTruncationReducer", {"order": 2}, dict(states=4, inputs=1, outputs=1, reduced_order=1), "reduce", "task_dimensions.reduced_order"),
    ("BalancedTruncationReducer", {"order": 2}, dict(states=4, inputs=0, outputs=1), "reduce", "task_dimensions.inputs"),
    ("BalancedTruncationReducer", {"order": 2}, dict(states=10000, inputs=1, outputs=1), "reduce", "task_dimensions"),
])
def test_rom_rejects_unsupported_and_conflicting_inputs(component, params, dims, mode, field):
    report = infer_model_shapes(component, params, dims, mode=mode)
    assert not report["valid"] and report["error_items"][0]["field"] == field


@pytest.mark.parametrize("component", ["KrylovReducer", "BalancedTruncationReducer"])
def test_saved_identity_and_symbolic_frequency(component):
    params = parameters(component, True)
    dims = dict(states=4, inputs=1, outputs=1)
    report = infer_model_shapes(component, params, dims, mode="transfer_function")
    assert report["valid"] and report["output_shapes"]["response"] == ["F", 1, 1]
    assert report["shape_status"] == ("data_dependent" if component == "KrylovReducer" else "symbolic")
    assert report["parameter_count"] == 0 and report["definition_sha256"] == params["component_definition"]["definition_sha256"]
    assert not infer_model_shapes(component, dict(params, order=2), dims, mode="reduce")["valid"]
    params["component_definition"]["definition_sha256"] = "0" * 64
    assert not infer_model_shapes(component, params, dims, mode="reduce")["valid"]
    one = infer_model_shapes(component, {"order": 1}, dims, mode="reduce")
    assert one["shape_status"] == "exact" and one["output_shapes"]["A"] == [1, 1]


def test_loop_is_bounded_description_and_published_examples_are_valid():
    result = infer_model_shapes("KrylovReducer", {"order": 2},
        dict(states=4, inputs=1, outputs=1, frequency_points=1000000), mode="transfer_function")
    assert result["valid"] and len(result["layers"]) == 14
    assert result["output_shapes"]["response"] == [1000000, 1, 1]
    for name in ("krylov_reduce_shape_request.json", "bt_reduce_shape_request.json", "rom_frequency_shape_request.json"):
        body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
        report = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
        assert report["valid"] and report["parameter_count"] == 0
