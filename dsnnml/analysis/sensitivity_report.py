"""Bounded scalar sensitivity reports; transport and model loading stay outside."""

import math

import torch

from dsnnml.analysis.sensitivity import morris_screening, sobol_indices


def plan_sensitivity(request):
    """Validate before calling a model, return a detached, JSON-compatible plan."""
    allowed = {"method", "bounds", "input_names", "sample_count", "seed", "delta_frac"}
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError("sensitivity request contains unsupported fields")
    method = request.get("method")
    if method not in ("sobol", "morris"):
        raise ValueError("method must be sobol or morris")
    bounds = request.get("bounds")
    if not isinstance(bounds, list) or not 1 <= len(bounds) <= 32:
        raise ValueError("bounds must contain 1..32 input ranges")
    normalized = []
    for pair in bounds:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)
                or pair[0] >= pair[1] or not math.isfinite(pair[1] - pair[0])):
            raise ValueError("bounds require finite lo < hi and finite span")
        normalized.append([float(pair[0]), float(pair[1])])
    names = request.get("input_names")
    if (not isinstance(names, list) or len(names) != len(bounds)
            or any(not isinstance(name, str) or not name.strip() or len(name) > 128 for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("input_names must be unique nonempty names matching bounds")
    count, seed = request.get("sample_count"), request.get("seed", 0)
    if type(count) is not int or not 2 <= count <= 4096:
        raise ValueError("sample_count must be an integer in [2,4096]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    evaluations = count * (len(bounds) + (2 if method == "sobol" else 1))
    if evaluations > 65536:
        raise ValueError("sensitivity evaluation budget exceeds 65536 rows")
    delta = request.get("delta_frac", .1)
    if method == "sobol" and "delta_frac" in request:
        raise ValueError("delta_frac is only valid for morris")
    if type(delta) not in (int, float) or not math.isfinite(delta) or not 0 < delta <= 1:
        raise ValueError("delta_frac must be finite in (0,1]")
    plan = {"method": method, "bounds": normalized, "input_names": list(names),
            "sample_count": count, "seed": seed, "evaluation_rows": evaluations,
            "input_distribution": "independent_uniform"}
    if method == "morris":
        plan["delta_frac"] = float(delta)
    return plan


def sensitivity_report(predict, request, *, check_cancelled=None):
    """Analyze an internal stateless CPU scalar predictor, never caller-supplied code.

    The caller owns model identity/loading and output selection. Cancellation is
    cooperative between predictor calls, not an interruption of native inference.
    """
    plan = plan_sensitivity(request)
    observed = {"rows": 0, "minimum": math.inf, "maximum": -math.inf}

    def evaluate(values):
        if check_cancelled is not None:
            check_cancelled()
        if observed["rows"] + len(values) > plan["evaluation_rows"]:
            raise ValueError("predictor evaluation exceeded planned row budget")
        with torch.no_grad():
            output = predict(values)
        if (not isinstance(output, torch.Tensor) or output.device.type != "cpu"
                or output.is_complex() or output.dtype == torch.bool
                or tuple(output.shape) not in ((len(values),), (len(values), 1))):
            raise ValueError("predictor must return one real CPU scalar per input row")
        output = output.detach().to(dtype=torch.float64).reshape(-1)
        if not torch.isfinite(output).all():
            raise ValueError("predictor output contains non-finite values")
        observed["rows"] += len(values)
        observed["minimum"] = min(observed["minimum"], output.min().item())
        observed["maximum"] = max(observed["maximum"], output.max().item())
        return output

    common = dict(seed=plan["seed"], input_names=plan["input_names"])
    if plan["method"] == "sobol":
        result = sobol_indices(evaluate, plan["bounds"], n_samples=plan["sample_count"], **common)
        if observed["minimum"] == observed["maximum"]:
            raise ValueError("Sobol indices are undefined for constant sampled output")
        metrics = {"first_order": result.first_order, "total_order": result.total_order}
        estimator = "saltelli_first_jansen_total_mc_clipped_v1"
    else:
        result = morris_screening(evaluate, plan["bounds"], n_trajectories=plan["sample_count"],
                                  delta_frac=plan["delta_frac"], **common)
        metrics = {"mu_star": result.mu_star, "sigma": result.sigma}
        estimator = "random_base_one_factor_physical_derivative_v1"
    if any(not math.isfinite(value) for values in metrics.values() for value in values):
        raise ValueError("sensitivity estimator produced non-finite metrics")
    if observed["rows"] != plan["evaluation_rows"]:
        raise ValueError("sensitivity evaluation count differs from plan")
    if check_cancelled is not None:
        check_cancelled()
    return {"schema_version": "1.0", "plan": plan, "estimator": estimator,
            "evaluated_rows": observed["rows"], "metrics": metrics,
            "ranking": [plan["input_names"][i] for i in result.ranking()],
            "limitations_zh": [
                "输入按给定范围独立均匀采样；不代表真实联合分布或输入相关性。",
                "敏感性反映当前模型及选定输出，不是精度、因果关系或物理正确性认证。",
                "有限采样存在误差；当前报告不提供置信区间，Sobol沿用既有截断估计。",
                "Morris沿用随机基点逐因子物理量导数筛选；不同单位会影响排序，不是标准离散网格轨迹。",
            ]}
