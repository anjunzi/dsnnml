"""Public regression reports separate per-output accuracy from raw diagnostics.

Pure mapping adapter: never modifies training/checkpoint metrics or its input.
"""

from copy import deepcopy

from dsnnml.training.metric_validity import build_validity

CONTRACT = "regression-evaluation-v2"
NATIVE_ERRORS = frozenset({"rmse", "mae", "mse", "max_error", "max_abs_error", "relative_l2"})


def regression_evaluation(evaluation):
    result = deepcopy(evaluation)
    if result.get("metric_contract") == CONTRACT:
        return result
    summary = result.setdefault("summary", {})
    native = {name: summary.pop(name) for name in list(summary) if name in NATIVE_ERRORS}
    if not result.get("per_variable"):
        # A flattened field/transfer score is not an output-wise macro score.
        native.update({name: summary.pop(name) for name in ("r2", "mape") if name in summary})
    result["metric_contract"] = CONTRACT
    if not result.get("metric_validity"):
        # No guesses from a finite score, filenames or diagnostic conventions.
        result["metric_validity"] = build_validity({})
    result["diagnostics"] = {"raw_aggregate": native, "acceptance_eligible": False,
        "description_zh": "原始量纲汇总/整体向量误差，仅用于诊断；不是无量纲综合精度，不用于跨变量验收。"}
    result["metric_policy"] = {
        "r2": "1-SSE/SST; no epsilon; summary macro only when per_variable is available",
        "r2_undefined": "n<2: 0; constant target: exact prediction 1, otherwise 0; diagnostic convention only",
        "mape": "ratio; mean(abs(error)/abs(target)); exact zero target alone uses 1e-8 fallback",
        "acceptance": "逐变量、逐单位验收；R²/MAPE必须通过metric_validity校验，缺证据、无效或仅诊断数值不得通过必需验收项。",
        "summary": "R²/MAPE仅为逐输出等权平均，不是业务综合评分；尚未定义无量纲综合误差评分。",
    }
    return result


def internal_metric_summary(evaluation):
    """Recover numeric runtime diagnostics, never use to construct UI scores."""
    return {**evaluation.get("diagnostics", {}).get("raw_aggregate", {}),
            **evaluation["summary"]}
