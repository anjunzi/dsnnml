"""Bounded declared-prediction evaluation; no model execution or provenance claim."""

import math
from dataclasses import asdict

import torch

from dsnnml.eval.benchmark import (
    BenchmarkCase,
    BenchmarkRunner,
    MetricSpec,
    auc_score,
    f1_score,
    mape,
    max_rel_error,
    r2_score,
    rmse,
)

METRICS = {"r2": (r2_score, "ge"), "rmse": (rmse, "le"), "mape": (mape, "le"),
           "max_rel_error": (max_rel_error, "le"), "f1": (f1_score, "ge"), "auc": (auc_score, "ge")}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def evaluate_benchmark(cases):
    """One explicit scalar output per case, at most 2048 rows and 8192 total."""
    if not isinstance(cases, list) or not 1 <= len(cases) <= 16:
        raise ValueError("requires 1..16 benchmark cases")
    specifications, predictions, identities = [], {}, []
    total = 0
    for case in cases:
        required = {"name", "predictions", "targets", "metrics", "pass_rule", "min_pass", "output_name", "output_unit"}
        if not isinstance(case, dict) or set(case) != required:
            raise ValueError("benchmark case fields mismatch")
        for key in ("name", "output_name", "output_unit"):
            value = case[key]
            if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 128:
                raise ValueError("benchmark names and units must be explicit")
        name = case["name"]
        if name in predictions:
            raise ValueError("duplicate benchmark case name")
        values, targets = case["predictions"], case["targets"]
        if (not isinstance(values, list) or not isinstance(targets, list) or not 1 <= len(values) <= 2048
                or len(values) != len(targets) or any(not _number(v) for v in values + targets)):
            raise ValueError("requires equal finite scalar prediction/target lists")
        total += len(values)
        if total > 8192:
            raise ValueError("benchmark total sample budget exceeded")
        yp, yt = torch.tensor(values, dtype=torch.float64), torch.tensor(targets, dtype=torch.float64)
        metrics = case["metrics"]
        if not isinstance(metrics, list) or not 1 <= len(metrics) <= 6:
            raise ValueError("requires 1..6 metrics")
        specs, names = [], set()
        for metric in metrics:
            if not isinstance(metric, dict) or set(metric) != {"name", "threshold"}:
                raise ValueError("benchmark metric fields mismatch")
            key, threshold = metric["name"], metric["threshold"]
            if not isinstance(key, str) or key not in METRICS or key in names or not _number(threshold):
                raise ValueError("invalid or duplicate metric")
            names.add(key)
            if (key in {"f1", "auc"} and not 0 <= threshold <= 1
                    or key == "r2" and threshold > 1
                    or key in {"rmse", "mape", "max_rel_error"} and threshold < 0):
                raise ValueError("invalid metric threshold")
            if key == "r2" and (len(targets) < 2 or float((yt - yt.mean()).square().sum()) == 0):
                raise ValueError("R2 requires at least two nonconstant targets")
            if key in {"mape", "max_rel_error"} and bool((yt == 0).any()):
                raise ValueError("relative metrics require nonzero targets")
            if key in {"f1", "auc"}:
                if not set(targets) <= {0, 1} or bool(((yp < 0) | (yp > 1)).any()):
                    raise ValueError("binary metrics require binary labels and scores in [0,1]")
                if key == "auc" and set(targets) != {0, 1}:
                    raise ValueError("AUC requires both classes")
            fn, direction = METRICS[key]
            specs.append(MetricSpec(key, fn, threshold, direction))
        rule, minimum = case["pass_rule"], case["min_pass"]
        if (rule not in ("all", "any", "atleast") or type(minimum) is not int
                or not 1 <= minimum <= len(specs) or rule != "atleast" and minimum != 1):
            raise ValueError("invalid pass rule/min_pass")
        specifications.append(BenchmarkCase(name, specs, rule, minimum))
        predictions[name] = (yp, yt)
        identities.append({"name": name, "sample_count": len(values), "output_name": case["output_name"],
                           "output_unit": case["output_unit"], "pass_rule": rule, "min_pass": minimum})
    report = BenchmarkRunner(specifications).evaluate(predictions)
    if any(not math.isfinite(m.value) for c in report.cases for m in c.metric_results):
        raise ValueError("benchmark metrics overflow or are undefined")
    return {"contract": "declared-prediction-benchmark-v1", "report": asdict(report), "cases": identities,
            "submitted_samples": total, "model_execution_verified": False, "dataset_binding_verified": False,
            "training_performed": False, "limitations": [
                "仅计算调用方声明的预测/真值，未认证模型执行、数据来源或业务批准。",
                "每用例为单一标量输出；不自动展平多输出、序列或场数据。",
                "MAPE为百分数，max_rel_error为比例，分母为abs(target)，拒绝零真值；R²无固定分母下限；RMSE与输出同单位。",
                "F1使用score>0.5，边界0.5为负类；无正预测/正标签时返回0，AUC必须同时有两类。",
                "通过仅表示声明阈值满足；不等于四级认证、置信区间、性能压力测试或生产批准。"]}
