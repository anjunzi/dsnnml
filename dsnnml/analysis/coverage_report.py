"""Bounded coverage of declared operating envelopes, without file access."""

from dataclasses import asdict

import torch

from dsnnml.analysis.coverage import analyze_coverage


def coverage_report(samples, bounds, input_names, input_units, *, n_bins=10, boundary_band=.05):
    """Exclude whole out-of-envelope rows; never clamp them into occupied bins."""
    if not isinstance(bounds, list) or not 1 <= len(bounds) <= 16:
        raise ValueError("bounds must contain 1..16 ranges")
    dimensions = len(bounds)
    for labels in (input_names, input_units):
        if (not isinstance(labels, list) or len(labels) != dimensions
                or any(not isinstance(v, str) or not v.strip() or len(v) > 128 for v in labels)):
            raise ValueError("names and units must match bounds and be nonempty strings <=128 characters")
    if len(set(input_names)) != dimensions:
        raise ValueError("input_names must be unique")
    if type(n_bins) is not int or not 2 <= n_bins <= 64:
        raise ValueError("n_bins must be an integer in [2,64]")
    if type(boundary_band) not in (int, float) or not 0 < boundary_band <= .5:
        raise ValueError("boundary_band must be in (0,0.5]")
    if not isinstance(samples, list) or not 1 <= len(samples) <= 4096:
        raise ValueError("samples must contain 1..4096 rows")
    for matrix, width in ((bounds, 2), (samples, dimensions)):
        if any(not isinstance(row, list) or len(row) != width
               or any(type(v) not in (int, float) for v in row) for row in matrix):
            raise ValueError("samples and bounds must be rectangular real-number matrices")
    try:
        values = torch.tensor(samples, dtype=torch.float64)
        ranges = torch.tensor(bounds, dtype=torch.float64)
    except (OverflowError, RuntimeError) as exc:
        raise ValueError("numbers must be representable as finite float64") from exc
    span = ranges[:, 1] - ranges[:, 0]
    if not torch.isfinite(values).all() or not torch.isfinite(ranges).all() or not torch.isfinite(span).all() or not (span > 0).all():
        raise ValueError("samples and bounds must be finite with finite positive spans")
    outside = (values < ranges[:, 0]) | (values > ranges[:, 1])
    included = ~outside.any(dim=1)
    normalized = (values[included] - ranges[:, 0]) / span
    # Normalize in float64 before the legacy float32 kernel: physical units and
    # very small ranges must not encounter its legacy 1e-12 span clamp.
    report = asdict(analyze_coverage(normalized, [[0., 1.]] * dimensions,
                                    n_bins=n_bins, boundary_band=boundary_band,
                                    dim_names=input_names))
    for index, dim in enumerate(report["dims"]):
        lo, width = ranges[index, 0].item(), span[index].item()
        dim["empty_bins"] = [[lo + a * width, lo + b * width] for a, b in dim["empty_bins"]]
    return {"contract": "sample-coverage-report-v1", "report": report,
            "submitted_rows": len(samples), "included_rows": int(included.sum()),
            "excluded_rows": int((~included).sum()),
            "outside_rows_per_input": outside.sum(dim=0).tolist(),
            "bounds": ranges.tolist(), "input_names": list(input_names), "input_units": list(input_units),
            "n_bins": n_bins, "boundary_band": float(boundary_band),
            "out_of_bounds_policy": "exclude_whole_row", "persisted": False,
            "created_jobs": 0, "training_performed": False, "physical_semantics_verified": False,
            "limitations_zh": [
                "仅统计请求内样本，不绑定数据库、数据集文件或训练Run，也不自动选择数据切分。",
                "任意一列越界即排除整行；包线端点计入范围，越界样本不贡献边界覆盖。",
                "占据率分母是分箱数或两两网格数，不是样本数；全部越界时占据和边界覆盖为0。",
                "空箱左闭右开，最后一箱包含包线上限；边界带包含带宽端点。",
                "两两投影不是高维联合覆盖；单维的两两覆盖字段沿用边缘覆盖值。",
                "单位由调用方声明；覆盖率不是模型精度、物理有效性或可外推性认证。",
            ]}
