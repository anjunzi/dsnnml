"""LSTM window row coverage, distinct from raw segments and window features."""

import math

import torch

from dsnnml.analysis.coverage_report import coverage_report


def plan_window_rows(row_count, *, seq_len, stride, ratios, split):
    """Mirror production's floor split then segment-local window starts.

    Returned indices are distinct physical rows used by at least one window;
    no window tensor allocation, shuffle, sorting or training is performed.
    """
    if type(row_count) is not int or not 1 <= row_count <= 65536:
        raise ValueError("row_count must be an integer in [1,65536]")
    if any(type(v) is not int or not 1 <= v <= 65536 for v in (seq_len, stride)):
        raise ValueError("seq_len and stride must be integers in [1,65536]")
    if (not isinstance(ratios, list) or len(ratios) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v < 1 for v in ratios)
            or not math.isclose(sum(ratios), 1, abs_tol=1e-8)):
        raise ValueError("ratios must be three positive temporal fractions summing to one")
    if split not in ("train", "validation", "test"):
        raise ValueError("explicit train, validation or test split required")
    train, validation = int(row_count * ratios[0]), int(row_count * ratios[1])
    segments = {"train": (0, train), "validation": (train, train + validation),
                "test": (train + validation, row_count)}
    if any(stop - start < seq_len for start, stop in segments.values()):
        raise ValueError("each temporal split must contain at least one production window")
    start, stop = segments[split]
    count = (stop - start - seq_len) // stride + 1
    # Merge intervals directly: overlapping windows do not duplicate physical
    # rows; stride > seq_len can leave internal gaps, not just a tail.
    intervals = []
    for first in range(start, stop - seq_len + 1, stride):
        last = first + seq_len
        if intervals and first <= intervals[-1][1]:
            intervals[-1][1] = last
        else:
            intervals.append([first, last])
    indices = [index for lo, hi in intervals for index in range(lo, hi)]
    return {"source_row_count": row_count, "split": split, "segment_start": start, "segment_stop": stop,
            "seq_len": seq_len, "stride": stride, "ratios": list(ratios),
            "window_count": count, "window_step_count": count * seq_len,
            "selected_row_count": len(indices), "omitted_segment_rows": stop - start - len(indices),
            "row_intervals": intervals, "row_indices": indices,
            "sample_unit": "unique_physical_row_in_windows"}


def window_row_coverage(values, *, seq_len, stride, ratios, split, parameters):
    """Internal CPU matrix entry; caller owns file/Run identity and isolation."""
    if (not isinstance(values, torch.Tensor) or values.device.type != "cpu" or values.dtype != torch.float32
            or values.ndim != 2 or not 1 <= values.shape[0] <= 65536
            or not 1 <= values.shape[1] <= 16 or not torch.isfinite(values).all()):
        raise ValueError("values must be a finite two-dimensional CPU float32 input matrix")
    plan = plan_window_rows(len(values), seq_len=seq_len, stride=stride, ratios=ratios, split=split)
    if plan["selected_row_count"] > 4096:
        raise ValueError("window row coverage exceeds 4096 distinct rows; no automatic subsampling")
    report = coverage_report(values[plan["row_indices"]].tolist(), **parameters)
    report["limitations_zh"][0] = "仅统计至少进入一个所选段窗口的不同物理行；重叠窗口不重复计行，不是高维窗口模式覆盖。"
    return {"contract": "lstm-window-row-coverage-v1", "selection": plan, "coverage": report,
            "run_binding_verified": False, "training_performed": False}
