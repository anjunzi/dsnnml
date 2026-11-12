"""Finite per-coordinate trajectory errors; never mix physical units."""

import numpy as np


def coordinate_errors(actual, reference):
    if actual.ndim != 2 or actual.shape != reference.shape or not all(actual.shape):
        raise ValueError("轨迹误差要求同形状非空二维数组，不广播。")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = actual - reference
    if not np.isfinite(difference).all() or not np.isfinite(reference).all():
        raise ValueError("轨迹差值或参考值非有限。")
    scale = np.max(np.abs(difference), axis=0)
    safe = np.where(scale == 0, 1., scale)
    rmse = scale * np.sqrt(np.mean((difference / safe) ** 2, axis=0))
    relative = []
    for index, error_scale in enumerate(scale):
        reference_scale = np.max(np.abs(reference[:, index]))
        if error_scale == 0:
            relative.append(0.)
        elif reference_scale == 0:
            relative.append(None)
        else:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ratio = ((error_scale / reference_scale)
                         * np.linalg.norm(difference[:, index] / error_scale)
                         / np.linalg.norm(reference[:, index] / reference_scale))
            relative.append(float(ratio) if np.isfinite(ratio) else None)
    return {"rmse_per_coordinate": rmse.tolist(), "relative_l2_per_coordinate": relative,
            "max_abs_per_coordinate": scale.tolist()}
