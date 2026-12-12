"""Read-only fitted-state checks, never an alternative least-squares solver.

Use inside a bounded worker before recovery admission. Arithmetic is limited by
the original input/design limits; these checks are not a wall-clock guarantee.
"""

import numpy as np

from .pod_identification import (
    _array,
    _bind_numeric,
    _check_identification_spectrum,
    _prepare_identification,
)


def _numbers(actual, expected, *, atol=0., rtol=1e-7, nonnegative=True):
    """Reject shape/type/finite errors before a scale-aware numeric comparison."""
    if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(actual, dtype=object).flat):
        raise ValueError("辨识数值报告不得将布尔值当作数值。")
    value = np.asarray(actual)
    expected = np.asarray(expected)
    if (value.shape != expected.shape or value.dtype.kind not in "fiu"
            or not np.isfinite(value).all() or (nonnegative and np.any(value < 0))
            or not np.allclose(value, expected, rtol=rtol, atol=atol)):
        raise ValueError("辨识报告数值与固定输入及已存模型不一致。")


def verify_fit(model, report, basis, mean, trajectories, *, sample_period_seconds):
    prepared = _prepare_identification(basis, mean, trajectories, sample_period_seconds=sample_period_seconds)
    r, m, p = (prepared[key] for key in ("r", "m", "p"))
    expected_shapes = {"basis": prepared["v"].shape, "mean": prepared["center"].shape,
                       "A": (r, r), "B": (r, m), "drift": (r,), "C": (p, r),
                       "D": (p, m), "output_offset": (p,)}
    if (model.sample_period_seconds != prepared["dt"]
            or not np.array_equal(model.basis, prepared["v"])
            or not np.array_equal(model.mean, prepared["center"])):
        raise ValueError("辨识基底、均值或周期与原输入不一致。")
    digest = prepared["digest"]
    for name, shape in expected_shapes.items():
        array = getattr(model, name)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("辨识模型状态形状或有限性无效。")
        _bind_numeric(digest, array)
    if digest.hexdigest() != model.identity_sha256:
        raise ValueError("辨识模型数值身份未绑定原训练输入和已存矩阵。")
    q, target = prepared["q"], prepared["target"]
    weights = np.vstack((np.column_stack((model.A.T, model.C.T)),
                         np.column_stack((model.B.T, model.D.T)),
                         np.concatenate((model.drift, model.output_offset))))
    try:
        # Orthogonal-column residual test, not normal equations (which square
        # the condition number), and no solve/lstsq/pseudoinverse/refit.
        left, singular, _ = np.linalg.svd(q / prepared["scale"], full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("辨识已存状态的设计矩阵检查未收敛。") from exc
    rank = int(np.count_nonzero(singular > singular[0] * 1e-8))
    condition = _check_identification_spectrum(rank, singular, prepared["width"])
    tolerance = 512 * np.finfo(np.float64).eps * max(q.shape)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prediction = _array(q @ weights, 2)
        residual = _array(prediction - target, 2)
        magnitude = np.maximum(np.max(np.abs(target), axis=0), np.max(np.abs(prediction), axis=0))
        safe = np.where(magnitude == 0, 1., magnitude)
        projected = _array(left.T @ (residual / safe), 2)
        if np.max(np.abs(projected)) > tolerance:
            raise ValueError("辨识已存矩阵不满足原训练数据的最小二乘残差条件。")
        rmse = _array(np.sqrt(np.mean(residual * residual, axis=0)), 1)
    expected = {"contract": "pod-discrete-affine-identification-v1", "scope": "training_only",
                "trajectory_count": len(trajectories), "transition_count": prepared["rows"],
                "design_rank": rank, "sample_period_seconds": prepared["dt"],
                "identity_sha256": model.identity_sha256}
    for key, value in expected.items():
        if (report.get(key) != value or (type(value) is int and type(report[key]) is not int)
                or (type(value) is float and type(report[key]) not in (int, float))):
            raise ValueError("辨识拟合报告身份、计数或作用域不一致。")
    _numbers(report["scaled_condition_number"], condition, rtol=1e-6)
    _numbers(report["coefficient_rmse"], rmse[:r], atol=tolerance * magnitude[:r])
    _numbers(report["output_rmse"], rmse[r:], atol=tolerance * magnitude[r:])


def verify_evaluation(model, actual, trajectory):
    expected = model.evaluate_trajectory(trajectory["states"][0], trajectory["controls"],
        times_seconds=trajectory["times_seconds"], reference_states=trajectory["states"],
        reference_outputs=trajectory["outputs"])
    if set(actual) != set(expected):
        raise ValueError("辨识评估报告字段不一致。")
    for key in ("identification_identity_sha256", "interval_count", "evaluation_scope"):
        if actual[key] != expected[key] or (key == "interval_count" and type(actual[key]) is not int):
            raise ValueError("辨识评估身份、长度或作用域不一致。")
    tolerance = 512 * np.finfo(np.float64).eps * (
        len(trajectory["controls"]) + sum(model.basis.shape) + model.B.shape[1] + 1)
    for role, key in (("states", "state_error"), ("outputs", "output_error")):
        want, got = expected[key], actual[key]
        if set(got) != set(want):
            raise ValueError("辨识逐坐标误差字段不一致。")
        scale = np.max(np.abs(trajectory[role]), axis=0)
        absolute = tolerance * np.maximum(scale, want["max_abs_per_coordinate"])
        for name in ("rmse_per_coordinate", "max_abs_per_coordinate"):
            _numbers(got[name], want[name], atol=absolute)
        relative = got["relative_l2_per_coordinate"]
        if not isinstance(relative, list) or len(relative) != len(scale):
            raise ValueError("辨识相对误差维数不一致。")
        for index, value in enumerate(want["relative_l2_per_coordinate"]):
            if value is None:
                if relative[index] is not None:
                    raise ValueError("辨识零参考量相对误差语义不一致。")
            else:
                # No fixed physical-unit epsilon: a small-magnitude coordinate
                # receives the same relative scrutiny as a large coordinate.
                relative_tolerance = tolerance * max(1., abs(value))
                _numbers(relative[index], value, atol=relative_tolerance)
    initial_scale = np.maximum(np.abs(trajectory["states"][0]), np.abs(model.mean))
    _numbers(actual["initial_projection_residual"], expected["initial_projection_residual"],
             atol=tolerance * initial_scale, nonnegative=False)
