"""Bounded, read-only numerical evidence for an existing RBF operator.

Not a loader or recovery grant. Call only after binding original input and
checkpoint identities, inside supervised CPU work. No fit/solve or replacement
operator is produced. Selection checks reuse the original LOOCV arithmetic.
"""

import math

import torch

from .rbf import RBFLifter, _loocv_error, _multiquadric, _regularize

MAX_ELEMENTS = 16_777_216
MAX_WORK = 64_000_000
_REPORT_FIELDS = {"source_dim", "target_dim", "coord_dim", "c", "loocv_error", "condition_number"}


def _number(value, *, positive=True):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (value <= 0 if positive else value < 0)):
        raise ValueError("RBF evidence requires finite non-boolean numbers")
    return float(value)


def _tensor(value, shape=None):
    if (type(value) is not torch.Tensor or value.device.type != "cpu"
            or value.dtype != torch.float32 or value.layout != torch.strided
            or value.numel() > MAX_ELEMENTS or (shape is not None and tuple(value.shape) != shape)
            or not torch.isfinite(value).all()):
        raise ValueError("RBF evidence requires bounded finite CPU float32 tensors")
    return value


def _close(actual, expected):
    if not math.isclose(_number(actual, positive=False), expected, rel_tol=1e-5, abs_tol=0.):
        raise ValueError("RBF numeric report differs from original inputs")


@torch.no_grad()
def verify_fit(model, report, source_coords, target_coords, fit_samples, *, c, ridge, field_variables):
    """Check original scalar/channel-flattened samples and the stored operator.

    Limits apply only to this new verification path, not existing fitting.
    Operation counts are conservative work units, not a wall-clock guarantee.
    Report null means explicit c skipped selection, not zero LOOCV error.
    """
    source, target, samples = (_tensor(value) for value in (source_coords, target_coords, fit_samples))
    if (source.ndim != 2 or target.ndim != 2 or samples.ndim != 2
            or source.shape[0] < 2 or target.shape[0] < 1 or source.shape[1] not in {1, 2, 3}
            or target.shape[1] != source.shape[1] or samples.shape[1] != source.shape[0]
            or samples.shape[0] < 2):
        raise ValueError("RBF fixed source/target/sample dimensions invalid")
    s, d = source.shape
    g, f = target.shape[0], samples.shape[0]
    candidates = 12 if c is None else 0
    work = (candidates + 1) * s ** 3 + (candidates * f + g) * s ** 2
    elements = sum(value.numel() for value in (source, target, samples)) + s * s + g * s
    if elements > MAX_ELEMENTS or work > MAX_WORK:
        raise ValueError("RBF read-only verification budget exceeded")
    ridge = _number(ridge)
    if c is not None:
        c = _number(c)
    if (not isinstance(field_variables, list) or not field_variables
            or any(not isinstance(item, str) or not item.strip() for item in field_variables)
            or len(set(field_variables)) != len(field_variables)):
        raise ValueError("RBF evidence requires explicit distinct field variables")
    if type(model) is not RBFLifter or set(model.state_dict()) != {"source_coords", "target_coords", "lift_operator"}:
        raise ValueError("RBF evidence has unsupported model state")
    dimensions = {"source_dim": s, "target_dim": g, "coord_dim": d}
    if (any(type(getattr(model.config, name)) is not int or getattr(model.config, name) != value
            for name, value in dimensions.items()) or model.config.field_variables != field_variables):
        raise ValueError("RBF config differs from fixed inputs")
    if (not torch.equal(_tensor(model.source_coords, (s, d)), source)
            or not torch.equal(_tensor(model.target_coords, (g, d)), target)):
        raise ValueError("RBF stored coordinates differ from fixed input")
    operator = _tensor(model.lift_operator, (g, s))
    if (not isinstance(report, dict) or set(report) != _REPORT_FIELDS
            or any(type(report[name]) is not int or report[name] != value for name, value in dimensions.items())):
        raise ValueError("RBF report fields or dimensions invalid")
    stored_c = _number(report["c"])
    if _number(model.c) != stored_c:
        raise ValueError("RBF model/report shape parameter differs")
    distances = torch.cdist(source, source)
    if not torch.isfinite(distances).all():
        raise ValueError("RBF coordinate distances are not finite")
    if c is None:
        mean_nearest = float((distances + torch.eye(s) * distances.max()).min(dim=1).values.mean())
        _number(mean_nearest)
        grid = mean_nearest * torch.logspace(-1, 1., 12)
        scores = [_loocv_error(_multiquadric(distances, float(value)), samples, ridge) for value in grid]
        best = min(range(len(scores)), key=scores.__getitem__)
        if stored_c != float(grid[best]):
            raise ValueError("RBF stored c differs from original LOOCV selection")
        _close(report["loocv_error"], scores[best])
    elif stored_c != c or report["loocv_error"] is not None:
        raise ValueError("RBF explicit c must match with no claimed LOOCV result")
    phi = _regularize(_multiquadric(distances, stored_c), ridge)
    psi = _multiquadric(torch.cdist(target, source), stored_c)
    if not torch.isfinite(phi).all() or not torch.isfinite(psi).all():
        raise ValueError("RBF kernel values are not finite")
    condition = float(torch.linalg.cond(phi))
    _number(condition)
    _close(report["condition_number"], condition)
    eps = torch.finfo(torch.float32).eps
    if condition * eps >= 1:
        raise ValueError("RBF condition is outside reliable float32 verification")
    # Backward residual of the original float32 kernel, accumulated in float64.
    # Do not solve for W or substitute an independently fitted operator.
    left, right, weights = phi.double(), psi.double(), operator.double()
    residual = left @ weights.T - right.T
    scale = left.abs() @ weights.T.abs() + right.T.abs()
    tolerance = 32 * eps * s
    if (not torch.isfinite(residual).all() or not torch.isfinite(scale).all()
            or (residual.abs() > tolerance * scale).any()):
        raise ValueError("RBF stored operator does not satisfy original kernel equations")
    return {"contract": "rbf-fitted-state-check-v1", "fit_state_verified": True,
            "training_performed": False, "recovery_authorized": False, "evaluation_verified": False,
            "work_units": work, "array_elements": elements,
            "selection_verified": c is None, "operator_residual_verified": True}
