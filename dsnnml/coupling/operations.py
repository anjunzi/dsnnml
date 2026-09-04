"""Bounded, stateless CPU coupling operations shared by HTTP and Python callers."""

from __future__ import annotations

import math

import torch

from .conservation_filter import ConservationFilter, ConservationFilterConfig
from .time_alignment import AkimaTimeAligner, TimeAlignConfig

MAX_POINTS = 4096
MAX_CHANNELS = 32
MAX_VALUES = 65536
MAX_MAGNITUDE = 1e12


class CouplingInputError(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


def _array(value, field, *, matrix=False):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_POINTS:
        raise CouplingInputError(field, "require 1..4096 entries")
    if matrix:
        if not isinstance(value[0], list) or not 1 <= len(value[0]) <= MAX_CHANNELS:
            raise CouplingInputError(field, "require 1..32 channels per row")
        width = len(value[0])
        if len(value) * width > MAX_VALUES:
            raise CouplingInputError(field, "at most 65536 matrix values per request")
        if any(not isinstance(row, list) or len(row) != width for row in value):
            raise CouplingInputError(field, "matrix rows must have equal lengths")
    try:
        tensor = torch.tensor(value, dtype=torch.float64, device="cpu")
    except (ValueError, TypeError, RuntimeError) as exc:
        raise CouplingInputError(field, "invalid numeric array") from exc
    if tensor.ndim != (2 if matrix else 1):
        raise CouplingInputError(field, "unexpected array rank")
    if not bool(torch.isfinite(tensor).all()) or bool((tensor.abs() > MAX_MAGNITUDE).any()):
        raise CouplingInputError(field, "values must be finite with absolute value <= 1e12")
    return tensor


def _scalar(value, field, *, positive=False, nonnegative=False, maximum=MAX_MAGNITUDE):
    if not math.isfinite(value) or abs(value) > maximum:
        raise CouplingInputError(field, f"must be finite with absolute value <= {maximum}")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise CouplingInputError(field, "value is outside the allowed positive/nonnegative range")
    return torch.tensor(value, dtype=torch.float64)


def _same_size(tensor, reference, field):
    if tensor.shape != reference.shape:
        raise CouplingInputError(field, "array dimensions must match")


def _nonnegative(tensor, field):
    if bool((tensor < 0).any()):
        raise CouplingInputError(field, "negative flow/weights are unsupported")


def _output(tensor):
    if not bool(torch.isfinite(tensor).all()):
        raise ArithmeticError("coupling calculation produced a non-finite result")
    return tensor.tolist()


def conserve(*, areas, mass_flux, enthalpy, target_mass_flow, target_enthalpy,
             lower_enthalpy=None, mass_tol=1e-3, energy_tol=5e-3,
             mach_pred=None, mach_reference=None, mach_tol=0.02):
    """IF-01: absolute areas convert total kg/s to the library's weighted mean flux."""
    area = _array(areas, "areas")
    if bool((area <= 0).any()):
        raise CouplingInputError("areas", "each area must be positive (m²)")
    flux = _array(mass_flux, "mass_flux")
    h = _array(enthalpy, "enthalpy")
    _same_size(flux, area, "mass_flux")
    _same_size(h, area, "enthalpy")
    _nonnegative(flux, "mass_flux")
    target = _scalar(target_mass_flow, "target_mass_flow", nonnegative=True)
    target_h = _scalar(target_enthalpy, "target_enthalpy")
    for field, value in (("mass_tol", mass_tol), ("energy_tol", energy_tol), ("mach_tol", mach_tol)):
        _scalar(value, field, positive=True, maximum=1)
    lower = None
    if lower_enthalpy is not None:
        lower = _array(lower_enthalpy, "lower_enthalpy")
        _same_size(lower, area, "lower_enthalpy")
    f = ConservationFilter(area, ConservationFilterConfig(mass_tol, energy_tol, mach_tol))
    mach_bad = False
    if (mach_pred is None) != (mach_reference is None):
        raise CouplingInputError("mach_reference", "mach_pred and mach_reference must be provided together")
    if mach_pred is not None:
        mach_bad = f.needs_recompute(
            _scalar(mach_pred, "mach_pred", nonnegative=True),
            _scalar(mach_reference, "mach_reference", nonnegative=True),
        )
    flux_c, h_c, diagnostics = f.apply_if01(flux, h, target / area.sum(), target_h, lower)
    actual_mass = (flux_c * area).sum()
    mass_before = float(((flux * area).sum() - target).abs() / (target.abs() + 1e-12))
    mass_after = float((actual_mass - target).abs() / (target.abs() + 1e-12))
    actual_enthalpy = None
    energy_after = None
    if float(actual_mass) > 1e-12:
        # Gate and report from the same final physical quantity (after clipping).
        weights = flux_c * area / actual_mass
        actual_enthalpy = _output((weights * h_c).sum())
        energy_after = abs(actual_enthalpy - target_enthalpy) / (abs(target_enthalpy) + 1e-12)
    reasons = []
    if mass_after > mass_tol:
        reasons.append("mass_target_not_met")
    # Mean enthalpy is undefined with zero total flow, even if a numerical residual is zero.
    if float(actual_mass) <= 1e-12:
        reasons.append("zero_flow_energy_undefined")
    if energy_after is not None and energy_after > energy_tol:
        reasons.append("enthalpy_target_not_met")
    if mach_bad:
        reasons.append("mach_mismatch")
    changed = diagnostics.mass_corrected or diagnostics.energy_corrected or diagnostics.monotonicity_clipped > 0
    return {
        "schema_version": "1.0", "device": "cpu",
        "action": "recompute" if reasons else ("corrected" if changed else "direct"),
        "reasons": reasons,
        "mass_flux": _output(flux_c), "enthalpy": _output(h_c),
        "actual_mass_flow": _output(actual_mass),
        "actual_enthalpy": actual_enthalpy,
        "mass_residual_before": mass_before, "mass_residual_after": mass_after,
        "energy_residual_before": diagnostics.energy_residual_before,
        "energy_residual_after": energy_after,
        "mass_corrected": diagnostics.mass_corrected,
        "energy_corrected": diagnostics.energy_corrected,
        "clipped_count": diagnostics.monotonicity_clipped,
    }


def redistribute(*, flows, target_total, ratios, mass_tol=1e-3):
    """IF-02: a negative candidate is rejected; original flows remain diagnostic-only."""
    flux = _array(flows, "flows")
    ratio = _array(ratios, "ratios")
    _same_size(ratio, flux, "ratios")
    _nonnegative(flux, "flows")
    _nonnegative(ratio, "ratios")
    if float(ratio.sum()) <= 1e-12:
        raise CouplingInputError("ratios", "sum of ratios must be positive")
    target = _scalar(target_total, "target_total", nonnegative=True)
    _scalar(mass_tol, "mass_tol", positive=True, maximum=1)
    before = float((flux.sum() - target).abs() / (target.abs() + 1e-12))
    candidate = flux
    if before > mass_tol:
        candidate = ConservationFilter(torch.ones_like(flux)).residual_redistribute(flux, target, ratio)
    invalid = bool((candidate < 0).any())
    corrected = flux if invalid else candidate
    after = float((corrected.sum() - target).abs() / (target.abs() + 1e-12))
    reasons = ["negative_flow_candidate"] if invalid else []
    if after > mass_tol:
        reasons.append("mass_target_not_met")
    return {
        "schema_version": "1.0", "device": "cpu",
        "action": "recompute" if reasons else ("corrected" if before > mass_tol else "direct"),
        "reasons": reasons, "flows": _output(corrected),
        "actual_total": _output(corrected.sum()),
        "mass_residual_before": before, "mass_residual_after": after,
    }


def time_align(*, source_times, values, target_times, conservative=True,
               tol_direct=1e-3, tol_scale=1e-2):
    source = _array(source_times, "source_times")
    target = _array(target_times, "target_times")
    data = _array(values, "values", matrix=True)
    if len(source) < 3 or not bool((torch.diff(source) > 0).all()):
        raise CouplingInputError("source_times", "require >=3 strictly increasing timestamps")
    if len(target) < 2 or not bool((torch.diff(target) > 0).all()):
        raise CouplingInputError("target_times", "require >=2 strictly increasing timestamps")
    if len(source) != len(data):
        raise CouplingInputError("values", "row count must match source_times")
    if len(target) * data.shape[1] > MAX_VALUES:
        raise CouplingInputError("target_times", "at most 65536 output values")
    if target[0] < source[0] or target[-1] > source[-1]:
        raise CouplingInputError("target_times", "extrapolation is not supported")
    if conservative and (target[0] != source[0] or target[-1] != source[-1]):
        raise CouplingInputError("target_times", "conservative mode requires identical window endpoints")
    _scalar(tol_direct, "tol_direct", positive=True, maximum=1)
    _scalar(tol_scale, "tol_scale", positive=True, maximum=1)
    if tol_direct > tol_scale:
        raise CouplingInputError("tol_scale", "must be >= tol_direct")
    aligner = AkimaTimeAligner(TimeAlignConfig(tol_direct, tol_scale))
    if conservative:
        result = aligner.align_conservative(source, data, target)
        output, action, before = result.values, result.action, result.cons_residual
        q_src = torch.trapz(data, source, dim=0)
        q_dst = torch.trapz(output, target, dim=0)
        after = float(((q_dst - q_src).abs() / (q_src.abs() + 1e-12)).max())
        if after >= tol_direct:
            action = "recompute"
    else:
        output, action, before, after = aligner.align(source, data, target), "direct", None, None
        q_src = q_dst = None
    return {
        "schema_version": "1.0", "device": "cpu", "action": action,
        "reasons": ["integral_target_not_met"] if action == "recompute" else [],
        "target_times": _output(target), "values": _output(output),
        "cons_residual_before": before, "cons_residual_after": after,
        "source_integrals": _output(q_src) if q_src is not None else None,
        "result_integrals": _output(q_dst) if q_dst is not None else None,
    }
