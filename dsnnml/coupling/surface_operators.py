"""Finite-volume face aggregation on an explicitly identified, ordered surface.

All flow quantities use SI: m2, kg/m3, m/s, J/kg and Pa.  A face normal is a
*unit* normal; its sign is never repaired or replaced by an absolute value.
``total_enthalpy`` includes kinetic energy.  Total pressure must be supplied
by the high-fidelity solver and averaged with an explicit rule; it is not a
conserved quantity.  These are face quadratures, not volume-to-face samplers.
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import wraps
from typing import Any, Dict, Optional, Sequence

import numpy as np

MAX_FACES = 200000
MAX_COMPONENTS = 32
MAX_VALUES = 2000000


class CouplingOperatorError(ValueError):
    """Structured operator failure shared by the Python and HTTP adapters."""

    def __init__(self, code: str, field: str, message: str):
        super().__init__(message)
        self.code = code
        self.field = field


def _invalid(field: str, message: str) -> None:
    raise CouplingOperatorError("COUPLING_INPUT_INVALID", field, message)


def _guard(function):
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return function(*args, **kwargs)
        except (FloatingPointError, OverflowError) as exc:
            raise CouplingOperatorError(
                "COUPLING_NUMERICAL_FAILURE", "calculation",
                "non-finite or overflowing face calculation; rescale/check the input",
            ) from exc
    return checked


def _array(value: Any, field: str, *, rank: Optional[int] = None) -> np.ndarray:
    def contains_boolean(item):
        if isinstance(item, (bool, np.bool_)):
            return True
        if isinstance(item, (list, tuple)):
            return any(contains_boolean(child) for child in item)
        return False

    try:
        if contains_boolean(value):
            _invalid(field, "boolean entries are not physical numeric values")
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf" or raw.size > MAX_VALUES:
            _invalid(field, "require a bounded numeric array, without booleans or strings")
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, CouplingOperatorError):
            raise
        raise CouplingOperatorError("COUPLING_INPUT_INVALID", field, "invalid numeric array") from exc
    if rank is not None and result.ndim != rank:
        _invalid(field, "unexpected array rank")
    if not np.isfinite(result).all():
        _invalid(field, "all values must be finite")
    return result


def _scalar(value: Any, field: str, *, minimum: Optional[float] = None,
            strictly_positive: bool = False) -> float:
    if (isinstance(value, (bool, np.bool_, complex, np.complexfloating))
            or not isinstance(value, (int, float, np.number))):
        _invalid(field, "require a real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CouplingOperatorError("COUPLING_INPUT_INVALID", field, "invalid real number") from exc
    if not math.isfinite(result):
        _invalid(field, "require a finite number")
    if minimum is not None and result < minimum:
        _invalid(field, "value is below the permitted minimum")
    if strictly_positive and result <= 0.0:
        _invalid(field, "require a strictly positive number")
    return result


def _finite(value: Any, field: str = "calculation") -> Any:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise CouplingOperatorError("COUPLING_NUMERICAL_FAILURE", field, "non-finite calculation")
    return array.tolist()


def _sum(array: np.ndarray) -> Any:
    """Compensated scalar/channel sums, including cancellation in signed fluxes."""
    if array.ndim == 1:
        return math.fsum(float(item) for item in array)
    return np.array([math.fsum(float(item) for item in array[:, j])
                     for j in range(array.shape[1])], dtype=np.float64)


def _geometry(mesh_id: str, face_ids: Sequence[Any], areas: Any,
              normals: Any = None) -> Dict[str, Any]:
    if not isinstance(mesh_id, str) or not mesh_id.strip() or len(mesh_id) > 512:
        _invalid("mesh_id", "require a nonempty mesh identity of at most 512 characters")
    area = _array(areas, "areas", rank=1)
    if not 1 <= len(area) <= MAX_FACES or np.any(area <= 0.0):
        _invalid("areas", "require 1..200000 strictly positive face areas in m2")
    if not isinstance(face_ids, (list, tuple)) or len(face_ids) != len(area):
        _invalid("face_ids", "ordered face IDs must match the face array length")
    ids = list(face_ids)
    if any(isinstance(item, bool) or not isinstance(item, (str, int)) for item in ids):
        _invalid("face_ids", "face IDs must be strings or integers, not booleans")
    if any(isinstance(item, str) and (not item or len(item) > 256) for item in ids):
        _invalid("face_ids", "string face IDs must contain 1..256 characters")
    if len({(type(item).__name__, item) for item in ids}) != len(ids):
        _invalid("face_ids", "face IDs must be unique within the surface")
    normal = None
    if normals is not None:
        normal = _array(normals, "normals", rank=2)
        if normal.shape != (len(area), 3):
            _invalid("normals", "require one three-dimensional unit normal per face")
        length = np.sqrt(np.sum(normal * normal, axis=1))
        if not np.allclose(length, 1.0, rtol=1e-8, atol=1e-10):
            _invalid("normals", "normals must already be unit vectors; area vectors are not accepted")
    # Identity includes the order; the operator never sorts/reindexes field values.
    digest = hashlib.sha256()
    digest.update(json.dumps([mesh_id, ids], ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0areas-m2\0" + area.astype("<f8").tobytes())
    if normal is not None:
        digest.update(b"\0unit-normals\0" + normal.astype("<f8").tobytes())
    return {"mesh_id": mesh_id, "face_ids": ids, "areas": area, "normals": normal,
            "geometry_sha256": digest.hexdigest(), "area": float(_finite(_sum(area)))}


def _field(values: Any, count: int, field: str = "values") -> np.ndarray:
    array = _array(values, field)
    if array.ndim not in (1, 2) or array.shape[0] != count:
        _invalid(field, "require [N] or [N,C] values in the same face order")
    if array.ndim == 2 and not 1 <= array.shape[1] <= MAX_COMPONENTS:
        _invalid(field, "require 1..32 components per face")
    return array


def _face_scalar(values: Any, count: int, field: str, *, positive: bool = False) -> np.ndarray:
    array = _array(values, field, rank=1)
    if array.shape != (count,):
        _invalid(field, "require one scalar per face in the same order")
    if positive and np.any(array <= 0.0):
        _invalid(field, "all values must be strictly positive")
    return array


def _unit(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        _invalid("value_unit", "a nonempty physical unit is required")
    return value


def _thresholds(zero_atol: float, zero_rtol: float):
    absolute = _scalar(zero_atol, "zero_atol", minimum=0.0)
    relative = _scalar(zero_rtol, "zero_rtol", minimum=0.0)
    if relative >= 1.0:
        _invalid("zero_rtol", "relative zero tolerance must be smaller than one")
    return absolute, relative


def _weight_vector(area: np.ndarray, weighting: str, mass_flux: Any) -> np.ndarray:
    if weighting not in ("area", "signed_mass", "forward_mass", "reverse_mass"):
        _invalid("weighting", "use area, signed_mass, forward_mass or reverse_mass")
    if weighting == "area":
        if mass_flux is not None:
            _invalid("mass_flux", "mass_flux is not used in area averaging; omit it")
        return area
    if mass_flux is None:
        _invalid("mass_flux", "mass averaging requires signed mass flux in kg/(m2 s)")
    flux = _face_scalar(mass_flux, len(area), "mass_flux")
    if weighting == "forward_mass":
        flux = np.maximum(flux, 0.0)
    elif weighting == "reverse_mass":
        flux = np.maximum(-flux, 0.0)
    return area * flux


def _mean(values: np.ndarray, weights: np.ndarray, zero_atol: float,
          zero_rtol: float) -> Dict[str, Any]:
    denominator = float(_finite(_sum(weights)))
    absolute_weight = float(_finite(_sum(np.abs(weights))))
    threshold = zero_atol + zero_rtol * absolute_weight
    _finite(threshold)
    if abs(denominator) <= threshold:
        return {"value": None, "status": "undefined", "denominator": denominator,
                "absolute_weight": absolute_weight, "zero_threshold": threshold,
                "reason": "zero_or_cancelling_weight_sum"}
    normalized = weights / denominator
    product = values * (normalized[:, None] if values.ndim == 2 else normalized)
    return {"value": _finite(_sum(product)), "status": "defined", "denominator": denominator,
            "absolute_weight": absolute_weight, "zero_threshold": threshold, "reason": None}


def _base(geometry: Dict[str, Any], operator: str) -> Dict[str, Any]:
    return {"schema_version": "1.0", "operator": operator, "device": "cpu",
            "mesh_id": geometry["mesh_id"], "geometry_sha256": geometry["geometry_sha256"],
            "face_count": len(geometry["areas"]), "surface_area": geometry["area"]}


@_guard
def surface_integral(*, mesh_id: str, face_ids: Sequence[Any], areas: Any,
                     values: Any, value_unit: str, mode: str = "area",
                     normals: Any = None) -> Dict[str, Any]:
    """Sum face-centred scalars/vectors times area, or signed vector normal flux.

    ``mode='normal_flux'`` requires [N,3] vectors and explicitly supplied unit
    normals.  Result unit is the input unit times m2; input units are metadata,
    not a request to perform unit conversion.
    """
    geometry = _geometry(mesh_id, face_ids, areas, normals)
    unit = _unit(value_unit)
    data = _field(values, len(geometry["areas"]))
    if mode == "normal_flux":
        if geometry["normals"] is None or data.shape != (len(geometry["areas"]), 3):
            _invalid("values", "normal_flux requires [N,3] vectors and unit normals")
        data = np.sum(data * geometry["normals"], axis=1)
    elif mode != "area":
        _invalid("mode", "use area or normal_flux")
    product = data * (geometry["areas"][:, None] if data.ndim == 2 else geometry["areas"])
    result = _base(geometry, "SurfaceIntegral")
    result.update({"status": "defined", "mode": mode, "value": _finite(_sum(product)),
                   "value_unit": "(" + unit + ")*m^2", "area_unit": "m^2"})
    return result


@_guard
def surface_average(*, mesh_id: str, face_ids: Sequence[Any], areas: Any,
                    values: Any, value_unit: str, weighting: str = "area",
                    mass_flux: Any = None, zero_atol: float = 1e-12,
                    zero_rtol: float = 1e-10) -> Dict[str, Any]:
    """Explicit area/signed/forward/reverse-mass average with undefined means.

    ``zero_atol`` has the weight-sum unit: m2 for area, kg/s for mass.
    Signed mass means can lie outside the face-value range in mixed flow;
    forward/reverse means deliberately select one direction, never silently.
    """
    geometry = _geometry(mesh_id, face_ids, areas)
    unit = _unit(value_unit)
    absolute, relative = _thresholds(zero_atol, zero_rtol)
    data = _field(values, len(geometry["areas"]))
    weights = _weight_vector(geometry["areas"], weighting, mass_flux)
    result = _base(geometry, "SurfaceAverage")
    result.update(_mean(data, weights, absolute, relative))
    result.update({"weighting": weighting, "value_unit": unit,
                   "denominator_unit": "m^2" if weighting == "area" else "kg/s"})
    return result


@_guard
def surface_summary(*, mesh_id: str, face_ids: Sequence[Any], areas: Any,
                    normals: Any, density: Any, velocity: Any, total_enthalpy: Any,
                    normal_convention: str = "outward", backflow_policy: str = "signed",
                    static_pressure: Any = None, total_pressure: Any = None,
                    total_pressure_rule: Optional[str] = None,
                    zero_atol: float = 1e-12, zero_rtol: float = 1e-10) -> Dict[str, Any]:
    """Integrate signed mass and advective total-enthalpy flow from a face field.

    ``normal_convention`` describes supplied normals (outward/inward); it does
    not flip them. ``backflow_policy='reject'`` rejects negative-normal flow;
    use ``signed`` to keep inlet/reversed flows and report them explicitly.
    Pressure values are absolute Pa.  Total pressure is never inferred from
    static pressure because the necessary thermodynamic model is not known.
    """
    geometry = _geometry(mesh_id, face_ids, areas, normals)
    if geometry["normals"] is None:
        _invalid("normals", "surface_summary requires unit normals")
    if normal_convention not in ("outward", "inward"):
        _invalid("normal_convention", "declare outward or inward normals")
    if backflow_policy not in ("signed", "reject"):
        _invalid("backflow_policy", "use signed or reject")
    absolute, relative = _thresholds(zero_atol, zero_rtol)
    count = len(geometry["areas"])
    rho = _face_scalar(density, count, "density", positive=True)
    speed = _array(velocity, "velocity", rank=2)
    if speed.shape != (count, 3):
        _invalid("velocity", "require [N,3] velocity in m/s")
    h0 = _face_scalar(total_enthalpy, count, "total_enthalpy")
    normal_speed = np.sum(speed * geometry["normals"], axis=1)
    flux = rho * normal_speed
    if backflow_policy == "reject" and np.any(flux < 0.0):
        raise CouplingOperatorError("COUPLING_REVERSE_FLOW", "velocity",
                                    "negative-normal flow rejected by the selected policy")
    face_flow = flux * geometry["areas"]
    total_flow = float(_finite(_sum(face_flow)))
    forward = float(_finite(_sum(np.maximum(face_flow, 0.0))))
    reverse = float(_finite(_sum(np.maximum(-face_flow, 0.0))))
    h0_flow = float(_finite(_sum(face_flow * h0)))
    h0_mean = _mean(h0, face_flow, absolute, relative)
    pressure_mean = None
    if static_pressure is not None:
        pressure = _face_scalar(static_pressure, count, "static_pressure", positive=True)
        pressure_mean = _mean(pressure, face_flow, absolute, relative)
    total_pressure_mean = None
    if total_pressure is None and total_pressure_rule is not None:
        _invalid("total_pressure_rule", "omit the rule when no total-pressure field is provided")
    if total_pressure is not None:
        if total_pressure_rule is None:
            _invalid("total_pressure_rule", "an explicit total-pressure averaging rule is required")
        p0 = _face_scalar(total_pressure, count, "total_pressure", positive=True)
        weights = _weight_vector(geometry["areas"], total_pressure_rule,
                                 None if total_pressure_rule == "area" else flux)
        # Area and mass zero thresholds have different dimensions.  Area is
        # strictly positive, so use a relative-only check for the area rule.
        total_pressure_mean = _mean(p0, weights,
                                    0.0 if total_pressure_rule == "area" else absolute, relative)
    reasons = []
    if h0_mean["status"] != "defined":
        reasons.append("net_flow_mean_undefined")
    if total_pressure_mean is not None and total_pressure_mean["status"] != "defined":
        reasons.append("total_pressure_mean_undefined")
    if (total_pressure_mean is not None and total_pressure_mean["status"] == "defined"
            and total_pressure_mean["value"] <= 0.0):
        reasons.append("equivalent_total_pressure_nonpositive")
    result = _base(geometry, "SurfaceSummary")
    result.update({
        "action": "recompute" if reasons else "direct", "reasons": reasons,
        "normal_convention": normal_convention, "backflow_policy": backflow_policy,
        "mass_flow": total_flow, "forward_mass_flow": forward, "reverse_mass_flow": reverse,
        "absolute_mass_flow": float(_finite(forward + reverse)),
        "reversed_face_count": int(np.count_nonzero(face_flow < 0.0)),
        "mixed_flow": bool(forward > 0.0 and reverse > 0.0),
        "total_enthalpy_flow": h0_flow,
        "mass_average_total_enthalpy": h0_mean["value"],
        "mass_average_static_pressure": None if pressure_mean is None else pressure_mean["value"],
        "equivalent_total_pressure": None if total_pressure_mean is None else total_pressure_mean["value"],
        "total_pressure_rule": total_pressure_rule, "total_pressure_is_conserved": False,
        "mean_diagnostics": {"total_enthalpy": h0_mean, "static_pressure": pressure_mean,
                             "total_pressure": total_pressure_mean},
        "units": {"surface_area": "m^2", "mass_flow": "kg/s", "total_enthalpy_flow": "W",
                  "mass_average_total_enthalpy": "J/kg", "mass_average_static_pressure": "Pa",
                  "equivalent_total_pressure": "Pa"},
    })
    return result
