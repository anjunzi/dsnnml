"""Conservative boundary reconstruction under explicitly bounded assumptions.

An inlet prescribes signed mass flux and total enthalpy on a known surface.
The supplied density belongs to the current high-fidelity iterate and is used
only to check reconstructed velocity/enthalpy feasibility; it is not an extra
Dirichlet pressure or density constraint. The target solver owns its equation
of state and characteristic boundary implementation. A pressure outlet is a
separate mode and never also prescribes mass flow.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

from .surface_operators import (
    CouplingOperatorError,
    _array,
    _base,
    _face_scalar,
    _finite,
    _geometry,
    _guard,
    _invalid,
    _scalar,
    _sum,
)


def _tolerances(mass_atol: float, energy_atol: float, rtol: float):
    mass = _scalar(mass_atol, "mass_atol", minimum=0.0)
    energy = _scalar(energy_atol, "energy_atol", minimum=0.0)
    relative = _scalar(rtol, "rtol", minimum=0.0)
    if relative >= 1.0:
        _invalid("rtol", "relative tolerance must be smaller than one")
    return mass, energy, relative


def _residual(actual: float, target: float, absolute: float, relative: float) -> Dict[str, Any]:
    error = float(_finite(abs(actual - target)))
    allowed = float(_finite(absolute + relative * max(abs(actual), abs(target))))
    if allowed == 0.0:
        normalized = 0.0 if error == 0.0 else None
    else:
        normalized = error / allowed
        if not math.isfinite(normalized):
            normalized = None
    return {"actual": actual, "target": target, "absolute_error": error,
            "allowed_error": allowed, "normalized_residual": normalized,
            "passed": bool(error <= allowed)}


@_guard
def verify_boundary_conservation(*, areas: Any, mass_flux: Any, total_enthalpy: Any,
                                 target_mass_flow: float, target_enthalpy_flow: float,
                                 mass_atol: float = 1e-10, energy_atol: float = 1e-6,
                                 rtol: float = 1e-10) -> Dict[str, Any]:
    """Independently integrate final signed fluxes; target signs must match normals.

    Both targets are *integrals*: kg/s and W. This intentionally does not test
    only an average enthalpy, which could hide an incorrect total mass flow.
    """
    area = _array(areas, "areas", rank=1)
    if not len(area) or np.any(area <= 0.0):
        _invalid("areas", "all actual face areas must be strictly positive")
    flux = _face_scalar(mass_flux, len(area), "mass_flux")
    h0 = _face_scalar(total_enthalpy, len(area), "total_enthalpy")
    target_m = _scalar(target_mass_flow, "target_mass_flow")
    target_e = _scalar(target_enthalpy_flow, "target_enthalpy_flow")
    mass_abs, energy_abs, relative = _tolerances(mass_atol, energy_atol, rtol)
    actual_m = float(_finite(_sum(area * flux)))
    actual_e = float(_finite(_sum(area * flux * h0)))
    mass = _residual(actual_m, target_m, mass_abs, relative)
    energy = _residual(actual_e, target_e, energy_abs, relative)
    return {"passed": bool(mass["passed"] and energy["passed"]),
            "mass": mass, "total_enthalpy_flow": energy,
            "units": {"mass": "kg/s", "total_enthalpy_flow": "W"}}


@_guard
def reconstruct_mass_flow_inlet(*, mesh_id: str, face_ids: Sequence[Any], areas: Any,
                               normals: Any, target_mass_flow: float,
                               target_total_enthalpy: float, density: Any,
                               flux_shape: Any = None, enthalpy_profile: Any = None,
                               tangential_velocity: Any = None,
                               min_static_enthalpy: float = 0.0,
                               mass_atol: float = 1e-10, energy_atol: float = 1e-6,
                               rtol: float = 1e-10) -> Dict[str, Any]:
    """Construct a positive inflow with explicit *outward* high-fidelity normals.

    ``target_mass_flow`` is positive into the domain; returned normal flux is
    negative. ``flux_shape`` contains nonnegative relative mass-flux values,
    normalized by actual areas. An enthalpy profile is translated uniformly
    to reach the requested mass-weighted total enthalpy. Infeasible chosen
    shapes are rejected, not clipped or silently replaced by uniform fields.

    ``min_static_enthalpy`` uses the caller's enthalpy datum. The default zero
    is appropriate only for the usual sensible enthalpy datum h=0 at T=0 K;
    specify another admissible floor when using a different material datum.
    No temperature, static pressure, or equation-of-state agreement is inferred.
    """
    geometry = _geometry(mesh_id, face_ids, areas, normals)
    if geometry["normals"] is None:
        _invalid("normals", "inlet reconstruction requires outward unit normals")
    count = len(geometry["areas"])
    target_m = _scalar(target_mass_flow, "target_mass_flow", strictly_positive=True)
    target_h = _scalar(target_total_enthalpy, "target_total_enthalpy")
    floor = _scalar(min_static_enthalpy, "min_static_enthalpy")
    _tolerances(mass_atol, energy_atol, rtol)
    rho = _face_scalar(density, count, "density", positive=True)
    shape = np.ones(count) if flux_shape is None else _face_scalar(flux_shape, count, "flux_shape")
    if np.any(shape < 0.0):
        _invalid("flux_shape", "flux shape must be nonnegative; this inlet mode does not reconstruct backflow")
    weighted_shape = geometry["areas"] * shape
    shape_sum = float(_finite(_sum(weighted_shape)))
    if shape_sum <= 0.0:
        _invalid("flux_shape", "at least one positive face flux shape is required")
    # Normalize first; do not divide by an epsilon and distort small surfaces.
    positive_flux = target_m * (shape / shape_sum)
    signed_flux = -positive_flux
    positive_face_flow = positive_flux * geometry["areas"]
    actual_magnitude = float(_finite(_sum(positive_face_flow)))
    if actual_magnitude <= 0.0:
        raise CouplingOperatorError("COUPLING_NUMERICAL_FAILURE", "mass_flux",
                                    "inflow vanished during floating-point reconstruction")
    weights = positive_face_flow / actual_magnitude
    initial_h = np.full(count, target_h) if enthalpy_profile is None else _face_scalar(
        enthalpy_profile, count, "enthalpy_profile")
    mean_initial = float(_finite(_sum(weights * initial_h)))
    final_h = initial_h + (target_h - mean_initial)
    tangent = np.zeros((count, 3)) if tangential_velocity is None else _array(
        tangential_velocity, "tangential_velocity", rank=2)
    if tangent.shape != (count, 3):
        _invalid("tangential_velocity", "require one 3D vector per face")
    tangent_normal = np.sum(tangent * geometry["normals"], axis=1)
    tangent_size = np.sqrt(np.sum(tangent * tangent, axis=1))
    if np.any(np.abs(tangent_normal) > 1e-10 * np.maximum(tangent_size, 1.0)):
        _invalid("tangential_velocity", "provided tangential velocity has a normal component")
    normal_square = np.sum(geometry["normals"] * geometry["normals"], axis=1)
    velocity = (signed_flux / (rho * normal_square))[:, None] * geometry["normals"] + tangent
    kinetic = 0.5 * np.sum(velocity * velocity, axis=1)
    static_h = final_h - kinetic
    if np.any(static_h <= floor):
        raise CouplingOperatorError(
            "COUPLING_BOUNDARY_INFEASIBLE", "target_total_enthalpy",
            "chosen flux/enthalpy/density/tangent profiles violate the static enthalpy floor",
        )
    # Check the velocity-based mass flux actually transmitted to the adapter,
    # independently of the construction's intermediate weights.
    reconstructed_flux = rho * np.sum(velocity * geometry["normals"], axis=1)
    conservation = verify_boundary_conservation(
        areas=geometry["areas"], mass_flux=reconstructed_flux, total_enthalpy=final_h,
        target_mass_flow=-target_m, target_enthalpy_flow=-target_m * target_h,
        mass_atol=mass_atol, energy_atol=energy_atol, rtol=rtol,
    )
    if not conservation["passed"]:
        raise CouplingOperatorError("COUPLING_CONSERVATION_FAILED", "boundary",
                                    "final reconstructed boundary fails mass or total-enthalpy-flow conservation")
    result = _base(geometry, "BoundaryReconstruct")
    result.update({
        "action": "reconstructed", "mode": "mass_flow_inlet", "normal_convention": "outward",
        "face_ids": geometry["face_ids"],
        "target_inward_mass_flow": target_m, "target_total_enthalpy": target_h,
        "mass_flux": _finite(signed_flux), "total_enthalpy": _finite(final_h),
        "prescribed_fields": ["mass_flux", "total_enthalpy"],
        "diagnostic_fields": {"density": _finite(rho), "velocity": _finite(velocity),
                              "static_enthalpy": _finite(static_h)},
        "density_source": "supplied_current_iterate_not_prescribed",
        "equation_of_state_verified": False,
        "enthalpy_shift": float(_finite(target_h - mean_initial)),
        "min_static_enthalpy": floor, "conservation": conservation,
        "units": {"mass_flux": "kg/(m^2*s)", "total_enthalpy": "J/kg",
                  "density": "kg/m^3", "velocity": "m/s", "static_enthalpy": "J/kg"},
    })
    return result


@_guard
def reconstruct_pressure_outlet(*, mesh_id: str, face_ids: Sequence[Any], areas: Any,
                                normals: Any, static_pressure: Any,
                                backflow_total_enthalpy: Any = None) -> Dict[str, Any]:
    """Prescribe absolute static pressure only; never also constrain outlet flow.

    Scalars are explicitly broadcast. Backflow thermal data, if absent, must
    be supplied by the target solver's existing boundary configuration; this
    response alone does not define a complete CFD boundary condition.
    """
    geometry = _geometry(mesh_id, face_ids, areas, normals)
    if geometry["normals"] is None:
        _invalid("normals", "pressure outlet requires outward unit normals")
    count = len(geometry["areas"])
    if isinstance(static_pressure, (int, float, np.number)) and not isinstance(static_pressure, bool):
        pressure = np.full(count, _scalar(static_pressure, "static_pressure", strictly_positive=True))
    else:
        pressure = _face_scalar(static_pressure, count, "static_pressure", positive=True)
    h0 = None
    if backflow_total_enthalpy is not None:
        if isinstance(backflow_total_enthalpy, (int, float, np.number)) and not isinstance(
                backflow_total_enthalpy, bool):
            h0 = np.full(count, _scalar(backflow_total_enthalpy, "backflow_total_enthalpy"))
        else:
            h0 = _face_scalar(backflow_total_enthalpy, count, "backflow_total_enthalpy")
    result = _base(geometry, "BoundaryReconstruct")
    result.update({
        "action": "reconstructed", "mode": "pressure_outlet", "normal_convention": "outward",
        "face_ids": geometry["face_ids"], "static_pressure": _finite(pressure),
        "backflow_total_enthalpy": None if h0 is None else _finite(h0),
        "prescribed_fields": ["static_pressure"] + ([] if h0 is None else ["backflow_total_enthalpy"]),
        "mass_flow_prescribed": False,
        "requires_solver_backflow_thermal_condition": h0 is None,
        "equation_of_state_verified": False,
        "units": {"static_pressure": "Pa", "backflow_total_enthalpy": "J/kg"},
    })
    return result
