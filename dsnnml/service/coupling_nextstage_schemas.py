"""Bounded, strict Python 3.8-compatible contracts for steady coupling tools."""
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class SurfaceGeometry(StrictRequest):
    mesh_id: str = Field(..., min_length=1, max_length=256)
    face_ids: List[Union[str, int]] = Field(..., min_length=1, max_length=4096)
    areas: List[float] = Field(..., min_length=1, max_length=4096, description="Face areas in m^2")


class SurfaceIntegralRequest(SurfaceGeometry):
    values: Union[List[float], List[List[float]]]
    value_unit: str = Field(..., min_length=1, max_length=64)
    mode: Literal["area", "normal_flux"] = "area"
    normals: Optional[List[List[float]]] = None


class SurfaceAverageRequest(SurfaceGeometry):
    values: Union[List[float], List[List[float]]]
    value_unit: str = Field(..., min_length=1, max_length=64)
    weighting: Literal["area", "signed_mass", "forward_mass"] = "area"
    mass_flux: Optional[List[float]] = Field(None, max_length=4096)
    zero_atol: float = Field(1e-12, ge=0)
    zero_rtol: float = Field(1e-10, ge=0)


class SurfaceSummaryRequest(SurfaceGeometry):
    normals: List[List[float]] = Field(..., max_length=4096)
    density: List[float] = Field(..., max_length=4096, description="kg/m^3")
    velocity: List[List[float]] = Field(..., max_length=4096, description="m/s")
    total_enthalpy: List[float] = Field(..., max_length=4096, description="J/kg, including kinetic energy")
    normal_convention: Literal["outward"] = "outward"
    backflow_policy: Literal["signed", "reject"] = "signed"
    static_pressure: Optional[List[float]] = Field(None, max_length=4096)
    total_pressure: Optional[List[float]] = Field(None, max_length=4096)
    total_pressure_rule: Optional[Literal["area", "signed_mass", "forward_mass"]] = None
    zero_atol: float = Field(1e-12, ge=0)
    zero_rtol: float = Field(1e-10, ge=0)


class MassFlowBoundaryRequest(SurfaceGeometry):
    mode: Literal["mass_flow_inlet"] = "mass_flow_inlet"
    normals: List[List[float]] = Field(..., max_length=4096, description="Outward from the high-dimensional domain")
    target_mass_flow: float = Field(..., gt=0, description="Positive into the domain, kg/s")
    target_total_enthalpy: float = Field(..., description="J/kg")
    density: List[float] = Field(..., max_length=4096, description="Current-iterate density, used for feasibility only")
    flux_shape: Optional[List[float]] = Field(None, max_length=4096)
    enthalpy_profile: Optional[List[float]] = Field(None, max_length=4096)
    tangential_velocity: Optional[List[List[float]]] = Field(None, max_length=4096)
    min_static_enthalpy: float = 0.0
    mass_atol: float = Field(1e-10, gt=0)
    energy_atol: float = Field(1e-6, gt=0)
    rtol: float = Field(1e-10, ge=0)


class PressureBoundaryRequest(SurfaceGeometry):
    mode: Literal["pressure_outlet"] = "pressure_outlet"
    normals: List[List[float]] = Field(..., max_length=4096)
    static_pressure: Union[float, List[float]]
    backflow_total_enthalpy: Optional[Union[float, List[float]]] = None


class SolverGroupRequest(StrictRequest):
    initial_state: Dict[str, Any]
    idempotency_key: str = Field(..., min_length=1, max_length=128)


class ROMAssessmentRequest(StrictRequest):
    evidence: Dict[str, Any]
    thresholds: Dict[str, float]
