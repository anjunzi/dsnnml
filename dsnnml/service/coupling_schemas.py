"""Version 1 coupling HTTP contracts; runtime migration preserves wire fields."""
import typing as _typing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CouplingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConservationRequest(CouplingRequest):
    areas: _typing.List[float] = Field(..., max_length=4096, description="各界面单元实际面积，m²；严格正数，非归一化权重，长度 N")
    mass_flux: _typing.List[float] = Field(..., max_length=4096, description="各单元质量通量，kg/(m²·s)；非负，长度 N；不是单元总流量")
    enthalpy: _typing.List[float] = Field(..., max_length=4096, description="各单元比焓，J/kg；长度 N；不可传入温度")
    target_mass_flow: float = Field(..., description="目标总质量流量，kg/s，非负；等于 Σ(area_i × mass_flux_i)")
    target_enthalpy: float = Field(..., description="目标质量流量加权平均比焓，J/kg")
    lower_enthalpy: _typing.Union[_typing.List[float], None] = Field(None, max_length=4096, description="可选的逐单元比焓下限，J/kg，长度 N；截断后再次检查守恒")
    mass_tol: float = Field(1e-3, description="质量相对残差容限，0 < 值 <= 1；默认 0.1%")
    energy_tol: float = Field(5e-3, description="加权比焓相对残差容限，0 < 值 <= 1；默认 0.5%")
    mach_pred: _typing.Union[float, None] = Field(None, description="可选预测马赫数，非负；必须与 mach_reference 同时提供")
    mach_reference: _typing.Union[float, None] = Field(None, description="可选参考马赫数，非负；与预测值比较，不触发自动重算")
    mach_tol: float = Field(0.02, description="马赫数相对偏差容限，0 < 值 <= 1；默认 2%")


class RedistributionRequest(CouplingRequest):
    flows: _typing.List[float] = Field(..., max_length=4096, description="各抽气口总质量流量，kg/s，非负；长度 N；不做面积加权")
    target_total: float = Field(..., description="目标总质量流量，kg/s，非负")
    ratios: _typing.List[float] = Field(..., max_length=4096, description="残差分配比例，非负、长度 N、总和 > 1e-12；服务内部归一化")
    mass_tol: float = Field(1e-3, description="总流量相对残差容限，0 < 值 <= 1")


class TimeAlignmentRequest(CouplingRequest):
    source_times: _typing.List[float] = Field(..., max_length=4096, description="源时间点，秒；严格递增，至少 3 点，最多 4096 点")
    values: _typing.List[_typing.List[float]] = Field(..., max_length=4096, description="源数据矩阵 [T_source,D]；D=1..32，总元素 <=65536；同一通道单位必须一致")
    target_times: _typing.List[float] = Field(..., max_length=4096, description="目标时间点，秒；严格递增，至少 2 点；不得超出源区间，输出元素 <=65536")
    conservative: bool = Field(True, description="是否保持各通道时间积分；true 要求源/目标区间端点完全相同；不是一般信号都需要此约束")
    tol_direct: float = Field(1e-3, description="无需修正的相对积分残差阈值；0 < 值 <= tol_scale")
    tol_scale: float = Field(1e-2, description="允许比例修正的残差上限；tol_direct <= 值 <= 1；达到上限即 recompute")


class CouplingResult(BaseModel):
    schema_version: Literal["1.0"] = Field("1.0", description="耦合计算契约版本")
    device: Literal["cpu"] = Field("cpu", description="本版同步计算固定使用 CPU float64；与训练设备目录无关")
    action: Literal["direct", "corrected", "scaled", "recompute"] = Field(..., description="direct=直接使用；corrected=空间守恒校正；scaled=时间积分比例校正；recompute=不可自动推进下游")
    reasons: _typing.List[str] = Field(default_factory=list, description="需要重算的机器可读原因；空数组表示无重算原因；服务不自动执行重算")


class ConservationResponse(CouplingResult):
    mass_flux: _typing.List[float] = Field(..., description="最终质量通量，kg/(m²·s)；recompute 时仅供诊断")
    enthalpy: _typing.List[float] = Field(..., description="最终比焓（含下限截断），J/kg；recompute 时仅供诊断")
    actual_mass_flow: float = Field(..., description="最终实际总质量流量，kg/s")
    actual_enthalpy: _typing.Union[float, None] = Field(..., description="最终质量加权平均比焓，J/kg；实际流量 <=1e-12 时未定义，返回 null")
    mass_residual_before: float = Field(..., description="校正前总流量相对残差，分母为 abs(target)+1e-12")
    mass_residual_after: float = Field(..., description="最终总流量相对残差")
    energy_residual_before: float = Field(..., description="能量校正前的加权比焓残差；零流量时仅为数值诊断，不代表定义了比焓均值")
    energy_residual_after: _typing.Union[float, None] = Field(..., description="截断后的真实比焓残差；零流量未定义时为 null")
    mass_corrected: bool = Field(..., description="是否实际应用质量比例修正；零流量无法比例修正时为 false")
    energy_corrected: bool = Field(..., description="是否实际应用比焓平移修正")
    clipped_count: int = Field(..., description="低于指定比焓下限并被截断的单元数")


class RedistributionResponse(CouplingResult):
    flows: _typing.List[float] = Field(..., description="最终各口流量，kg/s；产生负流量候选时返回原输入且 action=recompute")
    actual_total: float = Field(..., description="返回数组的总流量，kg/s")
    mass_residual_before: float = Field(..., description="原始总流量相对残差")
    mass_residual_after: float = Field(..., description="返回数组的真实总流量相对残差")


class TimeAlignmentResponse(CouplingResult):
    target_times: _typing.List[float] = Field(..., description="目标时间轴，秒")
    values: _typing.List[_typing.List[float]] = Field(..., description="对齐后的 [T_target,D] 矩阵，单位与输入相同；recompute 时仅供诊断")
    cons_residual_before: _typing.Union[float, None] = Field(..., description="插值后修正前的最大通道积分相对残差；非守恒模式为 null")
    cons_residual_after: _typing.Union[float, None] = Field(..., description="最终返回数据的最大通道积分相对残差；非守恒模式为 null")
    source_integrals: _typing.Union[_typing.List[float], None] = Field(..., description="源数据各通道梯形时间积分；单位=输入通道单位×秒；非守恒模式为 null")
    result_integrals: _typing.Union[_typing.List[float], None] = Field(..., description="返回数据各通道梯形时间积分；非守恒模式为 null")
