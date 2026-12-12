"""Typed no-fit inspection evidence and parent-side pinned-source revalidation.

Numerical results come from the owned bounded worker, not a hostile-executor
proof. The parent checks contracts/identities/current bytes without rerunning SVD.
"""
import typing as _typing
from typing import Any, Literal

from pydantic import BaseModel, Field


class IdentificationInspectionSource(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    artifact_id: str = Field(..., min_length=1, description="原始固定文件标识，不是本接口新建的制品")
    version: str = Field(..., min_length=1, description="本次核验的不可变来源版本")
    checksum: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$", description="本次实际读取并由父进程复核的固定字节摘要")
    metadata: _typing.Dict[str, Any] = Field(..., description="原请求的精确物理坐标、单位、角色及来源组声明；不认证物理真实性")


class IdentificationDesignInspection(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    contract: Literal["pod-identification-design-inspection-v1"] = Field(..., description="只分析训练设计矩阵的数值前提合同")
    scope: Literal["training_design_only"] = Field(..., description="仅训练设计；独立验收数据不参与SVD")
    numerical_prerequisites_verified: Literal[True] = Field(..., description="本次固定基底正交及训练设计满秩/条件数检查已通过，不是完整运行资格")
    basis_orthonormal: Literal[True] = Field(..., description="固定基底通过欧氏列正交归一核验，不自动正交化")
    design_rank: int = Field(..., ge=3, le=385, description="列缩放设计矩阵的SVD秩，必须等于design_width")
    scaled_condition_number: float = Field(..., ge=1, le=1e8, description="列缩放矩阵最大/最小奇异值比，不是原物理坐标矩阵条件数")
    rank_relative_cutoff: Literal[1e-8] = Field(..., description="奇异值严格大于最大奇异值乘该阈值才计入秩")
    condition_limit: Literal[1e8] = Field(..., description="允许的列缩放条件数上限；秩截断规则同时适用")
    basis_absolute_tolerance: Literal[1e-5] = Field(..., description="基底V转置乘V与单位阵的绝对容差；相对容差为零")
    trajectory_count: int = Field(..., ge=1, le=128, description="参与设计矩阵的独立训练轨迹数")
    transition_count: int = Field(..., ge=3, le=10000, description="训练轨迹内转移数之和，不跨轨迹首尾拼接")
    design_width: int = Field(..., ge=3, le=385, description="待辨识特征数r+m+1，包含常数仿射项")
    sample_period_seconds: float = Field(..., gt=0, description="已检查的固定采样周期，单位秒")
    training_input_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="原模型身份前缀的basis/mean/states/controls/outputs/dt归一化数值摘要；不是原文件摘要或训练后模型身份")
    training_performed: Literal[False] = Field(..., description="未求解模型权重，也没有优化器训练")
    full_execution_verified: Literal[False] = Field(..., description="未验证拟合权重、自由推进、独立误差或最终交付")
    physical_provenance_verified: Literal[False] = Field(..., description="未认证提供方物理来源真实性")
    description_zh: str = Field(..., description="数值前提范围的中文解释")


class IdentificationInspectionReport(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    contract: Literal["pod-identification-numerical-inspection-v1"] = Field(..., description="固定来源的整单输入及训练数值前提检查合同")
    design: IdentificationDesignInspection = Field(..., description="仅训练轨迹的正交、满秩及条件数结果")
    basis: IdentificationInspectionSource = Field(..., description="本次固定基底身份及声明")
    training: _typing.List[IdentificationInspectionSource] = Field(..., min_length=1, max_length=128, description="按请求顺序核验的训练来源")
    evaluation: _typing.List[IdentificationInspectionSource] = Field(..., min_length=1, max_length=128, description="只做整单输入检查的独立验收来源，未评估预测误差")
    estimated_work: int = Field(..., ge=1, le=50000000, description="原整单读取器的累计运算估算，不是耗时或内存SLA")
    cross_file_consistency_verified: Literal[True] = Field(..., description="坐标、角色、分组互斥、去重、对齐与原累计预算已通过")
    training_performed: Literal[False] = Field(..., description="本接口没有辨识权重或训练模型")
    full_execution_verified: Literal[False] = Field(..., description="不授予正式执行、交付或业务发布资格")
    physical_provenance_verified: Literal[False] = Field(..., description="来源真实性仍由数据提供方负责")
    description_zh: str = Field(..., description="检查结果和未验证范围的中文解释")


def verify_inspection_report(body, report):
    """Reject malformed/stale/substituted evidence, without numerical execution.

    This is source binding, not independent reproduction of a worker's SVD.
    Caller owns the temporary worker workspace and must not accept client reports.
    """
    from dsnnml.service.pod_projection_execution import _read, _reference

    checked = IdentificationInspectionReport.model_validate(report).model_dump(mode="json")
    for value in (report, report["design"]):
        for key in ("training_performed", "full_execution_verified", "physical_provenance_verified"):
            if value[key] is not False:
                raise ValueError("inspection must not grant execution")
    if (report["cross_file_consistency_verified"] is not True
            or report["design"]["basis_orthonormal"] is not True
            or report["design"]["numerical_prerequisites_verified"] is not True):
        raise ValueError("inspection prerequisite flags")
    design = checked["design"]
    if (design["sample_period_seconds"] != body["sample_period_seconds"]
            or design["trajectory_count"] != len(body["training"])
            or design["design_rank"] != design["design_width"]
            or design["transition_count"] < design["design_width"]):
        raise ValueError("inspection request or rank mismatch")
    for role in ("basis", "training", "evaluation"):
        expected = [body[role]] if role == "basis" else body[role]
        actual = [checked[role]] if role == "basis" else checked[role]
        if len(expected) != len(actual):
            raise ValueError("inspection source count")
        for raw, evidence in zip(expected, actual):
            ref = _reference(raw, "dataset", "npz")
            if evidence != {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}:
                raise ValueError("inspection source identity")
            _read(ref, (8 if role == "basis" else 32) * 1024 * 1024)
    return checked
