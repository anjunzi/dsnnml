"""Build and bind an actual projection identity without rollout or registration.

Numerical construction belongs to the owned bounded worker. Parent verification
binds its typed report to pinned sources, not a proof against a hostile worker.
"""
import typing as _typing
from typing import Any, Literal

from pydantic import BaseModel, Field

from dsnnml.domain.fixed_pod_geometry import projection_dimensions_valid, projection_rollout_cost


class ProjectionInspectionSource(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    artifact_id: str = Field(..., min_length=1, description="原请求的固定来源标识；不新建制品")
    version: str = Field(..., min_length=1, description="本次核验的固定来源版本")
    checksum: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$", description="由工作进程读取并由父进程重读核对的来源字节摘要")
    metadata: _typing.Dict[str, Any] = Field(..., description="原请求精确坐标、单位及来源声明；不认证物理真实性")


class ProjectionInspectionDimensions(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    states: int = Field(..., ge=1, le=2048, description="原始状态维数n")
    pod_modes: int = Field(..., ge=1, le=256, description="固定基底保留阶数r，不能超过n")
    inputs: int = Field(..., ge=1, le=128, description="控制输入维数m")
    outputs: int = Field(..., ge=1, le=512, description="观测输出维数p")
    steps: int = Field(..., ge=1, le=10000, description="轨迹内固定周期控制区间数；本检查不推进轨迹")


class ProjectionInspectionReport(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    contract: Literal["pod-projection-identity-inspection-v1"] = Field(..., description="实际构建投影包与轨迹绑定身份核验合同")
    source: ProjectionInspectionSource = Field(..., description="连续源算子的精确身份与声明")
    basis: ProjectionInspectionSource = Field(..., description="固定POD基底的精确身份与声明")
    trajectory: ProjectionInspectionSource = Field(..., description="声明投影包摘要的固定轨迹身份与声明")
    dimensions: ProjectionInspectionDimensions = Field(..., description="实际输入维度及轨迹步数")
    artifact_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="本次在内存构建并回读核验的真实投影ZIP摘要；不是已登记制品")
    artifact_bytes: int = Field(..., gt=0, le=64 * 1024 * 1024, description="实际投影包字节数；本检查不持久化或返回ZIP")
    sample_period_seconds: float = Field(..., gt=0, description="投影构建及轨迹对齐的固定采样周期，单位秒")
    budget: _typing.Dict[str, int] = Field(..., description="原轨迹返回元素和推进运算预算；检查预算但不实际自由推进")
    projection_artifact_identity_verified: Literal[True] = Field(..., description="轨迹声明摘要与本次实际生成投影包摘要一致")
    cross_file_consistency_verified: Literal[True] = Field(..., description="固定来源、坐标、时间、尺寸和原预算已通过")
    numerical_prerequisites_verified: Literal[True] = Field(..., description="原构建器的基底正交与投影/离散数值检查通过，不证明轨迹误差或业务资格")
    training_performed: Literal[False] = Field(..., description="未训练、拟合基底或辨识动力学")
    rollout_performed: Literal[False] = Field(..., description="没有推进或评估参考轨迹")
    full_execution_verified: Literal[False] = Field(..., description="未验证完整订单执行、交付或业务达标")
    physical_provenance_verified: Literal[False] = Field(..., description="不认证数据提供方物理来源真实性")
    description_zh: str = Field(..., description="本检查的范围与未验证内容")


def inspect_projection_from_artifacts(source, basis, trajectory, *, sample_period_seconds):
    """Use original readers and builder; discard package after binding its hash."""
    from dsnnml.service.pod_projection_build import _build_loaded_projection, load_projection_inputs
    from dsnnml.service.pod_projection_execution import load_projection_trajectory

    loaded = load_projection_inputs(source, basis)
    n, r = loaded["fixed"]["basis"].shape
    m, p = loaded["matrices"]["B"].shape[1], loaded["matrices"]["C"].shape[0]
    observed = load_projection_trajectory(trajectory, source_metadata=loaded["source_meta"],
        states=n, rank=r, inputs=m, outputs=p, sample_period_seconds=sample_period_seconds)
    # Reject invalid time/geometry/budget before expensive numerical construction.
    raw, built = _build_loaded_projection(loaded, sample_period_seconds=sample_period_seconds)
    if observed["reference"].metadata["projection_sha256"] != built["artifact_sha256"]:
        raise ValueError("轨迹声明摘要与当前源算子、基底和采样周期的实际投影包不一致。")
    refs = dict(source=loaded["source_ref"], basis=loaded["basis_ref"], trajectory=observed["reference"])
    identities = {role: {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}
                  for role, ref in refs.items()}
    return dict(contract="pod-projection-identity-inspection-v1", **identities,
        dimensions=dict(states=n, pod_modes=r, inputs=m, outputs=p, steps=len(observed["arrays"]["controls"])),
        artifact_sha256=built["artifact_sha256"], artifact_bytes=len(raw),
        sample_period_seconds=float(sample_period_seconds), budget=observed["budget"],
        projection_artifact_identity_verified=True, cross_file_consistency_verified=True,
        numerical_prerequisites_verified=True, training_performed=False, rollout_performed=False,
        full_execution_verified=False, physical_provenance_verified=False,
        description_zh="实际投影包与轨迹声明身份一致；未训练、自由推进、评估误差、登记或批准完整执行。")


def verify_projection_inspection(body, report):
    """Parent rebinds identity and current bytes; never repeats projection/expm."""
    from dsnnml.service.pod_projection_execution import _read, _reference

    checked = ProjectionInspectionReport.model_validate(report).model_dump(mode="json")
    for key in ("training_performed", "rollout_performed", "full_execution_verified", "physical_provenance_verified"):
        if report[key] is not False:
            raise ValueError("projection inspection must not grant execution")
    for key in ("projection_artifact_identity_verified", "cross_file_consistency_verified", "numerical_prerequisites_verified"):
        if report[key] is not True:
            raise ValueError("projection inspection prerequisite flags")
    dims = checked["dimensions"]
    args = (dims["states"], dims["pod_modes"], dims["inputs"], dims["outputs"])
    cost = projection_rollout_cost(dims["steps"], *args)
    if (not projection_dimensions_valid(*args)
            or checked["sample_period_seconds"] != body["sample_period_seconds"]
            or isinstance(body["sample_period_seconds"], bool)
            or checked["artifact_sha256"] != body["trajectory"]["metadata"]["projection_sha256"]
            or checked["budget"] != {**cost, "return_element_limit": 1048576, "multiply_add_limit": 50000000}
            or cost["return_elements"] > 1048576 or cost["multiply_adds"] > 50000000):
        raise ValueError("projection inspection request, identity or budget mismatch")
    contracts = dict(source="pod-continuous-source-v1", basis="pod-fixed-basis-v1", trajectory="pod-projection-trajectory-v1")
    for role, limit in (("source", 64), ("basis", 8), ("trajectory", 32)):
        ref = _reference(body[role], "dataset", "npz")
        if (ref.metadata.get("contract_id") != contracts[role]
                or checked[role] != {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}):
            raise ValueError("projection inspection source identity")
        _read(ref, limit * 1024 * 1024)
    return checked
