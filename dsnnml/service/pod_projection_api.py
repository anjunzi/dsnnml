"""Projection construction, registration, download and read-only evaluation."""
import typing as _typing
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, field_validator

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.pod_projection_contracts import projection_contract_catalog
from dsnnml.service.pod_projection_inspection import ProjectionInspectionReport
from dsnnml.service.pod_projection_store import PODProjectionStore
from dsnnml.service.pod_projection_worker import (
    ProjectionEvaluationError,
    evaluate_isolated,
    inspect_projection_isolated,
)
from dsnnml.service.schemas import ApiErrorResponse


class ProjectionArtifactRef(BaseModel):
    model_config = {"extra": "forbid"}
    artifact_id: str = Field(..., min_length=1, max_length=256, description="外部授权来源制品标识")
    uri: str = Field(..., min_length=1, max_length=4096, description="已物化的绝对本地文件路径或file URI，不支持远程或网络共享")
    kind: Literal["model"] = Field(..., description="投影制品类型，固定model")
    format: Literal["zip"] = Field(..., description="pod-source-projection-v1未压缩ZIP制品，最大64MiB")
    version: str = Field(..., min_length=1, max_length=128, description="来源制品不可变版本，不替代内容摘要")
    checksum: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$", description="可信来源提供的完整文件SHA256，含sha256:前缀")
    metadata: _typing.Dict[str, Any] = Field(..., description="须精确声明contract_id=pod-source-projection-v1，不接受额外元数据")


class ProjectionTrajectoryRef(ProjectionArtifactRef):
    kind: Literal["dataset"] = Field(..., description="轨迹类型，固定dataset")
    format: Literal["npz"] = Field(..., description="五数组未压缩NPZ，最大32MiB；实数、固定时间网格")
    metadata: _typing.Dict[str, Any] = Field(..., description="pod-projection-trajectory-v1合同、projection_sha256、coordinate_frame、有序states/controls/outputs名称单位、秒/零阶保持/起点输出声明；须与制品完全一致")


class ProjectionEvaluationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    projection: ProjectionArtifactRef = Field(..., description="已构建的源算子POD投影包，不是原始快照或普通POD权重")
    trajectory: ProjectionTrajectoryRef = Field(..., description="包含初态、控制、时间及全阶参考状态/输出的固定坐标验收轨迹")


class ProjectionEvaluationResponse(BaseModel):
    contract: Literal["pod-projection-evaluation-v1"] = Field(..., description="评估报告合同版本")
    metrics: _typing.Dict[str, Any] = Field(..., description="逐坐标RMSE、最大绝对误差和初态投影残差；仅所给轨迹范围")
    projection: _typing.Dict[str, str] = Field(..., description="实际评估投影包的标识、版本与摘要")
    trajectory: _typing.Dict[str, str] = Field(..., description="实际评估轨迹的标识、版本与摘要")
    coordinates: _typing.Dict[str, Any] = Field(..., description="状态、控制、输出的有序坐标和物理单位")
    source_version: str = Field(..., description="投影包内原算子声明版本")
    basis_version: str = Field(..., description="投影包内POD基底声明版本")
    sample_period_seconds: float = Field(..., description="固定推进周期，单位秒")
    description_zh: str = Field(..., description="评估含义及不适用范围的中文说明")


class ProjectionBuildInput(ProjectionTrajectoryRef):
    format: Literal["npz"] = Field(..., description="未压缩原矩阵NPZ；源算子A/B/C/D或固定基底basis/mean")
    metadata: _typing.Dict[str, Any] = Field(..., description="源pod-continuous-source-v1或基底pod-fixed-basis-v1合同及有序坐标、单位、坐标系")


class ProjectionBuildRequest(BaseModel):
    model_config = {"extra": "forbid"}
    source: ProjectionBuildInput = Field(..., description="连续源算子A/B/C/D，已授权本地文件，最大64MiB")
    basis: ProjectionBuildInput = Field(..., description="已有固定POD基底basis和mean，最大8MiB，不拟合新基底")
    sample_period_seconds: float = Field(..., gt=0, allow_inf_nan=False, description="正数固定推进周期，单位秒")

    @field_validator("sample_period_seconds", mode="before")
    @classmethod
    def numeric_period(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("周期必须是数值，不接受布尔或字符串")
        return value


class ProjectionInspectionRequest(ProjectionBuildRequest):
    trajectory: ProjectionTrajectoryRef = Field(..., description="绑定实际投影包摘要的固定参考轨迹；只核对输入及身份，不推进或评估误差")

    @field_validator("source", "basis", "trajectory")
    @classmethod
    def input_contract(cls, value, info):
        expected = {"source": "pod-continuous-source-v1", "basis": "pod-fixed-basis-v1",
                    "trajectory": "pod-projection-trajectory-v1"}
        if value.metadata.get("contract_id") != expected[info.field_name]:
            raise ValueError("来源须声明对应的固定投影输入合同")
        return value


class ProjectionRegistration(BaseModel):
    artifact: ProjectionArtifactRef = Field(..., description="服务登记的不可变投影制品引用，可用于轨迹评估")
    provenance: _typing.Dict[str, Any] = Field(..., description="两份原来源的标识/版本/摘要、产物摘要及构建周期；不是业务授权凭据")


router = APIRouter(prefix="/pod-projections", tags=["POD源算子投影"],
                   responses={404: {"model": ApiErrorResponse}, 422: {"model": ApiErrorResponse}, 503: {"model": ApiErrorResponse},
                              504: {"model": ApiErrorResponse}})


@router.post("/evaluate", response_model=ProjectionEvaluationResponse, summary="评估固定POD投影的自由轨迹预测误差",
             description="同步只读CPU子进程，单应用进程单槽、限时30秒，不训练、不创建订单/Run、不登记模型；来源访问授权由外部接入层负责。")
def evaluate(body: ProjectionEvaluationRequest):
    try:
        return evaluate_isolated(body.projection.model_dump(), body.trajectory.model_dump())
    except ProjectionEvaluationError as exc:
        code = {"POD_EVALUATION_BUSY": 503, "POD_EVALUATION_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(code, exc.code, exc.description_zh,
                               retryable=exc.code == "POD_EVALUATION_BUSY") from exc


@router.post("/validate", response_model=ProjectionInspectionReport, summary="只核验投影输入、数值前提及实际包身份",
    description="读取固定源/基底/轨迹，在共享单槽CPU子进程中实际构建并回读投影包，比对轨迹声明摘要；不拟合、不自由推进、不评估误差、不保存或登记包、不创建订单/Run。子进程30秒，父进程重读来源不含在时限内，不是端到端SLA。忙不排队，不接受客户端通过证明；来源访问授权由外部接入层负责，结果不是完整提交或业务资格。")
def validate_projection(body: ProjectionInspectionRequest):
    try:
        return inspect_projection_isolated(**body.model_dump())
    except ProjectionEvaluationError as exc:
        status = {"POD_PROJECTION_INSPECTION_BUSY": 503,
                  "POD_PROJECTION_INSPECTION_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, exc.description_zh,
                               retryable=exc.code == "POD_PROJECTION_INSPECTION_BUSY") from exc


def _store(request):
    return PODProjectionStore(request.app.state.manager.jobs_dir / ".pod-projections")


@router.post("", response_model=ProjectionRegistration, status_code=201, summary="构建并登记POD源算子投影制品",
             description="同步CPU构建，不训练或创建Run。成功即新登记，非幂等，请勿在响应未知时盲目重试。")
def create_projection(body: ProjectionBuildRequest, request: Request):
    try:
        return _store(request).create(body.source.model_dump(), body.basis.model_dump(),
                                      sample_period_seconds=body.sample_period_seconds)
    except ProjectionEvaluationError as exc:
        status = {"POD_BUILD_BUSY": 503, "POD_BUILD_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, exc.description_zh, retryable=exc.code == "POD_BUILD_BUSY") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(422, "POD_REGISTRATION_INVALID", "投影制品无法完整发布。") from exc


@router.get("/contracts", summary="查询POD投影专用数据合同", response_model=_typing.Dict[str, Any],
            description="与投影数值读取器共用数组及大小规则；不是训练图组件输入合同，也不授予生产订单资格。")
def get_contracts():
    return projection_contract_catalog()


@router.get("/{artifact_id}", response_model=ProjectionRegistration, summary="查询投影登记及来源")
def get_projection(artifact_id: str, request: Request):
    return _registered(request, artifact_id, download=False)


@router.get("/{artifact_id}/model", response_class=Response, summary="下载已核验摘要的投影ZIP")
def download_projection(artifact_id: str, request: Request):
    raw = _registered(request, artifact_id, download=True)
    return Response(raw, media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="projection.zip"'})


def _registered(request, identifier, *, download):
    try:
        store = _store(request)
        return store.download(identifier) if download else store.get(identifier)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "POD_REGISTRATION_NOT_FOUND", "投影登记或制品不存在。") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ApiHTTPException(422, "POD_REGISTRATION_INVALID", "投影登记或制品校验失败。") from exc
