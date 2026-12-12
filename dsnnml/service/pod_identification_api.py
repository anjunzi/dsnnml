"""Public isolated sampled POD identification and owned artifact retrieval."""
import typing as _typing
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, field_validator

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.pod_identification_contracts import identification_contract_catalog
from dsnnml.service.pod_identification_inspection import IdentificationInspectionReport
from dsnnml.service.pod_identification_store import PODIdentificationStore
from dsnnml.service.pod_projection_api import ProjectionArtifactRef
from dsnnml.service.pod_projection_worker import (
    ProjectionEvaluationError,
    inspect_identification_isolated,
)
from dsnnml.service.schemas import ApiErrorResponse


class IdentificationCoordinate(BaseModel):
    model_config = {"extra": "forbid"}
    name: str = Field(..., min_length=1, max_length=128, description="物理坐标名称，同一轴内不可重复，顺序必须对应数组列")
    unit: str = Field(..., min_length=1, max_length=128, description="物理单位，所有来源必须一致，不自动换算")


class IdentificationBasisMetadata(BaseModel):
    model_config = {"extra": "forbid"}
    contract_id: Literal["pod-identification-basis-v1"] = Field(..., description="固定基底来源合同")
    coordinate_frame: str = Field(..., min_length=1, max_length=128, description="固定物理坐标系标识")
    states: _typing.List[IdentificationCoordinate] = Field(..., min_length=1, max_length=2048, description="有序全阶状态坐标")
    fit_group_ids: _typing.List[str] = Field(..., min_length=1, max_length=128, description="基底拟合使用的实验组，只能来自训练组，不得含验收组")


class IdentificationTrajectoryMetadata(BaseModel):
    model_config = {"extra": "forbid"}
    contract_id: Literal["pod-identification-trajectory-v1"] = Field(..., description="离散辨识轨迹合同")
    coordinate_frame: str = Field(..., min_length=1, max_length=128, description="须与基底一致的坐标系")
    states: _typing.List[IdentificationCoordinate] = Field(..., min_length=1, max_length=2048, description="有序状态列，与基底一致")
    controls: _typing.List[IdentificationCoordinate] = Field(..., min_length=1, max_length=128, description="有序区间控制列")
    outputs: _typing.List[IdentificationCoordinate] = Field(..., min_length=1, max_length=512, description="有序区间起点输出列")
    group_id: str = Field(..., min_length=1, max_length=128, description="来源实验组；同组切片必须使用同一标识，训练与验收组互斥")
    role: Literal["training", "evaluation"] = Field(..., description="轨迹用途：训练或独立验收，须与所在列表一致")
    time_unit: Literal["s"] = Field(..., description="时间单位固定秒")
    control_hold: Literal["zero_order"] = Field(..., description="每个区间的控制保持常数")
    output_alignment: Literal["interval_start"] = Field(..., description="输出对应区间起点，不是推进后时刻")


class IdentificationBasisRef(ProjectionArtifactRef):
    kind: Literal["dataset"] = Field(..., description="固定dataset类型")
    format: Literal["npz"] = Field(..., description="未压缩basis/mean两数组NPZ，最大8MiB")
    metadata: IdentificationBasisMetadata = Field(..., description="基底物理坐标与拟合来源声明")


class IdentificationTrajectoryRef(IdentificationBasisRef):
    format: Literal["npz"] = Field(..., description="未压缩states/controls/outputs/times_seconds四数组NPZ，最大32MiB")
    metadata: IdentificationTrajectoryMetadata = Field(..., description="轨迹有序物理坐标、时间和拆分声明")


class IdentificationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    basis: IdentificationBasisRef = Field(..., description="已拟合固定基底，本接口不重新拟合基底")
    training: _typing.List[IdentificationTrajectoryRef] = Field(..., min_length=1, max_length=128, description="参与离散仿射辨识的独立轨迹")
    evaluation: _typing.List[IdentificationTrajectoryRef] = Field(..., min_length=1, max_length=128, description="不参与拟合的验收轨迹，来源组不得与训练重叠")
    sample_period_seconds: float = Field(..., gt=0, allow_inf_nan=False, description="所有轨迹一致的正数采样周期，单位秒")

    @field_validator("sample_period_seconds", mode="before")
    @classmethod
    def numeric_period(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("周期须为数值，不接受布尔或字符串")
        return value


class IdentificationArtifactRef(ProjectionArtifactRef):
    format: Literal["zip"] = Field(..., description="pod-identified-discrete-v1离散辨识ZIP，最大16MiB，无pickle")
    metadata: _typing.Dict[str, Any] = Field(..., description="固定contract_id=pod-identified-discrete-v1，与源算子投影包不同")


class IdentificationRegistration(BaseModel):
    artifact: IdentificationArtifactRef = Field(..., description="服务登记的不可变辨识模型引用")
    report: _typing.Dict[str, Any] = Field(..., description="来源、训练诊断及逐条验收误差；不等于业务发布许可")


router = APIRouter(prefix="/pod-identifications", tags=["POD采样动力学辨识"],
    responses={code: {"model": ApiErrorResponse} for code in (404, 422, 503, 504)})


def _store(request):
    return PODIdentificationStore(request.app.state.manager.jobs_dir / ".pod-identifications")


@router.post("/validate", response_model=IdentificationInspectionReport, summary="只校验固定基底辨识的输入与数值前提",
    description="同步限时CPU子进程，与原POD计算共享每进程单槽；子进程30秒上限，父进程复核来源字节，不保证端到端30秒。检查组互斥/去重/预算及基底正交、仅训练设计矩阵SVD；不拟合权重、不登记制品、不创建订单/Run。报告不批准正式执行或业务交付；正式辨识仍重验。忙时不排队、不自动重试；只读取已授权本地固定文件。")
def validate_identification(body: IdentificationRequest):
    try:
        return inspect_identification_isolated(**body.model_dump())
    except ProjectionEvaluationError as exc:
        status = {"POD_IDENTIFICATION_INSPECTION_BUSY": 503,
                  "POD_IDENTIFICATION_INSPECTION_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, exc.description_zh,
                               retryable=exc.code == "POD_IDENTIFICATION_INSPECTION_BUSY") from exc


@router.post("", response_model=IdentificationRegistration, status_code=201, summary="辨识、验收并登记固定基底离散模型",
    description="同步CPU子进程，单应用进程与POD投影共享单槽，30秒上限。拟合离散仿射算子，不训练基底、不创建订单/Run。非幂等，响应未知请勿盲目重试；外部接入层负责来源授权。")
def create_identification(body: IdentificationRequest, request: Request):
    try:
        return _store(request).create(**body.model_dump())
    except ProjectionEvaluationError as exc:
        status = {"POD_IDENTIFICATION_BUSY": 503, "POD_IDENTIFICATION_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, exc.description_zh,
                               retryable=exc.code == "POD_IDENTIFICATION_BUSY") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ApiHTTPException(422, "POD_IDENTIFICATION_REGISTRATION_INVALID", "辨识制品无法完整发布。") from exc


@router.get("/contracts", response_model=_typing.Dict[str, Any], summary="查询辨识专用数据合同与预算",
            description="与实际NPZ读取器共用数组规则；不是通用数据校验或生产图准入声明。")
def get_contracts():
    return identification_contract_catalog()


@router.get("/{artifact_id}", response_model=IdentificationRegistration, summary="查询辨识制品及来源报告")
def get_identification(artifact_id: str, request: Request):
    return _registered(request, artifact_id, download=False)


@router.get("/{artifact_id}/model", response_class=Response, summary="下载已校验的离散辨识模型包")
def download_identification(artifact_id: str, request: Request):
    return Response(_registered(request, artifact_id, download=True), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="identification.zip"'})


def _registered(request, identifier, *, download):
    try:
        store = _store(request)
        return store.download(identifier) if download else store.get(identifier)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "POD_IDENTIFICATION_NOT_FOUND", "辨识登记或制品不存在。") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ApiHTTPException(422, "POD_IDENTIFICATION_REGISTRATION_INVALID", "辨识登记或制品校验失败。") from exc
