"""Bounded preflight observations, separate from opt-in TPE order admission."""

from typing import Any, Dict

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.service.tpe_multi_submission_schema import CNNMultiTPEParameters
from dsnnml.service.tpe_preflight import TPEPreflightError, configuration_preflight, data_preflight
from dsnnml.service.tpe_schemas import (
    CNNTPEParameters,
    TPEConfigurationPreview,
    TPEDataPreview,
    TPEMultiCapabilities,
    TPEPreflightCapabilities,
    TPESeededCapabilities,
)
from dsnnml.service.tpe_seed_submission_schema import CNNSeededTPEParameters


class TPEConfigurationPreviewRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    order: Dict[str, Any] = Field(..., description="完整内部TPE订单配置快照，包含order_id、recipe_snapshot、data_bindings等；不登记生产单、不接受执行许可或任务状态字段",
                                json_schema_extra={"description_zh": "完整TPE订单配置快照；仅供配置预检，不创建订单或Run"})


router = APIRouter(prefix="/cnn/tpe/preflight", tags=["CNN TPE预检"])
capabilities_router = APIRouter(tags=["CNN TPE预检"])


@capabilities_router.get("/capabilities/cnn-tpe", response_model=TPEPreflightCapabilities,
                         summary="查询TPE预检接入合同与本机目录配置状态，不检查数据或训练依赖")
def capabilities(request: Request):
    return {"contract": "cnn-tpe-preflight-capabilities-v1",
            "configuration_endpoint": "/cnn/tpe/preflight/configuration",
            "data_endpoint": "/cnn/tpe/preflight/data",
            "data_directories_configured": bool(request.app.state.tpe_data_roots),
            "runtime_checked": False, "training_submission_supported": True,
            "training_submission_enabled": request.app.state.tpe_submission_enabled,
            "submission_endpoint": "/cnn/tpe/orders", "failure_retry_supported": True,
            "failure_retry_enabled": request.app.state.tpe_submission_enabled,
            "retry_endpoint_template": "/cnn/tpe/jobs/{job_id}/retry",
            "http_cancellation_supported": False, "client_disconnect_cancels": False,
            "max_timeout_seconds": 45, "default_timeout_seconds": 30,
            "parameter_schema": CNNTPEParameters.model_json_schema()}


@capabilities_router.get("/capabilities/cnn-tpe-seeded", response_model=TPESeededCapabilities,
                         summary="只读查询多种子根订单支持与本机启用状态，不检查运行环境")
def seeded_capabilities(request: Request):
    return {"contract": "cnn-seeded-tpe-capabilities-v1",
            "training_submission_supported": True,
            "training_submission_enabled": request.app.state.tpe_seeded_submission_enabled,
            "data_directories_configured": bool(request.app.state.tpe_data_roots),
            "runtime_checked": False, "submission_endpoint": "/cnn/tpe/seeded/orders",
            "failure_retry_supported": True,
            "failure_retry_enabled": request.app.state.tpe_seeded_retry_enabled,
            "retry_endpoint_template": "/cnn/tpe/seeded/jobs/{job_id}/retry",
            "retry_scope": "closed_training_preparation_or_delivery_failure_lineage",
            "automatic_restart_supported": False,
            "standalone_preflight_supported": False,
            "parameter_schema": CNNSeededTPEParameters.model_json_schema()}


@capabilities_router.get("/capabilities/cnn-tpe-multi", response_model=TPEMultiCapabilities,
                         summary="只读查询双目标CNN TPE独立提交/恢复开关与合同，不检查依赖或数据")
def multi_capabilities(request: Request):
    return {"contract": "cnn-multi-tpe-capabilities-v1",
            "training_submission_supported": True,
            "training_submission_enabled": request.app.state.tpe_multi_submission_enabled,
            "failure_retry_supported": True,
            "failure_retry_enabled": request.app.state.tpe_multi_retry_enabled,
            "data_directories_configured": bool(request.app.state.tpe_data_roots),
            "runtime_checked": False, "submission_endpoint": "/cnn/tpe/multi/orders",
            "retry_endpoint_template": "/cnn/tpe/multi/jobs/{job_id}/retry",
            "retry_scope": "closed_training_preparation_or_delivery_failure_lineage",
            "automatic_restart_supported": False, "standalone_preflight_supported": False,
            "parameter_schema": CNNMultiTPEParameters.model_json_schema()}


class TPEDataPreviewRequest(TPEConfigurationPreviewRequest):
    timeout_seconds: int = Field(30, strict=True, ge=1, le=45,
        description="数据预检超时秒数1～45，默认30；客户端断开不等于已取消，服务端仍按有界超时监督。不是训练预算。")


@router.post("/data", response_model=TPEDataPreview,
             summary="在维护者允许目录内隔离检查数据，不登记任务（默认禁用）",
             responses={code: {"model": ApiErrorResponse} for code in (403, 409, 422, 500, 503, 504)})
def inspect_data(body: TPEDataPreviewRequest, request: Request):
    roots = request.app.state.tpe_data_roots
    if not roots:
        raise ApiHTTPException(503, "TPE_DATA_PREVIEW_DISABLED", "服务维护者尚未配置数据预检允许目录。")
    try:
        return data_preflight(request.app.state.manager, body.order, timeout_seconds=body.timeout_seconds,
                              allowed_roots=roots)
    except TPEPreflightError as exc:
        raise ApiHTTPException(exc.status_code, exc.code, str(exc)) from exc


@router.post("/configuration", response_model=TPEConfigurationPreview,
             summary="只读检查TPE配置与运行环境，不读取数据或登记任务",
             responses={code: {"model": ApiErrorResponse} for code in (422, 500, 503)})
def inspect_configuration(body: TPEConfigurationPreviewRequest, request: Request):
    try:
        return configuration_preflight(request.app.state.manager, body.order)
    except TPEPreflightError as exc:
        raise ApiHTTPException(exc.status_code, exc.code, str(exc)) from exc
