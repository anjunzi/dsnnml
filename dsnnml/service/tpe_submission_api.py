"""Opt-in TPE submission and recovery using the existing owned lifecycle."""

from fastapi import APIRouter, Request

from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.schemas import ApiErrorResponse, JobRetryRef, ProductionOrderRef
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_data_preview import TPEPreviewBusy, TPEPreviewTimeout
from dsnnml.service.tpe_manager import TPERuntimeUnavailable
from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit
from dsnnml.service.tpe_public_admission import (
    TPERetryNotAvailable,
    TPERetrySourceMissing,
    TPESubmissionDisabled,
    retry_configured,
    retry_multi_configured,
    retry_seeded_configured,
    submit_configured,
    submit_multi_configured,
    submit_seeded_configured,
)
from dsnnml.service.tpe_seed_submission_schema import SeededTPEOrderSubmit
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit, TPERetryRequest

router = APIRouter(prefix="/cnn/tpe", tags=["CNN TPE受控训练"])


@router.post("/multi/orders", status_code=202, response_model=ProductionOrderRef,
             summary="独立维护者开关启用后的CPU双目标CNN TPE根订单；默认关闭，固定目标与交付优先级",
             responses={code: {"model": ApiErrorResponse} for code in (403, 409, 422, 500, 503, 504)})
def submit_multi_order(body: MultiTPEOrderSubmit, request: Request):
    info, replayed = _admit(lambda: submit_multi_configured(request.app.state.manager, body,
        enabled=request.app.state.tpe_multi_submission_enabled, data_roots=request.app.state.tpe_data_roots))
    return ProductionOrderRef(order_id=info["order_id"], job_id=info["job_id"], status=info["status"],
                              idempotent_replay=replayed)


@router.post("/multi/jobs/{job_id}/retry", status_code=202, response_model=JobRetryRef,
             summary="独立开关启用后的多目标TPE多代失败恢复；冻结配置与累计预算，仅交付不重训，重放不派发",
             responses={code: {"model": ApiErrorResponse} for code in (403, 404, 409, 422, 500, 503, 504)})
def retry_multi_order(job_id: str, body: TPERetryRequest, request: Request):
    info, replayed = _admit(lambda: retry_multi_configured(request.app.state.manager, job_id, body,
        enabled=request.app.state.tpe_multi_retry_enabled, data_roots=request.app.state.tpe_data_roots))
    return JobRetryRef(job_id=info["job_id"], status=info["status"], source_job_id=info["source_job_id"],
                       root_job_id=info["root_job_id"], attempt=info["attempt"], idempotent_replay=replayed)


@router.post("/seeded/jobs/{job_id}/retry", status_code=202, response_model=JobRetryRef,
             summary="独立开关启用后的多种子多代失败恢复；支持已证明的训练续接与仅交付，冻结配置且幂等重放不重新派发",
             responses={code: {"model": ApiErrorResponse} for code in (403, 404, 409, 422, 500, 503, 504)})
def retry_seeded_order(job_id: str, body: TPERetryRequest, request: Request):
    info, replayed = _admit(lambda: retry_seeded_configured(request.app.state.manager, job_id, body,
        enabled=request.app.state.tpe_seeded_retry_enabled, data_roots=request.app.state.tpe_data_roots))
    return JobRetryRef(job_id=info["job_id"], status=info["status"], source_job_id=info["source_job_id"],
                       root_job_id=info["root_job_id"], attempt=info["attempt"], idempotent_replay=replayed)


@router.post("/seeded/orders", status_code=202, response_model=ProductionOrderRef,
             summary="独立维护者开关启用后的CPU多种子CNN TPE根订单；默认关闭，恢复使用独立开关和接口",
             responses={code: {"model": ApiErrorResponse} for code in (403, 409, 422, 500, 503, 504)})
def submit_seeded_order(body: SeededTPEOrderSubmit, request: Request):
    info, replayed = _admit(lambda: submit_seeded_configured(request.app.state.manager, body,
        enabled=request.app.state.tpe_seeded_submission_enabled, data_roots=request.app.state.tpe_data_roots))
    return ProductionOrderRef(order_id=info["order_id"], job_id=info["job_id"], status=info["status"],
                              idempotent_replay=replayed)


@router.post("/orders", status_code=202, response_model=ProductionOrderRef,
             summary="维护者显式启用后提交CPU/ONNX独立CNN TPE订单，默认关闭",
             responses={code: {"model": ApiErrorResponse} for code in (403, 409, 422, 500, 503, 504)})
def submit_order(body: TPEOrderSubmit, request: Request):
    info, replayed = _admit(lambda: submit_configured(request.app.state.manager, body,
        enabled=request.app.state.tpe_submission_enabled, data_roots=request.app.state.tpe_data_roots))
    return ProductionOrderRef(order_id=info["order_id"], job_id=info["job_id"], status=info["status"],
                              idempotent_replay=replayed)


@router.post("/jobs/{job_id}/retry", status_code=202, response_model=JobRetryRef,
             summary="维护者启用后的TPE失败恢复；冻结参数不变，登记独立恢复子Run",
             responses={code: {"model": ApiErrorResponse} for code in (403, 404, 409, 422, 500, 503, 504)})
def retry_order(job_id: str, body: TPERetryRequest, request: Request):
    info, replayed = _admit(lambda: retry_configured(request.app.state.manager, job_id, body,
        enabled=request.app.state.tpe_submission_enabled, data_roots=request.app.state.tpe_data_roots))
    return JobRetryRef(job_id=info["job_id"], status=info["status"], source_job_id=info["source_job_id"],
                       root_job_id=info["root_job_id"], attempt=info["attempt"], idempotent_replay=replayed)


def _admit(operation):
    try:
        return operation()
    except TPERetrySourceMissing as exc:
        raise ApiHTTPException(404, "JOB_NOT_FOUND", "来源任务不存在。") from exc
    except TPERetryNotAvailable as exc:
        raise ApiHTTPException(409, "TPE_RETRY_NOT_AVAILABLE", "来源必须是已失败的TPE任务。") from exc
    except TPESubmissionDisabled as exc:
        raise ApiHTTPException(503, "TPE_SUBMISSION_DISABLED", "维护者尚未启用TPE训练提交。") from exc
    except TPEDataAccessDenied as exc:
        raise ApiHTTPException(403, "TPE_DATA_ACCESS_DENIED", "训练数据来源不符合维护者目录授权要求。") from exc
    except TPERuntimeUnavailable as exc:
        raise ApiHTTPException(503, "TPE_RUNTIME_UNAVAILABLE", "当前服务运行环境不满足TPE执行要求。") from exc
    except TPEPreviewBusy as exc:
        raise ApiHTTPException(409, "TPE_DATA_PREVIEW_BUSY", "数据预检槽位繁忙，请稍后沿用相同请求重试。") from exc
    except TPEPreviewTimeout as exc:
        raise ApiHTTPException(504, "TPE_DATA_PREVIEW_TIMEOUT", "数据预检超时且本次预检进程已停止，未登记新Run。") from exc
    except PreviewOwnershipUnknown as exc:
        raise ApiHTTPException(503, "TPE_PREVIEW_OWNERSHIP_UNKNOWN", "预检停止状态不明，需维护者协调，勿自动重试。") from exc
    except TimeoutError as exc:
        raise ApiHTTPException(504, "TPE_ADMISSION_TIMEOUT", "受理观察超时；请查询任务并保留原幂等键，不要换键重复提交。") from exc
    except OrderConflictError as exc:
        raise ApiHTTPException(409, "ORDER_CONFLICT", "订单身份或幂等请求与已有记录冲突。") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise ApiHTTPException(422, "TPE_SUBMISSION_INVALID", "TPE订单配置或数据校验失败。") from exc
    except Exception as exc:
        raise ApiHTTPException(500, "TPE_SUBMISSION_FAILED", "TPE受理未正常完成，可能已登记任务。",
            suggestion="保留原订单ID、幂等键及完整请求，查询或原样重放；不要换键重复提交。") from exc
