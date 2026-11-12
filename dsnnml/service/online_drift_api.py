"""Read-only input drift API; no model execution or training admission."""

from typing import Any, Dict

from fastapi import APIRouter, Request

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.online_drift_schemas import DriftRequest as DriftRequest
from dsnnml.service.online_drift_schemas import ParentCNNDriftRequest as ParentCNNDriftRequest
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError, drift_isolated
from dsnnml.service.schemas import ApiErrorResponse

router = APIRouter(prefix="/online-drift", tags=["输入漂移只读评估"],
    responses={422: {"model": ApiErrorResponse}, 503: {"model": ApiErrorResponse}, 504: {"model": ApiErrorResponse}})


@router.get("/contracts", response_model=Dict[str, Any], summary="查询输入漂移文件与策略合同",
    description="与实际读取器共享数组及预算；不代表生产训练数据合同或模型输入认证。")
def contracts():
    from dsnnml.service.online_drift_contracts import drift_contract_catalog

    return drift_contract_catalog()


@router.post("/parents/{job_id}/evaluate", response_model=Dict[str, Any],
    summary="绑定服务CNN父订单并核对漂移输入网格",
    description="参数和参考训练数据由服务父订单选择，不能由请求替换。只读隔离核对固定网格点，不推理/训练/发布；不认证单位或真实采样来源。",
    responses={404: {"model": ApiErrorResponse}, 409: {"model": ApiErrorResponse}})
def evaluate_parent(job_id: str, body: ParentCNNDriftRequest, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.online_parent_drift import assess_parent_drift

    try:
        return {"report": assess_parent_drift(request.app.state.manager, job_id, body.model_dump())}
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
    except ProjectionEvaluationError as exc:
        status = {"ONLINE_CNN_DRIFT_BUSY": 503, "ONLINE_CNN_DRIFT_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, "父CNN漂移来源或隔离评估未通过。", retryable=status == 503) from exc


@router.post("/evaluate", response_model=Dict[str, Any], summary="比较固定参考与当前输入窗口的分布",
    description="只读CPU隔离，与POD/在线观测共享每应用进程单槽，子进程30秒，请求/报告各2MiB。零Run、不推理/训练/发布；不认证模型绑定、真实来源、显著性或模型精度。外部接入方负责本地来源访问授权。")
def evaluate(body: DriftRequest):
    try:
        return {"report": drift_isolated(body.model_dump())}
    except ProjectionEvaluationError as exc:
        status = {"ONLINE_DRIFT_BUSY": 503, "ONLINE_DRIFT_TIMEOUT": 504}.get(exc.code, 422)
        description = {503: "受控CPU评估槽忙，请稍后重试。", 504: "漂移只读计算超过30秒子进程限制。",
                       422: "漂移来源、窗口声明、数值或报告未通过校验。"}[status]
        raise ApiHTTPException(status, exc.code, description, retryable=status == 503) from exc
