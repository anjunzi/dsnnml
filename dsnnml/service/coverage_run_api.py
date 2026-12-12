"""Successful SAC Run coverage, distinct from caller-declared file coverage."""
import sqlite3
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.coverage_api import (
    CoverageParameters,
    CoverageReportRef,
    CoverageSourceResponse,
)
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class SACRunCoverageRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    environment_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="期望成功Run所绑定环境文件摘要；不含sha256:前缀，不接受外部路径。")
    member: Literal["train_initial_states", "validation_initial_states", "test_initial_states"] = Field(..., description="显式选择初始状态成员，不默认使用训练集。")
    columns: _typing.List[StrictInt] = Field(..., min_length=1, max_length=16, description="按顺序选择唯一非负状态列下标。")
    row_start: int = Field(..., ge=0, description="成员行区间起点，包含。")
    row_stop: int = Field(..., gt=0, description="成员行区间终点，不含；不得超过原切分实际行数。")
    parameters: CoverageParameters = Field(..., description="所选列对应的范围、名称、单位和分箱参数。")


class SACRunCoverageBinding(BaseModel):
    job_id: str = Field(..., description="经过权威及数值核对的成功CPU SAC Run。")
    order_id: str = Field(..., description="服务权威订单标识。")
    execution_fingerprint: str = Field(..., description="完成阶段的执行配置指纹。")
    environment_sha256: str = Field(..., description="与数值快照一致的来源环境完整文件摘要。")
    model_sha256: str = Field(..., description="完成阶段交付模型摘要。")
    control_semantics_sha256: str = Field(..., description="Run控制语义声明摘要，不认证真实物理含义。")
    order_sha256: str = Field(..., description="本次权威订单规范JSON摘要。")


class SACRunCoverageResponse(BaseModel):
    contract: Literal["service-sac-run-coverage-v1"] = Field(..., description="Run绑定覆盖报告合同。")
    source_report: CoverageSourceResponse = Field(..., description="文件来源和所选初始状态子集的原始覆盖报告。")
    run_binding: SACRunCoverageBinding = Field(..., description="权威订单、完成阶段及数值快照核对证据。")
    training_pool_binding_verified: bool = Field(..., description="仅选择train_initial_states且核对成功时为true；不证明每行均被episode抽中。")
    visited_states_verified: Literal[False] = Field(False, description="未分析实际策略访问状态轨迹。")
    persisted: Literal[False] = Field(False, description="当前入口同步返回，不保存Run绑定报告。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不创建新Run，固定整数0。")
    limitations_zh: _typing.List[str] = Field(..., description="绑定证据与覆盖对象的限制说明。")
    report_sha256: str = Field(..., description="除本字段外完整Run绑定报告的规范JSON摘要。")


router = APIRouter(prefix="/coverage/sac-runs", tags=["样本覆盖性分析"])


@router.post("/{job_id}/evaluate", response_model=SACRunCoverageResponse,
             summary="只读分析成功SAC Run绑定的初始状态池",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422)})
def evaluate(job_id: str, body: SACRunCoverageRequest, request: Request):
    from dsnnml.service.coverage_sac_run import evaluate_sac_run_coverage

    manager = request.app.state.manager
    try:
        return evaluate_sac_run_coverage(manager._orders, manager.jobs_dir, job_id, **body.model_dump(),
                                        read_guard=manager.validate_storage_read)
    except CandidateParentError as exc:
        raise ApiHTTPException(409, "COVERAGE_RUN_SOURCE_INVALID", "SAC来源Run的权威/数值核对未通过或预检槽忙。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "COVERAGE_RUN_SOURCE_INVALID", "Run绑定、数据摘要或覆盖选择校验失败。") from exc


def _store(request):
    from dsnnml.service.analysis_report_store import AnalysisReportStore

    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "coverage_run_reports", contract="service-sac-run-coverage-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/{job_id}/reports", status_code=201, response_model=CoverageReportRef,
             summary="核验并保存SAC Run绑定覆盖报告",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422)})
def save_report(job_id: str, body: SACRunCoverageRequest, request: Request):
    report = evaluate(job_id, body, request)
    try:
        report_id = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_WRITE_FAILED", "Run绑定覆盖报告保存失败，未确认持久化。") from exc
    return {"report_id": report_id, "persisted": True, "created_jobs": 0,
            "download_url": "/coverage/sac-runs/reports/" + report_id}


@router.get("/reports/{report_id}", response_model=SACRunCoverageResponse,
            summary="校验并下载已保存的SAC Run绑定覆盖报告",
            responses={code: {"model": ApiErrorResponse} for code in (404, 409)})
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        SACRunCoverageResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "COVERAGE_REPORT_NOT_FOUND", "Run绑定覆盖报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_INVALID", "Run绑定覆盖报告身份或完整性校验失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="coverage-run-' + report_id + '.json"'})
