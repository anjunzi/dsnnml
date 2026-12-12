"""Read-only transition evaluation and immutable report delivery."""

import sqlite3

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.benchmark_api import BenchmarkReportRef
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.service.transition_schemas import TransitionRequest, TransitionResponse

router = APIRouter(prefix="/transitions", tags=["双模型平滑评估"],
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 422, 503, 504)})


@router.post("/evaluate", response_model=TransitionResponse, summary="评估两个成功Run的平滑输出，不切换会话")
def evaluate(body: TransitionRequest, request: Request):
    from dsnnml.service.transition_source import evaluate_transition_sources

    try:
        return evaluate_transition_sources(request.app.state.manager, **body.model_dump())
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, "TRANSITION_SOURCE_INVALID", "模型来源核验失败。") from exc
    except TimeoutError as exc:
        raise ApiHTTPException(504, "TRANSITION_TIMEOUT", "隔离计算超时，子进程已回收。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "TRANSITION_INVALID", "模型来源、数据或输出合同校验失败。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "TRANSITION_BUSY", "受控CPU槽忙，请稍后重试。", retryable=True) from exc


def _store(request):
    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "transition_reports", contract="service-transition-evaluation-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/reports", status_code=201, response_model=BenchmarkReportRef, summary="执行并保存平滑评估报告")
def save_report(body: TransitionRequest, request: Request):
    report = evaluate(body, request)
    try:
        identity = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "TRANSITION_REPORT_WRITE_FAILED", "报告保存失败，未确认持久化。") from exc
    return dict(report_id=identity, persisted=True, created_jobs=0, download_url="/transitions/reports/" + identity)


@router.get("/reports/{report_id}", response_model=TransitionResponse, summary="校验并下载平滑评估报告")
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        TransitionResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "TRANSITION_REPORT_NOT_FOUND", "报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "TRANSITION_REPORT_INVALID", "报告完整性校验失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="transition-' + report_id + '.json"'})
