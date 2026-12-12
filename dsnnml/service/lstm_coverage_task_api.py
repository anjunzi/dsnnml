"""Public LSTM coverage task lifecycle; reports use the existing download route."""
import sqlite3
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.lstm_coverage_api import LSTMRunCoverageRequest
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.service.sensitivity_task_repository import SensitivityTaskConflict


class LSTMCoverageTaskSubmit(LSTMRunCoverageRequest):
    idempotency_key: str = Field(..., min_length=1, max_length=128, description="同请求同键返回原分析任务；重做失败任务须换键。")


class LSTMCoverageTaskResponse(BaseModel):
    task_id: str = Field(..., description="覆盖分析任务标识，不是训练Run。")
    status: Literal["pending", "running", "canceling", "canceled", "succeeded", "failed"] = Field(..., description="分析状态；重开不自动重跑遗留任务。")
    report_id: _typing.Union[str, None] = Field(None, description="仅成功任务关联的不可变覆盖报告摘要。")
    error_code: _typing.Union[str, None] = Field(None, description="失败代码，不包含本地路径或原始异常。")
    idempotent_replay: bool = Field(False, description="本次提交是否返回已存在任务；查询和取消为false。")
    download_url: _typing.Union[str, None] = Field(None, description="成功报告下载地址。")


def _tasks(request):
    from dsnnml.service.lstm_coverage_task_manager import LSTMCoverageTaskManager

    state = request.app.state
    with state.coverage_lstm_lock:
        if state.coverage_lstm_closed:
            raise ApiHTTPException(503, "ANALYSIS_SERVICE_STOPPING", "分析服务正在关闭。")
        if state.coverage_lstm_tasks is None:
            try:
                manager = state.manager
                state.coverage_lstm_tasks = LSTMCoverageTaskManager(manager, manager.jobs_dir / "coverage_lstm_tasks")
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                raise ApiHTTPException(503, "ANALYSIS_DISPATCHER_UNAVAILABLE", "分析目录被占用或状态不可读。") from exc
        return state.coverage_lstm_tasks


def _response(record, replay=False):
    if record is None:
        raise ApiHTTPException(404, "ANALYSIS_TASK_NOT_FOUND", "覆盖分析任务不存在。")
    report = record["report_id"]
    return LSTMCoverageTaskResponse(task_id=record["task_id"], status=record["status"],
        report_id=report, error_code=record["error_code"], idempotent_replay=replay,
        download_url="/coverage/lstm-runs/reports/" + report if report else None)


router = APIRouter(prefix="/coverage/lstm-runs", tags=["样本覆盖性分析"],
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 422, 503)})


@router.post("/{job_id}/tasks", status_code=202, response_model=LSTMCoverageTaskResponse, summary="提交异步LSTM窗口覆盖分析")
def submit_task(job_id: str, body: LSTMCoverageTaskSubmit, request: Request):
    try:
        record, replay = _tasks(request).submit(job_id, body.model_dump(exclude={"idempotency_key"}), body.idempotency_key)
        return _response(record, replay)
    except SensitivityTaskConflict as exc:
        raise ApiHTTPException(409, "ANALYSIS_IDEMPOTENCY_CONFLICT", "幂等键已绑定其它请求。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "COVERAGE_LSTM_SOURCE_INVALID", "覆盖来源或任务状态核验失败。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "ANALYSIS_QUEUE_UNAVAILABLE", "分析队列已满或正在关闭。", retryable=True) from exc


@router.get("/tasks/{task_id}", response_model=LSTMCoverageTaskResponse, summary="查询LSTM覆盖分析任务")
def get_task(task_id: str, request: Request):
    return _response(_tasks(request).get(task_id))


@router.post("/tasks/{task_id}/cancel", response_model=LSTMCoverageTaskResponse, summary="取消排队或运行中的LSTM覆盖分析")
def cancel_task(task_id: str, request: Request):
    try:
        return _response(_tasks(request).cancel(task_id))
    except KeyError as exc:
        raise ApiHTTPException(404, "ANALYSIS_TASK_NOT_FOUND", "覆盖分析任务不存在。") from exc
    except SensitivityTaskConflict as exc:
        raise ApiHTTPException(409, "ANALYSIS_TASK_TERMINAL", "已成功或失败任务不能取消。") from exc
