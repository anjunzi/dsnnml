"""Successful LSTM window-row coverage and immutable report delivery."""
import sqlite3
import subprocess
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.coverage_api import CoverageParameters, CoverageReportRef, CoverageResponse
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class LSTMRunCoverageRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    dataset_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="期望Run绑定Parquet的完整SHA256，不含前缀，不接受路径。")
    split: Literal["train", "validation", "test"] = Field(..., description="显式选择训练、验证或测试段，切分与造窗参数从权威订单读取。")
    columns: _typing.List[StrictInt] = Field(..., min_length=1, max_length=16, description="按模型input_variables顺序的唯一非负列下标，不是文件物理列号。")
    parameters: CoverageParameters = Field(..., description="所选列的范围、展示名称、声明单位和分箱参数。")


class WindowRowSelection(BaseModel):
    source_row_count: int = Field(..., description="完整原始轨迹行数。")
    split: str = Field(..., description="所选数据段。")
    segment_start: int = Field(..., description="所选段起点，包含。")
    segment_stop: int = Field(..., description="所选段终点，不含。")
    seq_len: int = Field(..., description="实际训练配置的窗口长度。")
    stride: int = Field(..., description="实际训练配置的段内窗口步长。")
    ratios: _typing.List[float] = Field(..., description="训练、验证、测试比例；前两段向下取整，测试取剩余。")
    window_count: int = Field(..., description="所选段实际可构造的窗口数。")
    window_step_count: int = Field(..., description="窗口数乘长度，含重叠重复位置，不是覆盖统计行数。")
    selected_row_count: int = Field(..., description="至少进入一个窗口的不同原始行数。")
    omitted_segment_rows: int = Field(..., description="所选段因步长间隙或尾部不足而未进入窗口的行数。")
    row_intervals: _typing.List[_typing.List[int]] = Field(..., description="合并后实际选中行区间，左闭右开。")
    row_indices: _typing.List[int] = Field(..., description="不同物理行的原始下标，按顺序，不重复计重叠窗口。")
    sample_unit: str = Field(..., description="统计单位固定为unique_physical_row_in_windows，不是高维窗口特征。")


class WindowCoverageResult(BaseModel):
    contract: str = Field(..., description="内部窗口行覆盖合同。")
    selection: WindowRowSelection = Field(..., description="实际窗口行选择证据。")
    coverage: CoverageResponse = Field(..., description="进入窗口的不同原始行的覆盖指标。")
    run_binding_verified: bool = Field(..., description="内部计算层不认证Run，固定false；外层另附权威证据。")
    training_performed: bool = Field(..., description="分析过程未执行训练，固定false。")


class WindowFingerprint(BaseModel):
    kind: str = Field(..., description="指纹种类lstm-window-tensors-v1。")
    sha256: str = Field(..., description="三段窗口输入和目标的float32张量摘要。")


class LSTMNumericalReport(BaseModel):
    contract: str = Field(..., description="隔离数值核验合同。")
    snapshot_sha256: str = Field(..., description="核验的原生快照字节摘要。")
    dataset_sha256: str = Field(..., description="核验的原Parquet字节摘要。")
    window_fingerprint: WindowFingerprint = Field(..., description="与快照一致的三段实际窗口张量身份。")
    configuration_sha256: str = Field(..., description="实际模型配置规范JSON摘要。")
    preprocessing_sha256: str = Field(..., description="切分/造窗/映射/物理配置的规范摘要。")
    split_window_counts: _typing.List[int] = Field(..., description="按训练、验证、测试顺序的窗口数。")
    columns: _typing.List[int] = Field(..., description="模型输入变量中的实际列下标。")
    input_variables: _typing.List[str] = Field(..., description="实际所选模型输入变量名称。")
    result: WindowCoverageResult = Field(..., description="窗口行覆盖结果。")
    run_authority_verified: bool = Field(..., description="隔离数值层不认证服务权威，固定false；外层完成认证。")
    request_sha256: str = Field(..., description="隔离计算请求的规范摘要。")
    report_sha256: str = Field(..., description="隔离计算报告摘要，不含本字段。")


class LSTMRunBinding(BaseModel):
    job_id: str = Field(..., description="成功CPU LSTM Run标识。")
    order_id: str = Field(..., description="权威订单标识。")
    order_sha256: str = Field(..., description="权威订单规范摘要。")
    run_sha256: str = Field(..., description="权威Run记录规范摘要。")
    stage_sha256: str = Field(..., description="完成阶段记录规范摘要。")
    execution_fingerprint: str = Field(..., description="根据权威执行配置重算且与完成阶段一致的指纹。")
    snapshot_sha256: str = Field(..., description="原生快照实际字节摘要。")
    model_sha256: str = Field(..., description="完成阶段ONNX实际字节摘要。")
    dataset_sha256: str = Field(..., description="原数据文件实际字节摘要。")


class LSTMRunCoverageResponse(BaseModel):
    contract: Literal["service-lstm-run-coverage-v1"] = Field(..., description="服务LSTM Run窗口行覆盖报告合同。")
    run_binding: LSTMRunBinding = Field(..., description="订单、Run、完成阶段和源制品的一致性证据。")
    numerical: LSTMNumericalReport = Field(..., description="隔离核验的原始报告，摘要保留不改写。")
    window_dataset_binding_verified: bool = Field(..., description="已核对实际窗口张量指纹与来源Run快照一致；成功响应为true。")
    optimizer_visits_verified: bool = Field(..., description="不认证每个优化步实际访问次数或顺序，固定false。")
    persisted: bool = Field(..., description="原评估快照为false，保存成功由单独回执确认。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不新增训练Run，固定整数0。")
    report_sha256: str = Field(..., description="除本字段外整份服务报告规范JSON摘要。")


router = APIRouter(prefix="/coverage/lstm-runs", tags=["样本覆盖性分析"])


@router.post("/{job_id}/evaluate", response_model=LSTMRunCoverageResponse, summary="核验成功LSTM Run并分析窗口行覆盖",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422, 503, 504)})
def evaluate(job_id: str, body: LSTMRunCoverageRequest, request: Request):
    from dsnnml.service.lstm_coverage_source import evaluate_lstm_run_coverage

    manager = request.app.state.manager
    try:
        return evaluate_lstm_run_coverage(manager._orders, manager.jobs_dir, job_id, **body.model_dump(),
                                          read_guard=manager.validate_storage_read)
    except subprocess.TimeoutExpired as exc:
        raise ApiHTTPException(504, "COVERAGE_LSTM_TIMEOUT", "LSTM数值核验超时，子进程已回收。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "COVERAGE_LSTM_BUSY", "受控CPU槽忙，请稍后重试。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "COVERAGE_LSTM_SOURCE_INVALID", "LSTM权威来源、数值快照或覆盖选择核验未通过。") from exc


def _store(request):
    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "coverage_lstm_reports", contract="service-lstm-run-coverage-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/{job_id}/reports", status_code=201, response_model=CoverageReportRef, summary="核验并保存LSTM Run覆盖报告",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422, 503, 504)})
def save_report(job_id: str, body: LSTMRunCoverageRequest, request: Request):
    report = evaluate(job_id, body, request)
    try:
        report_id = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_WRITE_FAILED", "LSTM覆盖报告保存失败，未确认持久化。") from exc
    return {"report_id": report_id, "persisted": True, "created_jobs": 0, "download_url": "/coverage/lstm-runs/reports/" + report_id}


@router.get("/reports/{report_id}", response_model=LSTMRunCoverageResponse, summary="校验下载已保存LSTM Run覆盖报告",
            responses={code: {"model": ApiErrorResponse} for code in (404, 409)})
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        LSTMRunCoverageResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "COVERAGE_REPORT_NOT_FOUND", "LSTM覆盖报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_INVALID", "LSTM覆盖报告完整性检查失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="coverage-lstm-' + report_id + '.json"'})
