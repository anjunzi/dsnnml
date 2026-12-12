"""Pinned Parquet transition HTTP contract and immutable report delivery."""
import sqlite3
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.benchmark_api import BenchmarkReportRef
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.coverage_api import CoverageSourceEvidence
from dsnnml.service.coverage_parquet_api import ParquetCoverageArtifact
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.service.transition_schemas import TransitionResponse, TransitionSource, TransitionWindow


class TransitionDatasetRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    high: TransitionSource = Field(..., description="过渡前模型，固定成功Run及ONNX摘要。")
    low: TransitionSource = Field(..., description="过渡后模型，变量顺序与单位须与前侧一致。")
    artifact: ParquetCoverageArtifact = Field(..., description="已授权物化的固定摘要本地Parquet，最多8MiB。")
    input_columns: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按模型输入顺序选择物理列，不排序、不换算或填补。")
    time_column: str = Field(..., min_length=1, max_length=128, description="独立时间列，以float64读取，所选行须有限且非递减。")
    row_start: StrictInt = Field(..., ge=0, description="包含的物理起始行，下标从0开始。")
    row_stop: StrictInt = Field(..., gt=0, description="不包含的结束行；最多选择2048行。")
    window: TransitionWindow = Field(..., description="同时间列单位的平滑窗口，不认证物理稳定。")


class TransitionDatasetResponse(BaseModel):
    contract: Literal["service-parquet-transition-v1"] = Field(..., description="数据集绑定平滑评估合同。")
    evaluation: TransitionResponse = Field(..., description="保留摘要的双Run推理证据；其内层数据绑定标记仍为false。")
    dataset: CoverageSourceEvidence = Field(..., description="固定文件字节、版本和物理行列选择证据。")
    input_columns: _typing.List[str] = Field(..., description="实际模型输入列顺序。")
    time_column: str = Field(..., description="实际时间列。")
    selection_dtype: Literal["float64"] = Field(..., description="文件数值读取精度；模型输入另校验float32范围。")
    input_request_sha256: str = Field(..., description="完整数据集请求规范JSON摘要。")
    dataset_binding_verified: bool = Field(..., description="成功为true，仅认证取值来自固定文件。")
    dataset_contract_verified: bool = Field(..., description="固定false，不认证完整训练数据合同。")
    physical_semantics_verified: bool = Field(..., description="固定false，不认证单位、采样语义或物理稳定。")
    training_performed: bool = Field(..., description="固定false，不训练模型。")
    session_mutated: bool = Field(..., description="固定false，不推进在线会话。")
    persisted: bool = Field(..., description="报告快照为false，保存以独立回执确认。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="新增训练Run数量，固定整数0。")
    report_sha256: str = Field(..., description="除本字段外完整报告规范摘要。")


router = APIRouter(prefix="/transitions/datasets", tags=["双模型平滑评估"],
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 422, 503, 504)})


@router.post("/evaluate", response_model=TransitionDatasetResponse, summary="以固定Parquet评估双模型平滑输出")
def evaluate(body: TransitionDatasetRequest, request: Request):
    from dsnnml.service.transition_data import evaluate_transition_parquet

    try:
        return evaluate_transition_parquet(request.app.state.manager, **body.model_dump())
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, "TRANSITION_SOURCE_INVALID", "模型或文件来源核验失败。") from exc
    except TimeoutError as exc:
        raise ApiHTTPException(504, "TRANSITION_TIMEOUT", "隔离计算超时，子进程已回收。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "TRANSITION_INVALID", "模型、文件或数据选择合同校验失败。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "TRANSITION_BUSY", "受控CPU槽忙，请稍后重试。", retryable=True) from exc


def _store(request):
    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "transition_dataset_reports", contract="service-parquet-transition-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/reports", status_code=201, response_model=BenchmarkReportRef, summary="执行并保存数据集绑定平滑报告")
def save_report(body: TransitionDatasetRequest, request: Request):
    report = evaluate(body, request)
    try:
        identity = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "TRANSITION_REPORT_WRITE_FAILED", "报告保存失败，未确认持久化。") from exc
    return dict(report_id=identity, persisted=True, created_jobs=0,
                download_url="/transitions/datasets/reports/" + identity)


@router.get("/reports/{report_id}", response_model=TransitionDatasetResponse, summary="校验下载数据集绑定平滑报告")
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        TransitionDatasetResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "TRANSITION_REPORT_NOT_FOUND", "报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "TRANSITION_REPORT_INVALID", "报告完整性校验失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="transition-dataset-' + report_id + '.json"'})
