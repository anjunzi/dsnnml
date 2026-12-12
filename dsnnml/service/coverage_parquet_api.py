"""Explicit physical columns and rows for bounded Parquet coverage."""
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from dsnnml.service.coverage_api import (
    CoverageArtifact,
    CoverageParameters,
    CoverageReportRef,
    CoverageSourceResponse,
    _report_store,
)
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class ParquetCoverageMetadata(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    contract_id: Literal["timeseries-supervised-v1"] = Field(..., description="既有监督时序数据合同，不表示已证明实际Run使用。")


class ParquetCoverageArtifact(CoverageArtifact):
    format: Literal["parquet"] = Field(..., description="单个Parquet，文件/声明展开最多8MiB、footer最多128KiB，不接受目录。")
    metadata: ParquetCoverageMetadata = Field(..., description="固定时序数据合同声明。")


class ParquetCoverageRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    artifact: ParquetCoverageArtifact = Field(..., description="已授权物化并固定摘要的时序文件。")
    columns: _typing.List[str] = Field(..., min_length=1, max_length=16, description="1至16个唯一物理列名，按分析顺序，不执行训练变量映射。")
    row_start: int = Field(..., ge=0, description="物理行起点，包含该行；不按时间列重新排序。")
    row_stop: int = Field(..., gt=0, description="物理行终点，不含；选择1至4096行，不自动推断训练段。")
    parameters: CoverageParameters = Field(..., description="按所选列顺序声明范围、单位、名称和分箱参数。")


router = APIRouter(prefix="/coverage/parquet", tags=["样本覆盖性分析"])


@router.post("/evaluate", response_model=CoverageSourceResponse, summary="只读分析Parquet显式列和物理行覆盖",
             responses={422: {"model": ApiErrorResponse}})
def evaluate(body: ParquetCoverageRequest, request: Request):
    from dsnnml.service.coverage_parquet import evaluate_parquet_coverage

    try:
        return evaluate_parquet_coverage(**body.model_dump(),
            read_guard=request.app.state.manager.validate_storage_read)
    except (ValueError, TypeError, OSError) as exc:
        raise ApiHTTPException(422, "COVERAGE_PARQUET_INVALID", "Parquet来源、摘要、数值或选择/资源预算校验失败。") from exc


@router.post("/reports", status_code=201, response_model=CoverageReportRef, summary="分析并保存Parquet覆盖报告",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422)})
def save_report(body: ParquetCoverageRequest, request: Request):
    report = evaluate(body, request)
    try:
        report_id = _report_store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_WRITE_FAILED", "Parquet覆盖报告保存失败，未确认持久化。") from exc
    return {"report_id": report_id, "persisted": True, "created_jobs": 0,
            "download_url": "/coverage/reports/" + report_id}
