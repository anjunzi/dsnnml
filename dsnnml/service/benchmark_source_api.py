"""Pinned Parquet and owned ONNX benchmark HTTP delivery."""
import sqlite3
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.benchmark_api import BenchmarkMetric, BenchmarkReportRef
from dsnnml.service.benchmark_evidence_schemas import BenchmarkServiceEvidence
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.coverage_api import CoverageSourceEvidence
from dsnnml.service.coverage_parquet_api import ParquetCoverageArtifact
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class BenchmarkSourceCase(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    name: str = Field(..., min_length=1, max_length=128, description="评估用例名称。")
    metrics: _typing.List[BenchmarkMetric] = Field(..., min_length=1, max_length=6, description="固定指标及声明阈值，指标不可重复。")
    pass_rule: Literal["all", "any", "atleast"] = Field("all", description="全部、任一或至少指定数量指标达标。")
    min_pass: StrictInt = Field(1, ge=1, le=6, description="atleast时有效且不超过指标数；其它规则固定1。")
    output_index: StrictInt = Field(..., ge=0, le=4095, description="模型输出向量中用于比较的列下标，从0开始。")
    output_name: str = Field(..., min_length=1, max_length=128, description="声明输出变量名称。")
    output_unit: str = Field(..., min_length=1, max_length=128, description="声明输出单位，不自动认证或换算。")
    input_names: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按模型输入顺序声明的唯一变量名称。")
    input_units: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按输入顺序声明单位，长度必须匹配。")


class BenchmarkSourceRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    model_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="来源Run当前ONNX交付完整字节SHA256，不含前缀。")
    artifact: ParquetCoverageArtifact = Field(..., description="已授权物化的本地固定摘要Parquet，最多8MiB。")
    input_columns: _typing.List[str] = Field(..., min_length=1, max_length=32, description="原始输入列名，顺序就是模型输入顺序，不重命名或造窗。")
    target_column: str = Field(..., min_length=1, max_length=128, description="单一真值列名，不能同时作为输入列。")
    row_start: StrictInt = Field(..., ge=0, description="包含的物理起始行，不按时间排序。")
    row_stop: StrictInt = Field(..., gt=0, description="不包含的物理结束行；本次最多2048行。")
    case: BenchmarkSourceCase = Field(..., description="模型输出选择、语义和判定规则。")


class BenchmarkSourceResponse(BaseModel):
    contract: Literal["service-parquet-benchmark-v1"] = Field(..., description="固定Parquet及服务模型来源报告合同。")
    evaluation: BenchmarkServiceEvidence = Field(..., description="完整保留摘要的服务执行证据与实际推理数值子报告。")
    dataset: CoverageSourceEvidence = Field(..., description="实际文件摘要、版本、物理行和列选择证据。")
    input_columns: _typing.List[str] = Field(..., description="实际输入列顺序。")
    target_column: str = Field(..., description="实际真值列。")
    dataset_binding_verified: bool = Field(..., description="成功为true，只验证取值来自固定文件字节。")
    dataset_contract_verified: bool = Field(..., description="固定false，不认证完整训练数据合同。")
    independent_holdout_verified: bool = Field(..., description="固定false，不认证训练/测试独立性或无数据泄漏。")
    persisted: bool = Field(..., description="原评估快照false；保存由单独回执确认。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="评估计算不创建训练Run，整数0；异步分析任务由单独任务回执标识。")
    report_sha256: str = Field(..., description="除本字段外规范JSON摘要。")


router = APIRouter(prefix="/benchmark/sources", tags=["Benchmark指标评估"],
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 422, 503, 504)})


@router.post("/{job_id}/evaluate", response_model=BenchmarkSourceResponse, summary="使用固定Parquet评估成功Run的ONNX输出")
def evaluate(job_id: str, body: BenchmarkSourceRequest, request: Request):
    from dsnnml.service.benchmark_data import evaluate_benchmark_parquet

    try:
        return evaluate_benchmark_parquet(request.app.state.manager, job_id, **body.model_dump())
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, "BENCHMARK_SOURCE_INVALID", "模型或文件来源检查失败。") from exc
    except TimeoutError as exc:
        raise ApiHTTPException(504, "BENCHMARK_TIMEOUT", "隔离计算超时，子进程已回收。") from exc
    except (ValueError, TypeError, KeyError, OSError, sqlite3.DatabaseError) as exc:
        raise ApiHTTPException(409, "BENCHMARK_SOURCE_INVALID", "来源、数据选择、模型或指标合同校验失败。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "BENCHMARK_BUSY", "受控CPU槽忙，请稍后重试。", retryable=True) from exc


def _store(request):
    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "benchmark_source_reports", contract="service-parquet-benchmark-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/{job_id}/reports", status_code=201, response_model=BenchmarkReportRef, summary="执行并保存来源绑定Benchmark报告")
def save_report(job_id: str, body: BenchmarkSourceRequest, request: Request):
    report = evaluate(job_id, body, request)
    try:
        identity = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "BENCHMARK_REPORT_WRITE_FAILED", "报告保存失败，未确认持久化。") from exc
    return dict(report_id=identity, persisted=True, created_jobs=0, download_url="/benchmark/sources/reports/" + identity)


@router.get("/reports/{report_id}", response_model=BenchmarkSourceResponse, summary="校验下载来源绑定Benchmark报告")
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        BenchmarkSourceResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "BENCHMARK_REPORT_NOT_FOUND", "报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "BENCHMARK_REPORT_INVALID", "报告完整性检查失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="benchmark-source-' + report_id + '.json"'})
