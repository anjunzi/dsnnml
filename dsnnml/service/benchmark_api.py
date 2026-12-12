"""Declared prediction metrics, never evidence of model execution."""
import typing as _typing
from typing import Literal, Union

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from dsnnml.eval.benchmark_report import evaluate_benchmark
from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.service.sensitivity_source import _digest

Number = Union[StrictInt, StrictFloat]
MetricName = Literal["r2", "rmse", "mape", "max_rel_error", "f1", "auc"]


class BenchmarkMetric(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    name: MetricName = Field(..., description="固定指标名；R2/F1/AUC越大越好，其余越小越好。")
    threshold: Number = Field(..., description="调用方业务阈值；MAPE为百分数，max_rel_error为比例，RMSE为输出单位。")


class BenchmarkInputCase(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    name: str = Field(..., min_length=1, max_length=128, description="本请求内唯一用例名称。")
    predictions: _typing.List[Number] = Field(..., min_length=1, max_length=2048, description="声明预测值；单输出有限标量，不代表服务执行模型。")
    targets: _typing.List[Number] = Field(..., min_length=1, max_length=2048, description="等长真值；二分类标签必须0/1；相对误差要求非零真值，不限制非零值量纲；R²要求至少两个非恒定真值。")
    metrics: _typing.List[BenchmarkMetric] = Field(..., min_length=1, max_length=6, description="不重复的指标及阈值。")
    pass_rule: Literal["all", "any", "atleast"] = Field("all", description="全部通过、任一通过、至少min_pass项通过。")
    min_pass: StrictInt = Field(1, ge=1, le=6, description="atleast时不超过指标数；其它规则必须为1。")
    output_name: str = Field(..., min_length=1, max_length=128, description="明确所评估的单输出变量名称。")
    output_unit: str = Field(..., min_length=1, max_length=128, description="声明输出单位；服务不认证单位。")


class BenchmarkRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    cases: _typing.List[BenchmarkInputCase] = Field(..., min_length=1, max_length=16, description="1至16用例，总样本不超过8192；逐用例评估，不跨输出聚合。")


class BenchmarkMetricResult(BaseModel):
    name: MetricName = Field(..., description="指标名称。")
    value: float = Field(..., description="有限指标值；具体单位依指标而定。")
    threshold: Number = Field(..., description="实际使用的声明阈值。")
    direction: Literal["ge", "le"] = Field(..., description="ge为大于等于，le为小于等于。")
    passed: bool = Field(..., description="该指标是否达到阈值。")


class BenchmarkCaseResult(BaseModel):
    name: str = Field(..., description="用例名称。")
    metric_results: _typing.List[BenchmarkMetricResult] = Field(..., description="按请求顺序返回的指标结果。")
    passed: bool = Field(..., description="按本用例规则判定是否通过。")


class BenchmarkResults(BaseModel):
    cases: _typing.List[BenchmarkCaseResult] = Field(..., description="逐用例结果。")
    all_passed: bool = Field(..., description="全部用例是否通过；不是生产批准。")


class BenchmarkCaseIdentity(BaseModel):
    name: str = Field(..., description="用例名称。")
    sample_count: int = Field(..., description="实际参与本用例计算的标量对数量。")
    output_name: str = Field(..., description="声明输出变量名。")
    output_unit: str = Field(..., description="声明输出单位。")
    pass_rule: str = Field(..., description="实际使用的通过规则。")
    min_pass: int = Field(..., description="实际使用的最少通过指标数。")


class BenchmarkResponse(BaseModel):
    contract: Literal["declared-prediction-benchmark-v1"] = Field(..., description="声明预测评估报告版本。")
    report: BenchmarkResults = Field(..., description="指标与阈值结果。")
    cases: _typing.List[BenchmarkCaseIdentity] = Field(..., description="用例语义与计数。")
    submitted_samples: int = Field(..., description="所有用例标量对总数。")
    model_execution_verified: bool = Field(..., description="固定false，未认证模型实际执行。")
    dataset_binding_verified: bool = Field(..., description="固定false，未绑定可信数据源。")
    training_performed: bool = Field(..., description="固定false，不运行训练。")
    limitations: _typing.List[str] = Field(..., description="中文指标口径和使用限制。")
    request_sha256: str = Field(..., description="含默认值的完整声明请求规范JSON摘要；非来源认证。")
    report_sha256: str = Field(..., description="除本字段外完整报告规范JSON摘要。")


class BenchmarkReportRef(BaseModel):
    report_id: str = Field(..., description="报告内容摘要与下载标识。")
    persisted: bool = Field(..., description="保存完成时为true。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不创建训练或分析任务，整数0。")
    download_url: str = Field(..., description="同服务报告下载地址。")


router = APIRouter(prefix="/benchmark", tags=["Benchmark指标评估"], responses={422: {"model": ApiErrorResponse}})


@router.post("/evaluate", response_model=BenchmarkResponse, summary="评估声明预测值与真值的指标阈值")
def evaluate(body: BenchmarkRequest):
    try:
        request = body.model_dump()
        report = evaluate_benchmark(request["cases"])
        report["request_sha256"] = _digest(request)
        report["report_sha256"] = _digest(report)
        return report
    except (ValueError, TypeError, OverflowError) as exc:
        raise ApiHTTPException(422, "BENCHMARK_REQUEST_INVALID", "评估参数、指标定义或样本预算不满足要求。") from exc


def _store(request):
    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "benchmark_reports", contract="declared-prediction-benchmark-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/reports", status_code=201, response_model=BenchmarkReportRef, summary="评估并保存声明预测报告",
             responses={409: {"model": ApiErrorResponse}})
def save_report(body: BenchmarkRequest, request: Request):
    report = evaluate(body)
    try:
        identity = _store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "BENCHMARK_REPORT_WRITE_FAILED", "报告保存失败，未确认持久化。") from exc
    return dict(report_id=identity, persisted=True, created_jobs=0, download_url="/benchmark/reports/" + identity)


@router.get("/reports/{report_id}", response_model=BenchmarkResponse, summary="校验下载已保存的Benchmark报告",
            responses={code: {"model": ApiErrorResponse} for code in (404, 409)})
def get_report(report_id: str, request: Request):
    try:
        report = _store(request).get(report_id)
        BenchmarkResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "BENCHMARK_REPORT_NOT_FOUND", "报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "BENCHMARK_REPORT_INVALID", "报告完整性检查失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="benchmark-' + report_id + '.json"'})
