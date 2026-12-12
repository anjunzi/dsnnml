"""Small inline coverage analysis; no dataset path, worker or training Run."""
import typing as _typing
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from dsnnml.analysis.coverage_report import coverage_report
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class CoverageParameters(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    bounds: _typing.List[_typing.List[_typing.Union[StrictInt, StrictFloat]]] = Field(..., min_length=1, max_length=16,
        description="每列有限[下限,上限]，下限严格小于上限，端点计入工况范围。")
    input_names: _typing.List[str] = Field(..., min_length=1, max_length=16, description="按样本列排列的唯一非空中文或英文名称，每项最长128字符。")
    input_units: _typing.List[str] = Field(..., min_length=1, max_length=16, description="同序单位，每项最长128字符；无量纲为1，不换算或认证。")
    n_bins: int = Field(10, ge=2, le=64, description="每维等宽分箱数，默认10；两两网格为该数的平方。")
    boundary_band: _typing.Union[StrictInt, StrictFloat] = Field(.05, gt=0, le=.5, description="上下边界带各占量程的比例，默认0.05；端点包含。")


class CoverageRequest(CoverageParameters):
    samples: _typing.List[_typing.List[_typing.Union[StrictInt, StrictFloat]]] = Field(..., min_length=1, max_length=4096,
        description="1至4096行样本，每行与输入列等宽（最多16列）；有限数值，任意列越界则整行排除。")


class DimensionCoverage(BaseModel):
    name: str = Field(..., description="输入列名称。")
    marginal_coverage: float = Field(..., description="该列已占据箱数除以总箱数。")
    lower_boundary_covered: bool = Field(..., description="至少一个纳入统计的样本位于下边界带。")
    upper_boundary_covered: bool = Field(..., description="至少一个纳入统计的样本位于上边界带。")
    empty_bins: _typing.List[_typing.List[float]] = Field(..., description="原单位下无样本的区间；左闭右开，最后一箱包含上限。")


class CoverageMetrics(BaseModel):
    n_samples: int = Field(..., description="纳入统计的包线内整行样本数，不含越界行。")
    n_dims: int = Field(..., description="样本维数。")
    marginal_coverage: float = Field(..., description="各列分箱占据率的算术平均。")
    pairwise_coverage: float = Field(..., description="所有两两投影网格占据率的算术平均；单维取边缘占据率。")
    boundary_coverage: float = Field(..., description="有样本的边界带数除以2倍维数。")
    dims: _typing.List[DimensionCoverage] = Field(..., description="按输入顺序排列的逐列覆盖和空窗。")


class CoverageResponse(BaseModel):
    contract: Literal["sample-coverage-report-v1"] = Field(..., description="覆盖性报告合同版本。")
    report: CoverageMetrics = Field(..., description="仅包线内整行样本贡献的覆盖指标。")
    submitted_rows: int = Field(..., description="原请求样本行数。")
    included_rows: int = Field(..., description="所有列均在范围内的行数。")
    excluded_rows: int = Field(..., description="至少一列越界的行数，每行只计一次。")
    outside_rows_per_input: _typing.List[int] = Field(..., description="各列越界行数，同一行可在多列计数，不应求和作为排除行数。")
    bounds: _typing.List[_typing.List[float]] = Field(..., description="实际使用的逐列工况范围。")
    input_names: _typing.List[str] = Field(..., description="输入列名，顺序与样本一致。")
    input_units: _typing.List[str] = Field(..., description="调用方声明的输入单位。")
    n_bins: int = Field(..., description="实际每维等宽分箱数。")
    boundary_band: float = Field(..., description="边界带占单列量程的比例。")
    out_of_bounds_policy: Literal["exclude_whole_row"] = Field(..., description="任意列越界即排除整行，不压入边箱。")
    persisted: Literal[False] = Field(False, description="本接口不保存样本或报告。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不创建训练Run或异步任务，固定整数0。")
    training_performed: Literal[False] = Field(False, description="不执行训练或推理。")
    physical_semantics_verified: Literal[False] = Field(False, description="不验证物理语义、单位或模型精度。")
    limitations_zh: _typing.List[str] = Field(..., description="统计口径与适用限制的中文说明。")


class CoverageSourceMetadata(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    contract_id: Literal["annulus-field-pairs-v1", "temporal-field-surrogate-v1", "offline-control-v1"] = Field(...,
        description="既有条件场或SAC离线控制数据合同；不替代完整数据预检或实际训练Run绑定。")


class CoverageArtifact(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    artifact_id: str = Field(..., min_length=1, max_length=256, description="外部授权的不可变数据制品标识。")
    uri: str = Field(..., min_length=1, max_length=4096, description="已物化的绝对本地路径或file URI；拒绝网络共享、远程地址和路径重定向。")
    kind: Literal["dataset"] = Field(..., description="固定为dataset。")
    format: Literal["npz"] = Field(..., description="未压缩NPZ，文件和展开数据均不超过8MiB，总元素不超过500000。")
    version: str = Field(..., min_length=1, max_length=128, description="不可变数据版本；不替代字节校验。")
    checksum: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$", description="授权来源提供的完整文件小写SHA256，包含sha256:前缀。")
    metadata: CoverageSourceMetadata = Field(..., description="明确的原数据集合同。")


class CoverageSourceRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    artifact: CoverageArtifact = Field(..., description="授权并物化的固定版本输入文件。")
    member: Literal["conditions", "train_initial_states", "validation_initial_states", "test_initial_states"] = Field("conditions",
        description="场数据仅conditions；SAC须显式选择某个初始状态切分，不自动合并或选择训练成员。")
    columns: _typing.List[StrictInt] = Field(..., min_length=1, max_length=16, description="所选数组中按期望顺序选择的唯一非负列下标。")
    row_start: int = Field(..., ge=0, description="显式起始行，包含该行，不自动确定训练切分。")
    row_stop: int = Field(..., gt=0, description="显式终止行，不包含该行；选中1至4096行。")
    parameters: CoverageParameters = Field(..., description="按所选列顺序提供范围、名称、单位与分箱参数。")


class CoverageSourceEvidence(BaseModel):
    artifact_id: str = Field(..., description="已核对来源制品标识。")
    version: str = Field(..., description="来源声明的固定版本。")
    checksum: str = Field(..., description="实际读取并验证的完整文件SHA256。")
    contract_id: str = Field(..., description="来源声明的数据合同，不表示已完成全部合同验证。")
    member: Literal["conditions", "train_initial_states", "validation_initial_states", "test_initial_states", "physical_rows"] = Field(..., description="NPZ成员或Parquet物理行；SAC仅初始状态而非执行轨迹。")
    columns: _typing.List[_typing.Union[StrictInt, str]] = Field(..., description="实际选择的列顺序；NPZ是整数下标，Parquet是物理列名。")
    row_start: int = Field(..., description="实际行区间起点，包含。")
    row_stop: int = Field(..., description="实际行区间终点，不包含。")
    source_shape: _typing.List[int] = Field(..., description="完整所选成员矩阵的行列数，不是选取子集形状。")
    size_bytes: int = Field(..., description="本次已验证文件字节数。")


class CoverageSourceResponse(BaseModel):
    contract: Literal["service-coverage-source-v1"] = Field(..., description="带来源覆盖报告合同版本。")
    coverage: CoverageResponse = Field(..., description="所选条件样本的覆盖报告。")
    source: CoverageSourceEvidence = Field(..., description="文件内容身份和精确选择范围，不返回本地路径。")
    dataset_contract_verified: Literal[False] = Field(False, description="不替代完整数据集合同预检。")
    training_split_verified: Literal[False] = Field(False, description="不认证所选区间为实际训练集。")
    persisted: Literal[False] = Field(False, description="当前入口不持久化报告。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不新增训练Run或分析任务，固定整数0。")
    report_sha256: str = Field(..., description="除本字段外整份报告的规范JSON SHA256。")


class CoverageReportRef(BaseModel):
    report_id: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="保存报告的内容摘要，同时作为下载标识。")
    persisted: Literal[True] = Field(True, description="已原子保存报告；下载内容保留原评估快照。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="不创建训练Run或异步分析任务，固定整数0。")
    download_url: str = Field(..., description="本算法服务上的报告JSON下载相对地址。")


router = APIRouter(prefix="/coverage", tags=["样本覆盖性分析"])


@router.post("/evaluate", response_model=CoverageResponse, summary="同步只读样本工况覆盖性分析",
             responses={422: {"model": ApiErrorResponse}})
def evaluate(request: CoverageRequest):
    try:
        return coverage_report(**request.model_dump())
    except ValueError as exc:
        raise ApiHTTPException(422, "COVERAGE_REQUEST_INVALID", str(exc)) from exc


@router.post("/sources/evaluate", response_model=CoverageSourceResponse,
             summary="只读分析固定数据制品的条件覆盖", responses={422: {"model": ApiErrorResponse}})
def evaluate_source(request: CoverageSourceRequest, http_request: Request):
    from dsnnml.service.coverage_source import evaluate_coverage_source

    try:
        return evaluate_coverage_source(**request.model_dump(),
            read_guard=http_request.app.state.manager.validate_storage_read)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(422, "COVERAGE_SOURCE_INVALID", "覆盖性来源、字节摘要、数值结构或选择参数不符合合同。") from exc


def _report_store(request):
    from dsnnml.service.analysis_report_store import AnalysisReportStore

    manager = request.app.state.manager
    return AnalysisReportStore(manager.jobs_dir / "coverage_reports", contract="service-coverage-source-v1",
                               access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/sources/reports", status_code=201, response_model=CoverageReportRef,
             summary="分析固定数据来源并原子保存覆盖报告",
             responses={code: {"model": ApiErrorResponse} for code in (409, 422)})
def save_report(body: CoverageSourceRequest, request: Request):
    report = evaluate_source(body, request)
    try:
        report_id = _report_store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_WRITE_FAILED", "覆盖报告保存或已有内容校验失败，未确认持久化。") from exc
    return {"report_id": report_id, "persisted": True, "created_jobs": 0,
            "download_url": "/coverage/reports/" + report_id}


@router.get("/reports/{report_id}", response_model=CoverageSourceResponse,
            summary="校验并下载不可变覆盖报告",
            responses={code: {"model": ApiErrorResponse} for code in (404, 409)})
def get_report(report_id: str, request: Request):
    try:
        report = _report_store(request).get(report_id)
        CoverageSourceResponse.model_validate(report)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "COVERAGE_REPORT_NOT_FOUND", "覆盖报告不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "COVERAGE_REPORT_INVALID", "覆盖报告身份或内容完整性校验失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="coverage-' + report_id + '.json"'})
