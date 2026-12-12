"""Read-only sensitivity parameter planning, without model or file access."""
import typing as _typing
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from dsnnml.analysis.sensitivity_report import plan_sensitivity
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse


class SensitivityPlanRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    method: Literal["sobol", "morris"] = Field(..., description="分析方法；Sobol方差分解或Morris随机基点基本效应筛选。")
    bounds: _typing.List[_typing.List[_typing.Union[StrictInt, StrictFloat]]] = Field(..., min_length=1, max_length=32,
        description="按模型输入列顺序排列的1至32组[下限,上限]，有限且下限小于上限；独立均匀采样。")
    input_names: _typing.List[str] = Field(..., min_length=1, max_length=32,
        description="与范围等长的非空唯一输入名称；单项最长128字符，不认证模型轴或物理单位。")
    sample_count: int = Field(..., ge=2, le=4096,
        description="Sobol基础样本数或Morris随机基点数；累计预测行数另受65536上限约束，不代表置信度保证。")
    seed: int = Field(0, ge=0, le=2**32 - 1, description="局部采样随机种子，不修改模型或训练随机种子。")
    delta_frac: _typing.Union[_typing.Union[StrictInt, StrictFloat], None] = Field(None,
        description="仅Morris可用的扰动占输入量程比例，(0,1]，省略用0.1；Sobol禁止显式提交。")


class SensitivityPlanResponse(BaseModel):
    valid: Literal[True] = Field(True, description="仅表示分析参数及行数预算通过，不代表模型可执行。")
    persisted: Literal[False] = Field(False, description="不保存模型、分析任务或Run。")
    model_checked: Literal[False] = Field(False, description="未读取或执行模型，未验证摘要、输入轴或输出选择。")
    execution_supported: Literal[False] = Field(False, description="此规划接口不授予模型执行资格；独立evaluate或tasks接口另验来源、模型及执行预算。")
    plan: _typing.Dict[str, Any] = Field(..., description="规范化采样参数、输入分布及预计模型评估行数。")
    pending_checks: _typing.List[str] = Field(..., description="提交实际分析前仍需完成的模型、输出语义及资源隔离检查。")


class SensitivitySelection(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    output_index: int = Field(..., ge=0, le=4095, description="ONNX唯一输出张量中所选标量的列下标，从0开始。")
    input_units: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按输入列顺序声明单位，无量纲请写1；不自动换算。")
    output_name: str = Field(..., min_length=1, max_length=128, description="调用方声明的所选标量输出名称。")
    output_unit: str = Field(..., min_length=1, max_length=128, description="调用方声明的输出单位，不代表算法认证。")


class SensitivityEvaluationRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    model_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="来源成功Run交付ONNX的固定SHA256，无前缀。")
    analysis: SensitivityPlanRequest = Field(..., description="分析方法、输入范围及采样预算。")
    selection: SensitivitySelection = Field(..., description="模型输入单位和显式标量输出列，不接受表达式或自动聚合。")


class SensitivityReportRef(BaseModel):
    report_id: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="不可变报告内容摘要，也是下载标识。")
    persisted: Literal[True] = Field(True, description="已完成报告原子写入；不代表创建了训练或分析任务。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="同步评估不创建训练Run，固定整数0。")
    download_url: str = Field(..., description="同一算法服务上的报告JSON附件相对地址。")


class SensitivityTaskSubmit(SensitivityEvaluationRequest):
    idempotency_key: str = Field(..., min_length=1, max_length=128, description="同请求重复提交返回原任务；改变请求须使用新键。")


class SensitivityTaskResponse(BaseModel):
    task_id: str = Field(..., description="算法分析任务标识，不是训练Run ID。")
    status: Literal["pending", "running", "canceling", "canceled", "succeeded", "failed"] = Field(..., description="分析状态；服务中断不会自动重跑。")
    report_id: _typing.Union[str, None] = Field(None, description="仅成功任务关联的不可变报告标识。")
    error_code: _typing.Union[str, None] = Field(None, description="失败代码；中断重新分析需要新幂等键。")
    idempotent_replay: bool = Field(False, description="本次提交是否重放已有任务；查询和取消固定false。")
    download_url: _typing.Union[str, None] = Field(None, description="成功报告的JSON附件相对地址。")


def _tasks(request):
    from dsnnml.service.sensitivity_task_manager import SensitivityTaskManager

    with request.app.state.sensitivity_lock:
        if request.app.state.sensitivity_closed:
            raise ApiHTTPException(503, "ANALYSIS_SERVICE_STOPPING", "分析服务正在关闭。")
        if request.app.state.sensitivity_tasks is None:
            try:
                manager = request.app.state.manager
                request.app.state.sensitivity_tasks = SensitivityTaskManager(manager, manager.jobs_dir / "sensitivity_tasks")
            except (OSError, ValueError) as exc:
                raise ApiHTTPException(503, "ANALYSIS_DISPATCHER_UNAVAILABLE", "分析目录由其它调度器持有或状态无法安全读取。") from exc
        return request.app.state.sensitivity_tasks


def _task_response(record, replay=False):
    if record is None:
        raise ApiHTTPException(404, "ANALYSIS_TASK_NOT_FOUND", "分析任务不存在。")
    report = record["report_id"]
    return SensitivityTaskResponse(task_id=record["task_id"], status=record["status"],
        report_id=report, error_code=record["error_code"], idempotent_replay=replay,
        download_url="/sensitivity/reports/" + report if report else None)


router = APIRouter(prefix="/sensitivity", tags=["敏感性分析"], responses={422: {"model": ApiErrorResponse}})


@router.post("/sources/{job_id}/tasks", status_code=202, response_model=SensitivityTaskResponse,
    summary="提交可查询和取消的异步敏感性分析",
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 503)})
def submit_task(job_id: str, body: SensitivityTaskSubmit, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.sensitivity_task_repository import SensitivityTaskConflict

    try:
        value = body.model_dump(exclude={"idempotency_key"}, exclude_unset=True)
        record, replay = _tasks(request).submit(job_id, value, body.idempotency_key)
        return _task_response(record, replay)
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
    except SensitivityTaskConflict as exc:
        raise ApiHTTPException(409, "ANALYSIS_IDEMPOTENCY_CONFLICT", "幂等键已绑定其它请求。") from exc
    except (ValueError, OverflowError) as exc:
        raise ApiHTTPException(422, "ANALYSIS_REQUEST_INVALID", "分析参数无效。") from exc
    except RuntimeError as exc:
        raise ApiHTTPException(503, "ANALYSIS_QUEUE_UNAVAILABLE", "分析队列已满或正在关闭。", retryable=True) from exc


@router.get("/tasks/{task_id}", response_model=SensitivityTaskResponse, summary="查询分析任务状态",
    responses={code: {"model": ApiErrorResponse} for code in (404, 503)})
def get_task(task_id: str, request: Request):
    return _task_response(_tasks(request).get(task_id))


@router.post("/tasks/{task_id}/cancel", response_model=SensitivityTaskResponse, summary="取消排队或运行中的分析任务",
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 503)})
def cancel_task(task_id: str, request: Request):
    from dsnnml.service.sensitivity_task_repository import SensitivityTaskConflict

    try:
        return _task_response(_tasks(request).cancel(task_id))
    except KeyError as exc:
        raise ApiHTTPException(404, "ANALYSIS_TASK_NOT_FOUND", "分析任务不存在。") from exc
    except SensitivityTaskConflict as exc:
        raise ApiHTTPException(409, "ANALYSIS_TASK_TERMINAL", "已完成或失败任务不能取消。") from exc


@router.post("/plan", response_model=SensitivityPlanResponse, summary="只读规划敏感性采样及预算",
    description="不访问文件、模型仓或推理器，不创建任务、不训练；只验证请求字段和累计预测行数。")
def plan(body: SensitivityPlanRequest):
    # Explicit null is not an alias for omitted method-specific configuration.
    values = body.model_dump(exclude_unset=True)
    try:
        result = plan_sensitivity(values)
    except (ValueError, OverflowError) as exc:
        raise ApiHTTPException(422, "SENSITIVITY_PLAN_INVALID", "敏感性分析参数或计算预算无效。",
                               suggestion=str(exc)) from exc
    return SensitivityPlanResponse(plan=result, pending_checks=[
        "immutable_model_identity", "input_axes_and_units", "stateless_scalar_output_selection",
        "float32_input_range", "isolated_execution_resource_budget", "analysis_job_admission",
    ])


@router.post("/sources/{job_id}/evaluate", response_model=_typing.Dict[str, Any], summary="对成功Run交付的向量ONNX进行只读敏感性评估",
    description="读取服务选定的ONNX并固定摘要，CPU子进程最多30秒，完成后重验来源；无状态二维输入、单行推理和显式输出列。同步返回报告、不持久化、不创建Run；非内存沙箱或精度认证。",
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 503, 504)})
def evaluate(job_id: str, body: SensitivityEvaluationRequest, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.sensitivity_execution import evaluate_source
    from dsnnml.service.sensitivity_worker import SensitivityBusyError

    try:
        return evaluate_source(request.app.state.manager, job_id, body.model_sha256,
                               body.analysis.model_dump(exclude_unset=True), body.selection.model_dump())
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
    except SensitivityBusyError as exc:
        raise ApiHTTPException(503, "SENSITIVITY_BUSY", "受控CPU评估槽忙，请稍后重试。", retryable=True) from exc
    except TimeoutError as exc:
        raise ApiHTTPException(504, "SENSITIVITY_TIMEOUT", "敏感性分析超过隔离时限，子进程已回收。") from exc
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        raise ApiHTTPException(422, "SENSITIVITY_EVALUATION_INVALID", "分析参数、模型合同或隔离报告校验未通过。") from exc


def _report_store(request):
    from dsnnml.service.sensitivity_report_store import SensitivityReportStore

    manager = request.app.state.manager
    return SensitivityReportStore(manager.jobs_dir / "sensitivity_reports",
                                  access_guard=getattr(manager, "validate_storage_read", None))


@router.post("/sources/{job_id}/reports", status_code=201, response_model=SensitivityReportRef,
    summary="同步评估并保存不可变敏感性报告",
    description="执行同一有界评估后原子保存报告，不创建训练Run；不是异步分析任务，不提供HTTP取消或重试幂等键。",
    responses={code: {"model": ApiErrorResponse} for code in (404, 409, 503, 504)})
def save_report(job_id: str, body: SensitivityEvaluationRequest, request: Request):
    report = evaluate(job_id, body, request)
    try:
        report_id = _report_store(request).put(report)
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(409, "SENSITIVITY_REPORT_WRITE_FAILED", "报告保存或现有内容校验失败，未确认持久化。") from exc
    return {"report_id": report_id, "persisted": True, "created_jobs": 0,
            "download_url": "/sensitivity/reports/" + report_id}


@router.get("/reports/{report_id}", response_model=_typing.Dict[str, Any], summary="读取并校验已保存的敏感性报告",
    description="校验内容摘要后返回JSON附件；不重新推理或要求原模型仍存在。",
    responses={code: {"model": ApiErrorResponse} for code in (404, 409)})
def get_report(report_id: str, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError

    try:
        report = _report_store(request).get(report_id)
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "SENSITIVITY_REPORT_NOT_FOUND", "报告不存在。") from exc
    except (ValueError, OSError, CandidateParentError) as exc:
        raise ApiHTTPException(409, "SENSITIVITY_REPORT_INVALID", "报告身份或内容完整性校验失败。") from exc
    return JSONResponse(report, headers={"Content-Disposition": 'attachment; filename="sensitivity-' + report_id + '.json"'})
