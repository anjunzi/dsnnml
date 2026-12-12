"""Chinese public contracts for bounded dual-model transition evaluation."""
import typing as _typing
from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.benchmark_api import Number
from dsnnml.service.benchmark_evidence_schemas import (
    BenchmarkExecutionSettings,
    BenchmarkRunEvidence,
)


class TransitionVariables(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    model_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="固定ONNX完整字节SHA256。")
    input_names: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按输入列顺序声明的唯一变量名，双方须一致。")
    input_units: _typing.List[str] = Field(..., min_length=1, max_length=32, description="按输入列顺序声明单位；不自动换算。")
    output_names: _typing.List[str] = Field(..., min_length=1, max_length=4096, description="按输出列顺序声明唯一变量名；双方须一致。")
    output_units: _typing.List[str] = Field(..., min_length=1, max_length=4096, description="对应输出单位；声明一致不代表已认证物理语义。")


class TransitionSource(TransitionVariables):
    job_id: str = Field(..., pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", description="本服务成功交付ONNX的来源Run。")


class TransitionModel(TransitionVariables):
    model_id: str = Field(..., description="隔离执行器中的固定模型标识。")


class TransitionWindow(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    t_start: Number = Field(..., description="过渡起点，须小于终点；单位与times一致。")
    t_end: Number = Field(..., description="过渡终点，窗口长度须有限正数。")
    smoothness: Literal["c1", "c2"] = Field(..., description="c1端点一阶导为零；c2端点一、二阶导为零。")


class TransitionRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "allow_inf_nan": False}
    high: TransitionSource = Field(..., description="窗口前权重1的一侧，不凭名称认证高保真。")
    low: TransitionSource = Field(..., description="窗口后权重1的一侧；必须输出相同物理量和布局。")
    inputs: _typing.List[_typing.List[Number]] = Field(..., min_length=1, max_length=2048, description="每行同送两模型的显式输入；float32有限，最多32列。")
    times: _typing.List[Number] = Field(..., min_length=1, max_length=2048, description="与输入等长的有限非递减时间；不推进在线会话。")
    window: TransitionWindow = Field(..., description="平滑窗口与阶次；最多8192个输出标量。")


class TransitionNumericalReport(BaseModel):
    contract: Literal["registered-onnx-transition-v1"] = Field(..., description="隔离数值报告合同。")
    high: TransitionModel = Field(..., description="高侧模型摘要与声明语义。")
    low: TransitionModel = Field(..., description="低侧模型摘要与声明语义。")
    window: TransitionWindow = Field(..., description="实际采用的过渡窗口。")
    times: _typing.List[Number] = Field(..., description="实际评估时间序列。")
    high_weights: _typing.List[Number] = Field(..., description="各时刻高侧权重；低侧权重为1减此值。")
    high_outputs: _typing.List[_typing.List[Number]] = Field(..., description="高侧实际模型输出。")
    low_outputs: _typing.List[_typing.List[Number]] = Field(..., description="低侧实际模型输出。")
    outputs: _typing.List[_typing.List[Number]] = Field(..., description="父进程已复核的逐元素混合输出。")
    input_request_sha256: str = Field(..., description="数值层完整请求规范JSON摘要。")
    model_execution_verified: bool = Field(..., description="成功为true，两侧均实际推理。")
    physical_semantics_verified: bool = Field(..., description="固定false，不认证物理语义。")
    session_mutated: bool = Field(..., description="固定false，不修改在线会话。")
    execution: BenchmarkExecutionSettings = Field(..., description="CPU单行执行与协作期限；外层另有隔离期限。")
    report_sha256: str = Field(..., description="数值子报告规范摘要。")


class TransitionSources(BaseModel):
    high: BenchmarkRunEvidence = Field(..., description="高侧计算前后不变的服务来源证据。")
    low: BenchmarkRunEvidence = Field(..., description="低侧计算前后不变的服务来源证据。")


class TransitionResponse(BaseModel):
    contract: Literal["service-transition-evaluation-v1"] = Field(..., description="双Run平滑评估报告合同。")
    sources: TransitionSources = Field(..., description="权威订单、Run与交付字节证据。")
    report: TransitionNumericalReport = Field(..., description="保留原摘要的数值子报告。")
    input_request_sha256: str = Field(..., description="服务层完整请求规范摘要。")
    model_execution_verified: bool = Field(..., description="成功为true。")
    dataset_binding_verified: bool = Field(..., description="固定false，输入为内联声明而非已绑定数据集。")
    physical_semantics_verified: bool = Field(..., description="固定false。")
    training_performed: bool = Field(..., description="固定false，不训练。")
    session_mutated: bool = Field(..., description="固定false，不切换现有会话。")
    persisted: bool = Field(..., description="原报告false，保存以单独回执确认。")
    created_jobs: StrictInt = Field(0, ge=0, le=0, description="创建训练Run数量，整数0。")
    source_scope: str = Field(..., description="只认证成功服务Run当前交付字节。")
    report_sha256: str = Field(..., description="除本字段外整个报告的规范摘要。")
