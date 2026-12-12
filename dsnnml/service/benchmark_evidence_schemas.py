"""Chinese schemas for the immutable nested Benchmark evidence."""
import typing as _typing
from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from dsnnml.service.benchmark_api import BenchmarkCaseIdentity, BenchmarkResults


class BenchmarkModelIdentity(BaseModel):
    model_id: str = Field(..., description="隔离引擎内部登记名，不是业务模型标识。")
    model_sha256: str = Field(..., description="实际执行ONNX完整字节摘要。")
    input_dim: int = Field(..., description="无状态向量输入维数。")
    output_dim: int = Field(..., description="模型输出向量维数。")


class BenchmarkSelection(BaseModel):
    name: str = Field(..., description="用例名称。")
    output_index: int = Field(..., description="实际比较的模型输出列，从0开始。")
    input_names: _typing.List[str] = Field(..., description="声明输入变量顺序。")
    input_units: _typing.List[str] = Field(..., description="声明输入单位顺序。")


class BenchmarkExecutionSettings(BaseModel):
    device: Literal["cpu"] = Field(..., description="本次推理设备，固定CPU。")
    inference_batch_size: StrictInt = Field(..., description="逐行推理，固定整数1。")
    cooperative_timeout_seconds: StrictInt = Field(..., description="内部协作时限秒数；外层另有进程墙钟限制。")


class BenchmarkNumericalEvidence(BaseModel):
    contract: Literal["registered-onnx-benchmark-v1"] = Field(..., description="已登记ONNX实际推理报告版本。")
    report: BenchmarkResults = Field(..., description="实际预测对应的指标及判定结果。")
    cases: _typing.List[BenchmarkCaseIdentity] = Field(..., description="逐用例输出语义及样本计数。")
    submitted_samples: int = Field(..., description="评估的标量预测/真值对总数。")
    model_execution_verified: bool = Field(..., description="true表示已执行固定摘要模型，不表示业务批准。")
    dataset_binding_verified: bool = Field(..., description="数值层固定false；文件绑定由外层证明。")
    training_performed: bool = Field(..., description="固定false，只运行推理。")
    limitations: _typing.List[str] = Field(..., description="指标定义及未认证事项。")
    model: BenchmarkModelIdentity = Field(..., description="已执行模型身份与维度。")
    input_request_sha256: str = Field(..., description="数值层完整用例请求摘要。")
    selections: _typing.List[BenchmarkSelection] = Field(..., description="实际输出列及声明输入语义。")
    execution: BenchmarkExecutionSettings = Field(..., description="推理执行配置。")
    report_sha256: str = Field(..., description="数值报告摘要，外层保留不改写。")


class BenchmarkRunEvidence(BaseModel):
    job_id: str = Field(..., description="成功来源Run标识。")
    order_id: str = Field(..., description="来源所属权威订单标识。")
    model_sha256: str = Field(..., description="当前服务ONNX交付字节摘要。")
    model_size_bytes: int = Field(..., description="实际交付模型字节数。")
    run_state_sha256: str = Field(..., description="服务Run视图规范摘要。")
    order_snapshot_sha256: str = Field(..., description="磁盘订单原始字节摘要。")
    authoritative_order_sha256: str = Field(..., description="数据库权威订单规范摘要。")
    authoritative_run_sha256: str = Field(..., description="数据库权威Run规范摘要。")
    scope: str = Field(..., description="证据范围为成功服务Run当前交付字节。")
    model_contract_checked: bool = Field(..., description="读取层固定false，模型合同由数值层解析执行。")
    physical_semantics_verified: bool = Field(..., description="固定false，不认证物理语义。")


class BenchmarkServiceEvidence(BaseModel):
    contract: Literal["service-benchmark-evaluation-v1"] = Field(..., description="服务来源评估报告版本。")
    source: BenchmarkRunEvidence = Field(..., description="计算前后不变的来源Run/订单/交付证据。")
    report: BenchmarkNumericalEvidence = Field(..., description="保留摘要的隔离推理结果。")
    input_request_sha256: str = Field(..., description="固定用例输入摘要。")
    model_execution_verified: bool = Field(..., description="已核对来源并执行模型，成功为true。")
    dataset_binding_verified: bool = Field(..., description="该层固定false，数据文件证据在外层。")
    training_performed: bool = Field(..., description="固定false，不执行训练。")
    persisted: bool = Field(..., description="原评估快照固定false，保存以回执确认。")
    created_jobs: StrictInt = Field(..., ge=0, le=0, description="不创建训练Run或分析任务，整数0。")
    source_scope: str = Field(..., description="来源权威范围，不等于阶段历史/业务资产认证。")
    report_sha256: str = Field(..., description="服务子报告摘要，外层保留不改写。")
