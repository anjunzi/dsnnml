# dsnnml/service/schemas.py
"""服务层 HTTP 入出参（pydantic）。

只描述「线缆上的形状」，不含业务逻辑；业务状态由 JobManager 持有，
训练产物（events.jsonl / card.json）按文件契约原样配信。
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

# 注意：pydantic 运行时求值注解——Python 3.8 兼容必须用 typing.Dict/List（builtin 泛型 3.9+）
from pydantic import BaseModel, Field, field_validator


class JobRetryRequest(BaseModel):
    """POST /jobs/{id}/retry 请求体；不接受参数变更。"""

    idempotency_key: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="同一来源任务的客户端重试键；相同请求只创建一个新运行",
    )
    reason: str = Field(
        "",
        max_length=500,
        description="可选的人工重试原因，仅用于审计",
    )


class JobRetryRef(BaseModel):
    job_id: str = Field(..., description="新创建或幂等重放返回的运行 ID")
    status: str = Field(..., description="新运行的当前状态，通常为 pending")
    source_job_id: str = Field(..., description="本次重试直接来源的失败运行 ID")
    root_job_id: str = Field(..., description="整条重试血缘的首个运行 ID")
    attempt: int = Field(..., description="血缘内运行序号；首个运行取 1")
    idempotent_replay: bool = Field(
        False, description="是否命中既有幂等结果；true 表示没有新建运行"
    )


class JobCancelRequest(BaseModel):
    reason: str = Field(
        "",
        max_length=500,
        description="可选的人工取消原因；随运行保存，仅用于审计",
    )


class JobCancelRef(BaseModel):
    job_id: str = Field(..., description="被请求取消的算法运行 ID")
    status: str = Field(
        ...,
        description="取消请求后的状态；pending 可直接变 canceled，running 通常先变 canceling",
    )
    cancel_reason: str = Field("", description="服务端保存的取消原因")


class ArtifactQuarantineEntry(BaseModel):
    source: str = Field(..., description="被隔离产物的原相对位置；仅用于审计")
    destination: str = Field(..., description="隔离后的相对位置；不得作为下载地址")
    status: str = Field(..., description="单个产物的隔离结果")
    error: str = Field("", description="隔离失败原因；成功时为空")


class ArtifactQuarantine(BaseModel):
    schema_version: str = Field("", description="隔离记录 Schema 版本")
    quarantined_at: str = Field("", description="完成隔离的 ISO 8601 时间；未发生时为空")
    reason: str = Field("", description="触发隔离的原因，例如 canceled 或 timeout")
    safe_point: str = Field("", description="Runner 最后确认的安全停止点")
    complete: bool = Field(True, description="是否成功隔离所有不应公开的最终交付物")
    manifest_error: str = Field("", description="隔离清单写入错误；成功时为空")
    entries: List[ArtifactQuarantineEntry] = Field(
        default_factory=list, description="逐文件隔离结果"
    )


class JobInfo(BaseModel):
    """GET /jobs/{id} 状态详情。"""

    job_id: str = Field(..., description="算法运行 ID")
    status: str = Field(
        ...,
        description="运行状态：pending | running | canceling | canceled | failed | succeeded",
    )
    subject_id: str = Field("", description="算法报告标识，生产单可能为空")
    order_id: str = Field("", description="关联生产单 ID")
    order_name: str = Field("", description="提交时冻结的生产单名称")
    device: str = Field(
        "cpu",
        description="规范化后的目标训练设备：cpu 或 cuda:N",
    )
    submitted_at: str = Field(
        ...,
        description="算法服务受理时间，ISO 8601 北京时间（UTC+08:00）",
    )
    started_at: Optional[str] = Field(
        None,
        description="开始执行时间，ISO 8601 北京时间（UTC+08:00）；未开始时为 null",
    )
    finished_at: Optional[str] = Field(
        None,
        description="进入终态时间，ISO 8601 北京时间（UTC+08:00）；未结束时为 null",
    )
    error: Optional[str] = Field(
        None, description="兼容错误摘要；程序应优先使用结构化 error 对象或事件"
    )
    cancel_reason: str = Field("", description="取消原因；未取消时为空")
    cancel_safe_point: str = Field("", description="Runner 最后确认的取消安全点")
    artifact_quarantine: ArtifactQuarantine = Field(
        default_factory=ArtifactQuarantine,
        description="取消、超时或异常后对最终交付物的隔离证据",
    )
    summary: Dict[str, Any] = Field(
        default_factory=dict, description="运行摘要；字段可扩展，消费者必须容忍未知键"
    )
    acceptance_status: str = Field(
        "not_requested",
        description="验收状态：not_requested | passed | failed | error；不改变运行终态",
    )
    acceptance: Dict[str, Any] = Field(
        default_factory=dict,
        description="逐项验收结果及 publishable 门禁；failed/error 时禁止发布",
    )
    source_job_id: str = Field("", description="直接重试来源运行 ID；首次运行为空")
    root_job_id: str = Field("", description="重试血缘根运行 ID；无血缘时通常等于 job_id")
    attempt: int = Field(1, description="当前运行在重试血缘中的序号")
    retry_reason: str = Field("", description="创建本次重试时记录的人工原因")
    execution_mode: str = Field("thread", description="整 Job 执行隔离模式：thread | process")
    cancel_grace_seconds: float = Field(
        30.0, description="协作取消宽限秒数；到期后进程模式可强制回收"
    )
    run_timeout_seconds: Optional[float] = Field(
        None, description="整 Job 硬超时秒数；null 表示未配置"
    )
    process_termination: Dict[str, Any] = Field(
        default_factory=dict,
        description="进程树回收审计摘要；线程模式或未触发回收时可能为空",
    )


class JobList(BaseModel):
    jobs: List[JobInfo] = Field(..., description="按服务端约定顺序返回的运行列表")


class Health(BaseModel):
    status: str = Field("ok", description="服务健康状态")
    service: str = Field("dsnnml", description="服务标识")
    active_jobs: int = Field(0, description="当前 pending/running/canceling 运行数量")


class ComputeDeviceInfo(BaseModel):
    id: str = Field(..., description="规范设备 ID：cpu 或 cuda:N")
    kind: str = Field(..., description="设备类别：cpu | cuda")
    index: Optional[int] = Field(None, description="CUDA 设备序号；CPU 为 null")
    name: str = Field(..., description="运行时报告的设备名称")
    available: bool = Field(..., description="当前进程是否可使用该设备")
    total_memory_bytes: Optional[int] = Field(
        None, description="CUDA 设备总显存字节数；未知或 CPU 为 null"
    )
    compute_capability: str = Field("", description="CUDA Compute Capability，例如 8.6")
    reason: str = Field("", description="设备不可用原因；可用时为空")


class ComputeDeviceCatalog(BaseModel):
    schema_version: str = Field(..., description="计算设备能力目录 Schema 版本")
    default_device: str = Field("cpu", description="未指定设备时使用的默认值")
    accepted_values: List[str] = Field(..., description="device 请求字段接受的格式")
    torch_version: str = Field(..., description="当前算法运行时 PyTorch 版本")
    cuda_compiled: bool = Field(..., description="PyTorch 是否包含 CUDA 支持")
    cuda_runtime_version: str = Field("", description="PyTorch 编译使用的 CUDA 运行时版本")
    cuda_available: bool = Field(..., description="当前进程是否至少有一块可用 CUDA GPU")
    cuda_device_count: int = Field(..., description="当前可见 CUDA 设备数量")
    cuda_unavailable_reason: str = Field("", description="CUDA 不可用原因；可用时为空")
    gpu_accelerated_execution_shapes: List[str] = Field(
        ..., description="当前真正使用 GPU 训练的生产执行形状"
    )
    gpu_accelerated_components: List[str] = Field(
        ..., description="可在 GPU 生产形状中执行的算法组件"
    )
    devices: List[ComputeDeviceInfo] = Field(..., description="可见 CPU/CUDA 设备明细")


class AcceptanceMetricCapability(BaseModel):
    metric: str = Field(..., description="稳定指标名；生产单不得提交目录外的名称")
    operator: Literal["gte", "lte"] = Field(
        ..., description="该指标固定的通过方向：gte 为不低于，lte 为不高于"
    )
    unit_policy: Literal["fixed", "output_variable", "output_variable_squared"] = Field(
        ...,
        description=(
            "单位规则：fixed 使用 fixed_unit；output_variable 从数据 ArtifactRef 的"
            " metadata.variable_units 校验；squared 使用变量单位平方"
        ),
    )
    fixed_unit: str = Field(..., description="固定单位；动态物理单位指标为空字符串")
    supported_scopes: List[str] = Field(
        ..., description="允许的作用域模板：end_to_end 和/或 output.*"
    )


class AcceptanceMetricCatalog(BaseModel):
    schema_version: str = Field(..., description="验收指标能力目录 Schema 版本")
    criteria_versions: List[str] = Field(..., description="服务接受的生产单验收规则版本")
    scope_patterns: List[str] = Field(
        ..., description="v2 作用域格式；output.<variable> 中变量名来自数据契约"
    )
    metrics: List[AcceptanceMetricCapability] = Field(
        ..., description="指标、方向、单位策略和作用域目录"
    )


class ErrorLocation(BaseModel):
    """前端可定位的错误位置；空字段表示仅能定位到当前请求。"""

    field: Optional[str] = Field(None, description="请求字段或数据字段路径")
    node_id: Optional[str] = Field(None, description="模型图节点 ID")
    stage_id: Optional[str] = Field(None, description="执行阶段 ID")
    component: Optional[str] = Field(None, description="算法组件名称")


class ApiError(BaseModel):
    """稳定的业务错误对象，作为响应 ``error`` 字段返回。"""

    code: str = Field(..., description="稳定错误码；调用方应按此字段分支")
    message: str = Field(..., description="面向人的错误摘要；不得作为程序分支条件")
    location: ErrorLocation = Field(
        default_factory=ErrorLocation, description="可定位到字段、节点、阶段或组件的位置"
    )
    suggestion: str = Field("", description="推荐处理方式；仅作用户提示")
    retryable: bool = Field(False, description="修正外部条件后是否适合重试")
    details: Dict[str, Any] = Field(
        default_factory=dict, description="可扩展诊断信息；消费者必须容忍未知键"
    )


class ApiErrorResponse(BaseModel):
    """The sole handled HTTP error envelope."""

    error: ApiError = Field(..., description="供后端和前端稳定消费的结构化错误对象")


class ModelGraphValidationRequest(BaseModel):
    graph: Dict[str, Any] = Field(
        ...,
        description="待校验的不可变 ModelGraph 快照；包含 graph_id、nodes、edges 和 outputs",
    )


class DatasetValidationRequest(BaseModel):
    """POST /datasets/validate request after external materialization."""

    contract_id: Literal[
        "timeseries-supervised-v1",
        "field-snapshots-v1",
        "annulus-field-pairs-v1",
        "temporal-field-surrogate-v1",
        "continuous-lti-v1",
        "rbf-interpolation-v1",
        "window-anomaly-v1",
        "grid-supervised-v1",
        "same-grid-temporal-v1",
        "offline-control-v1",
    ] = Field(..., description="数据集文件契约 ID；取值来自 contracts/dataset-contracts.json")
    artifact: Dict[str, Any] = Field(
        ...,
        description=(
            "外部后端已物化的不可变 ArtifactRef；必须含 artifact_id、uri，建议含 format、"
            "checksum。uri 只允许本地路径或 file URI"
        ),
    )
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "可选训练适配参数；时序可用 input_variables/output_variables/seq_len/stride/"
            "train_ratio/val_ratio/test_ratio，场数据可用 columns/component、n_rings/"
            "n_sectors/n_vars，FieldSurrogate 可用 seq_len，LTI 可用 component/order，"
            "CNN 规则网格可用 input_variables/output_variables/grid_height/grid_width。"
            "请传实际生产配置；省略窗口或阶次时报告会告警，valid 不代表相应适配已检查"
        ),
    )

    @field_validator("artifact")
    @classmethod
    def identifiable_artifact(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        # An unidentified request cannot produce a persistable validation report.
        if "id" in value:
            raise ValueError("artifact.id is unsupported; use artifact_id")
        artifact_id = value.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact.artifact_id must be a non-empty string")
        uri = value.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            raise ValueError("artifact.uri must be a non-empty string")
        return value


class DatasetContractCatalog(BaseModel):
    schema_version: str = Field(..., description="数据集契约目录版本")
    contracts: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="六类数据集契约；包含格式、消费者、端口、成员、最小规模和形状/顺序规则",
    )


class DatasetValidationFinding(BaseModel):
    code: str = Field(..., description="稳定问题码；调用方应按此字段分支")
    message: str = Field(..., description="面向人的问题说明")
    category: Literal["data_quality", "training_fit"] = Field(
        ..., description="数据本身质量或面向指定训练配置的适配问题"
    )
    field: str = Field("", description="问题对应的请求字段、列名或数组成员；无法定位时为空")
    severity: Literal["issue", "warning"] = Field(
        ..., description="issue 阻止使用；warning 不阻止但建议处理"
    )


class DatasetValidationResult(BaseModel):
    schema_version: str = Field(..., description="数据集预检报告 Schema 版本")
    validator_version: str = Field(..., description="执行预检的 DSNNML 校验器版本")
    validated_at: str = Field(..., description="校验完成时间，ISO 8601 UTC 时间")
    contract_id: str = Field(..., description="本次执行的数据集文件契约 ID")
    artifact_id: str = Field(..., description="调用方提供的不可变制品 ID")
    artifact_checksum: str = Field(
        "",
        description="服务对实际读取文件计算的 sha256 摘要；未完成摘要计算时为空",
    )
    valid: bool = Field(
        ...,
        description=(
            "本次已执行检查是否没有阻塞性 issue；warning 不影响该字段。"
            "须同时查看缺参告警，不能据此推断省略的训练适配检查已经通过"
        ),
    )
    findings: List[DatasetValidationFinding] = Field(
        default_factory=list, description="全部阻塞问题与非阻塞告警"
    )
    observed: Dict[str, Any] = Field(
        default_factory=dict, description="服务实际读取到的格式、大小、成员、列和形状摘要"
    )
    summary: Dict[str, int] = Field(
        default_factory=dict,
        description="阻塞项、告警及 data_quality/training_fit 分类数量",
    )


class CandidateParentIssue(BaseModel):
    code: str = Field(..., description="父模型提交前提不满足的稳定原因码")
    description_zh: str = Field(..., description="中文原因，不包含服务端文件路径")


class CandidateParentValidation(BaseModel):
    schema_version: str = Field(..., description="预检报告版本")
    job_id: str = Field(..., description="已检查的父任务")
    check_scope: Literal["submission_prerequisites"] = Field(..., description="仅检查候选提交前提，不加载权重张量")
    eligible: bool = Field(..., description="是否满足本次提交前提；不保证训练成功或新数据兼容")
    parent_eligibility: Literal["not_fully_evaluated"] = Field(..., description="完整父模型资格仍须执行待检查项")
    pending_checks: List[str] = Field(..., description="训练阶段必须继续执行的检查")
    observed_hashes: Dict[str, str] = Field(..., description="本次观察的 SHA-256；不是历史完整性证明或可复用授权令牌")
    issues: List[CandidateParentIssue] = Field(..., description="不满足项；不启动任务、不修改父制品")


class CheckpointNodeValidation(BaseModel):
    node_id: str = Field(..., description="原订单节点 ID")
    component: str = Field(..., description="算法组件名")
    status: Literal["not_checked", "not_found", "files_verified", "rejected"] = Field(..., description="未检查、未找到、文件通过或文件拒绝；不代表完整恢复资格")
    reason: str = Field(..., description="稳定机器原因码，不包含文件路径")
    description_zh: str = Field(..., description="本次节点检查结果的中文解释")


class CheckpointValidation(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="检查报告版本")
    job_id: str = Field(..., description="失败来源任务 ID")
    check_scope: Literal["direct_node_checkpoint_files"] = Field(..., description="仅原任务直接节点检查点文件，不递归搜索或加载张量")
    status: Literal["not_checked", "incomplete", "files_verified"] = Field(..., description="范围内检查进展；files_verified 不是可恢复训练保证")
    checkpoint_eligibility: Literal["not_fully_evaluated"] = Field(..., description="训练恢复资格仍需运行期检查")
    nodes: List[CheckpointNodeValidation] = Field(..., description="支持的训练节点逐项观察，可包含部分结果")
    pending_checks: List[str] = Field(..., description="仍需执行的指纹、训练状态和数据检查")
    excluded_scopes: List[str] = Field(..., description="本接口不覆盖的搜索候选、阶段复用和其他来源")
    issues: List[CandidateParentIssue] = Field(..., description="检查未完成的原因及中文提示")


class RetryValidation(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="重试受理预检版本")
    job_id: str = Field(..., description="失败来源任务 ID")
    check_scope: Literal["retry_admission"] = Field(..., description="仅共用重试受理准备，不读取或恢复检查点")
    eligible: bool = Field(..., description="当前是否可准备重试或重放既有请求，不代表可断点续训")
    checkpoint_eligibility: Literal["not_evaluated"] = Field(..., description="具体恢复点未检查")
    idempotent_replay: bool = Field(..., description="相同幂等请求是否已有任务；预检不创建或占用幂等键")
    existing_job_id: Optional[str] = Field(..., description="幂等重放时的既有任务 ID；新请求为 null，不预留任务 ID")
    resolved_device: Optional[str] = Field(..., description="新请求为准入设备，幂等重放为既有任务设备且不重新探测；失败为 null")
    checked: List[str] = Field(..., description="通过的受理检查；幂等重放不重复订单和设备检查")
    pending_checks: List[str] = Field(..., description="仍待执行的数据、检查点、运行兼容和资源检查")
    issues: List[CandidateParentIssue] = Field(..., description="稳定原因码及中文提示，不回显内部路径")


class CandidateAssessmentFileValidation(BaseModel):
    artifact_id: str = Field(..., description="已检查的评估数据制品 ID，不包含服务端文件路径")
    checksum: str = Field(..., description="已通过读前/读后验证的声明 SHA-256；不证明来源独立")
    test_samples: int = Field(..., ge=1, description="test/holdout 观测数；CNN 为网格样本，LSTM 为窗口步，Transformer 为整窗，GNN 为完整场样本；只检查结构")
    sample_unit: Literal["sample", "window_step", "window", "field_sample", "next_field_target"] = Field("sample", description="计数单位；LSTM 窗口步不是去重时间点，GNN 场样本不是节点数，同网格 next_field_target 表示窗口对应的唯一下一时刻完整场")
    test_windows: Optional[int] = Field(None, ge=1, description="LSTM/Transformer 独立测试窗口数；CNN 不适用")


class CandidateValidation(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="候选文件与配置预检报告版本")
    job_id: str = Field(..., description="父任务 ID，不创建候选任务")
    resolved_device: Optional[str] = Field(None, description="设备可用性检查通过后的规范设备名；未通过或未检查为 null，不代表容量足够或资源已预留")
    assessment_status: Literal["not_requested", "not_checked", "files_validated"] = Field(
        "not_requested", description="未请求评估、评估文件未全部通过、两份文件检查通过；不表示模型评估完成"
    )
    assessment_files: Dict[str, CandidateAssessmentFileValidation] = Field(
        default_factory=dict, description="已通过检查的 retention_data/adaptation_data，失败时可仅有部分结果"
    )
    check_scope: Literal["candidate_files_and_configuration"] = Field(..., description="检查配置、父快照权重/归一化及新增训练数据，不运行训练或 ONNX")
    eligible: bool = Field(..., description="本次文件与配置检查是否通过；不代表完整运行资格、精度达标或发布批准")
    checked: List[str] = Field(..., description="本次已通过的检查阶段；失败时可能仅完成部分检查")
    pending_checks: List[str] = Field(..., description="仍须检查的设备容量、实际运行、评估数据、来源独立性及发布审批")
    observed_hashes: Dict[str, str] = Field(..., description="本次读取的父制品与新数据 SHA-256；不是授权令牌，提交/训练会重新校验")
    issues: List[CandidateParentIssue] = Field(..., description="未通过原因；含稳定错误码和中文说明，不含内部路径")


class TrainingOperationCapability(BaseModel):
    operation: Literal["new_training", "retrain", "retry", "fine_tune"] = Field(..., description="用户操作；不同于图的 staged/joint 训练编排")
    name_zh: str = Field(..., description="中文入口名")
    description_zh: str = Field(..., description="操作的中文语义")
    status: Literal["conditional", "planned", "unsupported"] = Field(..., description="conditional 仍须预检；planned/unsupported 不可开放")
    endpoint: Optional[str] = Field(None, description="现有提交入口；null 表示不可提交")
    initialization: str = Field(..., description="初始化或恢复机制；规划入口不代表已实现")
    initialization_policies: List[str] = Field(default_factory=list, description="本入口当前可选初始化策略；服务级为候选集合，提交前须查询具体图；非新建入口为空")
    reason_code: str = Field(..., description="稳定限制原因码")
    reason_zh: str = Field(..., description="限制或待校验原因")
    editable_fields: List[str] = Field(..., description="本入口可提交的字段；类型与范围读取对应 OpenAPI 请求模型")
    frozen_fields: List[str] = Field(..., description="不得在本入口变更的配置或模型语义")
    requirements_zh: List[str] = Field(..., description="使用条件与尚未校验的限制")


class NodeRecoveryCapability(BaseModel):
    node_id: str = Field(..., description="图内节点 ID")
    component: str = Field(..., description="组件名，能力必须结合具体图执行路径解释")
    internal_progress_status: Literal["conditional", "unsupported", "not_evaluated", "not_applicable"] = Field(..., description="内部进度恢复声明；不是当前任务可恢复性")
    granularities: List[Literal["completed_epoch", "completed_batch", "completed_candidate", "candidate_epoch", "candidate_batch"]] = Field(..., description="本路径可能恢复的进度单位；空列表不授予任何粒度")
    description_zh: str = Field(..., description="适用条件或限制的中文解释")


class RecoveryCapabilities(BaseModel):
    scope: Literal["service", "graph"] = Field(..., description="服务级不列节点，图级按节点说明")
    checkpoint_eligibility: Literal["not_evaluated"] = Field(..., description="未读取并验证具体任务检查点，不代表可续训")
    nodes: List[NodeRecoveryCapability] = Field(..., description="已校验生产图的逐节点声明")
    stage_reuse: Literal["runtime_verification_required"] = Field(..., description="已完成阶段复用须单独验证，不能与 epoch/batch 续训混同")
    possible_outcomes: List[Literal["checkpoint_resume", "completed_stage_reuse", "reexecution", "recovery_rejected"]] = Field(..., description="重试可能结果，不保证某一项发生")
    requirements_zh: List[str] = Field(..., description="前后端必须保留的恢复边界说明")


class TrainingCapabilities(BaseModel):
    schema_version: str = Field(..., description="训练操作声明版本")
    scope: Literal["service", "graph"] = Field(..., description="全局规则或已通过生产形状检查的具体图")
    parent_eligibility: Literal["not_evaluated"] = Field(..., description="本声明未检查父任务、原生快照及数据资格，不代表可直接微调")
    modes: List[TrainingOperationCapability] = Field(..., description="四种训练操作能力")
    recovery: RecoveryCapabilities = Field(..., description="恢复粒度声明，不改变重试接口或授予任务恢复资格")


class ModelGraphValidationResult(BaseModel):
    valid: bool = Field(..., description="图结构和字段契约是否有效")
    training_capabilities: Optional[TrainingCapabilities] = Field(None, description="仅图可生产时返回；不替代具体父任务和制品校验")
    error_items: List[ApiError] = Field(
        default_factory=list, description="图结构错误的稳定错误对象列表"
    )
    execution_plan: Dict[str, Any] = Field(
        default_factory=dict, description="校验通过后生成的阶段执行计划；无效图可能为空"
    )
    production_ready: bool = Field(
        False, description="当前算法服务是否可按该图正式生产；与 valid 分开判断"
    )
    execution_shape: str = Field("", description="算法服务识别出的生产执行形状；未知或无效时为空")
    readiness_error_items: List[ApiError] = Field(
        default_factory=list, description="阻止正式生产的稳定错误对象列表"
    )
    delivery_capability: Dict[str, Any] = Field(
        default_factory=dict,
        description="该图可请求、可下载、可部署及规划中的交付格式能力快照",
    )


class ComponentPortCapability(BaseModel):
    name: str = Field(..., description="端口名；与 ModelGraph 节点及边中的端口名完全一致")
    data_kind: str = Field(
        ...,
        description="端口语义：dataset | stage_output | model | delivery",
    )
    required: bool = Field(True, description="该使用契约下是否必须绑定此端口")
    artifact_formats: List[str] = Field(
        default_factory=list,
        description="该端口接受或产生的制品格式/MIME；不是最终交付能力",
    )
    description: str = Field("", description="面向对接人员的端口用途说明")


class ComponentNodeContractCapability(BaseModel):
    contract_id: str = Field(
        ...,
        description="组件内稳定的使用契约 ID；创建节点时应与配方场景一起保存",
    )
    description: str = Field("", description="该用法与其他用法的区别")
    execution_shapes: List[str] = Field(
        default_factory=list,
        description="算法服务支持此节点契约的生产执行形状",
    )
    recipe_ids: List[str] = Field(
        default_factory=list,
        description="使用该契约的内置示例配方 graph_id",
    )
    input_ports: List[ComponentPortCapability] = Field(
        default_factory=list,
        description="此用法的输入端口；不能从 export_formats 推导",
    )
    output_ports: List[ComponentPortCapability] = Field(
        default_factory=list,
        description="此用法的输出端口；不能从 export_formats 推导",
    )
    parameter_names: List[str] = Field(
        default_factory=list,
        description="该用法可使用的参数名；详细类型与默认值见 parameter_schema",
    )


class ComponentCapabilityItem(BaseModel):
    component: str = Field(..., description="算法服务稳定组件标识")
    display_name: str = Field(..., description="面向用户的组件名称")
    kind: str = Field(..., description="组件类别，对应 ModelGraph 节点 kind")
    status: str = Field(
        ...,
        description="production 可正式生产；library 仅代码存在；planned 尚未实现",
    )
    trainable: bool = Field(False, description="是否包含可训练参数")
    training_only: bool = Field(False, description="是否只在训练阶段生效、不能独立推理")
    export_formats: List[str] = Field(
        default_factory=list,
        description="当前可交付格式；是模型/订单交付能力，不是节点输出端口",
    )
    planned_formats: List[str] = Field(
        default_factory=list,
        description="规划中的交付格式；不得据此开放下载或发布",
    )
    readiness_checks: List[str] = Field(
        default_factory=list,
        description="交付前需要额外通过的就绪检查",
    )
    parameter_schema: Dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema 参数对象；参数及已有嵌套字段含 description_zh 中文展示说明，保留 description；校验使用类型和约束字段，不解析说明文本",
    )
    default_parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="组件级参数默认值；具体用法只取 node_contracts.parameter_names 中的键",
    )
    node_contracts_complete: bool = Field(
        True,
        description="是否已声明全部受支持节点用法；false 时不得自动创建或连线",
    )
    node_contracts: List[ComponentNodeContractCapability] = Field(
        default_factory=list,
        description="按使用场景区分的端口与参数契约；同一组件可有多项",
    )
    description: str = Field("", description="组件职责、限制或组合语义说明")


class ComponentCatalog(BaseModel):
    schema_version: str = Field(
        ...,
        description="组件能力目录 Schema 版本；2.0 删除旧 parameters 类型映射，参数定义只读取 parameter_schema",
    )
    components: List[ComponentCapabilityItem] = Field(
        ...,
        description="组件能力目录；JSON 对象和数组不得在平台层二次字符串化",
    )


class TrainingParameterCatalog(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="训练参数聚合目录版本，不是模型或组件目录版本")
    validation_scope: Literal["declarative_only"] = Field(..., description="仅声明式表单约束；未执行图、文件、跨字段或运行资格校验")
    training_capabilities: TrainingCapabilities = Field(..., description="同源服务级训练入口声明，不代表具体模型图或父模型已通过检查")
    request_schemas: Dict[str, Optional[Dict[str, Any]]] = Field(
        ..., description="按 operation 索引的独立请求 JSON Schema，含本地 $defs；未实现入口为 null。每份 Schema 须单独解析，不能合并 $defs"
    )
    component_catalog: ComponentCatalog = Field(..., description="与组件目录接口同源；含参数定义、中文解释、默认值及节点使用合同，不表示任意组合可训练")
    validation_notes_zh: List[str] = Field(..., description="前端建表单与校验时必须保留的语义边界")


class AcceptanceCriterionSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    criterion_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="生产单内唯一且随快照冻结的验收规则 ID",
    )
    metric: str = Field(..., description="来自验收指标能力目录的稳定指标名")
    operator: Literal["gte", "lte"] = Field(..., description="显式比较方向，必须与指标目录一致")
    threshold: float = Field(..., strict=True, allow_inf_nan=False, description="有限数值阈值；拒绝布尔值、字符串及 NaN/Infinity")
    scope: str = Field(
        ...,
        description="end_to_end 或 output.<variable>；至少一个端到端规则必须为必选",
    )
    unit: str = Field(
        ...,
        min_length=1,
        description="显式单位；物理量单位须匹配 ArtifactRef.metadata.variable_units",
    )
    required: bool = Field(True, strict=True, description="必选规则失败会阻止发布；可选规则失败仅形成告警")


class CandidateAssessmentSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    retention_data: Dict[str, Any] = Field(
        ...,
        description="旧场景固定 test/holdout 评估引用；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；必须有 SHA-256、metadata.dataset_version 和对应变量顺序，GNN 另需 topology，同网格时序场另需有序 point_ids/field_variables",
    )
    adaptation_data: Dict[str, Any] = Field(
        ...,
        description="新场景评估 ArtifactRef；同样仅 test 切分；父子模型使用同一数据，不参与选优，不自动发布",
    )


class IncrementalCandidateSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    artifact: Dict[str, Any] = Field(
        ...,
        description="新增训练 ArtifactRef；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，固定 POD/GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；须满足对应摘要、版本和有序轴元数据合同；GNN 另需 topology，可选场 PINN 的规则冻结且父快照须有证明；同网格时序场冻结父 POD/归一化/窗口/采样间隔；实际训练数据须不同，来源隔离由数据方负责",
    )
    assessment: Optional[CandidateAssessmentSubmit] = Field(
        None, description="可选训练后父子对比；省略不评估旧场景退化；数据来源独立性由平台审核"
    )
    reason: str = Field(
        ..., min_length=1, max_length=1000, description="增量候选训练原因；不代表发布批准"
    )
    epochs: int = Field(
        2, strict=True, ge=1, le=256, description="候选的新训练总轮次，不是父任务追加轮次"
    )
    batch_size: int = Field(16, strict=True, ge=1, le=1024, description="候选训练批量大小")
    lr: float = Field(0.0001, gt=0, le=1, description="新优化器学习率；CNN/Transformer/GNN/同网格 POD-LSTM 使用 Adam，独立 LSTM 使用 AdamW")
    seed: int = Field(42, strict=True, ge=0, lt=2**32, description="候选训练随机种子")
    device: Optional[str] = Field(None, description="省略沿用父任务设备；cuda 不可用时不自动降级")
    idempotency_key: Optional[str] = Field(
        None, max_length=128, description="复用现有生产单幂等语义"
    )


class DeliveryOptions(BaseModel):
    """交付选项不得覆盖节点训练参数。"""

    model_config = {"extra": "forbid"}
    onnx_simplify: bool = Field(True, strict=True, description="是否执行支持路径的 ONNX 图简化")
    fmu_readiness_check: bool = Field(
        True, strict=True, description="是否执行支持路径的 FMU 模拟就绪检查；不代表生成 FMU"
    )


class ProductionOrderSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    initialization_policy: Literal["runtime_policy", "fresh"] = Field(
        "runtime_policy", description="初始化策略：runtime_policy 保持路径自身的已校验恢复策略；fresh 按新生产单隔离旧权重/阶段，同单失败重试仍可恢复。部分路径及微调暂不支持 fresh。"
    )
    delivery_options: DeliveryOptions = Field(
        default_factory=DeliveryOptions, description="交付选项，不含训练参数"
    )
    name: str = Field(..., description="生产单显示名称")
    recipe_snapshot: Dict[str, Any] = Field(
        ...,
        description="提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改",
    )
    data_bindings: Dict[str, Any] = Field(
        default_factory=dict,
        description=("数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。"),
    )
    acceptance_criteria: List[AcceptanceCriterionSubmit] = Field(
        default_factory=list,
        description=(
            "验收规则快照：仅接受 v2 规则数组；省略或 [] 表示未申请验收且不可发布。"
            "非空时至少一条必选 end_to_end 规则；不接受旧对象或 null"
        ),
    )
    created_by: str = Field("", description="外部平台提交人标识；用于审计，不用于算法计算")
    order_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="可选指定生产单 ID；仅允许字母、数字、点、下划线和连字符",
    )
    device: str = Field(
        "cpu",
        description="目标训练设备：cpu | gpu（cuda:0 别名）| cuda | cuda:N",
    )
    requested_delivery_format: Optional[str] = Field(
        None,
        description=(
            "要求本次运行必须产生的交付格式：onnx | bundle | fmu；真实 .fmu 未生成前 fmu 会被拒绝。"
        ),
    )
    idempotency_key: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="客户端提交幂等键；同一键必须始终携带完全相同的请求快照",
    )


_RETRAIN_INHERITED_FIELDS = ("name", "recipe_snapshot", "data_bindings", "acceptance_criteria", "delivery_options", "device")


def _retrain_request_schema(schema):
    # None is an internal omission sentinel, not a valid submitted value.
    for name in _RETRAIN_INHERITED_FIELDS:
        field = schema["properties"][name]
        alternatives = [item for item in field.pop("anyOf") if item.get("type") != "null"]
        field.update(alternatives[0] if len(alternatives) == 1 else {"anyOf": alternatives})
        field.pop("default", None)


class RetrainRequest(ProductionOrderSubmit):
    """Omitted configuration fields inherit; supplied objects replace in full."""

    model_config = {"extra": "forbid", "json_schema_extra": _retrain_request_schema}

    name: Optional[str] = Field(None, description="新生产单名称；省略时生成重训名称，显式 null 不接受")
    recipe_snapshot: Optional[Dict[str, Any]] = Field(None, description="完整替换配方；省略复制原配方并移除 CNN/LSTM/Transformer/GNN incremental，GNN 另移除候选专用 batch_size/seed；显式配方不自动删除设置")
    data_bindings: Optional[Dict[str, Any]] = Field(None, description="完整替换数据绑定；省略复制原绑定，不做字典深层合并")
    acceptance_criteria: Optional[List[AcceptanceCriterionSubmit]] = Field(None, description="完整替换验收数组；省略继承，[] 清空，null 不接受")
    delivery_options: Optional[DeliveryOptions] = Field(None, description="完整替换交付选项；省略继承，提供对象时应用其自身默认值")
    device: Optional[str] = Field(None, description="新训练设备；省略沿用配置来源任务设备，仍须当前设备准入")
    initialization_policy: Literal["fresh"] = Field("fresh", description="重训固定 fresh，不继承来源任务权重或恢复状态；本新单自己的失败重试仍可恢复")

    @field_validator(*_RETRAIN_INHERITED_FIELDS)
    @classmethod
    def reject_explicit_null(cls, value):
        if value is None:
            raise ValueError("省略表示继承；此字段不接受显式 null。")
        return value


class ProductionOrderRef(BaseModel):
    order_id: str = Field(..., description="生产单 ID")
    job_id: str = Field(..., description="生产单创建或复用的算法运行 ID")
    status: str = Field(..., description="关联运行的当前状态，提交后通常为 pending")
    idempotent_replay: bool = Field(
        False, description="是否命中既有幂等结果；true 表示没有新建生产单或运行"
    )
    delivery_capability: Dict[str, Any] = Field(
        default_factory=dict,
        description="提交时核定的交付能力；运行完成后仍应按实际 available_formats 门禁",
    )


class ProductionOrderList(BaseModel):
    orders: List[Dict[str, Any]] = Field(
        ...,
        description="生产单快照列表；条目字段可扩展，外部平台应按 order_id 建立业务映射",
    )
