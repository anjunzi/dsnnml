# dsnnml/service/schemas.py
"""服务层 HTTP 入出参（pydantic）。

只描述「线缆上的形状」，不含业务逻辑；业务状态由 JobManager 持有，
训练产物（events.jsonl / card.json）按文件契约原样配信。
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

# 注意：pydantic 运行时求值注解——Python 3.8 兼容必须用 typing.Dict/List（builtin 泛型 3.9+）
from pydantic import BaseModel, Field, field_validator


class JobSubmit(BaseModel):
    """POST /jobs 请求体。config_path 指向后端落盘的科目配置 YAML。"""

    config_path: str = Field(..., description="科目配置 YAML 路径（后端交付）")
    shared_defaults_path: Optional[str] = Field(
        None, description="shared_defaults.yaml 路径；缺省用仓库内置"
    )
    device: str = Field(
        "cpu",
        description="训练设备：cpu | gpu（cuda:0 别名）| cuda | cuda:N；提交前校验可用性",
    )
    job_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="可选指定 job_id；仅允许字母、数字、点、下划线和连字符",
    )
    overrides: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "临时覆写（无需改 YAML）。白名单：epochs/seq_len/stride/batch_size/"
            "source_path/export_onnx/simplify"
        ),
    )


class JobRef(BaseModel):
    """POST /jobs 立即返回（学习尚在后台）。"""

    job_id: str = Field(..., description="算法运行 ID；后续状态、事件和产物接口均使用该 ID")
    status: str = Field(..., description="提交后的初始状态，通常为 pending")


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
    subject_id: str = Field("", description="旧接口的科目 ID；统一生产单可能为空")
    order_id: str = Field("", description="关联生产单 ID；旧 /jobs 提交可能为空")
    order_name: str = Field("", description="提交时冻结的生产单名称")
    device: str = Field(
        "cpu",
        description="规范化后的目标训练设备：cpu 或 cuda:N",
    )
    config_path: str = Field(
        "", description="旧 YAML 兼容路径；外部平台不得展示、解析或据此扫描目录"
    )
    shared_defaults_path: str = Field(
        "", description="算法默认配置来源；仅供兼容审计，外部平台不得解析"
    )
    overrides: Dict[str, Any] = Field(
        default_factory=dict, description="本次运行实际接收的白名单临时覆写"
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
    """HTTP error envelope; ``detail`` remains for legacy clients."""

    detail: Any = Field(..., description="兼容 FastAPI 客户端的旧错误字段")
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
        # An unidentified request cannot produce a persistable validation
        # report. Keep ArtifactRef's legacy id alias without coercing objects.
        artifact_id = value.get("artifact_id") or value.get("id")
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


class ModelGraphValidationResult(BaseModel):
    valid: bool = Field(..., description="图结构和字段契约是否有效")
    errors: List[str] = Field(
        default_factory=list, description="兼容文本错误列表；新客户端应优先读取 error_items"
    )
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
    requires_legacy_config: Optional[bool] = Field(
        None,
        description="是否必须提供旧 config_path；无法判定时为 null，完整图原生形状为 false",
    )
    readiness_errors: List[str] = Field(
        default_factory=list,
        description="兼容文本生产就绪问题；新客户端应优先读取 readiness_error_items",
    )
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
    parameters: Dict[str, str] = Field(
        default_factory=dict,
        description="兼容旧客户端的参数名到类型标签映射；新客户端使用 parameter_schema",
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
        description="组件能力目录 Schema 版本；新增兼容字段提升次版本",
    )
    components: List[ComponentCapabilityItem] = Field(
        ...,
        description="组件能力目录；JSON 对象和数组不得在平台层二次字符串化",
    )


class AcceptanceCriterionSubmit(BaseModel):
    criterion_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="生产单内唯一且随快照冻结的验收规则 ID",
    )
    metric: str = Field(..., description="来自验收指标能力目录的稳定指标名")
    operator: Literal["gte", "lte"] = Field(..., description="显式比较方向，必须与指标目录一致")
    threshold: float = Field(..., description="有限数值阈值；NaN/Infinity 会被拒绝")
    scope: str = Field(
        ...,
        description="end_to_end 或 output.<variable>；至少一个端到端规则必须为必选",
    )
    unit: str = Field(
        ...,
        min_length=1,
        description="显式单位；物理量单位须匹配 ArtifactRef.metadata.variable_units",
    )
    required: bool = Field(True, description="必选规则失败会阻止发布；可选规则失败仅形成告警")


class CandidateAssessmentSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    retention_data: Dict[str, Any] = Field(..., description="旧场景评估 ArtifactRef；grid-supervised-v1，仅 test 切分；SHA-256 与 metadata.dataset_version/input_variables/output_variables 必填")
    adaptation_data: Dict[str, Any] = Field(..., description="新场景评估 ArtifactRef；同样仅 test 切分；父子模型使用同一数据，不参与选优，不自动发布")


class IncrementalCandidateSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    artifact: Dict[str, Any] = Field(..., description="新增 grid-supervised-v1 数据 ArtifactRef；必须与父数据摘要不同，来源隔离由数据方负责")
    assessment: Optional[CandidateAssessmentSubmit] = Field(None, description="可选训练后父子对比；省略不评估旧场景退化；数据来源独立性由平台审核")
    reason: str = Field(..., min_length=1, max_length=1000, description="增量候选训练原因；不代表发布批准")
    epochs: int = Field(2, strict=True, ge=1, le=256, description="候选的新训练总轮次，不是父任务追加轮次")
    batch_size: int = Field(16, strict=True, ge=1, le=1024, description="候选训练批量大小")
    lr: float = Field(.0001, gt=0, le=1, description="新 Adam 优化器学习率")
    seed: int = Field(42, strict=True, ge=0, lt=2**32, description="候选训练随机种子")
    device: Optional[str] = Field(None, description="省略沿用父任务设备；cuda 不可用时不自动降级")
    idempotency_key: Optional[str] = Field(None, max_length=128, description="复用现有生产单幂等语义")


class ProductionOrderSubmit(BaseModel):
    name: str = Field(..., description="生产单显示名称")
    recipe_snapshot: Dict[str, Any] = Field(
        ...,
        description="提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改",
    )
    config_path: Optional[str] = Field(
        None,
        description=(
            "旧执行兼容桥；仅参数或端口不完整的存量图需要。完整 LSTM/PINN、显式 "
            "POD→GNN→Decoder、独立降维/ROM/RBF 和固定 FieldSurrogate 均应省略。"
        ),
    )
    data_bindings: Dict[str, Any] = Field(
        default_factory=dict,
        description=("数据端口绑定：键为 node_id.port，值为 ArtifactRef；旧别名字符串仅为兼容。"),
    )
    acceptance_criteria: Union[  # noqa: UP007 - Pydantic evaluates this on Python 3.8
        Dict[str, float], List[AcceptanceCriterionSubmit]
    ] = Field(
        default_factory=dict,
        description=(
            "验收规则快照：兼容 v1 指标到阈值对象；新接入使用 v2 规则数组，"
            "显式声明 criterion_id、方向、作用域、单位和是否必选"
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
    shared_defaults_path: Optional[str] = Field(
        None, description="旧共享默认配置路径；通常省略并使用算法服务内置值"
    )
    device: str = Field(
        "cpu",
        description="目标训练设备：cpu | gpu（cuda:0 别名）| cuda | cuda:N",
    )
    overrides: Dict[str, Any] = Field(
        default_factory=dict,
        description="一次运行的白名单参数覆写；不会修改 recipe_snapshot",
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
