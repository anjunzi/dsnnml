# dsnnml/service/schemas.py
"""服务层 HTTP 入出参（pydantic）。

只描述「线缆上的形状」，不含业务逻辑；业务状态由 JobManager 持有，
训练产物（events.jsonl / card.json）按文件契约原样配信。
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Literal, Optional, Union

# Retain existing annotation spelling while moving the runtime to Python 3.8.
from pydantic import BaseModel, Field, field_validator, model_validator

from dsnnml.service.cnn_control_schemas import CNNTrainingControl
from dsnnml.service.onnx_import_schemas import OnnxInitializationSource
from dsnnml.service.pod_identification_inspection import IdentificationInspectionReport
from dsnnml.service.pod_projection_inspection import ProjectionInspectionReport


class JobRetryRequest(BaseModel):
    """POST /jobs/{id}/retry 请求体；不接受参数变更。"""

    model_config = {"extra": "forbid"}

    idempotency_key: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="同一来源任务的客户端重试键；受控CNN恢复必填非空键，相同请求只创建一个新运行，重放仅返回已有运行、不重新派发",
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


class JobRestartRequest(BaseModel):
    """Joint无进度失败的显式重启；与原样retry不同，不允许改训练参数。"""

    model_config = {"extra": "forbid"}
    mode: Literal["from_parent"] = Field(..., description="必须显式选择from_parent：从原订单固定的模型父权重重新开始候选训练，不恢复失败Run进度，不随机重建POD")
    idempotency_key: str = Field(..., min_length=1, max_length=128, description="必填来源Run内重启幂等键；同键同请求只创建一个新订单/Run，重放始终返回该初始Run")
    reason: str = Field(..., min_length=1, max_length=500, description="必填重启原因，保留原失败记录；不得由前端自动确认重启")

    @field_validator("idempotency_key", "reason")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("重启原因和幂等键不得为空白")
        return value


class JobRestartDetails(BaseModel):
    mode: Literal["from_parent"] = Field(..., description="从固定模型父重新开始候选训练，不是checkpoint恢复")
    source_job_id: str = Field(..., description="本次显式重启参考的无进度失败Run，不是模型父或优化器恢复来源")
    source_order_id: str = Field(..., description="保留不变的原失败订单ID；重启创建另一张订单")
    reason: str = Field(..., description="用户明确提供的重启原因")


class JobRestartRef(BaseModel):
    job_id: str = Field(..., description="重启创建的初始Run；幂等重放不返回后续retry Run")
    order_id: str = Field(..., description="新订单ID；配方、父模型、数据、预算和交付选项保持原订单内容")
    status: str = Field(..., description="当前Run状态；202不代表训练成功")
    restart: JobRestartDetails = Field(..., description="显式重启来源与原因；新Run的source_job_id为空，attempt为1")
    idempotent_replay: bool = Field(..., description="是否仅重放原结果；true不再次派发训练")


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
    cancel_requested: Optional[bool] = Field(None, description="TPE持久化取消请求是否已记录；不代表进程已停止或Run已取消，仍须查询status；非TPE响应省略此字段")


class RunOwnerObservation(BaseModel):
    scope: Literal["local_tpe_owner"] = Field(..., description="仅为当前算法服务进程的TPE所有者观察，不是跨实例存活证明")
    observed_status: str = Field(..., description="本次观察时的仓库Run状态；与外层status分次读取，可能因并发完成而不同")
    owner_active: bool = Field(..., description="本机存在未结束Future及取消token；不保证子进程存活，false也不证明子进程已停止")
    cancel_request_status: Literal["absent", "recorded", "unreadable"] = Field(..., description="取消请求证据：未记录、有效已记录、无法可靠读取；不可读不等于没有请求")
    cancel_requested: Optional[bool] = Field(..., description="已记录取消意图为true，未记录为false，证据不可读为null；不代表已取消")
    coordination_required: bool = Field(..., description="非终态无本机所有者或请求证据不可读时为true；需所有者协调，不授权自动重跑或修改状态")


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


class S3PublicationReceipt(BaseModel):
    uri: str = Field(..., description="输出对象固定版本S3地址，带versionId；不是下载签名或访问凭据")
    size_bytes: int = Field(..., gt=0, description="固定版本对象的实际字节数")
    checksum: str = Field(..., description="完整对象SHA-256摘要，格式sha256:加64位小写十六进制")


class S3PublicationStatus(BaseModel):
    contract: str = Field(..., description="固定为s3-service-publication-v1；算法输出存储回执合同")
    qualification: str = Field(..., description="固定为storage_receipt_only；不代表业务精度通过、模型资产登记或生产批准")
    status: str = Field(..., description="preparing准备意图、pending等待发布结算、succeeded已回读并结算、failed失败、canceled取消；任务排队/运行仍看Run.status")
    source_run_id: str = Field(..., description="最初冻结模型与模型卡的Run；仅发布重试仍引用该来源，不复制或重导出")
    publication_only: bool = Field(..., description="是否为新Run仅发布恢复；true不训练、不重导出、不重新生成模型卡")
    objects: Dict[str, S3PublicationReceipt] = Field(default_factory=dict, description="已持久登记的固定版本对象：基础交付含model、model_card、manifest；已支持的场模型与时序组合交付另含inference_metadata推理说明。失败时可为部分回执，不表示整体发布成功")


class JobInfo(BaseModel):
    """GET /jobs/{id} 状态详情。"""

    job_id: str = Field(..., description="算法运行 ID")
    publication: Optional[S3PublicationStatus] = Field(None, description="维护者配置的S3输出交付状态；未启用为null，独立于acceptance精度验收，不返回内部意图或停止证明")
    runtime_observation: Optional[RunOwnerObservation] = Field(None, description="TPE只读本机所有者观察；其它执行合同为null，不写入Run、状态副本或账单")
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
        default_factory=dict, description="运行诊断摘要（保留内部恢复数值），不是跨量纲综合精度；精度展示读取模型卡evaluation.per_variable。字段可扩展，消费者必须容忍未知键"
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
    restart: Optional[JobRestartDetails] = Field(None, description="Joint显式无进度重启来源；非重启为null。自身后续retry保留该来源，但恢复仅读取source_job_id指定的同单失败Run")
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


class S3Routes(BaseModel):
    input_mode: Literal["disabled", "prepared", "dynamic_versioned"] = Field(..., description="禁用、维护者预备或固定版本动态读取")
    dynamic_contracts: Dict[str, str] = Field(default_factory=dict, description="动态读取的预置组件与合同；GNNTopologyModel 代表预置 POD→GNN→PODDecoder")
    preset_publication: List[str] = Field(default_factory=list, description="v9 发布配置启用的预置路径，不表示已连接或精度达标")
    cuda_s3: bool = Field(False, description="本机 CUDA 可用，且存在动态输入与 v9 发布交集；具体订单以统一预检为准")
    max_cache_bytes: int = Field(0, description="动态输入私有缓存总配额，0 表示未开启动态模式")
    max_input_bytes: int = Field(0, description="单个输入对象字节上限，0 表示未配置")
    max_publication_bytes: int = Field(0, description="一次发布字节上限，0 表示未配置")


class ComputeDeviceCatalog(BaseModel):
    s3_routes: Optional[S3Routes] = Field(None, description="仅披露存储能力和配额，不提供地址、凭据或授权")
    schema_version: str = Field(..., description="计算设备能力目录 Schema 版本")
    default_device: str = Field("cpu", description="未指定设备时使用的默认值")
    accepted_values: List[str] = Field(..., description="device 请求字段接受的格式")
    torch_version: str = Field(..., description="当前算法运行时 PyTorch 版本")
    cuda_compiled: bool = Field(..., description="PyTorch 是否包含 CUDA 支持")
    cuda_runtime_version: str = Field("", description="PyTorch 编译使用的 CUDA 运行时版本")
    cuda_available: bool = Field(..., description="当前进程是否至少有一块可用 CUDA GPU")
    cuda_device_count: int = Field(..., description="当前可见 CUDA 设备数量")
    cuda_unavailable_reason: str = Field("", description="CUDA 不可用原因；可用时为空")
    onnxruntime_providers: List[str] = Field(default_factory=list,
        description="当前进程 ONNX Runtime 声明的执行提供器，探测失败为空。与 PyTorch 训练设备独立；出现 CUDAExecutionProvider 也不证明模型已在 GPU 上运行，须核对推理 SDK 的实际算子。")
    gpu_accelerated_execution_shapes: List[str] = Field(
        ..., description="当前真正使用 GPU 训练的生产执行形状"
    )
    gpu_accelerated_components: List[str] = Field(
        ..., description="可在 GPU 生产形状中执行的算法组件"
    )
    devices: List[ComputeDeviceInfo] = Field(..., description="可见 CPU/CUDA 设备明细")


class AcceptanceMetricCapability(BaseModel):
    requires_metric_validity: bool = Field(..., description="是否要求同一评估报告提供机器可读的指标有效性证据；不能由前端自行声明合格")
    description_zh: str = Field(..., description="该指标验收资格的中文说明")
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
        "window-anomaly-search-v1",
        "grid-supervised-v1",
        "same-grid-temporal-v1",
        "offline-control-v1",
        "cnn-grid-sequence-v1",
        "modal-supervision-npz-v1",
        "pod-continuous-source-v1",
        "pod-fixed-basis-v1",
        "pod-projection-trajectory-v1",
        "pod-identification-basis-v1",
        "pod-identification-trajectory-v1",
        "cifar100-train-subset-v1",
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
            "CNN规则网格使用input_variables/output_variables；二维H/W，一维grid_length，三维D/H/W；一维/三维须提供匹配component_definition。"
            "window-anomaly-search-v1可传完整Transformer参数及hpo，共享实际候选规划校验；省略hpo仅校验数据并告警，不表示搜索配置有效。"
            "CNN→LSTM使用完整graph.metadata.cnn_temporal_data，包含input_variables/target_variables、空间轴、sequence_length和sample_period_seconds。"
            "五类专用POD文件只支持sample_period_seconds；轨迹必须提供，源/基底可省略。POD单文件有效不证明整单准入或数值资格。"
            "cifar100-train-subset-v1仅校验文件，不接收训练参数，不授生产资格。"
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
        description="数据集契约目录；包含格式、消费者、端口、成员、最小规模和形状/顺序规则",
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


class SACCandidateParameters(BaseModel):
    model_config = {"extra": "forbid"}
    checkpoint_interval_steps: Optional[int] = Field(None, strict=True, ge=0,
        description="完整交互步保存间隔；省略/null沿父，父未设置按0；0完整回合，正值每N个完整模拟转移与所需优化后及回合尾保存。仅CPU，重试不可改。")
    episodes: int = Field(..., strict=True, ge=1, le=256, description="本次新训练回合数，不追加父进度；与horizon乘积不得超过10000")
    horizon: int = Field(..., strict=True, ge=1, le=256, description="每回合最大交互步数")
    batch_size: int = Field(..., strict=True, ge=1, le=256, description="每次更新采样数，不得超过总交互预算")
    lr: float = Field(..., strict=True, gt=0, lt=1, allow_inf_nan=False, description="新优化器学习率，不继承父优化器状态")
    seed: int = Field(..., strict=True, ge=0, le=4294967295, description="新随机种子，重建回放与随机序列")


class SACCandidateValidationRequest(BaseModel):
    """Read-only SAC preview, not a candidate creation request."""

    model_config = {"extra": "forbid"}
    schema_version: Literal["1.0"] = Field(..., description="SAC候选预检请求版本")
    environment: Dict[str, Any] = Field(..., description="新offline-control-v1本地ArtifactRef，含checksum和metadata.control_semantics；不下载远程文件")
    parameters: SACCandidateParameters = Field(..., description="五项均须显式提供；预置hidden或自定义结构、gamma/tau仅取权威父配置，不允许覆盖或转换架构类别")


class SACCandidateSubmit(SACCandidateValidationRequest):
    idempotency_key: str = Field(..., strict=True, min_length=1, max_length=128,
        description="必填，同一父Run下的提交幂等键；同键同请求不重复训练，不得包含首尾空白或控制字符")

    @field_validator("idempotency_key")
    @classmethod
    def validate_key(cls, value):
        if value.strip() != value or any(ord(c) < 32 for c in value):
            raise ValueError("idempotency_key must not contain boundary whitespace or control characters")
        return value


class CandidateParentIssue(BaseModel):
    code: str = Field(..., description="父模型提交前提不满足的稳定原因码")
    description_zh: str = Field(..., description="中文原因，不包含服务端文件路径")


class CandidateParentValidation(BaseModel):
    schema_version: str = Field(..., description="预检报告版本")
    job_id: str = Field(..., description="已检查的父任务")
    check_scope: Literal["submission_prerequisites", "sac_parent_numerical"] = Field(..., description="submission_prerequisites仅检查文件/配置不加载张量；sac_parent_numerical在限时隔离进程检查SAC父环境及选优权重，不训练或执行ONNX")
    eligible: bool = Field(..., description="是否通过check_scope指定的本次检查；不代表提交已开放，不保证训练成功、执行环境或新数据兼容")
    submission_status: Literal["not_evaluated", "not_available", "conditional"] = Field(
        "not_evaluated", description="提交能力独立于本次检查；受支持运行模式的Joint/SAC父可为conditional，仍需新数据/运行环境及提交重验；SAC仅默认thread+默认节点spawn。不支持模式为not_available，即使eligible=true也不可提交"
    )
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
    check_scope: Literal["retry_admission"] = Field(..., description="重试受理准备；Joint核对完整epoch文件；SAC候选做限时父数值/数据/运行预检；受控HPO监督恢复核对来源文件并隔离检查数值状态，不执行恢复或创建任务")
    eligible: bool = Field(..., description="当前是否可准备重试或重放既有请求，不代表可断点续训")
    checkpoint_eligibility: Literal["not_evaluated", "not_fully_evaluated"] = Field(..., description="not_evaluated表示未检查；专项检查通过后为not_fully_evaluated，具体已查项见checked；HPO或受控CNN可检查张量/优化器/RNG及资格，但实际恢复和执行环境仍须执行期重验，预检不授予执行许可")
    idempotent_replay: bool = Field(..., description="相同幂等请求是否已有任务；预检不创建或占用幂等键")
    existing_job_id: Optional[str] = Field(..., description="幂等重放时的既有任务 ID；新请求为 null，不预留任务 ID")
    resolved_device: Optional[str] = Field(..., description="新请求为准入设备，幂等重放为既有任务设备且不重新探测；失败为 null")
    checked: List[str] = Field(..., description="通过的受理检查；POD新重试核对逐代Run/订单及启动/停止证据，确未调用者须有同库事务关闭的原许可，提交事务及执行前仍复验；普通幂等重放不重新派发。Joint仍重验父/来源/epoch文件；Transformer搜索公开门禁关闭期间仅观察状态/根订单/持久预算，不代表检查点或恢复许可")
    pending_checks: List[str] = Field(..., description="仍待执行的数据、检查点、运行兼容和资源检查")
    issues: List[CandidateParentIssue] = Field(..., description="稳定原因码及中文提示，不回显内部路径")


class RestartValidation(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="显式重启预检版本")
    job_id: str = Field(..., description="原无进度失败Run")
    check_scope: Literal["restart_from_parent_admission"] = Field(..., description="只读受理/文件检查；不加载模型、不预留任务、不训练")
    eligible: bool = Field(..., description="本次文件和身份检查通过；提交仍重新做父/数据数值预检，不保证训练成功")
    idempotent_replay: bool = Field(..., description="同键同请求是否已有重启Run")
    existing_job_id: Optional[str] = Field(..., description="已有初始重启Run ID；未创建为null")
    checked: List[str] = Field(..., description="已通过的检查范围")
    pending_checks: List[str] = Field(..., description="仍需检查父数值、数据、容量及训练质量")
    issues: List[CandidateParentIssue] = Field(..., description="中文阻断原因；不回显内部文件路径")


class CandidateAssessmentFileValidation(BaseModel):
    artifact_id: str = Field(..., description="已检查的评估数据制品 ID，不包含服务端文件路径")
    checksum: str = Field(..., description="已通过读前/读后验证的声明 SHA-256；不证明来源独立")
    test_samples: int = Field(..., ge=1, description="test/holdout 观测数；CNN 为网格样本，LSTM/FieldSurrogate 为窗口步，Transformer 为整窗，GNN 为完整场样本；只检查结构")
    sample_unit: Literal["sample", "window_step", "window", "field_sample", "next_field_target"] = Field("sample", description="计数单位；LSTM/FieldSurrogate 窗口步不是去重时间点，FieldSurrogate 每步为完整密场且未乘节点数；GNN 场样本不是节点数，同网格 next_field_target 表示窗口对应的唯一下一时刻完整场")
    test_windows: Optional[int] = Field(None, ge=1, description="LSTM/Transformer/FieldSurrogate 测试窗口数；可重叠，不证明来源统计独立；CNN 不适用")


class CandidateValidation(BaseModel):
    cnn_transfer_plan: Optional[Dict[str, Any]] = Field(None, description="CNN结构适配的逐键继承/初始化/计数重置及未使用父状态清单；不是权重已加载或函数等价证明")
    cnn_update_plan: Optional[Dict[str, Any]] = Field(None, description="显式 CNN 更新策略的实际模块/参数/缓冲清单；仅配置预览，不代表已训练；未请求或未完成检查为 null")
    schema_version: Literal["1.0"] = Field(..., description="候选文件与配置预检报告版本")
    job_id: str = Field(..., description="父任务 ID，不创建候选任务")
    submission_status: Literal["not_evaluated", "not_available", "conditional"] = Field(
        "not_evaluated", description="not_evaluated表示未检查提交能力，not_available表示不可提交；受支持模式的FieldSurrogate/Joint/SAC可返回conditional，仍须eligible=true并经提交/运行时复核；SAC仅默认thread+默认节点spawn，不保证成功或质量达标"
    )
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
    granularities: List[Literal["completed_epoch", "completed_batch", "completed_candidate", "candidate_epoch", "candidate_batch", "completed_episode", "completed_step"]] = Field(..., description="本路径可能恢复的进度单位；预置及自定义SAC仅CPU，默认completed_episode完整回合，正checkpoint_interval_steps为completed_step完整交互步，不是任意算子中点；空列表不授予任何粒度")
    description_zh: str = Field(..., description="适用条件或限制的中文解释")


class RecoveryCapabilities(BaseModel):
    scope: Literal["service", "graph"] = Field(..., description="服务级不列节点，图级按节点说明")
    checkpoint_eligibility: Literal["not_evaluated"] = Field(..., description="未读取并验证具体任务检查点，不代表可续训")
    nodes: List[NodeRecoveryCapability] = Field(..., description="已校验生产图的逐节点声明")
    stage_reuse: Literal["runtime_verification_required", "unsupported"] = Field(..., description="runtime_verification_required表示须运行时验证；unsupported表示该图不复用完成阶段，不能与epoch/batch续训混同")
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


class ComponentDefinitionValidationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="component-designs目录中神经网络架构或非神经网络配置完整定义；首次可省略definition_sha256；已有摘要必须匹配；定义有效不等于生产执行资格")


class TemporalDesignPlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    recipe_snapshot: Dict[str, Any] = Field(..., description="派生POD和LSTM的固定同网格三节点配方；包含temporal_data时序及轴约定")
    total_rows: int = Field(..., strict=True, ge=3, le=1_000_000, description="调用方声明的总时间行数；不是窗口数，不读取文件")


class TemporalDesignPlanResult(BaseModel):
    valid: bool = Field(..., description="仅定义、图、时间段窗口数及尺寸预算通过，不是数据或生产资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="时间切分、窗口数、POD阶数上界、系数维度和归一化所有权")
    production_training_supported: Literal[True] = Field(True, description="固定派生POD/LSTM同网格CPU路径已接通；不等于当前数据或生产单资格")
    persisted: Literal[False] = Field(False, description="不保存组件、不读取数据、不拟合或训练、不创建任务")
    error_items: List[ApiError] = Field(default_factory=list, description="定义、配方或时间切分规划错误")


class FieldDesignPlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    recipe_snapshot: Dict[str, Any] = Field(..., description="派生POD/自定义GNN/Decoder固定配方，可附单固定单变量场PINNConstraint；不接受任意DAG或PDE")
    train_samples: int = Field(..., strict=True, ge=2, le=1_000_000, description="调用方声明的实际训练切分行数，不是数据总行数；本接口不读取数据")


class FieldDesignPlanResult(BaseModel):
    valid: bool = Field(..., description="仅固定连线、定义与联合尺寸规划通过，不代表数据、训练预算或生产资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="尺寸上界、定义、基底所有权及可选固定physics配置；非实际拟合/物理算子验证或内存保证")
    production_training_supported: Literal[True] = Field(True, description="派生POD与自定义GNN固定CPU路径，可附单固定场物理约束；不等于当前数据或生产单资格")
    persisted: Literal[False] = Field(False, description="不保存业务组件、不创建任务、不读取数据或训练")
    error_items: List[ApiError] = Field(default_factory=list, description="配方、定义或联合尺寸错误")


class AlgorithmDefinitionPlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="已校验并带摘要的非神经网络派生配置定义")
    dimensions: Dict[str, Any] = Field(..., description="算法专属尺寸对象；只接受明确整数，不读取文件。POD/DMD用samples/features；LTI用states/inputs/outputs；RBF用source_points/target_points/coordinate_dim/fit_samples")


class AlgorithmDefinitionPlanResult(BaseModel):
    valid: bool = Field(..., description="仅配置及尺寸通过；不是拟合成功或生产资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="数组元素规模和必须另验的数据条件；不是内存峰值保证")
    production_training_supported: Literal[True] = Field(True, description="派生配置已接通独立CPU拟合；不是当前数据或生产单资格")
    persisted: Literal[False] = Field(False, description="不保存组件、不读取数据、不拟合、不创建任务")
    error_items: List[ApiError] = Field(default_factory=list, description="定义、身份或尺寸错误")


class SacArchitecturePlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="已校验并带正确摘要的SAC受控MLP定义；仅独立CPU/ONNX模拟环境训练")
    state_dim: int = Field(..., strict=True, ge=1, le=16, description="环境状态维数，1至16；仅调用方声明，不读取环境矩阵")
    action_dim: int = Field(..., strict=True, ge=1, le=16, description="连续动作维数，1至16；边界固定[-1,1]，不是离散动作数")


class SacArchitecturePlanResult(BaseModel):
    valid: bool = Field(..., description="仅定义、维度和规模规划有效，不是环境或生产资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="Actor双头、双Critic/目标网络逐层映射和参数量；不是内存或导出大小保证")
    production_training_supported: Literal[True] = Field(True, description="SAC自定义定义已绑定独立CPU/ONNX模拟训练及受控完整回合恢复；不是当前环境、订单或检查点资格")
    persisted: Literal[False] = Field(False, description="不保存组件、不读取数据、不构造模型、不训练或创建任务")
    error_items: List[ApiError] = Field(default_factory=list, description="定义、摘要或尺寸错误")


class GnnArchitecturePlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="含正确摘要的固定GNN定义")
    cond_dim: int = Field(..., strict=True, ge=1, le=256, description="条件变量数")
    n_rings: int = Field(..., strict=True, ge=1, le=1024, description="环面径向圈数")
    n_sectors: int = Field(..., strict=True, ge=1, le=1024, description="环面周向扇区数；总节点不超过1024")
    n_vars: int = Field(..., strict=True, ge=1, le=32, description="每节点场变量数")
    pod_modes: int = Field(..., strict=True, ge=1, le=512, description="实际或预期POD模态数，不能超过场维度")


class GnnArchitecturePlanResult(BaseModel):
    valid: bool = Field(..., description="定义及规模通过，不代表数据或订单资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="参数、邻接和POD基底规模；不是内存保证")
    production_training_supported: Literal[True] = Field(True, description="固定POD/GNN/Decoder自定义CPU路径，可附单固定单变量场PINNConstraint；不代表当前数据、物理规则或订单已获准，仍需组合与生产校验")
    persisted: Literal[False] = Field(False, description="不保存业务组件、不创建训练任务")
    error_items: List[ApiError] = Field(default_factory=list, description="定义或规模错误")


class TransformerArchitecturePlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="含正确摘要的固定Transformer整窗重构定义")
    n_sensors: int = Field(..., strict=True, ge=1, le=4096, description="传感器数量，实际数据另验")
    seq_len: int = Field(..., strict=True, ge=2, le=4096, description="窗口长度，不能超过定义max_len")


class TransformerArchitecturePlanResult(BaseModel):
    valid: bool = Field(..., description="结构、维度和预算通过，不等于当前订单/数据资格")
    plan: Optional[Dict[str, Any]] = Field(None, description="固定定义、参数量及每样本注意力规模；不是显存保证")
    production_training_supported: Literal[True] = Field(True, description="独立自定义Transformer仅接通CPU整窗异常检测")
    persisted: Literal[False] = Field(False, description="不保存组件、不创建任务")
    error_items: List[ApiError] = Field(default_factory=list, description="定义、摘要或规模错误")


class LstmArchitecturePlanRequest(BaseModel):
    model_config = {"extra": "forbid"}
    definition: Dict[str, Any] = Field(..., description="已通过定义校验、含正确摘要的完整 LSTM 定义")
    input_dim: int = Field(..., strict=True, ge=1, le=4096, description="预期输入变量数量；仅规模规划，不校验实际数据")
    output_dim: int = Field(..., strict=True, ge=1, le=4096, description="预期输出变量数量；仅规模规划，不校验实际数据")


class LstmArchitecturePlanResult(BaseModel):
    valid: bool = Field(..., description="定义与给定维度满足参数预算，不代表数据、恢复或训练资格通过")
    plan: Optional[Dict[str, Any]] = Field(None, description="逐层映射、输出投影参数量和总参数量；不是显存预算")
    production_training_supported: Literal[True] = Field(True, description="独立无PINN自定义LSTM已接通CPU训练；不是当前数据、父模型或订单资格")
    persisted: Literal[False] = Field(False, description="不保存组件，不创建订单或任务")
    error_items: List[ApiError] = Field(default_factory=list, description="结构、摘要或规模错误")


class CnnFeatureValidationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    parameters: Dict[str, Any] = Field(..., description="仅结构字段：input_variables/output_variables及空间轴（一维grid_length、二维grid_height/grid_width、三维再加grid_depth），可选channels/kernel_size或component_definition；1D/3D必须使用含spatial_dimension的自定义定义；不含训练、HPO、incremental或文件路径")


class CnnFeatureValidationResult(BaseModel):
    valid: bool = Field(..., description="仅特征结构合同有效，不表示权重、数据或组合训练通过")
    feature_contract: Optional[Dict[str, Any]] = Field(None, description="真实池化特征形状和语义，不是可连线的生产端口")
    error_items: List[ApiError] = Field(default_factory=list, description="结构校验失败原因；不读文件、不训练、不创建任务")


class CnnTemporalDataValidationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    artifact: Dict[str, Any] = Field(..., description="本地NPZ的版本及SHA-256固定ArtifactRef；metadata含cnn-grid-sequence-v1及input_variables/target_variables")
    parameters: Dict[str, Any] = Field(..., description="有序输入/目标变量、网格高宽、sequence_length、stride及sample_period_seconds；范围见capabilities/cnn-temporal")


class CnnTemporalArtifactValidationResult(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    job_id: str = Field(..., description="被只读检查的Run编号")
    status: Literal["not_checked", "files_verified", "invalid", "incomplete"] = Field(..., description="未检查/指定范围文件摘要一致/无效/预算内未完成；不是可恢复或可删除结论")
    check_scope: Literal["registered_delivery_and_recovery_files"] = Field(..., description="登记交付、内部副本、恢复点文件及运行配置/特征摘要/声明身份关联；不载入模型")
    files: List[Dict[str, Any]] = Field(default_factory=list, description="已核验的相对路径、文件字节数及SHA-256；不含文件内容")
    source_files: List[Dict[str, Any]] = Field(default_factory=list, description="来源CNN的记录、阶段及模型文件摘要；只核对当前凭据，不重算冻结编码身份或验证张量")
    issues: List[Dict[str, str]] = Field(default_factory=list, description="机器错误码及description_zh中文说明")
    cleanup_allowed: Literal[False] = Field(False, description="本接口永不授权清理")
    references_checked: Literal[False] = Field(False, description="未扫描来源及反向引用")
    pending_checks: List[str] = Field(..., description="模型及特征数组语义、实际来源/数据、未知文件及实际恢复等未检查项")
    description_zh: str = Field(..., description="中文范围说明")


class CnnTemporalSemanticsValidationResult(BaseModel):
    model_config = {"extra": "forbid"}
    schema_version: Literal["1.1"] = Field("1.1", description="限定语义检查报告结构版本；1.1增加完整模型/优化器及最佳权重交付绑定")
    job_id: str = Field(..., description="被只读检查的成功组合Run编号")
    status: Literal["not_checked", "semantics_verified", "invalid", "incomplete"] = Field(..., description="未检查/限定语义范围通过/无效/未完成；不表示完整可恢复")
    check_scope: Literal["feature_source_model_and_optimizer"] = Field(..., description="特征结构、原数据、冻结CNN来源、完整LSTM模型/Adam/随机状态及最佳权重交付绑定；不实际恢复")
    model_identity: Optional[str] = Field(None, description="从已验证最佳权重和训练上下文重建的交付模型身份；未通过为null")
    checks: List[str] = Field(default_factory=list, description="本次已核验的范围；不是生产或清理许可")
    feature_shape: Optional[List[int]] = Field(None, min_length=2, max_length=2, description="已核验特征形状[帧数,特征宽度]；两个正整数，float32总字节不超过64MiB，不含数值")
    source_identity: Optional[str] = Field(None, description="已重验的固定CNN来源身份")
    dataset_identity: Optional[str] = Field(None, description="实际数据摘要和时序参数绑定身份")
    stage_identity: Optional[str] = Field(None, description="已核验描述符的特征阶段身份")
    issues: List[Dict[str, str]] = Field(default_factory=list, description="机器错误码及description_zh中文说明，不泄露本机路径")
    feature_values_recomputed: Literal[False] = Field(False, description="不重新运行CNN前向来重算特征值")
    training_performed: Literal[False] = Field(False, description="本接口不训练、不恢复优化器")
    cleanup_allowed: Literal[False] = Field(False, description="本接口不授权删除")
    references_checked: Literal[False] = Field(False, description="未完成反向引用检查")
    pending_checks: List[str] = Field(..., description="仍未验证的特征重算、ONNX数值一致性、实际恢复、跨版本、引用和发布等范围；失败时checks为空")
    description_zh: str = Field(..., description="中文范围及限制说明")


class RunReferenceReport(BaseModel):
    schema_version: Literal["1.1"] = Field("1.1", description="只读引用观察版本；包含已提交引用方状态")
    job_id: str = Field(..., description="被引用的目标Run")
    status: Literal["not_checked", "scanned", "incomplete"] = Field(..., description="未执行、完成本次限定范围扫描或未完整扫描；不是可删除判定")
    check_scope: Literal["persisted_known_run_reference_graph"] = Field(..., description="单个已提交数据库快照内的已知引用字段图；非全依赖图或清理锁")
    references: List[Dict[str, str]] = Field(default_factory=list, description="直接声明的所有者/关联Run/已提交状态、字段、JSON Pointer及目标；reserved_without_run表示订单预留但无Run记录，非进程停止证明")
    indirect_references: List[Dict[str, Any]] = Field(default_factory=list, description="经已知字段间接可达的Run；每Run一条最短chain、distance与已提交状态，不代表实际恢复或停止证明")
    target_status: str = Field("not_observed", description="同一数据库快照的目标状态；not_registered/unknown/not_observed均不能判定已停止")
    scanned_records: int = Field(..., description="已完整处理的记录数")
    cleanup_allowed: Literal[False] = Field(False, description="无论是否发现引用，均不授权清理")
    issues: List[Dict[str, str]] = Field(default_factory=list, description="机器错误码及中文说明")
    excluded_scopes: List[str] = Field(..., description="未提交记录、文件内容、外部平台、其它字段、实时读者及已知字段图之外的依赖；已知图内有界间接声明另列indirect_references")
    description_zh: str = Field(..., description="中文范围说明")


class CleanupPreviewResult(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    job_id: str = Field(..., description="预演目标Run")
    status: Literal["blocked"] = Field("blocked", description="当前仅解释阻断条件，没有可执行计划")
    cleanup_allowed: Literal[False] = Field(False, description="不授权清理")
    execution_supported: Literal[False] = Field(False, description="无清理执行能力")
    observations_atomic: Literal[False] = Field(False, description="文件与数据库检查不是原子快照或锁")
    estimated_reclaimable_bytes: None = Field(None, description="不计算可释放空间；null不是0字节")
    checks: Dict[str, Any] = Field(default_factory=dict, description="检查状态、错误码及引用声明数量，不复制原文件或数据库记录")
    blockers: List[Dict[str, Any]] = Field(default_factory=list, description="阻断代码、description_zh中文原因及相关未验证范围")
    retention_plan: Optional[Dict[str, Any]] = Field(None, description="固定CNN→LSTM的非执行性保留组、已提交引用状态计数和隔离前置缺口；不是实际文件清单、移动目标或批准凭据，其它合同可为null")
    description_zh: str = Field(..., description="预演范围说明")


class CnnTemporalDataValidationResult(BaseModel):
    valid: bool = Field(..., description="文件/时间/切分/窗口校验结果，不等于来源模型或生产训练资格")
    report: Optional[Dict[str, Any]] = Field(None, description="成功时返回数据身份、各切分有效窗口数及未验收边界；不返回原数组")
    error_items: List[ApiError] = Field(default_factory=list, description="读取/语义错误，不修改输入或创建任务")
    production_training_supported: Literal[True] = Field(True, description="服务支持固定冻结CNN→LSTM的CPU/ONNX生产；不表示本请求valid、已训练或已获发布批准")


class CnnTemporalSourceValidationRequest(CnnTemporalDataValidationRequest):
    expected_source_identity: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$", description="可选：上次来源预检返回的source_identity；再次检查时必须完全一致，不能作为免检凭据")


class CnnTemporalSourceValidationResult(CnnTemporalDataValidationResult):
    valid: bool = Field(..., description="成功CNN来源/完成阶段/权重/物理轴及数据预检通过，不代表数据来源独立或组合可训练")
    report: Optional[Dict[str, Any]] = Field(None, description="来源身份与摘要、冻结输入统计、数据报告及联合binding_identity；不返回权重或本地路径")


class CnnTemporalGraphValidationRequest(BaseModel):
    model_config = {"extra": "forbid"}
    artifact: Dict[str, Any] = Field(..., description="固定版本/摘要的原始五数组时序NPZ ArtifactRef，不是特征缓存或模型文件")
    recipe_snapshot: Dict[str, Any] = Field(..., description="冻结CNN来源→可训练LSTM的完整两节点配方；范围见capabilities/cnn-temporal.graph_contract；不是生产提交")


class CnnTemporalGraphValidationResult(CnnTemporalSourceValidationResult):
    valid: bool = Field(..., description="完整受控图、来源/数据和LSTM参数规模预检通过，不等于运行资源准入或生产可训练")
    report: Optional[Dict[str, Any]] = Field(None, description="来源/数据证据、补齐默认值的配方、recipe_identity及真实特征维/可训练参数数；不返回原始数据或本地路径")


class ComponentDesignCapability(BaseModel):
    base_component: str = Field(..., description="支持设计的算法执行器类型，不是外部业务组件ID")
    contract: str = Field(..., description="当前支持的受控内部架构合同")
    definition_schema: Dict[str, Any] = Field(..., description="完整可提交定义的JSON Schema；含中文说明，不允许未知结构字段")
    max_trainable_parameters: int = Field(..., description="神经网络可训练参数上限；非神经网络配置为0，不表示拟合制品零内存；不是内存或耗时保证")
    validation_endpoint: str = Field(..., description="只读定义校验接口，不保存业务组件库")
    execution_parameter: Optional[str] = Field(..., description="完整定义在生产配方中的绑定位置；尚未接通执行时为null")
    production_training_supported: bool = Field(..., description="此自定义架构是否已接通生产训练；不代表具体订单资格")
    planning_endpoint: Optional[str] = Field(None, description="只读结构规模规划接口；不验证数据或创建任务")
    execution_shapes: List[str] = Field(..., description="已接通执行形状；不据此开放任意组件组合")
    hpo_supported: bool = Field(..., description="该自定义架构是否可使用现有受控HPO")
    feature_validation_endpoint: Optional[str] = Field(None, description="只读特征结构校验接口；不表示组合生产端口已接通")
    description_zh: str = Field(..., description="中文能力和职责边界")


class ComponentDesignCatalog(BaseModel):
    schema_version: Literal["1.0"] = Field(..., description="架构设计能力目录版本")
    definitions: List[ComponentDesignCapability] = Field(..., description="受控内部架构或算法配置合同；必须逐项检查生产支持状态，不包含外部组件库业务记录")


class ComponentDefinitionValidationResult(BaseModel):
    valid: bool = Field(..., description="仅结构合同校验，不表示通过数据、设备或训练验收")
    definition: Optional[Dict[str, Any]] = Field(None, description="成功时返回规范化、带内容摘要的完整定义；交给外部组件库存储")
    error_items: List[ApiError] = Field(default_factory=list, description="结构或身份错误的稳定错误对象，不读取文件或创建任务")
    persisted: Literal[False] = Field(False, description="此接口不保存业务组件库")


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
        description="旧场景固定 test/holdout 评估引用；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；FieldSurrogate CPU 候选: temporal-field-surrogate-v1 NPZ，须含 condition_variables/field_variables 且粗/密坐标与父模型完全一致。必须有 SHA-256、metadata.dataset_version 和对应变量顺序，GNN 另需 topology，同网格时序场另需有序 point_ids/field_variables",
    )
    adaptation_data: Dict[str, Any] = Field(
        ...,
        description="新场景评估 ArtifactRef；同样仅 test 切分；父子模型使用同一数据，不参与选优，不自动发布。CNN可在metadata提供sample_provenance（cnn-sample-provenance-v1）；若启用，候选训练/旧评估/新评估三份都须提供同namespace及train/validation/test逐行sample_ids/group_ids，校验行数及声明交叉，不认证真实来源或父训练历史。",
    )


class CnnUpdatePolicy(BaseModel):
    model_config = {"extra": "forbid"}
    mode: Literal["all", "head_only", "selected_modules"] = Field(..., description="CNN 目标参数更新范围：全部参数、仅整个回归头、指定模块；结构适配时所有新初始化模块必须选中")
    modules: List[str] = Field(default_factory=list, description="仅 selected_modules 填非空去重列表：blocks.N（从0开始的整个卷积块，含BN仿射参数）或 head（整个回归头）；其它模式须为空")
    batch_norm_statistics: Literal["freeze", "update_selected"] = Field(..., description="freeze 保留全部父 BN 均值/方差/计数；update_selected 只更新选中块的统计，其计数从0开始；未选中块统计始终冻结")


class CnnModuleMapping(BaseModel):
    model_config = {"extra": "forbid"}
    source: str = Field(..., pattern=r"^(head|blocks\.(0|[1-9][0-9]*))$", description="父模块ID：blocks.N或head；完整模块，不支持张量切片或单键猜测匹配")
    target: str = Field(..., pattern=r"^(head|blocks\.(0|[1-9][0-9]*))$", description="目标模块ID：blocks.N或head；要求局部结构、类型、形状完全兼容；一对一映射")


class CnnTransferRequest(BaseModel):
    model_config = {"extra": "forbid"}
    target_definition: Dict[str, Any] = Field(..., description="经component-definitions/validate返回的带摘要完整新CNN组件定义；目标仍保持父输入输出变量及网格")
    module_mapping: List[CnnModuleMapping] = Field(..., min_length=1, max_length=9, description="显式父→目标完整模块映射，1..9项；未映射目标使用固定种子初始化，未使用父状态列入报告")
    initialization: Literal["pytorch_default_seeded"] = Field(..., description="明确选择当前PyTorch构造器默认初始化，使用候选seed；不保证跨版本/设备相同，不继承父优化器")


class CnnEwcRequest(BaseModel):
    model_config = {"extra": "forbid"}
    old_training_data: Dict[str, Any] = Field(..., description="父模型原训练数据ArtifactRef；固定版本、摘要及物理轴；摘要必须匹配父原生快照，只取train，不用评估数据拟合")
    lambda_ewc: float = Field(..., strict=True, gt=0, allow_inf_nan=False, description="EWC惩罚强度，有限正数；越大越限制偏离父权重，不保证降低遗忘")
    sample_count: int = Field(..., strict=True, ge=1, le=1024, description="旧train按存储顺序前N行，不能超过实际行数；输入目标合计最多100万元素")
    batch_size: int = Field(..., strict=True, ge=1, le=32, description="重要性估计批量；统计为批次均值MSE梯度平方的等权均值，非逐样本Fisher；与候选训练批量独立")


class IncrementalCandidateSubmit(BaseModel):
    model_config = {"extra": "forbid"}
    artifact: Dict[str, Any] = Field(
        ...,
        description="新增训练 ArtifactRef；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，固定 POD/GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；FieldSurrogate CPU 候选: temporal-field-surrogate-v1 五数组 NPZ，冻结父 POD/RBF/归一化/有序坐标。须满足对应摘要、版本和有序轴元数据合同；GNN 另需 topology，可选场 PINN 的规则冻结且父快照须有证明；同网格时序场冻结父 POD/归一化/窗口/采样间隔；实际训练数据须不同，来源隔离由数据方负责",
    )
    assessment: Optional[CandidateAssessmentSubmit] = Field(
        None, description="可选训练后父子对比；省略不评估旧场景退化；数据来源独立性由平台审核。Joint受控CPU候选使用same-grid-temporal-v1 NPZ，固定版本/摘要/有序point_ids与field_variables，按真实历史窗口做test单步场预测比较，不是递归滚动评估；支持普通或受控成功候选父，只比较指定直接父，不递归评估祖先"
    )
    reason: str = Field(
        ..., min_length=1, max_length=1000, description="增量候选训练原因；不代表发布批准"
    )
    epochs: int = Field(
        2, strict=True, ge=1, le=256, description="候选的新训练总轮次，不是父任务追加轮次"
    )
    batch_size: int = Field(16, strict=True, ge=1, le=1024, description="候选训练批量大小")
    temporal_checkpoint_interval_batches: Optional[int] = Field(None, strict=True, ge=0,
        description="同网格POD/LSTM候选检查点批次间隔；省略沿用父配方，0完整轮，正值仅显式CPU，每N个完整更新及尾批保存。其它模型不可使用。")
    joint_checkpoint_interval_batches: Optional[int] = Field(None, strict=True, ge=0,
        description="仅JointTemporalField候选：省略沿用父配方，0完整轮，正整数每N次双网络共享Adam完整更新及尾批保存，仅显式CPU；不改变批量、POD或联合损失。")
    gnn_checkpoint_interval_batches: Optional[int] = Field(None, strict=True, ge=0,
        description="仅固定POD/GNN候选：省略沿用父候选设置（普通父默认为0）；0按完整轮保存，正整数每N个完整优化器更新及尾批保存，仅显式CPU。不是训练批量，不改变POD或物理规则。")
    lr: float = Field(0.0001, gt=0, le=1, description="新优化器学习率；CNN/Transformer/GNN/同网格 POD-LSTM 使用 Adam，Joint双网络使用共享Adam，独立 LSTM/FieldSurrogate 使用 AdamW")
    seed: int = Field(42, strict=True, ge=0, lt=2**32, description="候选训练随机种子")
    device: Optional[str] = Field(None, description="省略沿用父任务设备；FieldSurrogate和Joint候选仅CPU，父为CUDA时须显式cpu；不自动降级。Joint另需thread任务管理器+DefaultJobRunner")
    cnn_update_policy: Optional[CnnUpdatePolicy] = Field(None, description="CNN更新策略；预置和自定义均支持，其它模型拒绝。同结构省略保持原行为；cnn_transfer时必填且按目标结构解析，不继承父候选策略")
    cnn_transfer: Optional[CnnTransferRequest] = Field(None, description="可选CNN受控结构变化与显式部分权重继承；必须同时提供cnn_update_policy；其它算法拒绝。不是任意ONNX导入或自动形状匹配")
    cnn_ewc: Optional[CnnEwcRequest] = Field(None, description="可选CPU同结构CNN EWC候选策略；必须同时提供assessment，不与cnn_transfer共用；省略不启用，不继承父候选EWC策略")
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
    publication_required: bool = Field(
        False, strict=True,
        description="true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。"
    )
    training_control: Optional[CNNTrainingControl] = Field(None,
        description="可选独立CNN学习率控制；省略为普通训练，显式null拒绝。仅Windows默认thread管理器/受监督节点、CPU/ONNX且已配置可信策略与维护者资格清单时可用；先查询/capabilities/cnn-training-control。重新训练使用新Run/预算。失败恢复支持完整epoch续训或训练完成后的仅交付；逐次重验资格、检查点及同根剩余预算，不重置预算，预检不是执行许可。")

    @field_validator("training_control", mode="before")
    @classmethod
    def control_not_null(cls, value):
        if value is None:
            raise ValueError("training_control不可为null；普通训练请省略该字段")
        return value

    initialization_policy: Literal["runtime_policy", "fresh", "import_onnx"] = Field(
        "runtime_policy", description="初始化策略：runtime_policy 保持已校验恢复策略；fresh 按新单隔离旧权重；import_onnx 仅批准的独立自定义CNN/CPU且必须绑定服务登记的initialization_source。同单失败重试仍可恢复。"
    )
    initialization_source: Optional[OnnxInitializationSource] = Field(None,
        description="仅import_onnx必填：node_id及完整服务登记artifact；无包装contract=onnx-cnn-initialization-v1配identity_preserve_source_semantics；网格固定统计contract=onnx-cnn-normalized-initialization-v1、展平固定统计contract=onnx-cnn-flat-normalized-initialization-v1均配fixed_source_constants。布局选择仅用于登记，订单不另传布局；禁止任意路径/统计替换或与fresh/incremental/HPO混用")

    @model_validator(mode="after")
    def initialization_pair(self):
        if (self.initialization_policy == "import_onnx") != (self.initialization_source is not None):
            raise ValueError("import_onnx与initialization_source必须同时提供，其它初始化策略不能携带来源")
        return self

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
        description=("数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。"
            "默认仅本地文件。S3 使用 s3://桶/key?versionId=固定版本；v2 动态接收预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder，CPU/CUDA、fresh、ONNX，必填 metadata.contract_id、metadata.size_bytes、version 和 checksum。预检临时读取，提交持久缓存，恢复不补下载。需要回存请指定 publication_required=true。以下为 v1 预备模式："
            "S3限定独立预置LSTM/Parquet、CNN/NPZ（预置二维及受控自定义一/二/三维结构）、固定FieldSurrogate/NPZ、预置TransformerAnomalyDetector/window-anomaly-v1 NPZ、预置SACAgent/offline-control-v1环境NPZ，或预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，不含候选或搜索。"
            "独立ModalTruncationCompensator支持modal-supervision-npz-v1固定基底/快照/互斥切分单NPZ，CPU/fresh/ONNX；按原n_low及受控参数训练高阶系数，不拟合基底或重建全场。S3失败retry沿同宿主可信停止及指定epoch检查点严格恢复，损坏模型/优化器/来源拒绝，不静默从头训练；显式retrain另建fresh订单。"
            "独立RBFLifter支持interpolation_data端口的rbf-interpolation-v1五数组float32 NPZ、预置c/ridge/field_variables，CPU/fresh/ONNX；严格retry限同宿主thread执行、完整直接阶段，逐代校验普通停止凭据、固定输入、数值状态、报告及原模型身份，不重新拟合或跳过坏祖先。病态状态即使曾导出成功也可拒绝恢复；显式retrain另建fresh订单。只读检查有尺寸/数组/工作预算；不支持S3自定义RBF、候选、任意组合或搜索。"
            "SAC绑定node_id.environment而非training_data；恢复进度为episode，不是epoch，模拟策略不代表真实设备批准。"
            "另支持独立预置PODReducer的node_id.snapshots、field-snapshots-v1 Parquet、CPU/fresh/bundle；新拟合、原配置fresh重拟合及已完成直接来源阶段的严格retry。POD恢复只复用完整拟合阶段，不存在epoch；缺失/损坏阶段或停止证明不足拒绝，不回退全局缓存或重新拟合。"
            "新建POD纯阶段复用Run如再次交付失败，仅在服务端记录无子进程调用已返回并通过全祖先证据重验时允许再次retry；空进程列表、未返回或旧任务缺凭据均不能放行。"
            "独立预置DMDReducer亦支持field-snapshots-v1 Parquet及CPU/fresh/bundle的新拟合、显式fresh和完整阶段严格retry；恢复独立核验复数状态、dt及频率/增长率，指定来源缺失或损坏即拒绝，不重新拟合。连续交付失败须新Run的DMD专属纯复用返回凭据和全祖先重验通过，不复用POD凭据或补造历史记录。"
            "独立预置KrylovReducer/ BalancedTruncationReducer支持node_id.lti_system、continuous-lti-v1 NPZ的A/B/C/D矩阵，CPU/fresh/bundle新降阶和显式fresh；稳定连续系统、D=0，Krylov仅单输入。严格阶段retry要求完整原阶段、实际投影、矩阵/报告一致性及停止/祖先凭据；只复用原bundle，缺证旧包拒绝，不补造、不重新降阶。"
            "PODProjection另支持source/basis/trajectory三份专用合同NPZ分别固定S3版本，CPU/runtime_policy/bundle；保留坐标、单位、采样周期及轨迹的projection_sha256，不训练，不支持fresh/retrain。内部使用三对象v3绑定；S3投影retry仅复用验证完整的直接阶段，逐代核验专用停止凭据、固定投影包和来源，不自动重建或跳过损坏祖先。"
            "PODIdentification支持固定basis及连续编号training_0..N/evaluation_0..M轨迹，共3至32个专用NPZ端口分别固定S3版本；CPU/runtime_policy/bundle，保留角色、组和坐标/时间语义，实际执行为最小二乘辨识，不重新拟合基底、不使用epoch优化器。内部多对象v4绑定；S3 retry仅在直接完成阶段、数值状态、专用停止与逐代Run凭据均通过时复用，不重新辨识、不借其它祖先，保留部分产物；不支持fresh/retrain。"
            "显式场组合两个外部端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持独立多文件、派生组件或任意拓扑；服务逐端口保存来源绑定。"
            "不接受请求提供endpoint、密钥、size_bytes、storage或内部绑定凭据。"
            "预检/提交/执行均复验且不自动下载；缺失/篡改/撤权拒绝。S3来源可经现有retry按同宿主停止证明与检查点严格恢复，"
            "Transformer的S3 retry只允许指定来源，不回退全局检查点或从头训练；本地普通任务策略不因此改变。"
            "或经retrain按原配置显式fresh重训；不支持远程检查点或跨宿主迁移，202不保证恢复成功。"),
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


class ProductionOrderPreflightCheck(BaseModel):
    """One stable section in the side-effect-free production preflight report."""

    name: Literal[
        "graph",
        "data_bindings",
        "datasets",
        "shape",
        "device",
        "delivery",
        "acceptance",
        "runtime_admission",
        "pod_inputs",
        "pod_numerics",
        "pod_submission",
    ] = Field(..., description="检查分组稳定名称；前端可据此定位配置页签")
    status: Literal["passed", "failed", "warning", "not_applicable"] = Field(
        ..., description="分组结果；failed阻止提交，warning须展示，not_applicable表示无需此项或前置未过而未执行，须结合中文说明"
    )
    description_zh: str = Field(..., description="该分组本次结果的中文解释")
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="分组结构化证据；pod_submission含本次prerequisites_verified、verified_bindings、unresolved_bindings及execution_checks_pending，完整执行/物理来源/可复用授权均false；datasets含原单文件缺口、专项覆盖及剩余unverified_count。消费者须容忍新增键，不得绕过正式提交/执行复验",
    )


class ProductionShapeEvidence(BaseModel):
    model_config = {"extra": "forbid"}
    binding_name: str = Field(..., description="本次数据预检的确切节点.端口绑定")
    contract_id: str = Field(..., description="实际匹配的数据合同，不从元数据推测数组尺寸")
    artifact_checksum: str = Field(..., description="原数据预检读取时的摘要；不是后续执行许可")


class ProductionShapeSourceEvidence(BaseModel):
    model_config = {"extra": "forbid"}
    node_id: str = Field(..., description="冻结CNN图节点ID，不是来源CNN内部节点ID")
    source_job_id: str = Field(..., description="本服务管理的固定来源Run；不接受外部文件路径")
    source_identity: str = Field(..., description="请求固定的来源身份；只有status=passed表示本次来源专项核验匹配")
    status: Literal["passed", "warning"] = Field(..., description="本次来源观察状态；失败/忙/超时不提供结构")
    weights_verified: bool = Field(..., description="本次限时CPU来源专项是否核验权重；不修改纯Shape内层weights_verified=false语义")
    dataset_rechecked: bool = Field(..., description="来源专项独立重读数据，并与同次通用预检摘要/尺寸/窗口观察匹配；不是零I/O")
    artifact_digests: Dict[str, str] = Field(..., description="成功观察的order/stage/checkpoint/model SHA256；不授权跳过执行重验")
    error_codes: List[str] = Field(..., description="来源专项失败/忙/超时或观察不一致的稳定错误码，不泄露本地路径")
    description_zh: str = Field(..., description="来源观察及限制的中文说明；不证明数据独立性或生产资格")


class ProductionPODObservation(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["pod-input-observations-v1"] = Field(..., description="专用POD固定输入与整单声明/对齐/适用预算观察合同，不是数值拟合/交付结果")
    node_id: str = Field(..., description="本次订单中被观察的独立节点ID")
    component: Literal["PODProjection", "PODIdentification"] = Field(..., description="连续源投影或采样辨识，不能混用维度/轨迹")
    status: Literal["passed", "warning"] = Field(..., description="有界读取和当前观察规则通过，或忙/检查失败；不表示数值算法已执行")
    task_dimensions: Dict[str, Any] = Field(..., description="实际文件确定的n/r/m/p及辨识独立训练轨迹步数；不是声明猜测")
    input_evidence: List[ProductionShapeEvidence] = Field(..., description="实际观察的确切绑定、专用合同及固定SHA256；失败时不保留部分成功")
    array_shapes: Dict[str, List[int]] = Field(..., description="按节点.端口.数组列出真实输入轴，辨识训练与评估轨迹分开")
    error_codes: List[str] = Field(..., description="尺寸观察忙或检查失败的稳定代码；不泄露文件路径/内容")
    cross_file_consistency_verified: bool = Field(False, description="本次整单声明、对齐、去重及适用预算是否通过；不包含正交/可辨识或真实来源认证")
    cross_file_checks: List[str] = Field(default_factory=list, description="本次完成的跨文件检查中文清单；失败/忙时为空")
    budget_evidence: Dict[str, int] = Field(default_factory=dict, description="原读取器核验的累计输入/运算或推进输出/运算估算及上限，不是时间/内存SLA；失败时为空")
    numerical_admission_verified: Literal[False] = Field(..., description="没有执行正交/可辨识性/条件数等全部数值准入，不批准运行")
    projection_artifact_identity_verified: Literal[False] = Field(..., description="没有构建投影包，未验证轨迹声明的最终投影包摘要")
    description_zh: str = Field(..., description="专用观察结果的中文解释")
    limitations: List[str] = Field(..., description="字节/轴/元素限制和未验证事项；整单观察不改变单文件范围或放宽submission_ready")


class ProductionShapeReport(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["production-shapes-v1"] = Field(..., description="统一预检的同内核Shape解释合同")
    status: Literal["passed", "warning", "not_applicable"] = Field(..., description="解释已完成、信息/范围不足或不适用；Shape为说明项，不替换原阻断性校验")
    scope: Literal["model", "graph", "none"] = Field(..., description="单模型调用、固定图或未选择；用于解析report内合同")
    node_id: Optional[str] = Field(..., description="单模型原节点ID；组合图为空")
    report: Optional[Dict[str, Any]] = Field(..., description="同一内核的model-shapes-v1或graph-shapes-v1结果，字段同对应设计接口；必要观察缺失时null，不伪造空成功。错误转换为统一ApiError")
    task_dimensions: Dict[str, Any] = Field(..., description="本次实际传入内核的尺寸，不将训练批量替代B；未知拟合秩仍保留符号")
    input_shapes: Dict[str, List[Any]] = Field(..., description="固定图本次使用的数据尺寸；来自已成功的数据预检观察，不重新读文件")
    dataset_evidence: List[ProductionShapeEvidence] = Field(..., description="实际使用的本次成功通用/专用尺寸观察来源；专用观察不等于完整数值准入。空表示仅原配方结构，不表示已读数据")
    source_evidence: List[ProductionShapeSourceEvidence] = Field(default_factory=list, description="冻结CNN本次限时单并发CPU专项来源观察；可读取并校验权重，绝不训练；其他路径为空")
    specialized_observation: Optional[ProductionPODObservation] = Field(None, description="POD投影/辨识的真实专用输入尺寸观察；其余为空。读取与实际拟合/投影分离，不创建产物")
    ignored_parameters: Dict[str, List[str]] = Field(..., description="单模型按节点列出未传入Shape内核的训练/交付等参数；不是值已合法或可忽略生产准入")
    unresolved_fields: List[str] = Field(..., description="缺少观察、超出静态范围或尚未覆盖的位置；必须显示，不能据此称整个结构已核验")
    description_zh: str = Field(..., description="本次Shape解释结果的中文说明")
    side_effects: Literal[False] = Field(..., description="该适配与Shape计算不新增读文件、构造模型、设备访问或状态写入；外层预检原有I/O仍存在")
    dispatch_authorized: Literal[False] = Field(..., description="任何Shape结果均不授予执行或候选资格")
    limitations: List[str] = Field(..., description="数据来源、静态预算、单调用范围及非生产许可边界")


class ProductionPODNumericalReport(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["production-pod-numerics-v1"] = Field(..., description="统一订单下固定来源数值前提报告外壳，不是完整生产许可")
    node_id: str = Field(..., description="本次订单的独立POD辨识或连续源投影节点ID")
    component: Literal["PODIdentification", "PODProjection"] = Field(..., description="按节点类型核验辨识设计矩阵或实际投影包身份；不混用两类报告")
    status: Literal["passed", "failed", "warning", "not_applicable"] = Field(..., description="已通过、明确失败、忙/超时未核验、或前置输入未过而未执行")
    report: Optional[Union[IdentificationInspectionReport, ProjectionInspectionReport]] = Field(None, description="同对应独立校验接口的完整报告，按contract区分辨识/投影；失败/忙/超时/未执行均为null")  # noqa: UP007 - Preserve annotation spelling in the runtime-only migration.
    error_codes: List[str] = Field(default_factory=list, description="稳定的数值检查或证据不一致代码，不泄露路径/原始异常")
    numerical_prerequisites_verified: bool = Field(False, description="本次固定绑定下基底正交和辨识设计矩阵或投影数值前提是否已核验，不是完整执行资格")
    projection_artifact_identity_verified: bool = Field(False, description="仅PODProjection通过时为true；辨识或失败/未核验为false，不修改输入观察阶段的固定false")
    full_execution_verified: Literal[False] = Field(False, description="未拟合权重、自由推进、独立误差或交付验收；提交前资格由checks.pod_submission独立汇总，不以运行后成功作为提交前置")
    description_zh: str = Field(..., description="执行状态与未核验范围的中文解释")


class ProductionOrderPreflightResult(BaseModel):
    """Read-only aggregate validation of an exact ProductionOrderSubmit body."""

    schema_version: Literal["1.0"] = Field(..., description="统一生产训练预检报告版本")
    validator_version: str = Field(..., description="执行本次预检的DSNNML服务版本")
    validated_at: str = Field(..., description="预检完成时间，ISO 8601 UTC时间")
    request_sha256: str = Field(
        ...,
        description="规范化完整请求正文的SHA-256；后端用其识别配置变化，不能当执行许可",
    )
    valid: bool = Field(..., description="所有已执行的阻断性检查是否通过；warning不改变此字段")
    submission_ready: bool = Field(
        ...,
        description="是否已完成当前订单适用的提交前必要检查并可尝试正式提交；POD须查看checks.pod_submission的本次联检汇总。不是执行成功或业务许可，正式提交/执行仍权威复验",
    )
    side_effects: Literal[False] = Field(
        False, description="固定为false：不创建生产单、Run、队列任务、检查点或训练产物"
    )
    order_id: str = Field(..., description="本次预检使用或临时生成的订单ID；未提交，不占用该ID")
    resolved_device: str = Field("", description="服务解析后的实际设备；设备检查失败时为空")
    execution_shape: str = Field("", description="识别出的执行形状；图检查失败时为空")
    execution_plan: Dict[str, Any] = Field(default_factory=dict, description="只读阶段执行计划")
    training_capabilities: Optional[TrainingCapabilities] = Field(
        None, description="具体图的训练能力声明；不表示父模型或运行时资源已获准"
    )
    delivery_capability: Dict[str, Any] = Field(default_factory=dict, description="图级交付能力快照")
    checks: List[ProductionOrderPreflightCheck] = Field(..., description="按固定分组返回的检查结果")
    dataset_validations: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="逐数据绑定的真实文件预检报告；含binding_name及DatasetValidationResult字段",
    )
    shape_validation: Optional[ProductionShapeReport] = Field(
        None, description="复用设计接口内核的结构/尺寸说明；前置阻断时未运行而为null。未覆盖/缺维度明确warning，不改变原生产权限；真实数据/图冲突仍由原分组阻断",
    )
    pod_numerical_validation: Optional[ProductionPODNumericalReport] = Field(
        None, description="独立PODIdentification/PODProjection的限时CPU数值阶段，输入成功后分别核验训练设计矩阵或实际投影包身份；其它模型或更早拒绝为null，不属于纯Shape计算",
    )
    error_items: List[ApiError] = Field(default_factory=list, description="阻止正式提交的稳定错误对象")
    warning_items: List[ApiError] = Field(
        default_factory=list, description="前后端必须展示或记录的稳定告警；warning不改变valid，但检查未完成仍可能使submission_ready=false，不能仅按告警级别开放提交"
    )


_RETRAIN_INHERITED_FIELDS = ("name", "recipe_snapshot", "data_bindings", "acceptance_criteria", "delivery_options", "device", "training_control")


def _retrain_request_schema(schema):
    # None is an internal omission sentinel, not a valid submitted value.
    for name in _RETRAIN_INHERITED_FIELDS:
        field = schema["properties"][name]
        alternatives = [item for item in field.pop("anyOf") if item.get("type") != "null"]
        field.update(alternatives[0] if len(alternatives) == 1 else {"anyOf": alternatives})
        field.pop("default", None)


class RetrainRequest(ProductionOrderSubmit):
    """Omitted configuration fields inherit; supplied objects replace in full."""

    initialization_source: ClassVar[None] = None  # Retraining never accepts/imports source weights.

    training_control: Optional[CNNTrainingControl] = Field(None,
        description="省略继承来源控制配置（普通来源仍无控制）；提供对象则完整替换且重新校验固定策略/当前资格，显式null拒绝。重训创建独立Run及预算，不继承父权重、控制动作或进度。")

    model_config = {"extra": "forbid", "json_schema_extra": _retrain_request_schema}

    name: Optional[str] = Field(None, description="新生产单名称；省略时生成重训名称，显式 null 不接受")
    recipe_snapshot: Optional[Dict[str, Any]] = Field(None, description="完整替换配方；省略复制原配方并移除 CNN/LSTM/Transformer/GNN/FieldSurrogate/JointTemporalField incremental；GNN另移除batch_size/seed/checkpoint_interval_batches，FieldSurrogate另移除seed，Joint保留这些普通训练参数；显式配方不自动删除设置")
    data_bindings: Optional[Dict[str, Any]] = Field(None, description="完整替换数据绑定；省略复制原绑定，不做字典深层合并")
    acceptance_criteria: Optional[List[AcceptanceCriterionSubmit]] = Field(None, description="完整替换验收数组；省略继承，[] 清空，null 不接受")
    delivery_options: Optional[DeliveryOptions] = Field(None, description="完整替换交付选项；省略继承，提供对象时应用其自身默认值")
    device: Optional[str] = Field(None, description="新训练设备；省略沿用配置来源任务设备，仍须当前设备准入")
    initialization_policy: Literal["fresh"] = Field("fresh", description="重训固定fresh，不继承来源权重或恢复状态；本新单失败重试仍按能力门禁恢复完整epoch或仅交付。受控CNN逐次重验资格、检查点及同根剩余预算，不重置预算或自动从零回退。")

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
