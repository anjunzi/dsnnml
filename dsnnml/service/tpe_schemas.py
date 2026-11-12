"""Strict TPE contracts for opt-in admission and non-authorizing previews."""

from typing import Any, Dict, List, Literal, Union

from pydantic import BaseModel, Field, StrictFloat, StrictInt, StrictStr, model_validator

from dsnnml.domain.cnn_search import cnn_search_schema, plan_cnn_search
from dsnnml.training.tpe_replay import _validate


def _space_schema():
    source = cnn_search_schema()["properties"]["search_space"]
    # The field owns TPE-specific prose; shared extras must not overwrite it.
    source.pop("description", None)
    source.pop("description_zh", None)
    descriptions = {"lr": "学习率候选，数值大于0且不超过1", "batch_size": "批大小候选，1～1024整数",
                    "component_definition": "完整CNN架构候选，1～16个已校验且带摘要的定义；须提供顶层基准定义，不可同时搜索kernel_size。同身份和版本不得有不同定义；完整订单另验实际维度与参数量",
                    "kernel_size": "预置CNN卷积核边长候选，仅1、3、5、7；固定自定义架构不允许搜索此字段"}
    source["properties"] = {name: source["properties"][name] for name in descriptions}
    for name, description in descriptions.items():
        source["properties"][name].update(description=description, description_zh=description)
    return source


def _chinese_descriptions(schema):
    for value in schema.get("properties", {}).values():
        if "description" in value:
            value["description_zh"] = value["description"]


class CNNTPEParameters(BaseModel):
    """Shape and context-free bounds only; compile the actual order separately."""

    model_config = {"extra": "forbid", "json_schema_extra": _chinese_descriptions}
    sampler: Literal["tpe"] = Field(..., description="有限候选空间的串行自适应TPE采样；专用提交默认关闭，由维护者显式启用，预检不授予执行权")
    search_space: Dict[str, List[Any]] = Field(..., json_schema_extra=_space_schema(), description="候选列表：lr为(0,1]，batch_size为1～1024整数，预置CNN的kernel_size为1/3/5/7；固定自定义架构仅支持lr/batch_size，结构搜索使用完整component_definition候选列表。每项1～16个唯一值，组合乘积≤256；完整订单须另验")
    max_trials: int = Field(..., strict=True, ge=1, le=16, description="实际训练的唯一候选数量上限；不超过候选组合数或max_suggestions")
    timeout_seconds: Union[StrictInt, StrictFloat] = Field(..., ge=1, le=3600, description="搜索及交付的累计协作时间预算，单位秒；不是操作系统硬限额，重试不得重置")
    seed: int = Field(..., strict=True, ge=0, le=2**32 - 1, description="TPE采样种子；不覆盖模型训练参数中的随机种子")
    startup_trials: int = Field(..., strict=True, ge=1, le=16, description="TPE启动阶段使用随机采样的试验数；可大于实际候选预算，此时可能尚未进入自适应阶段")
    max_suggestions: int = Field(..., strict=True, ge=1, le=256, description="采样建议总次数上限，包含重复候选建议；必须不少于max_trials。不保证额度内得到足够不同候选，耗尽时失败，不随机补齐")
    max_reserved_epochs: int = Field(..., strict=True, ge=1, le=256, description="累计预留训练epoch上限；实际订单须满足每候选epochs×max_trials≤该值，失败续训不重置")

    @model_validator(mode="before")
    @classmethod
    def validate_existing_contract(cls, value):
        required = {"sampler", "search_space", "max_trials", "timeout_seconds", "seed",
                    "startup_trials", "max_suggestions", "max_reserved_epochs"}
        if not isinstance(value, dict) or set(value) != required or value["sampler"] != "tpe":
            raise ValueError("TPE参数必须完整提供且不允许额外字段")
        if not isinstance(value["search_space"], dict) or set(value["search_space"]) - {"lr", "batch_size", "kernel_size", "component_definition"}:
            raise ValueError("TPE仅支持lr、batch_size、kernel_size及完整component_definition候选列表")
        space = dict(value["search_space"])
        base = {"epochs": 1}
        version = "finite-tpe-replay-v1"
        if "component_definition" in space:
            from dsnnml.domain.cnn_architecture import validate_cnn_definition

            choices = space["component_definition"]
            if not isinstance(choices, list) or not 1 <= len(choices) <= 16:
                raise ValueError("架构候选须为1～16个完整定义")
            space["component_definition"] = [validate_cnn_definition(item) for item in choices]
            # Context-free structural checks only; the order compiler validates
            # the actual base identity, axes, variables and parameter count.
            base.update(component_definition=space["component_definition"][0],
                        input_variables=["input"], output_variables=["output"])
            version = "finite-tpe-architecture-replay-v1"
        # One epoch checks only context-free bounds. Actual architecture and
        # epochs remain the immutable order compiler's responsibility.
        plan_cnn_search({**base, "hpo": {**{key: value[key] for key in
                        ("max_trials", "timeout_seconds", "seed")}, "search_space": space}})
        _validate({"version": version, "optuna_version": "4.5.0",
                   "space": space, "seed": value["seed"],
                   "startup_trials": value["startup_trials"], "max_trials": value["max_trials"],
                   "max_suggestions": value["max_suggestions"]}, [])
        limit = value["max_reserved_epochs"]
        if type(limit) is not int or not 1 <= limit <= 256 or limit < value["max_trials"]:
            raise ValueError("TPE累计epoch预算至少覆盖每个候选一个epoch且不超过256")
        return value


class TPEPreflightCapabilities(BaseModel):
    model_config = {"extra": "forbid", "json_schema_extra": _chinese_descriptions}
    contract: Literal["cnn-tpe-preflight-capabilities-v1"] = Field(..., description="预检能力发现合同，不是执行合同或任务许可")
    configuration_endpoint: Literal["/cnn/tpe/preflight/configuration"] = Field(..., description="POST配置预检入口，不读取训练数据")
    data_endpoint: Literal["/cnn/tpe/preflight/data"] = Field(..., description="POST隔离数据预检入口，需维护者配置目录且运行环境满足要求")
    data_directories_configured: bool = Field(..., strict=True, description="本服务已配置非空数据允许目录；不证明目录当前可读、数据有效或运行环境满足要求")
    runtime_checked: Literal[False] = Field(..., description="能力查询不检查操作系统、管理器或训练依赖；每次预检另行检查实际环境，不授予执行资格")
    training_submission_supported: Literal[True] = Field(..., description="已实现专用独立CNN CPU/ONNX TPE提交入口；当前仅Windows默认thread管理器与自有节点进程，不代表本机已启用或通用生产单接口支持TPE")
    training_submission_enabled: bool = Field(..., strict=True, description="仅反映本机维护者配置的提交开关，不证明操作系统或运行环境可用；即使为true，实际请求仍须通过数据与环境检查")
    submission_endpoint: Literal["/cnn/tpe/orders"] = Field(..., description="专用POST提交入口；不是通用production-orders接口")
    failure_retry_supported: Literal[True] = Field(..., description="已实现专用失败恢复入口；仅接受支持的已关闭失败TPE来源，仍须验证检查点与预算")
    failure_retry_enabled: bool = Field(..., strict=True, description="本机维护者是否启用TPE恢复，与提交开关一致")
    retry_endpoint_template: Literal["/cnn/tpe/jobs/{job_id}/retry"] = Field(..., description="POST失败恢复入口，job_id为直接失败来源；不修改训练参数")
    http_cancellation_supported: Literal[False] = Field(..., description="没有独立HTTP预检取消句柄")
    client_disconnect_cancels: Literal[False] = Field(..., description="客户端断开不会自动取消预检；服务端继续有界监督")
    max_timeout_seconds: Literal[45] = Field(..., description="数据预检可配置的最大超时秒数，不是训练预算")
    default_timeout_seconds: Literal[30] = Field(..., description="数据预检默认超时秒数")
    parameter_schema: Dict[str, Any] = Field(..., description="TPE参数JSON Schema，带中文说明；通过它不等于完整订单或数据有效")


class TPESeededCapabilities(BaseModel):
    model_config = {"extra": "forbid", "json_schema_extra": _chinese_descriptions}
    contract: Literal["cnn-seeded-tpe-capabilities-v1"] = Field(..., description="多种子根订单能力发现合同，不是执行许可")
    training_submission_supported: Literal[True] = Field(..., description="代码已支持专用多种子根订单提交；当前仅Windows默认thread管理器与自有节点进程，不是任意组合或通用生产单入口")
    training_submission_enabled: bool = Field(..., strict=True, description="仅反映维护者独立提交开关，不证明操作系统、运行环境和数据已通过检查；为true不授予执行资格")
    data_directories_configured: bool = Field(..., strict=True, description="已配置非空允许目录；不保证数据当前可读或有效")
    runtime_checked: Literal[False] = Field(..., description="查询不检查操作系统、管理器或训练依赖，不执行数据检查或创建Run；实际提交仍须检查运行环境")
    submission_endpoint: Literal["/cnn/tpe/seeded/orders"] = Field(..., description="POST多种子根订单专用入口")
    failure_retry_supported: Literal[True] = Field(..., description="支持已闭合训练失败根Run及训练失败/异常退出/准备失败闭合子Run的多代恢复；已闭合明确导出/发布失败根Run、明确交付失败子Run及已提交并闭合的仅交付导入失败子Run支持新Run仅交付恢复，不重新训练；须重验实际停止、完整数值来源和累计预算，不保证短预算内完成")
    failure_retry_enabled: bool = Field(..., strict=True, description="维护者独立恢复开关，默认关闭；根订单/单种子开关不会启用恢复")
    retry_endpoint_template: Literal["/cnn/tpe/seeded/jobs/{job_id}/retry"] = Field(..., description="POST多种子专用恢复入口；不能使用单种子或通用重试接口")
    retry_scope: Literal["closed_training_preparation_or_delivery_failure_lineage"] = Field(..., description="已闭合训练失败根Run、已闭合明确导出/发布失败根Run及已证明训练失败/异常退出/准备失败或明确导出/发布失败的failed子Run；根交付失败须有已提交failed结算、实际停止、受保护闭合与历史终态重验；仅交付导入失败须结算并闭合，从完整祖先重新导入，保留直接父谱系与累计账目，不复用半成品；交付恢复不重新训练、不增加epoch预留；保留部分产物、祖先证据及累计耗时；仅交付来源预算耗尽时登记前422拒绝，不创建新Run；凭据落盘但数据库提交不确定时保留原凭据并需维护者协调，不自动闭合或重新派发；停止证明缺失、取消、未闭合、提交不确定及异常退出根Run不支持")
    automatic_restart_supported: Literal[False] = Field(..., description="服务重启不自动重派发未完成多种子任务；须核对协调状态")
    standalone_preflight_supported: Literal[False] = Field(..., description="现有独立TPE预检接口仅接受单种子；多种子提交内部仍执行检查")
    parameter_schema: Dict[str, Any] = Field(..., description="多种子TPE参数JSON Schema及中文说明；不等同完整订单校验")


class TPEMultiCapabilities(BaseModel):
    model_config = {"extra": "forbid", "json_schema_extra": _chinese_descriptions}
    contract: Literal["cnn-multi-tpe-capabilities-v1"] = Field(..., description="双目标CNN TPE接入能力合同；不是执行许可或环境检查结果")
    training_submission_supported: Literal[True] = Field(..., description="支持专用CPU/ONNX独立CNN双目标根订单；当前仅Windows默认thread管理器与自有节点进程，不支持任意目标、组合图或多种子重复")
    training_submission_enabled: bool = Field(..., strict=True, description="仅反映维护者独立根提交开关，默认关闭，不证明操作系统或运行环境可用；单目标与多种子开关不启用此能力")
    failure_retry_supported: Literal[True] = Field(..., description="支持实际已闭合失败谱系的训练续接或仅交付恢复；重验完整祖先、检查点、累计预算和最终证明，仅交付不重新训练")
    failure_retry_enabled: bool = Field(..., strict=True, description="维护者独立恢复开关，默认关闭；根提交开关不启用恢复")
    data_directories_configured: bool = Field(..., strict=True, description="维护者已配置非空数据允许目录，不保证数据当前可读或有效")
    runtime_checked: Literal[False] = Field(..., description="能力查询不检查操作系统、管理器、依赖或数据、不创建Run；实际提交仍须通过运行环境及目录授权检查")
    submission_endpoint: Literal["/cnn/tpe/multi/orders"] = Field(..., description="POST双目标根订单专用入口，不能使用通用production-orders或其它TPE入口")
    retry_endpoint_template: Literal["/cnn/tpe/multi/jobs/{job_id}/retry"] = Field(..., description="POST失败恢复入口，job_id只能引用直接失败来源；请求只接受幂等键和审计原因")
    retry_scope: Literal["closed_training_preparation_or_delivery_failure_lineage"] = Field(..., description="支持已证明关闭的训练、准备、导出、发布、仅交付导入及最终化失败；保留全部祖先、部分产物与累计账目；缺少实际停止证明、预算耗尽、取消或提交不确定时拒绝自动恢复，须核对协调状态")
    automatic_restart_supported: Literal[False] = Field(..., description="服务重启不自动重新派发；同键重放只返回原Run，队列拒绝留下的pending登记也不再次派发")
    standalone_preflight_supported: Literal[False] = Field(..., description="现有独立TPE预检只支持单目标；双目标受理内部执行配置与数据观察")
    parameter_schema: Dict[str, Any] = Field(..., description="双目标TPE参数Schema及中文说明；固定最小化验证标准化MSE和可训练参数量，预先指定交付优先级，不证明完整订单有效或精度达标")


class TPEConfigurationPreview(BaseModel):
    """Configuration observation only, never a data check or execution ticket."""

    model_config = {"extra": "forbid", "json_schema_extra": _chinese_descriptions}
    contract: Literal["cnn-tpe-order-v1"] = Field(..., description="CNN串行TPE订单合同；专用受理默认关闭，合同或预检报告不代表维护者已启用或授予执行权")
    configuration_valid: Literal[True] = Field(..., description="当前完整订单配置编译通过；不证明数据有效或训练可完成")
    runtime_versions: Dict[str, StrictStr] = Field(..., description="本次观察到的运行依赖版本；不是长期有效的执行许可")
    order_fingerprint: str = Field(..., strict=True, pattern=r"^[0-9a-f]{64}$", description="当前订单合同指纹；不是Run ID或数据摘要")
    data_validation: Literal["not_performed"] = Field(..., description="配置预检不读取训练数据；数据预检须单独执行")
    dispatch_authorized: Literal[False] = Field(..., description="固定false：预检绝不授予执行权或登记任务")
    writes_performed: Literal[False] = Field(..., description="固定false：不写入订单、Run或训练工作区")

    @model_validator(mode="before")
    @classmethod
    def exact_observation(cls, value):
        if not isinstance(value, dict) or any(value.get(key) is not expected for key, expected in
                (("configuration_valid", True), ("dispatch_authorized", False), ("writes_performed", False))):
            raise ValueError("预检布尔字段必须使用严格固定值")
        versions = value.get("runtime_versions")
        if not isinstance(versions, dict) or set(versions) != {"optuna", "torch", "numpy", "onnx", "onnxruntime"}:
            raise ValueError("预检依赖版本集合不完整")
        return value


class TPEDataPreview(TPEConfigurationPreview):
    """Bounded data observation, not a dataset lease or execution permission."""

    data_validation: Literal["observed_valid"] = Field(..., description="本次观察的数据检查通过；不保证源文件后续不变")
    writes_performed: Literal[True] = Field(..., description="固定true：隔离预检写过临时报告，不表示修改订单或训练数据")
    dataset_sha256: str = Field(..., strict=True, pattern=r"^[0-9a-f]{64}$", description="本次实际读取数据文件的SHA256；不等于预留不可变数据版本")
    split_rows: Dict[str, StrictInt] = Field(..., description="train、validation、test三个分区的正整数样本数")
    input_channels: int = Field(..., strict=True, gt=0, description="实际数据输入通道数")
    output_variables: int = Field(..., strict=True, gt=0, description="实际数据输出变量数")
    spatial_shape: List[StrictInt] = Field(..., min_length=1, max_length=3, description="实际网格空间尺寸；1～3个正整数，不包含样本或通道维")
    data_identity_reserved: Literal[False] = Field(..., description="固定false：没有锁定文件或取得数据租约")
    inspection_mode: Literal["owned_process"] = Field(..., description="由受控独立子进程完成观察")
    process_stopped: Literal[True] = Field(..., description="已验证本次预检进程树停止；不是其他训练进程或跨实例状态证明")
    write_scope: Literal["temporary_report_only"] = Field(..., description="写入仅限预检临时报告")
    persistent_state_modified: Literal[False] = Field(..., description="固定false：不创建或修改持久化Run/订单")

    @model_validator(mode="before")
    @classmethod
    def exact_observation(cls, value):
        if not isinstance(value, dict) or any(value.get(key) is not expected for key, expected in
                (("writes_performed", True), ("data_identity_reserved", False),
                 ("persistent_state_modified", False), ("process_stopped", True))):
            raise ValueError("数据预检固定布尔字段无效")
        configuration = {key: value.get(key) for key in TPEConfigurationPreview.model_fields}
        configuration.update(data_validation="not_performed", writes_performed=False)
        TPEConfigurationPreview.model_validate(configuration)
        rows, shape = value.get("split_rows"), value.get("spatial_shape")
        if (not isinstance(rows, dict) or set(rows) != {"train", "validation", "test"}
                or not isinstance(shape, list)
                or any(type(v) is not int or v <= 0 for v in [*rows.values(), *shape])):
            raise ValueError("数据预检样本数或空间形状无效")
        return value
