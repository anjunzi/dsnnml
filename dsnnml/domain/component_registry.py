"""Canonical component catalog exposed to recipe editors.

The catalog deliberately distinguishes code that exists in the algorithm
library from code already wired into the production runner.  This prevents a
UI from advertising every importable class as a production-ready component.
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import Any, Literal

from dsnnml.domain.image_classification import COMPONENT as IMAGE_COMPONENT
from dsnnml.domain.image_classification import PARAMETERS as IMAGE_PARAMETERS
from dsnnml.domain.image_classification import SHAPE as IMAGE_SHAPE
from dsnnml.domain.modal_parameters import DEFAULTS as MODAL_DEFAULTS

CapabilityStatus = Literal["production", "library", "planned"]
COMPONENT_CATALOG_SCHEMA_VERSION = "2.0"


_TYPE_SCHEMAS: _typing.Dict[str, _typing.Dict[str, Any]] = {
    "bool": {"type": "boolean"},
    "float": {"type": "number"},
    "int": {"type": "integer"},
    "str": {"type": "string"},
    "list[int]": {"type": "array", "items": {"type": "integer"}},
    "list[str]": {"type": "array", "items": {"type": "string"}},
}


def _json_schema_for(type_name: str) -> _typing.Dict[str, Any]:
    """Translate an internal type label into a standard JSON Schema fragment."""

    from dsnnml.domain.algorithm_definition import CONTRACTS, algorithm_definition_schema

    if type_name.endswith("_definition") and type_name[:-11] in CONTRACTS:
        return algorithm_definition_schema(type_name[:-11])

    if type_name == "gnn_definition":
        from dsnnml.domain.gnn_architecture import gnn_definition_schema

        return gnn_definition_schema()

    if type_name == "sac_definition":
        from dsnnml.domain.sac_architecture import sac_definition_schema

        return sac_definition_schema()

    if type_name == "cnn_definition":
        from dsnnml.domain.cnn_architecture import cnn_definition_schema

        return cnn_definition_schema()

    if type_name == "lstm_definition":
        from dsnnml.domain.lstm_architecture import lstm_definition_schema

        return lstm_definition_schema()

    if type_name == "transformer_definition":
        from dsnnml.domain.transformer_architecture import transformer_definition_schema

        return transformer_definition_schema()
    if type_name == "anomaly_hpo":
        from dsnnml.domain.anomaly_search import anomaly_search_schema

        return anomaly_search_schema()
    if type_name == "cnn_hpo":
        from dsnnml.domain.cnn_search import cnn_search_schema

        return cnn_search_schema()

    nullable = type_name.endswith("|null")
    base_name = type_name[: -len("|null")] if nullable else type_name
    schema = dict(_TYPE_SCHEMAS.get(base_name, {}))
    if not schema:
        return {}
    if nullable:
        schema["type"] = [schema["type"], "null"]
    return schema


@dataclass(frozen=True)
class PortCapability:
    """One named port in a component usage contract."""

    name: str
    data_kind: str
    required: bool = True
    artifact_formats: _typing.Tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {
            "name": self.name,
            "data_kind": self.data_kind,
            "required": self.required,
            "artifact_formats": list(self.artifact_formats),
            "description": self.description,
        }


@dataclass(frozen=True)
class NodeContractCapability:
    """Ports and parameters for one supported way of using a component."""

    contract_id: str
    description: str = ""
    execution_shapes: _typing.Tuple[str, ...] = ()
    recipe_ids: _typing.Tuple[str, ...] = ()
    input_ports: _typing.Tuple[PortCapability, ...] = ()
    output_ports: _typing.Tuple[PortCapability, ...] = ()
    parameter_names: _typing.Tuple[str, ...] = ()

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "description": self.description,
            "execution_shapes": list(self.execution_shapes),
            "recipe_ids": list(self.recipe_ids),
            "input_ports": [port.to_dict() for port in self.input_ports],
            "output_ports": [port.to_dict() for port in self.output_ports],
            "parameter_names": list(self.parameter_names),
        }


@dataclass(frozen=True)
class ComponentCapability:
    component: str
    display_name: str
    kind: str
    status: CapabilityStatus
    trainable: bool = False
    training_only: bool = False
    export_formats: _typing.Tuple[str, ...] = ()
    planned_formats: _typing.Tuple[str, ...] = ()
    readiness_checks: _typing.Tuple[str, ...] = ()
    parameter_types: _typing.Dict[str, str] = field(default_factory=dict)
    default_parameters: _typing.Dict[str, Any] = field(default_factory=dict)
    required_parameters: _typing.Tuple[str, ...] = ()
    parameter_descriptions: _typing.Dict[str, str] = field(default_factory=dict)
    node_contracts_complete: bool = True
    node_contracts: _typing.Tuple[NodeContractCapability, ...] = ()
    description: str = ""

    def to_dict(self) -> _typing.Dict[str, Any]:
        properties = {}
        from dsnnml.domain.parameter_localization import localized_parameter_schema

        for name, type_name in self.parameter_types.items():
            schema = _json_schema_for(type_name)
            description = self.parameter_descriptions.get(name)
            if description:
                schema["description"] = description
            if name in self.default_parameters:
                schema["default"] = self.default_parameters[name]
            properties[name] = localized_parameter_schema(name, schema, description or "")
        constraints = {}
        if self.component == IMAGE_COMPONENT:
            for name, (lo, hi, _) in IMAGE_PARAMETERS.items():
                properties[name].update(minimum=lo, maximum=hi)
        if self.component == "ModalTruncationCompensator":
            for name in ("n_low", "hidden", "epochs", "batch_size", "early_stopping_patience"):
                properties[name]["minimum"] = 1
            properties["n_low"]["maximum"] = 511
            properties["hidden"]["maximum"] = 1024
            properties["seed"].update(minimum=0, maximum=2**32 - 1)
            properties["lr_scheduler"]["enum"] = ["none", "cosine"]
            properties["lr"]["exclusiveMinimum"] = 0
            properties["grad_clip"]["exclusiveMinimum"] = 0
            properties["early_stopping_min_delta"]["minimum"] = 0
        if self.component == "SACAgent":
            constraints["not"] = {"required": ["component_definition", "hidden"]}
        if self.component == "CNNFieldEncoder":
            from dsnnml.domain.cnn_geometry import spatial_constraints
            constraints["allOf"] = spatial_constraints(nested_definition=True)
            for name in ("grid_length", "grid_depth", "grid_height", "grid_width"):
                properties[name]["minimum"] = 2
        return {
            "component": self.component,
            "display_name": self.display_name,
            "kind": self.kind,
            "status": self.status,
            "trainable": self.trainable,
            "training_only": self.training_only,
            "export_formats": list(self.export_formats),
            "planned_formats": list(self.planned_formats),
            "readiness_checks": list(self.readiness_checks),
            "parameter_schema": {
                "type": "object",
                **({"required": list(self.required_parameters)} if self.required_parameters else {}),
                "additionalProperties": False,
                "properties": properties,
                **constraints,
            },
            "default_parameters": dict(self.default_parameters),
            "node_contracts_complete": self.node_contracts_complete,
            "node_contracts": [contract.to_dict() for contract in self.node_contracts],
            "description": self.description,
        }


def _port(
    name: str,
    data_kind: str,
    *artifact_formats: str,
    description: str,
) -> PortCapability:
    return PortCapability(
        name=name,
        data_kind=data_kind,
        artifact_formats=artifact_formats,
        description=description,
    )


_CATALOG = (
    ComponentCapability(
        component=IMAGE_COMPONENT, display_name="ResNet-18 图片分类（CIFAR-100 基准）",
        kind="neural_network", status="production", trainable=True, export_formats=("onnx",),
        parameter_types={"epochs": "int", "batch_size": "int", "lr": "float", "seed": "int"},
        default_parameters={name: spec[2] for name, spec in IMAGE_PARAMETERS.items()},
        parameter_descriptions={"epochs": "最大训练轮数，只用验证集选择最佳轮次。",
                                "batch_size": "CPU 训练批大小，与 ONNX 推理批大小无关。",
                                "lr": "训练使用的学习率。", "seed": "训练初始化和训练分区打乱种子。"},
        node_contracts=(NodeContractCapability(
            contract_id="standalone_cifar100_classification", execution_shapes=(IMAGE_SHAPE,),
            description="独立分类，固定 RGB 32×32、100 类；仅 Linux CPU、本地子集和 fresh ONNX。",
            input_ports=(_port("training_data", "dataset", "npz", description="固定版本 CIFAR-100 千张子集。"),),
            output_ports=(_port("predictions", "model", "onnx", description="100 类有序 logits 的 ONNX 模型。"),),
            parameter_names=tuple(IMAGE_PARAMETERS),
        ),),
        description="固定 ResNet-18，独立于网格 CNN；不支持 GPU、续训、对象存储或架构编辑。",
    ),
    ComponentCapability(
        component="ModalTruncationCompensator", display_name="POD 模态截断补偿",
        kind="neural_network", status="production", trainable=True, export_formats=("onnx",),
        required_parameters=("n_low",), default_parameters=dict(MODAL_DEFAULTS),
        parameter_types={"n_low": "int", "hidden": "int", "epochs": "int", "batch_size": "int",
                         "seed": "int", "lr": "float", "lr_scheduler": "str",
                         "early_stopping_patience": "int", "early_stopping_min_delta": "float",
                         "grad_clip": "float|null"},
        parameter_descriptions={
            "n_low": "输入低阶模态数，1至511且必须小于数据POD秩R；输出为其余R-n_low个高阶系数。",
            "hidden": "三层前馈网络的两个隐藏层宽度，1至1024；两层使用相同宽度，没有残差跳连。",
            "lr_scheduler": "学习率调度方式：none不调度，cosine按固定总轮数余弦调度。",
            "early_stopping_min_delta": "验证损失视为改善所需的最小变化量，有限非负数。",
            "grad_clip": "梯度范数裁剪阈值，有限正数；null表示关闭裁剪。",
        },
        node_contracts=(NodeContractCapability(
            contract_id="standalone_modal_compensation", description="独立CPU分阶段系数补偿，不支持任意组合。",
            execution_shapes=("modal_compensation_v1",), recipe_ids=("modal-coefficients-v1",),
            input_ports=(_port("training_data", "dataset", "npz", description="modal-supervision-npz-v1固定POD、快照及显式训练/验证/留出分区。"),),
            output_ports=(_port("high_coefficients", "model", "onnx", description="无状态低阶到高阶系数映射；不是完整物理场重建。"),),
            parameter_names=("n_low", *MODAL_DEFAULTS),
        ),),
        description="独立CPU/AdamW模态系数补偿；支持完整epoch失败续训和ONNX交付。固定POD基底，不认证POD拟合无泄漏或物理稳定；不支持GPU、架构派生、微调或任意组合。",
    ),
    ComponentCapability(
        component="PODIdentification", display_name="POD 采样动力学辨识", kind="reduction",
        status="production", export_formats=("bundle",),
        parameter_types={"sample_period_seconds": "float"}, required_parameters=("sample_period_seconds",),
        parameter_descriptions={"sample_period_seconds": "有限正数秒，匹配所有轨迹；固定基底最小二乘辨识，不是学习率或epoch。"},
        node_contracts=(NodeContractCapability(contract_id="standalone_pod_identification",
            description="独立CPU固定基底辨识；training_N/evaluation_N各从0连续编号1至128条，以下为最小端口集合。",
            execution_shapes=("reduction",),
            input_ports=(_port("basis", "dataset", "npz", description="pod-identification-basis-v1固定基底"),
                         _port("training_0", "dataset", "npz", description="训练轨迹，更多端口连续编号"),
                         _port("evaluation_0", "dataset", "npz", description="独立验收轨迹，更多端口连续编号")),
            output_ports=(_port("identification", "model", "zip", description="离散仿射辨识包"),),
            parameter_names=("sample_period_seconds",)),),
        description="Fixed-basis CPU least squares; trainable=false denotes no gradient optimizer. Bundle only."),
    ComponentCapability(
        component="PODProjection", display_name="POD 连续源算子投影", kind="reduction",
        status="production", export_formats=("bundle",),
        parameter_types={"sample_period_seconds": "float"}, required_parameters=("sample_period_seconds",),
        parameter_descriptions={"sample_period_seconds": "固定推进周期，有限正数秒；区间控制零阶保持，不进行训练或自动单位换算。"},
        node_contracts=(NodeContractCapability(contract_id="standalone_pod_projection",
            description="独立固定源算子/基底投影和轨迹评估，不是快照POD或采样辨识。",
            execution_shapes=("reduction",),
            input_ports=(_port("source", "dataset", "npz", description="pod-continuous-source-v1：连续A/B/C/D"),
                         _port("basis", "dataset", "npz", description="pod-fixed-basis-v1：固定basis/mean"),
                         _port("trajectory", "dataset", "npz", description="pod-projection-trajectory-v1：绑定投影包的验收轨迹")),
            output_ports=(_port("projection", "model", "zip", description="固定时间仿射POD投影包"),),
            parameter_names=("sample_period_seconds",)),),
        description="CPU continuous source projection with fixed POD; no fitting, checkpoint, ONNX or FMU."),
    ComponentCapability(
        component="LSTMBlackbox",
        display_name="LSTM 时序黑匣",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        planned_formats=("fmu",),
        readiness_checks=("fmu_emulation",),
        parameter_descriptions={
            "component_definition": "固定LSTM定义；支持独立CPU、单固定PINNConstraint物理约束或派生POD/LSTM/Decoder同网格CPU组合。与hidden_dims/dropout/attention_heads/hpo互斥；物理规则/权重/变量冻结，不是任意PDE；同网格窗口由temporal_data定义，候选冻结父基底与归一化，不自动发布。",
            "checkpoint_interval_batches": "非负整数，省略或0保持整轮恢复；正数每N次完整更新及尾批保存，仅显式CPU：独立LSTM、预置/自定义LSTM附单固定PINN、固定同网格POD/LSTM、冻结CNN→LSTM（仅LSTM更新）。候选沿父配方，同网格候选也可用temporal_checkpoint_interval_batches设置。增加写盘开销，校验本单/直接来源的数据、排列、优化器及随机状态；坏来源拒绝，不搜索全局。",
            "seed": "非负整数且小于 2**32；独立黑匣省略时为 0，同网格时序场省略时为 42；不保证跨设备逐位一致。",
            "incremental": "候选API生成的受控父身份；独立及单固定PINN约束LSTM冻结窗口/父归一化并用新AdamW，物理候选另冻结定义/变量单位/规则及权重。同网格POD/LSTM冻结POD/系数尺度/测点顺序/采样间隔并用新Adam；支持固定旧新数据配对评估，不支持任意组合或PDE，不自动发布。",
        },
        parameter_types={
            "input_variables": "list[str]",
            "component_definition": "lstm_definition",
            "checkpoint_interval_batches": "int",
            "seed": "int",
            "incremental": "dict",
            "output_variables": "list[str]",
            "hidden_dims": "list[int]",
            "attention_heads": "int",
            "seq_len": "int",
            "stride": "int",
            "dropout": "float",
            "epochs": "int",
            "batch_size": "int",
            "lr": "float",
        },
        default_parameters={
            "hidden_dims": [256, 128, 64],
            "attention_heads": 4,
            "seq_len": 200,
            "stride": 1,
            "dropout": 0.1,
            "epochs": 100,
            "batch_size": 64,
            "lr": 0.0003,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="same_grid_temporal_network",
                description="同网格时序场系数一步预测；POD 基底冻结，完整阶段可复用，暂不支持 epoch 续训。",
                execution_shapes=("same_grid_temporal_v1",), recipe_ids=("same-grid-temporal-staged-v1",),
                input_ports=(_port("coefficients", "stage_output", "pytorch", description="绑定源数据和轴顺序的已拟合 POD 阶段文件。"),),
                output_ports=(_port("predicted_coefficients", "stage_output", "pytorch", description="自包含 POD/LSTM 推理权重，不是裸系数数组或训练中检查点。"),),
                parameter_names=("component_definition", "hidden_dims", "epochs", "batch_size", "lr", "seed", "dropout"),
            ),
            NodeContractCapability(
                contract_id="blackbox_training",
                description="单节点时序黑匣训练与 ONNX 交付。",
                execution_shapes=("blackbox",),
                recipe_ids=("blackbox-lstm-v1",),
                input_ports=(
                    _port(
                        "training_data",
                        "dataset",
                        "parquet",
                        description="包含输入、输出及可选时间列的训练表。",
                    ),
                ),
                output_ports=(
                    _port(
                        "predictions",
                        "model",
                        "onnx",
                        description="完成训练后交付的时序预测模型。",
                    ),
                ),
                parameter_names=(
                    "input_variables",
                    "component_definition",
                    "checkpoint_interval_batches",
                    "seed",
                    "incremental",
                    "output_variables",
                    "hidden_dims",
                    "attention_heads",
                    "seq_len",
                    "stride",
                    "dropout",
                    "epochs",
                    "batch_size",
                    "lr",
                ),
            ),
        ),
    ),
    ComponentCapability(
        component="FieldSurrogate",
        display_name="POD+LSTM+RBF 时序场代理",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        planned_formats=("fmu",),
        parameter_types={
            "n_modes": "int|null",
            "energy_threshold": "float",
            "hidden_dims": "list[int]",
            "seq_len": "int",
            "stride": "int",
            "dropout": "float",
            "epochs": "int",
            "lr": "float",
            "batch_size": "int",
            "seed": "int",
            "incremental": "dict",
        },
        parameter_descriptions={
            "seed": "仅候选训练使用的随机种子，0 至 2^32-1；普通训练不接受此字段。",
            "incremental": "固定 FieldSurrogate 候选父身份与可选旧/新场景评估；冻结 POD/RBF/归一化/坐标/窗口，仅继承 LSTM 权重并新建 AdamW。仅 CPU，完整 epoch 重试，不自动发布。",
        },
        default_parameters={
            "n_modes": 8,
            "energy_threshold": 0.99,
            "hidden_dims": [64, 32],
            "seq_len": 16,
            "stride": 1,
            "dropout": 0.1,
            "epochs": 20,
            "lr": 0.001,
            "batch_size": 16,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="fixed_temporal_field_surrogate",
                description="固定 POD+LSTM+RBF 组合的单节点生产契约。",
                execution_shapes=("field_surrogate",),
                recipe_ids=("field-surrogate-pod-lstm-rbf-v1",),
                input_ports=(
                    _port(
                        "training_data",
                        "dataset",
                        "npz",
                        description="条件、粗网格场、稠密场及坐标组成的 NPZ 数据。",
                    ),
                ),
                output_ports=(
                    _port(
                        "dense_field",
                        "model",
                        "onnx",
                        description="从当前条件及显式 LSTM h/c 状态预测密场，并返回下一步状态；不以历史场作输入。",
                    ),
                ),
                parameter_names=(
                    "n_modes",
                    "energy_threshold",
                    "hidden_dims",
                    "seq_len",
                    "stride",
                    "dropout",
                    "epochs",
                    "lr",
                    "batch_size",
                    "seed",
                    "incremental",
                ),
            ),
        ),
        description=(
            "Fixed composite production model: POD encodes coarse fields, "
            "LSTM learns modal dynamics, and RBF reconstructs the dense field."
        ),
    ),
    ComponentCapability(
        component="GNNTopologyModel",
        display_name="GNN 拓扑代理",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        parameter_types={
            "component_definition": "gnn_definition",
            "condition_variables": "list[str]",
            "field_variables": "list[str]",
            "n_rings": "int",
            "n_sectors": "int",
            "n_vars": "int",
            "hidden_dim": "int",
            "n_layers": "int",
            "dropout": "float",
            "aggregator": "str",
            "epochs": "int",
            "lr": "float",
            "early_stopping_patience": "int",
            "train_ratio": "float",
            "val_ratio": "float",
            "test_ratio": "float",
            "split_seed": "int",
            "incremental": "dict",
            "batch_size": "int",
            "seed": "int",
            "checkpoint_interval_batches": "int",
        },
        parameter_descriptions={
            "component_definition": "受控GNN内部定义；仅CPU固定POD/GNN/Decoder，可附单固定单变量场PINNConstraint。与hidden_dim/n_layers/dropout/aggregator/n_heads/attn_leaky_slope/hpo互斥；拓扑、POD及物理规则仍由数据配方绑定，不是任意图或PDE。",
            "incremental": "仅非 HPO 的固定 POD→GNN→PODDecoder 候选，可附单个冻结规则的场 PINN；由 candidates API 生成固定父身份与可选 assessment。冻结父 POD、拓扑、变量、切分及物理规则/权重，新 Adam/调度器；不自动发布。",
            "batch_size": "候选专用整数 1–1024，候选 API 默认 16；用于训练、验证与完整场评估分批。普通 GNN 全批训练不接受此字段，不自动代填到普通配方。",
            "seed": "候选专用随机种子 0–2**32-1，候选 API 默认 42；不改变冻结的 split_seed。普通 GNN 不接受此字段，不承诺跨设备逐位一致。",
            "checkpoint_interval_batches": "仅固定POD/GNN候选；0按完整轮保存，正整数每N个完整更新及尾批保存，仅显式CPU。候选API使用gnn_checkpoint_interval_batches设置；普通GNN不接受。",
        },
        default_parameters={
            "n_rings": 8,
            "n_sectors": 24,
            "n_vars": 1,
            "hidden_dim": 64,
            "n_layers": 3,
            "dropout": 0.1,
            "aggregator": "sage",
            "epochs": 400,
            "lr": 0.005,
            "early_stopping_patience": 40,
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "split_seed": 42,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="staged_field_network",
                description="显式场代理中接收 POD 系数和工况条件的 GNN 节点。",
                execution_shapes=("field_surrogate",),
                recipe_ids=("field-surrogate-staged-v1",),
                input_ports=(
                    _port(
                        "coefficients",
                        "stage_output",
                        "application/x-pytorch",
                        description="POD 编码节点产生的模态系数。",
                    ),
                    _port(
                        "conditions",
                        "dataset",
                        "npz",
                        description="与场快照对齐的工况条件。",
                    ),
                ),
                output_ports=(
                    _port(
                        "predicted_coefficients",
                        "stage_output",
                        "application/x-pytorch",
                        description="供 POD 解码器消费的预测模态系数。",
                    ),
                ),
                parameter_names=(
                    "condition_variables",
                    "component_definition",
                    "field_variables",
                    "n_rings",
                    "n_sectors",
                    "n_vars",
                    "hidden_dim",
                    "n_layers",
                    "dropout",
                    "aggregator",
                    "epochs",
                    "lr",
                    "early_stopping_patience",
                    "train_ratio",
                    "val_ratio",
                    "test_ratio",
                    "split_seed",
                    "incremental",
                    "batch_size",
                    "seed",
                    "checkpoint_interval_batches",
                ),
            ),
        ),
    ),
    ComponentCapability(
        component="PINNConstraint",
        display_name="物理约束训练",
        kind="physics_constraint",
        status="production",
        training_only=True,
        parameter_types={
            "target_node": "str",
            "equations": "list[str]",
            "lambda_pde": "float",
            "weight_strategy": "str",
        },
        default_parameters={"lambda_pde": 0.1},
        node_contracts=(
            NodeContractCapability(
                contract_id="attached_training_constraint",
                description="通过 target_node 附着到网络；不创建数据边或推理输出。",
                execution_shapes=("field_surrogate",),
                recipe_ids=("field-surrogate-staged-v1",),
                parameter_names=(
                    "target_node",
                    "equations",
                    "lambda_pde",
                    "weight_strategy",
                ),
            ),
        ),
        description="Attached to a trainable network; it is not an inference model.",
    ),
    ComponentCapability(
        component="PODReducer",
        display_name="POD 降维",
        kind="reduction",
        status="production",
        export_formats=("bundle",),
        parameter_types={
            "component_definition": "PODReducer_definition",
            "energy_threshold": "float",
            "n_modes": "int|null",
            "columns": "list[str]|null",
            "time_column": "str|null",
        },
        parameter_descriptions={"component_definition": "固定POD派生配置；支持独立CPU及派生POD→自定义GNN或同网格LSTM→Decoder固定CPU组合。GNN组合可附单固定场PINN，同网格LSTM组合仍无PINN；与同名字段互斥，无HPO，候选冻结父基底及归一化。"},
        default_parameters={
            "energy_threshold": 0.99,
            "n_modes": None,
            "columns": None,
            "time_column": None,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_reduction",
                description="独立离线 POD 降维，交付可下载 bundle。",
                execution_shapes=("reduction",),
                recipe_ids=("reduction-pod-v1",),
                input_ports=(
                    _port(
                        "snapshots",
                        "dataset",
                        "parquet",
                        description="按时间或样本排列的二维快照矩阵。",
                    ),
                ),
                output_ports=(
                    _port(
                        "bundle",
                        "delivery",
                        "zip",
                        description="包含降维模型、报告和清单的最终交付包。",
                    ),
                ),
                parameter_names=("component_definition",
                    "energy_threshold",
                    "n_modes",
                    "columns",
                    "time_column",
                ),
            ),
            NodeContractCapability(
                contract_id="same_grid_temporal_projection",
                description="同网格时序场训练段拟合 POD；数据轴和切分参数位于 graph.metadata.temporal_data。",
                execution_shapes=("same_grid_temporal_v1",), recipe_ids=("same-grid-temporal-staged-v1",),
                input_ports=(_port("snapshots", "dataset", "npz", description="same-grid-temporal-v1：times(T)、snapshots(T,P,V)，要求 SHA-256。"),),
                output_ports=(_port("coefficients", "stage_output", "pytorch", description="固定基底及源数据身份；下游从同源数据投影得到系数，不重复拟合。"),),
                parameter_names=("component_definition", "n_modes", "energy_threshold"),
            ),
            NodeContractCapability(
                contract_id="staged_field_encoder",
                description="显式场代理编码阶段；派生定义配合自定义GNN的固定CPU组合，可附单固定场PINN，无HPO，不能重复提交阶数/阈值。",
                execution_shapes=("field_surrogate",),
                recipe_ids=("field-surrogate-staged-v1",),
                input_ports=(
                    _port(
                        "snapshots",
                        "dataset",
                        "npz",
                        description="场代理 NPZ 中的场快照。",
                    ),
                ),
                output_ports=(
                    _port(
                        "coefficients",
                        "stage_output",
                        "application/x-pytorch",
                        description="自包含 POD 检查点及模态系数。",
                    ),
                ),
                parameter_names=("component_definition", "energy_threshold", "n_modes"),
            ),
        ),
    ),
    ComponentCapability(
        component="PODDecoder",
        display_name="POD 场重构",
        kind="reconstruction",
        status="production",
        export_formats=("bundle",),
        node_contracts=(
            NodeContractCapability(
                contract_id="same_grid_temporal_decoder",
                description="同网格一步预测的独立测试评估和 ONNX 交付；不交付 FMU。",
                execution_shapes=("same_grid_temporal_v1",), recipe_ids=("same-grid-temporal-staged-v1",),
                input_ports=(_port("coefficients", "stage_output", "pytorch", description="LSTM 节点生成的自包含时序预测模型。"),),
                output_ports=(_port("reconstructed_field", "model", "onnx", description="完整物理历史到下一时刻同网格物理场；无状态整窗调用。"),),
                parameter_names=(),
            ),
            NodeContractCapability(
                contract_id="staged_field_decoder",
                description="显式场代理的终端重构与 ONNX 交付节点。",
                execution_shapes=("field_surrogate",),
                recipe_ids=("field-surrogate-staged-v1",),
                input_ports=(
                    _port(
                        "coefficients",
                        "stage_output",
                        "application/x-pytorch",
                        description="GNN 节点产生的预测模态系数。",
                    ),
                ),
                output_ports=(
                    _port(
                        "reconstructed_field",
                        "model",
                        "onnx",
                        description="最终场重构模型。",
                    ),
                ),
            ),
        ),
    ),
    ComponentCapability(
        component="RBFLifter",
        display_name="RBF 重构",
        kind="reconstruction",
        status="production",
        export_formats=("onnx",),
        parameter_types={
            "component_definition": "RBFLifter_definition",
            "c": "float|null",
            "ridge": "float",
            "field_variables": "list[str]",
        },
        default_parameters={
            "c": None,
            "ridge": 0.000001,
            "field_variables": [],
        },
        parameter_descriptions={
            "component_definition": "固定派生算法配置；仅独立CPU。与定义内同名节点字段互斥，不支持组合/HPO/父权重候选。",
            "c": "RBF 形状参数；为空时根据 fit_samples 自动选择。",
            "ridge": "用于稳定插值矩阵的相对岭正则系数。",
            "field_variables": "场变量名称；数量应与数据通道数一致。",
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_spatial_reconstruction",
                description="离线拟合 RBF 空间升维算子并交付 ONNX。",
                execution_shapes=("reconstruction",),
                recipe_ids=("reconstruction-rbf-v1",),
                input_ports=(
                    _port(
                        "interpolation_data",
                        "dataset",
                        "npz",
                        description=(
                            "包含 source_coords、target_coords、fit_samples、"
                            "validation_source_values 和 validation_target_values。"
                        ),
                    ),
                ),
                output_ports=(
                    _port(
                        "dense_field",
                        "model",
                        "onnx",
                        description="从源网格场值映射到目标网格的无状态 ONNX 算子。",
                    ),
                ),
                parameter_names=("component_definition", "c", "ridge", "field_variables"),
            ),
        ),
        description=(
            "Offline-fitted RBF spatial lifting operator with an ONNX online path."
        ),
    ),
    ComponentCapability(
        component="DMDReducer",
        display_name="DMD 动态模态分解",
        kind="reduction",
        status="production",
        export_formats=("bundle",),
        parameter_types={
            "component_definition": "DMDReducer_definition",
            "energy_threshold": "float",
            "n_modes": "int|null",
            "dt": "float",
            "columns": "list[str]|null",
            "time_column": "str|null",
        },
        parameter_descriptions={"component_definition": "固定派生算法配置；仅独立CPU。与定义内同名节点字段互斥，不支持组合/HPO/父权重候选。"},
        default_parameters={
            "energy_threshold": 0.99,
            "n_modes": None,
            "dt": 1.0,
            "columns": None,
            "time_column": None,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_reduction",
                description="独立离线 DMD 分析，交付可下载 bundle。",
                execution_shapes=("reduction",),
                recipe_ids=("reduction-dmd-v1",),
                input_ports=(
                    _port(
                        "snapshots",
                        "dataset",
                        "parquet",
                        description="按时间排列的二维快照矩阵。",
                    ),
                ),
                output_ports=(
                    _port(
                        "bundle",
                        "delivery",
                        "zip",
                        description="包含 DMD 模型、报告和清单的最终交付包。",
                    ),
                ),
                parameter_names=("component_definition",
                    "energy_threshold",
                    "n_modes",
                    "dt",
                    "columns",
                    "time_column",
                ),
            ),
        ),
        description="Offline dynamic-mode analysis; delivered as a bundle, not ONNX/FMU.",
    ),
    ComponentCapability(
        component="KrylovReducer",
        display_name="Krylov 矩匹配",
        kind="reduction",
        status="production",
        export_formats=("bundle",),
        parameter_types={
            "component_definition": "KrylovReducer_definition",
            "order": "int",
            "expansion_point": "float",
            "frequency_min": "float",
            "frequency_max": "float",
            "frequency_points": "int",
        },
        parameter_descriptions={"component_definition": "固定派生算法配置；仅独立CPU。与定义内同名节点字段互斥，不支持组合/HPO/父权重候选。"},
        default_parameters={
            "order": 8,
            "expansion_point": 0.0,
            "frequency_min": 0.001,
            "frequency_max": 1000.0,
            "frequency_points": 128,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_reduction",
                description="独立 Krylov 状态空间降阶，交付可下载 bundle。",
                execution_shapes=("reduction",),
                recipe_ids=("reduction-krylov-v1",),
                input_ports=(
                    _port(
                        "lti_system",
                        "dataset",
                        "npz",
                        description="包含 A/B/C/D 状态空间矩阵的 NPZ。",
                    ),
                ),
                output_ports=(
                    _port(
                        "bundle",
                        "delivery",
                        "zip",
                        description="包含降阶系统、报告和清单的最终交付包。",
                    ),
                ),
                parameter_names=("component_definition",
                    "order",
                    "expansion_point",
                    "frequency_min",
                    "frequency_max",
                    "frequency_points",
                ),
            ),
        ),
        description="Stable continuous-time SISO LTI reduction; offline ROM bundle.",
    ),
    ComponentCapability(
        component="BalancedTruncationReducer",
        display_name="平衡截断",
        kind="reduction",
        status="production",
        export_formats=("bundle",),
        parameter_types={
            "component_definition": "BalancedTruncationReducer_definition",
            "order": "int",
            "frequency_min": "float",
            "frequency_max": "float",
            "frequency_points": "int",
        },
        parameter_descriptions={"component_definition": "固定派生算法配置；仅独立CPU。与定义内同名节点字段互斥，不支持组合/HPO/父权重候选。"},
        default_parameters={
            "order": 8,
            "frequency_min": 0.001,
            "frequency_max": 1000.0,
            "frequency_points": 128,
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_reduction",
                description="独立平衡截断状态空间降阶，交付可下载 bundle。",
                execution_shapes=("reduction",),
                recipe_ids=("reduction-balanced-truncation-v1",),
                input_ports=(
                    _port(
                        "lti_system",
                        "dataset",
                        "npz",
                        description="包含 A/B/C/D 状态空间矩阵的 NPZ。",
                    ),
                ),
                output_ports=(
                    _port(
                        "bundle",
                        "delivery",
                        "zip",
                        description="包含降阶系统、报告和清单的最终交付包。",
                    ),
                ),
                parameter_names=("component_definition",
                    "order",
                    "frequency_min",
                    "frequency_max",
                    "frequency_points",
                ),
            ),
        ),
        description="Stable continuous-time LTI balanced truncation; offline ROM bundle.",
    ),
    ComponentCapability(
        component="TransformerAnomalyDetector",
        display_name="Transformer 离线窗口异常检测",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        required_parameters=("sensor_variables", "seq_len"),
        parameter_types={
            "sensor_variables": "list[str]",
            "component_definition": "transformer_definition",
            "hpo": "anomaly_hpo",
            "seq_len": "int",
            "d_model": "int",
            "n_heads": "int",
            "n_layers": "int",
            "ffn_dim": "int",
            "dropout": "float",
            "epochs": "int",
            "batch_size": "int",
            "lr": "float",
            "threshold_quantile": "float",
            "checkpoint_interval_batches": "int",
            "seed": "int",
            "incremental": "dict",
        },
        default_parameters={
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "ffn_dim": 64,
            "dropout": 0.1,
            "epochs": 20,
            "batch_size": 16,
            "lr": 0.001,
            "threshold_quantile": 0.99,
            "seed": 42,
        },
        parameter_descriptions={
            "sensor_variables": "必填；唯一非空传感器名称，顺序必须与 NPZ 最后一轴一致。",
            "component_definition": "独立CPU自定义整窗Transformer的固定定义；与d_model/n_heads/n_layers/ffn_dim/dropout/max_len互斥，seq_len不得超过定义max_len；搜索配置可预检但公开HPO训练尚未开放；不支持因果预测、GPU、组合或跨结构继承。",
            "hpo": "有限串行搜索：独立validation按最终epoch标准化MSE选优，不搜索阈值、不使用test选模型。仅Windows受控节点进程/CPU/ONNX，须五数组合同及显式幂等键；失败重试须来源证据、隔离数值检查及累计时间预算，不能仅凭停止凭据续训。",
            "seq_len": "必填；每窗时间步数，整数且至少为 2，与三个窗口数组一致。",
            "d_model": "正整数隐藏宽度，须被 n_heads 整除。",
            "n_heads": "正整数注意力头数。",
            "n_layers": "正整数编码器层数；双向注意力，不是因果实时预测。",
            "ffn_dim": "正整数前馈网络宽度。",
            "dropout": "丢弃率，有限数值且 0 <= dropout < 1。",
            "epochs": "正整数固定训练轮数；仅使用 train_windows，不在测试集早停。",
            "batch_size": "正整数训练与评分批量大小。",
            "lr": "有限正学习率。",
            "threshold_quantile": "0 到 1 之间的正常校准分数分位数，不保证真实误报率。",
            "checkpoint_interval_batches": "可选非负整数；省略或0按完整epoch恢复。正数每N次完整优化器更新保存且轮末必存，仅显式CPU可用；候选继承父配方中的保存间隔，只恢复自身或直接重试来源进度。增加磁盘写入，只承诺同模式恢复一致，不承诺与默认模式随机轨迹一致。",
            "seed": "非负整数随机种子；不保证不同设备逐位一致。",
            "incremental": "受控候选父身份，建议由 candidates 接口生成；冻结结构、传感器顺序及父归一化，新 Adam，只用正常校准窗口按父分位数重新校准阈值；可选 assessment 固定旧/新场景 test 对比，不自动发布，不支持 HPO 或组合。",
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_window_anomaly_detection",
                description="训练、正常窗口阈值校准、独立测试与离线检测 ONNX 交付。",
                execution_shapes=("anomaly_detection",),
                recipe_ids=("transformer-anomaly-v1",),
                input_ports=(
                    _port(
                        "training_data", "dataset", "npz",
                        description="window-anomaly-v1：正常训练/校准窗口、独立测试窗口及二分类标签。",
                    ),
                ),
                output_ports=(
                    _port(
                        "anomaly_scores", "model", "onnx",
                        description="整窗按时间优先展平输入，输出两列异常分数和 0/1 标志；分数不是概率。",
                    ),
                ),
                parameter_names=(
                    "sensor_variables", "seq_len", "d_model", "n_heads", "n_layers",
                    "ffn_dim", "dropout", "epochs", "batch_size", "lr",
                    "threshold_quantile", "seed", "incremental", "component_definition", "checkpoint_interval_batches", "hpo",
                ),
            ),
        ),
        description=(
            "Offline bidirectional window reconstruction detector; training-only normalization, "
            "normal-calibration-only threshold, held-out test metrics, and completed-epoch or opt-in CPU batch "
            "recovery. No FMU or causal streaming; runtime overrides are not supported."
        ),
    ),
    ComponentCapability(
        component="CNNFieldEncoder",
        display_name="CNN 规则网格回归",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        required_parameters=("input_variables", "output_variables"),
        parameter_types={
            "component_definition": "cnn_definition",
            "input_variables": "list[str]",
            "output_variables": "list[str]",
            "grid_height": "int",
            "grid_width": "int",
            "grid_length": "int",
            "grid_depth": "int",
            "checkpoint_interval_batches": "int",
            "hpo": "cnn_hpo",
            "incremental": "dict",
            "channels": "list[int]",
            "kernel_size": "int",
            "epochs": "int",
            "batch_size": "int",
            "lr": "float",
            "seed": "int",
        },
        default_parameters={
            "channels": [16, 32], "kernel_size": 3, "epochs": 20,
            "batch_size": 16, "lr": 0.001, "seed": 42,
        },
        parameter_descriptions={
            "component_definition": "可选受控 CNN 新组件完整定义：独立 ID/版本/内容摘要及内部架构；经 component-definitions/validate 校验，不能与 channels/kernel_size 同传。支持固定自定义架构调参或 hpo.search_space.component_definition 完整定义列表搜索；保存由外部组件库负责。",
            "input_variables": "必填；唯一非空输入通道名，顺序对应 NPZ 的 C 维；推导 in_channels。",
            "output_variables": "必填；唯一非空回归目标名，顺序对应 NPZ 的 K 维；推导 n_outputs。",
            "grid_height": "二维/三维必填；固定网格高度H，非布尔整数且至少为2，必须与数据一致。",
            "grid_width": "二维/三维必填；固定网格宽度W，非布尔整数且至少为2，必须与数据一致。",
            "grid_length": "一维必填；固定长度L，整数至少为2；仅用于spatial_dimension=1的自定义CNN。",
            "grid_depth": "三维必填；固定深度D，整数至少为2；仅用于spatial_dimension=3的自定义CNN。",
            "channels": "非空正整数列表；卷积层通道宽度，生产接口只交付回归头而非 encode 特征。",
            "kernel_size": "正奇数卷积核尺寸；保持每层空间网格大小。",
            "epochs": "正整数总训练轮数（非追加轮数）；完整 epoch 可续训，改变此值会重新训练。validation 选优，不用 test 选权重。",
            "checkpoint_interval_batches": "可选非负整数；省略或 0 保持完整 epoch 恢复；正数为每 N 个完整优化器更新保存一次，末 batch 必存。策略变化后不复用旧训练状态；增加磁盘写入。",
            "hpo": "可选有限搜索：预置CNN允许lr/batch_size/channels/kernel_size；自定义CNN允许lr/batch_size/component_definition完整定义。max_trials为1–16，timeout_seconds为1–3600秒，seed控制顺序。repetitions指定训练种子、mean/worst聚合、预定交付种子和次数额度，覆盖节点seed；候选乘种子及累计预扣轮均≤256。multi_objective支持验证标准化MSE和实际可训练参数量，保留Pareto候选并按显式lexicographic优先级交付，不代表延迟/显存测量。test只评估交付模型，不按结果挑种子。可信终态支持完整试验及epoch/batch恢复；Windows CPU/ONNX硬退出需监督凭据，多种子/多目标硬退出尚未专项验收。身份变化或预算耗尽拒绝，不与incremental并用，不支持TPE或任意组合。",
            "incremental": "受控候选父身份及摘要；可选 assessment 固定旧/新test对比；update_policy 控制更新范围与BN统计；transfer 显式继承兼容完整模块。ewc仅CPU同结构，须固定父旧train数据、显式强度/样本/批次和assessment，不能与transfer共用；恢复需重验旧数据并复算重要性。建议 candidates 接口以 cnn_update_policy/cnn_transfer/cnn_ewc 生成；输入输出轴/网格及父归一化冻结，新Adam、不自动发布、不与HPO共用。",
            "batch_size": "正整数训练、验证和测试批量大小。",
            "lr": "有限正数 Adam 学习率。",
            "seed": "非负整数随机种子，必须小于 2**32；不保证跨设备逐位一致。",
        },
        node_contracts=(
            NodeContractCapability(
                contract_id="standalone_supervised_grid_regression",
                description="独立规则网格监督回归：train/val/test 显式分离，交付固定网格 ONNX。",
                execution_shapes=("grid_regression",),
                recipe_ids=("cnn-grid-regression-v1",),
                input_ports=(
                    _port(
                        "training_data", "dataset", "npz",
                        description="grid-supervised-v1六数组：各切分grids为(N,C,L)/(N,C,H,W)/(N,C,D,H,W)，维度由组件定义确定；targets为(N,K)。预置CNN保持二维。",
                    ),
                ),
                output_ports=(
                    _port(
                        "predictions", "model", "onnx",
                        description="按C及空间轴L/HW/DHW的C-order展平的二维输入，布局见模型卡；输出按output_variables排列的物理回归值。",
                    ),
                ),
                parameter_names=(
                    "input_variables", "output_variables", "grid_height", "grid_width",
                    "grid_length", "grid_depth",
                    "channels", "kernel_size", "epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches", "hpo", "incremental", "component_definition",
                ),
            ),
        ),
        description=(
            "Standalone supervised fixed-grid regression with a regression head; "
            "train-only normalization, validation-only best-epoch selection, held-out test metrics. "
            "CPU/CUDA training, compatible completed-epoch resume and stateless ONNX delivery; "
            "no FMU, PINN/joint graph or runtime overrides. encode() remains a library-only feature API."
        ),
    ),
    ComponentCapability(
        component="JointTemporalField", display_name="POD + LSTM + 残差解码联合训练",
        kind="neural_network", status="production", trainable=True, export_formats=("onnx",),
        parameter_types={"field_variables": "list[str]", "point_ids": "list[str]", "sequence_length": "int",
                    "stride": "int", "train_fraction": "float", "validation_fraction": "float",
                    "n_modes": "int|null", "energy_threshold": "float", "hidden_dims": "list[int]",
                    "decoder_hidden": "int", "epochs": "int", "batch_size": "int", "lr": "float", "seed": "int", "dropout": "float",
                    "checkpoint_interval_batches": "int"},
        parameter_descriptions={"checkpoint_interval_batches": "非负整数；省略或0按完整轮保存，正数每N次双网络共享Adam完整更新及尾批保存，仅显式CPU。候选使用joint_checkpoint_interval_batches；仅读自身或直接来源，坏/缺进度拒绝，不改变POD、尺度或联合损失。"},
        required_parameters=("field_variables", "point_ids", "sequence_length"),
        default_parameters={"epochs": 4, "batch_size": 8, "lr": .001, "seed": 42, "hidden_dims": [16], "decoder_hidden": 16},
        description="固定组合 joint 训练：POD 冻结，LSTM 与残差解码器共同优化标准化物理场损失；不是任意联合图。",
        node_contracts=(NodeContractCapability(contract_id="joint_temporal_training", description="同网格一步场联合训练；支持fresh重训与受控CPU完整epoch恢复；普通成功父或服务受理的成功候选父可经专用入口创建CPU/ONNX候选（thread任务管理器+DefaultJobRunner），继承直接父双网络并保留最初POD/尺度来源，无自动发布。",
            execution_shapes=("joint_temporal_v1",), recipe_ids=("joint-temporal-v1",),
            input_ports=(_port("training_data", "dataset", "npz", description="same-grid-temporal-v1 的 times 和 snapshots；需要 SHA-256。"),),
            output_ports=(_port("predictions", "model", "onnx", description="完整观测历史到下一时刻同网格物理场。"),)),),
    ),
    ComponentCapability(
        component="SACAgent",
        display_name="SAC 强化学习",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        parameter_types={"episodes": "int", "horizon": "int", "batch_size": "int", "hidden": "int", "lr": "float", "gamma": "float", "tau": "float", "seed": "int", "component_definition": "sac_definition", "checkpoint_interval_steps": "int"},
        default_parameters={"episodes": 8, "horizon": 16, "batch_size": 16, "hidden": 32, "lr": .0003, "gamma": .99, "tau": .005, "seed": 42},
        parameter_descriptions={
            "component_definition": "完整带摘要的sac-mlp-v1定义；与显式hidden互斥，提交定义时必须移除默认hidden。CPU/ONNX模拟训练与同结构候选；同单直接失败Run默认完整回合或显式完整步续训，缺失或损坏拒绝。不支持HPO、GPU或自定义FMU。",
            "checkpoint_interval_steps": "非负整数，省略或0保存完整回合，正值每N个完整交互步及回合尾保存，仅显式CPU。完整步包含模拟转移、回放写入及所需全部优化，不等于batch_size或算子中点；候选省略/null沿父，显式0关闭步保存；重试冻结，增加写盘开销。",
            "hidden": "预置Actor/Critic两层等宽隐藏层宽度；自定义定义路径禁止携带此字段，包括默认32。",
        },
        description="受控离线线性模拟器中的 SAC 交互训练；确定性 Actor ONNX，不连接真实设备，不代表安全认证。",
        node_contracts=(NodeContractCapability(contract_id="sac_simulation", description="离线模拟控制策略，训练/验证/测试初态隔离。",
            execution_shapes=("sac_simulation_v1",), recipe_ids=("sac-simulation-v1",),
            input_ports=(_port("environment", "dataset", "npz", description="offline-control-v1：A、B 和三组初始状态；带 SHA-256。"),),
            output_ports=(_port("policy", "model", "onnx", description="state 到 [-1,1] 确定性动作。"),)),),
    ),
)


def component_catalog(*, status: _typing.Union[CapabilityStatus, None] = None) -> _typing.List[ComponentCapability]:
    if status is None:
        return list(_CATALOG)
    return [item for item in _CATALOG if item.status == status]
