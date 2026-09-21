"""Canonical component catalog exposed to recipe editors.

The catalog deliberately distinguishes code that exists in the algorithm
library from code already wired into the production runner.  This prevents a
UI from advertising every importable class as a production-ready component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CapabilityStatus = Literal["production", "library", "planned"]
COMPONENT_CATALOG_SCHEMA_VERSION = "2.0"


_TYPE_SCHEMAS: dict[str, dict[str, Any]] = {
    "bool": {"type": "boolean"},
    "float": {"type": "number"},
    "int": {"type": "integer"},
    "str": {"type": "string"},
    "list[int]": {"type": "array", "items": {"type": "integer"}},
    "list[str]": {"type": "array", "items": {"type": "string"}},
}


def _json_schema_for(type_name: str) -> dict[str, Any]:
    """Translate an internal type label into a standard JSON Schema fragment."""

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
    artifact_formats: tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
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
    execution_shapes: tuple[str, ...] = ()
    recipe_ids: tuple[str, ...] = ()
    input_ports: tuple[PortCapability, ...] = ()
    output_ports: tuple[PortCapability, ...] = ()
    parameter_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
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
    export_formats: tuple[str, ...] = ()
    planned_formats: tuple[str, ...] = ()
    readiness_checks: tuple[str, ...] = ()
    parameter_types: dict[str, str] = field(default_factory=dict)
    default_parameters: dict[str, Any] = field(default_factory=dict)
    required_parameters: tuple[str, ...] = ()
    parameter_descriptions: dict[str, str] = field(default_factory=dict)
    node_contracts_complete: bool = True
    node_contracts: tuple[NodeContractCapability, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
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
        component="LSTMBlackbox",
        display_name="LSTM 时序黑匣",
        kind="neural_network",
        status="production",
        trainable=True,
        export_formats=("onnx",),
        planned_formats=("fmu",),
        readiness_checks=("fmu_emulation",),
        parameter_descriptions={
            "seed": "非负整数且小于 2**32；独立黑匣省略时为 0，同网格时序场省略时为 42；不保证跨设备逐位一致。",
            "incremental": "受控独立 LSTM 候选父身份，由 POST /jobs/{id}/candidates 生成；固定结构、变量顺序、窗口和父归一化，新 AdamW；可选 assessment 对固定旧/新测试窗口作 ONNX 配对评估；不支持 PINN 或组合，不自动发布。",
        },
        parameter_types={
            "input_variables": "list[str]",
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
                parameter_names=("hidden_dims", "epochs", "batch_size", "lr", "seed", "dropout"),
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
                        description="从条件及历史场预测稠密场的模型。",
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
        },
        parameter_descriptions={
            "incremental": "仅非 HPO 的固定 POD→GNN→PODDecoder 候选，可附单个冻结规则的场 PINN；由 candidates API 生成固定父身份与可选 assessment。冻结父 POD、拓扑、变量、切分及物理规则/权重，新 Adam/调度器；不自动发布。",
            "batch_size": "候选专用整数 1–1024，候选 API 默认 16；用于训练、验证与完整场评估分批。普通 GNN 全批训练不接受此字段，不自动代填到普通配方。",
            "seed": "候选专用随机种子 0–2**32-1，候选 API 默认 42；不改变冻结的 split_seed。普通 GNN 不接受此字段，不承诺跨设备逐位一致。",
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
            "energy_threshold": "float",
            "n_modes": "int|null",
            "columns": "list[str]|null",
            "time_column": "str|null",
        },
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
                parameter_names=(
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
                parameter_names=("n_modes", "energy_threshold"),
            ),
            NodeContractCapability(
                contract_id="staged_field_encoder",
                description="显式场代理的编码阶段，输出供下游 GNN 使用的系数制品。",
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
                parameter_names=("energy_threshold", "n_modes"),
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
                parameter_names=("c", "ridge", "field_variables"),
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
            "energy_threshold": "float",
            "n_modes": "int|null",
            "dt": "float",
            "columns": "list[str]|null",
            "time_column": "str|null",
        },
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
                parameter_names=(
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
            "order": "int",
            "expansion_point": "float",
            "frequency_min": "float",
            "frequency_max": "float",
            "frequency_points": "int",
        },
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
                parameter_names=(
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
            "order": "int",
            "frequency_min": "float",
            "frequency_max": "float",
            "frequency_points": "int",
        },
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
                parameter_names=(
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
                    "threshold_quantile", "seed", "incremental",
                ),
            ),
        ),
        description=(
            "Offline bidirectional window reconstruction detector; training-only normalization, "
            "normal-calibration-only threshold, held-out test metrics, and completed-epoch "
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
        required_parameters=("input_variables", "output_variables", "grid_height", "grid_width"),
        parameter_types={
            "input_variables": "list[str]",
            "output_variables": "list[str]",
            "grid_height": "int",
            "grid_width": "int",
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
            "input_variables": "必填；唯一非空输入通道名，顺序对应 NPZ 的 C 维；推导 in_channels。",
            "output_variables": "必填；唯一非空回归目标名，顺序对应 NPZ 的 K 维；推导 n_outputs。",
            "grid_height": "必填；固定网格高度 H，非布尔整数且至少为 2，必须与数据一致。",
            "grid_width": "必填；固定网格宽度 W，非布尔整数且至少为 2，必须与数据一致。",
            "channels": "非空正整数列表；卷积层通道宽度，生产接口只交付回归头而非 encode 特征。",
            "kernel_size": "正奇数卷积核尺寸；保持每层空间网格大小。",
            "epochs": "正整数总训练轮数（非追加轮数）；完整 epoch 可续训，改变此值会重新训练。validation 选优，不用 test 选权重。",
            "checkpoint_interval_batches": "可选非负整数；省略或 0 保持完整 epoch 恢复；正数为每 N 个完整优化器更新保存一次，末 batch 必存。策略变化后不复用旧训练状态；增加磁盘写入。",
            "hpo": "可选受控搜索对象：search_space（lr/batch_size/channels/kernel_size 的候选列表）、max_trials（1–16）、timeout_seconds（1–3600秒，重试链累计协作预算）、seed；最多256候选组合，重试链最多预扣256训练轮。只按验证损失选优，测试集仅评估最终模型；失败任务受控重试可复用直接来源的完整候选及已验证的候选内部进度，部分恢复额外预扣1轮重放额度。硬中断、旧记录、身份不匹配或预算耗尽时拒绝恢复，不自动重置预算。",
            "incremental": "受控候选父身份：parent_job_id、checkpoint_sha256、model_sha256、reason；可选 assessment 提供 retention_data/adaptation_data 进行训练后固定测试集对比。建议调用 POST /jobs/{id}/candidates 生成；冻结父归一化，新优化器，不自动发布，不与 HPO 共用。",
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
                        description="grid-supervised-v1：train_grids/validation_grids/test_grids (N,C,H,W) 及各集合对应的 *_targets (N,K)。",
                    ),
                ),
                output_ports=(
                    _port(
                        "predictions", "model", "onnx",
                        description="物理网格按 C/H/W 顺序展平的二维输入，输出按 output_variables 排列的物理回归值。",
                    ),
                ),
                parameter_names=(
                    "input_variables", "output_variables", "grid_height", "grid_width",
                    "channels", "kernel_size", "epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches", "hpo", "incremental",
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
                    "decoder_hidden": "int", "epochs": "int", "batch_size": "int", "lr": "float", "seed": "int", "dropout": "float"},
        required_parameters=("field_variables", "point_ids", "sequence_length"),
        default_parameters={"epochs": 4, "batch_size": 8, "lr": .001, "seed": 42, "hidden_dims": [16], "decoder_hidden": 16},
        description="固定组合 joint 训练：POD 冻结，LSTM 与残差解码器共同优化标准化物理场损失；不是任意联合图。",
        node_contracts=(NodeContractCapability(contract_id="joint_temporal_training", description="同网格一步场联合训练；中断重训，无自动发布。",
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
        parameter_types={"episodes": "int", "horizon": "int", "batch_size": "int", "hidden": "int", "lr": "float", "gamma": "float", "tau": "float", "seed": "int"},
        default_parameters={"episodes": 8, "horizon": 16, "batch_size": 16, "hidden": 32, "lr": .0003, "gamma": .99, "tau": .005, "seed": 42},
        description="受控离线线性模拟器中的 SAC 交互训练；确定性 Actor ONNX，不连接真实设备，不代表安全认证。",
        node_contracts=(NodeContractCapability(contract_id="sac_simulation", description="离线模拟控制策略，训练/验证/测试初态隔离。",
            execution_shapes=("sac_simulation_v1",), recipe_ids=("sac-simulation-v1",),
            input_ports=(_port("environment", "dataset", "npz", description="offline-control-v1：A、B 和三组初始状态；带 SHA-256。"),),
            output_ports=(_port("policy", "model", "onnx", description="state 到 [-1,1] 确定性动作。"),)),),
    ),
)


def component_catalog(*, status: CapabilityStatus | None = None) -> list[ComponentCapability]:
    if status is None:
        return list(_CATALOG)
    return [item for item in _CATALOG if item.status == status]
