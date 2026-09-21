"""Describe current training operations without granting parent-model eligibility."""

from __future__ import annotations

from typing import Any

from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.initialization import initialization_policies, retraining_supported
from dsnnml.domain.recovery_capabilities import recovery_capabilities


def training_capabilities(profile: GraphExecutionProfile | None = None) -> dict[str, Any]:
    """A graph declaration is not a job-state or artifact-integrity preflight."""
    supported_parent = None
    lstm = anomaly = field = temporal = False
    if profile is not None:
        nodes = profile.graph.nodes
        cnn = (
            profile.shape == ExecutionShape.GRID_REGRESSION
            and len(nodes) == 1
            and nodes[0].component == "CNNFieldEncoder"
            and "hpo" not in nodes[0].parameters
        )
        lstm = (profile.shape == ExecutionShape.BLACKBOX and len(nodes) == 1
                and nodes[0].component == "LSTMBlackbox" and nodes[0].trainable
                and nodes[0].kind.value == "neural_network" and nodes[0].output_ports == ("predictions",)
                and profile.graph.training_mode.value == "staged"
                and "hpo" not in nodes[0].parameters)
        anomaly = (profile.shape == ExecutionShape.ANOMALY_DETECTION and len(nodes) == 1
                   and nodes[0].component == "TransformerAnomalyDetector"
                   and profile.graph.training_mode.value == "staged" and "hpo" not in nodes[0].parameters)
        if profile.graph_native_explicit_field:
            from dsnnml.domain.gnn_incremental import field_candidate_nodes

            try:
                field_candidate_nodes(profile.graph)
                field = True
            except ValueError:
                pass
        temporal = profile.shape == ExecutionShape.TEMPORAL_FIELD
        supported_parent = cnn or lstm or anomaly or field or temporal
    frozen_fields = ["network_structure", "variable_order", "normalization"]
    if profile is None or not (lstm or anomaly or field or temporal):
        frozen_fields.append("grid_shape")
    if profile is None or lstm or anomaly:
        frozen_fields.extend(["window", "preprocessing"])
    if profile is None or anomaly:
        frozen_fields.extend(["threshold_quantile", "calibration_policy"])
    if profile is None or field:
        frozen_fields.extend(["parent_recipe", "pod_basis_and_mean", "annulus_topology", "split_parameters", "physics_rules_and_weight"])
    if profile is None or temporal:
        frozen_fields.extend(["parent_recipe", "pod_basis_and_mean", "coefficient_normalization", "point_order",
                              "window", "sampling_interval", "split_parameters"])
    frozen_fields = list(dict.fromkeys(frozen_fields))
    modes = [
        {
            "operation": "new_training",
            "name_zh": "新建训练",
            "description_zh": "提交完整配方和数据建立新生产单；支持路径可显式选择 fresh，默认保留运行恢复策略。",
            "status": "conditional",
            "endpoint": "POST /production-orders",
            "initialization": "runtime_policy",
            "initialization_policies": initialization_policies(profile),
            "reason_code": "PRODUCTION_PREFLIGHT_REQUIRED",
            "reason_zh": "须通过图、数据、设备、交付及参数校验；部分路径可复用已校验检查点。",
            "editable_fields": ["name", "recipe_snapshot", "data_bindings", "device", "acceptance_criteria", "delivery_options", "requested_delivery_format", "created_by", "order_id", "idempotency_key", "initialization_policy"],
            "frozen_fields": [],
            "requirements_zh": ["提交后配置冻结；修改方案需新生产单", "实际恢复方式以运行结果为准"],
        },
        {
            "operation": "retrain",
            "name_zh": "重新训练",
            "description_zh": "复制服务保存的配置建立独立 fresh 生产单，记录配置来源，不继承来源权重或训练进度。",
            "status": "conditional" if retraining_supported(profile) else "unsupported",
            "endpoint": "POST /jobs/{job_id}/retrain" if retraining_supported(profile) else None,
            "initialization": "fresh",
            "reason_code": "SOURCE_CONFIGURATION_REQUIRED" if retraining_supported(profile) else "GRAPH_RETRAIN_UNSUPPORTED",
            "reason_zh": "须有原数据库订单；新配置重新经过生产准入，不要求来源模型制品。" if retraining_supported(profile) else "该执行路径尚未开放 fresh 重训。",
            "editable_fields": ["name", "recipe_snapshot", "data_bindings", "device", "acceptance_criteria", "delivery_options", "requested_delivery_format", "created_by", "order_id", "idempotency_key", "initialization_policy"] if retraining_supported(profile) else [],
            "frozen_fields": [],
            "requirements_zh": ["省略配置字段时复制原配置；显式对象完整替换，不做深层合并", "初始化固定 fresh；复制时移除继承的 CNN/LSTM/Transformer/GNN incremental，GNN 另移除候选专用 batch_size/seed；显式传入的配方不自动改写", "配置来源不是权重父模型；不覆盖来源、不继承验收结果或发布状态", "降维等非神经网络按重新拟合理解"] if retraining_supported(profile) else ["同网格时序场、JointTemporalField、SAC 的 fresh 资格待验证"],
        },
        {
            "operation": "retry",
            "name_zh": "失败重试",
            "description_zh": "沿原生产单方案创建新 Run，保留重试来源链，不允许借重试修改参数。",
            "status": "conditional",
            "endpoint": "POST /jobs/{job_id}/retry",
            "initialization": "verified_recovery",
            "reason_code": "FAILED_RUN_REQUIRED",
            "reason_zh": "仅失败任务可重试；有可用恢复点不代表每种模型都能按 batch 续训。",
            "editable_fields": ["idempotency_key", "reason"],
            "frozen_fields": ["recipe_snapshot", "data_bindings", "device", "acceptance_criteria", "delivery_options", "requested_delivery_format"],
            "requirements_zh": [
                "运行状态必须为 failed，取消或成功任务不可直接重试",
                "可能为检查点恢复、完成阶段复用、重新执行或拒绝恢复；以路径校验和实际结果为准",
                "候选重试和 HPO 硬中断恢复不得由静态声明推断已支持",
            ],
        },
        {
            "operation": "fine_tune",
            "name_zh": "基于已有模型训练",
            "description_zh": "继承父权重并使用新优化器创建独立微调候选，不覆盖或自动发布父模型。",
            "status": "unsupported" if supported_parent is False else "conditional",
            "endpoint": None if supported_parent is False else "POST /jobs/{job_id}/candidates",
            "initialization": "parent_weights_new_optimizer",
            "reason_code": "GRAPH_FINE_TUNE_UNSUPPORTED" if supported_parent is False else "PARENT_ELIGIBILITY_REQUIRED",
            "reason_zh": (
                "支持独立非 HPO 的 CNN、无 PINN LSTM、Transformer、固定 POD/GNN（可选冻结场 PINN）及同网格 POD/LSTM；此图不在范围内。"
                if supported_parent is False else
                "支持独立非 HPO 的成功 CNN、无 PINN LSTM、Transformer、固定 POD/GNN（可选冻结场 PINN）及同网格 POD/LSTM；尚未检查具体父任务和制品。"
            ),
            "editable_fields": [] if supported_parent is False else ["artifact", "epochs", "batch_size", "lr", "seed", "device", "reason", "assessment", "idempotency_key"],
            "frozen_fields": [] if supported_parent is False else frozen_fields,
            "requirements_zh": [
                "父任务成功且有服务自身版本化原生快照和 ONNX，提交及训练仍会校验完整性",
                "新训练数据须不同：CNN 比较文件摘要，LSTM 比较实际窗口摘要，Transformer 比较正常训练窗口摘要；结构、变量和预处理须符合父合同",
                "仅有外部 ONNX 不具备训练资格；具体参数约束见 IncrementalCandidateSubmit",
                "旧/新场景配对评估不参与训练选优，候选不自动发布",
                "Transformer 冻结父归一化和校准分位数，只用候选正常校准窗口重新拟合阈值；test 不参与校准",
                "GNN 冻结父 POD 基底/均值、环形拓扑、变量和切分规则；实际训练数组必须变化，新 Adam 与调度器不继承父进度",
                "GNN 可选单个固定 PINN 节点：冻结方程与正权重，父快照必须保存当前离散规则证明；不支持任意方程、动态权重或多变量物理场",
                "同网格 POD/LSTM 冻结父 POD、系数尺度、有序测点/变量、窗口及采样间隔；实际训练观测必须变化，新 Adam，不声称长期递推稳定性",
            ] if supported_parent is not False else ["LSTM+PINN、任意 PINN 图、其它固定组合和 SAC 微调尚未开放"],
        },
    ]
    for mode in modes:
        mode.setdefault("initialization_policies", [])
    return {
        "schema_version": "1.0",
        "scope": "graph" if profile is not None else "service",
        "parent_eligibility": "not_evaluated",
        "recovery": recovery_capabilities(profile),
        "modes": modes,
    }
