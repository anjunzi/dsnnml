"""Describe current training operations without granting parent-model eligibility."""

from __future__ import annotations

from typing import Any

from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.initialization import initialization_policies
from dsnnml.domain.recovery_capabilities import recovery_capabilities


def training_capabilities(profile: GraphExecutionProfile | None = None) -> dict[str, Any]:
    """A graph declaration is not a job-state or artifact-integrity preflight."""
    cnn = None
    if profile is not None:
        nodes = profile.graph.nodes
        cnn = (
            profile.shape == ExecutionShape.GRID_REGRESSION
            and len(nodes) == 1
            and nodes[0].component == "CNNFieldEncoder"
            and "hpo" not in nodes[0].parameters
        )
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
            "description_zh": "目标语义为复制配置、全新初始化，不继承父权重或恢复状态。",
            "status": "planned",
            "endpoint": None,
            "initialization": "fresh",
            "reason_code": "FRESH_RETRAIN_NOT_IMPLEMENTED",
            "reason_zh": "支持路径的新单 fresh 隔离已实现；复制配置的独立重训入口和配置来源追踪仍待实现。",
            "editable_fields": [],
            "frozen_fields": [],
            "requirements_zh": ["TM-02 实现后再开放独立入口", "降维等非神经网络按重新拟合理解"],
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
            "status": "unsupported" if cnn is False else "conditional",
            "endpoint": None if cnn is False else "POST /jobs/{job_id}/candidates",
            "initialization": "parent_weights_new_optimizer",
            "reason_code": "GRAPH_FINE_TUNE_UNSUPPORTED" if cnn is False else "PARENT_ELIGIBILITY_REQUIRED",
            "reason_zh": (
                "当前仅支持独立、非 HPO 的 CNN；此图不在支持范围内。"
                if cnn is False else
                "仅独立、非 HPO 的成功 CNN 父模型可申请；尚未检查具体父任务和制品。"
            ),
            "editable_fields": [] if cnn is False else ["artifact", "epochs", "batch_size", "lr", "seed", "device", "reason", "assessment", "idempotency_key"],
            "frozen_fields": [] if cnn is False else ["network_structure", "variable_order", "grid_shape", "normalization"],
            "requirements_zh": [
                "父任务成功且有服务自身原生 CNN 快照和 ONNX，提交及训练仍会校验完整性",
                "新训练数据摘要须不同，结构、变量顺序、网格及归一化须符合父模型合同",
                "仅有外部 ONNX 不具备训练资格；具体参数约束见 IncrementalCandidateSubmit",
                "旧/新场景配对评估不参与训练选优，候选不自动发布",
            ] if cnn is not False else ["LSTM、GNN、Transformer、固定组合和 SAC 微调尚未开放"],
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
