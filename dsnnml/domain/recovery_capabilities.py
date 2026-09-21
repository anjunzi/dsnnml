"""Graph-scoped recovery declarations, never proof of a usable checkpoint."""

from dsnnml.domain.execution import ExecutionShape

EPOCH_COMPONENTS = frozenset({"LSTMBlackbox", "GNNTopologyModel", "FieldSurrogate", "TransformerAnomalyDetector"})


def recovery_capabilities(profile=None):
    nodes = []
    if profile is not None:
        for node in profile.graph.nodes:
            status, granularities = "not_applicable", []
            reason = "此节点未声明迭代训练进度恢复；完成阶段复用须由运行时另行验证。"
            if profile.shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                status, granularities = "conditional", ["completed_epoch"]
                reason = "同网格候选仅恢复本单及直接重试来源的完整 epoch；冻结父 POD/系数尺度，核对候选、父数值身份、实际训练观测、设备和预算；交付失败保留进度，不承诺 batch 或跨环境逐位复现。"
            elif profile.shape in (ExecutionShape.TEMPORAL_FIELD, ExecutionShape.JOINT_TEMPORAL, ExecutionShape.SAC_SIMULATION):
                status = "unsupported"
                reason = "此执行路径未接通内部训练进度恢复；不得根据同名组件在其他路径的能力推断。"
            elif node.component == "CNNFieldEncoder":
                if "incremental" in node.parameters:
                    status = "not_evaluated"
                    reason = "增量候选的重试恢复资格未形成独立验证承诺，不按普通 CNN 宣称支持。"
                else:
                    status = "conditional"
                    batch = node.parameters.get("checkpoint_interval_batches", 0)
                    batch_enabled = type(batch) is int and batch > 0
                    if "hpo" in node.parameters:
                        granularities = ["completed_candidate", "candidate_batch" if batch_enabled else "candidate_epoch"]
                        reason = "仅受控搜索恢复；须验证搜索日志、候选状态与累计预算，不支持 HPO 硬中断恢复。"
                    else:
                        granularities = ["completed_batch" if batch_enabled else "completed_epoch"]
                        reason = "须有与数据、参数、设备及执行指纹一致的有效训练检查点；推理快照不能替代。"
            elif node.component in EPOCH_COMPONENTS:
                status, granularities = "conditional", ["completed_epoch"]
                reason = "已接通完整 epoch 训练状态恢复；不支持任意 batch 中点续训，仍须校验恢复制品。"
                if node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                    reason = "独立 LSTM 候选仅恢复本单重试直接来源的有效 epoch；核对父身份与窗口数据，不读取其它订单的进度，不承诺 batch 或完整随机轨迹复现。"
                if node.component == "TransformerAnomalyDetector" and "incremental" in node.parameters:
                    reason = "独立 Transformer 候选仅恢复本单及直接重试来源的有效 epoch；核对父身份、数据、参数和设备，不读取其它候选进度；校准/导出/评估失败保留完整 epoch，不承诺 batch 或跨设备逐位一致。"
                if node.component == "GNNTopologyModel" and "incremental" in node.parameters:
                    reason = "固定 POD/GNN 候选仅恢复本单及直接重试来源的完整 epoch；核对候选订单、父身份、POD、数据、参数、设备及可选 PINN 规则/损失历史，恢复优化器/调度器及随机状态；交付失败保留进度，不承诺 batch 或跨设备逐位一致。"
            nodes.append({"node_id": node.node_id, "component": node.component,
                          "internal_progress_status": status, "granularities": granularities,
                          "description_zh": reason})
    return {
        "scope": "graph" if profile is not None else "service",
        "checkpoint_eligibility": "not_evaluated",
        "nodes": nodes,
        "stage_reuse": "runtime_verification_required",
        "possible_outcomes": ["checkpoint_resume", "completed_stage_reuse", "reexecution", "recovery_rejected"],
        "requirements_zh": [
            "服务级 nodes 为空，必须先校验具体图，不能从目录推出节点恢复粒度。",
            "声明只描述执行路径；尚未读取具体失败任务、训练状态、检查点或来源链。",
            "阶段复用、内部进度恢复和失败重试是不同概念；不承诺每个节点都可阶段复用。",
            "缺失、损坏或身份不符的恢复点按实际路径处理，不保证自动从头执行，也不保证所有重试均为续训。",
            "实际结果读取任务 summary、阶段报告和模型卡，不以本声明显示已恢复；成功或取消任务不能直接 retry。",
        ],
    }
