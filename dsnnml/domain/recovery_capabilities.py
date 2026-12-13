"""Graph-scoped recovery declarations, never proof of a usable checkpoint."""

from dsnnml.domain.execution import ExecutionShape

EPOCH_COMPONENTS = frozenset({"LSTMBlackbox", "GNNTopologyModel", "FieldSurrogate", "TransformerAnomalyDetector", "JointTemporalField"})


def recovery_capabilities(profile=None):
    nodes = []
    if profile is not None:
        for node in profile.graph.nodes:
            status, granularities = "not_applicable", []
            reason = "此节点未声明迭代训练进度恢复；完成阶段复用须由运行时另行验证。"
            if profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
                status = "unsupported"
                reason = "只支持新的fresh分类订单；不保存训练检查点，不复用完成阶段，不支持失败重试。"
            elif node.component == "ModalTruncationCompensator":
                status, granularities = "conditional", ["completed_epoch"]
                reason = "仅显式CPU完整epoch恢复；仅读本Run或直接重试来源，校验固定POD基底、快照、分区、参数及优化器/RNG。缺失或损坏拒绝回退；交付失败保留，Run成功后仅清理本Run恢复点。推理快照不可代替，不支持GPU或batch中点。"
            elif node.component == "PODIdentification":
                reason = "仅失败Run按冻结来源重新执行CPU最小二乘和验收；重试须逐代核验启动/停止证据，或同库事务关闭的未调用许可，未知拒绝，执行前复验。不复用完成阶段，不恢复优化器/epoch；取消或成功Run不能直接retry。"
            elif node.component == "PODProjection":
                reason = "重试须核验逐代Run/订单及启动/停止证据；确未调用者须同库事务关闭原许可，缺失或未知拒绝，执行前复验。固定输入和完成阶段另行重验后可复用，否则重建投影；不是训练进度恢复。"
            elif profile.shape is ExecutionShape.CNN_TEMPORAL:
                if node.component == "LSTMBlackbox":
                    status, granularities = "conditional", ["completed_epoch"]
                    reason = "CNN→LSTM仅读本Run或显式直接来源的完整epoch；失败Run重试先检查文件，再由执行器重验来源、数据、配方、训练设备、优化器和随机状态。单卡CUDA须同设备，缺失/损坏拒绝，不回退从头训练。"
                    if node.parameters.get("checkpoint_interval_batches", 0):
                        granularities = ["completed_batch"]
                        reason = "冻结CNN→LSTM显式CPU完整批次恢复；绑定特征、CNN来源、预算/间隔，校验LSTM Adam、窗口排列、累计损失和RNG，CNN不更新。仅本Run/直接来源；缺失或损坏拒绝，不承诺算子中点或跨环境逐位一致。"
                else:
                    reason = "CNN为冻结来源，仅重验并复用特征制品，不执行CNN训练或CNN优化器恢复。"
            elif (profile.shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox"
                  and node.parameters.get("checkpoint_interval_batches", 0)):
                status, granularities = "conditional", ["completed_batch"]
                reason = "同网格POD/LSTM普通及候选显式CPU完整更新恢复；核对本单/直接来源、数据、POD/尺度、窗口排列、累计损失、Adam及RNG，候选冻结父身份。缺失/损坏拒绝，不搜索全局；交付失败保留至Run成功，不承诺跨环境逐位一致。"
            elif profile.shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                status, granularities = "conditional", ["completed_epoch"]
                reason = "同网格候选仅恢复本单及直接重试来源的完整 epoch；冻结父 POD/系数尺度，核对候选、父数值身份、实际训练观测、设备和预算；交付失败保留进度，不承诺 batch 或跨环境逐位复现。"
            elif (profile.shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox"
                  and node.parameters.get("epochs", 4) <= 256 and node.parameters.get("batch_size", 8) <= 1024):
                status, granularities = "conditional", ["completed_epoch"]
                reason = "普通同网格仅CPU、最多256轮/batch_size不超过1024；复用完成POD阶段，校验本生产单、数据、基底/系数尺度、结构、Adam和随机状态。仅读本Run及直接重试来源；损坏拒绝，无完整epoch时重新执行网络阶段，不承诺batch/GPU恢复。"
            elif profile.shape is ExecutionShape.JOINT_TEMPORAL:
                status, granularities = "conditional", ["completed_epoch"]
                reason = "仅CPU完整epoch；恢复同单LSTM和残差解码器、共享Adam、初始或父更新量参照及随机状态，不重拟合POD/尺度。仅读本Run或直接重试来源，损坏拒绝；普通无完整epoch可重执行，候选缺来源拒绝并须按专用生命周期处理。GPU恢复未开放。"
                if node.parameters.get("checkpoint_interval_batches", 0):
                    granularities = ["completed_batch"]
                    reason = "Joint普通及候选显式CPU完整共享Adam更新恢复；核对双网络/POD/尺度、初始或父参考、窗口排列、累计损失及随机状态。仅本Run/直接来源，缺失或损坏拒绝；不支持GPU或算子中点，不承诺跨环境逐位一致。"
            elif profile.shape is ExecutionShape.SAC_SIMULATION:
                status, granularities = "conditional", ["completed_episode"]
                reason = "预置及自定义SAC当前配置为仅CPU完整回合；同单直接失败Run须有完整Actor/双Q/目标/三Adam/温度/回放/随机及选优状态。损坏或缺失拒绝，不搜索祖先或全局，不用策略快照续训；中途回合重做，最终回合不重复更新。正checkpoint_interval_steps的完整步能力须按对应配置另行声明；GPU及任意算子中点恢复未开放。"
                if node.parameters.get("checkpoint_interval_steps", 0):
                    granularities = ["completed_step"]
                    reason = "SAC显式CPU完整交互步恢复；仅保存模拟转移、回放写入及本步所需全部优化完成后的状态，绑定间隔/本单/直接来源，校验模拟状态、五网络、三Adam、温度、RNG与选优；首回合可恢复，坏/缺来源拒绝。不支持任意算子中点、GPU或跨环境逐位保证。"
            elif profile.shape is ExecutionShape.TEMPORAL_FIELD:
                status = "unsupported"
                reason = "此执行路径未接通内部训练进度恢复；不得根据同名组件在其他路径的能力推断。"
            elif node.component == "CNNFieldEncoder":
                if "incremental" in node.parameters:
                    status = "not_evaluated"
                    reason = "增量候选的重试恢复资格未形成独立验证承诺，不按普通 CNN 宣称支持。"
                    if "component_definition" in node.parameters:
                        status = "conditional"
                        batch = node.parameters.get("checkpoint_interval_batches", 0)
                        granularities = ["completed_batch" if type(batch) is int and batch > 0 else "completed_epoch"]
                        reason = "受控自定义 CNN 候选已验证最小 CPU 重试；完整父身份、定义、数据与优化器/RNG冻结，仅读本Run或直接来源，损坏/缺失拒绝；GPU及跨平台恢复未验收。"
                    if "update_policy" in node.parameters["incremental"]:
                        status = "conditional"
                        batch = node.parameters.get("checkpoint_interval_batches", 0)
                        granularities = ["completed_batch" if type(batch) is int and batch > 0 else "completed_epoch"]
                        reason = "显式更新策略的 CNN 候选已验证最小 CPU 恢复；更新范围/BN策略、父身份、数据、优化器/RNG必须一致，冻结参数和统计逐键核对；仅读本Run或直接来源，损坏/缺失拒绝，GPU/跨平台未验收。"
                    if "transfer" in node.parameters["incremental"]:
                        reason = "CNN显式结构继承候选按完整epoch/batch恢复；目标定义、模块映射、初始化种子、更新策略及父/数据/设备/优化器/RNG身份冻结；仅读本Run或直接来源，损坏/缺失拒绝，不保证跨环境逐位一致。"
                    if "ewc" in node.parameters["incremental"]:
                        status = "conditional"
                        granularities = ["completed_batch" if node.parameters.get("checkpoint_interval_batches", 0) else "completed_epoch"]
                        reason = "CPU同结构CNN EWC恢复须保留父快照与旧训练文件；重算父重要性并精确匹配保存状态及线程/后端证据，仅读本Run或直接来源，失败拒绝从头回退。已验预置Conv2d完整epoch/首batch及head-only，自定义Conv1d/2d/3d首卷积块两种BN策略首batch重启；非全部结构枚举，硬中断及跨平台未验。"
                else:
                    status = "conditional"
                    batch = node.parameters.get("checkpoint_interval_batches", 0)
                    batch_enabled = type(batch) is int and batch > 0
                    if "hpo" in node.parameters:
                        granularities = ["completed_candidate", "candidate_batch" if batch_enabled else "candidate_epoch"]
                        reason = "受控搜索恢复须验证搜索日志、候选状态与累计预算；受监督CPU直接失败Run可按专用凭据/所有权/提交窗口及数值预检恢复。缺失或损坏证据拒绝，不承诺任意硬退出、GPU或跨平台恢复。"
                    else:
                        granularities = ["completed_batch" if batch_enabled else "completed_epoch"]
                        reason = "须有与数据、参数、设备及执行指纹一致的有效训练检查点；推理快照不能替代。显式失败retry仅读本Run或直接来源，缺失、损坏或身份不符拒绝，不改用其它索引来源或从头训练；从头训练须明确fresh/retrain。无显式来源的新建普通订单保持既有运行策略。"
                        if "component_definition" in node.parameters:
                            reason = "自定义 CNN 仅读取本 Run 或直接重试来源；完整定义摘要、数据、设备和训练状态必须一致，损坏/缺失拒绝，不搜索其它订单、不自动从头回退。"
            elif node.component in EPOCH_COMPONENTS:
                status, granularities = "conditional", ["completed_epoch"]
                reason = "已接通完整 epoch 训练状态恢复；不支持任意 batch 中点续训，仍须校验恢复制品。"
                if node.component == "LSTMBlackbox":
                    reason = "预置/自定义LSTM显式失败retry必须恢复直接来源的有效epoch；缺失、损坏或身份/数据不符拒绝，不检索其它订单进度、不从头回退。从头训练须明确fresh/retrain；无显式来源的新建普通订单保持既有可选恢复策略。不承诺完整随机轨迹或跨设备一致。"
                if node.component == "LSTMBlackbox" and node.parameters.get("checkpoint_interval_batches", 0):
                    granularities = ["completed_batch"]
                    reason = "独立预置/自定义LSTM或附单个受控固定PINN显式CPU完整更新恢复；核对数据/排列/AdamW/调度/选优和RNG及固定物理配方。仅读本Run及直接来源，坏来源拒绝；进度保留到Run成功落盘。不承诺跨设备或与默认模式轨迹一致。"
                if node.component == "TransformerAnomalyDetector" and node.parameters.get("checkpoint_interval_batches", 0):
                    granularities = ["completed_batch"]
                    reason = "Transformer显式CPU按完整优化器更新恢复；仅读本Run或直接重试来源，验证排列、游标、Adam、随机状态及数据身份；缺失/损坏拒绝，不搜索全局，不承诺跨模式或跨设备逐位一致。"
                if node.component == "FieldSurrogate" and "incremental" in node.parameters:
                    reason = "FieldSurrogate 候选仅 CPU，恢复本单及直接重试来源的完整 epoch；绑定订单、父数值身份、新数据和预算；缺失/损坏拒绝，不读取其它订单进度。交付失败保留，任务成功落盘后仅清理本 Run 进度；不承诺 batch 或跨环境逐位一致。"
                if node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                    reason = "独立LSTM候选显式失败retry仅恢复直接来源的有效epoch；核对父身份与窗口数据，缺失、损坏或身份不符拒绝，不读取其它订单进度、不重新开始父权重训练。不承诺batch或完整随机轨迹复现；固定PINN候选另按受控CPU状态合同校验。"
                    if node.parameters.get("checkpoint_interval_batches", 0):
                        reason = "CPU LSTM候选（可附受控固定PINN）继承父配方保存间隔，冻结父归一化/物理规则；恢复自身完整更新后的AdamW/排列/调度/选优/RNG，不重新开始父权重训练，不读取其它候选进度。损坏来源拒绝，交付失败保留进度到Run成功。"
                if node.component == "TransformerAnomalyDetector" and "incremental" in node.parameters:
                    reason = "独立 Transformer 候选仅恢复本单及直接重试来源的有效 epoch；核对父身份、数据、参数和设备，不读取其它候选进度；校准/导出/评估失败保留完整 epoch，不承诺 batch 或跨设备逐位一致。"
                    if node.parameters.get("checkpoint_interval_batches", 0):
                        reason = "Transformer CPU候选继承父配方的批次保存间隔；冻结父身份/归一化，恢复候选自身完整更新后的Adam/排列/游标/RNG。仅读本Run或直接重试来源，缺失/损坏拒绝，不读取其它候选进度；不承诺跨设备一致。"
                if node.component == "GNNTopologyModel" and "incremental" in node.parameters:
                    reason = "固定 POD/GNN 候选仅恢复本单及直接重试来源的完整 epoch；核对候选订单、父身份、POD、数据、参数、设备及可选 PINN 规则/损失历史，恢复优化器/调度器及随机状态；交付失败保留进度，不承诺 batch 或跨设备逐位一致。"
                    if node.parameters.get("checkpoint_interval_batches", 0):
                        granularities = ["completed_batch"]
                        reason = "固定POD/GNN候选显式CPU完整更新恢复；冻结父POD/拓扑/物理规则，核对自身排列、累计损失、Adam、调度和RNG。仅读本Run及直接来源，损坏拒绝；交付失败保留到Run成功，不承诺跨环境一致。"
                if node.component == "GNNTopologyModel" and "incremental" not in node.parameters:
                    reason = "普通GNN保持每轮全量单次更新；CPU完整epoch恢复严格核对数据/POD/配置/物理、Adam/调度/选优及RNG，只读本Run或直接来源，损坏拒绝且进度保留至Run成功。仅在同图上游失败记录能证明GNN未执行且无在途进度时允许首次执行；已进入却缺进度仍拒绝。CUDA仍为既有完整epoch路径，不承诺精确随机轨迹或跨设备一致。"
            if node.component == "TransformerAnomalyDetector" and "hpo" in node.parameters:
                status, granularities = "conditional", ["completed_candidate", "candidate_epoch"]
                reason = "仅Windows/CPU受监督失败搜索，提交隔离检查候选checkpoint/Adam/RNG/数据/身份并计入根预算；完成候选可复用，未完成候选恢复完整epoch。取消、仅停止凭据、缺失/损坏或未知占用拒绝。"
            nodes.append({"node_id": node.node_id, "component": node.component,
                          "internal_progress_status": status, "granularities": granularities,
                          "description_zh": reason})
    identification = profile is not None and {node.component for node in profile.graph.nodes} == {"PODIdentification"}
    image = profile is not None and profile.shape is ExecutionShape.IMAGE_CLASSIFICATION
    return {
        "scope": "graph" if profile is not None else "service",
        "checkpoint_eligibility": "not_evaluated",
        "nodes": nodes,
        "stage_reuse": "unsupported" if identification or image else "runtime_verification_required",
        "possible_outcomes": (["recovery_rejected"] if image else ["reexecution", "recovery_rejected"] if identification else
                              ["checkpoint_resume", "completed_stage_reuse", "reexecution", "recovery_rejected"]),
        "requirements_zh": [
            "服务级 nodes 为空，必须先校验具体图，不能从目录推出节点恢复粒度。",
            "声明只描述执行路径；尚未读取具体失败任务、训练状态、检查点或来源链。",
            "订单级import_onnx的独立批准CNN须额外核验全祖先的服务端启动记录和实际进程停止状态；"
            "POST /jobs/{job_id}/retry/validate仅作预检，提交和执行前仍复查。未知、存活、缺失或损坏凭据"
            "返回ONNX_RECOVERY_NOT_READY，不补造旧任务凭据，不静默从头训练。图级声明不是该停止资格。",
            "本声明仅读取模型图，不读取订单级training_control；普通CNN的epoch声明不授予受控训练恢复资格。"
            "受控CNN须查询GET /capabilities/cnn-training-control，并通过POST /jobs/{job_id}/retry/validate"
            "核对策略资格、检查点数值、来源链及同根剩余预算；预检不是执行许可，提交和执行仍复核，未知占用不得自动释放。",
            "阶段复用、内部进度恢复和失败重试是不同概念；不承诺每个节点都可阶段复用。",
            "缺失、损坏或身份不符的恢复点按实际路径处理，不保证自动从头执行，也不保证所有重试均为续训。",
            "实际结果读取任务 summary、阶段报告和模型卡，不以本声明显示已恢复；成功或取消任务不能直接 retry。",
        ],
    }
