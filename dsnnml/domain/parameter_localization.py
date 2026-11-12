"""Chinese annotations for catalog parameter schemas; validation stays unchanged."""

from copy import deepcopy

PARAMETER_DESCRIPTIONS_ZH = {
    "input_variables": "输入变量名称列表；顺序须与数据输入列或通道顺序一致。",
    "output_variables": "预测目标名称列表；顺序须与数据目标列或输出通道一致。",
    "condition_variables": "工况条件变量名称列表；顺序须与工况数据的列顺序一致。",
    "field_variables": "物理场变量名称列表；顺序须与场数据的变量轴一致。",
    "point_ids": "网格点标识列表；顺序须与 snapshots 的空间点轴一致，训练与推理保持同一网格。",
    "hidden_dims": "各隐藏层的宽度列表，按网络层顺序填写正整数；更宽的网络通常需要更多内存与训练时间。",
    "hidden_dim": "隐藏特征维数；控制图网络的特征表示宽度。",
    "hidden": "SAC 策略与价值网络的隐藏层宽度，控制模型容量及计算开销。",
    "decoder_hidden": "联合训练中残差解码器的隐藏宽度；POD 基底冻结，残差解码器参与训练。",
    "attention_heads": "注意力头数；用于并行学习不同时序特征，须与网络特征维度兼容。",
    "n_layers": "网络层数；层数增加会增大模型深度与计算开销。",
    "seq_len": "每个输入时序窗口包含的时间步数；须与所选数据合同及模型输入一致。",
    "sequence_length": "预测下一时刻物理场所使用的连续历史时间步数；训练与推理窗口长度保持一致。",
    "stride": "相邻时序窗口起点之间的步长，以时间步为单位；步长越大，生成的窗口通常越少。",
    "dropout": "训练时随机丢弃特征的比例，用于抑制过拟合；取值为大于等于 0 且小于 1 的数。",
    "epochs": "训练总轮数，不是向已完成任务追加的轮数；通常每轮遍历一次训练集。",
    "batch_size": "每个训练批次的样本数量；增大批量通常会增加内存或显存占用。",
    "lr": "优化器学习率，控制每次参数更新的步幅；应为有限正数。",
    "seed": "随机种子，用于控制模型初始化或采样的随机性；不保证跨设备逐位一致。",
    "split_seed": "数据切分使用的随机种子；用于复现训练、验证和测试样本分配。",
    "early_stopping_patience": "验证指标连续未改善时容忍的训练轮数；用于控制提前停止。",
    "energy_threshold": "累计能量保留比例；例如 0.99 表示目标保留 99% 的能量。自动选阶时比例越高通常保留更多模态；显式 n_modes 的行为以所用模型合同为准。",
    "n_modes": "保留的降维模态数量；null 表示按累计能量阈值自动选择，显式指定时须满足数据可用秩等限制。",
    "columns": "用于降维的快照数值列名称列表；null 表示按数据读取规则自动选择，时间列不应作为场变量。",
    "time_column": "时间列名称；null 表示未显式指定时间列。该列用于时间信息，不作为降维的物理场特征。",
    "dt": "DMD 相邻快照的采样时间间隔，应为正数；单位须与数据时间定义一致，影响模态频率和增长率。",
    "n_rings": "环形网格的径向环数；须与输入场数据的网格布局一致。",
    "n_sectors": "每个径向环的周向扇区数量；须与输入场数据的网格布局一致。",
    "n_vars": "每个网格点的物理变量数量；须与场数据通道数量一致。",
    "aggregator": "图神经网络的邻居特征聚合方式；具体可用值由当前图网络实现约束。",
    "train_ratio": "划入训练集的样本比例；与验证、测试比例共同确定数据切分。",
    "val_ratio": "划入验证集的样本比例；验证集用于训练选优，不替代独立测试集。",
    "test_ratio": "划入独立测试集的样本比例；测试数据不参与训练选优。",
    "train_fraction": "时间序列训练段所占比例；按时间顺序切分，POD 和归一化只使用训练段拟合。",
    "validation_fraction": "时间序列验证段所占比例；剩余时间段用于独立测试，各段须满足窗口长度要求。",
    "target_node": "物理约束附着的可训练节点 ID；不是独立推理模型或新的数据连接。",
    "equations": "启用的物理方程或约束标识列表；须选择服务已实现并支持当前模型的约束。",
    "lambda_pde": "物理方程残差损失的权重，用于平衡数据拟合与物理约束；不代表物理精度验收阈值。",
    "weight_strategy": "物理约束损失的权重调整策略；可用策略及生效方式取决于当前约束训练实现。",
    "order": "目标降阶系统的状态维数；须满足原系统阶数、可控性等降阶算法限制。",
    "expansion_point": "Krylov 矩匹配的展开点；用于构造局部近似，须满足相关线性系统可求解条件。",
    "frequency_min": "频域验证的频率扫描下界；须与上界及系统时间单位保持一致。",
    "frequency_max": "频域验证的频率扫描上界；应高于下界，决定验证覆盖的频率范围。",
    "frequency_points": "频域验证的采样点数量；点数增加会提高扫描密度并增加计算开销。",
    "episodes": "SAC 在受控模拟环境中的训练回合数；不表示真实设备交互次数。",
    "horizon": "每个模拟回合的最大步数；达到上限属于回合截断，不等同于环境自然终止。",
    "gamma": "SAC 奖励折扣因子；控制未来奖励对当前价值估计的影响。",
    "tau": "SAC 目标网络软更新系数；控制每次更新混入当前网络参数的比例。",
}

_HPO_ZH = {
    "repetitions": "可选多种子评估；覆盖节点seed，每个候选使用相同有序训练种子，交付种子事先指定。",
    "training_seeds": "每个候选独立训练的有序种子列表，1至16个不重复uint32整数；不改变搜索顺序种子。",
    "aggregation": "候选选优聚合：mean为平均验证损失，worst为最大验证损失，均越小越好。",
    "delivery_seed": "选中候选的预先指定交付种子，必须属于training_seeds，不按结果挑选最好种子。",
    "max_evaluations": "显式候选乘种子次数额度，1至256；训练仍受累计256轮和时间预算约束。",
    "search_space": "待搜索参数及其有限候选列表；仅支持 lr、batch_size、channels、kernel_size，组合数不超过 256。",
    "max_trials": "实际评估的候选数量，整数且为 1 至 16；不能超过候选组合数。",
    "timeout_seconds": "同一次搜索及其重试链累计使用的协作式时间预算，单位秒，范围 1 至 3600；包含校验、导入和交付，重试不重置；不是操作系统硬超时。",
    "seed": "生成候选顺序的随机种子，范围 0 至 2**32-1；不覆盖网络训练种子。",
    "lr": "学习率候选列表；每个值须大于 0 且不超过 1，不允许重复值。",
    "batch_size": "训练批量大小候选列表；每个值为 1 至 1024 的整数，不允许重复值。",
    "kernel_size": "卷积核尺寸候选列表；可选 1、3、5、7，不允许重复值。",
    "channels": "卷积通道配置候选列表；每项为 1 至 4 层的通道宽度列表，每层宽度为 1 至 128 的整数。",
}


def localized_parameter_schema(name, schema, description=""):
    """Return an independent schema copy containing additive Chinese annotations."""
    result = deepcopy(schema)
    result["description_zh"] = description or PARAMETER_DESCRIPTIONS_ZH.get(name, "参数 " + name + " 的配置值。")

    def annotate(node, parameter_name, in_hpo=False):
        for key, child in node.get("properties", {}).items():
            child["description_zh"] = (_HPO_ZH.get(key) if in_hpo else None) or child.get("description") or PARAMETER_DESCRIPTIONS_ZH.get(key, "参数 " + key + " 的配置值。")
            annotate(child, key, in_hpo)
        if isinstance(node.get("items"), dict):
            item = node["items"]
            item["description_zh"] = "列表中的一个元素；顺序和取值约束见所属参数说明。"
            if in_hpo:
                item["description_zh"] = {
                    "lr": "一个候选学习率，取值大于 0 且不超过 1。",
                    "batch_size": "一个候选批量大小，取值为 1 至 1024 的整数。",
                    "kernel_size": "一个候选卷积核尺寸，可选 1、3、5、7。",
                    "channels": "一个候选卷积网络的各层通道宽度列表。",
                }.get(parameter_name, item["description_zh"])
            annotate(item, "channel_width" if parameter_name == "channels" else parameter_name, in_hpo)
            if parameter_name == "channels" and "items" in item:
                item["items"]["description_zh"] = "该卷积层的通道宽度，取值为 1 至 128 的整数。"

    annotate(result, name, name == "hpo")
    return result
