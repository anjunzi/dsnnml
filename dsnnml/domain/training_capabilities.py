"""Describe current training operations without granting parent-model eligibility."""

from __future__ import annotations

import typing as _typing
from typing import Any

from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.initialization import initialization_policies, retraining_supported
from dsnnml.domain.recovery_capabilities import recovery_capabilities


def training_capabilities(profile: _typing.Union[GraphExecutionProfile, None] = None) -> _typing.Dict[str, Any]:
    """A graph declaration is not a job-state or artifact-integrity preflight."""
    supported_parent = None
    lstm = anomaly = field = temporal = condition_field = joint = sac = False
    if profile is not None:
        nodes = profile.graph.nodes
        cnn = (
            profile.shape == ExecutionShape.GRID_REGRESSION
            and len(nodes) == 1
            and nodes[0].component == "CNNFieldEncoder"
            and "hpo" not in nodes[0].parameters
        )
        if profile.shape == ExecutionShape.BLACKBOX:
            from dsnnml.domain.lstm_incremental import lstm_candidate_node

            try:
                lstm_candidate_node(profile.graph)
                lstm = True
            except ValueError:
                pass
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
        condition_field = len(nodes) == 1 and nodes[0].component == "FieldSurrogate" and "hpo" not in nodes[0].parameters
        joint = profile.shape == ExecutionShape.JOINT_TEMPORAL
        sac = (profile.shape == ExecutionShape.SAC_SIMULATION and len(nodes) == 1
               and "incremental" not in nodes[0].parameters)
        supported_parent = cnn or lstm or anomaly or field or temporal or condition_field or joint or sac
    frozen_fields = ["network_structure", "variable_order", "normalization"]
    if profile is None or cnn:
        frozen_fields[0] = "network_structure_unless_explicit_cnn_transfer"
    if profile is None or not (lstm or anomaly or field or temporal or condition_field or joint):
        frozen_fields.append("grid_shape")
    if profile is None or lstm or anomaly:
        frozen_fields.extend(["window", "preprocessing"])
    if lstm and any(node.component == "PINNConstraint" for node in profile.graph.nodes):
        frozen_fields.extend(["parent_recipe", "physics_rules_and_weight", "variable_units"])
    if profile is None or anomaly:
        frozen_fields.extend(["threshold_quantile", "calibration_policy"])
    if profile is None or field:
        frozen_fields.extend(["parent_recipe", "pod_basis_and_mean", "annulus_topology", "split_parameters", "physics_rules_and_weight"])
    if profile is None or temporal or joint:
        frozen_fields.extend(["parent_recipe", "pod_basis_and_mean", "coefficient_normalization", "point_order",
                              "window", "sampling_interval", "split_parameters"])
    frozen_fields = list(dict.fromkeys(frozen_fields))
    if profile is None or joint:
        frozen_fields.append("physical_field_normalization")
    if profile is None or condition_field:
        frozen_fields = list(dict.fromkeys(frozen_fields + ["parent_recipe", "pod_basis_and_mean", "rbf_operator",
            "coefficient_normalization", "ordered_coarse_dense_coordinates", "window", "split_parameters"]))
    modes = [
        {
            "operation": "new_training",
            "name_zh": "新建训练",
            "description_zh": "提交完整配方和数据建立新生产单；支持路径可选fresh，批准的独立自定义CNN可选import_onnx并绑定服务登记来源，导入仅CPU。默认保留运行恢复策略。",
            "status": "conditional",
            "endpoint": "POST /production-orders",
            "initialization": "runtime_policy",
            "initialization_policies": initialization_policies(profile),
            "reason_code": "PRODUCTION_PREFLIGHT_REQUIRED",
            "reason_zh": "须通过图、数据、设备、交付及参数校验；部分路径可复用已校验检查点。",
            "editable_fields": ["name", "recipe_snapshot", "data_bindings", "device", "acceptance_criteria", "delivery_options", "requested_delivery_format", "created_by", "order_id", "idempotency_key", "initialization_policy", "initialization_source"],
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
            "requirements_zh": ["省略配置字段时复制原配置；显式对象完整替换，不做深层合并", "初始化固定 fresh；复制时移除继承的 CNN/LSTM/Transformer/GNN/FieldSurrogate/JointTemporalField incremental，GNN另移除候选专用batch_size/seed/checkpoint_interval_batches，FieldSurrogate另移除候选专用seed，Joint保留这些普通训练参数；显式传入的配方不自动改写", "配置来源不是权重父模型；不覆盖来源、不继承验收结果或发布状态", "降维等非神经网络按重新拟合理解"] if retraining_supported(profile) else ["此执行路径尚未开放 fresh；不得从同名组件在其它配方中的能力推断资格"],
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
                "支持独立非 HPO 的 CNN、预置/自定义LSTM（可附单固定物理约束，仅CPU）、Transformer、固定 POD/GNN（可选冻结场 PINN）、同网格 POD/LSTM、CPU FieldSurrogate及受控CPU Joint；此图不在范围内。"
                if supported_parent is False else
                "支持独立非 HPO 的成功 CNN、预置/自定义LSTM（可附单固定物理约束，仅CPU）、Transformer、固定 POD/GNN（可选冻结场 PINN）、同网格 POD/LSTM、CPU FieldSurrogate及成功Joint（普通或受控候选）；尚未检查具体父任务、制品和服务运行模式。"
            ),
            "editable_fields": [] if supported_parent is False else ["artifact", "epochs", "batch_size", "lr", "seed", "device", "reason", "assessment", "idempotency_key"] + (["cnn_update_policy", "cnn_transfer", "cnn_ewc"] if profile is None or profile.shape is ExecutionShape.GRID_REGRESSION else []),
            "frozen_fields": [] if supported_parent is False else frozen_fields,
            "requirements_zh": [
                "CNN 可选 cnn_update_policy：all/head_only/selected_modules，模块为 blocks.N 或 head；BN统计可freeze/update_selected，未选中块始终冻结。省略保留原全量更新；不改变结构或继承父优化器。其它算法不支持该字段",
                "CNN可显式cnn_ewc：仅CPU同结构，须配对assessment及与父快照摘要一致的旧训练数据；只取旧train前N行，批次MSE梯度平方均值加权惩罚，不保证改善遗忘。与结构transfer互斥，验证选优仍只用新validation MSE；恢复需旧数据仍可用并复算重要性核对",
                "父任务成功且有服务自身版本化原生快照和 ONNX，提交及训练仍会校验完整性",
                "CNN可显式cnn_transfer到已校验新定义，须完整模块一对一映射、局部结构/张量兼容、新模块可训练；其余情况父结构冻结。输入输出变量/网格及父归一化仍冻结；不是任意ONNX或切片适配",
                "新训练数据须不同：CNN 比较文件摘要，LSTM 比较实际窗口摘要，Transformer 比较正常训练窗口摘要；结构、变量和预处理须符合父合同",
                "预置/自定义LSTM可附单个固定PINN节点，仅CPU：冻结完整父定义/配方、方程、正权重、变量/单位和归一化；质量规则仅输入诊断，须伴随输出相关规则。自身失败重试要求有效直接来源完整epoch或按父配方启用的完整batch，缺失/损坏/不匹配不得静默重训。动态权重及任意PDE未开放；配对数据评估不代表物理效果获批",
                "仅有外部 ONNX 不具备训练资格；具体参数约束见 IncrementalCandidateSubmit",
                "旧/新场景配对评估不参与训练选优，候选不自动发布",
                "Transformer 冻结父归一化和校准分位数，只用候选正常校准窗口重新拟合阈值；test 不参与校准",
                "GNN 冻结父 POD 基底/均值、环形拓扑、变量和切分规则；实际训练数组必须变化，新 Adam 与调度器不继承父进度",
                "GNN 可选单个固定 PINN 节点：冻结方程与正权重，父快照必须保存当前离散规则证明；不支持任意方程、动态权重或多变量物理场",
                "同网格 POD/LSTM 冻结父 POD、系数尺度、有序测点/变量、窗口及采样间隔；实际训练观测必须变化，新 Adam，不声称长期递推稳定性",
                "FieldSurrogate 固定条件→密场候选仅 CPU：冻结父 POD/RBF、归一化、窗口和有序粗/密坐标；仅 LSTM 继承权重，新 AdamW；新训练观测须不同于直接父，支持候选自身完整 epoch 重试及连续代际，不自动发布",
                "Joint仅CPU/ONNX、已配置的thread/process任务管理器和DefaultJobRunner（支持整Run隔离并保留节点spawn）；支持普通成功父及服务受理的成功候选父，冻结完整配方/POD/系数和物理尺度，继承直接父双网络、新共享Adam，保留最初拟合来源。必须经专用候选入口，不能直接提交含incremental的生产单；自身直接failed完整epoch可retry，缺失不得静默从头执行。受理初始Run失败且无进度残留时可显式POST /jobs/{id}/restart，mode=from_parent并提供原因/幂等键，创建新订单/Run，参数不变，不是恢复；新训练观测须不同于直接父，不遍历祖先或证明全谱系无重复",
            ] if supported_parent is not False else ["仅固定有效的预置/自定义LSTM物理图支持CPU候选；任意PINN图及未列出的固定组合未开放；SAC另走专用受控入口"],
        },
    ]
    for mode in modes:
        mode.setdefault("initialization_policies", [])
        if mode["operation"] == "new_training" and "import_onnx" in mode["initialization_policies"]:
            mode["requirements_zh"].append(
                "ONNX登记可选择identity_preserve_source_semantics（无包装、原单位MSE）或"
                "fixed_source_constants（固定Sub/Div→CNN→Mul/Add、源统计归一化输出MSE）；"
                "登记默认source_input_layout=grid，受控单Reshape展平源须显式flat_channel_first_c_order且配fixed_source_constants。"
                "订单须配对对应合同和完整登记引用，训练数据仍为六数组网格；不自动猜测布局、不重拟合统计、不推断原训练目标。")
        if mode["operation"] in {"new_training", "retrain"} and mode["status"] != "unsupported":
            mode["editable_fields"].extend(["training_control", "publication_required"])
            mode["requirements_zh"].append(
                "publication_required=true 需服务端已配置匹配的发布路径；重训省略时继承原配置，设备可用不代表允许发布。")
            mode["requirements_zh"].append(
                "training_control是订单级可选字段，不是节点parameters；仅受控独立CNN的CPU/ONNX路径可用。"
                "字段清单不授予策略资格：先查询GET /capabilities/cnn-training-control，"
                "提交及执行仍须核对服务端维护者资格清单；不得与HPO、incremental、ONNX导入初始化或批次检查点混用。")
            if mode["operation"] == "retrain":
                mode["requirements_zh"].append(
                    "training_control省略时继承来源配置，显式对象完整替换，不接受null；"
                    "fresh重训建立新的根预算，不继承原控制状态或已用预算。")
        elif mode["operation"] == "retry":
            mode["frozen_fields"].append("training_control")
            mode["requirements_zh"].append(
                "受控CNN沿冻结training_control和同根剩余预算恢复；"
                "retry/validate须做专用数值、资格及账本预检，预检通过不代表取得执行许可。")
    candidate = next(mode for mode in modes if mode["operation"] == "fine_tune")
    if supported_parent is not False:
        for enabled, name in (
            (profile is None or field, "gnn_checkpoint_interval_batches"),
            (profile is None or temporal, "temporal_checkpoint_interval_batches"),
            (profile is None or joint, "joint_checkpoint_interval_batches"),
        ):
            if enabled:
                candidate["editable_fields"].append(name)
    if profile is not None and profile.shape is ExecutionShape.MODAL_COMPENSATION:
        modes[0].update(description_zh="固定POD基底与显式分区的独立CPU系数补偿训练；仅runtime_policy或fresh，不接受ONNX导入初始化。",
                        reason_zh="须校验NPZ摘要、基底/快照/分区及n_low；不搜索其它订单的epoch恢复点。")
        next(mode for mode in modes if mode["operation"] == "retry").update(
            reason_zh="仅失败Run按冻结订单重试，读取本Run或直接来源完整epoch；缺失/损坏拒绝，不从头回退。完成阶段复用仍须验证制品。")
        next(mode for mode in modes if mode["operation"] == "fine_tune").update(
            reason_zh="模态补偿尚未接入父权重微调或继承权重训练。",
            requirements_zh=["不要把重新训练、失败续训或推理快照当作父权重候选入口。"])
    if profile is not None and any(node.component == "PODProjection" for node in profile.graph.nodes):
        modes[0].update(name_zh="新建源算子投影", description_zh="固定源算子和基底的投影构建及轨迹评估，不执行训练。",
                        reason_zh="仅独立CPU和bundle；必须固定源/基底/轨迹身份，不支持HPO或父权重候选。")
    if profile is not None and any(node.component == "PODIdentification" for node in profile.graph.nodes):
        modes[0].update(name_zh="新建采样动力学辨识", description_zh="固定基底的离散最小二乘拟合及独立轨迹验收，无梯度优化器。",
                        reason_zh="仅独立CPU/bundle；不支持fresh、父权重候选、HPO或epoch续训。")
        retry = next(mode for mode in modes if mode["operation"] == "retry")
        retry.update(initialization="reexecution", description_zh="同单失败Run创建新Run，复验固定来源后重新辨识和验收。",
                     reason_zh="不复用已完成阶段或训练检查点；来源缺失/损坏时失败，不交付旧包。")
    sac_requirements = [
        "SAC预置/自定义普通/fresh或服务受理的成功候选CPU父使用POST /jobs/{job_id}/sac-candidates，必填显式幂等键；不是通用candidates请求",
        "仅默认thread管理器和默认节点spawn、CPU/ONNX；父/新数据预检及提交重新核对运行版本/线程与权威制品",
        "继承同一最佳验证回合Actor、双Q、双目标Q及log_alpha；新建优化器、回放、RNG和回合预算",
        "冻结架构类别及hidden/component_definition、gamma/tau、A/B及物理语义；三个新初始状态集合与直接父全部集合隔离",
        "自身failed完整回合可同单retry，必填幂等键；缺失/损坏拒绝，不从头回退；成功候选可继续作为直接父，不证明全谱系数据独立",
        "parameters.checkpoint_interval_steps可选非负整数或null：省略/null沿父，0按完整回合，正值按完整交互步及回合尾保存；冻结于订单，retry不可修改。专用表单读取OpenAPI中SACCandidateSubmit，不使用通用fine_tune请求Schema",
        "自动比较父/候选ONNX在父test与候选test初态的表现，统一候选horizon，不参与选优、不自动批准；跨架构迁移和GPU未开放",
    ]
    if sac:
        fine_tune = next(mode for mode in modes if mode["operation"] == "fine_tune")
        fine_tune.update(endpoint="POST /jobs/{job_id}/sac-candidates",
            reason_zh="受控预置/自定义SAC普通/fresh或服务受理的成功候选父可创建新候选，仍需具体父/数据/运行环境预检。",
            editable_fields=["schema_version", "environment", "parameters.episodes", "parameters.horizon",
                             "parameters.batch_size", "parameters.lr", "parameters.seed",
                             "parameters.checkpoint_interval_steps", "idempotency_key"],
            frozen_fields=["hidden", "component_definition", "gamma", "tau", "A", "B", "control_semantics"],
            requirements_zh=sac_requirements)
    elif profile is None:
        next(mode for mode in modes if mode["operation"] == "fine_tune")["requirements_zh"].extend(sac_requirements)
    if profile is not None and profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
        for mode in modes:
            if mode["operation"] in {"new_training", "retrain"}:
                mode.update(initialization="fresh", requirements_zh=["Linux默认thread管理器/隔离节点进程、CPU或单卡CUDA训练、fresh、ONNX、本地千张分类NPZ；未授生产精度资格。"],
                            description_zh=("只复制图像分类配置并重新准入；新订单不读取旧模型或训练进度。"
                                            if mode["operation"] == "retrain" else "新建独立图像分类基准单；不读取旧模型或训练进度。"),
                            editable_fields=["name", "recipe_snapshot", "data_bindings", "device", "created_by", "order_id", "idempotency_key"],
                            frozen_fields=["initialization_policy", "requested_delivery_format", "delivery_options"])
            elif mode["operation"] == "retry":
                mode.update(status="unsupported", endpoint=None, editable_fields=[], frozen_fields=[], requirements_zh=[],
                            reason_code="GRAPH_RETRY_UNSUPPORTED", reason_zh="图像分类不保存检查点；失败后可用retrain创建独立fresh订单，不能续训。")
    if profile is not None and profile.shape == ExecutionShape.CNN_TEMPORAL:
        for mode in modes:
            if mode["operation"] in {"new_training", "retrain"}:
                mode["requirements_zh"].append(
                    "CNN→LSTM的fresh仅从头初始化LSTM；冻结CNN来源仍按配方读取和重验，不重新训练CNN。新订单不继承其它订单进度；CPU或单卡CUDA训练LSTM，同设备完整轮恢复，正整数checkpoint_interval_batches仅CPU。")
    if profile is not None and profile.shape == ExecutionShape.SAC_SIMULATION:
        for mode in modes:
            if mode["operation"] in {"new_training", "retrain"}:
                mode["requirements_zh"].append(
                    "预置及自定义SAC的fresh/retrain仅支持显式CPU，新订单不读取配置来源的权重、优化器、回放或随机进度；同单失败按已配置的完整回合/完整步合同恢复。父权重候选另走sac-candidates专用入口及预检，不能以fresh代替。")
    if profile is not None and any(node.component == "TransformerAnomalyDetector" and "hpo" in node.parameters
                                   for node in profile.graph.nodes):
        for mode in modes:
            if mode["operation"] == "retry":
                mode.update(status="conditional", reason_code="TRANSFORMER_SEARCH_SUBMISSION_RECHECK_REQUIRED",
                            reason_zh="仅受监督失败搜索；提交须执行耗时计入累计时间预算的隔离数值预检、原子预留及执行复核；仅停止凭据不能续训。")
        modes[0]["requirements_zh"].append("搜索新训练仅Windows默认thread管理器/受控节点进程/CPU/ONNX，必填幂等键与五数组数据合同。")
    return {
        "schema_version": "1.0",
        "scope": "graph" if profile is not None else "service",
        "parent_eligibility": "not_evaluated",
        "recovery": recovery_capabilities(profile),
        "modes": modes,
    }
