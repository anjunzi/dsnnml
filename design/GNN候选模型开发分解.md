# GNN 场代理候选：开发分解

更新：2026-09-22。状态：**固定 POD/GNN 及可选冻结场 PINN 候选 API 已接通，专项交付回归继续验证**。范围为 TM-05 与必要的固定配方接线，不扩展任意 DAG。

## API 与团队接入速查

1. 用具体父图的 `training_capabilities.modes[fine_tune]` 判断是否属于支持形状；不是仅看组件名称。
2. `GET /jobs/{id}/candidate-parent-validation` 只检查成功父任务、配方、阶段清单和制品读取前提，不加载权重。
3. `POST /jobs/{id}/candidates/validate` 接收下表请求，限时 45 秒、单并发子进程联检父快照、新数据及可选评估文件；不创建任务、不训练、不执行 ONNX，不保证设备容量。
4. `POST /jobs/{id}/candidates` 使用相同请求生成独立订单，将同一数据引用绑定 POD.snapshots/GNN.conditions；返回 202 后轮询 jobs 或订阅事件。预检通过不是授权令牌，运行时重新校验。
5. 成功后读取 summary/card/model；失败仅用原方案 retry；retrain 表示新单 fresh，会移除 incremental 及 GNN 候选专用 batch_size/seed，重新拟合 POD。

| 字段 | 类型/限制 | 默认/推荐起点 | 中文含义 |
|---|---|---|---|
| artifact | ArtifactRef；本地固定版本/SHA 的 annulus-field-pairs-v1 NPZ | 必填 | 新工况训练数据；conditions/fields 两数组 |
| epochs | int，1–256 | 2 | 新候选总轮数，不是给父任务追加轮数 |
| batch_size | int，1–1024 | 16 | 候选训练、验证和完整场评估批量；显存不足需减小 |
| lr | float，(0,1] | 0.0001 | 新 Adam 初始学习率 |
| seed | int，0–2**32-1 | 42 | 候选训练随机性；不改变父 split_seed |
| device | cpu/gpu/cuda/cuda:N，可省略 | 沿父设备 | 显式设备不可用则拒绝，不自动降级 |
| reason | 非空字符串 | 必填 | 新候选建立原因 |
| assessment | 可选对象，retention_data/adaptation_data 两份固定 ArtifactRef | 建议提供独立旧/新场景 | 训练完成后父子全场配对评估，不参与选优 |
| idempotency_key | 可选字符串 | 后端每次业务请求生成 | 网络重放避免重复建单 |

父结构、POD、变量、拓扑、切分及早停设置均冻结。候选规模额外限定 hidden_dim≤2048、n_layers≤32、n_heads≤256、patience≤256，
并保留数据/快照/激活估算预算；这些限制不是生产精度或硬内存承诺。普通 GNN 不接受候选专用 batch_size/seed。
可附单个 PINNConstraint：单变量场，固定正 lambda_pde，mass_conservation / momentum_conservation（或其既有别称 momentum_smoothness）；
方程和权重不可修改，父快照必须有匹配的 physics_contract。未知/重复方程、禁用/零权重或空约束节点、动态权重策略、HPO、
任意换层/换 POD、任意外部 ONNX 训练和候选 FMU 不支持。规则只描述既有正则残差，不证明数据确实是物理偏差场。

结果：`summary.incremental` 与 `card.training.incremental` 保存固定父身份和 frozen_parent_basis_and_mean；
`summary.candidate_assessment` 与 `card.evaluation.candidate_assessment` 保存配对报告。未请求评估不会生成报告，
`catastrophic_forgetting_evaluated=false`；请求后为 true 仅表示已进行经验比较，不代表灾难性遗忘认证。

## 1. 先纠正范围

目前生产中的 `GNNTopologyModel` 不是独立数据到输出服务，而是 `field-surrogate-staged-v1` 的中间训练节点：

`NPZ conditions/fields → POD 编码 → GNN 条件到系数 → PODDecoder 全场重建 → ONNX`

配方还可包含针对 GNN 的固定 PINN 约束。执行代码位于 `dsnnml/service/gnn_execution.py`；模型位于 `dsnnml/models/gnn_topology.py`。
不能因为存在 GNN 权重就让单节点候选 API 接受它，也不能重新拟合 POD 后直接装载原 GNN 输出层：POD 坐标基变化会改变每个系数的含义。

## 2. 首版开发决策

沿用现有场代理配方，冻结父 POD 的场均值、基底、模态数及图拓扑，仅训练 GNN 参数。
原生推理快照记录带/不带 PINN 的训练来源；PINN 候选还须核对实际方程、权重、离散算子和损失版本证明，缺少时拒绝而不推断历史兼容。
这是现有模型的受控继承，不增加一种独立 GNN 数据契约，也不自动开放其它组合。

| 项目 | 固定规则 | 原因/限制 |
|---|---|---|
| 图语义 | 固定 n_rings/n_sectors、圈优先扁平节点顺序、node-major 场变量顺序 | 相同节点数量不代表相同拓扑/变量含义 |
| 结构 | 固定条件和场变量、模态数、hidden_dim、层数、聚合方式、dropout；GAT 还固定头数/负斜率 | 只按权重张量形状检查不足以确认兼容 |
| POD | 冻结父 field_mean/basis 和配套配置/拟合信息 | 保持父子系数空间一致；可能无法表达新工况的新模态 |
| 归一化 | 保持现有路径；当前条件直接输入、场按 POD 均值中心化，没有 CNN/LSTM 式独立尺度拟合 | 不在微调中偷偷新增条件标准化或重拟合尺度 |
| 优化 | 新 Adam、新调度器、新训练预算；不继承父 optimizer/RNG/epoch | 候选与失败续训是不同操作 |
| 数据 | 复用 conditions/fields NPZ；固定 SHA-256、版本、条件/场变量及拓扑元数据；校验实际 float32 数组和训练切分身份 | 同一内容重压缩、只换文件名或留出集不算新增训练数据；来源独立由数据方审核 |
| 切分/选优 | 保留当前 train/validation/holdout 语义，POD 不参与新拟合；只按 validation 选优 | test 不参与选优；数据切分必须可复现、不可交叉 |
| 评估 | 对同一固定旧/新场景 holdout 运行父子完整 cond→field ONNX | 系数误差不等同于最终场误差，也不能在不同 POD 坐标上直接比较系数 |
| 发布 | 生成独立候选、父子血缘与差异报告 | 不改父文件，不自动通过业务验收，不自动上线 |

如果新数据在固定父 POD 子空间中的投影误差很大，应如实报告，建议用户重新训练完整配方；不能把结构变化伪装成兼容微调。

## 3. 当前基础和缺口

- 已有：固定环面拓扑（sage/gat）、POD 挂载、场 PINN 约束、验证选优、epoch 恢复、ONNX/场评估及完成节点恢复。
- 已有节点制品：`checkpoints/<node_id>-gnn.pt` schema 2.0，包含配置、权重、训练历史与嵌套 POD；它是阶段制品，不是已批准的候选训练快照。
- 已补：CPU 原生推理快照、实际数组/切分身份、固定拓扑及 POD 一致性校验，保存失败保留 epoch。见下节原生快照说明。
- 已补内部父准备：通过当前 Run 的唯一成功 GNN 阶段清单受限读取原生快照，支持 restored 制品；校验后安装父 GNN 权重和冻结 POD，不拟合 POD、不继承优化器/RNG/进度。只允许无物理约束来源；完整数组相同或训练子集相同均不作为新训练数据。
- 已补内部新数据读取：版本/SHA 固定的 annulus-field-pairs-v1；变量和 topology 元数据匹配；两个 NPY 头及合计分配大小先检查，再读取有限 float32 数组；私有 Torch generator 生成真实切分并计算指纹。读前、读后及使用后校验文件摘要，无文件写入。
- 已补内部固定评估：父子完整 cond→field ONNX 在同一 holdout 上运行，按场变量聚合节点误差，另报固定父 POD 的场投影残差；不拟合、不选优、不发布。
- 已补内部候选训练：真实 minibatch/seed、新 Adam/CosineAnnealingLR，冻结 POD、validation 系数 MSE 选优、独立完整 epoch 状态、候选身份/数据/设备/预算/优化器/调度器/RNG 恢复校验。CPU/CUDA SAGE/GAT dropout 同设备连续/恢复一致性已有测试。
- 已接：冻结 POD 阶段、候选 GNN、完整场解码/评估、统一 API 预检/提交及 retry/retrain。父准备的指纹由受控数组读取计算，不信任外部 JSON 声明。
- 候选 NPZ 有预算地整体加载到 CPU，训练/验证及全场 holdout 按批送入设备；不同于通用流式数据管道，转换仍有额外开销，不承诺硬内存上限。
- 普通 GNN 每个 epoch 仍为全训练集一次更新，普通路径没有可生效的 batch_size；新增内部候选训练才执行分批更新。生产接线须区分候选 seed 与冻结的 split_seed，不能顺手改变普通训练语义。
- 普通 GNN epoch 恢复仍没有完整 RNG 恢复，不宣称 dropout 逐位等价续训；候选完整 epoch 已保存专属随机状态并接入服务 retry 生命周期。

### 原生快照说明（已实现）

普通固定场代理训练生成 `gnn/gnn_field.pt` schema 1.0；阶段恢复导入后实际位置可能在当前 Run 的 restored 目录，维护者应以 `/jobs/{id}/stages` 的 GNN `artifacts.native_snapshot` 和完整性摘要为准。
文件保存 CPU 权重、固定 annulus-ring-major 拓扑、raw_conditions_pod_centered_fields 预处理策略、POD 配置/均值/正交基/能量信息、实际数据与切分摘要和 physics 来源。
它不保存 optimizer、训练历史、epoch 或 RNG；现有 `checkpoints/<node_id>-gnn.pt` 仍是分阶段生产制品，两者职责不同。

校验逐项比对拓扑常量、GAT 邻接索引及精确掩码（合法位置允许 -inf，其余权重要求有限），并检查 GNN/POD 两份均值和基底完全一致、POD 基底正交及报告一致性。
原子保存失败或取消不覆盖原文件；不自动迁移旧阶段，加入原生快照时图执行版本由 3.0 升为 4.0；
2026-09-22 加入实际物理规则证明后升为 5.0，旧完成阶段重新执行。
实际 float32 数组指纹包含全数据、训练子集和三段切分；进入恢复前检查指纹。旧恢复状态不匹配时遵循已有 GNN 策略：`checkpoint_state_invalid`，本 Run 从头训练，不冒称已续训。
summary/card.extra 暴露 dataset_fingerprint 与 native_snapshot_schema；这些是身份记录，不证明数据来源独立或物理精度。

内部父读取限制：阶段目录最多 64 个条目、所有 JSON 合计不超过 8 MiB；原生快照文件、声明展开及 ONNX 各不超过 128 MiB。
核验任务成功状态、阶段 schema/运行身份/文件名、唯一 GNN 阶段、当前 Run 内路径、清单大小及双方固定 SHA-256；
没有清单时不回退到松散默认文件。拒绝软链接/junction 与跨任务路径，解码使用 CPU `weights_only=True`。
这不是操作系统沙箱或硬 RSS 上限，公开预检使用有时限的进程隔离；PINN 候选额外检查 frozen_parent_physics_contract。

### 候选数据读取约定

- ArtifactRef：`kind=dataset`、`format=npz` 或 `application/x-npz`、`checksum=sha256:<摘要>`。
- metadata：`contract_id=annulus-field-pairs-v1`、非空 `dataset_version`、有序且唯一的 `condition_variables` / `field_variables`、`topology={n_rings,n_sectors,n_vars}`。沿用现有 ring-major/sector-minor/node-major 变量相邻约定，不新建数据契约；结构检查不能证明单位和来源。
- NPZ 精确包含 `conditions.npy`、`fields.npy`；接受 NPY 1.0/2.0、C/Fortran 顺序及可转为有限 float32 的实数；拒绝重复、额外、路径成员、声明大小不符、bool/complex/object/字符串和非有限值。
- 文件、成员声明展开总量、转换后两数组总量分别不超过 256 MiB；最多 100000 行、2048 图节点。读取是有预算的内存加载，不是流式训练、GPU 显存或进程 RSS 保证；转换和训练还有额外开销。
- 使用已解析的 `train_ratio/val_ratio/test_ratio/split_seed`，按普通训练同样的随机排列和向下取整规则保留至少 2/1/1 行。候选请求不得改变父切分策略，生产入口严格核对冻结配方。
- 返回只读规范数组和实际切分；不拟合 POD，不消费全局 RNG，不创建临时数据文件。调用方通过实际指纹进入父准备；测试/留出不参与新权重的选择。

### 固定全场评估

父/子 ONNX 都必须是单个 float32 条件输入到完整 float32 场输出、动态 batch、无状态；不能拿 POD 系数输出代替完整场。
两个版本分别在同一份 retention/adaptation NPZ 的相同 holdout 索引上推理，字段语义和元数据沿用上节。
每变量 RMSE/MAE/R2/MAPE/max_error 对样本和节点等权汇总；sample_count 是工况样本数，metric_row_count 是样本×节点数，二者不可混用。
MAPE 为比例而非百分数，接近零的真实值会使 MAPE 很大；常值目标的 R2 也需谨慎解释。
额外 relative_l2 使用未中心化目标全局 L2，与普通场训练的 POD 中心化样本相对误差定义不同，不直接混比；多变量混合还受单位尺度影响。

父 POD 从固定摘要校验后的原生快照取得；评估模块复用 POD 正交性、变量、形状和报告校验，
以 float64 计算 `(field-mean) @ basis @ basis.T + mean` 的投影残差，不重新拟合。
投影残差是冻结子空间的诊断，不是逐变量的理论误差下界、工程合格阈值或候选发布决定；不得由外部传入任意 POD 冒充父模型。
读取预算同上，ONNX 各 128 MiB，CPU ORT 单线程，推理批次至多 64 样本并按条件/完整场宽度控制元素预算；宽单样本仍占一批，非硬 RSS 保证。
输出父子 RMSE 增减及经验性退化标记，保留数据/模型摘要；不证明来源独立、统计显著性或工程精度，不使用 holdout 选择训练权重。

### 候选分批训练和完整 epoch 恢复

`fit_gnn_candidate` 只接收经过受控读取/父准备的数据与模型，先重算实际指纹核对血缘；不负责公开任务准入。
epochs 1–256、batch_size 1–1024、lr (0,1]、seed 0–2**32-1、patience 1–256。每轮独立打乱训练索引，尾批保留，
validation 不打乱、不反向传播、按实际样本数加权聚合系数 MSE；holdout 不训练、不选优。每轮更新一次余弦调度器，
沿用 1e-9 的验证改善阈值与 patience 早停，返回验证最佳权重。固定父均值/基底为 buffer，不接受重新拟合。
批次有粗略激活元素估算门禁，按训练/验证/holdout 最大实际批量检查；预检、运行准备（包括阶段复用前）和训练入口共用规则。
超限要求减小 batch_size，不自动忽略用户参数，也不承诺硬显存上限。

每个完整 epoch 的回调收到独立 CPU 快照，包含最后和最佳权重、Adam 矩、调度器、历史、CPU/所选 CUDA RNG、采样器状态；
保存异常向上抛出，不吞掉。真实 RunCheckpointStore 的外层仍负责文件归属、摘要与执行指纹，内部恢复只接其验证后的 `candidate_state`。
稳定 candidate_id 必须沿同一候选 retry 链传递，不能用共同父模型 ID 代替；即便父/数据/预算相同，另一个候选的 epoch 也拒绝。
生产接线使用不可变 production order_id，并将其纳入三阶段缓存身份；候选不会读取全局 epoch 索引，
只检查自身或明确的直接 retry 来源。最终轮恢复即使没有新训练，也先在当前 Run 保存自己的有效 epoch 副本，避免连续交付失败丢失恢复链。
恢复完整核验身份、结构、冻结缓冲、历史最佳点、Adam 步数/矩、精确调度器和采样器状态后再安装；不兼容直接拒绝，不能冒称续训。
最后一轮或已早停快照只恢复最佳权重、不追加更新；完整交付成功前不得清理最后 epoch。
RNG 保护用于顺序或进程隔离调用，不等于同进程多线程 Torch 隔离，也不保证跨设备/库版本逐位一致。

## 4. 执行顺序

| 步骤 | 算法服务实现 | 验收出口 |
|---|---|---|
| TM-05.1 原生快照 | 将推理候选状态与阶段历史/epoch 状态分开，原子保存 CPU 权重、POD、结构语义和数据指纹 | CPU/CUDA 输出一致性在规定容差内；保存失败不覆盖；普通生产回归；不迁移旧制品 |
| TM-05.2 兼容校验 | 无模型修改地校验配置、变量/拓扑、CPU 张量、POD 两处状态一致性及新增训练数据 | 同形状异语义拒绝；GAT 固定 mask 的合法 -inf 不能被误判为一般坏权重；拓扑固定缓冲严格比对 |
| TM-05.3 父准备/训练 | 冻结 POD，不触发重新拟合；先完整校验再安装父权重；新 optimizer/scheduler，候选 batch_size/seed 实际参与分批训练 | 首次更新前权重一致、POD 不变；调度器按 epoch 更新；尾批/切分/随机状态恢复验证；新候选不串用旧进度；PINN 未验证时拒绝 |
| TM-05.4 固定评估 | 父子完整 ONNX、同一固定 holdout、场误差及父 POD 投影误差 | 相同模型零差异；实际退化如实输出；不拿 test 选优；批次和资源上限明确 |
| TM-05.5 API/生命周期 | 精确识别已支持配方，接统一 candidates/validate 和 candidates；自身 retry、fresh retrain、冻结字段说明 | 预检无副作用；错误图/数据/父状态拒绝；取消/幂等/收尾失败恢复；前端不按组件名称推断资格 |
| TM-05.6 PINN/交付 | 按既有方程和参数进行专门校验与测试，补最小模拟数据、CPU/CUDA、真实 HTTP、Python 3.8 和目标部署环境验证 | 每个环境独立记录证据；安装包/真实精度/生产容量不由单元测试替代 |

TM-05.1–5 与 TM-05.6 的固定场 PINN 生产接线已实现；模拟数据生成器/真实 HTTP 验证入口见[场代理样例](../sample_data/minimal_field_chain/README.md)。
TM-05.6 的 PINN 专项 HTTP、安装包和目标环境交付继续推进；实际运行证据以[交付基线](项目当前状态与交付基线.md)为准。
与 TM-06 的重叠仅是这一条固定场代理配方，不代表其它组合完成。

## 5. 外部团队工作分配

- 后端/数据方：继续维护数据集与不可变版本，提供条件/场变量、单位、节点拓扑顺序及来源记录；无需维护算法权重或自行拼装 POD 检查点。
- 前端：按具体图能力和父任务预检开放 GNN 候选；展示冻结 POD/拓扑、候选预算、固定旧/新场景和投影误差提示，不提供任意换节点/换基底按钮。
- 用户讲解：微调是在原空间表示下学习新工况，不是重新创造一个更宽的场表示；有些新变化必须重新训练降维与代理全链路。

无需再次确认既有四类训练入口。真实数据正常性/独立性、业务误差阈值和上线批准仍由业务方决定。

## 6. PINN 候选实现与专项交付

第一步内部实现已加入 `dsnnml/training/fixed_field_physics.py`：小接口封装严格规则、CPU 规范算子摘要和可微残差，
复用既有残差公式，不前向模型、不拟合 POD、不修改权重/RNG。拒绝禁用、空/未知/语义重复方程、非 fixed 策略、非正有限权重及多变量场。
momentum_smoothness 仅作为已有名称别称显式记录，不允许和 momentum_conservation 同时累计；不把平滑残差冒称完整动量方程。
规则模块第一批 37 项测试及既有物理/配方/文档回归共 95 项通过。
2026-09-22 内部训练、恢复和固定评估已接规则模块：候选每批单次预测，同时计算系数 MSE 和重建场物理项；
记录 train_loss（监督）、phys_residual（未加权物理残差）、train_total_loss（总损失），validation 仍仅用系数 MSE 选优。
有物理约束的完整 epoch 使用 1.1，绑定完整 physics_contract 并校验历史总损失；无物理约束仍为 1.0，两者不得混恢复。
原生快照支持显式保存/核验 physics_contract，并可要求必须提供；不会根据旧 physics 字段补造证据。
固定 ONNX 评估可输出父/子/真值的按 holdout 样本加权残差与父子差值；带诊断报告为 1.1，不改变预测误差指标或自动审批。
普通父训练已接规范算子，并把实际 physics_contract 写入原生快照、阶段制品和完整 epoch，解码时核对预期规则并写入模型卡/summary。
普通训练保留现有全批监督和第二次物理前向，不冒称和候选使用相同 Dropout 样本；这里只统一残差算子。
非固定权重策略、未知/重复的有效物理项拒绝；启用正权重约束的场限定单变量及最多 2048 节点。
零权重/空约束普通任务仍按禁用约束执行，但没有可继承物理规则证明，也不具备 PINN 候选资格。
恢复时证明缺失/不同的普通断点重新训练并记录 checkpoint_state_invalid，不标为成功续训；不补造历史证据。
内部受控读取已核对冻结四节点配方及显式物理证据，三阶段处理器已接训练、1.1 自身恢复、原生保存、分批解码/模型卡和可选配对诊断。
CPU/CUDA SAGE/GAT 内部阶段、连续交付重试、拒绝伪造阶段规则均已覆盖；完整父读取回归 80 项、阶段及父检查 49 项通过。
公共图准入、候选前提/联检、能力目录已统一开放这一固定四节点形状，内部临时 opt-in 已移除；其它 PINN 图仍拒绝。
父前提接口只检查文件/配方，pending_checks 明确列出 frozen_parent_physics_contract；必须继续候选联检，不能把 readable 当作物理兼容。

代码核对表明现有场约束仅支持单变量场：面积加权净偏差平方，以及环形邻接的图拉普拉斯平滑残差。
后者在现有字段中名为 momentum_conservation，不应向用户解释为已求解完整动量 PDE。
扩展不采用任意方程文本，也不复用黑匣 LSTM 的变量索引型物理约束。

1. 集中建立“固定场物理规则”模块：仅受支持的单变量环形偏差场、固定正权重、受支持且无重复的方程；拒绝未知方程静默跳过、不可生效权重策略及空/禁用伪 PINN。先单独验证规则，不开放 API。
2. 增加可核对的离散算子/损失约定版本。现有原生快照只有 physics 来源，不能单凭该字段推断历史算子一致；必要时隔离旧完成阶段，缺少证据的父模型明确拒绝，不伪造或迁移。
3. 在冻结 POD 后的完整场上计算物理惩罚，与系数监督损失分开记录；训练总损失为监督项加固定权重物理项。候选每批只前向一次，再从系数重建场，避免 dropout 两次采样对应不同预测。
4. 保持 validation 系数 MSE 选优，holdout 不参与调参；自身恢复须核对物理规则、权重和历史损失字段，不能混用无 PINN 或其它约束恢复点。
5. 全场分批评估增加各物理残差；父子固定旧/新场景仍统一比较完整 ONNX，不把平滑改善自动当成精度提升或工程守恒验收。
6. 完成 CPU/CUDA SAGE/GAT、梯度确实受约束影响、POD 冻结、恢复一致性、失败/取消/重试、模型卡和真实 HTTP 回归后，再开放精确四节点配方及同源能力声明。

完成上述单一配方后，再按 TM-06 顺序研究同网格 POD/LSTM 的冻结基底与时间窗口合同；不复用 GNN 数据合同冒充时序场数据。
