# GNN 场代理候选：开发分解

当前候选核对（CLOSE236，2026-11-11）：**当前冻结候选为CLOSE192**。原12文件167项CPU用例双平台通过，含预置/自定义SAGE/GAT、派生POD、固定单标量场PINN及候选/普通恢复。普通每epoch全训练集更新与候选小批次恢复仍分开；4个真实CUDA用例未执行。 本轮不新增或放宽API，不安装部署；真实效果/GPU/跨环境及完整发布另验。WIN01仍待审。来源摘要、逐项需求和实际回执见[当前计划](算法服务演进计划.md)与[交付基线](项目当前状态与交付基线.md)。下方旧候选编号与通过数均为历史，不继承为当前资格。

历史更新：2026-11-01。93当时新候选已纳入三处能力说明与本指南；两端公开合同37、普通完整epoch4和交付恢复4均通过，gRPC政策另留证。旧74的87—92批专项属于历史候选，不合并为新包资格。原生/阶段/恢复制品分层，旧完成阶段失效不授权自动重训。[当前证据与工作区差异](算法服务演进计划.md)。范围仍为既有固定配方，非任意DAG。

87批使用12条合成工况、12节点场、测试构造的父原生快照及POD，父ONNX仅为摘要占位字节；候选最多3epoch（batch恢复2epoch），只证明内部数值/状态恢复。88批HTTP另行实际生产微型父订单及候选、父子ONNX评估，每次最多2个CPU epoch；仅其内部阶段单项仍用构造父快照。87/88批每端分别6/2项CUDA明确未选择，不称为GPU通过；服务正常关闭后重开不是硬杀或断电。

## API 与团队接入速查

1. 用具体父图的 `training_capabilities.modes[fine_tune]` 判断是否属于支持形状；不是仅看组件名称。
2. `GET /jobs/{id}/candidate-parent-validation` 只检查成功父任务、配方、阶段清单和制品读取前提，不加载权重。
3. `POST /jobs/{id}/candidates/validate` 接收下表请求，限时 45 秒、单并发子进程联检父快照、新数据及可选评估文件；不创建任务、不训练、不执行 ONNX，不保证设备容量。
4. `POST /jobs/{id}/candidates` 使用相同请求生成独立订单，将同一数据引用绑定 POD.snapshots/GNN.conditions；返回 202 后轮询 jobs 或订阅事件。预检通过不是授权令牌，运行时重新校验。
5. 成功后读取 summary/card/model；失败仅用原方案 retry；retrain 表示新单 fresh，会移除incremental及GNN候选专用batch_size/seed/checkpoint_interval_batches，重新拟合POD。

| 字段 | 类型/限制 | 默认/推荐起点 | 中文含义 |
|---|---|---|---|
| artifact | ArtifactRef；本地固定版本/SHA 的 annulus-field-pairs-v1 NPZ | 必填 | 新工况训练数据；conditions/fields 两数组 |
| epochs | int，1–256 | 2 | 新候选总轮数，不是给父任务追加轮数 |
| batch_size | int，1–1024 | 16 | 候选训练、验证和完整场评估批量；显存不足需减小 |
| gnn_checkpoint_interval_batches | 可选非负int，拒绝bool/字符串/小数 | 省略继承父候选间隔，普通父默认0；CPU微型验收可用1 | 0完整epoch；正值每N次完整Adam更新及尾批保存，设备选择须为CPU；不是batch_size |
| lr | float，(0,1] | 0.0001 | 新 Adam 初始学习率 |
| seed | int，0–2**32-1 | 42 | 候选训练随机性；不改变父 split_seed |
| device | 按父结构及具体模式允许的设备，可省略 | 沿父设备；batch恢复建议明确传cpu | 正间隔路径可显式cpu或省略沿用CPU父任务；auto及CUDA拒绝，不自动降级；预置epoch路径的CUDA资格另验 |
| reason | 非空字符串 | 必填 | 新候选建立原因 |
| assessment | 可选对象，retention_data/adaptation_data 两份固定 ArtifactRef | 建议提供独立旧/新场景 | 训练完成后父子全场配对评估，不参与选优 |
| idempotency_key | 可选字符串 | 后端每次业务请求生成 | 网络重放避免重复建单 |

设备字段省略不等于请求自动选卡：预检与提交均先采用父任务已记录的设备，再检查当前模式限制。正间隔只接受这个选择为CPU；不能传auto并期待无GPU时回落。前端建议明确传`device=cpu`，后端仍须尊重父设备及服务端校验。该说明校准既有行为，不改变训练或放宽设备准入。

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
- 已补内部父准备：通过当前Run的唯一成功GNN阶段清单受限读取原生快照，支持restored制品；校验后安装父GNN权重和冻结POD，不拟合POD、不继承优化器/RNG/进度。无约束及具有匹配显式physics_contract的受支持固定场PINN来源分别校验，不再是早期“只允许无约束”；完整数组相同或训练子集相同均不作为新训练数据。
- 已补内部新数据读取：版本/SHA 固定的 annulus-field-pairs-v1；变量和 topology 元数据匹配；两个 NPY 头及合计分配大小先检查，再读取有限 float32 数组；私有 Torch generator 生成真实切分并计算指纹。读前、读后及使用后校验文件摘要，无文件写入。
- 已补内部固定评估：父子完整 cond→field ONNX 在同一 holdout 上运行，按场变量聚合节点误差，另报固定父 POD 的场投影残差；不拟合、不选优、不发布。
- 已补内部候选训练：真实 minibatch/seed、新 Adam/CosineAnnealingLR，冻结 POD、validation 系数 MSE 选优、独立完整 epoch 状态、候选身份/数据/设备/预算/优化器/调度器/RNG 恢复校验。CPU/CUDA SAGE/GAT dropout 同设备连续/恢复一致性已有测试。
- 已接：冻结 POD 阶段、候选 GNN、完整场解码/评估、统一 API 预检/提交及 retry/retrain。父准备的指纹由受控数组读取计算，不信任外部 JSON 声明。
- 候选 NPZ 有预算地整体加载到 CPU，训练/验证及全场 holdout 按批送入设备；不同于通用流式数据管道，转换仍有额外开销，不承诺硬内存上限。
- 普通 GNN 每个 epoch 仍为全训练集一次更新，普通路径没有可生效的 batch_size；新增内部候选训练才执行分批更新。生产接线须区分候选 seed 与冻结的 split_seed，不能顺手改变普通训练语义。
- 普通GNN当前CPU路径也已接严格完整epoch合同及torch_rng_state保存/恢复；指定自身或直接来源的恢复点不可用时拒绝，语义检查失败不从零回退。普通训练仍是全训练集每epoch一次更新，不能套用候选batch参数。89批已补普通CPU专项；跨设备/库版本逐位一致性不承诺，上游尚未开始节点的受控首次执行规则见下文。

### 原生快照说明（已实现）

普通固定场代理训练生成 `gnn/gnn_field.pt` schema 1.0；阶段恢复导入后实际位置可能在当前 Run 的 restored 目录，维护者应以 `/jobs/{id}/stages` 的 GNN `artifacts.native_snapshot` 和完整性摘要为准。
文件保存 CPU 权重、固定 annulus-ring-major 拓扑、raw_conditions_pod_centered_fields 预处理策略、POD 配置/均值/正交基/能量信息、实际数据与切分摘要和 physics 来源。
它不保存 optimizer、训练历史、epoch 或 RNG；现有 `checkpoints/<node_id>-gnn.pt` 仍是分阶段生产制品，两者职责不同。

校验逐项比对拓扑常量、GAT 邻接索引及精确掩码（合法位置允许 -inf，其余权重要求有限），并检查 GNN/POD 两份均值和基底完全一致、POD 基底正交及报告一致性。
原子保存失败或取消不覆盖原文件；不自动迁移旧阶段，加入原生快照时图执行版本由 3.0 升为 4.0；
2026-09-22 加入实际物理规则证明后升为 5.0，旧完成阶段不再作为当前合同的有效缓存复用。若当前CPU执行要求恢复，而已有检查点执行指纹不兼容，则明确拒绝，不自动重新训练；需要从头训练时走用户明确选择的fresh流程，不改写旧记录。
实际float32数组指纹包含全数据、训练子集和三段切分；进入恢复前检查指纹。当前普通CPU路径和候选严格恢复路径均不得把无效指定来源自动替换为从零训练。早期非精确路径的`checkpoint_state_invalid`行为不能外推为CPU恢复合同，更不能由前后端据此修改旧Run或补造凭据。
summary/card.extra 暴露 dataset_fingerprint 与 native_snapshot_schema；这些是身份记录，不证明数据来源独立或物理精度。

三类产物须在外部界面分别展示，不可凭扩展名都称为“续训模型”：

| 产物 | 用途 | 外部调用边界 |
|---|---|---|
| 阶段清单中 `artifacts.native_snapshot` | 原生推理/候选继承权重，包含冻结POD；`resume_supported=false` | 通过阶段API定位，不假定固定磁盘路径；候选另核对父身份、实际新训练数据及冻结配方，创建新Adam/预算，不继承父训练进度 |
| `checkpoints/<node_id>-gnn.pt` 等阶段制品 | 节点输出及后续解码交付所需状态 | 阶段成功不自动证明可复用；当前Run、候选、上游POD、摘要及物理规则仍需一致 |
| `checkpoints/in_progress` 下服务维护的恢复文件与清单 | 完整epoch或已启用的完整batch恢复 | 由retry入口选择和核验；外部不上传替代文件、不补摘要、不修改completed_epoch，也不以原生快照替代 |

92批两平台实际复核：原生SAGE/GAT往返、合法GAT负无穷掩码、坏拓扑/POD/物理合同拒绝、原子写失败保护及新Adam继承通过。阶段交付失败保留已完成epoch，后续直接阶段恢复没有新增epoch事件；旧完成合同测试显式禁止模型Adam更新，拒绝后旧快照和检查点字节不变。阶段单测的“训练前来源目录为空可开始”只验证内部首次执行情形，不授权公开retry跳过服务端失败/停止证明。仅推理来源字段可读也不代表已具有PINN候选所需的physics_contract，缺失时不补造。外部后端保留错误与来源，前端提示恢复被拒绝，不自动切换fresh。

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

#### 前端评估展示与数据方验收

报告从任务`summary.candidate_assessment`或模型卡`evaluation.candidate_assessment`取得，不另造独立训练接口。以下按真实字段解释，保留每个变量的单位，不混合不同量纲：

| 字段 | 建议中文展示 | 必须保留的含义 |
|---|---|---|
| sample_count / node_count / metric_row_count | 留出工况数 / 每场节点数 / 指标统计行数 | 3个工况×4节点=12行，不是12个独立工况 |
| comparison.<变量>.rmse_increase | 候选RMSE增量 | 候选减父模型；正值是误差上升 |
| comparison.<变量>.rmse_gain | 候选RMSE改善量 | 父模型减候选；正值是误差下降，不是准确率百分比 |
| relative_rmse_increase | 相对RMSE增量 | 父RMSE为0时为null，展示“不可计算”，不能替成0或100% |
| observed_regression | 观察到误差上升 | 不等于统计显著或工程不合格；统计显著性未评估 |
| parent_pod_projection_metrics | 父POD表示残差 | 固定父均值/基底的投影诊断，不重拟合、不据此选模型 |
| physics_diagnostics | 固定场物理残差诊断 | 按留出工况等权聚合，尾批按实际样本数加权；下降不等于预测误差下降或PDE认证 |

最小合成验收的响应节选（非完整报告，数据/模型摘要等字段省略）：旧场景pressure真值与父预测均为0，候选预测恒为1，所以出现以下组合是合理的，不应被页面“修正”：

```json
{
  "status": "review_required",
  "production_approved": false,
  "auto_publish": false,
  "datasets": {
    "retention_data": {
      "sample_count": 3,
      "node_count": 4,
      "metric_row_count": 12,
      "comparison": {
        "pressure": {
          "parent_rmse": 0.0,
          "candidate_rmse": 1.0,
          "rmse_increase": 1.0,
          "rmse_gain": -1.0,
          "relative_rmse_increase": null,
          "observed_regression": true,
          "statistical_significance_assessed": false
        }
      }
    }
  }
```

后端保留retention/adaptation各自不可变版本和摘要；不要把两份报告的工况数相加来宣称独立样本量，也不要修改留出切分。数据方须提供实际来源、单位及拓扑顺序；修改训练/验证行不影响固定holdout指标，但整个数据指纹仍应改变。测试可用同一文件观察计算规则，生产来源独立性仍须业务审核，`source_independence_verified=false`不能被改成true。

候选NPZ的4行只是读取器最低门槛，取整后还须至少2/1/1行，POD实际阶数及生产适配另验；不要把4行当作任何配置均能训练的保证。读取支持可转为有限float32的实数，浮点溢出也拒绝；不能因文件SHA正确就跳过数组成员/形状/语义检查。预算分别检查压缩文件、展开成员和float32数组总量，不是进程内存上限。平台只交付只读本地物化副本，本路径不直接下载HTTP/S3文件。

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

### CPU完整batch恢复与前端展示

公开候选请求字段为`gnn_checkpoint_interval_batches`，服务规范化到GNN节点`parameters.checkpoint_interval_batches`。不要把内部字段名放到候选HTTP请求顶层。省略沿用父候选设置，普通父默认0；明确0关闭batch保存、保留完整epoch；正整数限定CPU，可明确传`device=cpu`或省略沿用CPU父任务，不接受auto。它控制保存频率，不改变训练batch_size或总epochs。

候选预检/提交请求的参数节选如下（不是完整请求；还须提供固定版本/摘要/元数据的artifact和reason，见本页API表及[API总规范](API接入总规范.md)）：

```json
{
  "device": "cpu",
  "epochs": 2,
  "batch_size": 4,
  "gnn_checkpoint_interval_batches": 1
}
```

| 状态 | 保存/恢复含义 | 不可推断的结论 |
|---|---|---|
| 第一次完整更新已提交，尚未验证 | completed_epoch可为0，completed_batches为已完成更新数；best状态尚未产生 | 不是坏状态，也不是完成第一个epoch |
| 中间完整更新 | 保存采样排列/游标、累计监督与物理损失、Adam/RNG及进度 | 不是任意算子中点恢复；未保存更新不承诺保留 |
| 尾批已提交 | 即使不足保存间隔也保存；恢复后完成尚未完成的验证/epoch结算 | 尾批提交不等于完成验证/选优 |
| 完整epoch/预算完成或早停 | 使用已验证历史与最佳权重；最终恢复不追加训练更新 | 不是交付成功、工程验收或发布批准 |

batch模式使用内部状态2.0（无物理约束）/2.1（有固定物理约束）；默认epoch模式分别为1.0/1.1。版本、间隔、候选身份、父摘要、实际数据/切分、设备、结构/POD/拓扑、Adam矩/步数、调度器及随机状态均须匹配。前后端不生成或转换这些内部状态；改间隔不是修复坏恢复点的方法。

87批内部CPU观察：SAGE/GAT及有/无固定物理规则在4个完整更新边界恢复，与连续训练历史/权重一致；损坏游标、累计损失、采样来源、Adam步数、父身份、缺字段或未启用batch等均拒绝且不安装部分状态、不更新权重。物理项与监督项使用同一次Dropout预测，validation仍只按系数MSE选优，holdout不参与训练和选优。

88批HTTP观察：真实父订单后，首batch持久化失败可在服务重开后恢复；与另一完整候选的权重/配对评估一致，父文件和来源检查点保持。连续两次原生快照交付失败分别保留当前Run完整epoch，最终retry返回模型且无新epoch事件；连续评估失败重试复用已完成阶段，成功候选可作为下一候选父任务。协作取消返回canceled、下载及retry均409；篡改恢复文件的retry可能先202，随后异步failed，禁止下载且不执行Adam更新。前端须等待终态，不能把202当成恢复成功。均是受控故障和选定入口，不宣称所有交付窗口、真实退出或任意多代恢复已验。

业务后端保留算法返回的候选/Run关联、幂等键和原数据绑定；不要用父任务ID代替候选身份，也不要在失败retry中改变配方/预算。前端将完整epoch和完整batch分开显示；不能把已完成batch作为小数epoch或发布进度。数据团队继续负责来源独立性、单位/节点顺序和基底适用性，数值恢复一致不证明工程物理正确。

### 普通CPU恢复与只读检查边界

89批两平台各63项专项通过：预置/固定物理Dropout恢复和受控SAGE/GAT零Dropout恢复的训练历史/权重与连续执行相同；两次原生交付失败后服务重开成功，来源检查点保留。取消、损坏/缺失、上游未开始证据与只读预检分别验收。选优测试注入验证分数检查1e-9阈值，最终恢复禁止模型Adam更新，仅允许无梯度标量参考优化器重算调度器；不是工程精度证明。90批追加自定义SAGE/GAT固定物理dropout=.2及预置/派生POD组合一致性；自动阶数原生/ONNX、真实父/候选/fresh与batch重开分别留证，生命周期/坏证据包装测试为默认SAGE，不外推所有组合维度。

普通GNN保持全训练集每epoch一次更新，不支持候选专用batch_size、seed或batch保存参数；普通固定物理训练保留第二次前向，不能套用候选的单次预测损失规则。CPU完整epoch保存模型/最佳权重、Adam、调度器、历史和Torch随机状态；验证改善必须超过1e-9才更新最佳点。恢复仍按原配方、数据和总预算，不给失败任务增加epochs。

后端先调用`GET /jobs/{job_id}/checkpoint-validation`辅助展示，再由用户意图决定是否提交重试。该GET不加载Torch、不训练、不改原文件，仅检查直接节点文件与原阶段身份；不能当作恢复授权或完整语义校验。

| 观察结果 | 含义与前端提示 | 后端不得做的事 |
|---|---|---|
| files_verified | 文件检查通过；checkpoint_eligibility仍为not_fully_evaluated | 不显示“保证可恢复”，不跳过运行时校验 |
| pending_checks含checkpoint_payload、actual_recovery | 模型/Adam/RNG、当前数据和实际恢复仍待 | 不把这些检查标为已完成 |
| not_checked且reason为stage_identity_unavailable | 缺少唯一原阶段身份，例如上游POD失败而GNN尚未启动 | 不据此补造检查点、删除来源或判定数据损坏 |
| rejected或not_found | 文件被拒绝或直接检查点未找到；完整阶段复用等不在本GET范围 | 缺少检查点不构成从零许可 |
| retry返回202 | 202只表示受理，须查询新job_id的最终状态 | 不把202当成功，不以改参数/删来源的方式反复重试 |

失败后按原方案创建新Run：`POST /jobs/{job_id}/retry`，完整请求示例：

```json
{
  "idempotency_key": "gnn-ordinary-retry-attempt-01",
  "reason": "交付故障排除后按原方案恢复"
}
```

一次逻辑请求的网络重放使用同一幂等键；新的失败Run再次恢复需引用新job_id并使用新的逻辑请求键。完整epoch无效、缺失或来源无法核实时，CPU运行明确failed，不静默从零；下载仍409。完整训练已结束但交付失败时，新Run先保留已验证进度，再继续交付，不追加模型更新。普通协作取消在gnn_epoch_start等安全点观察，canceled任务下载/retry均409；事件只帮助解释，不是恢复凭据。

唯一需要分清的“第0轮”：服务端能从原阶段记录、固定图依赖和空进度目录证明上游失败导致GNN根本未开始时，可重新执行该未开始节点。已有GNN阶段、任何不明进度、错误图/节点/阶段身份、缺失或损坏的上游证明都不能由外部声明为“未开始”。这是未执行工作的首次运行，不是丢弃已训练状态。前后端不修改这些服务端记录。

如果用户确实要放弃旧训练结果并重新训练，另用`POST /jobs/{job_id}/retrain`创建独立生产任务，完整请求示例：

```json
{
  "idempotency_key": "gnn-fresh-order-01",
  "initialization_policy": "fresh"
}
```

fresh不是恢复修复选项，会重新建立POD和GNN；不得在retry失败后自动替用户调用。两平台各自CPU验收不跨Windows/Linux搬迁检查点，也不证明跨库版本、GPU或主进程硬杀后的资格。实际通过范围见本页顶部及演进计划。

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
TM-05.6 的选定PINN候选CPU/HTTP路径已在88批补验；完整版本、干净安装及目标环境交付仍待，不能把选定路径通过写成全部完成；实际运行证据以[交付基线](项目当前状态与交付基线.md)为准。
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
早期非精确普通路径有checkpoint_state_invalid后重新训练的历史处理；当前CPU严格路径已改为拒绝无效指定恢复源，见上方现状，不得沿用早期描述来绕过恢复资格；不补造历史证据。
内部受控读取已核对冻结四节点配方及显式物理证据，三阶段处理器已接训练、1.1 自身恢复、原生保存、分批解码/模型卡和可选配对诊断。
CPU/CUDA SAGE/GAT 内部阶段、连续交付重试、拒绝伪造阶段规则均已覆盖；完整父读取回归 80 项、阶段及父检查 49 项通过。
公共图准入、候选前提/联检、能力目录已统一开放这一固定四节点形状，内部临时 opt-in 已移除；其它 PINN 图仍拒绝。
父前提接口只检查文件/配方，pending_checks 明确列出 frozen_parent_physics_contract；必须继续候选联检，不能把 readable 当作物理兼容。

代码核对表明现有场约束仅支持单变量场：面积加权净偏差平方，以及环形邻接的图拉普拉斯平滑残差。
后者在现有字段中名为 momentum_conservation，不应向用户解释为已求解完整动量 PDE。
扩展不采用任意方程文本，也不复用黑匣 LSTM 的变量索引型物理约束。

以下为历史实现顺序，不是当前仍未开发的六项；当前实现与本候选验收状态分别以上文及演进计划为准。

1. 集中建立“固定场物理规则”模块：仅受支持的单变量环形偏差场、固定正权重、受支持且无重复的方程；拒绝未知方程静默跳过、不可生效权重策略及空/禁用伪 PINN。先单独验证规则，再按准入接通API。
2. 增加可核对的离散算子/损失约定版本。引入之前的快照只有physics来源，不能单凭该字段推断历史算子一致；缺少证据的父模型明确拒绝，不伪造或迁移。
3. 在冻结 POD 后的完整场上计算物理惩罚，与系数监督损失分开记录；训练总损失为监督项加固定权重物理项。候选每批只前向一次，再从系数重建场，避免 dropout 两次采样对应不同预测。
4. 保持 validation 系数 MSE 选优，holdout 不参与调参；自身恢复须核对物理规则、权重和历史损失字段，不能混用无 PINN 或其它约束恢复点。
5. 全场分批评估增加各物理残差；父子固定旧/新场景仍统一比较完整 ONNX，不把平滑改善自动当成精度提升或工程守恒验收。
6. 完成 CPU/CUDA SAGE/GAT、梯度确实受约束影响、POD 冻结、恢复一致性、失败/取消/重试、模型卡和真实 HTTP 回归后，再开放精确四节点配方及同源能力声明。

完成上述单一配方后，再按 TM-06 顺序研究同网格 POD/LSTM 的冻结基底与时间窗口合同；不复用 GNN 数据合同冒充时序场数据。
