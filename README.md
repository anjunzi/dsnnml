# DSNNML 模型生产算法服务

同网格 `PODReducer → LSTMBlackbox → PODDecoder` 已接候选 API：冻结父 POD、系数归一化和时序合同，
继承 LSTM 权重使用新 Adam 训练，支持候选自身完整 epoch 重试及固定数据配对评估。
见[同网格候选接入说明](design/同网格时序场候选接入说明.md)。不等于任意组合微调或外部 ONNX 训练。

当前源码：固定 POD→GNN→PODDecoder 已支持受控候选微调，可附一个冻结规则的场 PINN 节点；继承权重、冻结父 POD，
提供全场配对评估与候选自身 epoch 重试；不自动发布、不开放任意组合。API、参数和团队分工见
[GNN 候选接入规则](design/GNN候选模型开发分解.md)，验证进度见[交付基线](design/项目当前状态与交付基线.md)。

> 当前源码已移除旧 YAML/旧组合提交和 `overrides`。旧试验数据不提供迁移，详见[清理说明](design/旧兼容清理说明.md)。冻结的 0.1.16 安装包不包含本次改动。

0.1.16：HPO 在完整候选复用基础上支持候选内部 epoch/batch 续训，严格校验检查点并继承累计预算。
硬中断、旧记录或预算耗尽时拒绝恢复，不自动重置预算；仍不代表生产发布批准。
详见 [HPO 搜索恢复开发记录](design/HPO搜索恢复开发记录.md)。

0.1.13 增量：三类无状态 FMU 的成功节点可在重试来源链中校验后复用；不是任意订单全局缓存。
环境/内容不匹配则重算，新 Run 重新绑定交付身份。见 [FMU 重试阶段复用](design/FMU重试阶段复用说明.md)。

0.1.12 增量：CNN 候选 API 支持可选的父子模型配对评估，分别报告固定旧/新场景
测试集上的逐变量误差变化；不参与训练选优、不自动上线。请求字段、失败边界和团队分工见
[CNN 候选模型对比评估接入指南](design/CNN候选模型对比评估接入指南.md)。

0.1.11：四条演进主线受限首版完成本地验证收尾，最终全量 1936 通过、2 跳过。
Windows/Linux Python 3.8 独立安装、真实 FMU 加载与取消、CUDA 冒烟通过；修复未实例化动态库泄漏和重复加载旧资源路径。
范围及外部团队任务见 [四条主线接入说明](design/算法演进四条主线接入说明.md)，复现见
[安装包与 FMU 验证](design/算法演进安装包与FMU验证.md)。未部署生产，真实数据与目标仿真平台仍待验收。

0.1.10 增量：独立 CNN 可通过现有生产单 API 执行受控有限候选调参，包含试验数/时间/总轮数
预算、验证集选优及单模型交付；不支持跨 Run 搜索续跑。详见 [CNN 自动调参指南](design/CNN自动调参接入指南.md)。

0.1.9 增量：CNN 新增可选 `checkpoint_interval_batches`，支持完整 batch 中断恢复，
默认仍按 epoch 保存；不改变数据合同或新增 HTTP 端点。CPU/CUDA 与 Linux CPU 模拟验证及
外部接入说明见 [CNN 指南](design/CNN规则网格回归接入指南.md)。模拟结果不代表生产验收。

DSNNML 面向航空发动机高空模拟试验，是一个可独立部署、通过 HTTP/gRPC API 对外提供能力的
完整算法服务。它把数据、模型配方和验收标准转化为可交付、可追溯的模型产物。

> 产品统一口径：一张生产单生成一个模型版本。一个模型内部可以组合神经网络、PINN
> 物理约束、降维和重构组件；多个已发布模型之间的联合仿真由外部试验平台负责。

## 1. 给用户怎么讲

DSNNML 可以理解为一座“模型工厂”：

1. 在数据管理中登记试验数据、高维快照或 LTI 状态空间对象；
2. 选择场景模板，或由专业用户设计模型组件图；
3. 提交一张生产单，平台依次完成预检、训练/拟合、重构、评估和导出；
4. 在任务详情查看每个阶段，达标后发布为模型资产版本；
5. 当前通过 ONNX、离线模型包或 gRPC 服务交付；部分无状态模型支持真实 FMU 打包，目标宿主仍需 Python/ONNX Runtime。

用户购买和使用的是一个完整模型，而不是若干需要自行拼装的算法零件。

## 2. 产品边界

### 算法服务负责

- 模型配方、组件图、数据端口和生产就绪检查；
- 单组件或多组件模型的训练、拟合、评估和导出；
- 算法生产单、运行状态、阶段、事件、取消、重试和恢复；
- 模型卡、ONNX/bundle 交付物和 gRPC 推理；
- 通过同步 HTTP 提供界面守恒校正、抽气残差重分配和多速率时间对齐；不承担联合仿真调度；
- 稳定 API、文件 Schema、错误码和前后端接入说明。

### 算法服务不负责

- 业务数据、用户、权限、资产版本和发布审批的持久化；
- 平台页面、业务流程编排、部署控制台和用户交互；
- 多个已发布模型在虚拟试验中的连线、调度和联合仿真；
- 替用户决定验收阈值或自动发布不合格模型；
- 把“算法库中存在”宣传成“已经接通生产”。

## 3. 当前架构

```text
外部前端
  │ 调用外部平台业务 API
  ▼
外部平台后端
  ├─ 数据对象、配方、生产单、任务、资产和权限持久化
  ├─ 预检、发布、部署和审计编排
  └─ 调用并适配 DSNNML HTTP / gRPC / 文件契约
          │
          ▼
DSNNML 独立算法服务（本仓库）
  ├─ domain/       ModelGraph、ExecutionPlan、生产形状
  ├─ service/      FastAPI 训练控制面
  ├─ training/     数据、训练、PINN 约束、日志、报告
  ├─ models/       神经网络、PINN、降维/降阶、重构
  ├─ export/ fmu/  ONNX、签名、FMU 兼容和实时性检查
  └─ inference/    gRPC 在线推理
          │
          ▼
模型资产：ONNX / bundle / card.json / events.jsonl（部分无状态模型可选 FMI 2.0 `.fmu`）
```

当前仓库已经构成完整的独立算法服务，并不承担平台业务后端职责。`service/` 使用内部 SQLite
持久化算法生产单与运行状态，并保留 JSON 恢复副本；该数据库属于算法服务内部实现，外部后端
不得直接读写，而应保存自己的业务对象以及 `order_id/job_id` 映射。平台数据库、对象存储、
用户权限、资产发布和部署编排由外部后端负责，不作为本项目缺口。排队原子取消、运行中协作式取消、
可选隔离进程强制终止/硬超时、失败任务原样重试、POD/DMD/Krylov/BT/GNN 来源阶段恢复及
LSTM/GNN/FieldSurrogate/Transformer epoch 续训已经实现。当前服务部署模式以单实例任务存储为基线；
如外部平台需要多个算法服务实例，应由部署架构先完成任务路由和实例归属设计。

### 当前能力结论

| 范围 | 当前结论 | 后续演进或外部责任 |
|---|---|---|
| 算法生产 | LSTM/PINN、POD→GNN→Decoder、固定 POD+LSTM+RBF、POD/DMD、Krylov/BT、独立 RBF、Transformer 异常检测和 CNN 网格回归已形成生产链路 | 固定 JointTemporalField 和 SAC 模拟训练已接通；任意 DAG 联合训练、CNN 特征组合和真实数据验收仍待演进 |
| 服务控制面 | 图校验、生产单、内部持久化、状态/SSE、取消、重试、检查点、交付门禁已实现 | 多实例部署路由和更细粒度恢复属于算法服务演进 |
| 交付与推理 | ONNX、降维/ROM bundle、模型卡/事件/阶段 Schema、gRPC 推理已实现 | 部分无状态模型可选真实 FMU；目标平台验收仍待完成；资产发布、密钥托管和部署属于外部平台 |
| 平台集成 | 已提供 API、错误码、文件契约、原型和对接说明 | 业务数据库、对象存储、鉴权、资产、发布、正式前端由外部团队实现 |

当前 13 个预置组件中，12 个为 `production`，SACAgent 为 `library`。CNNFieldEncoder 的生产能力
限定为规则网格到监督目标向量的独立回归，不等于 CNN 特征组合或稠密场重建已接通。
组件级边界见 [组件与生产能力台账](组件开发台账.md)，负责人和验收条件见
[V4 实施 WBS](design/DSNNML_V4实施WBS.md)。不能把“算法库中已有类”直接解释为“产品已经
可生产”。

测试、容器、发布候选和目标机待验收口径统一见
[当前状态与交付基线](design/项目当前状态与交付基线.md)。此前缺陷检查和修复背景见
[历史检查报告](design/项目整体检查报告_20260909.md)，当前能力以交付基线为准。

### 技术基线

- 生产环境使用经验证并以镜像 digest 固定的 CPython 3.8；Windows 回归基线为 3.8.10，当前 Linux 容器基线为 3.8.20；
- 训练设备默认 `cpu`；服务接受 `gpu`、`cuda`、`cuda:N`，入队前检查 PyTorch CUDA 运行时和显卡索引，并把别名归一化为 `cuda:N`；
- LSTM/PINN、固定 FieldSurrogate、显式 GNN/PINN/Decoder、Transformer 异常检测和 CNN 网格回归训练可使用 CUDA；POD/DMD/Krylov/BT 独立降维和独立 RBF 拟合使用 CPU 路径；
- Transformer 使用完整窗口的双向注意力，交付离线检测 ONNX；最终测试指标由 CPU ONNX Runtime 计算，不承诺因果实时预测或 FMU；
- LSTM 保持单向因果结构，归一化统计量随模型保存，推理状态显式输入输出；
- GNN 生产路径使用固定拓扑和原生 ONNX 算子，不依赖自定义算子；
- 合成数据和本机延迟只验证链路，真实精度和目标硬件性能必须重新验收；
- CNN、JointTemporalField、SAC 可显式请求真实无状态 FMI 2.0 FMU；其它路径的生命周期模拟检查仍不等于打包。

### 最小全链路测试数据

仓库提供八组最小合成数据、数据清单和可直接提交的生产单（共 11 条生产路径）：

- `sample_data/minimal_field_chain/`：12 行 NPZ，验证
  `PODReducer → GNNTopologyModel + PINN → PODDecoder → 模型卡 → ONNX`；
- `sample_data/minimal_lstm_blackbox/`：27 行 Parquet，验证
  `LSTMBlackbox → 训练/评估 → 模型卡 → ONNX`；
- `sample_data/minimal_field_surrogate/`：14 行 NPZ，验证固定组合
  `FieldSurrogate(POD+LSTM+RBF) → 模型卡 → ONNX`；
- `sample_data/minimal_reduction_rom/`：共享一份 12×4 Parquet 快照和一份 8 阶 SISO LTI NPZ，
  以四张生产单验证 POD、DMD、Krylov、平衡截断及 bundle 交付。
- `sample_data/minimal_rbf_reconstruction/`：9 个源点、25 个目标点的 NPZ，验证独立
  `RBFLifter → 验证 → 模型卡 → ONNX`。
- `sample_data/minimal_transformer_anomaly/`：正常训练 16 窗、正常校准 8 窗、带标签测试 8 窗，
  每窗 8 步×3 传感器，验证 `TransformerAnomalyDetector → 校准 → 测试 → ONNX 检测`。
- `sample_data/minimal_cnn_field/`：训练 24、验证 8、测试 8 个样本，每个输入为 2×8×8 网格，
  输出为 2 个合成目标，验证 `CNNFieldEncoder → 验证选优 → 独立测试 → ONNX 回归`。

使用生产 Python 3.8 环境执行对应的 `scripts/verify_minimal_*_dataset.py`，可验证 API handler
和独立节点进程。异常检测和 CNN 脚本另支持 `--transport http`，自动启动回环地址的独立 HTTP 服务，
通过真实 TCP 验证并关闭本次服务。详细用法及限制见各数据目录的 `README.md`。这些数据只证明链路可运行，
不代表真实数据精度达标。`minimal_reduction_rom` 的验证脚本名称为复数
`verify_minimal_reduction_rom_datasets.py`。

## 4. 一单一模型与内部组合

0.1.8 源码新增 `sample_data/minimal_same_grid_temporal/`：40 行同网格时间场，验证
`PODReducer → LSTMBlackbox → PODDecoder` 三阶段及 ONNX；外部合同为 `same-grid-temporal-v1`。
运行 `scripts/verify_minimal_same_grid_temporal_dataset.py` 可执行双 Run 真实 HTTP 冒烟。
训练中恢复仍待补，当前仅复用已完成阶段；原七组样例保留。

`ModelGraph` 是模型配方快照。它由节点、边、输出节点和训练模式组成：

- 网络节点：LSTM、GNN 等可训练模型；
- 约束节点：PINN/守恒约束，只在训练期作用于目标网络；
- 降维节点：POD、DMD、Krylov、平衡截断；
- 重构节点：POD Decoder、RBF；
- 最终输出节点：定义模型对外接口。

当前生产 Runner 已接通：

| 生产形状 | 组件图 | 状态 |
|---|---|---|
| 时序黑匣 | `LSTMBlackbox` | 可生产 |
| PINN 黑匣 | `LSTMBlackbox + PINNConstraint` | 可生产 |
| 畸变场代理 | `PODReducer → GNNTopologyModel → PODDecoder`，可附加 PINN | 可生产 |
| 时序场代理 | 复合组件 `FieldSurrogate`（内部 POD+LSTM+RBF） | 可生产；NPZ 时序场输入，交付 ONNX |
| 同网格时序场 | `PODReducer → LSTMBlackbox → PODDecoder` | 0.1.8 源码接通；观测历史到下一时刻物理场，ONNX；仅已完成阶段复用 |
| 独立降维分析 | 单节点 `PODReducer` 或 `DMDReducer` | 可生产；交付 bundle，不交付 ONNX/FMU |
| 状态空间降阶 | 单节点 `KrylovReducer` 或 `BalancedTruncationReducer` | 可生产；稳定 LTI `.npz` 输入，交付 ROM bundle |
| 空间升维 | 单节点 `RBFLifter` | 可生产；NPZ 坐标/拟合/验证输入，交付无状态 ONNX |
| 离线窗口异常检测 | 单节点 `TransformerAnomalyDetector` | 可生产；正常训练/正常校准/带标签测试 NPZ，交付整窗检测 ONNX |
| 规则网格监督回归 | 单节点 `CNNFieldEncoder` | 可生产；三集合网格/目标 NPZ，交付目标向量 ONNX；支持兼容完整 epoch 续训 |

以上十一个生产 Runner 组件通过 `NodeRunnerRegistry` 按执行计划定位节点和阶段（PINN 为附加约束）。GNN 场代理已拆为
`PODReducer`、`GNNTopologyModel`、`PODDecoder` 三个显式执行步骤；节点异常会携带
`stage_id/node_id/component`。生产单支持 `node_id.port → ArtifactRef` 命名绑定，本地
Parquet 可直接驱动黑匣训练或纯 POD/DMD 快照拟合；显式 GNN 场代理由同一个本地 NPZ 中
逐行对齐的 `conditions/fields` 驱动，并分别绑定到 `pod.snapshots` 和
`network.conditions`；仅接受含 `artifact_id` 的对象，不接受字符串引用或 `id` 别名。独立降维单要求
`reducer.snapshots` 输入端口，按时间留出集计算 R²、RMSE、MAPE、最大误差和相对 L2，并生成
含 `manifest.json/reducer.pt/report.json` 的 ZIP bundle。独立 RBF 使用
`lifter.interpolation_data` NPZ 输入端口，严格区分形状参数拟合样本与独立验证样本，报告
插值矩阵条件数、LOOCV 和验证指标，并交付 `(batch,S)→(batch,G)` ONNX 算子。显式 GNN 的
POD/GNN 节点现在把
具名输出端口发布为带 SHA-256 的 `output_artifacts`，下游节点按图边解析为输入
`ArtifactRef`，执行指纹和阶段清单均记录该引用；跨 Run 导入会重写物化路径而保持内容身份。
显式图中的 GNN 会从 POD 检查点重建 reducer、拟合报告和系数，Decoder 会从自包含的 GNN
v2 检查点重建 GNN 与 POD，不再继承上游阶段的活动模型对象。远程对象存储物化仍由平台后端
负责。节点身份、阶段、端口、参数、输入引用和指纹现可封装为版本化
`NodeExecutionEnvelope`；注册表可以脱离完整 `GraphExecutionProfile` 执行该信封，阶段清单会
保存同一快照。信封也能从任意合法 `ModelGraph + ExecutionPlan + node_id` 构造，但这不等于该图
已经通过生产就绪校验。所有生产节点现先构造 `NodeExecutionRequest`，其中
`NodeRuntimeResources` 描述 Run、已物化工作目录和设备；独立 POD/DMD/Krylov/BT/RBF、固定
`FieldSurrogate`，以及显式场代理的 POD/GNN/Decoder 节点已移除本地 `payload`，默认由
`NodeProcessExecutor` 在 Windows
`spawn` 子进程中消费同一 JSON 请求，并复用父进程的阶段缓存与协作取消。节点强制取消和硬
超时会回收节点进程树：Windows 使用 Job Object，POSIX 使用独立进程组，失败时降级并在阶段
清单的 `process_termination` 留下实际后端、整树回收结果和错误。FieldSurrogate 的
运行覆写、模型相对路径和直接来源 Run 仅通过受控运行时元数据传递；工作目录路径和恢复来源
目录均执行边界校验。显式 POD→GNN→Decoder 链的 POD 节点从 NPZ ArtifactRef 在工作进程中
确定性重建训练切分并生成自包含检查点；GNN 节点从 POD 制品、条件 NPZ 与运行时训练元数据
重建模型、约束和 epoch 恢复状态；Decoder 从 GNN v2 制品和再次校验的源 NPZ ArtifactRef
完成留出评估、模型卡、ONNX 与 FMU 自检。参数完整的图原生 LSTM/PINN 也从 JSON 训练快照
与 Parquet ArtifactRef 在工作进程重建。所有正式生产形状只接受完整模型图、ArtifactRef 和节点参数，
不再提供 YAML 回退或旧双模型打包路径。

Krylov/BT 独立 ROM 单要求 `reducer.lti_system` 绑定含 `A/B/C/D` 的 `.npz`；当前 H2 生产
口径要求连续时间稳定且 `D=0`，Krylov 基线仅承诺单输入，交付包增加
`rom_matrices.npz`。POD+LSTM+RBF 已通过固定复合组件 `FieldSurrogate` 接入生产：
`surrogate.training_data` 绑定含 `conditions/coarse_fields/dense_fields/coarse_coords/dense_coords`
的本地 NPZ，先按时间切分再生成窗口，交付有状态 ONNX step 模型。Transformer 通过独立
`transformer-anomaly-v1` 配方接入生产，数据契约为 `window-anomaly-v1`；传感器归一化仅拟合
训练集，阈值仅拟合正常校准集，带标签测试集只评估。SAC 仍为算法库能力。
异常分数是标准化空间的重构 MSE，不是异常概率；分位数参数不承诺真实误报率。
0.1.3 为异常检测补齐完整 epoch 续训、跨 Run 检查点索引、NPZ 内存映射和分批归一化；
数据方无需改变文件契约，部署方需为预检与训练预留临时磁盘。旧合同的 float32 数值溢出
在预检阶段拒绝，LTI 仍保持 float64。FieldSurrogate 增加 batch 取消和分批验证。
完整接口、数据和前后端分工见 [Transformer 异常检测接入指南](design/Transformer异常检测接入指南.md)。
0.1.4 新增 `grid-supervised-v1` 六数组监督网格合同和 CNN 生产链路：训练集拟合输入/输出归一化，
验证集选最优 epoch，测试集仅评估；交付接收物理值 `(B,C*H*W)`、输出物理值 `(B,K)` 的 ONNX。
读取器限制六个未压缩 NPY 成员合计 256 MiB。0.1.6 将预检/训练切换到分块解压、内存映射和
分块归一化统计；临时磁盘需同时容纳原始 NPY 与必要的 float32 转换副本，不承诺 RSS/显存上限。
CNN 执行契约升为 3.0，隔离旧阶段缓存和断点，升级后旧 CNN 任务可能重训。0.1.5 补齐的完整 epoch
续训，保存当前/最优权重、Adam、归一化与随机状态，并保留断点直到 Run 成功持久化。
同数据/参数/设备才恢复；最终推理快照自身不能故障续训，但可通过候选 API 继承权重启动新训练。
不承诺特征组合、PINN 或稠密场重建；FMU 为可选无状态交付，宿主依赖与验证见四条主线指南。
0.1.7 将 CNN 最终 ONNX 指标改为分批累计，不再汇总完整预测/目标矩阵；每个输出只保留累计量。
指标字段和定义不变，训练契约仍为 0.1.6 的版本。完整训练容量探针见
`scripts/probe_cnn_training_capacity.py`，本机观测不代替目标机或并发验收。
规模/并发提交矩阵使用 `scripts/probe_cnn_capacity_matrix.py`，逐组保留各 Worker 的指标与失败证据；
不会自动修改生产配额，各 Worker 峰值不能相加当作整机同时峰值。
实际 HTTP 调度验证使用 `scripts/verify_cnn_api_scheduling.py --max-workers 1` 或 `2`，
只配置其自有测试实例；生产仍默认单槽位。Run 区间重叠不是 GPU 内核并行或容量验收。
异常排查可加 `--diagnostic-dir` 指定不存在的新目录，保留 Run 文件及报告；默认仍自动清理。
排障可再加 `--sample-resources`：Windows 记录自有隔离组的提交内存峰值/累计 CPU；
Linux 记录已观察到的子进程 RSS 采样/最后观察到的 CPU 时间。两者口径不同，均非整机或显存统计。
整卡显存可另行运行 `python scripts/probe_gpu_memory.py --samples 60 --interval 0.5`，
只读查询 NVIDIA 驱动并输出 JSON，包含其它应用占用，不能归因到本服务或当作严格峰值。
详见 [CNN 接入指南](design/CNN规则网格回归接入指南.md)。
后续优先级、容量实测口径及外部依赖见 [算法服务演进计划](design/算法服务演进计划.md)。
四类训练入口、微调扩展顺序及前后端分工见 [训练模式与模型微调开发计划](design/训练模式与模型微调开发计划.md)。
独立 CNN、无 PINN LSTM 和 Transformer 已接受控候选入口；父快照、新数据、固定评估与恢复边界见
[LSTM 候选接入说明](design/LSTM候选模型接入说明.md)及[Transformer 候选规则](design/Transformer候选模型开发分解.md)。固定 POD/GNN（可附冻结场 PINN）及同网格 POD/LSTM 候选已接通；其它组合须逐项开放，不能由组件能力推断。
黑匣 LSTM 已保存版本化原生快照和实际窗口数据指纹，并用于恢复前的数据一致性检查；
原生文件与训练进度分开，边界见 [LSTM 原生快照说明](design/LSTM原生训练快照说明.md)。
统一 HTTP 容量矩阵、显存生命周期采样与显式阈值比较见 [容量验证操作指南](design/CNN容量验证操作指南.md)；
业务选择与外部输入集中记录在 [未完成开发与待确认清单](design/未完成开发与待确认清单.md)。
集中确认后的开发顺序与首条新组合范围见 [执行方案](design/集中确认后的开发执行方案.md)；
同网格 POD→LSTM→PODDecoder 已接入生产单 API、三个独立节点、数据预检和 ONNX 交付；
[接入说明](design/同网格时序场开发与验证说明.md)给出模拟验证入口、恢复边界及精度限制。
epoch/batch 恢复、joint 等未完成能力不因新配方接通而标记完成。
前端必须以能力目录中的 `status` 和图校验结果为准。

## 5. 用户主流程

```text
登记数据对象
  → 选择模板/配方
  → 绑定命名数据端口
  → 查看模型图与执行阶段
  → 确认验收标准
  → 提交生产单
  → 自动预检
  → 分阶段执行
  → 端到端评估
  → 用户确认发布
  → 资产版本
  → 导出或部署
```

失败必须定位到 `stage_id + node_id + component`。调参重训应从任务详情发起，完整复制上次
生产快照，只修改允许调整的参数，并记录来源运行。

## 6. 前端、后端与算法分工

| 角色 | 主要职责 | 不应承担 |
|---|---|---|
| 前端 | 五个主流程页面、配方图编辑器、阶段详情、资产与部署界面 | 直接读取算法目录、直接调用算法 Python |
| 平台后端 | 业务 API、数据库、对象存储、鉴权、任务编排、发布与部署、算法接口适配 | 重写训练算法、硬编码组件目录 |
| DSNNML 算法服务 | API、图校验、执行计划、训练/拟合、状态、评估、模型卡、交付和推理 | 用户/角色管理、业务资产库、平台页面、运行时联合仿真 |
| 外部试验平台 | 多模型连接、仿真时序和联合调度 | 修改模型内部训练配方 |

详细工作包和验收条件见：

- [V4 实施 WBS](design/DSNNML_V4实施WBS.md)
- [前后端任务分解表](design/神经网络_WBS分解.xlsx)
- [外部后端对接实施指南](design/外部后端对接实施指南.md)
- [外部前端对接实施指南](design/外部前端对接实施指南.md)
- [V4 统一模型生产设计](design/DSNNML_V4统一模型生产设计.md)
- [V4 错误码与验收标准规范](design/DSNNML_V4错误码与验收标准规范.md)
- [数据集与数据库对接规范](design/数据集与数据库对接规范.md)

## 7. 接口入口

### HTTP 训练控制面

新开发优先使用：

- `GET /capabilities/components`：获取真实组件能力；
- `GET /capabilities/dataset-contracts`：获取九类数据集格式、成员、形状和端口规则；
- `GET /capabilities/devices`：获取当前服务实例实际可用的 CPU/CUDA 设备、显存和支持的生产形状；
- `GET /capabilities/acceptance-metrics`：获取验收指标、比较方向、单位策略和支持的作用域；
- `POST /coupling/conservation`、`/coupling/redistribute`、`/coupling/time-align`：同步 CPU 耦合基础运算，不创建 Job、不需要轮询；
- `POST /model-graphs/validate`：结构校验与生产就绪检查；
- `POST /datasets/validate`：对已物化本地单文件执行只读预检，返回带校验器版本、时间和实际 SHA-256 的可审计报告；
- `POST /production-orders`：提交统一生产单；
- `GET /production-orders`：列出生产单及其关联运行；
- `GET /production-orders/{order_id}`：查询不可变订单快照；
- `POST /jobs/{job_id}/cancel`：取消排队运行，或请求运行中任务在安全点停止；
- `POST /jobs/{job_id}/retry`：按原执行快照重试失败运行，并保留来源血缘；
- `GET /jobs/{job_id}`、`/events`、`/logs`、`/card`：跟踪运行和读取模型卡；
- `GET /jobs/{job_id}/model`：下载黑匣、场代理、RBF、离线异常检测或 CNN 回归 ONNX；
- `GET /jobs/{job_id}/bundle`：下载 POD/DMD 降维包或 Krylov/BT ROM 包。

全部核心 HTTP 请求/响应模型已为公开字段提供 OpenAPI `description`，覆盖字段用途、状态取值、
可空条件、审计语义和禁止展示的内部兼容信息。后端联调应直接查看服务运行时的
`GET /openapi.json` 或 Swagger，而不是维护另一份手写字段表；字段类型与必填性仍以 Schema 为准。

新生产单应使用 v2 `acceptance_criteria` 数组，显式提交 `criterion_id/metric/operator/threshold/`
`scope/unit/required`。至少一个 `required=true` 的 `end_to_end` 指标作为发布门禁；可选指标失败只
形成告警。物理量指标必须使用 `output.<variable>` 作用域，单位与输入 ArtifactRef 的
`metadata.variable_units` 一致。仅接受 v2 规则数组；旧指标到阈值对象已删除。省略或 `[]` 表示未申请验收且不可发布。
异常检测使用 `roc_auc/f1/precision/recall`（`gte`）和 `false_positive_rate`（`lte`），均为
`scope=end_to_end, unit=1`。这些是独立测试窗口指标，不用回归 R² 代替。

耦合 API 返回 `direct/corrected/scaled/recompute` 动作。HTTP 200 不等于物理结果可用：
`recompute` 必须阻止自动推进下游，重算/回滚由外部试验平台决定。接口使用明确的面积、流量和比焓
单位，检查最终实际残差。接入步骤与团队分工见 [耦合运算 API 对接指南](design/耦合运算API对接指南.md)，
四个可执行样例见 [耦合 API 样例](sample_data/coupling_api/README.md)。

组件能力目录当前为 `schema_version=2.0`，已删除旧 `parameters` 类型映射。参数定义只读取
`parameter_schema`；保留 `default_parameters` 和按用法区分的 `node_contracts`。组件是可复用类型，
配方中的节点是该类型的一次实例；同一组件可能在不同配方中采用不同端口。例如
`PODReducer` 的独立降维契约是 `snapshots → bundle`，在 `field-surrogate-staged-v1` 中则是
`snapshots → coefficients`。调用方必须按配方的 `graph_id`/选定的 `contract_id` 取端口，不能把
`export_formats` 当作 `output_ports`，也不能把对象和数组二次序列化为 JSON 字符串。

图校验响应中的 `delivery_capability` 明确区分：

- `downloadable_formats`：当前 Runner 确实会生成并允许下载的格式；
- `deployable_formats`：可被对应推理运行时加载的格式；因果性和实时适用范围另看 `delivery_type/notes`；
- `readiness_checks`：兼容性/时延自检，不代表生成了对应文件；
- `planned_formats`：规划能力，前端必须禁用下载和发布操作。

生产单可选填 `requested_delivery_format=onnx|bundle|fmu`。算法端会在提交前拒绝当前图不支持
的格式，以及 `requested_delivery_format=onnx` 与 `export_onnx=false` 之类的冲突。运行结束后
`summary.model_contract.delivery_capability` 记录 `available_formats` 和
`primary_artifact_ready`；发布后端必须同时检查成功状态和实际产物，不能只看组件目录。当前
CNN、JointTemporalField、SAC 在可选依赖可用时支持真实 FMU 打包；其它 ONNX 路径的
FMI 生命周期模拟/时延自检不产生 `.fmu`，两者不可混淆。
`offline_anomaly_detector` 可加载 ONNX 执行整窗批量检测，不能因此进入实时/FMU流程；未新增
HTTP 预测端点，外部后端可复用现有推理 SDK/gRPC，按时间优先、传感器次序展平输入。
`grid_regression_model` 使用同一无状态推理入口，按 NCHW 的 C-order 展平网格（W 最快）；
归一化已内嵌，不得由后端重复执行，也不能误用 NHWC 的展平顺序。

训练仅通过 `POST /production-orders` 提交完整配方。`config_path`、`shared_defaults_path`、
`overrides` 已删除，携带这些字段（即使为空）会返回 422；`POST /jobs` 不再提供提交操作。
训练参数放在节点 `parameters`，交付优化与检查使用 `delivery_options`。

生产单提交支持 `idempotency_key`：相同键和相同请求返回原订单与任务，不重复执行；同一键
携带不同请求返回 HTTP 409。显式 `order_id` 不可覆盖已有记录；`job_id` 由服务生成。

任务重试永不覆盖原运行，只接受 `failed` 状态并创建新的 `job_id`。新运行保存
`source_job_id/root_job_id/attempt/retry_reason`；同一来源和同一重试幂等键在服务重启后仍返回
同一个 Run。成功运行的参数调整属于“调参重训”，不复用该故障重试接口。

`pending` Run 在 `Future.cancel()` 成功后直接进入 `canceled`；`running` Run 先进入
`canceling`，再由 Runner 在阶段、epoch 或 batch 安全点确认停止后进入 `canceled`。
`run_canceled` 事件和 `cancel_safe_point` 提供停止证据。POD/SVD、ONNX 导出等不可拆分的
单次调用只能在调用返回后响应取消；终态任务返回 `JOB_NOT_CANCELABLE`。取消收尾会把
`card.json`、ONNX 和组合轨最终交付物移入 `_incomplete/final-artifacts/`，保留 checkpoints、
事件和阶段清单；隔离清单写入失败时任务仍进入终态，并在 `artifact_quarantine` 中以
`complete=false/manifest_error` 留痕；`/card`、`/model` 与 `/bundle` 只允许 succeeded Run。
生产部署可用 `--execution-mode process` 隔离 Runner；取消超过
`--cancel-grace-seconds` 后终止 Runner 进程树，`--run-timeout-seconds` 控制整体硬超时。
Windows 使用 Job Object，POSIX 使用独立进程组；任务详情的 `process_termination` 记录实际
终止后端、请求范围、是否完成整树回收和回退错误。线程模式保持默认兼容行为，不承诺强杀。
LSTM、GNN 与 FieldSurrogate 在每个完整 epoch 后原子保存运行中断点；失败 Run 重试时仅在来源目录、组件/
节点身份、执行指纹、大小和 SHA-256 全部通过后恢复模型、优化器、调度器、历史与早停状态。
FieldSurrogate 还恢复 DataLoader 与 Torch 随机状态，以保证续训轨迹等价；恢复粒度为 epoch，
任何数据、配方、上游产物或超参变化都会从头训练。

完整说明：[训练控制面对接文档](dsnnml/service/README.md)。

### gRPC 推理

- 有状态模型：`CreateSession → Step × N → CloseSession`；
- 无状态模型：`Predict`；
- 运维探针：`ListModels`；
- 会话延迟：`GetStats`。

完整说明：[gRPC 推理对接文档](dsnnml/inference/README.md)。

### 文件契约

| 文件 | 用途 |
|---|---|
| 配方 YAML/JSON | `ModelGraph` 与参数快照 |
| Parquet/快照/LTI | 输入对象 |
| `events.jsonl` | 运行与阶段事件 |
| `card.json` | 模型信息、端到端指标、阶段结果和交付能力 |
| `stages/*.json` | 节点状态、输入、指标、产物完整性和缓存诊断 |
| ONNX/bundle/FMU | 按图能力和实际运行产物下载；FMU 仅支持部分无状态模型，需宿主运行依赖 |
| `.sig` | 模型签名 |

公开文件的最小字段、事件分支和兼容规则见
[文件契约目录](contracts/README.md)。算法层负责稳定地产生符合 Schema 的文件；平台后端负责
持久化、迁移和向业务 API 适配；前端只通过平台后端读取，不直接依赖任务目录。

## 8. 本地启动与生产入口

生产运行时基线是 **Ubuntu 容器内、以镜像 digest 固定的 CPython 3.8**；当前已验证容器为 3.8.20，部署方式见
[Ubuntu 物理机 + Docker 手册](deployment/docker/README.md)。Windows 10 + Docker Desktop 的
独立功能测试部署见 [Windows 10 部署测试说明](deployment/windows/README.md)；该环境复用 Linux
CPU 容器，只用于联调和回归，不替代 Ubuntu 生产验收。当前 Windows 基线机的
`C:\Users\anjun\Desktop\python_3.8\python.exe` 和由它创建的 `.venv38` 只用于本地开发、回归和
兼容性验证，不是生产部署路径。Python 3.8 环境必须使用已验证的 `requirements-py38.txt`，不能
直接解析无上限的开发依赖。Windows 本地启动方式如下：

```powershell
& "C:\Users\anjun\Desktop\python_3.8\python.exe" -m venv .venv38
.\.venv38\Scripts\activate
python -m pip install -U "pip==25.0.1"
python -m pip install -r requirements-py38.txt
python -m pip install -e . --no-deps

python scripts/serve.py
```

Windows 解释器目录属于本地环境配置，不写入业务代码。`requirements-py38.txt` 是 Windows
开发与全量测试基线；`deployment/docker/requirements-service-py38.lock` 是 Linux API/CPU Worker
最小生产运行时，两者用途不同，不能相互覆盖。若解释器目录被移动或重命名，需要用新路径
重新创建 `.venv38`，不能仅复制或修改已有虚拟环境。生产镜像必须使用组织内部审查并以 digest
固定的 Python 3.8 基础镜像，不复用 Windows 虚拟环境。

需要在本地 NVIDIA GPU 上训练时，先确保驱动满足 CUDA 12.1 PyTorch wheel 的要求，再用审核过的
CUDA wheel 源替换当前虚拟环境中的 CPU 版 Torch：

```powershell
.\.venv38\Scripts\python.exe -m pip install --force-reinstall --no-deps `
  --index-url https://download.pytorch.org/whl/cu121 `
  -r requirements-cuda-py38.txt
.\.venv38\Scripts\python.exe scripts/check_cuda_runtime.py
.\.venv38\Scripts\python.exe scripts/verify_minimal_lstm_dataset.py --device cuda
```

`pyproject.toml` 不提供名为 `gpu` 的 extra：CUDA Torch 的选择依赖专用 wheel 源，不能由普通
PEP 621 依赖可靠表达。`onnxruntime-gpu` 只影响 ONNX 推理，不会让 PyTorch 训练自动使用 GPU。

`pyproject.toml` 声明支持 Python 3.8，并只对 3.8 使用 NumPy、SciPy、Torch、ONNX 等依赖的
兼容上限；`onnxsim`、MLflow 和签名能力已从核心安装拆到 `export`/`tracking` 可选依赖。
Python 3.9+ 可以用于开发，但合入前必须通过 3.8 生产环境回归。

示例配方：

- [LSTM 黑匣](configs/recipes/blackbox_lstm.yaml)
- [POD→GNN→POD Decoder 场代理](configs/recipes/field_surrogate_staged.yaml)
- [POD+LSTM+RBF 时序场代理](configs/recipes/field_surrogate_pod_lstm_rbf.yaml)
- [POD 独立降维](configs/recipes/reduction_pod.yaml)
- [DMD 独立动态模态分析](configs/recipes/reduction_dmd.yaml)
- [Krylov 状态空间降阶](configs/recipes/reduction_krylov.yaml)
- [平衡截断状态空间降阶](configs/recipes/reduction_balanced_truncation.yaml)

运行测试：

```bash
python -m pytest -q
python -m ruff check dsnnml tests
```

当前生产单 v2 验收标准会在运行成功后逐项判定，并把 `acceptance_status`、`publishable`、
实际值和 `ACCEPTANCE_FAILED` 写入任务状态与模型卡；运行成功不等于验收通过。空标准保持
`not_requested`，未知指标在提交阶段拒绝。

当前 Python 3.8 回归结果以 [交付基线](design/项目当前状态与交付基线.md) 为准；Windows `spawn`
测试窗口已覆盖 Torch 导入成本。Linux CPU 生产依赖已完成
47-wheel 哈希清单、断网安装及 `Dockerfile.offline` BuildKit 命名上下文构建验证。真实数据精度、目标硬件时延和工程适用边界仍需在客户
数据与部署环境到位后重新验收，不能用合成数据测试替代。

## 9. 文档导航

| 读者 | 首选文档 |
|---|---|
| 项目状态、发布评审 | [当前状态与交付基线](design/项目当前状态与交付基线.md) |
| 产品、项目经理 | [V4 统一模型生产设计](design/DSNNML_V4统一模型生产设计.md) |
| 后端、前端负责人 | [V4 实施 WBS](design/DSNNML_V4实施WBS.md) 与 [任务分解表](design/神经网络_WBS分解.xlsx) |
| 前端、用户代表 | [产品原型](design/产品原型_DSNNML平台.html) |
| 培训、售前、用户 | [用户手册](design/用户手册_DSNNML平台.html) |
| 架构评审 | [产品设计导图](design/思维导图_DSNNML产品设计.html) 与 [远程传输/认证 ADR](design/ADR-R3_远程节点传输与服务认证.md) |
| 算法与维护 | [组件与生产能力台账](组件开发台账.md) |
| 后端集成 | [训练控制面 README](dsnnml/service/README.md) |
| 后端、测试集成 | [公开文件契约](contracts/README.md) |
| Runtime/部署 | [推理服务 README](dsnnml/inference/README.md) |

## 10. 后续工作

### 算法服务自身演进

1. 通用分阶段 DAG 调度内核、每节点适配器、执行器选择策略、本地执行后端注册表、显式 POD→GNN→Decoder 迁移，以及 remote R0-R4.3 均已完成；R4.4 已完成独立 mTLS/H11 控制面入口、证书/CA/CRL 预检、SPIFFE SAN 身份、双指纹轮换授权、受限 Prometheus 指标、带 dry-run/证据新鲜度/显式 apply 的安全失联恢复协调器、首版告警规则、Ubuntu 物理机 Docker Worker 标签保护隔离工具、11 项只读部署预检、严格目标证据记录生成器、13 类记录自动组装/结论推导/摘要计算工具、写入前完整校验的一体化封存入口，以及绑定预检/D1–D6/目标隔离证据和双人复核的统一生产门禁报告；门禁现校验记录环境、代码版本、场景、kind、时间窗、结论及附件哈希，并通过 64 Worker、32 活跃租约、1,000 初始排队、20 次/秒持续 5 分钟的单调度器容量门禁。本机 WSL2 + Docker 11 项非生产预验证已于 2026-08-11 重新通过，生产门禁会在最终封存前拒绝 WSL 报告；下一步是在目标 Ubuntu/Docker 物理服务器实际运行原生 Linux 预检、隔离、D5 证书轮换/撤销和 D6 告警送达/恢复演练，再由统一门禁验收；R5 灰度前仍不注册 remote；
2. v2 验收标准执行器、版本化指标/单位/作用域目录、逐项结果契约和合成数据冒烟门禁已完成；下一步由外部平台接入 v2 模板版本、阈值审批与审计，并用真实数据填充变量单位元数据；
3. 全局检查点索引已覆盖 POD/DMD/Krylov/BT/GNN 已完成阶段和 LSTM/GNN/FieldSurrogate/Transformer/CNN
   训练中 epoch：服务启动时从历史清单重建，运行中增量登记，直接重试来源优先；只有节点
   身份、执行指纹、目录边界、大小和 SHA-256 全部一致才恢复。epoch 保留清理默认关闭，可在
   启动时显式设置保留天数和每个精确身份的最少候选数；只有同时超期且超额的断点会被
   清理。下一步增加更多组件和 batch 内恢复；
4. 完成目标 GPU 上的资源释放、并发和推理性能验收；
5. 使用真实数据完成精度、物理指标和工程边界验收，再决定 FMU 与新增模型排期。

### 对外指导

1. 指导后端保存业务对象和算法 `order_id/job_id` 映射，通过 API/SSE 集成，不直接访问内部 SQLite
   或任务目录；
2. 指导前端通过平台后端展示生产向导、任务状态、阶段、评估和产物，不直接调用算法 Python；
3. 评审外部团队的接口映射、状态机、错误处理和验收结果，但不进入其代码仓库实施。

生产部署采用 Ubuntu 物理机 + Docker：DSNNML、外部后端和前端分别维护独立 Compose 项目，只共享
受控集成网络。当前模板和宿主机 Worker 隔离流程见
[`deployment/docker/README.md`](deployment/docker/README.md)，首次目标机部署按
[Ubuntu 生产测试清单](deployment/docker/UBUNTU_PRODUCTION_TEST_CHECKLIST.md) 执行。共享网络中的稳定服务别名为
`dsnnml-api`，外部后端不得依赖可能与其它 Compose 项目冲突的通用别名 `api`。
