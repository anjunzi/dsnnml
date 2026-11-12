# Transformer 异常检测候选模型：开发分解

当前候选核对（CLOSE237，2026-11-11）：冻结候选为CLOSE192。Windows/Linux原6文件35项CPU范围及预置候选补充10项均通过，共45项/平台；未用自定义候选结果替代预置候选。覆盖新训练、候选冻结归一化/独立校准、配对评估、epoch/batch及连续交付失败恢复；保留普通新单匹配索引策略。模型是双向整窗重构，不是因果预测；合成精度阈值只验接口接线，不证明真实数据全部正常、业务收益或自动发布资格。三个真实CUDA用例未执行，模拟设备目录不授GPU资格；未安装或部署。下方旧候选编号和通过数为历史记录，当前范围/证据取[计划首节](算法服务演进计划.md)及[验收范围](当前版本验收范围.json)，WIN01仍待审。

历史记录（2026-09-21，当时状态，非当前候选资格）：**受控候选 API 已接通，Windows/Python 3.8 源码全量及包内定向验证通过，Linux 待验证**。本文件拆解 TM-04，不替代现有数据契约。

## 1. 当前代码基础与差距

已有 `TransformerAnomalyDetector` 独立离线窗口重构训练、正常校准集分位数阈值、
独立有标签测试、CPU/CUDA、ONNX 导出校验、同条件 epoch 重试。
已补 `anomaly/transformer_anomaly.pt` schema 2.0 原生推理快照，集中检查结构、传感器、张量、
固定位置编码、归一化及校准规则；已接通候选父资格与继承训练闭环。
不能因为存在 `.pt` 文件或组件支持普通训练，就在页面开放微调。

实现位置：`dsnnml/service/anomaly_execution.py`、`dsnnml/training/anomaly_data.py`、
`dsnnml/models/transformer_anomaly.py`。现有候选入口与受限读取基础可复用，算法语义单独校验。
新增 `dsnnml/service/anomaly_snapshot.py` 负责实际数组身份、原子保存和无模型修改的校验。
TM-04.1 的源码基础已接入；交付环境验证仍须单独记录。
TM-04.2 内部父准备已实现：复用固定摘要/128 MiB 受限读取，校验通过后才安装权重，
返回冻结父归一化并要求新 Adam；只改变校准/测试数组不能冒充新增训练数据。
TM-04.4 已接入统一候选预检/提交、能力声明及中文字段说明，具体父资格以预检为准。
TM-04.3 内部配对评估也已实现：同一固定测试窗口、各自交付阈值、混淆矩阵及指标差异，
普通评估与配对评估共用 AUC/二分类指标计算，已接入 candidates 训练收尾、模型卡和任务摘要。
TM-04.5 已覆盖候选自身 epoch 重试、禁止串用其它候选进度、评估失败后只补交付及候选转 fresh 重训。
首批真实训练 API 测试已覆盖 CPU/CUDA；不能据此宣称 Linux 部署或真实业务精度已验收。

内部候选读取要求 `window-anomaly-v1`、不可变版本、SHA-256 和完整 `sensor_variables` 元数据；
文件/声明解压/规范化数组各上限 256 MiB，测试窗口不超过 100,000。
规范化数组上限在既有分块转换后检查，临时磁盘仍须容纳转换副本；这些是准入门禁，不是硬 RSS/磁盘配额。
父子 ONNX 各不超过 128 MiB，动态 batch、固定窗口宽度和两列检测输出须匹配；
实际 0/1 决策必须等于分数大于该模型固定阈值。评估不会读取校准集来重新设定阈值。

## 2. 首版固定规则（已实现，不是新增可提交字段）

| 项目 | 当前规则 | 原因与风险 |
|---|---|---|
| 父模型 | 服务内成功的独立 Transformer，无 HPO、无组合；快照及 ONNX 摘要固定 | 不能从任意外部 ONNX 推断训练结构或数据语义 |
| 结构 | 固定传感器名称及顺序、窗口长度、模型维度、头数、层数、FFN、位置编码及 dropout | 禁止按形状凑合加载或自动换层 |
| 初始化 | 继承全部模型权重及位置编码，新优化器、新候选预算 | 不继承父任务进度，不覆盖父模型 |
| 归一化 | 冻结父训练集均值与尺度 | 保持父子异常分的标准化空间；新分布偏移可能降低适应能力 |
| 新数据 | 固定版本、摘要和传感器元数据；不把重压缩的同一窗口内容当成新数据 | 文件身份与实际数组身份分别检查；仍不能证明业务来源独立 |
| 训练 | 只用正常 `train_windows` 更新权重，固定 epochs，不用校准/测试选优 | “正常”是数据方承诺，数值数组不能自行证明 |
| 校准 | 仅候选数据的正常 `calibration_windows`；沿用父 `threshold_quantile` 和线性分位数算法 | 改变权重后异常分分布可能变化，不能机械沿用父阈值；首版不开放阈值搜索 |
| 配对评估 | 父、候选使用同一固定旧/新场景测试窗口，各用自己已确定的阈值 | 比较实际交付检测器；不在评估数据上重新校准任一模型 |
| 发布 | 输出候选与差异报告，不自动替换父模型 | 合成数据通过不等于真实检测精度或发布批准 |

`window-anomaly-v1` 目前要求四个数组：`train_windows`、`calibration_windows`、
`test_windows`、`test_labels`。前三者形状 `(N,T,C)`，各自 `N>=2`、`T>=2`、`C>=1`，
维度依次为窗口、时间步、传感器，三个窗口集的 `(T,C)` 必须一致；
`test_labels` 每窗一个 0/1 标签，且现有契约要求两类都存在。
候选训练首版复用此契约，不另造无标签文件兼容入口。
若后续允许无标签评估，应独立定义契约与能力，只输出异常分/报警率等可计算量，
不得伪造准确率、召回率、F1 或 AUC。

## 3. 执行顺序和验收出口

| 步骤 | 算法服务工作 | 必须通过的验收 |
|---|---|---|
| TM-04.1 快照 | 明确候选用 schema；CPU 张量、原子保存；绑定结构、传感器、归一化、阈值策略、实际数据身份 | 受限解码；字段/类型/形状/非有限值/非法尺度/位置编码拒绝；保存失败保留已有文件；普通训练回归 |
| TM-04.2 父准备 | 共用固定摘要读取，Transformer 兼容校验；全部检查通过才安装父权重 | 加载前无模型修改；错误父类型/数据/变量顺序/窗口/状态拒绝；CPU/CUDA 首次更新前权重一致、新优化器为空 |
| TM-04.3 配对评估 | 固定旧/新测试窗口，ONNX 父子检测分及决策，显式阈值和混淆矩阵 | 无测试泄漏；单类别测试集按现有契约拒绝，指标分母为零明确处理；相同模型零差异；真实退化如实输出 |
| TM-04.4 统一 API | 候选预检、提交、幂等、能力声明和字段中文说明 | 预检不创建任务；限时/取消；组合/HPO/外部模型仍拒绝；父制品保持不变 |
| TM-04.5 生命周期 | 候选自身 retry、候选转 fresh 重训、校准/导出失败恢复 | 不串用其它候选进度；冻结预算与参数；校准失败不重复已完成训练；重训清除继承关系 |
| TM-04.6 交付 | 最小模拟数据、CPU/CUDA、Python 3.8、Linux/HTTP/包内回归、文档台账 | 分别记录实际通过的环境；不得以单元测试代替部署、精度或生产验收 |

每步先完成内部证据，再扩大公开声明。TM-04.1–5 已接通；TM-04.6 模拟示例、Windows/Python 3.8 全量、CPU/CUDA 真实 HTTP、独立 wheel 安装目录 CPU 定向链路已验证。Linux/全新依赖环境/真实精度仍待验收，详细计数见交付基线。
LSTM+PINN、GNN、固定组合、HPO 候选不是此项的隐含交付。

## 4. 外部团队可以提前准备什么

- 后端：物化不可变数据版本，提供摘要、传感器顺序/单位、来源记录；保留父子版本关系和人工发布流程；不操作算法检查点。
- 前端：依据能力接口和候选预检开放符合条件的独立 Transformer 微调；展示冻结项、正常训练/校准提示、父子阈值、旧/新场景混淆矩阵和指标差异。不能只凭组件名称开放按钮。
- 数据方：提供互不泄漏的正常训练、正常校准及有标签测试轨迹；说明真实独立性、传感器含义和业务验收指标。

给用户的解释：微调学习新正常工况，同时生成新的报警阈值；旧模型不会被改写。
新模型仍须在固定新旧场景上比较漏报、误报并经人工验收，不能只看重构误差降低。

## 5. API 接入顺序

1. 查询 `GET /jobs/{parent_id}` 与训练能力；成功父任务、原生 schema 2.0 快照和 ONNX 是必要条件，不是完整资格证明。
2. 准备固定的新增数据 `artifact`，元数据包含 `contract_id=window-anomaly-v1`、`dataset_version`、有序 `sensor_variables`，文件为 NPZ，提供 SHA-256。
3. 调用 `POST /jobs/{parent_id}/candidates/validate`；该预检不创建训练任务，也不运行父子 ONNX 质量评估。修改数据或请求后应重新预检。
4. 调用 `POST /jobs/{parent_id}/candidates`，字段为 artifact、reason、epochs、batch_size、lr、seed、device、idempotency_key；可选 assessment 必须同时提供 retention_data 与 adaptation_data。具体类型、范围、推荐值见前端参数规范第 6 节。
5. 轮询 `GET /jobs/{id}`，成功后读取 summary/card 中的 incremental 和 candidate_assessment。评估 sample_unit 为 window，每个窗口一个异常分与 0/1 决策；报告父子各自阈值和固定旧/新场景上的 AUC、F1、precision、recall、false_positive_rate 及混淆矩阵。
6. 失败后使用既有 retry；新建另一个候选不会继承失败候选进度。候选转 retrain 且省略配方时清除 incremental、重新拟合新训练数据的归一化，从 fresh 初始化开始。

不传 assessment 只表示未做配对评估；不能显示“没有遗忘”。文件版本与摘要无法证明来源独立，是否上线由外部业务验收决定。

## 6. 最小模拟链路

在仓库根目录运行（生产使用 Python 3.8）：

```powershell
.\.venv38\Scripts\python.exe scripts/generate_minimal_anomaly_dataset.py --output-dir .artifact-work/anomaly-candidate-demo --include-candidate
.\.venv38\Scripts\python.exe scripts/verify_minimal_anomaly_dataset.py --request .artifact-work/anomaly-candidate-demo/production_order.local.json --candidate-request .artifact-work/anomaly-candidate-demo/candidate_request.local.json --device cpu --transport http --timeout 180
```

CUDA 可用时将 device 改为 cuda:0。验证器自行启动仅绑定 loopback 的临时 HTTP 服务并在结束后关闭；不连接或修改已有服务。
不传 jobs-dir 时训练输出使用临时目录，退出后清理；生成目录保留数据与请求以便复现。再次向相同输出目录生成会覆盖该目录中的同名示例文件。
父数据、新训练、旧/新场景评估分别顺序生成独立模拟窗口；每份 NPZ 包含 16 个正常训练、8 个正常校准和 8 个带标签测试窗口（4 正常/4 异常），每窗 8 步、3 个传感器。
评估仅使用两份评估文件的 test 部分，不把配套 train/calibration 用于候选训练。报告不宣称真实来源独立或质量达标。
