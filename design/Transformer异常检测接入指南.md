# Transformer 离线窗口异常检测接入指南

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

## 2026-11-24 S3接入增量

预置独立`TransformerAnomalyDetector`现可使用维护者预登记、预物化的固定版本`window-anomaly-v1` S3 NPZ，沿用现有生产API。只开放限定CPU/fresh/ONNX输入，不连带开放S3自定义结构/候选/搜索。显式S3 retry由服务端要求指定有效来源，缺失、损坏、非有限模型/优化器状态、指纹或权限不符均拒绝，不能转用全局检查点或静默从头训练；普通本地恢复策略不变。Windows/Linux各21项及隔离MinIO/独立HTTP已验，完整示例、凭据边界及未验项见[S3生产输入指南](S3生产输入接入指南.md)。以下旧候选和“仅本地数据”按本段限定增量更新，不代表生产环境批准。

当前候选核对（CLOSE237，2026-11-11）：冻结候选为CLOSE192。Windows/Linux原6文件35项CPU范围及预置候选补充10项均通过，共45项/平台；未用自定义候选结果替代预置候选。覆盖新训练、候选冻结归一化/独立校准、配对评估、epoch/batch及连续交付失败恢复；保留普通新单匹配索引策略。模型是双向整窗重构，不是因果预测；合成精度阈值只验接口接线，不证明真实数据全部正常、业务收益或自动发布资格。三个真实CUDA用例未执行，模拟设备目录不授GPU资格；未安装或部署。下方旧候选编号和通过数为历史记录，当前范围/证据取[计划首节](算法服务演进计划.md)及[验收范围](当前版本验收范围.json)，WIN01仍待审。

## 2026-10-03：显式 CPU 批次恢复

预置及自定义独立节点可设置 `parameters.checkpoint_interval_batches`，非负整数，省略或0保持整轮恢复；正数每N次完整优化器更新保存，轮末尾批必存，须显式 `device="cpu"`。这不是任意计算中点恢复；频繁保存增加写盘成本。同模式恢复保持训练轨迹，不承诺与默认DataLoader模式或其它环境逐位一致。

候选API继承父配方中的该字段，不在候选请求顶层另加同名字段。候选冻结父归一化、创建新Adam；失败retry恢复候选自身或直接失败来源的完整批次状态，不加载其它候选或全局进度。缺失/损坏直接来源拒绝，不能以推理快照代替训练检查点。读取summary的 `resumed_from_epoch`、`resumed_from_batch`、`resume_source_job_id` 和 `resume_status` 确认实际恢复；checkpoint-validation通过仅证明文件检查，不证明数值恢复。

截至TRAIN-01z-7，已用最多2轮CPU合成数据验证预置/自定义候选HTTP首轮batch1失败重开恢复，与同父连续候选最终权重及旧/新数据评估一致；批次安全点取消隐藏交付且拒绝retry，损坏来源禁止Adam更新并明确失败。评估失败后恢复最终epoch只重做交付、不重复训练也已验证。普通/候选及状态合同联合54项通过；受控CPU首版阶段收敛，不代表机器硬退出、跨平台、GPU、任意结构或真实业务效果验收。

`TransformerAnomalyDetector` 已接通独立算法服务生产流程：正常窗口重构训练、正常窗口阈值
校准、独立测试集评估、模型卡及 ONNX 交付。它分析一个完整窗口，采用双向注意力；不承诺因果
逐步预测、实时耦合、1 ms 时限或 FMU。前后端仍由外部团队实现，业务数据库由外部平台维护。

### 2026-09-21 源码增量：原生快照

成功训练额外生成 `anomaly/transformer_anomaly.pt` schema 2.0 推理快照，
保存 CPU 模型张量、结构、传感器顺序、归一化均值/尺度、阈值及校准规则；不包含优化器、训练进度或随机状态。
它不是可供任意模型训练的通用文件接口。独立 Transformer 受控候选 API 已接通，具体父资格仍须通过预检。

`dataset_fingerprint` 记录实际加载后的四个数组，`training_sha256` 单独标识正常训练窗口；
按固定形状、顺序和 float32/int64 内容分块计算，不受 NPZ 压缩方式影响，不消费训练采样器。
任务 summary 和模型卡 extra 可读取此信息；它不证明数据来源独立或训练样本全部正常。
计算增加一次分块数据扫描，不需要整体复制内存映射数组。

快照使用临时文件及原子替换，保存失败或取消不覆盖已有快照。
新执行契约隔离旧已完成阶段，避免复用缺少新快照的结果；可能重新计算，不迁移旧快照或删除旧模型。
候选加载器拒绝旧 schema；当前已接父资格、继承、固定评估与候选自身 epoch 重试，不支持任意换层或组合。
实施顺序见 [Transformer 候选开发分解](Transformer候选模型开发分解.md)。

## 1. 三个标识各自表示什么

| 标识 | 含义 |
|---|---|
| `TransformerAnomalyDetector` | 已接生产的神经网络组件类型 |
| `transformer-anomaly-v1` | 只含该组件一个节点的配方；配置位于 `configs/recipes/transformer_anomaly.yaml` |
| `window-anomaly-v1` | 数据文件契约；规定正常训练/正常校准/带标签测试四个数组 |
| `anomaly_detection` / `offline_anomaly_detector` | 执行形状 / 离线检测交付类型 |

模板的节点 ID 为 `detector`，输入绑定是 `detector.training_data`，输出端口是
`anomaly_scores`。这个输出端口发布 ONNX 制品，模型实际输出分数和标志两列。

## 2. 数据方提供什么

同一个不可变 `.npz` 文件保存以下成员，以 `allow_pickle=False` 读取：

| 数组 | 形状 | 用途 |
|---|---|---|
| `train_windows` | `(N_train,T,C)` | 仅正常数据；拟合逐传感器归一化和重构网络 |
| `calibration_windows` | `(N_cal,T,C)` | 独立正常数据；训练完成后拟合分数阈值 |
| `test_windows` | `(N_test,T,C)` | 独立正常与异常数据；只用于最终评估 |
| `test_labels` | `(N_test,)` | 逐窗标签，0=正常、1=异常，必须同时存在两类 |

每个 N 至少为 2，T 至少为 2，C 至少为 1；窗口数组必须是有限实数，三组 T/C 一致，标签长度
与测试窗数一致。推荐窗口 `float32`、标签 `int64`。`seq_len` 必须等于 T，
`sensor_variables` 必须按数组最后一轴列出 C 个唯一名称。这是可运行下限，不是工程采样建议。

平台数据方须确认并留存证据：

- 训练、校准全部正常，测试标签有可追溯依据；不能把未知异常混入正常集合。
- 先按对象、试验或时间区间划分来源，再各自造窗；三集合不得共享原始观测，重叠窗口不得跨集合。
- 每个窗口来自同一对象、同一连续试验段；不能拼接对象、跨不连续边界或混用采样周期。
- 传感器顺序、单位、采样频率、时间范围、划分方法与来源版本固定；推理输入遵守同一规则。
- 测试数据不用于归一化、训练、阈值选择、早停或调参。工程调参须另设开发数据，保留最终独立测试。

DSNNML 不自动划分这四个数组，也不重采样、补窗或识别试验边界。
`POST /datasets/validate` 会检查文件和形状，但始终保留
`DATASET_ANOMALY_SEMANTICS_UNVERIFIED` 告警：无法从数组本身证明正常性、来源独立性和无泄漏。
平台应保存审查记录并关联 DatasetVersion；`valid=true` 不能替代人工或业务规则审查。

## 3. 配方参数与设备

参数写入节点的 `parameters`，以 `GET /capabilities/components` 为实时权威。

| 参数 | 缺省值 / 要求 |
|---|---|
| `sensor_variables` | 必填，唯一非空传感器名称数组 |
| `seq_len` | 必填，整数且至少 2 |
| `d_model` / `n_heads` | 32 / 4；正整数，前者可被后者整除 |
| `n_layers` / `ffn_dim` | 2 / 64；正整数 |
| `dropout` | 0.1；有限且 `0 <= dropout < 1` |
| `epochs` / `batch_size` | 20 / 16；正整数，固定轮次训练 |
| `lr` | 0.001；有限正数 |
| `threshold_quantile` | 0.99；严格处于 0 与 1 之间 |
| `seed` | 42；非负整数，不保证不同设备逐位相同 |

最小样例为快速验证改用 `d_model=8, n_heads=2, n_layers=1, ffn_dim=16, dropout=0`，
训练 2 轮、批量 8、校准分位数 0.95。它们不是通用生产推荐参数。

训练可选 `cpu` 或服务设备目录中实际可用的 `cuda:N`；`gpu/cuda` 别名归一化为 `cuda:0`。
最终导出一致性校验和测试指标使用 CPU ONNX Runtime，模型卡记为
`evaluation.runtime=onnxruntime_cpu`。真实 CUDA 训练性能及跨设备精度须在目标设备验收。

本轮已在 Windows Python 3.8 上完成 CPU 和真实 `cuda:0` 的真实 TCP 最小训练/导出/推理冒烟；
这不是目标 Ubuntu 环境验收。GPU 冒烟命令是在第 4 节验证脚本后追加 `--device cuda:0`。
0.1.3 保留原 NPZ 契约，预检和训练将四个必需 NPY 成员流式展开为临时内存映射，分批检查数值。
归一化只扫描训练集，使用分批 float64 两遍统计；训练、校准和测试均按 `batch_size` 归一化。
不再常驻完整 float64 训练副本或完整标准化窗口副本。默认独立节点进程隔离随机状态，不承诺
自定义 inline 并发训练可复现。

部署容量仍须验收：临时磁盘至少容纳四个成员的解压大小，非 C 连续 `float32` 窗口和非 `int64`
标签还需转换副本。训练临时目录位于任务工作区，预检使用服务系统临时目录（受 `TMPDIR/TMP/TEMP`
配置影响）。磁盘不足返回不可读数据错误并说明空间不足。正常完成、异常和协作取消均关闭映射
并清理本次目录；强制杀进程/断电可能留下临时文件，由任务目录保留策略或系统临时目录维护处理。
内存映射并非固定 RSS 保证：操作系统页缓存、训练随机排列索引、模型和注意力、逐窗评分、AUC
排序及完整 JSON 报告仍消耗内存。报告大小随校准/测试窗数增加，不承诺无限规模或 1 ms 响应。
Docker 模板的 `/tmp` 是 1 GiB 的内存型 tmpfs，预检解压同样占容器内存。大文件部署时由运维
为 `TMPDIR` 配置有容量、权限和清理策略的本地 SSD 私有临时目录，不能只扩大内存型 tmpfs。

不接受任何运行级 `overrides`（包括空对象）；提交前返回
`422 REQUEST_VALIDATION_FAILED`。改参数时修改配方快照并创建新生产单。

### 3.1 中断后如何恢复

默认保存完整epoch；显式配置完整batch时还保存更新后的批进度，无需客户端上传检查点。**下面的兼容索引/回退描述只适用于普通本地epoch既有策略**，不能作为S3显式retry、完整batch、搜索或候选的统一承诺；各路径受其专用严格校验约束，S3指定来源无效必须拒绝，不静默重训：

- `failed`运行先调用`POST /jobs/{id}/retry/validate`查看资格，再经既有`POST /jobs/{id}/retry`生成新Run；202不等于实际续训成功。普通本地epoch路径仍保留兼容恢复策略，不能宣传所有路径均已统一为严格来源恢复。
- `canceled` 保持终态，不开放 retry；如需继续，创建同配方、同数据绑定的新生产单，服务可通过
  全局索引查找兼容的未完成训练断点。新生产单不保证必然命中，索引清理或不兼容均会重训。
- 保存模型、Adam 动量、训练历史、CPU/CUDA 随机状态、DataLoader 随机状态及训练归一化。
  epoch 中途取消只保留上一完整 epoch；最后一轮已保存时，恢复后直接重新校准、评估和导出。
- 除组件、节点和执行指纹外，还校验完整有效参数与实际 NPZ 字节 SHA-256。参数、数据、设备
  或检查点状态不兼容时，普通本地epoch路径可能按既有策略回退到第1轮，须明确显示未续训；严格来源路径则拒绝。需要统一收紧普通本地语义时另行确认，不以修改文档冒充实现。不支持改`epochs`后接着训练，也不承诺跨GPU
  硬件或不同库版本逐位一致。CPU↔CUDA 或 CUDA 索引切换不延续旧随机流。
- 任务摘要、`run_start` 事件和模型卡 `training` 提供 `resumed_from_epoch`、`resume_status`、
  `resume_source_job_id`。完整batch模式还须查看`resumed_from_batch`：0epoch/1batch也可表示有效恢复；结合来源和resume_status判断，不能只用epoch>0。默认粒度为completed_epoch，正间隔按完整batch合同展示。
- API 流程仅在最终 Run 成功状态持久化后删除该 Run 的训练中检查点；阶段清单、验收卡或
  成功状态写入失败仍可用最终 epoch 重新交付。清理失败只记录服务告警，不反转已经提交的
  成功状态。直接函数/SDK 没有外层 Run 管理时，节点成功后清理。
  最终 `anomaly/transformer_anomaly.pt` 是可移植
  推理快照，`kind=inference_snapshot, resume_supported=false`，不含 Adam，不能拿它续训。
  原始来源 Run 的检查点遵循既有保留策略，不等同于新 Run 的最终模型。

不匹配原因可见 `checkpoint_training_fingerprint_mismatch`、`checkpoint_device_mismatch`
或 `checkpoint_state_invalid`。这些是校验诊断，不是自动重训许可；须结合具体路径、实际终态与恢复字段展示，不把严格拒绝显示成“安全重训成功”。

## 4. 最小全链路联调

样例目录为 [minimal_transformer_anomaly](../sample_data/minimal_transformer_anomaly/README.md)：
`anomaly_windows_minimal.npz` 包含 16 个正常训练窗、8 个正常校准窗、8 个测试窗（各 4 个正常/
异常），每窗 8 步×3 个传感器；配套 `dataset_manifest.json`、`validation_report.json` 和
`production_order.local.json`。

在项目根目录使用 Python 3.8：

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_anomaly_dataset.py --output-dir .artifact-work/anomaly-guide-data-01
& .\.venv38\Scripts\python.exe -B scripts\verify_minimal_anomaly_dataset.py --request .artifact-work/anomaly-guide-data-01/production_order.local.json
& .\.venv38\Scripts\python.exe -B scripts\verify_minimal_anomaly_dataset.py --request .artifact-work/anomaly-guide-data-01/production_order.local.json --transport http
& .\.venv38\Scripts\python.exe -B scripts\verify_minimal_anomaly_dataset.py --request .artifact-work/anomaly-guide-data-01/production_order.local.json --transport http --device cuda:0
```

生成脚本用于换机器后刷新本地 URI、摘要和样例请求。验证脚本默认 in-process（TestClient），
`--transport http` 则启动仅绑定 `127.0.0.1` 临时端口的独立 uvicorn，以真实 TCP 验证后退出，
不会调用已有生产服务。默认临时任务目录自动清理；显式 `--jobs-dir` 保留本次任务结果。样例请求
保留空验收标准，因此验收为 `not_requested`，不能发布为工程合格模型。

后端正式接入按以下顺序实现，直接以样例请求为结构参照：

| 顺序 | API / 操作 | 后端检查 |
|---|---|---|
| 1 | `GET /capabilities/components`、`GET /capabilities/devices`、`GET /capabilities/dataset-contracts`、`GET /capabilities/acceptance-metrics` | 组件生产状态、设备、窗口数据契约和五项检测指标 |
| 2 | `POST /model-graphs/validate`，body 为 `{"graph": recipe_snapshot}` | `valid/production_ready=true`、离线交付类型 |
| 3 | 数据授权、只读物化；`POST /datasets/validate` | 提交 `contract_id=window-anomaly-v1`、ArtifactRef 与 `seq_len/sensor_variables`；核对摘要、检查 findings 并完成语义审查 |
| 4 | `POST /production-orders` | 绑定 `detector.training_data`，请求 `onnx`，保存幂等键、`order_id/job_id`，无需 `config_path` |
| 5 | `GET /jobs/{id}`，可结合 `/logs` SSE、`/events`、`/stages` | 查询权威状态；SSE 不可用时 2～3 秒轮询，终态停止 |
| 6 | 成功后 `GET /jobs/{id}/card`、`/model` | 核验验收结论、模型身份/输入契约、文件摘要，归档到平台对象存储 |

提交 HTTP 202 只表示受理。`failed/canceled` 不可下载交付物；成功也不等于验收通过或已发布。
请求 FMU/bundle 会在受理前拒绝。用户审核发布、业务资产版本和外部存储由平台后端维护。

## 5. 模型输入、输出与验收

ONNX 输入名为 `windows`，二维形状 `(B,T*C)`，输入值是原始物理量。每行的固定次序为
`[t0_sensor1, t0_sensor2, ..., t1_sensor1, t1_sensor2, ...]`；归一化已随模型导出，调用方不能
再归一化一遍。输出名为 `anomaly_results`，形状 `(B,2)`：

| 列 | 含义 |
|---|---|
| 0 | `anomaly_score`：标准化空间内，完整窗口所有时间步/传感器的重构 MSE |
| 1 | `is_anomaly`：分数严格大于固定阈值时为 1，否则为 0，以数值列返回 |

分数不是异常概率。阈值是正常校准分数的指定分位数；`threshold_quantile=0.99` 不保证未来
业务数据误报率为 1%，更不代表 99% 检测准确率。原始单位和尺度不同的模型，其分数也不能直接
横向排名。实际测试指标、阈值和数据版本应一起展示。

现有推理 SDK 可直接加载下载的 ONNX：

```python
import numpy as np
from dsnnml.inference import InferenceEngine

engine = InferenceEngine()
engine.register_model("detector-v1", "downloaded-detector.onnx")
# windows: (B,T,C)，完整物理值窗口，次序与配方一致
outputs, latency_us = engine.predict(
    "detector-v1", np.asarray(windows, dtype=np.float32).reshape(len(windows), -1)
)
```

也可复用现有 gRPC `Predict`，每批输入按上述二维顺序展平，`batch=B`，每批输出有 `2*B` 个
数值。本次没有新增 HTTP 预测端点；前端的试算业务接口由平台后端封装。

新生产单使用 v2 验收数组，至少一个端到端必选规则：

| metric | operator | scope / unit |
|---|---|---|
| `roc_auc`、`f1`、`precision`、`recall` | `gte` | `end_to_end` / `1` |
| `false_positive_rate` | `lte` | `end_to_end` / `1` |

阈值由业务确认，不从最小样例复制。模型卡记录训练专用归一化、校准来源/分位数/阈值、测试
样本数及五项指标；`evaluation.per_variable` 为空，不填伪造的 R²/回归误差。发布依据为
`acceptance_status=passed`、`acceptance.publishable=true` 和平台用户审核。

## 6. 工作分配与用户讲解

| 团队 | 交付要求 |
|---|---|
| 平台后端/数据工程 | 数据版本与审查血缘、正常性和标签确认、独立划分及完整窗口构建、只读物化、API适配、产物归档、离线试算和发布审批 |
| 平台前端 | 展示三集合用途和来源审查、配方参数、阶段/指标/阈值、离线检测能力和实际续训来源；分数不显示为概率，隐藏实时/FMU动作，不承诺 batch 中途恢复 |
| DSNNML算法团队 | 维护数据契约、训练/校准/评估、模型卡、ONNX与Python3.8兼容；不实现或维护外部业务数据库和页面 |

给用户的讲解可以是：“模型学习正常完整窗口的重构规律，再用独立正常窗口确定报警阈值，最后
用独立带标签窗口检验检测效果。输入一个完整窗口后得到异常分数和是否超过阈值的标志。
是否适用于你的试验，要看数据独立性、标签质量和实际测试结果；合成小样例只证明链路可运行。”
