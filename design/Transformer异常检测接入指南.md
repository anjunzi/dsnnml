# Transformer 离线窗口异常检测接入指南

`TransformerAnomalyDetector` 已接通独立算法服务生产流程：正常窗口重构训练、正常窗口阈值
校准、独立测试集评估、模型卡及 ONNX 交付。它分析一个完整窗口，采用双向注意力；不承诺因果
逐步预测、实时耦合、1 ms 时限或 FMU。前后端仍由外部团队实现，业务数据库由外部平台维护。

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

本轮已在 Windows Python 3.8 上完成 CPU 和真实 `cuda:0` 最小训练/导出/推理冒烟；这不是目标
Ubuntu 环境验收。GPU 冒烟命令是在上述验证脚本后追加 `--device cuda:0`。
大文件目前仍整体加载，逐窗口分数保存在报告文件；部署时需评估内存、序列长度带来的注意力开销、
报告大小和 GPU 并发配额。默认独立节点进程隔离随机状态，不承诺自定义 inline 并发训练可复现。

首版不支持非空运行级 `overrides`，包括 `export_onnx/fmu_check/epochs`；提交前会返回
`422 INVALID_OVERRIDE`。改参数时修改配方快照并创建新生产单。失败运行可原样 retry，当前
不支持从该组件的中断 epoch 继续训练；不能把检查点存在解读为已支持断点续训。

## 4. 最小全链路联调

样例目录为 [minimal_transformer_anomaly](../sample_data/minimal_transformer_anomaly/README.md)：
`anomaly_windows_minimal.npz` 包含 16 个正常训练窗、8 个正常校准窗、8 个测试窗（各 4 个正常/
异常），每窗 8 步×3 个传感器；配套 `dataset_manifest.json`、`validation_report.json` 和
`production_order.local.json`。

在项目根目录使用 Python 3.8：

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_anomaly_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_anomaly_dataset.py
```

生成脚本用于换机器后刷新本地 URI、摘要和样例请求；验证脚本用于 API 全链路冒烟。样例请求
保留空验收标准，因此验收为 `not_requested`，不能发布为工程合格模型。

后端正式接入按以下顺序实现，直接以样例请求为结构参照：

| 顺序 | API / 操作 | 后端检查 |
|---|---|---|
| 1 | `GET /capabilities/components`、`GET /capabilities/devices`、`GET /capabilities/dataset-contracts`、`GET /capabilities/acceptance-metrics` | 组件生产状态、设备、窗口数据契约和五项检测指标 |
| 2 | `POST /model-graphs/validate`，body 为 `{"graph": recipe_snapshot}` | `valid/production_ready=true`、`requires_legacy_config=false`、离线交付类型 |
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
| 平台前端 | 展示三集合用途和来源审查、配方参数、阶段/指标/阈值、离线检测能力；分数不显示为概率，隐藏实时/FMU及续训承诺 |
| DSNNML算法团队 | 维护数据契约、训练/校准/评估、模型卡、ONNX与Python3.8兼容；不实现或维护外部业务数据库和页面 |

给用户的讲解可以是：“模型学习正常完整窗口的重构规律，再用独立正常窗口确定报警阈值，最后
用独立带标签窗口检验检测效果。输入一个完整窗口后得到异常分数和是否超过阈值的标志。
是否适用于你的试验，要看数据独立性、标签质量和实际测试结果；合成小样例只证明链路可运行。”
