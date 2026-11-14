# DSNNML 当前合成样例与接入数据

更新：2026-11-14。用于开发联调和最小 CPU 链路冒烟，不是业务精度、性能或发布依据。仓库保留合成输入和参考请求，不提交训练权重、伪造父模型身份或恢复凭据。示例模型可通过下述构建器生成和另包交付，不把模型二进制提交到 Git。

## 离线服务器先看这里

样例数据、操作说明和已审模型附件放在“算法代码资料包”，不重复放入环境镜像包；见[离线部署步骤](../deployment/docker/SPLIT_DELIVERY.md)。2026-11-14仅更release已完成本机限定验收，原环境未重导；[当前版本登记](../deployment/docker/DELIVERY_VERSIONS.json)指向新release。旧包和原模型附件来源保留，后续修改不回写封存包。
容器部署必须在API可见的挂载路径重新准备请求：例如宿主`/srv/dsnnml/data`映射到容器`/data`，则准备器生成`/data/samples-001`内的请求。
宿主curl读取宿主JSON文件路径，JSON里的ArtifactRef使用容器`/data/...`路径；不要把Windows URI或宿主目录直接提交给容器。
API将数据目录只读挂载，准备器用独立、受控的可写过程创建新子目录；不要在只读镜像的`/opt/dsnnml/sample_data`里直接改写数据。
只读检查不训练；生成模型附件会运行最小训练／拟合，必须显式执行。模型卡的历史Run ID不等于当前服务来源资格。

本次按“先交付收尾、再Linux TPE”推进。旧合成模型附件复用其原始来源，不因更新资料重新训练；本批新release已重新物化请求、核对18份生产请求与5份仅预检请求并执行选定HTTP/gRPC验收。现有TPE样例不因放进Linux镜像就获得运行资格：目前仍受Windows监督门禁限制，Linux完整生命周期及CPU/HTTP验收通过后才同步能力声明和对应可执行示例。内部进程探针不是用户可提交的Linux生产单。

Linux开发中的凭据绑定与恢复规则、根Run重启查询示例、暂未开放时的HTTP错误及禁止自动降级重训要求，见[样例操作流程](WORKFLOWS.md#tpe搜索的平台与恢复边界)。内部恢复验收复用最小CNN合成输入；原监督进程现场产生正式凭据，不新增伪造来源或预先签发恢复凭据的数据包。现阶段公开Linux提交/重试仍关闭。

## P1操作工作流

新增[操作指南](WORKFLOWS.md)：设计组件、新训练、继承权重、失败重试、仅交付恢复和维护者计划停机。
已有准备命令会生成`operation_workflows.json`、`WORKFLOWS.md`及两份CNN／FieldSurrogate候选数据和请求，
不自动执行任务。基础目录仍为18张生产单、5份预检请求，来源依赖仍须在目标服务真实建立。
生成的候选数据只对合成标签增加0.01，不能作为业务精度或独立保留集证据。
最新Windows、Linux各16项样例合同／CPU验收通过，包含两条真实父模型→候选HTTP链、搬迁重准备、样例ZIP收录及缺少安装登记时的源码身份说明。原15项分批结果保留，不与最新结果相加。
旧21模型包不包含这批新工作流，不能沿用旧包摘要宣称已更新；这些模型附件仍保留原始摘要。本批按用户后续授权已生成新release并复用原环境，未重建完整模型附件；不再沿用此前“P1后待确认生成包”的历史状态。

## 保留的便携模型交付（历史生成，非本批重建）

本机 Python 3.8 CPU 已通过统一预检和生产 HTTP 处理器生成 **21 个真实交付模型**：18 张基础订单，加 CNN→LSTM 1D/2D/3D 三条来源依赖工作流；覆盖 17 个生产组件条目。所有 ONNX 经过结构检查，bundle 经过归档/清单检查。独立验证 ZIP 的 144 个文件大小和 SHA-256，运行前后源码快照一致。不能据此声称所有训练模式、搜索、恢复、分析和 GPU 变体已覆盖。

生成命令（会运行最小 CPU 训练，不监听公网端口；输出目录必须不存在）：

```powershell
$py = ".\.venv38\Scripts\python.exe"
& $py -m scripts.build_sample_delivery --output-dir .artifact-work\sample-models-01
# 只生成指定基础模型：
& $py -m scripts.build_sample_delivery --output-dir .artifact-work\sample-rbf-01 --sample minimal_rbf_reconstruction/production_order.local.json
```

向用户交付 **sample-delivery.zip**，不要把整个构建目录交付出去。ZIP 内含 `data/`、`models/`、`README.txt` 和 `delivery-manifest.json`；清单记录生成源码摘要、组件、模型卡和文件摘要。`_runs/` 留在生成端用于诊断，ZIP 不含 Run 数据库、检查点或停止凭据。失败保留 `failure-report.json` 和部分结果，不标记完整交付；重新运行须换新目录。

准备环境可以是依赖齐全的源码目录，不要求为了读取版本而安装DSNNML。清单的`implementation.source_version`记录加载源码声明的版本，`files`记录实际源码摘要；找不到安装登记时`distribution_version=null`、`distribution_metadata_available=false`。即使存在安装版本，也不据此证明已安装包与加载源码一致：`installed_distribution_matches_loaded_source_verified=false`。交付身份应核对文件摘要，不能只比较版本字符串。

解压换目录后，必须在算法服务可访问的位置重新准备请求，不能直接提交包含旧绝对 URI 的 JSON：

```powershell
& $py -m scripts.prepare_sample_data --source C:\unpacked\data --output-dir C:\prepared\samples
```

重准备会校验原始摘要并保留三条 CNN 来源工作流。模型卡中的 Run ID 和本机路径仅供溯源，不能作为目标服务中的父 Run/恢复资格；来源工作流要在目标服务先真实创建父 Run。ONNX 走 ONNX 推理，bundle 按各自清单和执行器使用，不能统一当成 ONNX。生成成功不等于所有模型在目标 Linux 上已完成推理验收。

本次回执：`.artifact-work/delivery-samples-eff0e52e/verification.json`；样例 ZIP SHA-256：`d6ff111e27f7b04751c7177cd597d9745f14a955527cd1117219ff4ff51a3cf3`。这是当前工作区生成结果，不计入冻结候选的 CPU/GPU 用例数量。后续 CPU 镜像已在断网 Linux 容器中再次成功生成全部 21 模型，GPU 镜像通过 10 个显式 CUDA 订单和 3 个 CPU-only 拒绝场景；离线导入运行的本机结果与镜像身份见 [Docker 交付说明](../deployment/docker/README.md)。目标 Ubuntu/GPU 和其余操作工作流仍待验，不把 CPU 来源链样例扩为 GPU 支持。

## 1. 先准备本机请求，不要直接复制旧路径

仓库中的 `production_order*.json` 是参考模板，内有历史绝对位置；旧测试和本机脚本仍有引用。**不直接提交模板**，统一由下方准备器校验摘要并重建服务端可读的 URI 与幂等键。原有二进制数据不改写；POD 专用输入和匹配的二维 CNN 时序样本在新包中生成。

使用已安装项目锁定依赖的 Python 3.8，在仓库根目录执行：

```powershell
$py = ".\.venv38\Scripts\python.exe"
# 只读：原始摘要、数据合同、请求 Schema、生产图编译；不训练、不监听端口。
& $py -m scripts.prepare_sample_data --check

# 生成新的本机联调包；目标目录必须不存在，不覆盖原样本。
& $py -m scripts.prepare_sample_data --output-dir .artifact-work\sample-current-01
```

输出包含原始数据的逐字节副本、本机生产请求、`graph-validation.*.json`、
`dataset-validation.*.json`、自定义 CNN 的 `component-validation.*.json` 和
`sample_catalog.json`（组件、报告、告警、执行形状、请求位置及 CNN→LSTM 来源配对）。
`--check` 只核对仓库已存文件，不生成数据；`--output-dir` 还生成两类 POD 专用输入和二维时序输入。
POD 投影生成时计算一个两状态投影包的真实身份用于绑定参考轨迹，不训练、不推进、不注册该包。

准备器先校验原摘要，遇到篡改不会通过“重算摘要”掩盖问题；不下载远程文件、不修改来源、不启动训练。
生成目录已经存在时拒绝执行；中途失败保留部分目录供检查，下次换新目录。
幂等键基于完整物化请求生成：相同请求重复提交应复用原任务；更改参数后应由后端生成新的请求键。

`sample_catalog.json.training_executed=false` 表示准备器没执行训练，**不是**训练验收结果。
预检通过仍需业务方确认变量、单位、采样间隔、坐标顺序、数据来源和切分独立性。
历史 `validation_report.json` 只代表生成当时的结果；使用新包或当前 API 重新预检。

## 2. 生产样例目录

统一准备包生成 **18 份生产请求和 5 份仅数据预检请求**，覆盖全部 17 个生产目录条目的基础示例及 18 类数据合同；另有 1D/2D/3D 三条来源依赖工作流，不计为静态生产订单。覆盖组件不等于覆盖其所有架构、恢复、微调、搜索或部署组合。

就下表中已保存静态生产模板的目录而言，仓库提供 13 组合成数据和 16 张生产模板；准备器另生成 PODProjection、PODIdentification 两份请求，因此完整准备包为 18 份。两种统计口径不是同一集合，不能把仅预检请求或来源依赖工作流再加为静态生产单。

| 数据组 | 生产单数 | 数据合同与直接覆盖 | 交付 |
|---|---:|---|---|
| `minimal_lstm_blackbox` | 1 | `timeseries-supervised-v1`；独立 LSTM | 单步 ONNX |
| `minimal_field_chain` | 1 | `annulus-field-pairs-v1`；POD → GNN + PINN → PODDecoder | 完整场 ONNX |
| `minimal_field_surrogate` | 1 | `temporal-field-surrogate-v1`；固定 FieldSurrogate（内部 POD+LSTM+RBF） | ONNX |
| `minimal_reduction_rom` | 4 | `field-snapshots-v1` / `continuous-lti-v1`；POD、DMD、Krylov、平衡截断 | bundle |
| `minimal_pod_projection`（生成） | 1 | 连续 A/B/C/D、固定基底及均值、绑定真实投影包身份的独立参考轨迹 | bundle |
| `minimal_pod_identification`（生成） | 1 | 固定基底及均值、分组互斥的完整训练/验收轨迹 | bundle |
| `minimal_rbf_reconstruction` | 1 | `rbf-interpolation-v1`；独立 RBFLifter | ONNX |
| `minimal_transformer_anomaly` | 1 | `window-anomaly-v1`；离线整窗 Transformer 异常检测 | 整窗 ONNX |
| `minimal_cnn_field` | 1 | `grid-supervised-v1`；预置 Conv2d，24/8/8 个网格 | 目标向量 ONNX |
| `minimal_cnn_1d` | 1 | 同上；保存的自定义 Conv1d，9/5/5 个网格 | 目标向量 ONNX |
| `minimal_cnn_3d` | 1 | 同上；保存的自定义 Conv3d，9/5/5 个网格 | 目标向量 ONNX |
| `minimal_same_grid_temporal` | 1 | `same-grid-temporal-v1`；POD → LSTM → PODDecoder 分阶段组合 | 一步物理场 ONNX |
| `minimal_joint_temporal` | 1 | 同上；固定 JointTemporalField 联合组合 | 一步物理场 ONNX |
| `minimal_sac_simulation` | 1 | `offline-control-v1`；SAC 离线模拟环境 | 确定性策略 ONNX |
| `minimal_modal_compensation` | 1 | `modal-supervision-npz-v1`；固定 POD 基底的高阶系数补偿 | 系数 ONNX |

不要将 `field-surrogate-staged-v1` 图 ID 当成组件。FieldSurrogate、JointTemporalField 在产品层归为固定组合模板；
保留其执行器名称不表示允许任意 DAG 联合训练。CNN 的内部层设计与组件间组合也是两个层次。

### 仅预检样例：不能直接当生产单提交

生成包中的 5 份数据预检请求如下；合同以[数据目录](../contracts/dataset-contracts.json)为准：

| 位置 | 用途与限制 |
|---|---|
| `minimal_cnn_temporal/validation_request.json` | 历史 3×4 数据预检样例，不可与包内 8×8 父 CNN 配对 |
| `minimal_cnn_temporal_2d/validation_request.json`（生成） | 8×8、18 帧；与 `minimal_cnn_field` 的网格和输入顺序匹配 |
| `minimal_cnn_1d/temporal_validation.json` | 同合同的一维数据预检，不含已训练 CNN 来源身份 |
| `minimal_cnn_3d/temporal_validation.json` | 同合同的三维数据预检，不含已训练 CNN 来源身份 |
| `minimal_anomaly_search/validation_request.json` | `window-anomaly-search-v1`；独立训练/选优验证/阈值校准/带标签测试；未提供搜索计划，须保留告警 |

**冻结 CNN→LSTM（第五条固定组合）**：在 `sample_catalog.json.source_dependent_workflows` 选择 1D/2D/3D，提交对应 `parent_order` 并等待成功。用同服务实际 Run ID 和目录指定的 `source_validation_request` 调用 `POST /jobs/{job_id}/cnn-temporal-source/validate`，用 `cnn-temporal-lstm-definition-request.json` 校验 LSTM 定义。随后用[请求生成器](../examples/cnn_temporal_preflight/README.md#已保存lstm生成完整请求graph-02c)输入原请求、实际来源预检响应及响应中的 `definition`，生成完整生产单。再调用 `POST /production-orders/validate`，通过后才提交并下载 ONNX。不能手写父模型身份。
异常搜索需按当前专用接口的计划与门禁接入；此处不伪造搜索订单。双目标TPE已接独立默认关闭的公开入口，使用[请求包生成器](../examples/api_integration/README.md)生成完整`tpe-multi-order.json`，复用现有CNN合成数据并重新计算实文件摘要。公开提交/恢复本期专项及多代链已验收，见[当前合同](../design/CNN_TPE多目标合同.md)及[实际报告](../design/算法服务演进计划.md)；Linux平台跳过不宣称数值链通过。不能因为样本可以预检就向普通生产接口添加多目标字段，不能把生成请求或示例编译通过当实际训练通过。

## 3. 后端调用示例

以下为已物化的一维 CNN 请求。算法服务必须能读取生成包路径；若服务在容器或另一台机器，需在服务端映射位置重新准备，
不能直接使用浏览器客户端路径。认证、业务授权、对象存储及数据版本数据库由外部后端维护。

```powershell
$base = "http://127.0.0.1:8000"
$group = ".artifact-work\sample-current-01\minimal_cnn_1d"
$definition = Get-Content "$group\component-validation.production_order.cnn.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/component-definitions/validate" -ContentType "application/json" -Body $definition

$graph = Get-Content "$group\graph-validation.production_order.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/model-graphs/validate" -ContentType "application/json" -Body $graph

$data = Get-Content "$group\dataset-validation.production_order.cnn.training_data.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/datasets/validate" -ContentType "application/json" -Body $data

# 只有检查 valid / production_ready 和告警、确认资源及用户意图后再执行：
$order = Get-Content "$group\production_order.json" -Raw
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType "application/json" -Body $order
if (-not $preview.submission_ready) { throw '整单未通过预检，查看响应中的原因' }
$run = Invoke-RestMethod -Method Post -Uri "$base/production-orders" -ContentType "application/json" -Body $order
Invoke-RestMethod -Uri "$base/jobs/$($run.job_id)"
```

提交会真正训练。按后端策略轮询（建议2～5秒，错误退避），到终态停止；成功后读取 `/jobs/{id}/card`、
下载 `/model` 或 `/bundle`，失败先读错误，不把错误JSON保存成模型。
完整状态、错误、取消、重训与恢复区别见 [API总规范](../design/API接入总规范.md)。
前端负责选择与展示，不能自行宣布数据可信、模型合格或策略允许控制真实设备。

失败恢复操作样例已补充在 [CNN时序组合](minimal_cnn_temporal/README.md#组合训练失败后的恢复联调)
与 [FieldSurrogate](minimal_field_surrogate/README.md#失败后的恢复联调)。两者均先预检再调用
既有 `retry`，保留来源、数据和检查点；不分发可复制的停止凭据，不把历史模型包当作
目标环境可恢复的 Run。这些说明不改变基础订单数量，也不代表其余组件的全部操作已覆盖。

## 4. 验证与生成的副作用

| 操作 | 是否训练/启动执行 |
|---|---|
| `scripts.prepare_sample_data --check` | 否；读样本、计算摘要、运行本地预检，可能使用系统临时文件 |
| `scripts.prepare_sample_data --output-dir NEW_DIR` | 不创建 Run、不训练；复制/生成输入、计算小型投影身份并生成请求和报告 |
| `generate_*dataset.py` / 本批新样例生成器 | 生成合成数据，不等于提交；旧生成器部分会覆盖同名文件，务必使用新目录 |
| `verify_minimal_*.py` | 是；真实训练/拟合、评估、导出，部分启动专用回环 HTTP 服务 |
| `run_pod_projection_example` / `run_pod_identification_example` | 是；构建/评估及生产 Run，不是纯数据生成 |
| 在线观测/漂移动态示例 | 可能生成模型、CPU推理和子进程；按各脚本说明，不按名称猜副作用 |

下列旧验证入口会实际运行。使用时优先传入新包中的请求/目录（参数见各脚本 `--help`）；当前统一回归见 `tests/deployment/test_sample_data_pack_cpu.py`，它在临时目录运行，不产生可登记的长期制品。

```powershell
& $py scripts\verify_minimal_lstm_dataset.py
& $py scripts\verify_minimal_field_dataset.py
& $py scripts\verify_minimal_field_surrogate_dataset.py
& $py scripts\verify_minimal_reduction_rom_datasets.py
& $py scripts\verify_minimal_rbf_dataset.py
& $py scripts\verify_minimal_anomaly_dataset.py
& $py scripts\verify_minimal_cnn_dataset.py
& $py scripts\verify_minimal_same_grid_temporal_dataset.py
& $py scripts\verify_minimal_joint_temporal_dataset.py
& $py scripts\verify_minimal_sac_simulation_dataset.py
```

一维/三维 CNN 可复用 `verify_minimal_cnn_dataset.py --request <新包中production_order.json> --device cpu`；
模态补偿使用本目录请求和通用 API。新样例与变更请求的实际 CPU 验收见
[历史更新与验收记录（2026-10-24）](更新记录_20261024.md)，不把旧通过记录冒充本轮验证。

## 5. 候选、投影/辨识与非训练示例

- LSTM/GNN/Transformer 候选数据：对应生成器支持 `--include-candidate --output-dir NEW_DIR`；
  新增训练、旧场景评估、新场景评估分别固定摘要。先成功训练父模型，再使用候选专用请求；
  不把候选请求当新训练生产单，旧生成器会覆盖同名文件，需自行选择新目录。
- PODProjection：`python -m scripts.run_pod_projection_example --output-dir NEW_DIR`，
  见[固定配方](../contracts/examples/pod-projection-recipe.json)，实际执行 CPU 构建/评估/Run。
- PODIdentification：`python -m scripts.run_pod_identification_example --output-dir NEW_DIR`，
  见[固定配方](../contracts/examples/pod-identification-recipe.json)，实际执行 CPU 辨识/验收/Run。
- [耦合样例](coupling_api/README.md)：四个同步 API 案例，不是训练订单，不创建 Job。
- 在线观测：`python -m scripts.run_online_observation_example --output-dir NEW_DIR`，
  创建极小 ONNX 并 CPU 推理；不训练，报告的来源认证限制仍保留。

需要重建五数组异常搜索、CNN 1D/3D 或历史 3×4 网格时序时，可分别使用
`scripts.generate_anomaly_search_sample`、`scripts.generate_cnn_nd_samples`、
`scripts.generate_cnn_temporal_sample` 在新目录重建；具体参数见子目录说明。
仅保证指定生成逻辑下的数值可复现，不把不同依赖版本的压缩文件字节一致当作通用承诺。

## 6. 本次实际验证（2026-11-10）

Windows / Python 3.8：18 份生产订单实际完成，成功读取模型卡并检查 ONNX 或 ZIP；
1D、2D、3D 三条冻结 CNN→LSTM 使用真实成功父 Run，通过来源预检、完整订单预检与实际交付。
首轮 CNN 组合因复用了带顶层 `contract_id` 的数据预检请求而被拒绝；
准备器现在单独输出 `cnn-source-validation.json`，修正后三条复验通过。
准备包测试另有 7 项通过，覆盖目录/合同、原始摘要、只读 HTTP 与不覆盖已有目录。
仅在独立联调目录产出制品；未覆盖历史数据、模型或 Run，不据此授予冻结候选、Linux/GPU 或生产资格。

数据契约与外部数据库要求见 [数据对接规范](../design/数据集与数据库对接规范.md)，
任务分工见 [外部团队任务清单](../design/外部团队任务与验收清单.md)。
