# CNN 规则网格回归接入指南

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

CNN-ND：自定义组件支持Conv1d/2d/3d，六数组数据与物理展平布局按维度变化，详见[多维接入指南](CNN多维卷积接入指南.md)。
本页预置CNN和已有二维样例保持原行为。新1D/3D未验证GPU/FMU/生产容量，不因共用执行形状而宣称验收通过。

2026-09-23 B4-CNN-1：新增可选 `component_definition` 接通受控自定义CNN结构及独立组件身份，
见[自定义组件指南](CNN自定义组件接入指南.md)。与顶层 channels/kernel_size 互斥；省略时沿用本指南的预置结构。
自定义架构的固定定义调参与完整定义列表搜索见[HPO接入](CNN自定义架构HPO接入指南.md)。
下述“无Dropout/隐藏FC”仅指预置构造器，不限制新合同明确开放的隐藏头。

当前源码支持受控 `hpo` 搜索对象，候选只用验证集选优、最终模型才评估测试集；
已支持直接失败来源的可信账本、完整候选及已验证内部进度恢复，累计预算不重置。
硬中断缺少可信终态账本仍拒绝，不沿用首版“不支持任何续跑”的旧结论。
参数、预算、事件与分工见 [自动调参指南](CNN自动调参接入指南.md)。

2026-09-23 补充：[真实层序、张量、参数键和缓冲映射](CNN真实结构与参数映射.md)。
实际为重复 Conv2d→BN→ReLU、全局平均池化、flatten(1)、单 Linear，无 Dropout/隐藏FC。
基础执行器输出 ONNX；外层可选受控无状态 FMU，须符合实际维度/依赖/交付条件，
见 [四条主线接入说明](算法演进四条主线接入说明.md)，不能笼统承诺所有 CNN 可导出 FMU。

## 1. 给用户的解释

CNN 接收一张或多通道二维规则网格，例如同一截面上按固定顺序排列的压力、温度场，
预测与该样本对应的一个或多个监督目标值。每张生产单训练并交付一个模型版本。

本轮使用已有 `CNNFieldEncoder` 的卷积编码器和回归头，生产配方为
`cnn-grid-regression-v1`，执行形状为 `grid_regression`。它不是新的组件，也不与
`field-surrogate-staged-v1` 的 POD/GNN/Decoder 链混用。

当前输出是目标向量，不是每个网格点的稠密场。算法库 `encode()` 特征接口仍保留，
但 CNN 特征与 GNN 等其它组件的生产组合、PINN 附加、joint 训练尚未开放。
是否适合真实业务，要由业务目标、空间分辨率和独立测试数据决定。

## 2. 数据方需要交付什么

一个不可变 NPZ 文件，`contract_id=grid-supervised-v1`，仅包含下列六个数组：

| 数组 | 形状 | 用途 |
|---|---|---|
| `train_grids` | `(N_train,C,H,W)` | 拟合输入统计量并训练网络 |
| `train_targets` | `(N_train,K)` | 拟合输出统计量并提供监督目标 |
| `validation_grids` | `(N_validation,C,H,W)` | 每个 epoch 验证 |
| `validation_targets` | `(N_validation,K)` | 选择验证损失最小的 epoch |
| `test_grids` | `(N_test,C,H,W)` | 最终交付模型评估 |
| `test_targets` | `(N_test,K)` | 最终物理量指标参考值 |

每个集合至少 2 个样本；`C,K>=1`，`H,W>=2`。三个集合的 `C/H/W/K` 必须一致，
网格与目标按样本逐行对应。数值须为可安全转换为 float32 的有限实数，推荐原生 float32。
禁止 object、布尔、复数、NaN/Inf、重复成员或额外成员。NPY 成员支持 1.0/2.0 头部格式。

读取器仍限制六个未压缩 NPY 成员合计不超过 **256 MiB**，并在读取前检查头部声明尺寸
与实际成员字节数。0.1.6 起预检和训练使用分块解压、只读内存映射、分块校验与两遍归一化统计。
输入文件不修改，C/Fortran 存储顺序保持同一逻辑轴含义，交付输入仍按 NCHW C-order 展平。

临时磁盘须容纳六个原始 NPY；非原生 float32 或非 C-order 数组还需对应的 float32 副本。
预检使用系统临时目录，训练使用当前 Run 下的 `cnn-data-*` 子目录。正常退出、异常和协作取消
关闭映射后清理本次临时文件；硬终止遗留文件按算法任务保留策略处理，不由外部后端删除。
磁盘不足拒绝读取；磁盘检查不是并发配额预留。

256 MiB 不是训练 RSS 或 GPU 显存上限。OS 映射页、网络激活、batch_size、训练随机索引及
最终测试批次仍占用内存，生产方须控制并发和配额。0.1.7 起测试指标不再汇总完整预测/目标矩阵，
只保留每个输出变量的累计量；这不表示训练全流程恒定内存。推荐数据方输出原生 float32/C-order，减少临时转换副本。

数据方必须另行冻结：输入通道名及顺序、目标名及顺序、单位、网格朝向/坐标含义、样本来源、
三集合划分方法和关联试验。来源相关的同一次试验、同一工况轨迹或重复观测不能跨集合泄漏。
数组结构校验不能证明监督目标正确、单位正确或集合独立，平台须保留人工/规则审查证据。
算法不自动重采样、插值、补网格、重排通道或重新切分。

## 3. 配方参数与训练语义

必填参数：

- `input_variables`：长度为 C，固定输入通道顺序；
- `output_variables`：长度为 K，固定目标顺序；
- `grid_height`、`grid_width`：分别等于 H、W。

变量名必须非空，同一列表内不得重复。`in_channels/n_outputs` 从以上参数推导，
不要再次提交容易冲突的重复配置。

可选默认值：`channels=[16,32]`、`kernel_size=3`、`epochs=20`、`batch_size=16`、
`lr=0.001`、`seed=42`。参数的最新类型和限制读取组件目录的 `parameter_schema`。
训练参数属于配方快照，不接受运行级 `overrides`（包括空对象）；修改参数需要创建新的生产单。
图必须是单个可训练 CNN 节点，`training_mode=staged`，输入 `training_data`，输出 `predictions`。

训练采用 Adam、分批监督回归。输入按通道在训练样本和空间轴上统计均值/标准差，
目标按训练样本轴统计每个目标的均值/标准差。验证集只选择最优 epoch，测试集只用于最终评估。
归一化、CNN 和输出反归一化一起导出，后端不得二次归一化。
最终指标来自 CPU ONNX Runtime 的实际测试输出，按既有回归定义使用 float64 累积，
避免较大物理量的误差平方在 float32 内溢出；MAPE 保存为比例，不是百分数数值。
0.1.7 分批累计 SSE、绝对误差、MAPE、最大误差和目标平方和；R² 用中心矩合并避免大均值下
`sum(y²)-sum(y)²/N` 的相消误差。对外采用`regression-evaluation-v2`：误差按`per_variable`逐变量展示/验收；
原始RMSE、MAE、最大误差与整体relative_l2等汇总位于`diagnostics.raw_aggregate`，不作为跨单位综合评分。
具备逐变量结果时summary中的R²/MAPE为等权宏平均，仍不是业务综合分数；R²/MAPE验收须核对metric_validity。
R²按1-SSE/SST计算、不加固定epsilon；relative_l2诊断的分母仍至少1e-12。浮点归约可能有舍入差异。
指标累计失败或期间取消仍保留最终 epoch，重试可以只重新评估/交付，不重复训练。

支持 CPU/CUDA 训练及独立节点进程。0.1.5 起 `training.resume_supported=true`，按完整
epoch 续训；`cnn/cnn_field.pt` 仍是 `inference_snapshot`，其中的 `resume_supported=false`
指该交付文件本身不能续训，并不否定训练运行的恢复能力。
取消、事件、产物隔离及 succeeded-only 下载沿用现有服务机制。不可拆分的卷积/导出调用
只能在返回后响应协作取消，硬超时需要按现有部署方式启用进程隔离。
交付文件先暂存并校验，再提交；正常取消或提交失败会恢复已有文件。若文件系统故障连回滚也阻止，
服务保留恢复目录及 `recovery.json` 供算法运维处理，不由外部后端清理。此时 Run 失败且不可下载。

### 3.1 续训与重试规则

- 不新增续训端点或检查点路径参数。失败 Run 使用既有 `POST /jobs/{job_id}/retry`；
  已取消 Run 不能直接 retry，如需继续则提交相同数据和配置的新生产单。
- 显式失败retry仅允许当前Run或直接重试来源，缺失/损坏/身份不符必须拒绝，
  不回退到全局索引其它候选，也不自动从头训练。无显式来源的新建普通订单保持原有
  本Run/全局兼容候选运行策略；需确保从头训练时选择fresh/retrain。
  检查点目录与SQLite索引均由算法服务维护，不由前后端提供检查点路径。
- 每个完整 epoch 保存当前权重（含 BatchNorm 状态）、Adam 状态、验证集最优权重、损失历史、
  训练归一化量、数据打乱随机状态和 CPU/所选 CUDA 随机状态。未完成的 epoch 会重做。
- 实际 NPZ 字节、参数、节点身份及执行版本必须匹配，设备类型和 CUDA 索引也必须相同。
  `epochs` 是总轮数，不是追加轮数；retry不能修改它、batch_size、学习率、数据或设备。
  来源不兼容时严格拒绝；修改方案并从头训练须创建新单或显式retrain。
  不承诺跨硬件、驱动或依赖版本逐位一致。
- 0.1.6 的分块统计改变浮点归约顺序，CNN 执行契约升至 3.0、训练契约升至
  `cnn-grid-epoch-v2`；旧版本的阶段缓存和epoch状态不复用。
  这是历史契约变更说明，不授权显式retry在不兼容时自动重训。
  新版本内部仍保持完整 epoch 中断/恢复一致性，不新增请求字段或修改数据合同。
- 0.1.7 只改变最终指标累计方式，没有改变训练过程和契约版本；0.1.6 的兼容断点与缓存仍可复用。
- 已完成所有训练轮数后若导出、阶段清单、模型卡或成功状态持久化失败，保留最后完整 epoch。
  重试可直接重新生成交付物；恢复副本先保存到当前 Run，避免连续重试丢失来源。
- 最终成功状态持久化后才清理本 Run 的 CNN 训练检查点。清理失败只记录告警，不反转成功；
  不删除来源 Run 或其它组件的状态。全局保留清理沿用现有显式启用策略。
- 损坏或不兼容状态不能当作恢复成功，模型卡和运行摘要记录实际结果：
  `resumed_from_epoch`、`resume_status`、`resume_source_job_id`。显式retry恢复未命中或状态
  校验失败时Run失败；仅无显式来源的新建普通订单保留原初始化/回退策略。
  原子文件替换用于进程中断恢复，不承诺整机断电后的绝对持久性。

外部团队调用示例：先`POST /jobs/{failed_job_id}/retry/validate`，再以相同请求体
`{"idempotency_key":"cnn-retry-001","reason":"修复故障后恢复"}`调用
`POST /jobs/{failed_job_id}/retry`。202只表示受理；取得响应中的新`job_id`后轮询
`GET /jobs/{job_id}`。普通CNN深层训练状态在执行器复验，预检不保证恢复成功；
损坏来源可使新Run失败且模型不可下载，前端必须显示原因，不能自动转成重训。
用户明确选择从头训练时调用`POST /jobs/{failed_job_id}/retrain`，请求体`{}`可复制
原配置建立独立fresh订单，不继承旧权重、进度或评估结论。详细异步边界见
[算法服务接口说明](../dsnnml/service/README.md#55-cnn-规则网格监督回归)。

### 3.2 0.1.9 可选完整 batch 恢复

在 CNN 节点 `parameters` 中设置 `checkpoint_interval_batches=N`（正整数），每 N 个完整
Adam 更新保存一次，且每轮最后一个 batch 必存；省略或 0 保持原完整 epoch 策略。
该参数属于配方，不是运行级 overrides。默认生产并发、数据合同、端口、HTTP 路径均不变。

新增训练契约 `cnn-grid-batch-v1`：保存本轮样本排列及排列前后随机状态、已消费行数、
累计加权训练损失、当前/历史最佳权重、BatchNorm、Adam、CPU/所选 CUDA 随机状态。
第一轮尚未验证时允许“0 个完整 epoch + 若干完整 batch”，不虚构最佳验证模型。
当前Run有效进度与显式失败来源分别核验；显式retry不借全局索引替代来源，新Run先保存自己的恢复副本。普通新订单的既有索引策略不由此改变。

验证中断会重做验证，但不重复已保存的训练更新；导出中断复用最终完整训练状态。
未保存更新可能重做：间隔 N 最多回退至上一个保存点，不承诺算子中间恢复或断电持久性。
显式retry遇到损坏游标、排列、随机状态、优化器步数或不兼容数据/参数/设备时拒绝恢复，不自动重新训练；从头训练须用户明确选择fresh/retrain。

启用此策略使用显式排列，与旧 DataLoader 策略隔离，不承诺与 epoch 策略逐位相同；
保持策略不变时检验“不中断与恢复”的一致性。CUDA batch 策略在训练范围内设置确定性
cuDNN 卷积、关闭 benchmark，结束/异常后恢复原设置，默认 epoch 策略不改变。
该选择可能降低速度，不承诺跨 CPU/GPU、驱动/依赖版本逐位一致。

模型卡、摘要及 run_start 增加 `resumed_from_batch`，仅在该策略启用时出现：
`resumed_from_epoch=0,resumed_from_batch=1` 表示第一轮已完成一个 batch，不是恢复未命中。
结合 `resume_status/resume_source_job_id/resume_granularity=completed_batch` 判断，
前端不要仅依据 `resumed_from_epoch>0`。本轮中断后的精确游标属于内部检查点，不新增业务表。

写入完整权重/Adam 和 O(N_train) 排列会增加磁盘 I/O；不建议未经测量就每 batch 保存。
本策略当前只用于独立 CNN，不扩大到同网格 LSTM 或任意联合训练。

## 4. 外部后端的工作

1. 扩展受控数据契约枚举，按 `dataset-version.schema.json` 保存规则网格版本和形状元数据。
   业务数据库及对象存储仍由外部团队维护，不新增或访问算法检查点表。
2. 将不可变文件物化到算法实例可读的本地路径，生成带版本、SHA-256、
   `metadata.contract_id` 和 `metadata.variable_units` 的 ArtifactRef。
3. 调用 `POST /datasets/validate`，传入实际四项绑定参数；核对摘要，保存完整报告和告警审查证据。
   同时调用 `POST /model-graphs/validate`；`valid=true` 与 `production_ready=true` 都不代表工程精度已通过。
4. 将ArtifactRef绑定到`<node_id>.training_data`，将同一完整订单交`POST /production-orders/validate`，确认`valid=true`及`submission_ready=true`、处理告警后，按用户意图通过`POST /production-orders`提交。
   可选 `device=cpu|gpu|cuda|cuda:N`，本形状只允许 ONNX 交付，无需 `config_path`。
5. 使用 SSE 或权威状态快照跟踪 Run；成功后获取 `/card`、`/model`，归档制品并记录血缘。
   `delivery_type=grid_regression_model`，不归类为异常检测器或实时 FMU。
6. 用户批准的 v2 验收需至少一个必选端到端指标，例如 R²；RMSE/MAE/最大误差按
   `scope=output.<目标名>` 和该目标的单位填写。混合量纲的宏平均 RMSE 不宜作为统一工程阈值。
7. 保存重试 Run 与来源 Run 映射，并归档实际恢复摘要；不要访问、上传或清理内部检查点。
   新订单若相同身份命中历史状态，也应展示算法返回的真实来源，而不是自行猜测。

仍未新增 HTTP `/predict`。推理使用现有 `InferenceEngine` 或 gRPC `Predict`：

```text
grids:       float32 (B, C*H*W) -> predictions: float32 (B, K)
flatten:     NCHW 的 C-order，W 最快、H 次之、通道最后推进
input:       原始物理量，已固定的通道/网格方向
output:      output_variables 顺序的原始物理量目标
dynamic:     仅 B 可变；C/H/W/K 固定
```

例如 NumPy 输入为 `grids.reshape(len(grids), -1)`，前提是原始轴语义已为 `(N,C,H,W)`。
不得把 NHWC 直接 reshape 作为同一个输入。

## 5. 外部前端的工作

- 从能力目录展示“CNN 规则网格回归”，展示所选节点契约和必填四项绑定参数；不硬编码端口。
- 数据预览展示 C/H/W、目标数 K、train/validation/test 样本数、通道/目标顺序与单位。
  说明规则网格输入和目标向量输出，不显示为稠密场重建。
- 模型详情展示训练/验证损失、best_epoch、独立测试逐目标指标、实际设备和 ONNX 下载能力。
- 根据 `resumed_from_epoch/resume_status/resume_source_job_id` 展示实际续训结果。
  提交重试不等于恢复成功；显式retry来源无效显示恢复失败，不显示或自动发起重新训练。完整batch恢复还须读取resumed_from_batch，0epoch/1batch也是有效恢复。最终推理权重文件不能作为恢复证据。
- 模拟数据持续标记为演示；空验收标准保持 `not_requested`、不可发布，不自动填宽松阈值。

以上均为接入要求；本仓库不实现或修改外部正式前端、业务后端。

## 6. 可复现模拟数据

样例位于 [minimal_cnn_field](../sample_data/minimal_cnn_field/README.md)：训练 24、验证 8、
测试 8，共 40 个样本，每个输入为 2×8×8 网格、输出为 2 个合成监督目标。
固定随机种子，并由生成器一并产出清单、预检报告和生产单快照。

```powershell
& .\.venv38\Scripts\python.exe -B scripts/generate_minimal_cnn_dataset.py --output-dir .artifact-work/cnn-guide-data-01
& .\.venv38\Scripts\python.exe -B scripts/verify_minimal_cnn_dataset.py --request .artifact-work/cnn-guide-data-01/production_order.local.json --transport http --device cpu
& .\.venv38\Scripts\python.exe -B scripts/verify_minimal_cnn_dataset.py --request .artifact-work/cnn-guide-data-01/production_order.local.json --transport http --device cuda:0
```

默认不传 `--transport http` 时走同一 API handler 的进程内客户端和独立节点；
HTTP 模式会创建仅监听回环地址的专属服务，通过真实 TCP 验证，再关闭本次服务及子进程。
CUDA 命令需要实例实际具备可用 CUDA。测试精度、耗时和成功结果均不能替代真实工程验收。

## 7. 后续顺序

可复现 batch 模拟验证（输出目录必须不存在，保留失败证据）：

```powershell
& .\.venv38\Scripts\python.exe -B scripts/verify_cnn_batch_recovery.py --output-dir .artifact-work/cnn-batch-example --device cpu
& .\.venv38\Scripts\python.exe -B scripts/verify_cnn_batch_recovery.py --output-dir .artifact-work/cnn-batch-cuda-example --device cuda:0
```

该脚本分别启动不中断、首 batch 后硬退出（预期退出码 73）和恢复的自有训练进程，比较
权重/历史/ONNX 字节，然后另外走真实 HTTP 完成预检、训练、模型卡和下载验证。
硬退出阶段是内部节点测试，不冒充 HTTP Worker 崩溃；API 重启/retry 另由故障注入回归覆盖。
需要独立模拟生产单时，生成器支持 `--checkpoint-interval-batches 1 --output-dir <新目录>`。
合成数据/阈值只用于开发验证，报告保持 `production_approved=false`。

`python scripts/verify_cnn_api_scheduling.py --max-workers 1` 验证默认单槽位，
`--max-workers 2 --device cuda:0` 验证自有 HTTP 测试实例的双槽位。每次提交两个不同随机种子的
独立生产单，默认各 20 epoch，检查独立 Run、node_process 和有效 ONNX；退出时关闭自己的服务。
运行状态区间的重叠不等同于 GPU 内核并行。多项训练压力测试不宜同时在开发机运行，
当前有一次并行回归期间的原生进程退出待排查，详见演进计划第 3.3 节。

诊断时可显式传入 `--diagnostic-dir .codex-tmp/cnn-diagnostic-001`。该目录必须不存在，
工具会创建并保留 `jobs/` 与 `report.json`，成功和失败都不自动删除证据；不传则维持自动清理。
目录仅用于本地排障，可能包含数据位置、参数、模型及订单信息，不上传公共仓库，也不供业务后端读取。
服务仍会正常关闭，保留的是文件而不是运行中的进程；不复用生产 Run 目录。

Windows 上可同时加 `--sample-resources`，在报告 `resources` 中记录自有 Job Object 的
提交内存峰值、累计用户态/内核态 CPU 秒数、活动/历史进程计数以及最近 600 个轮询采样点。
CPU 时间不是使用率，提交内存不是 RSS；即使指定 CUDA，也不表示已测量显存。
`resources.status` 非 `complete` 时工具非零退出，不把缺失统计当作零。
`final.active_processes=0` 只证明关闭前该组无活动进程，不证明 GPU 驱动资源完全释放。

Linux 同一开关使用 `/proc`，沿自有服务各线程的子进程关系发现后代，按 PID/启动时间校验身份。
报告是已观察范围的 RSS 采样总和与最后观察到的 CPU 时间，不能当作 Windows 提交内存或
完整生命周期 CPU 统计；短命进程、未被发现就失去父进程的子进程可能漏采，共享页也可能重复计数。
`final.observed_live_processes=0` 不代表严格证明整个进程树或显存已释放，详见演进计划第 3.5 节。

整卡显存使用独立工具 `python scripts/probe_gpu_memory.py --samples 60 --interval 0.5`。
需系统已有可调用的 `nvidia-smi`；不安装驱动，不修改显卡配置。可与上述 API 探针同时运行，
JSON 保留 UTC 查询起始时间和查询耗时，但两个工具不保证同步覆盖整个训练生命周期。
按 GPU UUID 标识，不能直接认定对应服务内 `cuda:0`；包含其它应用占用，不是本服务显存配额。
`status=partial` 表示有缺失读数，`failed` 表示查询/配置错误，两者均非零退出；不可用值为 null。
完整参数和证据口径见演进计划第 3.6 节。
无需分别启动工具时，可使用 `scripts/verify_cnn_capacity.py` 一次执行真实 HTTP 矩阵、
服务生命周期显存采样和可选阈值判定。操作、保护上限及证据保留见 [容量验证操作指南](CNN容量验证操作指南.md)。

新增 `python scripts/probe_cnn_capacity_matrix.py --device cpu`（或 `--device cuda:0`）
批量运行网格/batch/并发提交矩阵，输出各 Worker 的资源证据，失败后停止后续组。
该工具不改变生产配额，也不测实际 API 调度或整机同时峰值，参数及边界见演进计划第 3.2 节。

先用本规范收集真实网格/监督目标及独立测试集，确定目标单位与业务阈值，并验证目标机容量。
完整 epoch 续训、分块读取及分批指标已接通；目标机 RSS/显存和并发容量仍需继续验证。
可运行 `python scripts/probe_cnn_data_capacity.py` 比较独立进程中的整载对照路径与映射路径，
输出分配峰值、进程 RSS 高水位、临时磁盘和统计一致性。该探针只测 CPU 读取/统计，不训练模型，
不能代替目标 GPU 的显存、吞吐或并发验收。实测及下一步见 [算法服务演进计划](算法服务演进计划.md)。
`python scripts/probe_cnn_training_capacity.py --device cpu` 或 `--device cuda:0` 运行单个隔离
Worker 的完整模拟训练/导出/评估，输出 RSS 高水位、CUDA 分配/保留峰值和采样 Run 磁盘占用。
默认 48/12/12 个 2×32×32 样本、2 个 epoch、batch=8、CPU 线程数为 1；不是生产默认参数。
可用 `--grid-size`、`--batch-size` 改变模拟规模，仍受 256 MiB 数据合同限制。CUDA 不可用时失败，
不静默降为 CPU。默认超时 180 秒，探针退出后清理自己的临时数据，不访问生产任务。
若需要 CNN 特征接入 GNN、逐点场重建或物理约束，
需另定输出含义、图边数据和训练/验收方法，不能沿用当前目标向量接口偷偷改变语义。
