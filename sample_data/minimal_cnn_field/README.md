# 预置 Conv2d 最小全链路数据

2026-11-24 S3增量：本目录**原NPZ字节和数据合同不变**，维护者可上传到独立MinIO/S3的固定对象版本，登记完整ArtifactRef/大小并显式准备副本。请求沿用本目录生产单，仅替换`cnn.training_data.uri`为批准的`s3://reviewed-bucket/datasets/cnn.npz?versionId=ACTUAL_VERSION_ID`（示意，须替换），明确`initialization_policy:"fresh"`和本次独立幂等键；不要改写为未带版本的地址，也不向HTTP传凭据。本目录仍是预置二维CPU；自定义一/二/三维已分别完成限定S3验收，不将维度直接改在parameters顶层，也不据此放行组件组合。完整配置、API请求顺序、严格retry/fresh重训及实测边界见[S3输入指南](../../design/S3生产输入接入指南.md)。Windows/Linux及真实MinIO的最小验收不代表模型精度或生产批准。

更新：2026-10-24。先按[总入口](../README.md)生成新目录本机请求包；仓库JSON中的file URI是生成位置，不保证其它机器能直接读取。原NPZ字节与摘要保留。

## 数据与任务

独立 `CNNFieldEncoder` 规则网格全局向量回归：数据预检 → 生产提交 → 训练/验证选优 → 留出评估 → 模型卡和ONNX。
不做逐像素场重构、分割、POD解码或耦合计算。

| 切分 | 网格 | 目标 |
|---|---|---|
| 训练 | train_grids=(24,2,8,8) | train_targets=(24,2) |
| 验证 | validation_grids=(8,2,8,8) | validation_targets=(8,2) |
| 测试 | test_grids=(8,2,8,8) | test_targets=(8,2) |

`grid-supervised-v1` 精确六数组；轴序sample/channel/height/width，高=y、宽=x。通道依次为temperature(K)、pressure(Pa)，
目标为各自空间均值mean_temperature(K)、mean_pressure(Pa)。三组独立生成；训练拟合归一化，验证选择权重，测试不参与选优。

`production_order.local.json` 显式CPU、epochs=2、batch_size=8、channels=[4,8]、kernel_size=3、lr=0.001、seed=42。
`dataset_manifest.json` 为生成说明；旧 `validation_report.json` 是历史预检快照，新入口会重新校验，不据旧时间戳声称当前验证。

这是预置二维CNN示例，不限制服务只能Conv2d。保存结构定义的一维、三维样例见[Conv1d](../minimal_cnn_1d/README.md)、[Conv3d](../minimal_cnn_3d/README.md)。
内部架构设计与组件组合必须分开；本目录没有冻结CNN→LSTM组合来源。

## 准备、预检与实际训练

```powershell
# 只生成数据到新目录；旧生成器允许覆盖同名文件，不要使用已有数据目录。
& .\.venv38\Scripts\python.exe -m scripts.generate_minimal_cnn_dataset --output-dir .artifact-work\cnn2d-new
# 以下会训练、评估、导出；http模式启动并关闭本次专用回环服务。
& .\.venv38\Scripts\python.exe scripts\verify_minimal_cnn_dataset.py --request .artifact-work\cnn2d-new\production_order.local.json --transport http --device cpu
```

`POST /datasets/validate` 的参数取该CNN节点parameters，contract_id为grid-supervised-v1；图的production_ready只表示图可执行。
提交同一完整请求给`POST /production-orders/validate`，确认`valid=true`及`submission_ready=true`，处理告警并确认用户意图后再提交 `POST /production-orders`。提交返回job_id并启动Run，不需要另找一个“开始训练”接口。
具体请求包装与轮询/下载示例见[总入口](../README.md)和[API总规范](../../design/API接入总规范.md)。

## 恢复与交付边界

当前受控CNN支持完整epoch恢复；显式 `checkpoint_interval_batches>0` 可启用完整更新后的batch恢复。
生成器支持 `--checkpoint-interval-batches 1`，但本静态样例使用默认epoch策略。
恢复还须匹配实际来源、数据、架构、参数和设备；不能从ONNX或普通推理权重推断可续训，不能把失败恢复与重新训练/候选微调混为一谈。
当前图级能力与预检为准，详见[CNN受控训练与恢复](../../design/CNN受控训练与恢复接入指南.md)。
本次新训练成功不代表已执行故障恢复。

ONNX将每个NCHW网格按C序展平为 `(batch,128)`，输出 `(batch,2)` 的物理量向量。
`acceptance_criteria=[]` 不请求业务精度验收；两轮模拟指标不能批准发布。
NPZ展开预算256MiB并非训练RSS或显存上限；临时磁盘、设备和实际输入输出以运行环境、模型卡及当前合同为准。
