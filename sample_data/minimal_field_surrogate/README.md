# FieldSurrogate 最小全链路测试数据集

当前验收（2026-11-28）：本样例限定配方的真实准备失败、单次发布服务退出和连续三代仅交付恢复均已通过。三代新副本保留原354版本及7份根文件，新4版本15,084字节；两次实际服务退出后，第三代复用全部四版本，不重新训练或上传。命令增加`--service-exit --publication-generations 3 --run-minimal-cpu`，须全新前缀/目录。见[精确范围与证据](../../design/真实存储准备失败验收-20261128.md)。下方为各片历史记录，其“待验”不覆盖本段；不授予训练中断、GPU或生产资格，原数据与请求不变。

2026-11-28发布中退出补验：另用新副本完成真实MinIO提交原说明后、自有算法HTTP服务SIGKILL及独立服务仅交付恢复；原输入不可访问、不重训，缺原模型/说明仍拒绝。B原338版本保持、新增4版本；A验收工具同步故障及3份部分对象保留，不称首次全绿。仅覆盖已登记的同步发布进程，不覆盖训练中断、任意后代或生产停机；命令和失败解释见[专项记录](../../design/真实存储准备失败验收-20261128.md)。本目录NPZ和订单不变。

2026-11-28准备故障补验：用本目录数据的新副本完成真实MinIO准备提交失败、准备进程退出、缺原模型/说明拒绝及独立HTTP仅发布恢复；原输入不可访问、不重训，原远端版本保留。维护者命令及准确范围见[专项记录](../../design/真实存储准备失败验收-20261128.md)。下文11月27日“真实准备失败未验”已由本片补齐限定窗口，不代表服务运行中硬退出、任意变体、GPU或生产资格；原NPZ和参考订单未改。

2026-11-27输出说明：本固定组合已接CPU/fresh/ONNX的v2 S3输出，默认关闭，须维护者提供独立受审配置。模拟CPU/HTTP覆盖连续三代、准备失败、预算拒绝及固定版本S3输入联用；另已用本样例的新副本完成一轮CPU、真实隔离MinIO元数据提交后丢失回执/撤权、独立HTTP仅发布恢复，原输入不可用时仍不重训。原执行生成`inference_metadata.json`，包含dense_coords原顺序、物理变量含义（未提供则null）、模型摘要和实际ONNX签名；固定batch=1、h/c轴为1，归一化与POD/RBF已内嵌模型。成功须模型/卡/元数据/清单四项固定回执，retry不重导出或补造元数据。真实准备失败、GPU、其它变体和生产未由本次实测批准。原目录数据不变、不上传源NPZ、不重打包；完整配置和HTTP示例见[对象存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-11-24 S3接入：此固定POD+LSTM+RBF执行器已补Windows/Linux最小CPU、隔离MinIO与独立HTTP的S3新训练、严格epoch恢复和显式fresh重训。原NPZ数值/摘要未改；本次在请求和生成器中显式补`metadata.contract_id:"temporal-field-surrogate-v1"`，并调整样例幂等键，旧任务不回写。完整操作和证据见[S3输入指南](../../design/S3生产输入接入指南.md)。

维护者上传原NPZ、登记固定`versionId`/摘要/大小并准备私有副本后，后端只替换`surrogate.training_data.uri`为批准的S3固定引用，保持完整metadata、配方及CPU/ONNX；明确`initialization_policy:"fresh"`和本次独立幂等键。先调用`POST /production-orders/validate`，同时检查`valid`及`submission_ready`；缺合同可能返回valid=true但尚未就绪，不能忽略告警。提交202后继续查Run终态。失败续训用`POST /jobs/{id}/retry`，明确从头训练用`POST /jobs/{id}/retrain`与fresh；不自动改写来源或补凭据。显式`minimal_field_chain`多输入组合须按[自身独立合同和验收范围](../minimal_field_chain/README.md)接入，不继承本目录资格。

2026-10-24更新：按[统一准备入口](../README.md)复制到新目录并重建本机请求；已有数值数据保持不变。下述生成器可能覆盖同名文件，验证器会真实训练，不是只读检查。FieldSurrogate在产品层属于固定组合模板，不是任意自定义内部网络。

本数据用于验证固定组合场代理的真实生产链：

`NPZ → ArtifactRef → FieldSurrogate(POD+LSTM+RBF) → 训练/评估 → 模型卡 → ONNX`

它与 `minimal_field_chain` 不同：本目录测试一个封装好的 `FieldSurrogate` 组件；后者测试显式
`PODReducer → GNNTopologyModel + PINN → PODDecoder` 多节点配方。两者不能互相替代。

## 文件与最小规模

- `field_surrogate_training_minimal.npz`：14 条合成时序样本；
- `dataset_manifest.json`：声明数据契约 `temporal-field-surrogate-v1`，并记录数组形状、摘要、切分、窗口和限制；
- `production_order.local.json`：带生成位置URI和摘要的参考请求；先物化后提交。

NPZ 包含 `conditions/coarse_fields/dense_fields/coarse_coords/dense_coords` 五个必需数组：3 个
工况变量、4 个粗网格点、9 个稠密网格点和 1 个场变量。采用 `seq_len=2` 后，70%/15%/15%
切分为 9/2/3 条，每段都能形成至少一个窗口。训练只运行 2 个 epoch，以验证链路为目标。

这些合成数据不能用于精度、物理指标或工程验收。

## 重新生成

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_field_surrogate_dataset.py --output-dir .artifact-work\surrogate-generated-01
```

## 一键验证真实全链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py --request .artifact-work\surrogate-generated-01\production_order.local.json
```

CUDA 环境可执行：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py --request .artifact-work\surrogate-generated-01\production_order.local.json --device cuda
```

验证脚本通过真实 FastAPI 提交生产单，检查 `FieldSurrogate` 使用 `node_process` 成功执行、模型卡
声明内部 `PODReducer/LSTMBlackbox/RBFLifter`，并用 ONNX checker 校验交付文件。保留运行产物：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py `
  --request .artifact-work\surrogate-generated-01\production_order.local.json --jobs-dir outputs\minimal-field-surrogate-jobs
```

PyTorch 可能提示 LSTM 可变 batch 导出警告；验证以现有单步推理契约和 ONNX checker 为门禁。

## 对接已有服务

提交 `production_order.local.json` 后，轮询 `GET /jobs/{job_id}`，进入 `succeeded/failed/canceled`
终态后停止；成功后读取 `/card` 和 `/model`。

## 失败后的恢复联调

这是固定 `FieldSurrogate(POD+LSTM+RBF)` 生产单的恢复流程，不是候选微调或
`minimal_field_chain` 的流程。须在当前服务中真实生成来源 Run；便携模型包中的历史
Run ID、模型权重或检查点文件都不能单独授予恢复资格。不应为演示而终止真实业务任务。

维护者完成服务恢复后，后端先重新查询原 Run。只有状态为 `failed` 才进入恢复预检；
`canceled` 不自动恢复，`succeeded` 无需 retry。以下命令中的服务地址、Run ID 和请求键
由调用方设置，不能将示例文本原样当成真实 ID：

```bash
curl -sS "${BASE_URL}/jobs/${SOURCE_RUN_ID}"
curl -sS -X POST "${BASE_URL}/jobs/${SOURCE_RUN_ID}/retry/validate" \
  -H "Content-Type: application/json" -d '{}'
# 仅在 eligible=true 且用户确实选择恢复后提交；来源仍会再次核验。
curl -i -X POST "${BASE_URL}/jobs/${SOURCE_RUN_ID}/retry" \
  -H "Content-Type: application/json" \
  -d '{"idempotency_key":"field-retry-001","reason":"来源仍在且服务已恢复"}'
```

从 HTTP 202 响应读取新的 `job_id`，轮询 `GET /jobs/{job_id}`。同一次操作重发时
使用相同幂等键；不要因为等待超时而不断创建新的重试。成功后读取模型卡和模型，核对
`summary.resumed_from_epoch`、`summary.resume_source_job_id` 与 `/events` 中实际执行的轮次。
两轮示例在第 1 轮完整检查点后中断，应只执行第 2 轮；第 2 轮完整提交后中断，恢复只做
后续评估和交付，没有新的 epoch。未提交批次不承诺保留。

预检 `eligible=false` 时显示 `issues`；提交遇到 `409/RECOVERY_STOP_UNVERIFIED`
时保留原 Run 并交维护者检查，不能自动改成 fresh/retrain、复制凭据或删除原文件。
检查点和数据还会在执行时严格校验，预检通过不等于恢复必定成功。

前端负责展示失败、恢复预检结果及新旧 Run 关联；业务后端负责幂等调用和状态轮询；
数据方保持原数据字节、摘要、变量顺序及可读位置稳定；算法服务负责进程凭据、检查点和
恢复执行。任意 Docker 重启、宿主重启及跨机器恢复不由这个示例承诺，维护者限定停机
另见[操作规范](../../deployment/docker/MAINTAINER_SUPERVISOR.md)。
