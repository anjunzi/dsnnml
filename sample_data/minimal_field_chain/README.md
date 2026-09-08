# 最小显式场代理全链路数据集

当前发布候选与目标 Ubuntu 使用方式见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本数据仅验证链路，不替代真实数据验收。

这份数据用于快速验证 DSNNML 的完整生产链：

`NPZ → ArtifactRef → PODReducer → GNNTopologyModel + PINN → PODDecoder → 模型卡 → ONNX`

它只用于接口和执行链路冒烟测试，不能用于模型精度或工程验收。生产单包含一组宽松的
`acceptance_criteria`，仅验证评估指标可读取、比较方向正确且合成数据的物理残差没有异常。

## 文件

- `field_training_minimal.npz`：12 行合成数据；`conditions` 为 `(12, 4)`，`fields` 为 `(12, 8)`。
- `dataset_manifest.json`：声明数据契约 `annulus-field-pairs-v1`，并记录变量、拓扑、摘要、切分和限制。
- `production_order.local.json`：已包含当前机器绝对 `file://` URI 和 SHA-256，可直接提交。

默认拓扑为 2 环 × 4 扇区 × 1 个场变量；切分结果为 8 条训练、1 条验证、3 条留出。

## 训练参数与冒烟验收

训练参数位于 `production_order.local.json` 的节点 `parameters` 和顶层 `overrides`：POD
能量阈值为 0.99，GNN 使用 8 维隐藏层、1 层网络、20 个 epoch、学习率 0.005 和固定切分种子
42；PINN 权重为 0.1。

同一生产单的 `acceptance_criteria` 定义以下冒烟门槛：`r2 >= -1e6`、相对 L2 不超过
`1e6`、质量残差不超过 `1e-3`、动量残差不超过 1.0。任务成功后，逐项实际值写入
`GET /jobs/{id}.acceptance` 和 `card.json.acceptance`。这些宽松阈值只用于发现指标缺失、
非有限值或执行链路异常，不代表模型达到业务精度。

## 重新生成

在项目根目录使用生产 Python 3.8 环境：

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_field_dataset.py
```

重新生成后，NPZ 摘要和本地提交请求会一起刷新。

## 一键验证真实全链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py
```

CUDA 环境可执行：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py --device cuda
```

验证脚本会通过真实 FastAPI 接口提交生产单，等待任务终态，并检查三个节点都以
`node_process` 成功执行、模型卡可读取且 ONNX 通过官方 checker。默认使用临时任务目录，
结束后自动清理；如需保留运行产物，可传入：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --jobs-dir outputs\minimal-field-chain-jobs
```

## 对接已有服务

启动服务后，外部后端可直接提交 `production_order.local.json`：

```powershell
$body = Get-Content sample_data\minimal_field_chain\production_order.local.json -Raw
$result = Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8080/production-orders `
  -ContentType 'application/json' `
  -Body $body
$result
```

使用返回的 `job_id` 轮询 `GET /jobs/{job_id}`；进入 `succeeded`、`failed` 或 `canceled`
终态后停止轮询。
