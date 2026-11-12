# 最小显式场代理全链路数据集

2026-10-24更新：先按[统一准备入口](../README.md)生成新目录本机请求，重新校验摘要与合同；不要直接提交其它机器的旧file URI。现有数值数据不变，静态请求已与生成器对齐为2轮并关闭可选ONNX简化，幂等键已换代。下面的验证命令会真实训练，重生成命令可能覆盖同名文件，优先指定新目录。

当前发布候选与目标 Ubuntu 使用方式见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本数据仅验证链路，不替代真实数据验收。

这份数据用于快速验证 DSNNML 的完整生产链：

`NPZ → ArtifactRef → PODReducer → GNNTopologyModel + PINN → PODDecoder → 模型卡 → ONNX`

它只用于接口和执行链路冒烟测试，不能用于模型精度或工程验收。生产单包含一组宽松的
`acceptance_criteria`，仅验证评估指标可读取、比较方向正确且合成数据的物理残差没有异常。

## 文件

- `field_training_minimal.npz`：12 行合成数据；`conditions` 为 `(12, 4)`，`fields` 为 `(12, 8)`。
- `dataset_manifest.json`：声明数据契约 `annulus-field-pairs-v1`，并记录变量、拓扑、摘要、切分和限制。
- `production_order.local.json`：参考生产请求；先物化到服务可读取的位置，再提交。

默认拓扑为 2 环 × 4 扇区 × 1 个场变量；切分结果为 8 条训练、1 条验证、3 条留出。

## 训练参数与冒烟验收

训练参数位于 `production_order.local.json` 的节点 `parameters`，不存在顶层 `overrides`：POD
能量阈值为 0.99，GNN 使用 8 维隐藏层、1 层网络、2 个 epoch、学习率 0.005 和固定切分种子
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

## 固定 POD/GNN 候选样例（可选冻结场 PINN）

保留本目录默认 PINN 示例不变；可另生成一份无 PINN 父订单，以及新增训练、旧场景评估、新场景评估的三份固定 NPZ。
三个种子不同，只验证模拟链路，不代表真实来源独立或工程精度。无 PINN 使用 candidate_parent.local.json；
固定场 PINN 使用新生成的 production_order.local.json 作为父训练，必须由当前服务保存规则证明，不能拿缺少证明的历史父模型直接微调。

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_field_dataset.py --include-candidate --output-dir .artifact-work\gnn-candidate-demo
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --request .artifact-work\gnn-candidate-demo\candidate_parent.local.json `
  --candidate-request .artifact-work\gnn-candidate-demo\candidate_request.local.json `
  --transport http --device cpu
```

`--transport http` 启动本次验证专用的 loopback 服务，通过真实 TCP 执行父训练→候选预检→候选训练→配对评估→模型卡/完整场 ONNX，
结束时关闭本次自建服务；不连接或终止已有业务服务。CUDA 可改 `--device cuda:0`，不可用时拒绝，不自动降级。
省略 transport 保持进程内 HTTP 测试客户端；两者都使用真实训练节点。详细边界见[GNN 候选规则](../../design/GNN候选模型开发分解.md)。

验证带 PINN 的同一链路，仅替换父请求文件（候选请求不允许修改方程或权重）：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --request .artifact-work\gnn-candidate-demo\production_order.local.json `
  --candidate-request .artifact-work\gnn-candidate-demo\candidate_request.local.json `
  --transport http --device cpu
```

脚本额外核对父/子模型卡和血缘的 physics_contract 一致、固定配对评估包含物理残差；
物理残差只作诊断，不用作选优或证明完整 PDE/工程精度。CUDA 可改为 `--device cuda:0`。

## 提交普通 PINN 示例到已有服务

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
