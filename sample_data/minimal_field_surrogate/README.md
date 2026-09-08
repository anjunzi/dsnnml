# FieldSurrogate 最小全链路测试数据集

本数据用于验证固定组合场代理的真实生产链：

`NPZ → ArtifactRef → FieldSurrogate(POD+LSTM+RBF) → 训练/评估 → 模型卡 → ONNX`

它与 `minimal_field_chain` 不同：本目录测试一个封装好的 `FieldSurrogate` 组件；后者测试显式
`PODReducer → GNNTopologyModel + PINN → PODDecoder` 多节点配方。两者不能互相替代。

## 文件与最小规模

- `field_surrogate_training_minimal.npz`：14 条合成时序样本；
- `dataset_manifest.json`：声明数据契约 `temporal-field-surrogate-v1`，并记录数组形状、摘要、切分、窗口和限制；
- `production_order.local.json`：带当前机器 `file://` URI 和 SHA-256 的可提交生产单。

NPZ 包含 `conditions/coarse_fields/dense_fields/coarse_coords/dense_coords` 五个必需数组：3 个
工况变量、4 个粗网格点、9 个稠密网格点和 1 个场变量。采用 `seq_len=2` 后，70%/15%/15%
切分为 9/2/3 条，每段都能形成至少一个窗口。训练只运行 2 个 epoch，以验证链路为目标。

这些合成数据不能用于精度、物理指标或工程验收。

## 重新生成

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_field_surrogate_dataset.py
```

## 一键验证真实全链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py
```

CUDA 环境可执行：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py --device cuda
```

验证脚本通过真实 FastAPI 提交生产单，检查 `FieldSurrogate` 使用 `node_process` 成功执行、模型卡
声明内部 `PODReducer/LSTMBlackbox/RBFLifter`，并用 ONNX checker 校验交付文件。保留运行产物：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py `
  --jobs-dir outputs\minimal-field-surrogate-jobs
```

PyTorch 可能提示 LSTM 可变 batch 导出警告；验证以现有单步推理契约和 ONNX checker 为门禁。

## 对接已有服务

提交 `production_order.local.json` 后，轮询 `GET /jobs/{job_id}`，进入 `succeeded/failed/canceled`
终态后停止；成功后读取 `/card` 和 `/model`。
