# CNNFieldEncoder 最小全链路数据

0.1.9 支持用生成器 `--checkpoint-interval-batches 1 --output-dir <新目录>` 创建 batch
恢复测试生产单，数据格式不变，当前检入样例仍使用默认 epoch 策略。
硬退出恢复与真实 HTTP 验证入口为 `scripts/verify_cnn_batch_recovery.py --output-dir <新目录>`，
可加 `--device cuda:0`；脚本保留模拟运行证据，不操作已有生产服务。

本目录验证独立 `CNNFieldEncoder` 的规则网格全局向量回归：数据预检 → 生产单 → 训练/验证选择 → 留出测试 → 模型卡和 ONNX 交付。它不做逐像素场重构、分割、POD 解码或耦合运算。

0.1.5 起训练支持完整 epoch 续训，无需改变本数据集或生产单格式。失败 Run 使用既有 retry，
已取消 Run 需新建生产单；只有同数据、参数和设备的检查点才会恢复。模型卡记录实际恢复轮数和来源，
普通冒烟首次运行不制造中断，不能单凭成功结果证明发生过续训。详细规则见接入指南。

## 文件和数据

- `cnn_grids_minimal.npz`：`grid-supervised-v1` 合同，精确六个数组。
- `dataset_manifest.json`：形状、物理单位、目标公式、数据摘要和合成来源声明。
- `production_order.local.json`：CPU、2 个 epoch、`channels=[4,8]` 的冒烟生产请求。
- `validation_report.json`：本地重新生成时的实际预检结果，不代替平台发布审核。

| 切分 | 网格数组 | 目标数组 | 职责 |
| --- | --- | --- | --- |
| 训练 | `train_grids=(24,2,8,8)` | `train_targets=(24,2)` | 拟合归一化与模型 |
| 验证 | `validation_grids=(8,2,8,8)` | `validation_targets=(8,2)` | 选择最佳 epoch |
| 测试 | `test_grids=(8,2,8,8)` | `test_targets=(8,2)` | 最终留出评估 |

网格轴固定为 `sample,channel,height,width`。两个输入通道依次为 `temperature (K)`、`pressure (Pa)`；两个输出依次为 `mean_temperature (K)`、`mean_pressure (Pa)`，即各通道的空间均值。三个切分独立生成，不重复使用原始样本。网格高度是 y、宽度是 x，按合成 `[0,1]` 方向递增。

## 本机重建和 API 使用

在仓库根目录执行（生产 Python 3.8）：

```bat
.venv38\Scripts\python.exe scripts\generate_minimal_cnn_dataset.py
```

生产请求含本机 `file:///` URI；换机器或目录后必须重新生成，或由平台将不可变文件物化到算法服务允许的目录。生成器同时刷新摘要和验证报告。默认随机种子为 42，可通过 `--seed` 和 `--output-dir` 改变生成配置。

预检使用 `POST /datasets/validate`，`contract_id="grid-supervised-v1"`，`artifact` 取请求的 `data_bindings["cnn.training_data"]`，`parameters` 取 `recipe_snapshot.nodes[0].parameters`。随后将完整请求提交 `POST /production-orders`，按项目 API 约定启动 Run、轮询 Job 并下载 ONNX/模型卡；详细步骤见 [CNN规则网格回归接入指南](../../design/CNN规则网格回归接入指南.md)。

运行真实 HTTP 全链路冒烟（脚本启动并清理自己的本机回环服务，不依赖外部后端）：

```bat
.venv38\Scripts\python.exe scripts\verify_minimal_cnn_dataset.py --transport http --device cpu
.venv38\Scripts\python.exe scripts\verify_minimal_cnn_dataset.py --transport http --device cuda:0
```

CUDA 命令需要可用的 NVIDIA GPU、匹配驱动和 CUDA 版 PyTorch；不会在设备不可用时伪装为 GPU 成功。默认运行工作区会在脚本退出时清理；要保留训练产物可显式添加 `--jobs-dir <输出目录>`。

配方 `cnn-grid-regression-v1` 只有一个 `cnn` 节点；输入端口为 `training_data`，输出端口为 `predictions`。生产必须明确提供 `input_variables`、`output_variables`、`grid_height`、`grid_width`，与数组的 C/K/H/W 一致。未提供参数的预检只能表示数据结构合格，并会告警未检查模型适配。

## 格式、安全与验收边界

NPZ 仅允许上述六个同名 `.npy` 成员，拒绝多余成员、重复名称和路径成员；支持 NPY 1.0/2.0 及 C/Fortran 存储顺序，不改变逻辑轴。所有数组须为有限实数且能转为有限 float32，不接受 bool、complex、字符串或 object。运行时格式标记仅为 `npz` 或 `application/x-npz`。

六个成员未压缩总大小（含 NPY 头）上限为 268435456 字节（256 MiB）。0.1.6 起预检/训练使用分块解压、只读内存映射和分块统计，需要临时磁盘保存原始 NPY 及必要的 float32/C-order 转换副本；该值不代表总训练 RSS 或 GPU 显存上限。算法不自动切分、补齐、插值或重排网格。执行契约升级隔离旧 CNN 缓存和断点，但不改变本样例文件或生产单格式。

`acceptance_criteria=[]` 明确表示未请求业务精度验收。最小样例只检查链路能运行，2 个 epoch 的指标不作为工程精度依据。预检无法证明真实数据的来源独立性、空间方向、物理单位或目标含义，这些需数据维护方提供证据；算法服务不维护外部数据库。

ONNX 接口将每个 NCHW 网格按 C-order 展平成一行，形状为 `(batch,128)`；输出为 `(batch,2)` 的物理量向量。以实际模型卡/ONNX 的输入输出说明为准。当前仅交付 ONNX，训练权重快照不支持 epoch 断点续训；不会承诺从中恢复训练。
