# DSNNML 最小全链路测试数据

本目录提供 10 组合成数据和 13 张可直接提交的生产单，覆盖能力目录中全部 14 个
`status=production` 组件。它们用于接口、节点执行、评估、模型卡与交付物冒烟，不代表真实数据
精度、物理可信度或目标硬件性能达标。

| 数据组 | 生产单数 | 直接覆盖 | 交付 |
|---|---:|---|---|
| `minimal_lstm_blackbox` | 1 | `LSTMBlackbox` | ONNX |
| `minimal_field_chain` | 1 | `PODReducer + GNNTopologyModel + PINNConstraint + PODDecoder` | ONNX |
| `minimal_field_surrogate` | 1 | 固定 `FieldSurrogate`，内部 `POD+LSTM+RBF` | ONNX |
| `minimal_reduction_rom` | 4 | 独立 POD、DMD、Krylov、平衡截断 | bundle |
| `minimal_rbf_reconstruction` | 1 | 独立 `RBFLifter` 空间升维 | ONNX |
| `minimal_transformer_anomaly` | 1 | `TransformerAnomalyDetector` 离线窗口异常检测 | 整窗检测 ONNX |
| `minimal_cnn_field` | 1 | `CNNFieldEncoder` 规则网格监督回归 | 目标向量 ONNX |
| `minimal_same_grid_temporal` | 1 | 同网格 `PODReducer → LSTMBlackbox → PODDecoder` | 一步物理场 ONNX |
| `minimal_joint_temporal` | 1 | `JointTemporalField` 固定联合组合 | 一步物理场 ONNX |
| `minimal_sac_simulation` | 1 | `SACAgent` 受控模拟训练 | 确定性策略 ONNX |

`RBFLifter` 既可作为 `FieldSurrogate` 的内部机制，也可通过独立生产单拟合并交付无状态
空间升维 ONNX 算子。

## 一键验证

在项目根目录使用生产 Python 3.8 环境：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_lstm_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_surrogate_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_reduction_rom_datasets.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_rbf_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_anomaly_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_cnn_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_same_grid_temporal_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_joint_temporal_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_sac_simulation_dataset.py
```

每个验证脚本默认使用临时任务目录并自动清理。数据格式、最小规模、重新生成命令和单独提交方式
见各子目录 `README.md`。

另提供 [耦合 API 联调样例](coupling_api/README.md)：四个同步计算案例，使用
`python scripts/verify_coupling_api.py` 验证。它们不是训练生产单，不计入上述 13 张生产单。

异常检测样例使用 `window-anomaly-v1`：正常训练、正常校准和带标签测试窗口分别保存，测试集
不参与归一化、训练或阈值拟合。分数不是概率，小规模校准集也不能证明业务误报率；接口与用户
讲解口径见 [Transformer 异常检测接入指南](../design/Transformer异常检测接入指南.md)。

CNN 样例使用 `grid-supervised-v1`：规则网格与监督目标按训练、验证、测试三组显式分离；
训练集拟合归一化，验证集选择权重，测试集只做最终评估。它不是 CNN 特征组合或稠密场预测。
模拟数据不设置工程验收阈值，不能据此发布；详见 [CNN 接入指南](../design/CNN规则网格回归接入指南.md)。

目录计数、生产组件覆盖及上述脚本入口由 `tests/contracts/test_documentation_catalog.py`
校验；新增生产组件或样例时，必须同步本目录与组件台账。

生产单中的 `file://` URI 是生成时本机路径。复制仓库或换机器后，应先运行对应生成脚本刷新 URI、
SHA-256 和幂等键；容器部署验证脚本会在不修改源文件的前提下映射到容器数据目录。
