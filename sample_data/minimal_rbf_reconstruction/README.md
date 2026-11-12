# RBFLifter 最小全链路数据

193工作区修复RBF自动选参的LOOCV负对角线计算。样例数据无需重写，但新运行的`c`和误差可能与旧结果不同；显式指定`c`时`loocv_error=null`代表未选参，不是零误差。不要覆盖或自动重训历史Run。冻结157包尚不含修复，新候选交付待验；[接口、风险与前后端展示规则](../../design/API接入总规范.md#rbf自动选参与误差展示193数值修复)。

2026-10-24：优先使用[统一准备入口](../README.md)，保留原数据字节、校验摘要并生成本机请求和当前预检报告。以下生成器会写文件，验证器会执行拟合/评估/导出，不能当作只读检查批量运行。

该数据集验证独立 `RBFLifter` 的完整生产链路：NPZ 数据校验、RBF 离线拟合、独立验证、
节点进程执行、模型卡、验收标准和 ONNX 下载。

NPZ 必须包含：

- `source_coords`：`(S,d)` 源网格坐标；
- `target_coords`：`(G,d)` 目标网格坐标；
- `fit_samples`：`(M,S)` 或 `(M,S,V)`，仅用于选择 RBF 形状参数；
- `validation_source_values`：独立验证源网格值；
- `validation_target_values`：与之对应的目标网格真值。

最小样例使用 9 个源点、25 个目标点、6 组拟合样本和 3 组验证样本。它只验证链路，
不能作为工程精度结论。

`dataset_manifest.json` 声明数据契约 `rbf-interpolation-v1`；生产数据库中应按该契约登记为
一个不可变 DatasetVersion。

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_rbf_dataset.py
& .\.venv38\Scripts\python.exe scripts\verify_minimal_rbf_dataset.py
```

在线 ONNX 接口接受 `(batch,S)`，每一行代表一个场变量或样本，输出 `(batch,G)`。
