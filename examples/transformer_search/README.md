# Transformer 五数组搜索数据样例

`validation_report.json` 为 0.1.16 生成时的快照，原始数据 SHA-256 仍匹配。新环境请在新目录生成当前版本报告，不能沿用旧时间或版本作为当前训练结果。Linux TPE 暂停，本例不发起搜索。

`data.npz` 对应 `window-anomaly-search-v1`：train 16、validation 4、calibration 8、test 8个窗口，每窗8步×3传感器；test_labels各4个正常/异常。validation独立随机生成，不从train/calibration/test复制。

这里只提供合成数据和实际结构预检报告，不运行训练。报告的两个告警须保留：未提供hpo所以未校验候选；数值/形状检查不能证明真实数据正常性和来源隔离。本例不构成工程精度或发布验收。

外部版本示例见[DatasetVersion](../../contracts/examples/dataset-version.window-anomaly-search-v1.json)。对象存储地址为占位示例，平台负责存储与物化；提交算法时使用本机可读路径和真实摘要。仓库预检报告中的路径仅为生成时本机路径，不是跨机器接口值。

从仓库根目录重建到一个不存在的新目录：

```powershell
.venv38/Scripts/python.exe -m scripts.generate_anomaly_search_fixture --output-dir <新的输出目录>
```

脚本拒绝覆盖已有data.npz，不安装依赖、不训练。四切分分别用于训练、候选选优、阈值校准和最终评估；不能用test选候选。生产请求与运行限制见[Transformer指南](../../design/Transformer自定义组件接入指南.md)。
