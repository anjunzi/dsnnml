# 同网格时序场最小 API 样例

更新：2026-10-24。先按[总入口](../README.md)物化本机请求，保留原数据字节；不要直接提交别的机器的file URI。

`same-grid-temporal-v1`：40个时刻、3个固定测点、1个变量，间隔0.1，历史长度3、stride=1。
默认时间切分形成25/3/3个训练/验证/测试窗口，不跨分区造窗。
生产图为PODReducer → LSTMBlackbox → PODDecoder，仅绑定pod.snapshots；POD仅从训练段拟合。
数据预检parameters取 `recipe_snapshot.metadata.temporal_data`，不是网络的训练参数。

节点间传递带摘要、源数据和基底身份的阶段制品，不要求外部数据库维护裸系数表。
这不是联合训练，也不同于FieldSurrogate的跨网格输出。

```powershell
# 仅生成，旧生成器会覆盖输出目录中的同名文件；请选择新目录。
& .\.venv38\Scripts\python.exe -m scripts.generate_minimal_same_grid_temporal_dataset --output-dir .artifact-work\same-grid-new
# 真实CPU训练/导出，默认创建专用回环HTTP服务，结束关闭；不是纯数据校验。
& .\.venv38\Scripts\python.exe scripts\verify_minimal_same_grid_temporal_dataset.py --device cpu
```

当前普通同网格已支持受控CPU完整epoch恢复；显式配置checkpoint_interval_batches时支持完整更新后的batch恢复，
并核对本Run/直接重试来源、数据、POD/尺度、窗口排列、优化器和随机状态。恢复失败不得伪装成功，
不承诺GPU恢复、任意算子中点或跨环境逐位一致。ONNX和仅推理快照不是训练检查点；
以当前图级recovery_capabilities和专用预检为准，旧“仅阶段复用”描述已过时。

交付无状态ONNX，按time/point/variable的C序展开，输入(batch,9)、输出(batch,3)。
没有外部条件、跨网格插值或长期递推保证。成功链路不证明本次发生了恢复，不设置工程发布阈值。
