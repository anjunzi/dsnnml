# CNN 1D / 3D 最小全链路样例

conv1d和conv3d由scripts/generate_cnn_nd_samples.py生成，各目录含：

- component_definition.json：保存为新组件的已校验完整定义。
- grid_supervised.npz：train/validation/test为9/5/5条，C=2、K=2；1D长度7，3D深度/高/宽2/3/4。
- production_order.json：POST /production-orders的独立CNN CPU请求，2轮、batch=4。
- grid_sequence.npz与temporal_validation.json：18帧时序数据及只读预检请求；窗口2，有效窗口6/3/3。

独立模型训练成功后，将其job_id用于来源预检，再构建固定身份的CNN→LSTM配方。
当前源码的冻结 CNN→LSTM 可用 CPU 或单卡 CUDA 训练下游 LSTM（完整批次恢复仅 CPU）；依次完成[来源、组件定义、图和生产预检](../cnn_temporal_preflight/README.md)，不要把 temporal_validation.json 当生产订单。

从仓库根目录验证独立 CNN（会实际训练），以 3D 为例，1D 改成 conv1d，CPU 改成 cpu：

```bash
python -B -m scripts.verify_minimal_cnn_dataset --device cuda:0 --request examples/cnn_nd/conv3d/production_order.json
```

当前验证器仅对仓库内样例核对原摘要并在内存定位文件。若要用正式 HTTP 提交，仍需生成正确路径。

生成样例不训练；只有主动提交production_order.json才会启动任务。现有URI固定为生成时本机绝对路径，
跨机器应在新目录重新生成，不能沿用旧路径或修改NPZ后保留旧SHA-256。
格式、参数、后端步骤与风险见[多维接入指南](../../design/CNN多维卷积接入指南.md)。
这些是合成数据，只用于链路验收，不证明真实业务精度、来源独立性或GPU容量。
