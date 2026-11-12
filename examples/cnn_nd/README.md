# CNN 1D / 3D 最小全链路样例

conv1d和conv3d由scripts/generate_cnn_nd_samples.py生成，各目录含：

- component_definition.json：保存为新组件的已校验完整定义。
- grid_supervised.npz：train/validation/test为9/5/5条，C=2、K=2；1D长度7，3D深度/高/宽2/3/4。
- production_order.json：POST /production-orders的独立CNN CPU请求，2轮、batch=4。
- grid_sequence.npz与temporal_validation.json：18帧时序数据及只读预检请求；窗口2，有效窗口6/3/3。

独立模型训练成功后，将其job_id用于来源预检，再构建固定身份的CNN→LSTM配方。
时序组合目前只读预检与内部执行可用，公开生产提交仍未开放；不要将temporal_validation.json当生产订单。

生成样例不训练；只有主动提交production_order.json才会启动任务。现有URI固定为生成时本机绝对路径，
跨机器应在新目录重新生成，不能沿用旧路径或修改NPZ后保留旧SHA-256。
格式、参数、后端步骤与风险见[多维接入指南](../../design/CNN多维卷积接入指南.md)。
这些是合成数据，只用于链路验收，不证明真实业务精度、来源独立性或GPU容量。
