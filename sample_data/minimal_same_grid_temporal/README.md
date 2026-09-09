# 同网格时序场最小 API 样例

`same-grid-temporal-v1`：40 行、3 个固定测点、1 个合成变量，时间间隔 0.1，历史长度 3。
默认时间切分产生 25/3/3 个训练/验证/测试窗口。
生产单使用 PODReducer → LSTMBlackbox → PODDecoder 三个独立节点，只需绑定 `pod.snapshots`。
节点间传递的是带摘要、源数据和基底身份的模型阶段文件，不是要求平台数据库维护的裸系数表。

运行 `python scripts/generate_minimal_same_grid_temporal_dataset.py` 重新生成本目录数据和本机 URI。
该命令会覆盖本目录的两个生成文件；README 不会被覆盖。
运行 `python scripts/verify_minimal_same_grid_temporal_dataset.py` 自动生成临时数据，启动本次专用
回环 HTTP 服务，提交两个独立生产单，检查模型卡、ONNX 下载和实际误差；结束后关闭服务。
可加 `--device cuda:0` 验证 GPU 训练，或 `--output-dir <不存在的新目录>` 保留证据。
`--transport in-process` 只用于 handler 测试，不等同于真实 HTTP。

三阶段完成结果可复用；LSTM 中断后当前从头训练，不支持 epoch/batch 续训。
交付是无状态 ONNX：输入 `(batch,9)`、输出 `(batch,3)`，按 time/point/variable 的 C 顺序展开。
没有外部条件、跨网格插值、多轨迹或长期递推。模拟精度不作验收，不设置发布阈值。
说明见 `design/同网格时序场开发与验证说明.md`。
