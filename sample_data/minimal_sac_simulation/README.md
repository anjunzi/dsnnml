# SAC 离线模拟最小样例

2026-10-24：优先使用[统一准备入口](../README.md)生成服务主机可读取的请求，原数据保持不变。静态请求为CPU、3回合、每回合8步；本次数据整理只做其合同/图/HTTP预检，没有重新运行SAC训练。生成器可能覆盖同名文件，验证器会执行模拟训练；GPU/真实设备不属于本次验收。

生成：`python scripts/generate_evolution_datasets.py sac --output-dir sample_data/minimal_sac_simulation`。
验证：`python scripts/verify_minimal_sac_simulation_dataset.py`，可加 `--device cuda:0` 或 `--fmu`。

契约 `offline-control-v1`：A=(1,1)、B=(1,1)，训练/验证/测试各两个互不重复初态。
服务在该离散线性模拟器中交互学习；不是历史轨迹离线强化学习，也不连接真实设备。
验证初态选优，测试初态只作最终评价。交付确定性 actor ONNX，不自动发布策略。
生成的生产单包含本机 URI 和 SHA-256，换机器须重新生成；不据此承诺真实控制安全。
