# SAC 离线模拟最小样例

生成：`python scripts/generate_evolution_datasets.py sac --output-dir sample_data/minimal_sac_simulation`。
验证：`python scripts/verify_minimal_sac_simulation_dataset.py`，可加 `--device cuda:0` 或 `--fmu`。

契约 `offline-control-v1`：A=(1,1)、B=(1,1)，训练/验证/测试各两个互不重复初态。
服务在该离散线性模拟器中交互学习；不是历史轨迹离线强化学习，也不连接真实设备。
验证初态选优，测试初态只作最终评价。交付确定性 actor ONNX，不自动发布策略。
生成的生产单包含本机 URI 和 SHA-256，换机器须重新生成；不据此承诺真实控制安全。
