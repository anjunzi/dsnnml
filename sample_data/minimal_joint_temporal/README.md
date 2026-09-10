# 联合时序场最小样例

生成：`python scripts/generate_evolution_datasets.py joint --output-dir sample_data/minimal_joint_temporal`。
验证：`python scripts/verify_minimal_joint_temporal_dataset.py`，可加 `--device cuda:0` 或 `--fmu`。

40 个等间隔时刻、3 个测点、1 个场变量。契约为 `same-grid-temporal-v1`。
单个 `JointTemporalField` 组合组件内部冻结训练段 POD，联合优化 LSTM 与残差解码器。
不是任意 DAG 联合训练，也不是现有分阶段 POD/LSTM/PODDecoder 配方。
生成的生产单包含本机 URI 和 SHA-256，换机器须重新生成。合成数据只验证链路，不证明工程精度。
