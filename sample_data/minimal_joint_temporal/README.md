# 联合时序场最小样例

更新：2026-10-24。先按[总入口](../README.md)生成本机请求包。40个等间隔时刻、3个测点、1个场变量，
合同为same-grid-temporal-v1；静态数据与分阶段同网格样本内容相同，但训练图不同，不能把两个生产单当成同一模型。

JointTemporalField是固定联合组合：先固定训练段POD，再联合优化LSTM和残差解码器；不是任意DAG联合训练。
数据预检只能传field_variables/point_ids/sequence_length及可选切分、stride参数，不把网络参数一并传给数据合同。
统一准备入口会自动提取正确参数。当前显式CPU、epochs=2，不证明工程精度或长期递推稳定性。

生成（只生成、旧生成器会覆盖同名文件，选择新目录）：
`python -m scripts.generate_evolution_datasets joint --output-dir .artifact-work/joint-new`。
真实训练验证：`python scripts/verify_minimal_joint_temporal_dataset.py --device cpu`。

当前受控CPU完整epoch与显式完整batch恢复已有实现；须匹配实际检查点及来源，不以推理权重替代训练状态，
不承诺GPU恢复。以当前图级恢复能力与预检为准。本次数据准备不训练，也不代表故障恢复验收。
