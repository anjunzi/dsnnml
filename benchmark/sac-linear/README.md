# SAC／固定线性仿真基准

**当前仓库 CLI**：默认使用 CPU + `fresh`。GPU 必须另建普通训练订单，不可把原始 fresh 订单直接改成 CUDA。以下命令分别使用全新输出目录，训练数据与预算相同；只有预置 SAC 的普通运行策略（`runtime_policy`）允许 CUDA，不能据此声明支持 GPU 重训或恢复。

```bash
python -B -m scripts.run_sac_linear_benchmark --transport http --device cuda:0 \
  --initialization-policy runtime_policy --output benchmark/sac-linear/prepared-cuda-new
```

对照时分别查看 `comparison_report.json` 的 `requested_device`、`training_device`、`initialization_policy` 和 `inference_device`。CUDA 是训练设备，ONNX 回放固定在 CPU。当前版本拒绝将 CUDA 自动改为 CPU 或把 fresh 自动改为普通策略；可用 CPU + runtime_policy 做同策略对照。

只运行无量纲一维合成系统：`x[t+1] = 0.95*x[t] + 0.15*u[t]`，动作限于 `[-1,1]`，每步奖励 `-x[t]^2 - 0.05*u[t]^2`。复用服务的步进函数、状态终止规则和 `offline-control-v1` 合同，不连接设备、不改训练器或 HTTP 接口，也不授予实机控制资格。

```bash
python -B -m scripts.run_sac_linear_benchmark --transport http \
  --output benchmark/sac-linear/prepared-cpu-new
```

目标目录必须不存在。命令在训练前写入协议、环境摘要、三组初态和固定训练配置：8 个训练初态、6 个验证初态、10 个互不重复的评估初态，最多 8 个训练回合，每回合 16 步。只按验证平均回报选策略，相同回报取最早回合。评估初态不用于选择回合或配置。

对同一批评估初态用相同步长上限、奖励和停止条件重跑三种策略：SAC 下载的 ONNX、零动作、按该一维模型及二次代价计算的有限时域线性反馈。线性反馈使用零终端代价，输出裁剪到相同动作范围；它不是约束最优控制解。报告未折扣平均回报（越高越好）、逐初态回报、步数和仿真停止次数。验收还在验证与评估两组初态上检查下载策略能否复现模型卡结果。

## 2026-12-02 本机验收

Ubuntu Python 3.8.20，经真实本机回环 HTTP 完成预检、提交、轮询、模型卡和 ONNX 下载。Run `5217ec1d2c1c` 完成 121 次优化更新，按验证回报选中第 7 回合。评估结果保存在 `prepared-cpu-20261202/comparison_report.json`，同时记录环境、协议和 ONNX 的 SHA-256。

| 策略 | 10 条评估初态平均回报 | 触发仿真停止 |
|---|---:|---:|
| SAC ONNX | -12.3200 | 0 |
| 零动作 | -10.9159 | 0 |
| 限幅有限时域线性反馈 | -4.0120 | 0 |

本次小预算 SAC 不及两个基线；未据此修改配置。零停止只描述这 10 次仿真，不构成控制安全结论。若继续研究 SAC，先用训练／验证初态检查动作方向、饱和程度和学习曲线，再另锁未查看的评估初态；不将本次留出用于反复选参。

## 冻结策略动作诊断（2026-12-04）

```bash
python -B -m scripts.diagnose_sac_linear \
  --workspace benchmark/sac-linear/prepared-cpu-20261202 \
  --output benchmark/sac-linear/prepared-action-diagnostic-new
```

固定原 Run `5217ec1d2c1c` 的环境、模型卡与 ONNX 摘要；只解包 8 个训练、6 个验证初态，不解包独立初态。三种策略沿用同一仿真、奖励和停止条件。`Ax` 和 `Bu` 同向表示动作强化自然演化；一步幅值另与同一状态下的零动作比较，所以可区分反向过冲。`|u|≥0.95` 记为接近饱和；统计分母是各策略实际步数。

| 初态分区 | SAC 回报 | 零动作 | 限幅线性反馈 | SAC 强化自然演化／接近饱和 |
|---|---:|---:|---:|---:|
| 训练 | -9.5226 | -8.3523 | -2.8345 | 53.1%／0% |
| 验证 | -8.6590 | -7.5805 | -2.4279 | 50.0%／0% |

验证有 48/96 步比零动作的一步幅值更大；SAC 验证负初态平均回报 `-10.6910`，正初态 `-6.6269`，而两条对照在对称初态上无此差异。SAC 验证最大 `|u|` 约 `0.191`，未接近限幅。冻结 ONNX 重算与训练卡的第 7 回合吻合；8 个验证回合范围约 `-8.8663` 至 `-8.6590`，未接近零动作。该批观察支持先检查探索与策略的符号偏差，不支持归因为动作裁剪或直接提高限幅；是否增加预算应用少量、预先固定的多种子试验验证。验证过门槛前不生成新独立评估。Ubuntu CPU 已实跑本诊断、Windows 9 项定向检查通过；回执在 `prepared-action-diagnostic-20261204/diagnostic.json`。

## 固定预算的多种子验证（2026-12-04）

```bash
python -B -m scripts.run_sac_multiseed_validation \
  --workspace benchmark/sac-linear/prepared-cpu-20261202 \
  --output benchmark/sac-linear/prepared-multiseed-new
```

同一仿真、训练与验证初态、每回合 16 步；配对种子 `42/43/44`，对比 `8/32` 回合。保持初始化、探索策略及其它训练参数不变，预算同时影响现有回放缓冲区容量。预登记门槛是每个种子的验证回报都至少比零动作高 `0.10`，且不触发仿真停止。只给训练器两个合成辅助初态满足末尾内部评分，丢弃其成绩，不解包或评分原独立初态。保留逐种子的验证曲线，不发布候选。

Ubuntu Python 3.8 CPU 完成六次离线试验。8 回合平均回报 `-8.4652`（种子间样本标准差 `0.2864`），32 回合 `-7.8955`（`0.6123`）；三个配对种子均改善，但 32 回合仅 1/3 达到单种子提升门槛，整体未通过。零动作 `-7.5805`、限幅线性反馈 `-2.4279`，仍不打开独立评估。结果见 `prepared-multiseed-20261204/validation_report.json`。不把仅三个种子的波动解释为显著性；现阶段保留线性反馈，不继续无条件放大预算。Windows 8 项定向回归通过。
