# 环形场 · POD→GNN→PODDecoder

参考数据来自无量纲解析公式，不是 CFD 或发动机实测。512 条固定种子工况，每条包含 4 个系数和 16 环×32 扇区的 1 个场变量；径向优先、扇区次之，不附加 PINN。配方沿用旧样例的变量别名，仅供现有接口承载这组解析量，不代表物理测点。

执行 `python -B -m scripts.run_annulus_field_benchmark --output benchmark/annulus-field/prepared-new --run-cpu` 会新建数据、通过现有 HTTP 运行一次 CPU 训练并导出 ONNX。不传 `--run-cpu` 时只准备数据与订单。目标目录必须是新的；在服务所在系统生成本地 URI。

`prepared-linux-20261128/` 保存首轮探索性 NPZ、生产单、清单和 `comparison_report.json`。首轮 78 条留出已查看，**不再用于选参或独立验收**。

## 验证集选参，再独立评估（2026-11-29）

使用现有 Ubuntu / Python 3.8.20 环境，在仓库根目录执行。`select` 要求新目录；`evaluate` 只接受已冻结的胜出模型，不重复训练、也不覆盖已有评估目录。

```bash
python -B -m scripts.run_annulus_selection select --workspace benchmark/annulus-field/validation-first-new
python -B -m scripts.run_annulus_selection evaluate --workspace benchmark/annulus-field/validation-first-new
```

- `select` 在发单前写入 `protocol.json`，固定同一解析场、512 条新工况、切分种子、最多 6 轮、耐心 3、学习率 `0.003` / `0.01`。实际分区为训练 358、验证 76、服务内部辅助评估 78；排序只读 `summary.best_val_loss`，平手按候选 ID。服务内部辅助成绩不参与决策，也不替代独立评估。
- `evaluate` 复核选择报告、数据、胜出 ONNX 及对应 POD 检查点摘要，随后生成新种子的 128 条工况。检查工况不与候选使用的数据或首轮工况重叠；岭回归只用胜出 Run 的 358 条训练工况和同一 POD 基底（秩 4、惩罚系数 `0.01`）。相对 L2 分母按训练场均值中心化，报告整场单变量误差。

真实 CPU 回执保存在 `validation-first-20261129/`。验证损失分别为 `20.09127` 和 `19.74075`；按规则选中 `0.01`、第 6 轮、Run `05ac343049ae`。每个学习率只有一次观察，不能据此断言学习率普遍更优。

| 独立 128 工况 | MAE | RMSE | 平均相对 L2 |
|---|---:|---:|---:|
| 胜出 GNN（ONNX） | 0.27108 | 0.36903 | 0.98673 |
| 同基底 POD＋岭回归 | 0.06644 | 0.09437 | 0.26724 |

GNN 在该解析基准上未超过岭回归；不据此反调本轮配置或宣称发动机领域精度。后续若排查拟合差距，仅看训练/验证分区；若变更候选，须另锁未查看的工况。Windows Python 3.8 跑通 16 项脚本/数据回归（不训练）；两组真实 CPU HTTP 训练及独立 ONNX 对照在 Ubuntu 完成。

## POD 与系数误差诊断（2026-12-03）

```bash
python -B -m scripts.diagnose_annulus_pod_gnn \
  --workspace benchmark/annulus-field/validation-first-20261129 \
  --output benchmark/annulus-field/prepared-pod-diagnostic-new
```

对原 76 条验证工况，使用冻结的秩 4 POD 基底和训练均值，将真实场直接投影再重建，作为“系数完全正确”的参照。将导出 ONNX 的重建场回投影到同一基底；这是从整场推算系数，不是读取网络的内部张量。核对正交分解的平方误差闭合，并单列预测落在基底外的误差。岭回归只用原 358 条训练工况拟合；不读 128 条独立评估数据或服务辅助成绩。

秩 4 POD 直接投影的验证 RMSE 仅 `7.47e-8`，预测落在基底外的 RMSE 为 `1.49e-9`。GNN 整场 RMSE `0.39271`，同基底岭回归 `0.08007`；GNN 的平方误差几乎全部来自保留模态的系数预测，前两模态差距最大。先改系数回归，不增加 POD 秩；该诊断仅适用于当前解析基准，不外推到工程场。Ubuntu Python 3.8.20 的 CPU 回执为 `prepared-pod-diagnostic-20261203/diagnostic.json`，Windows 定向测试 14 项通过。

## 固定秩 4 的系数回归选参（2026-12-04）

```bash
python -B -m scripts.run_annulus_coefficient_candidates \
  --workspace benchmark/annulus-field/validation-first-20261129 \
  --output benchmark/annulus-field/prepared-coefficient-validation-new
```

在原 358 条训练工况拟合两个候选，保持原 POD 基底、均值和岭惩罚 `0.01`，不惩罚截距。二次候选保留四个一次项，并加入所有平方及两两乘积。仅在原 76 条验证工况按整场相对 L2 排名（平手依次看 RMSE、优先低阶）；冻结 GNN 只是参照，不参与重新训练，不打开独立工况。

| 验证模型 | 整场 RMSE | 平均相对 L2 |
|---|---:|---:|
| 二次特征岭回归 | 0.00004315 | 0.00011249 |
| 一次岭回归 | 0.08007 | 0.20105 |
| 冻结 GNN | 0.39271 | 0.98789 |

二次岭回归胜出，冻结系数、基底、均值和阶数于 `prepared-coefficient-validation-20261204/selected_coefficients.npz`，摘要见同目录 `selection_report.json`。当前解析参考场的条件依赖本身至多二次，这解释了收益，不能外推到 CFD 或发动机实测。下一步先锁新的独立工况，只重验冻结候选，不重新拟合或复用旧评估集。Ubuntu Python 3.8 已实测，Windows 16 项定向测试通过。

## 二次岭回归独立复验（2026-12-04）

```powershell
python -B -m scripts.verify_annulus_coefficient_followup --source benchmark/annulus-field/validation-first-20261129 --candidate benchmark/annulus-field/prepared-coefficient-validation-20261204 --output benchmark/annulus-field/prepared-coefficient-independent-new
```

预先冻结摘要、指标及种子 `2026120401`，对 128 条新工况检查与原选择集、首次探索工况和上一批独立工况均不重叠；无需读取旧评估标签或成绩。使用冻结系数、POD 基底和均值推理，不重新拟合；对比冻结 GNN 和训练场均值。一次岭回归未保存上一轮权重，不在此为补对照而重拟合。

| 128 条新解析工况 | 整场 RMSE | 平均相对 L2 |
|---|---:|---:|
| 冻结二次岭回归 | 0.00004417 | 0.00012671 |
| 冻结 GNN | 0.36618 | 0.98655 |
| 冻结训练场均值 | 0.37131 | 1.00000 |

Windows Python 3.8 CPU 复验成功，18 项定向检查通过。回执为 `prepared-coefficient-independent-20261204/comparison_report.json`。这是同一解析生成器上的新工况，不是跨物理机制验证；二次特征与该生成器结构匹配，不能外推到 CFD 或发动机实测。该批工况现已查看，不再作为下一轮独立证据。

## 稳态扩散参考对照（2026-12-04）

```powershell
python -B -m scripts.verify_annulus_physics_shift --source benchmark/annulus-field/validation-first-20261129 --candidate benchmark/annulus-field/prepared-coefficient-validation-20261204 --output benchmark/annulus-field/prepared-physics-shift-new
```

固定 128 条新工况（种子 `2026120402`），在同一网格上构建成对标签：一套沿用原参考生成器，另一套保持外边界迹线、令内边界为零并求稳态 Laplace 方程的解析解。不重拟合或选择模型，同时冻结原训练均值、秩 4 POD、回归系数和 GNN。

| 冻结模型或下界 | 原参考 RMSE | 稳态扩散参考 RMSE |
|---|---:|---:|
| 二次岭回归 | 0.00004490 | 0.08356 |
| GNN | 0.38108 | 0.34527 |
| 训练场均值 | 0.38598 | 0.35030 |
| 用新真值直接投影到原 POD（仅诊断） | 约 `7.25e-8` | 0.06575 |

二次岭回归在新参考上仍优于两条冻结对照，但精度明显下降；约 62% 的平方误差来自固定基底无法表示的部分。此前“先改系数”的结论只适用于原解析生成器；在新机制上应优先核验基底覆盖。真值投影下界从目标构造，不是可部署预测。证据为 `prepared-physics-shift-20261204/comparison_report.json`，Windows Python 3.8 CPU 实跑，10 项定向测试通过；仍非 CFD 或实测验证。

## 两类已知参考的联合基底（2026-12-04）

```bash
python -B -m scripts.run_annulus_joint_basis \
  --workspace benchmark/annulus-field/validation-first-20261129 \
  --output benchmark/annulus-field/prepared-joint-basis-new
```

复用原 358 条训练工况，为每条构造原参考与 Laplace 参考，共 716 幅训练快照拟合联合均值和 POD；不把验证工况送进 SVD。用原 76 条验证工况，按两类参考中较大的 RMSE 比较秩 4/8（平手优先小秩）。每种参考分别拟合二次系数映射，不能在不知道参考类别时自动选择。

| 联合基底候选 | 原参考验证 RMSE | Laplace 参考验证 RMSE |
|---|---:|---:|
| 秩 4 | 0.03310 | 0.03815 |
| 秩 8 | 0.00004312 | 0.00003752 |

Ubuntu Python 3.8 CPU 选中秩 8。候选制品含联合基底/均值和两套系数映射，保存在 `prepared-joint-basis-20261204/selected_joint_basis.npz`，摘要及分区见同目录 `selection_report.json`。训练快照的有效秩也是 8；这解释了收益，不证明未知机制或真实工况的泛化。Windows 8 项定向回归通过；未注册服务、未新增 API、未重新打开独立工况。下一批应冻结该制品，在两类已知参考的全新工况上复验，明确要求参考类别；不把验证成绩当成独立验收。

## 联合基底独立复验（2026-12-04）

```powershell
python -B -m scripts.verify_annulus_joint_basis --candidate benchmark/annulus-field/prepared-joint-basis-20261204 --output benchmark/annulus-field/prepared-joint-independent-new
```

预登记新种子 `2026120403` 的 128 条工况，检查与训练／验证、首次探索及先前三批独立输入均不重叠。冻结制品和选择报告按 SHA-256 复查；不拟合基底或系数。不评分其他机制，`regime` 必须显式为 `original` 或 `harmonic`，拒绝自动或未知类别。

| 新工况目标 | 正确映射 RMSE | 故意使用错误类别映射 RMSE | 联合训练均值 RMSE |
|---|---:|---:|---:|
| 原参考 | 0.00004480 | 0.08526 | 0.39490 |
| Laplace 参考 | 0.00003843 | 0.08522 | 0.35843 |

Windows Python 3.8 CPU 完成复验，7 项定向检查通过。证据 `prepared-joint-independent-20261204/comparison_report.json`。该结果闭合两类**已知**制造参考的覆盖试验；错误类别结果说明类别身份是必要输入，不是可省略的显示字段。未新增服务组件或端点、不更改现有订单语义，不能作为 CFD／发动机实测、未知机制或生产资格证据。
