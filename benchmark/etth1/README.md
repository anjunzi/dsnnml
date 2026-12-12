# ETTh1 · LSTM 一小时滚动预测

- 原始数据：`raw/ETTh1.csv`，来自[官方 ETDataset](https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv)，17,420 行、2,589,657 字节；SHA-256 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`。
- 服务输入：`prepared/etth1.parquet`，按 `timeseries-supervised-v1` 转换；配套 `benchmark_manifest.json` 和 `production_order.local.json` 在同一目录。当前生产单 URI 指向本机 Windows 路径。
- 首次探索验收：`evidence/acceptance.json` 是此前 Linux 验收报告的原样副本，不是本目录重新训练的结果。旧任务、模型和原报告仍在原验收目录；试跑不能作为精度达标证据。

在仓库根目录执行以下命令，可重新生成一个**新目录**下的订单和数据，不覆盖已收纳资料：

```powershell
.\.venv38\Scripts\python.exe -B -m scripts.prepare_etth1_benchmark `
  --csv benchmark/etth1/raw/ETTh1.csv `
  --sha256 f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066 `
  --output benchmark/etth1/prepared-new
```

换到 Linux、容器或其他主机时，在实际运行环境按其可见路径重新生成订单。切分、预测对齐和对照指标详见[落地计划](../../design/模型效果基准落地.md)。

后续选参使用 `python -B -m scripts.run_etth1_selection --csv benchmark/etth1/raw/ETTh1.csv --sha256 <上文摘要> --output benchmark/etth1/prepared-selection-new`。该命令会真实训练两个固定 CPU 候选，原留出行完全不进入订单。实际结果在 `prepared-selection-20261128/selection_report.json`；不要用其辅助区间或旧留出成绩重排候选。

## 冻结模型的 ETTh2 跨站独立复验（2026-12-02）

ETTh1 训练和选参均未使用 [官方 ETTh2](https://github.com/zhouhaoyi/ETDataset/blob/11ab373cf9c9f5be7698e219a5a170e1b1c8a930/ETT-small/ETTh2.csv)。本次预先固定输入时段 `[2018-04-01 00:00, 2018-06-01 00:00)`，最后一个时刻只作标签端点。冻结胜出 Run `d30e4f4b48fd`（学习率 `0.003`、第 6 轮）的选参报告、订单与 ONNX 摘要；不训练、不重新拟合归一化、不读取原 ETTh1 留出。跨站与同站是不同问题：本次不替代 ETTh1 同站、未见时段复验。

```bash
python -B -m scripts.verify_etth1_transfer \
  --selection benchmark/etth1/prepared-selection-20261128 \
  --output benchmark/etth1/prepared-etth2-transfer-new
```

输出目录必须是新的。可用 `--csv` 指定同一官方字节副本离线复现。脚本先写协议，再按官方 Git blob 校验源文件。每个非重叠 24 小时窗口从零状态开始，小时内回传 `h/c`；对 1,464 个配对点使用原始量纲、预测下一小时 `OT`，持续性基线为同一点的当前 `OT`。批量与逐窗口首个窗口推理一致；不使用未来输入，也不是递归多步预测。

| 61 窗口／1,464 点 | MAE | RMSE |
|---|---:|---:|
| 冻结 ETTh1 LSTM | 14.5736 | 15.9899 |
| 持续性基线 | 0.9633 | 1.3228 |

Ubuntu Python 3.8.20 / ONNX Runtime CPU 的报告存于本机 `prepared-etth2-transfer-20261202/acceptance.json`。冻结模型明显不及持续性；不回用本次 ETTh2 评估调参。若要补同站证据，另取得 ETTh1 未曾用过的同站数据段再验，不把看过的旧留出重新标成独立。

后续只在原验证集比较 `ΔOT=OT(t+1)-OT(t)` 候选：`python -B -m scripts.run_benchmark_validation_candidates lstm --output benchmark/etth1/prepared-delta-new`。候选 ONNX 直接输出变化量，评估时须加回当小时 `OT`；不是温度绝对值接口。Run `fa8faca87055` 在 2,088 个验证点的 MAE/RMSE 为 `0.41408/0.56916`，持续性 `0.40929/0.56969`。按预登记 RMSE 优先规则选中，但增益很小且 MAE 变差，不替换持续性建议，也未使用独立评估数据。
