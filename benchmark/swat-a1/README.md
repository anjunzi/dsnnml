# Transformer／SWaT A1 离线异常检测基准

> 历史资料：因无法取得官方授权，现行 Transformer 基准改为 [SKAB](../skab/README.md)。保留本目录的离线适配器及合成验收，不再把 SWaT 数据申请作为开发前置条件。

已实现本地输入适配和合成闭环；真实 SWaT A1 尚未验收。[iTrust 数据说明](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)标明 A1（2015 年 12 月）包含正常时段及带标签的评估时段。按[官方入口](https://www.sutd.edu.sg/itrust/request-for-datasets/)申请，在获得授权的环境里使用；[使用条款](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/)禁止转发数据。CSV、派生窗口以及含样本明细的报告不要提交 Git 或放入交付包。

## 数据方准备什么

提供两个已授权、已规范化的单行记录 UTF-8 CSV：`normal.csv` 和 `evaluation.csv`。列顺序必须为 `timestamp_s,<按计划排序的变量...>,label`；时间转换为同一时区约定的整数秒，标签为 `0`（正常）或 `1`（异常）。不要求数据方提供攻击操作、网络流量或设备配置。原始 Excel/CSV 的表头、时间格式和标签转换不由本适配器猜测，原始版到规范化副本的来源链由数据方留存。

在看模型成绩前冻结 `plan.json`。以下为字段示意，SHA-256 占位符与行范围须换成经审核的实际值；行号不含表头，零基、左闭右开，`test` 指第二份文件：

```json
{
  "source_kind": "owner-normalized-swat-a1",
  "normal_sha256": "<64位小写摘要>",
  "evaluation_sha256": "<64位小写摘要>",
  "sensors": ["signal_a", "signal_b", "signal_c"],
  "seq_len": 8,
  "ranges": {"train": [0, 128], "calibration": [128, 192], "test": [0, 64]}
}
```

三个分区时间严格先后、分区内每秒一行；不跨分区、不断点拼接、不插值。窗口不重叠，任一行异常即标记该窗口为异常；正常训练与校准拒绝正标签，评估必须有两类窗口。单个区间最多 16,384 行，且必须是完整窗口。文件摘要和读取的记录来自同一数据流。数值标签检查不等于来源真实性或正常工况审计。适配器不会挑选评估区间；不要按初次成绩重选范围。

```bash
python -B -m scripts.prepare_swat_benchmark --normal benchmark/swat-a1/raw/normal.csv \
  --evaluation benchmark/swat-a1/raw/evaluation.csv --plan benchmark/swat-a1/raw/plan.json \
  --output benchmark/swat-a1/prepared-a1-new
```

输出固定版本的 `window-anomaly-v1` NPZ、摘要/分区清单和服务本地订单。合成准备使用以下完整命令；两个目录均须不存在，且互不包含，避免先生成CSV时创建了待输出目录。不要覆盖原来的验收目录。

```bash
python -B -m scripts.prepare_swat_benchmark \
  --fixture-dir benchmark/swat-a1/prepared-smoke-raw-new \
  --output benchmark/swat-a1/prepared-smoke-new
```

下方验收命令如用于此合成数据，应将`prepared-a1-new`全部替换为`prepared-smoke-new`。准备命令本身不训练，也不读取真实SWaT。

## CPU 验收

```bash
python -B -m scripts.verify_minimal_anomaly_dataset \
  --request benchmark/swat-a1/prepared-a1-new/production_order.local.json \
  --jobs-dir benchmark/swat-a1/prepared-a1-new/runs \
  --report benchmark/swat-a1/prepared-a1-new/acceptance.json
```

通过现有数据和图预检、提交、轮询、异常检测模型卡及 ONNX 下载。归一化拟合仅使用正常训练窗；固定 2 轮，不用评估窗选配置；阈值使用正常校准窗分数的第 95 百分位，`score > threshold` 报警。验收重算卡片阈值和 ONNX 窗口混淆矩阵、误报率及召回；不做异常片段回填，不把窗口指标解释成事件检出率或实时检测性能。

2026-12-02：Ubuntu Python 3.8.20 通过进程内 HTTP 路由和独立 CPU 节点验收，Run `027fb294b3ac`（16 训练／8 校准／8 评估窗口）。复用同一 Run 下载的 ONNX 重算阈值与指标；4 个异常窗口检出 1 个，4 个正常窗口均未报警。仅为合成冒烟，不能推断真实误报率或检出能力。回执保存在本机 `prepared-smoke-20261202/acceptance.json`。Windows Python 3.8 的转换与 Git 边界共 19 项检查通过；未重新验证真实 SWaT、GPU、生产部署或真实 TCP 服务。
