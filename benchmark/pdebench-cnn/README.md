# CNN／PDEBench 2D Darcy 空间均值回归

本基准用现有 `CNNFieldEncoder`（二维网格 → 全局向量）读取 Darcy 系数场并预测**解场的空间均值**。这不是逐像素解场预测，不是 PDEBench 榜单任务，也不改 ResNet 图像分类或生产训练器。

数据源是 [PDEBench 官方下载目录](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_download/README.md#2d-darcy-flow-eqn)指定的 [DaRUS 2D Darcy β=1.0 文件](https://darus.uni-stuttgart.de/api/access/datafile/133219)。适配器固定取源行 `[0,96)`，以 64/16/16 切分训练、验证、独立评估。输入 `nu` 从 `128×128` 做 `4×4` 块均值到 `32×32`；标签是原分辨率 `tensor[:,0]` 的均值。固定训练预算 4 轮，不拿评估成绩回调配置。基线只用 64 个训练标签的均值，在同一批 16 条评估样本上比较 MAE/RMSE。

## 准备与复现

在现有 Python 3.8.20 CPU 环境运行。HDF5 转换另需 `h5py==3.11.0`，仅用于基准，不加入算法服务依赖或交付包。在本机隔离验收目录准备的读取器在 `.artifact-work/pdebench-h5py38-20261202`，使用时加到 `PYTHONPATH`。

```bash
PYTHONPATH=.artifact-work/pdebench-h5py38-20261202 python -B -m scripts.prepare_pdebench_cnn \
  --official-range --output benchmark/pdebench-cnn/prepared-official-new

python -B -m scripts.verify_minimal_cnn_dataset --transport http \
  --request benchmark/pdebench-cnn/prepared-official-new/production_order.local.json \
  --jobs-dir benchmark/pdebench-cnn/prepared-official-new/runs \
  --report benchmark/pdebench-cnn/prepared-official-new/acceptance.json
```

范围模式限额 48 MiB，要求 HTTPS、固定对象 ETag 和精确 `206 Content-Range`，不会回退到整包下载。它不是整文件校验：清单记录对象标识、取得的字节数及派生 NPZ 的 SHA-256。若服务器不支持，改为对已有本地文件使用 `--source-hdf5`（检查官方整文件 MD5、记录 SHA-256）。没有官方数据也可改用 `--synthetic`，结果必须标注为链路冒烟。目标目录必须是新的；数据、训练产物与证据不随仓库分发。

验收复用现有数据、图和整单预检、任务提交、模型卡和 ONNX；比较批量与单条推理，并核对下载模型重算的逐变量 RMSE。

2026-12-02 D-40来源绑定修补：本地`--source-hdf5`先按1 MiB块复制到私有临时快照，同流校验MD5/SHA-256，然后仅解析该快照，避免校验后原文件被原地改写造成来源不一致。最多接受2 GiB减1字节；临时目录需额外容纳一份源文件（此官方整文件约1.31 GB），完成或失败均关闭清理本次临时快照，不删除原数据。空间不足即失败，不回退解析活动源文件。范围模式仍按原48 MiB限额及ETag执行，本批未重新下载或训练，以下数值仅为既有历史结果。

## 官方子集验收（2026-12-02）

从 DaRUS 对象范围读取 `14,684,552` 字节（约 14.0 MiB），未下载 `1,310,724,488` 字节的整文件，也未验证整文件 MD5。Ubuntu Python 3.8.20 回环 HTTP Run `f0eec503e8c1` 通过。原始来源、切分和派生 NPZ 摘要记录在本机 `prepared-official-20261202/benchmark_manifest.json`，训练与下载验收记录在同目录 `acceptance.json`。

| 16 条评估样本 | MAE | RMSE |
|---|---:|---:|
| CNN ONNX | 0.06854 | 0.10720 |
| 训练均值基线 | 0.07946 | 0.09930 |

CNN 降低了 MAE，但 RMSE 高于基线，不能宣称全面胜出。若继续改进，先按训练／验证误差检查较大偏差，冻结新配置后再锁定未查看的独立样本；不回用这 16 条调参。Linux 20 项转换、范围保护和 Git 边界检查通过；Windows 8 项通过、1 项因没有本地 HDF5 读取器而跳过。

## 后续验证候选

`python -B -m scripts.run_benchmark_followup cnn --output benchmark/pdebench-cnn/prepared-followup-new` 比较训练均值、冻结原 CNN、延长至 12 轮的 CNN、以及原 CNN 向训练均值固定收缩 50%。训练／验证分区不变，原评估 16 条未进入订单；服务强制的测试数组以训练行混合的合成辅助数据填充，不用于排序。第一次尝试在训练前因不适用的提前停止字段失败，保留原回执；去掉该字段后无其它修改。

Run `b231b970288f` 的 12 轮候选验证 MAE/RMSE `0.04756/0.07910`，低于训练均值 `0.06273/0.08736`、原 CNN `0.06236/0.09828` 和收缩方案 `0.05830/0.09062`。按预登记 RMSE 优先规则冻结 12 轮候选；这批只有 16 条验证行，未授独立精度资格。后续固定未查看的新官方源行，再在同一批样本比训练均值；任务仍是空间均值。证据见 `prepared-followup-20261202-b/validation_report.json`。

## 冻结候选独立复验

```bash
PYTHONPATH=.artifact-work/pdebench-h5py38-20261202 python -B -m scripts.verify_darcy_followup \
  --output benchmark/pdebench-cnn/prepared-frozen-independent-new
```

先固定候选 ONNX、验证报告、原始训练数据摘要，以及官方对象的 ETag 和大小，再范围读取源行 `[256,320)`。这 64 行与过去的 `[0,96)` 不重叠。在同一批样本上比较 12 轮候选、原 4 轮模型及原训练集均值，不训练、不按复验结果选参。主要指标 RMSE，辅助指标 MAE；仍是同一 Darcy 文件的独立行段，不是跨工况泛化、整场或官方榜单验证。

2026-12-03：Ubuntu Python 3.8.20 CPU 复验通过。范围传输 `11,538,824` 字节，未下载或校验整文件；校验到原官方对象 ETag 与大小一致。候选和原模型各自的批量输出与首条单独推理一致。21 项转换、范围读取和 Git 边界回归通过。

| 64 条独立样本 | MAE | RMSE |
|---|---:|---:|
| 冻结 12 轮 CNN | 0.04293 | 0.07658 |
| 原 4 轮 CNN | 0.05883 | 0.09368 |
| 训练均值 | 0.06565 | 0.08864 |

冻结候选在本次标量任务上两项均优于训练均值和原模型；对训练均值的 RMSE 降幅约 13.6%。本机证据 `prepared-frozen-independent-20261203/acceptance.json` 已保留。这一行段现已查看，不得再作下一轮独立证据。

## 合成冒烟（2026-12-02）

Ubuntu Python 3.8.20 通过真实回环 HTTP，Run `3d27066cf681`。合成 CNN 的 MAE／RMSE 为 `0.0043193 / 0.0054841`；训练均值对照为 `0.0040829 / 0.0054552`。仅说明链路可工作，不代表 PDEBench 或工程精度。证据见本机 `prepared-smoke-20261202/acceptance.json`。
