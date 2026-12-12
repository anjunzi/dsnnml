# DSNNML 模型效果基准

此目录用于本机模型效果基准；`sample_data/` 继续只放最小链路样例。[执行与验收计划](../design/模型效果基准落地.md)记录阶段状态和适用边界。

| 子目录 | 基准 | 当前状态 |
|---|---|---|
| [etth1](etth1/README.md) | LSTM／ETTh1→ETTh2 | 已完成冻结模型跨站独立复验，未超过持续性；同站独立复验仍待 |
| [annulus-field](annulus-field/README.md) | GNN／环形场 | 原参考秩4回归及双已知参考联合秩8均已独立复验；必须明确参考类别，非未知物理泛化 |
| [cifar100](cifar100/README.md) | ResNet-18／CIFAR-100 | 官方训练集每类 10 张；CPU HTTP 链路与仅验证集选参已验，未做独立精度验收 |
| [skab](skab/README.md) | Transformer／SKAB | 无适配迁移、仅阈值校准及独立正常归一化适配均未过门槛；最新3实验误报55.4%/召回85%，不发布，下一步先补正常覆盖协议 |
| [sac-linear](sac-linear/README.md) | SAC／固定线性仿真 | CPU 回环 HTTP 与同初态评估已验收；SAC 未超过两个基线，非实机资格 |
| [pdebench-cnn](pdebench-cnn/README.md) | CNN／PDEBench 2D Darcy | 12 轮冻结候选在另 64 条官方样本上 MAE、RMSE 都优于对照；限空间均值，非密集场重建 |

每项落地后按 `README.md`（来源、用途、复现步骤）、`raw/`（原始数据）、`prepared/`（转换数据、清单、适用于当前主机的订单）、`evidence/`（验收报告）、`runs/`（新训练产物）组织。原始数据、主机专用订单和运行文件默认不进 Git 或服务镜像；分发数据前先核对来源条款。尚未取得的数据不放占位文件。

提交边界（2026-11-29）：本目录的忽略规则覆盖任意嵌套层级的`raw/`、`prepared*/`、`evidence/`和`runs/`，以及各基准下完整的`validation-first-*/`工作区（含选参/独立评估数据、订单、协议和报告）。README及规则文件仍可纳入源码审查；这些规则不会删除、移动或取消已经跟踪的文件，也不等于允许分发第三方数据。新验收输出应放入上述本地工作区；若需要交付某份报告，应另做脱敏/身份审查，不直接强制添加整个目录。
