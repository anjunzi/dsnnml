# Python 3.12 CPU 受影响回归（本轮 P0-2）

日期：2026-11-23。基准为 [CPU-PY312-20261123.1](Python312CPU验收候选登记.md)，不是新发布版本。本记录只描述明确选择的 CPU 场景，不代表全仓、全部组件设计/候选模式、任意历史任务或目标 Ubuntu 资格。

## 范围与执行控制

先核对源码聚合摘要 `1e02970977da50c92e0cfcace7851cff065c2e5ec95270b2eb1016708cb84ae7`、Git 基点和索引身份；不得仅用 HEAD 代替工作区。主矩阵选择记录在本机 `.artifact-work/p0-2-cpu-windows-20261123/selection.json`，Linux 同范围位于 `runtime-torch215-linux-20261121/p0-2-cpu-linux-final-20261123/selection.json`，六组分别为：

| 组 | 验收目的 |
|---|---|
| models-data-onnx-grpc | 预置模型最小前向/重建、数据读取校验、LSTM状态动态批轴、签名、受控制品物化以及真实本机gRPC；复用220项选择，但本轮重新运行 |
| orders-preflight | 普通生产单事务/并发读取、统一预检与Shape、POD整单输入；不把语法或输入通过当全部数值/物理资格 |
| metrics | 小量纲回归、流式/逐变量一致性、无效R²/MAPE拒绝与成功训练不等于验收通过 |
| lstm-cnn-recovery | 预置LSTM有效/缺失/身份/模型NaN/优化器NaN来源，CNN和Transformer异常检测真实CPU/HTTP恢复 |
| fixed-recovery | Joint、同网格POD/LSTM、SAC及固定FieldSurrogate的有效恢复、损坏来源拒绝、连续失败和完成后仅交付等选定场景 |
| combinations | 冻结CNN→LSTM预置/自定义来源HTTP交付、GNN固定图的CPU原生快照/ONNX，不外推组合GPU |

另补独立POD/DMD、Krylov/BT、RBF与模态补偿的7项小数据交付/恢复检查，选择为 `test_service_e2e.py` 的两类独立生产单、`test_rbf_execution.py`与`test_modal_execution.py`。全部临时任务放在独立验收目录，保留测试源数据、产物、XML、告警和失败记录，不改用户现有任务或历史来源。

Windows `.venv312` 与 Linux `/opt/candidate` 保留 Python3.12.16/Torch2.15 CPU。单线程数学库、CUDA不可见；现有gRPC入口约束不变。主矩阵原220项组外层180秒，新增普通组外层300秒，仅是验收进程上限，**不修改服务或测试内部期限**；超时不得记通过。Linux容器断网、仓库只读，验收输出卷独立；不安装、不部署、不运行暂停的Linux TPE。

## 环境与阴性记录

Linux首次在调用验收工具时因容器无Git而退出，尚未执行算法测试，日志 `.artifact-work/p0-2-cpu-linux-20261123.log`保留。没有安装Git：改为容器内逐项核对P0-1清单中的全部文件字节，宿主负责核对新增路径、HEAD和索引；容器报告明确标注Git字段来自宿主，不假称容器实测。

两平台受审依赖版本及`pip check`均与P0-1一致；Linux仅缺开发锁中的Ruff，仍不授完整开发环境资格。对应 `.artifact-work/p0-2-cpu-windows-env-20261123.json`和`p0-2-cpu-linux-env-20261123.json`。版本核对不是已安装文件完整摘要或全量安全审查。

首轮 Windows 六组所选测试全部通过，但源码前后围栏拒绝绑定：测试期间工作区被其它工作新增 `dsnnml/service/s3_artifact_store.py` 与 `tests/service/test_s3_artifact_store.py`。没有覆盖、删除、暂存这些文件，也没有把首轮结果当当前混合工作区整体通过。P0-1清单中的原2,299项逐项摘要仍吻合，故以该清单复制独立普通目录 `.artifact-work/runtime-torch215-linux-20261121/p0-2-fixed-source-20261123` 重验；这不是wheel/ZIP/Docker交付包。副本不含新增S3文件，仓库原有暂停文件按登记保留但不执行。其结果仅绑定原 `CPU-PY312-20261123.1`，不迁授给并发S3改动。

## 结果登记

**本轮 P0-2 已完成限定范围验收**，结果属于原候选的精确副本，不属于并发更新后的整个工作区。两平台各386个用例：**382通过、4个GPU跳过，0失败/错误**，以XML中类名和用例名逐项去重，平台之间不累加。未重复WIN01正常导入路径，未重新训练旧来源；暂停TPE功能仍单列。

| 固定副本最终组 | Windows通过/跳过 | Linux通过/跳过 |
|---|---:|---:|
| 模型/数据/ONNX/gRPC | 220 / 0 | 220 / 0 |
| 普通订单及统一预检 | 48 / 0 | 48 / 0 |
| 流式及逐变量指标/验收门禁 | 66 / 0 | 66 / 0 |
| LSTM/CNN/异常检测严格恢复 | 13 / 2 | 13 / 2 |
| Joint/同网格/SAC/Field固定恢复 | 24 / 0 | 24 / 0 |
| CNN→LSTM/GNN交付 | 4 / 2 | 4 / 2 |
| POD/DMD/ROM/RBF/模态交付补验 | 7 / 0 | 7 / 0 |

最终索引 `.artifact-work/p0-2-cpu-close-20261123.json`记录选择摘要、各组XML摘要、两端运行环境、原候选字节及宿主新增/修改的未覆盖路径。两端全部2,299项副本输入与P0-1摘要相同，环境版本与P0-1和本轮中间观察一致，`pip check`通过，Linux Ruff缺失边界保留。Git索引和暂停TPE归属未改；两份旧ZIP完整SHA-256仍相同。测试告警（旧导出器、LSTM批量及Transformer结构提示）保留于原日志，不忽略或冒充零告警；没有修改算法代码、依赖或内部超时以获得通过。

验收后只读检查容器仅剩等待进程，再停止并保留原专用容器，状态`exited`；保留所有副本、最小合成测试模型与回执。固定副本不是安装包或正式交付，未运行GPU、Linux TPE或真实业务数据。

副本重验采用 `.artifact-work/p0-2-fixed-win-20261123/` 和 `.artifact-work/runtime-torch215-linux-20261121/p0-2-fixed-linux-20261123/` 两个结果目录；独立交付补验XML为 `p0-2-fixed-extra-win-20261123.xml` / Linux卷内 `p0-2-fixed-extra-linux-20261123.xml`。不要将前面 `p0-2-cpu-*` 的首轮日志和通过数叠加。首轮Linux同样在最终逐项核对时检出原工作区并发修改，不被追认为固定副本通过。

固定副本的 OpenAPI 复验与登记快照一致：134个HTTP操作、249个Schema；`.artifact-work/p0-2-fixed-openapi-20261123.json`。原工作区如继续增加或修改源码，须独立登记和验收；P0-2不声称“当前所有文件都未变”。已暂停TPE文件及Git索引仍由宿主单列，副本只以登记的文件字节作为实际执行输入。

## 保留边界与后续

本期不包含真实S3/生产桶、GPU及驱动、FMU、目标Ubuntu、并行/多目标TPE或未知停止资格，不生成两份式归档、不发布、不自动提交推送。后续先把其它会话S3增量与原候选做差异审查和新身份登记，再补新路径合同，不能直接复用本次资格。S3专项的最新进度另见其开发记录，不由本次CPU结果批准；跨版本训练状态不兼容继续严格拒绝，不自动补字段或从头训练。其它候选/架构组合、批次恢复、任意长期/多实例/跨宿主等未选定模式不因本次矩阵自动关闭。
