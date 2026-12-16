# DSNNML 算法服务

**已冻结 · PAIR-20261214.1**｜[后端、前端、运维交付与联调清单](design/交付与联调清单-20261214-1.md)（包外修订 4，含勘误） · [运维部署](delivery/PAIR-20261214.1/04-运维部署操作手册.md) · [后端首单](delivery/PAIR-20261214.1/05-后端首单接入手册.md) · [前端实施与 07 响应示例索引](delivery/PAIR-20261214.1/06-前端实施速查手册.md)。先发修订清单、登记和核对单，再按目标环境验收。冻结不等于生产批准。

> **0.1.18 受控交付**：[本机交付核对单](deployment/docker/交付核对-20261214-1.md) · [唯一配对与核验要求](deployment/docker/交付版本.txt) · [离线启动](deployment/docker/QUICKSTART_OFFLINE.md) · [MinIO 训练和交付闭环](design/MinIO训练与交付闭环.md) · [状态](design/当前推进计划-20261124.md)。以封包后独立提供的登记和核对单为准，MinIO 由后端独立维护。

独立的模型设计、训练、评估、导出与推理服务，通过 HTTP/gRPC 与外部系统交互。
本仓库不实现正式前端、业务数据库、用户权限或审批平台。

**0.1.18**：CNN 参数预检与执行共用规则；Linux ResNet-18 支持本地单卡训练及独立 fresh 重训（不支持续训）；冻结 CNN→LSTM 支持单卡训练 LSTM 和完整轮恢复，批次恢复仍限 CPU。见[双端验收矩阵](sample_data/README.md)、[选卡方法](dsnnml/service/README.md#41-计算设备目录-v10)与[独立 CUDA 推理 SDK](dsnnml/inference/README.md)。随包 GPU 镜像用于训练，ONNX Runtime 使用 CPU。

当前目标为 **Python 3.8.20 / PyTorch 2.4.1 受控兼容基线**，限定离线/受控环境与可信输入，不是联网生产安全基线。[回迁验收记录](design/Python38受控回迁与清理记录.md)区分已验、待验与清理。旧版[20261213.2 核对单](deployment/docker/交付核对-20261213-2.md)仅用于追溯，**不能与当前版本混用**。检查点不兼容仍严格拒绝，不自动重训；Linux TPE暂停，WIN01待审、FMU暂缓。

## 快速入口

同网格时序、CNN→LSTM及限定场组合已有对象存储发布与严格仅交付恢复。**v1～v8是不同准入范围，不是直接升级号；均由维护者显式配置，默认关闭、限CPU/fresh/ONNX**。v5～v8进一步覆盖限定自定义CNN、保存LSTM/GNN定义及派生POD；不代表任意组合或继承权重。恢复不重训、不上传训练检查点；精确范围见[存储接入方案](design/对象存储接入方案与开发计划.md)，实际安装候选覆盖见[验收表](design/BASE-03b_安装交付一致性.md)。

| 要做什么 | 阅读入口 |
|---|---|
| 在离线 Ubuntu 服务器部署、修改端口 | [当前快速部署与端口映射](deployment/docker/QUICKSTART_OFFLINE.md)（[旧交付说明，仅追溯](deployment/docker/交付说明.md)） |
| 理解环境包与算法包如何分开交付 | [两份式离线交付方案](deployment/docker/SPLIT_DELIVERY.md) |
| 后端调用 API、理解请求与响应 | [API 接入总规范](design/API接入总规范.md)、[完整 HTTP 接口与示例](design/api/HTTP_API_REFERENCE.md) |
| 前端展示参数、状态和错误 | [外部团队任务与验收清单](design/外部团队任务与验收清单.md) |
| 准备数据、运行最小样例 | [sample_data](sample_data/README.md)、[六类操作流程](sample_data/WORKFLOWS.md) |
| 核对算法基准与复现记录 | [benchmark](benchmark/README.md)、[ResNet-18／CIFAR-100 的 Linux CPU/CUDA HTTP 接入](benchmark/cifar100/README.md)。该目录仅选入说明和忽略规则，不分发基准数据或训练结果；冒烟不等于精度或部署批准 |
| 接入 MinIO/S3 数据 | [动态版与三份订单](design/MinIO训练与交付闭环.md)；[预备版与限定 CPU 组合](design/S3生产输入接入指南.md)。默认不开启；输入资格不等于模型输出或生产批准 |
| 将模型产物写入对象存储 | [独立输出配置、状态及retry示例](design/对象存储接入方案与开发计划.md)：v1单LSTM、v2固定/显式场、v3同网格时序、v4预置CNN/LSTM；v5自定义CNN、v6保存LSTM、v7保存GNN、v8派生POD按限定合同启用。失败仅补发布、不重训；v1～v8 均限 CPU。v9 支持上方三条动态 CPU/CUDA 预置路径；不含任意组合及微调 |
| 查看已完成、未完成和当前验收 | [唯一执行队列](design/当前推进计划-20261124.md)、[当前基线](design/项目当前状态与交付基线.md)、[待确认项](design/未完成开发与待确认清单.md)；[原P1验收](design/P1交付收敛与需求复核.md)保留历史候选身份 |

## 离线交付

采用已确认的“两份交付包、一个算法服务容器”方案：

- **环境镜像包**：Python、系统运行库及锁定依赖；CPU/GPU 分版本。只有运行时身份与依赖均未改变时才能复用。
- **算法代码资料包**：算法安装包、配置、离线构建入口、Compose、样例及文档；随算法版本更新。

仅在环境复用检查通过后更新服务包。历史 **ENV-PY38-LINUX-AMD64-20261113.1**、**REL-0.1.16-20261114.1** 等旧[登记](deployment/docker/DELIVERY_VERSIONS.json)仅供追溯，不能作为当前核验依据。

维护者现可先运行环境复用与独立版本检查（[命令和边界](deployment/docker/SPLIT_DELIVERY.md#71-维护者先判定环境能否复用)），通过后验收新候选，再封存新release；静态判定不代替断网运行验收。

2026-12-06：用户已批准D119清单用于隔离CPU验收；Linux Python3.8安装候选的64依赖及限定HTTP/S3/gRPC链已验，**不是生产放行或新交付包**。旧环境复用仍需审查，不能只换release启用S3；默认47／59包不变，目标Ubuntu/GPU另验。见[当前验收覆盖与剩余计划](design/BASE-03b_安装交付一致性.md)和[S3配置命令](deployment/docker/SPLIT_DELIVERY.md#s3离线配置合同d1182026-12-04未制作交付包)。

目标流程：**核验两包 → 导入环境镜像 → 离线构建服务镜像 → Compose 启动 → 健康和样例预检**。
宿主运行算法不需要 Python，但需要 Docker Engine 与 Compose；GPU 另需宿主驱动及容器 GPU 支持。

历史 Python 3.8 环境仅更 release 的结果见[原交付验收](deployment/docker/release-only-acceptance-20261114.json)，不转计当前候选。Linux TPE 的[最后私有阶段证据](design/LinuxTPE成功导出后退出接管验收记录.json)按原候选保留；自动推进暂停，公开 Linux 入口仍关闭。WIN01待审、FMU暂缓。
现有 `scripts.offline_delivery` 仍是完整服务镜像联合包流程，不能冒充新两份式工具。
本轮目标为本机 WSL，验收镜像不替代正式交付包。历史两包须成套使用，不混入新源码，操作见[快速部署](deployment/docker/QUICKSTART_OFFLINE.md)与[分步规范](deployment/docker/SPLIT_DELIVERY.md)。

## 算法与模型

支持受控单模型结构设计和已接通的组件组合；LSTM、CNN（1D/2D/3D）、GNN、Transformer、SAC、降维／POD及固定场模型等能力以当前服务能力接口为准。
保存组件定义不等于已经训练；组合图可画出也不等于执行器支持任意 DAG。
一张生产单绑定模型方案和数据版本，每次执行形成独立 Run。

先 `POST /production-orders/validate`，通过后再 `POST /production-orders`；用 `GET /jobs/{id}` 查询执行状态。
失败重试先检查来源资格，不得因恢复被拒绝就自动从头训练。
继承权重、失败续训和仅交付恢复的边界见[操作流程](sample_data/WORKFLOWS.md)。

## 本地检查与开发

使用锁定依赖齐全的 Python 3.8.20 环境（Windows入口 `.venv38`），在仓库根目录执行：

Windows先运行 `.\.venv38\Scripts\Activate.ps1`，或直接使用该目录的`python.exe`。Linux使用独立、依赖齐全的3.8环境，不修改WSL系统Python；Windows环境不可供Linux进程使用。

**不要直接使用未核对的系统`python`。** 本机PATH优先指向其它工具/Conda环境，并非本项目的`.venv38`。Windows建议始终显式调用：

```powershell
.\.venv38\Scripts\python.exe -B -c "import sys; assert sys.version_info[:2] == (3, 8); print(sys.executable, sys.version)"
.\.venv38\Scripts\python.exe -B -m pip check
.\.venv38\Scripts\python.exe -B -m scripts.prepare_sample_data --check
```

下列通用`python`示例均指已核对的3.8解释器。Linux本机两个保留3.8环境及用途见[环境记录](design/Python38受控回迁与清理记录.md)；禁止为获得通过结果临时改用3.12。检查失败应保留回执并修复3.8基线，不升级锁定版本掩盖问题。

```bash
# 只读核对仓库样例；不训练、不启动服务
python -B -m scripts.prepare_sample_data --check

# 生成目标服务可读的新请求；目录必须不存在，不训练
python -B -m scripts.prepare_sample_data --output-dir /absolute/new/sample-directory

# 本地开发服务；不是生产部署或计划停机恢复入口
python scripts/serve.py --host 127.0.0.1 --port 8080 \
  --jobs-dir /absolute/dedicated/jobs --execution-mode process
```

CPU 开发依赖见 `requirements-py38.txt`，服务闭包见 `deployment/docker/requirements-*-py38.lock`。S3使用独立固定清单 `deployment/validation/requirements-s3-py38.txt`。`requirements-cuda-py38.txt` 仅为 GPU 候选，不是已验收的完整 GPU 环境；不得和 CPU Torch 锁同时安装。不要按未锁定最新版本安装。
样例请求中的文件 URI 必须对算法进程可见；容器里的路径与宿主路径不能混用。

## 职责与安全边界

- 算法服务维护模型、执行器、校验、Run、恢复和算法 API；业务后端负责数据物化、幂等提交及业务关联。
- 前端使用能力目录与预检结果展示可选项，不自行声明训练、恢复或发布资格。
- 数据方提供不可变版本、变量／单位、时间／坐标顺序及来源信息；不直接读写算法任务库。
- 数据和任务目录独立持久化；更新镜像不覆盖旧模型或恢复凭据。普通 Compose 重建不提供跨容器恢复资格。
- Python 3.12 仅保留历史验收证据，已移除项目环境包及旧容器。实际数据与模型保留，详见[清理记录](deployment/docker/清理记录.md)。FMU暂缓、WIN01待审。本机通过不等于目标环境或生产批准。

详细架构及原阶段记录保留在[项目说明与历史记录](项目说明与历史记录.md)。当前结论以能力接口、专题规范和开发计划首节为准，不累加历史候选的通过数。
