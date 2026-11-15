# DSNNML 算法服务

独立的模型设计、训练、评估、导出与推理服务，通过 HTTP/gRPC 与外部系统交互。
本仓库不实现正式前端、业务数据库、用户权限或审批平台。

## 快速入口

| 要做什么 | 阅读入口 |
|---|---|
| 在离线 Ubuntu 服务器部署、修改端口 | [逐步交付说明](deployment/docker/交付说明.md)、[部署入口](deployment/docker/README.md) |
| 理解环境包与算法包如何分开交付 | [两份式离线交付方案](deployment/docker/SPLIT_DELIVERY.md) |
| 后端调用 API、理解请求与响应 | [API 接入总规范](design/API接入总规范.md)、[完整 HTTP 接口与示例](design/api/HTTP_API_REFERENCE.md) |
| 前端展示参数、状态和错误 | [外部团队任务与验收清单](design/外部团队任务与验收清单.md) |
| 准备数据、运行最小样例 | [sample_data](sample_data/README.md)、[六类操作流程](sample_data/WORKFLOWS.md) |
| 查看已完成、未完成和当前验收 | [开发计划](design/算法服务演进计划.md)、[P1 验收记录](design/P1交付收敛与需求复核.md) |

## 离线交付

采用“两份交付包、一个算法服务容器”：

- **环境镜像包**：Python 3.8、系统运行库及锁定依赖；CPU/GPU 分版本，依赖不变时复用。
- **算法代码资料包**：算法安装包、配置、离线构建入口、Compose、样例及文档；随算法版本更新。

当前交付：环境 **ENV-PY38-LINUX-AMD64-20261113.1**，算法 **REL-0.1.16-20261114.1**，见[版本与摘要登记](deployment/docker/DELIVERY_VERSIONS.json)。原环境包不变，新release已完成本机限定离线验收并封存；源码冻结`e2c3e33`，之后的结果说明外置维护，不回写ZIP。

维护者现可先运行环境复用与独立版本检查（[命令和边界](deployment/docker/SPLIT_DELIVERY.md#71-维护者先判定环境能否复用)），通过后验收新候选，再封存新release；静态判定不代替断网运行验收。

目标流程：**核验两包 → 导入环境镜像 → 离线构建服务镜像 → Compose 启动 → 健康和样例预检**。
宿主运行算法不需要 Python，但需要 Docker Engine 与 Compose；GPU 另需宿主驱动及容器 GPU 支持。

同环境仅更release已验：新 CPU/GPU 镜像各两条最小 HTTP 链路、各七项断网 gRPC 通过，见[交付验收记录](deployment/docker/release-only-acceptance-20261114.json)。Linux CPU串行TPE仍为内部验收：监督预算已贯通正常交付及导出／发布失败后的仅交付恢复；已验取消窗口保留完整费用和部分产物，原预算可查不等于可继续执行，取消任务不可失败重试。持续目标按[当前计划](design/算法服务演进计划.md)推进，不设小时任务；其它取消／退出、预算、默认调度、队列及正向HTTP尚未全部闭合，公开Linux入口保持关闭，不回写封存release。
最新私有增量：根及训练恢复子 Run 的选择强制取消已贯通原请求、监督停止、完整计费和 canceled 闭合；两条强化 CPU／HTTP 查询与重试拒绝链通过，取消不可重试，祖先和预算保留。Linux／Windows 相关合同各84项通过，同候选3项相邻回归通过。合作取消、真实耗尽、自动接管／队列及正向 HTTP 仍待，公开 Linux 不开放，见[本批证据与剩余范围](design/LinuxTPE选择强制取消验收记录.json)。
现有 `scripts.offline_delivery` 仍是完整服务镜像联合包流程，不能冒充新两份式工具。
用户已确认本轮生成两份交付包；目标 Ubuntu/GPU 配置及正式部署批准单独确认。见[快速部署](deployment/docker/QUICKSTART_OFFLINE.md)与[分步规范](deployment/docker/SPLIT_DELIVERY.md)。

## 算法与模型

支持受控单模型结构设计和已接通的组件组合；LSTM、CNN（1D/2D/3D）、GNN、Transformer、SAC、降维／POD及固定场模型等能力以当前服务能力接口为准。
保存组件定义不等于已经训练；组合图可画出也不等于执行器支持任意 DAG。
一张生产单绑定模型方案和数据版本，每次执行形成独立 Run。

先 `POST /production-orders/validate`，通过后再 `POST /production-orders`；用 `GET /jobs/{id}` 查询执行状态。
失败重试先检查来源资格，不得因恢复被拒绝就自动从头训练。
继承权重、失败续训和仅交付恢复的边界见[操作流程](sample_data/WORKFLOWS.md)。

## 本地检查与开发

使用已有、锁定依赖齐全的 Python 3.8 环境，在仓库根目录执行：

```bash
# 只读核对仓库样例；不训练、不启动服务
python -B -m scripts.prepare_sample_data --check

# 生成目标服务可读的新请求；目录必须不存在，不训练
python -B -m scripts.prepare_sample_data --output-dir /absolute/new/sample-directory

# 本地开发服务；不是生产部署或计划停机恢复入口
python scripts/serve.py --host 127.0.0.1 --port 8080 \
  --jobs-dir /absolute/dedicated/jobs --execution-mode process
```

依赖基线见 `requirements-py38.txt`、`requirements-cuda-py38.txt` 和 `deployment/docker/` 下锁文件；不要按未锁定最新版本安装。
样例请求中的文件 URI 必须对算法进程可见；容器里的路径与宿主路径不能混用。

## 职责与安全边界

- 算法服务维护模型、执行器、校验、Run、恢复和算法 API；业务后端负责数据物化、幂等提交及业务关联。
- 前端使用能力目录与预检结果展示可选项，不自行声明训练、恢复或发布资格。
- 数据方提供不可变版本、变量／单位、时间／坐标顺序及来源信息；不直接读写算法任务库。
- 数据和任务目录独立持久化；更新镜像不覆盖旧模型或恢复凭据。普通 Compose 重建不提供跨容器恢复资格。
- Python 3.8 保留，FMU 暂缓，WIN01 待审；本机通过不等于目标环境或生产批准。

详细架构及原阶段记录保留在[项目说明与历史记录](项目说明与历史记录.md)。当前结论以能力接口、专题规范和开发计划首节为准，不累加历史候选的通过数。
