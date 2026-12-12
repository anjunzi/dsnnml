# Python 3.12 CPU 验收候选登记

2026-11-23｜`CPU-PY312-20261123.1` 是工作区验收候选编号，不是 Git tag、安装包、交付版本或生产批准。登记的是当前混合工作区的实际字节；暂停文件仍在盘上，仅从验收执行范围排除，没有造出物理剥离后的工作树。本批不打包、不部署、不发布、不修改暂存区，不触碰任务或模型。

后续P0-2补充：[固定副本受影响回归](Python312CPU受影响回归验收.md)两平台各382通过、4个GPU跳过。因验收期间其它会话新增S3代码，已按本清单复制普通独立目录复验；副本中的暂停文件仍保留但不执行，不能将此资格转给新增代码。以下P0-1“仅登记”的结论保留原批次语义。

## 源码与依赖身份

- Git 基点 `050e9feaf9f76c76672238f068f9aea7a875295a`；不能只按此提交校验脏工作区。2,299 项源码/测试/合同/配置/样例/部署输入的聚合 SHA-256：`1e02970977da50c92e0cfcace7851cff065c2e5ec95270b2eb1016708cb84ae7`。
- 复用 `scripts.audit_execution_context.snapshot`，另纳入 Git 可见部署、样例、示例、CI 和根配置；单列 Git 路径状态、文件字节及索引条目摘要。排除任务、模型、Git 数据、解释器目录、缓存、旧归档与本记录所在的 `design` 资料（资料独立核对）。聚合算法是把按路径排序的 `{path,size,sha256}` 数组用 UTF-8 规范 JSON（键排序、无排版空白）编码后计算 SHA-256。
- CPU 依赖以 `requirements-py312.txt` 与其引用的 service/gRPC/Optuna 锁为准。Windows 使用现有 `.venv312`，Linux 使用现有断网 Debian 容器 `/opt/candidate`；不是目标 Ubuntu，也不是全新安装。CPython `3.12.16`、PyTorch `2.15.0+cpu`；CUDA 与 FMU 不纳入这次资格。环境报告分别记录实际发行版和解释器摘要、当前含平台条件的锁及本地受审轮子来源，和源码指纹分开，不把依赖版本核对写成安装目录全部字节验证。
- 本机回执位于 `.artifact-work/`，前缀 `p0-1-cpu-`。`source-before`/`source-after` 分别记录前后输入和索引；`archives` 核对本地 wheel 与两份旧包；`history` 登记既有选择与阴性场景；两个平台的 `env` 独立记录环境。脚本 `p0_1_cpu_candidate_20261123.py` 保留在同目录。原有回执不改、不叠加计数。

## 暂停项归属

| 类别 | 登记与处置 |
|---|---|
| Linux TPE 功能变更，9 个路径 | `dsnnml/service/` 下 `linux_tpe_postexport.py`、`linux_tpe_reconcile.py`、`tpe_cnn_execution.py`、`tpe_delivery_reservation.py`、`tpe_manager.py`、`tpe_retry_authority.py`、`tpe_retry_preparation_supervision.py`、`tpe_selection_supervision.py`，及 `tests/service/test_linux_tpe_selection_supervision.py`。其中 `linux_tpe_postexport.py` 同时有已暂存新增版本和后续未暂存修改（`AM`），原样保留。 |
| 搜索相邻机械改动，7 个路径 | `tpe_cancellation.py`、`tpe_failure_completion.py`、`tpe_queue.py` 的 UTC 拼写；3 个测试文件的导入/fixture 写法；1 份异常检测搜索样例 README 的运行时说明。单列而不当作 TPE 功能推进。 |
| 暂停前证据 | [成功导出后退出接管](LinuxTPE成功导出后退出接管验收记录.json) 保留原候选身份及阴性回执；不迁授给本编号。 |

普通订单、预检、恢复等共享代码仍在候选指纹内，普通 CPU 验收不因此转为 TPE 验收。公开 Linux TPE 入口不放开；后续必须单独决定何时恢复、如何复验，以及是否提交已暂存修改。

## 证据口径与下一步

- 前期迁移、静态批次与 TPE 记录只按各自源码、环境和选择引用。文件 SHA-256 证明目前可重取同一份回执，不能证明历史执行发生在此工作区；旧的失败、Windows 原生门禁失败以及跳过结果保留。
- **P0-1 实际收尾**：Windows 核对 73/73 个受审依赖版本与 69/69 个平台适用开发锁项；Linux 核对 71/71 个受审依赖版本，开发锁 66/67 项吻合，仅未安装 Ruff（静态检查工具，不影响本次 CPU/Pytest 合同）。`pip check` 两端均通过。对应的 73/71 个本地 wheel 均与既有摘要和大小一致；未安装或升级依赖。Windows editable 的同版本 `dsnnml` 源码与安装元数据均已记录，不作为两个运行版本。Linux 环境是只读挂载源码的断网容器，验收结束后已停止并保留。
- Windows 最终 67 项文档/API/环境上下文合同、Linux 14 项定向合同通过；不相加重叠项。Windows 首轮 66 通过、1 项历史迁移链接检查失败，补齐文档出处后原范围复验通过，首轮 XML 保留。307 份文档的链接和 JSON 检查零错误；16 份静态生产请求及 4 份仅预检请求通过，不执行样例训练。
- 15 份历史回执均已核对存在并登记摘要。两份旧归档的实际大小和 SHA-256 与冻结登记一致。2,299 项输入、Git 基点、索引条目及暂停项前后一致；新验收回执摘要汇总见 `.artifact-work/p0-1-cpu-close-20261123.json`。本轮只改指导文档和本机验收记录，不改算法源码和 OpenAPI。
- 本批仅进行候选登记、环境及非训练合同核对；不等同全模型 Windows/Linux 回归或新发布资格。后续在独立临时目录验证普通单、严格恢复、ONNX 和 HTTP/gRPC；只有源输入与环境身份匹配才能把新结果归入此候选。若输入变化，先重新登记，不覆盖此编号。
- 两份旧交付继续按[原版本登记](../deployment/docker/DELIVERY_VERSIONS.json)独立使用，不与此候选混装。WIN01待审、FMU暂缓；GPU、目标 Ubuntu、真实 S3 和正式交付另行验收。
