# 完整服务镜像联合包流水线

2026-11-13：本页描述现有`python -m scripts.offline_delivery`，其产物为完整服务镜像联合包，不是“环境镜像包＋算法代码资料包”。拆分入口为`python -m scripts.split_delivery`，操作见[SPLIT_DELIVERY](SPLIT_DELIVERY.md)。保留本入口和原回执，不把原prepare/build/export改称拆分。P1限定CPU范围已闭合，用户已确认本轮生成新两份包。下段为历史清理时点约束，不覆盖本次授权；本机镜像库检查发现旧镜像已不在，历史身份不证明当前存在。

当前执行约束（2026-11-12）：按用户要求，两份历史Docker归档和重复上下文／验收工具副本已清理，详见[本轮清理台账](workspace-cleanup-p02-20261112.json)。最新P0-1 CPU/GPU镜像、来源与验收记录保留；旧delivery.json记录历史导出身份，不代表images.tar仍存在。**P1完成且用户再次确认前，不构建、导出或生成Docker交付包。** 下文命令保留为后续操作规范，不是本轮执行授权。重新导出时必须独立核验新归档摘要，不能沿用已删除文件的摘要。

本入口供算法服务维护者准备、核验、构建和交付 CPU/GPU 镜像，不改变算法 HTTP 接口。Python 固定 3.8.20；CPU 使用基础＋gRPC＋Optuna 的 59 包配置，GPU 使用已核验 CUDA 增量；FMU 继续暂缓。默认基础 47 包配置不变。安装了可选依赖不代表相关算法或目标环境获得运行资格。

所有命令从本仓库根目录执行，使用已有 Python 3.8。准备和核验不训练、不启动服务；构建会在新镜像内离线安装固定依赖，不更新宿主环境；验收会运行最小合成任务；导入只加载镜像，不部署服务。

## 交付内容和身份

`python -B -m scripts.offline_delivery --help` 是正式入口，不依赖 `.artifact-work` 内的临时脚本或旧 DSNNML 镜像标签。

| 阶段 | 输入／产物 | 门禁 |
|---|---|---|
| prepare | 配置与独立保存的配置 SHA-256；生成 source.zip、样例包、白名单构建上下文、plan.json | 固定版本、文件集及摘要；拒绝敏感文件、重解析点、缺包和输出覆盖 |
| verify | 准备目录＋事先记录的 plan SHA-256 | 源码、样例、依赖和上下文不得变化 |
| build | 同一计划；本地固定 Python 基础镜像 | 源码须已提交且干净；全新候选标签；CPU 从 Python 基础镜像构建，GPU 从本批 CPU 构建 |
| 镜像验收 | 既有 run_offline_image_acceptance 入口 | 断网、非 root、只读根目录、固定算法及测试摘要；不覆盖镜像内算法 |
| export | 同一计划、两镜像、六组通过回执 | 拒绝缺失、跳过、失败或非本源码／本镜像回执；导出联合 images.tar 与资料 |
| verify-export／import | 交付目录＋独立保存的 delivery.json SHA-256 | 全部文件、OCI blob 和引用、标签／配置／层关系；已有标签冲突即拒绝，导入后比对镜像身份 |

一个镜像标签不是唯一版本依据。以 Git 提交、计划摘要、实际镜像 ID 和归档摘要联合标识；BuildKit 元数据可能变化，不承诺两次构建的镜像 ID 完全相同。源码 ZIP 使用已有确定性归档器。

源码、说明及静态样例嵌入 `/opt/dsnnml`，已安装包也逐文件对照。原样例模型保留生成者和来源摘要，**不是本次构建重新训练的模型**；不包含可移植的 Run 恢复资格。旧可用镜像和离线包不被覆盖或自动删除。

## 一 准备固定输入

先从可信渠道独立核验基础镜像、完整 CPU wheelhouse、CUDA 清单／锁和样例 ZIP。当前本机材料位置由维护者交付台账提供；下例是格式，摘要必须替换为实际核验值，不能照抄占位值。

```json
{
  "schema_version": "1.0",
  "python_base": {
    "reference": "python:3.8.20-slim-bookworm",
    "image_id": "sha256:<已核验的64位摘要>"
  },
  "cpu": {
    "directory": "/reviewed/cpu-grpc-optuna",
    "manifest_sha256": "<wheelhouse-manifest.json的64位摘要>"
  },
  "cuda": {
    "directory": "/reviewed/cuda121",
    "manifest_sha256": "<verification.json的64位摘要>",
    "lock_sha256": "<requirements-cuda.lock的64位摘要>"
  },
  "samples": {
    "archive": "/reviewed/sample-delivery.zip",
    "sha256": "<样例ZIP的64位摘要>"
  }
}
```

Windows 路径可用 `C:/...`，目录应为绝对路径。CPU 目录只能包含清单与其 wheel；CUDA 目录含清单、锁及 `files/` 中的全部 wheel。正式构建仍执行已有严格 bootstrap／完整 wheel 校验和 `pip check`，准备阶段的清单检查不能代替这些门禁。

在独立位置保存配置摘要；本机自行计算摘要只能保证后续字节一致，**不等于生产独立批准**。不得将令牌、真实任务目录或检查点放进源码白名单、样例包或配置。

```bash
python -B -m scripts.offline_delivery prepare --config /reviewed/config.json --config-sha256 CONFIG_SHA --output /work/prepared
python -B -m scripts.offline_delivery verify --delivery /work/prepared --plan-sha256 PLAN_SHA
python -B -m scripts.offline_delivery build --delivery /work/prepared --plan-sha256 PLAN_SHA --dry-run
python -B -m scripts.offline_delivery build --delivery /work/prepared --plan-sha256 PLAN_SHA
```

`PLAN_SHA` 使用 prepare 输出并独立保存。`--allow-uncommitted` 仅供开发态 prepare；该计划不能 build/export 为正式候选，须提交后重新 prepare。每次使用新输出目录；失败产物和日志保留，不覆盖重试。

构建要求本地已有固定 Python 基础镜像、支持命名上下文的 Docker BuildKit 以及足够磁盘空间。使用 `--pull=false --network=none` 和 `pip --no-index`；不自动下载依赖。离线构建不是全新空 Docker 守护进程验收。GPU 构建不需要启动训练，但运行 CUDA 验收需要本机兼容驱动和 GPU 容器支持。

## 二 验收与封装

从 build 输出读取两个精确标签／ID。下例对各组合分别运行，输出目录每次不同；pytest 工具来自已有可信环境，只读挂载，不安装进交付镜像。

```bash
python -B -m scripts.run_offline_image_acceptance --image CPU_TAG --suite grpc --pytest-site-packages /env/lib/python3.8/site-packages --output-dir /qa/cpu-grpc
```

必须完成六组：CPU `grpc`、`cpu-stop`、`linux-fence`；GPU `grpc`、`gpu-stop`、`gpu`。它们覆盖镜像内 gRPC、持久监督、停止证明不足拒绝、GPU 限定恢复及 HTTP 路径；不是全部算法版本、性能或目标 Ubuntu 认证。现有每项超时与资源限制不放宽。

```bash
python -B -m scripts.offline_delivery export --delivery /work/prepared --plan-sha256 PLAN_SHA --output /work/package --receipt /qa/cpu-grpc/verification.json --receipt /qa/cpu-stop/verification.json --receipt /qa/cpu-linux-fence/verification.json --receipt /qa/gpu-grpc/verification.json --receipt /qa/gpu-stop/verification.json --receipt /qa/gpu-recovery/verification.json
python -B -m scripts.offline_delivery verify-export --package /work/package --manifest-sha256 DELIVERY_SHA
```

交付目录含 images.tar、source.zip、sample-delivery.zip、plan.json、build-result.json、此手册、六组 evidence、delivery.json、SHA256SUMS。计划中的本机绝对路径只作来源记录，目标机导入不使用这些路径。完整 wheelhouse／Python 基础镜像并未再次复制进资料包：**本包保证离线导入运行，离线重建另需独立传输受审构建输入**。

SHA256SUMS 是便捷核对表；信任根是独立传递的 delivery.json 摘要。`runtime_accepted=true` 仅指记录的本机六组范围；`target_environment_accepted=false`、`production_approved=false` 保留。

## 三 离线接收与运行

有 Python 的维护机可直接从同版本源码执行：

```bash
python -B -m scripts.offline_delivery verify-export --package /media/package --manifest-sha256 DELIVERY_SHA
python -B -m scripts.offline_delivery import --package /media/package --manifest-sha256 DELIVERY_SHA --output /work/import-receipt
```

导入回执必须在包外新目录。仅接受当前已验的 OCI docker-save 格式；不兼容格式明确拒绝，不自动降级跳过摘要。相同 ID 可重复导入，不同 ID 的同名标签拒绝。目标 Docker 存储后端／版本不同须单独验收。

目标 Ubuntu **不需要宿主 Python 来运行算法**。没有宿主 Python 时，先在可信维护机完整 verify-export，独立传递 DELIVERY_SHA；目标机用 `sha256sum delivery.json` 比对独立值，然后 `sha256sum -c SHA256SUMS`。必须再将 images.tar 及所用资料的计算摘要与已核验 delivery.json 的 `files` 逐项核对，不能仅信任随包的 SHA256SUMS；全部一致后 `docker load --input images.tar`，逐项比对 delivery.json 中的镜像 ID。人工路径不生成自动 import 回执；留存命令输出，不得把维护机检查当成目标机检查。

运行参数沿用 [Docker说明](README.md) 的只读／非root／独立数据挂载设置，改为本包标签；初验 `--pull=never --network=none`，GPU另加 `--gpus all`。首次目标机执行 [Ubuntu生产测试清单](UBUNTU_PRODUCTION_TEST_CHECKLIST.md)。宿主 Docker、驱动、Container Toolkit 不包含在镜像内；不要在运行前清空原数据或复制旧停止凭据。

## 失败处理与范围

缺包、版本不符、摘要变化、敏感文件、镜像身份冲突或验收不完整均停止；保留日志及部分产物，修正输入后在新目录生成新计划。不删除或改写失败证据，不用旧候选通过数填补新候选。

容器内服务退出的恢复仍限同一可信 OS／PID／mount 作用域。跨容器重启／重建、跨主机及宿主重启不能凭镜像一致或文件仍在就恢复；停止证明不足拒绝，不静默重新训练。后续方案见 [容器生命周期与恢复讨论](../../design/容器生命周期与恢复方案讨论.md)。
