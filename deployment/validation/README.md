# 运行时兼容验证与历史候选

**2026-11-26当前规则：全部开发、检查和测试只用Python3.8.20。** 3.12容器、轮子、锁及回执仅保留，不启动、不删除、不拿来替代本轮验证；旧Windows3.12环境不重建。Windows显式使用`.venv38/Scripts/python.exe`，Linux使用已核对的3.8环境，详见[环境入口与本轮核对](../../design/Python38受控回迁与清理记录.md)。以下3.12测试数据是历史结果，不是当前部署或开发建议。

> **2026-11-25 运行时变更：**开发入口已回迁至 Python 3.8.20 / PyTorch 2.4.1，限定离线/受控环境与可信输入，不是联网生产安全基线。Windows/Linux本轮CPU兼容范围已验，旧Windows主环境已清理；GPU和更广恢复范围未复验。Windows使用 `.venv38`；S3依赖使用 `deployment/validation/requirements-s3-py38.txt`。本轮实测、待验与清理见[回迁记录](../../design/Python38受控回迁与清理记录.md)。本文此前3.12和旧候选通过数均按历史保留，不自动继承到新运行时；旧两包不回写、不重打包。

当前S3依赖使用[requirements-s3-py38.txt](requirements-s3-py38.txt)，本轮已完成Windows真实隔离MinIO最小LSTM HTTP链路；不代表生产存储选型或全部组合放行。下面的3.12锁定文件和候选证据仅用于历史核对/重建，不作为当前安装入口；旧[验收记录](../../design/S3适配器与算法接入验收.md)保留原测试范围和时间。

2026-11-22新决策：用户已确认正式迁移Python3.12，并在新环境验收后清理项目内旧3.8环境；旧两份ZIP暂留，不重新打包。现行锁移到根目录及`deployment/docker/*-py312.lock`，本目录保留独立候选证据，不能当生产放行。新结果见[迁移清理记录](../../design/Python312正式迁移与清理记录.md)。下段及旧回执中的“保留原环境”属于此前批次；实际任务/模型始终保留，Linux TPE仍暂停。

更新2026-11-22，STOR-01/B。本目录不是生产安装入口或环境复用批准；原Python3.8、实际任务/模型和两份封存交付包不变，Linux TPE继续暂停，FMU暂缓。

## 当前开发环境与离线交付的区别

2026-11-28核对：现行wheelhouse基础/扩展清单为`3.0/3.1`，代码支持的`--feature`只有`grpc/fmu/optuna`，不支持`s3`；FMU仍暂缓，保留选项不等于获准安装。准备CLI、校验CLI、引导CLI和shell/Docker命令流程均拒绝S3未知选项，不能把本目录S3锁直接当作已批准profile。当前两包不能仅替换release启用S3，后续需独立依赖候选、闭包和离线验收，见[交付边界](../docker/SPLIT_DELIVERY.md#s3离线交付的后续方案未实施)。本轮只有合成检查，不下载、安装或构建镜像。

## 历史验证结果（Python3.12，2026-11-22）

新候选为`requirements-py312-torch215-candidate.txt`：官方CPU版PyTorch **2.15.0+cpu**、setuptools **84.2.1**。相对上一轮Python3.12候选仅改这两项。固定依赖覆盖基础运行、HTTP/gRPC、Optuna、S3客户端及本批测试工具。

| 本轮最终候选 | 固定依赖/导入 | 现有回归 | 严格恢复HTTP | SDK回环 |
|---|---|---|---|---|
| Windows x64 / Python3.12.14 | 73包/21模块 | 220通过 | 5通过 | 6项通过 |
| Linux amd64 / Python3.12.16 | 71包/21模块 | 220通过 | 5通过 | 6项通过 |

Linux省略Windows专用的colorama、pyreadline3；固定版本、实际命令、官方轮子URL/摘要和原始回执摘要见[11月21日验证记录](../../design/Python312修复版PyTorch与Linux验证记录.json)。两平台分别计数，不与旧候选或中间轮次相加。该批HTTP覆盖有效来源恢复，以及缺失/身份不符/模型NaN/优化器NaN拒绝；来源均由各自当前运行时生成。11月22日跨版本结果另列如下，不能把拒绝验收计作恢复成功。

Linux使用官方`python:3.12.16-slim-bookworm`对应amd64固定摘要，独立验证容器`--network none`，源代码只读、仅证据目录可写，无发布端口、GPU或Docker控制挂载。它是Debian用户空间/本机WSL2内核的验收环境，不等同目标Ubuntu部署。没有构建或导出新的交付镜像。

## 安全与安装边界

- 旧`requirements-py312-candidate.txt`及[原记录](../../design/Python312依赖兼容性验证记录.json)保留作迁移对照。旧PyTorch2.4.1不获生产批准，也不允许读取未知检查点。
- 本轮核对[旧加载漏洞](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)、[2.10加载修复](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p)及[2.15文件读取修复](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)。版本满足这些修复范围不等于完整漏洞审计或零风险。
- 首轮setuptools77.0.3只满足依赖最低版本，但命中[已披露漏洞](https://github.com/pypa/setuptools/security/advisories/GHSA-5rjg-fvgr-3xxf)，最终改84.2.1并重验。旧中间证据保留，不混入最终结果。
- `--no-index`不会阻止`--find-links`中的HTML引用远程轮子。本轮首次Windows安装触发官方远程下载，不能算断网证明；已改成**逐项本地file URI＋官方SHA-256**，重新完成本地安装。Linux全程无网络。没有关闭TLS校验或使用`--no-deps`绕过解析。
- 继续显式使用`dynamo=False`的TorchScript ONNX导出器；本轮35条矩阵告警及5条HTTP告警均保留，包括弃用提示。未自动切换导出器或修改训练行为。

候选重验入口（只在独立环境运行，路径用该批受审文件替换）：

固定版本清单必须非空，每行仅一个 `包名==精确版本`，允许空行和注释；不接受范围、通配、重复包名、URL、extras 或条件 marker。Windows/Linux 应各自提供已展开的清单。验证器使用同一份字节快照检查依赖并记录 `candidate_sha256`，中途修改源文件不会改写该次证据身份；报告拒绝覆盖。该入口只检查依赖与导入，不证明训练、恢复、生产资格或安全维护，当前只允许 Python 3.8.20 执行。

```text
python -m pip --isolated install --no-index --no-cache-dir --only-binary=:all: --require-hashes -r <本地file-URI哈希清单>
python -m pip check
python -B -m scripts.verify_python_runtime_candidate --requirements <本平台固定版本清单> --report <新报告.json>
```

不要将本目录直接用来升级生产环境；安装报告必须核对所有来源为本地文件，Linux断网证据另存。Windows应用附带解释器只用于验证。采用新Python/SDK/Torch将改变环境身份，未来不能仅替换release而沿用旧环境包。

## 同宿主跨版本恢复：已验严格拒绝，未开放迁移

用户已确认既有`Trainer.fit(require_resume=True)`、`RunCheckpointStore`及`POST /jobs/{job_id}/retry`入口。仅生成本轮LSTM合成任务；[11月22日回执](../../design/跨版本严格恢复验收记录.json)记录Windows6项/Linux4项通过，其中同版本成功对照4项、跨版本拒绝6项。

| 平台/来源→目标 | 训练器及HTTP结果 |
|---|---|
| Windows，Python3.12.14/Torch2.15→同版本 | 恢复成功，只执行剩余轮次 |
| Windows，Python3.12.14/Torch2.4.1→3.12.14/Torch2.15 | 训练前严格拒绝 |
| Windows，Python3.8.10/Torch2.4.1+cu121→3.12.14/Torch2.15 CPU | 全程只用CPU；训练前严格拒绝 |
| 同一Linux容器，Python3.12.16/Torch2.15→同版本 | 恢复成功，只执行剩余轮次 |
| 同一Linux容器，Python3.12.16/Torch2.4.1 CPU→3.12.16/Torch2.15 CPU | 训练前严格拒绝 |

原因是旧AdamW状态没有新版的`decoupled_weight_decay`字段；既有优化器设置严格比对拒绝，不是文件损坏或笼统的“Python3.8文件无法读取”。未给旧状态补字段、未改写摘要或停止凭据、未关闭`weights_only`。跨版本用例在安装状态前终止，因此**没有证明跨版本优化器/调度器/RNG完整续接或数值等价**。

HTTP验收保留原服务退出后的可信启动/停止链：预检可返回200且`eligible=true`，但`pending_checks`仍列`runtime_compatibility`；提交202后，新Run可能以`required resume rejected: checkpoint_state_invalid`失败，模型下载409，重复幂等键返回同一Run。前后端必须查看最终状态，不自动fresh/retrain。来源检查点字节不变，未产生新训练轮次或新PT检查点。

首轮Linux测试把venv符号链接解析为系统Python而缺包，只修复测试入口为保留venv路径，失败证据保留。Windows三个解释器路径核对等价，复用其原通过记录；未改算法源码。Linux旧Torch环境仅作可信合成来源，不授安全或生产资格。

复验需显式指定受控来源解释器及预期；默认不执行跨运行时测试，避免日常测试误读其它环境：

```powershell
$env:DSNNML_MIGRATION_SOURCE_PYTHON = '<本机受控来源环境的python完整路径>'
$env:DSNNML_MIGRATION_EXPECT = 'reject-optimizer-schema' # 同版本对照用 restored
& '<目标候选python完整路径>' -B -m pytest tests/training/test_cross_runtime_resume.py tests/service/test_cross_runtime_retry.py -p no:cacheprovider --basetemp='<本轮全新空目录>'
```

下一步保持该拒绝规则；若要求真正跨版本续训，应单独设计显式迁移适配并验优化器语义，不能自动补默认值。Linux3.8→3.12、其它模型/组合、batch级迁移、GPU、目标Ubuntu及完整依赖安全仍待，不外推本批结果。FMU、onnxsim、torchmetrics、DVC、MLflow未随本批放行。

真实S3见[推荐选型与配置](../../design/真实S3服务选型与测试配置建议.md)：优先现有受维护端点；没有时，在组织确认许可后考虑独立AIStor本机测试，Ceph RGW为具备专门运维条件的开源备选。服务路线/许可及最小测试范围确认后再固化镜像、TLS/CA、版本化桶/最小权限。先验[纯SDK矩阵](../../design/真实S3验收准备方案.md)，不以回环替代真实端点；本轮没有启动S3。持久任务状态、祖先和累计预算不变。
