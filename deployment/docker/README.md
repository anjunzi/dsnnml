# Ubuntu 物理机 + Docker 部署边界

交付 P0-1（2026-11-12）已完成本机限定验收：正式[离线交付流水线](OFFLINE_DELIVERY.md)贯通准备、校验、断网构建、回执绑定、导出与导入；不依赖已清理的旧 DSNNML 标签。新候选源码提交337959b，六组镜像专项54通过／0跳过，导入后gRPC两镜像各7项复验通过；合同检查Windows59通过／42项Linux专属跳过、Linux101通过。历史联合包约3.31GB，包含21个既有样例模型及来源说明；本轮已按授权删除两份Docker归档及重复副本，保留最新P0-1 CPU/GPU镜像、来源资料和失败记录。身份与回执见[本批台账](offline-delivery-p01-20261112.json)，P0-1不更改全版本冻结资格，当时未改算法、HTTP接口、依赖锁或恢复规则。交付 P0-2 的[限定方案](../../design/容器生命周期与恢复方案讨论.md)已完成本机限定验收：CPU/CUDA各2条实际停机恢复链路通过，含三代仅交付及拒绝路径；不代表目标环境或全部模型资格。P1完成且用户再次确认前，不构建或导出Docker交付包。目标Ubuntu／完整矩阵仍待验，WIN01待审、FMU暂缓；本节P0编号指交付收敛，不是历史评估指标P0。

当前 DELIV-07（2026-11-12）：已复用 CPU 机制接通普通 GPU 训练的持久启动、停止观察及恢复准入；停止证明不足拒绝，不补造旧凭据、不静默重训。Windows CPU/CUDA 监督22项通过；Linux新镜像监督CPU/CUDA各11项、GPU恢复12项、重启围栏6项通过。仅两处服务实现改变，依赖、训练算法及API字段不变；旧镜像/归档不会自动获得新能力。新候选身份与验收见 deployment/docker/gpu-stop-image-candidates.json；接口示例及限制见 design/GPU持久监督与恢复接入说明.md。同一可信OS/容器作用域内的服务退出已验，不代表跨容器/宿主、驱动挂起或未知目标Ubuntu资格。Python3.8保留，FMU暂缓，WIN01待审。

历史 DELIV-04/06 离线交付增量（2026-11-12；以下仅描述旧候选）：CPU/GPU两个linux/amd64镜像已完成本机导出、重新导入及断网运行验收，Python3.8.20，FMU未安装。CPU通过2个真实HTTP订单及21模型重生成；GPU通过10个CUDA订单及3个CPU-only拒绝场景。镜像身份不变，新增gRPC两镜像各7项、GPU限定恢复12项、CPU监督/恢复6项全部通过，0跳过；算法代码未改。gRPC限容器回环TCP；GPU数值/HTTP恢复不等于GPU服务退出后的持久停止证明资格（该机制仍限CPU）。非全新Docker或目标Ubuntu认证，ONNX推理仍为CPU，Linux TPE不扩大。本批只读挂载测试工具，不将开发依赖安装进镜像；旧包和失败证据保留。镜像、验收边界与重跑入口见deployment/docker/README.md、offline-image-candidates.json及offline-image-runtime-acceptance.json。Git历史已按冻结候选与敏感/运行文件清单核对，提交推送进度以Git交付核对记录为准。

Linux监督的当前限定完成范围以[演进计划](../../design/算法服务演进计划.md)及SAFE后新候选矩阵为准；本页2026-10-30的未实现描述保留作历史背景，不得据其回退已有监督实现，也不得由新实现推导Linux并行/TPE或任意后代全部开放。

当前交付授权（2026-11-12）：按Python3.8先完成CPU/GPU离线导入运行，允许必要隔离安装更新、构建和本机验收；FMU继续暂缓。目标宿主配置待提供，当前Dockerfile/旧wheelhouse与历史通过不等于镜像已交付。GPU运行还需宿主驱动和容器工具包；Python和应用依赖进入镜像。下方旧批次“不安装/待授权”仅为历史记录，当前计划见[演进计划](../../design/算法服务演进计划.md)。

本目录只部署 **DSNNML 独立算法服务**。外部后端、前端由对应团队维护自己的 Compose 项目；双方只共享一个由运维预创建的 `platform_integration` Docker 网络。不得把三套服务合并为一个 Compose 项目，也不得让外部系统直接读写 DSNNML 的 SQLite、任务目录或模型产物目录。

首次部署到目标 Ubuntu 服务器时，按
[目标 Ubuntu 服务器生产测试清单](UBUNTU_PRODUCTION_TEST_CHECKLIST.md) 逐项执行；任一失败停止扩大部署范围。
本地发布候选的当前验证结论统一记录在
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)，目标机结果不得回写为通过，除非已实际留存对应证据。

## 当前存储与清理记录（2026-11-12）

第二批更新优先于下方历史清理记录：最新P0-1 CPU/GPU镜像保留；DELIV-07与P0-1两份Docker归档、重复构建上下文和测试工具副本已删除，逻辑文件量6,753,040,425字节。没有删除源码、样例、检查点和验收回执，没有清理Docker卷。详见[第二批清理台账](workspace-cleanup-p02-20261112.json)。本轮不将外部发生的Docker缓存／容器变化计入清理量；P1完成且用户确认前不重新生成镜像交付包。

第一批历史记录：当时保留下面 DELIV-07 两个镜像及联合离线tar（约3.30GB）和配套资料，当前可用性以第二批记录为准。
旧DELIV-04/06的三个镜像标签、六份ZIP/TAR（含重复导出）已删除；22个已退出验收容器先保存日志/身份后删除。
另清除重复依赖副本、截断下载、旧Python3.12环境`.venv`及可重建缓存；Python3.8开发/验收环境、完整依赖、源码、sample_data、outputs、检查点和恢复证据保留。
项目文件实际删除16,635,805,252字节；Docker四个重复依赖构建缓存释放约6.36GB内部空间，不能直接相加为C盘释放量。
未关闭Docker/WSL、未压缩虚拟磁盘、未全局prune或删除卷。记录见[清理清单](workspace-cleanup-20261112.json)，逐项路径/摘要和容器日志位于`.artifact-work/space-cleanup-20261112/`。
删除不进回收站；依赖副本可按记录从保留的相同摘要文件恢复，旧镜像归档不能直接找回，缓存和旧环境需重建。
本页及旧回执中的“旧包保留”是当时事实，本节覆盖当前存储可用性，不修改历史验收结论。下方旧镜像导入命令仅供历史参考。

## 前置保留镜像：GPU 持久监督（DELIV-07）

本组继续保留，最新交付候选改用页首交付P0-1台账；下节 DELIV-04/06 标签和归档为历史记录，不会自动获得恢复准入能力。
Python3.8.20、原依赖闭包和21个样例模型保留；仅两处服务源码更新，未安装升级依赖。
镜像内旧说明保留为前置批次快照，当前口径以本页、[GPU恢复接入说明](../../design/GPU持久监督与恢复接入说明.md)
及[gpu-stop-image-candidates.json](gpu-stop-image-candidates.json)为准，请一并交付。

| 候选 | 标签 | 镜像ID |
|---|---|---|
| CPU | dsnnml-local:cpu-py38-stop-v1-20261112 | sha256:51be01cac4245cba9e78c2f47d13ee8308ea8d736b8d50628c88c1624bdd5aed |
| GPU | dsnnml-local:gpu-py38-stop-v1-20261112 | sha256:ed1ebbab169653200590a55eea0945690b1f1b5a92cde17abc01db789f19992a |

联合归档 dsnnml-cpu-gpu-py38-stop-v1-linux-amd64.tar：3,302,313,984 字节；
SHA-256：`1ed928da3292cd309af3decd1db5297ff8ae4096a02afbcf195f0eaba986c3cc`。
本机位置：.artifact-work/gpu-stop-delivery-20261112/，配套SHA256SUMS同目录。
26个blob摘要和完整引用均独立验证；load后身份不变，未删除原镜像，也未清空守护进程缓存。

```bash
sha256sum -c SHA256SUMS
docker load --input dsnnml-cpu-gpu-py38-stop-v1-linux-amd64.tar
docker image inspect --format '{{.Id}}' dsnnml-local:cpu-py38-stop-v1-20261112
docker image inspect --format '{{.Id}}' dsnnml-local:gpu-py38-stop-v1-20261112
```

沿用下方断网启动示例时必须改用上表新标签及新的独立数据目录。GPU增加`--gpus all`，保留设备和资源边界。
新镜像Linux断网监督CPU/CUDA各11、GPU恢复12、围栏6、gRPC各7通过且0跳过；GPU镜像gRPC在本次load后执行。
HTTP准入专项通过真实应用处理器和真实子进程验收，既有GPU回归另含socket HTTP；不等同外部平台联网认证。
服务重启恢复限同一可信OS启动、PID及mount作用域；跨容器、宿主或系统重启后无法观察旧身份时拒绝，不复制/补造凭据。
ONNX Runtime仍为CPU；目标Ubuntu、宿主GPU驱动/容器支持、完整矩阵及正式发布批准另验，FMU暂缓、WIN01待审。

## 历史本机离线镜像（DELIV-04/06，2026-11-12）

本批为算法服务本机运行候选，不是目标Ubuntu生产批准。镜像用户空间为Debian12，平台linux/amd64，保留Python3.8（镜像3.8.20，未改宿主环境）。CPU/GPU分开交付，FMU暂缓；项目版本同为0.1.16，必须按镜像ID和tar摘要区分，不能只看项目版本。

| 镜像 | 标签 | tar字节数 | tar SHA-256 |
|---|---|---:|---|
| CPU | dsnnml-local:cpu-py38-api133 | 455192064 | `5d83b88c8563d00640e9ac1efa5e989c6561c59be38eddb9c220ff5a314d7b9b` |
| GPU | dsnnml-local:gpu-py38-cu121-20261112 | 3299795968 | `4ae9d52e21ea564ba0983ea1e61889b0ff7c05ed17c8b5be7fc428c8d5333bea` |

CPU镜像ID：`sha256:4df6254892e29e152bfef23f1702d0782f27b4d915c8f47c86afbc3113798177`。GPU镜像ID：`sha256:aa88e07ddb9d4830cac7a9081c13576ace5d404a1e9cb2f59c4d72f27c91dc95`。完整机器台账见[offline-image-candidates.json](offline-image-candidates.json)。CPU安装59个依赖分发，GPU闭包72个（均不含项目自身）；包含gRPC/Optuna依赖不表示Linux TPE、gRPC线协议或目标机已验收。ONNX Runtime1.19.2为CPU版，CUDA12.1用于已支持的训练路径。onnxsim未安装，样例显式关闭简化；mlflow/dvc/torchmetrics为未使用的可选工具，不包含在本次运行配置中。

实际验收：CPU两个HTTP订单、21模型重新生成；GPU10个CUDA订单、3个CPU-only拒绝；均为最小合成数据，不是业务精度或压力测试。两个tar的blob摘要和引用图均完整；移除并恢复的是本批唯一标签，没有清空Docker数据目录，因此不宣称全新守护进程验收。

### 离线导入与最小验收

先传输镜像tar及配套SHA256SUMS，核对摘要，再导入。目标机需要已安装Docker；GPU需要宿主NVIDIA驱动和容器GPU支持，不需要为镜像另装宿主Python。目标Ubuntu版本、架构、GPU、驱动和资源限制仍须确认。

```bash
sha256sum -c SHA256SUMS
docker load --input dsnnml-cpu-py38-linux-amd64.tar
docker load --input dsnnml-gpu-py38-cu121-linux-amd64.tar
docker image inspect --format '{{.Id}}' dsnnml-local:cpu-py38-api133
docker image inspect --format '{{.Id}}' dsnnml-local:gpu-py38-cu121-20261112
```

以下仅用于断网验收：新建独立的evidence-cpu目录，确保UID10001可写，不修改已有任务目录；目录必须为空。容器仅有loopback，宿主/外部前后端不能通过该命令访问API。

```bash
docker run -d --pull=never --name dsnnml-offline-cpu \
  --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --pids-limit=512 --cpus=2 --memory=4g --tmpfs /tmp:rw,size=1g,mode=1777 \
  --mount type=bind,src="$(pwd)/evidence-cpu",target=/evidence \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e GRPC_ENABLE_FORK_SUPPORT=0 dsnnml-local:cpu-py38-api133 \
  python scripts/serve.py --host 127.0.0.1 --port 8080 --jobs-dir /evidence/jobs \
  --execution-mode process --run-timeout-seconds 120

# 会真实训练两个最小合成订单，检查OpenAPI、状态、模型卡和ONNX下载。
docker exec dsnnml-offline-cpu python -m scripts.verify_deployed_service \
  --base-url http://127.0.0.1:8080 --timeout 120 --poll-interval 0.2

# 可选：在新目录实际生成全部21示例模型。
docker exec dsnnml-offline-cpu python -m scripts.build_sample_delivery \
  --output-dir /evidence/sample-models
docker stop dsnnml-offline-cpu
```

GPU使用单独空目录、唯一容器名、GPU标签，增加`--gpus all`及`CUBLAS_WORKSPACE_CONFIG=:4096:8`；验收时使用6g内存上限。普通样例默认CPU，GPU测试必须显式指定`device="cuda:0"`，不得把“GPU可见”当成CUDA训练通过。不得将所有组件/恢复模式强行改成GPU；模态和POD投影/辨识保持拒绝。本批GPU公共HTTP样例的请求、结果及拒绝证明保留在对应回执中。

镜像自带`/opt/dsnnml/sample_delivery/`数据、21模型和摘要。运行`python -m scripts.prepare_sample_data --output-dir NEW_DIRECTORY`重建本机请求；外部样例ZIP解压后用`--source /path/to/data`重定位。父Run/模型卡路径只供溯源，不能冒充目标服务中的恢复资格。正式前后端接入由运维配置受控私有网络和端口；不要把此处断网验收配置当成生产网络方案。

### 重建边界与已修正问题

`Dockerfile.offline`仍采用严格清单/归档/闭包校验，不放宽Python补丁版本绑定：旧3.8.10清单不能直接用于3.8.20。此次另生成3.8.20候选，依赖文件不变，原清单和失败记录保留；本机候选安装授权不冒充独立生产审批。

重绑定清单保留来源的`generated_at`，本次重绑定/真实安装事实以2026-11-12镜像回执为准，不表示旧日期已验3.8.20。CUDA来源清单中的`installed=false`同样描述下载核验阶段，实际镜像安装由构建日志、`pip check`和运行回执证明。

新增`Dockerfile.gpu.offline`复用已识别CPU镜像，CUDA补充包通过只读命名上下文`cuda`提供；必须给出`DSNNML_CPU_IMAGE`、`CUDA_LOCK_SHA256`和`CUDA_MANIFEST_SHA256`。以`--network=none`构建，先验摘要，再`--no-index --no-deps --require-hashes`安装，最后`pip check`及版本检查。两个错误摘要场景已验证在安装前拒绝；不要改原CPU锁来容纳CUDA包。

交付接口基线补齐三个已有POST：`/pod-projections/validate`、`/pod-identifications/validate`、`/jobs/{job_id}/cnn-temporal-semantics/validate`，现为133路径。没有修改算法、请求/响应或放宽恢复规则。部署检查Windows/Linux各64项通过，旧失败镜像不再作为当前推荐候选。

方法参考：[Docker镜像导出](https://docs.docker.com/reference/cli/docker/image/save/)、[none网络](https://docs.docker.com/engine/network/drivers/none/)、[本机Windows/WSL GPU前提](https://docs.docker.com/desktop/features/gpu/)。这些说明不替代目标机实际验收。


## 当前可启用范围

### 镜像内 gRPC 与 GPU 恢复补充验收（DELIV-06）

两份既有镜像及 tar 身份保持不变；机器可读回执见
[offline-image-runtime-acceptance.json](offline-image-runtime-acceptance.json)。
没有重建镜像、安装开发依赖或改变算法代码。

| 范围 | 本轮实际结果 | 明确边界 |
|---|---|---|
| CPU 镜像 gRPC | 7 通过、0 跳过 | 真实回环 TCP、模型登记/推理、切换、重启、事务提交前/后子进程退出、持久双轨状态与幂等重放 |
| GPU 镜像 gRPC | 同上，7 通过 | 使用该镜像的 CPU ONNX Runtime，不声称 CUDA 推理 |
| GPU 恢复 | 12 通过、0 跳过 | CNN epoch/batch、真实子进程硬退出、Transformer 异常、SAGE/GAT、POD→LSTM 候选；CNN/异常 HTTP retry 指定来源及模型交付；3 类损坏状态训练前拒绝 |
| CPU 对照/监督 | 6 通过、0 跳过 | CNN/异常指定来源、持久凭据篡改/多代恢复、旧未登记来源拒绝、thread/process 服务退出联动及不重训交付 |

HTTP retry 专项通过真实应用处理器和真实节点子进程运行；硬退出专项另含真实 HTTP socket 交付。
gRPC 检查在断网容器内使用回环 TCP，不涉及宿主端口映射、TLS、外部平台网络或鉴权验收。
随机状态、优化器和权重一致性按各专项检查，不推广到全部架构、所有 GPU 型号或完整恢复矩阵。

**重要限制：** ordinary-local-cpu-launch-v1 的持久启动/停止证明仍只覆盖 CPU。
本轮 GPU 数值和 HTTP 续训通过，不代表 GPU 主服务意外退出后的旧进程停止、整机故障或任意后代恢复已获资格。
不因这些结果扩大 Linux TPE、GPU 生产安全或性能承诺。

本轮发现两个旧 CPU 测试以 inline 来源期待默认服务准入，与 SAFE-01c2 已实施的严格门禁冲突。
已将测试故障移到**真实受监督子进程的文件写入边界**，由服务自然生成启动/停止凭据；
保持旧无凭据来源拒绝，不补造凭据、不修改算法、门禁或超时。旧失败记录保留。

重跑入口（从当前源码目录执行，输出目录必须全新）：

~~~bash
# TEST_SITE 是已有、可信 Python 3.8 pytest 8.3.5 环境的 site-packages。
# 仅复制 pytest 及其缺失的纯 Python 测试依赖，不下载、不安装进镜像。
python -m scripts.run_offline_image_acceptance \
  --suite grpc --image dsnnml-local:cpu-py38-api133 \
  --pytest-site-packages "$TEST_SITE" --output-dir .artifact-work/grpc-cpu-new
python -m scripts.run_offline_image_acceptance \
  --suite grpc --image dsnnml-local:gpu-py38-cu121-20261112 \
  --pytest-site-packages "$TEST_SITE" --output-dir .artifact-work/grpc-gpu-new
python -m scripts.run_offline_image_acceptance \
  --suite gpu --image dsnnml-local:gpu-py38-cu121-20261112 \
  --pytest-site-packages "$TEST_SITE" --output-dir .artifact-work/gpu-recovery-new
python -m scripts.run_offline_image_acceptance \
  --suite cpu --image dsnnml-local:cpu-py38-api133 \
  --pytest-site-packages "$TEST_SITE" --output-dir .artifact-work/cpu-recovery-new
~~~

入口固定 image ID 后以断网、非 root、只读根目录启动，挂载只读测试目录和工具，不挂载算法源码；
保存 JUnit、镜像身份、测试工具摘要、镜像内算法摘要及执行前后比对。未通过、未执行或跳过不授通过资格。
结束只停止本批唯一命名的测试容器，保留日志、Run 与失败产物。GPU suite 会进行微型 CUDA 训练；
单个既有训练任务仍保留原 120 秒约束，900 秒只是整批工具上限。

### 只检查与实际安装的边界（196验收补充）

`verify-offline-wheelhouse.sh`虽以verify命名，**后半段会调用pip安装项目和依赖**；`Dockerfile.offline`还会构建安装环境并创建容器用户。未授权安装/部署时，不要为了“再检查一下”直接运行这些完整入口。

只读校验分两层：`scripts/verify_wheelhouse_bootstrap.py`可用已有Python3.8的`-I -S`运行，核对独立批准的清单摘要、固定锁和文件集合；已有校验依赖的受信源码环境再运行`python -m dsnnml.service.wheelhouse_verify_cli`核对归档、依赖闭包和版本。两层必须使用相同的`--feature`选择；不从收到的包自行计算一个摘要冒充批准，不自行补装缺失的校验依赖。CLI完整参数与批准流程见本页后续离线交付章节。

196包内验收使用合成wheel，并用命令记录器替代下载/安装/建用户/原生导入操作；Linux确实执行shell和两层检查器，但**未安装依赖、未建镜像、未部署**。因此不能拿该测试通过替代真实受审依赖、目标机或FMU放行。含FMU真实离线包仍因既有FMPy归档冲突暂缓，保留锁定版本和严格检查。后端/前端不负责改内部清单或批准摘要，运维应保留失败证据交算法维护者核对。实际候选身份与范围见[交付基线](../../design/BASE-03b_安装交付一致性.md)、[开发计划](../../design/算法服务演进计划.md)。

### Linux独立gRPC进程约束（2026-10-30，批次44）

源码入口`python -m scripts.serve_inference`在gRPC导入/初始化前要求`GRPC_ENABLE_FORK_SUPPORT=0`：未设置时为本进程配置，任何非字面量`0`的已有配置明确拒绝，不静默覆盖。新子进程只采用spawn或fork后立即exec，不复用fork继承的gRPC状态；SDK导入不配置宿主，已有初始化不能补设开关。已有镜像、旧wheel和已运行服务**未自动更新或验收**；本轮没有建镜像、安装、重启或部署。该策略不开放Linux TPE，也不产生停止凭据。

已准备好依赖的源码目录可运行`python -m scripts.run_grpc_acceptance --output-dir NEW_DIRECTORY`，查看其`junit.xml`；固定8项微型恢复检查，Windows/Linux本机均通过，不是目标机放行。接口、目录权限和外部团队职责见[双轨接入说明](../../design/双模型平滑评估接入说明.md)。

### Linux TPE监督条件（2026-10-30只读核对，尚未开放）

安装Optuna或具备Linux普通CNN/ONNX运行环境，不代表可以启用TPE受监督提交与恢复。当前NodeProcessExecutor的停止回调及子进程预算传输明确限定Windows，TPE使用自有Job整树退出凭据；不能仅删除平台判断，也不能用failed状态、PID消失或资源采样零进程代替。

本机WSL为5.15.167.4内核，采用混合控制组挂载：/sys/fs/cgroup是tmpfs，另有/sys/fs/cgroup/unified的cgroup2挂载。已观察的挂载根由root拥有；本轮未提供、创建或验证专用委派目录。根上缺少cgroup.events/cgroup.kill不能推导“内核不支持”：这两个接口用于非根组。cgroup.events的populated反映子树是否仍有活进程，cgroup.kill用于终止子树，但它们本身不是DSNNML的恢复许可。[Linux内核cgroup v2说明](https://docs.kernel.org/admin-guide/cgroup-v2.html)

现有Linux父退出信号只约束主动设置它的进程，fork后的子进程不继承该设置，不能因此承诺任意后代全部退出。[Linux PR_SET_PDEATHSIG说明](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html)

后续算法侧需实现并验收：启动门释放前绑定专属隔离身份；服务退出后仍有效的监督清理；不能迁入/逃逸其它任务的权限约束；终止后整树空与稳定身份复查；固定截止预算传输及累计结算；启动/导出/发布/监督退出窗口的CPU与HTTP恢复。目录委派、宿主权限策略和目标机证明由算法维护者与运维提供，业务前后端不创建控制组、不传入“已停止”声明、不管理内部凭据。

拟议的维护者只读检查命令仅观察这些前置条件，不写系统、不执行训练，不授予执行或恢复资格；当前只是方案，尚无该命令可调用。其JSON输出作为新增测试边界待确认，现有HTTP API不增加字段。真实Linux执行验收须另有专用委派目录和明确环境授权；本轮不安装、不部署、不修改WSL/控制组配置。含FMU离线包继续暂缓。

ONNX-02b-10交付核对：已生成含严格停止资格的独立源码/wheel候选，并在Windows/Linux各完成7组解包代码CPU/HTTP验收；两端各23项归档/身份合同通过。候选仍标0.1.16但摘要与旧包不同，不得只按版本号混用。路径、包摘要、逐组结果见[当前计划](../../design/算法服务演进计划.md)。没有执行pip安装、镜像构建或部署，不能将解包通过写成目标机安装/生产批准；含FMU离线配置仍暂缓。

本目录的默认Dockerfile，以及未指定扩展的离线Dockerfile，仍为 **基础HTTP/CPU运行配置**。离线入口现可显式选择gRPC/FMU/Optuna；不传配置不会自动补装扩展，`pip install --no-deps ".[service]"`也不会推断需要哪些功能。工具和命令流程已验，不等于真实扩展wheel或目标镜像已验。

| 需要交付的功能 | 额外运行依赖入口 | 当前交付边界 |
|---|---|---|
| gRPC推理服务 | `grpc`配置：grpcio、grpcio-tools | 基础47包之外新增2个候选pin；工具/离线流程已接，受审wheel与目标运行验收仍待 |
| FMU打包/验证 | `fmu`配置：pythonfmu、fmpy及传递依赖 | 基础47包之外新增6个候选pin；还需平台打包工具及产物运行环境验收 |
| 基于Optuna的受控搜索 | `optuna`配置及传递依赖 | 基础47包之外新增10个候选pin；不安装整个`train`工具组，不自动开启受控搜索资格 |
| GPU训练 | 独立CUDA镜像和GPU配置 | 不能复用CPU wheelhouse或仅靠本机CPU验收开放 |

2026-10-29增量：准备/校验/标准库门禁、离线shell及Docker选择链均已接通，三组全选65个分发。候选版本来自既有Linux验收环境，不表示wheel来源已批准或目标镜像已验收；基础锁不变，未实际安装/升级环境。交付归算法维护者与运维；业务前后端按实际能力接入，不安装算法依赖、不管理内部锁或清单。参数遗漏/不匹配、未知/重复选择与篡改失败关闭，不从收到的清单自动启用功能；实际检查和后续见[演进计划](../../design/算法服务演进计划.md)。

### 可选运行包的准备与只读校验（工具已接通，非安装说明）

#### 进入真实依赖验收前，需要维护者／运维提供什么

**2026-10-29联网补齐已完成当前可做部分**：用户已授权候选下载和来源核验，未授权安装、部署或升级锁。对全部65个固定版本查询官方PyPI及PyTorch CPU索引，下载61文件、复用4个与当前官方摘要相同的本地文件，总计377685409字节。65个文件均匹配发布方SHA256，其中64个通过现有wheel身份/RECORD校验；FMPy0.3.20被拒。没有执行下载包中的代码，不构建源码包、不改变锁定版本。

本次候选根目录：`.artifact-work/network-dependency-candidates-d0026cec8dc044b496b775777b348050`。`source-metadata/`保留发布元数据与选择证据，`files/`保留下载/复用的原始文件（**包括被拒的FMPy，不可把整个files目录用于安装**），`receipts/`逐包记录来源、摘要及拒绝原因。`source-plan.json`、`fetch-report.json`和`profile-verification.json`分别记录计划、获取结果及完整配置复核。

| 已完整核验的候选配置目录（相对本次根目录） | 包数／清单版本 | 清单文件SHA256（本地观察值，尚非独立生产批准） |
|---|---|---|
| `profile-candidates/baseline` | 47／v1.0 | `0acc89983e1a1e664aa08b18e6190e4785863158999f56ede93a775a43ad4111` |
| `profile-candidates/grpc` | 49／v1.1 | `7fe367f252ee19159cdbe3909997f7913cb48509c4060d55cb608956cbdfdef4` |
| `profile-candidates/optuna` | 57／v1.1 | `6de099d9de39ea7305f954a2514731264b26ec4f29ca6d3a50e709c55b063eb5` |
| `profile-candidates/grpc+optuna` | 59／v1.1 | `a6d30392681aecef07b793141dfc2e90c0d5885869c89b8799a2f23e1fd7ce49` |

四组均经实际构建清单、完整重验和独立`-I -S`标准库门禁（exit0），三组v1.1另通过真实wheel元数据依赖闭包；v1.0仍沿用原合同，不扩大其闭包检查承诺。门禁本轮使用生成清单的观察摘要验证一致性，**不是独立审批模拟或安装许可**。配置文件以硬链接复用下载字节，须将`files/`和配置目录一并视为只读，不能在任一路径改包。未安装、未调用实际gRPC/FMU/Optuna功能、未建镜像或部署。

FMPy阻断已重新定位：[官方PyPI 0.3.20元数据](https://pypi.org/pypi/FMPy/0.3.20/json)给出的SHA256与新下载文件及两个旧副本一致（`3993b4fc961c754340b100be718783f55d8169ad456ee7b376f551f278cf91d5`），新下载仍触发`invalid wheel archive RECORD rows`。因此异常并非只出现在旧本地副本；该发布文件含已诊断的199个冲突重复记录。当前所有含`fmu`的四种配置均不生成完成清单，其他5个FMU扩展依赖已获取并通过单包核验。此结论只阻塞严格离线交付，不撤销或改写既有FMU运行能力历史验收。

**2026-10-29用户已确认**：保留严格门禁与当前锁定版本，暂缓所有含FMU的离线候选放行；不再就此重复询问。已完成的四组不含FMU候选继续保留，但来源/完整性通过不等于独立生产批准。不得自行重写RECORD、重打包、忽略重复项或升级FMPy；将来若处理第三方修复/换版本，须另批授权。本轮继续其它不依赖安装的开发验收，暂不安装、建镜像或部署。以下“缺61项/等待联网”为本机扫描阶段历史，已由本段推进。

2026-10-29本机材料整理已执行（不再要求用户自行寻找目录/生成摘要）：检查Windows pip缓存、WSL pip缓存、既有FMU离线目录及Python自带引导包，共读取80个指定位置候选文件。另检查Downloads中的wheel及`.codex-tmp`非测试wheel索引；后者除FMU依赖外为历史DSNNML包，不当作第三方依赖。未对整台机器所有磁盘穷举，也未读取认证配置或缓存响应头。

整理结果保存在项目内`.artifact-work/local-dependency-review-8d5eb16369284dfb8ae82ef35a2e6cfc`。它是**不完整、未批准的本地候选材料**，不是可安装wheelhouse：

| 内容 | 实际结果 |
|---|---|
| `candidate-wheels/` | pip25.0.1、setuptools75.3.2、wheel0.45.1、pythonfmu0.6.5，共4文件/3522022字节；Linux标签与实际WSL Python3.8匹配，Windows再次核对RECORD/摘要通过 |
| `CANDIDATE-SHA256SUMS.txt` | 上述文件的本地观察摘要；不是独立来源批准，不可填作完成wheelhouse清单的批准值 |
| `lock-snapshot/` | 基础与三个扩展锁的原样快照，原锁未改、未降级 |
| `missing-requirements/` | 八种选择组合的缺少/被拒文件清单；基础47项已有3项、缺44项；全选65项已有4项、缺61项。清单不是自动安装命令 |
| `inventory.json`、`preparation-summary.json` | 来源路径、版本、大小、摘要、兼容性、复制及复核记录；缓存body恢复文件名时明确标注为元数据重建，不声称原下载文件名或来源已批准 |
| `fmpy-diagnosis.json` | 两个历史FMPy0.3.20副本SHA256相同，645条RECORD记录中有199个路径重复且hash/size冲突；无CSV列数错误或ZIP重复成员。现有门禁两端拒绝，未修包、未放宽校验、未安装 |

FMPy异常副本摘要为`3993b4fc961c754340b100be718783f55d8169ad456ee7b376f551f278cf91d5`。缺少独立来源摘要，不能将异常直接归因于上游。历史attrs24.2.0、lark1.2.2、lxml5.3.0、msgpack1.1.0不符合当前扩展锁，未采用。未将已安装site-packages重新打包当原始wheel，也未将合成测试档案混入候选。

下一步集中确认：是否允许按现有锁定版本**联网补齐候选依赖并核对来源摘要**，包括重新获取被拒的FMPy；不默认允许安装、升级锁定版本、建镜像或部署。若继续离线，只能使用本次部分材料，不能宣称65包已齐或自动生成`complete=true`清单。

当前缺口是受审输入与操作授权，不是再运行一遍合成测试。三组扩展锁的文件头明确标注为候选版本；已有环境的包版本、测试用微型wheel、源码包或算法wheel摘要，均不能替代依赖清单的独立批准。

| 输入 | 提供方与内容 | 缺失时的处理 |
|---|---|---|
| 明确的功能选择 | 算法维护者确认基础配置，或明确列出`grpc`、`fmu`、`optuna`；全选65包不等于默认全开 | 不从收到的清单猜测批准范围 |
| 受审离线目录 | 运维提供目录位置、实际依赖wheel及`wheelhouse-manifest.json`；应保持只读 | 不用pytest目录或既有site-packages拼装成“已批准交付” |
| 独立批准摘要 | 维护者／运维通过独立渠道确认清单文件的`sha256:<64位小写十六进制>`，同时指定可信源码快照及固定锁 | 自算收到文件的摘要只能用于核对，不能自行批准；算法wheel摘要不能代替此值 |
| 尚无离线包时的来源与许可 | 指定通用包和CPU PyTorch的HTTPS源，并明确仅下载候选的授权；URL不含账号、令牌、查询参数或片段 | 现有授权仅覆盖工具实现与合成测试，不自动联网下载；下载成功后仍需独立评审 |
| 真实安装目标及许可 | 指定可丢弃的CPython3.8/Linux x86_64环境及断网方式；镜像路线另需已核对digest的基础镜像和BuildKit | 只读核对不等于允许安装、建镜像或部署，不修改原环境 |
| 功能验收出口 | gRPC实际调用、FMU目标工具链与产物运行、Optuna最小受控搜索分别记录；与既有业务批准及默认开关分开 | `pip check`、模块导入或工具测试通过，不等于三类功能或生产资格均通过 |

可先只提供前四项中的适用材料，进行**只读核对**；随后是否安装需要明确授权。提供受审目录时，不要求在聊天中上传凭据。外部业务前后端和数据团队不负责替算法服务安装依赖，也不维护这些内部锁或批准清单。

本轮新增候选包与工具隔离检查已完成：源码包2229文件，wheel659文件；运行时的项目代码仅来自新wheel解包目录，依赖仍复用既有环境。Linux129项通过、Windows86项通过/43平台跳过，具体摘要和证据见[演进计划首节](../../design/算法服务演进计划.md)。这不验证pip安装生成的命令启动器、干净环境依赖、真实gRPC/FMU/Optuna功能或Docker镜像；不要据此将下面目标机步骤勾选为通过。同为0.1.16的旧、新候选必须按独立摘要区分。

三个现有CLI支持重复`--feature grpc`、`--feature fmu`、`--feature optuna`。不传仍为v1.0基础47包；非空选择为v1.1，选择按名称排序，重复/未知名称拒绝。扩展锁必须是基础锁同目录中固定的`requirements-<feature>-py38.lock`，不能用额外锁覆盖基础或构建工具版本。新增文件为候选配置，生产使用前仍须维护者评审版本、来源和原生运行依赖。

以下准备命令会下载文件，仅在取得受审源与另行下载授权后执行；本轮测试不执行真实下载：

```bash
python -m dsnnml.service.wheelhouse_cli \
  --output-dir /approved/empty-wheelhouse \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --index-url https://packages.example.com/pypi/simple \
  --pytorch-cpu-index-url https://packages.example.com/pytorch/cpu \
  --feature grpc --feature fmu --feature optuna
```

对已准备的目录只读校验（两个入口都必须显式提供同一组功能；批准摘要通过独立受信渠道获得，不能从收到的清单自行生成批准）：

```bash
python -I -S scripts/verify_wheelhouse_bootstrap.py \
  --wheelhouse-dir /approved/wheelhouse \
  --manifest /approved/wheelhouse/wheelhouse-manifest.json \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --expected-manifest-sha256 sha256:<independently-reviewed-digest> \
  --feature grpc --feature fmu --feature optuna

python -m dsnnml.service.wheelhouse_verify_cli \
  --wheelhouse-dir /approved/wheelhouse \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --feature grpc --feature fmu --feature optuna
```

第一层只使用标准库与本项目受信源码，验证批准摘要、目标、锁、文件集合和字节；第二层在已有受信`packaging`环境核对wheel内部身份/RECORD以及扩展清单的`Requires-Dist`闭包。闭包不借用当前环境缺省已安装包，按Linux/CPython3.8条件和被要求的extras递归计算；缺包、版本冲突、直接URL、未知extra及无法绑定的内核条件拒绝。原v1.0检查行为不扩大，不能宣称基础清单新增了这些闭包检查。两层通过也不证明FMU原生打包工具、系统库、业务效果或生产许可。

- `api`：当前生产入口，默认启动；在共享网络上显式注册为唯一别名
  `dsnnml-api`，外部后端通过 `http://dsnnml-api:8080` 调用。不要依赖通用的
  Compose 服务名 `api`，以免与同机部署的业务后端发生 DNS 别名冲突。
- `remote-control`：仅为后续远程执行验收准备，放在 `remote-preview` profile 中，**默认不启动，也不代表 remote executor 已注册**。
- `remote-worker-cpu`：目标机演练模板，与控制面同属 `remote-preview` profile，默认不启动；正式
  Worker 数量和能力白名单在 D5/D6 通过后再固化；GPU 训练使用独立镜像和 Compose override，
  不与该 remote 预览模板混用。

## 构建

生产 Python 固定为 3.8。由于 Python 3.8 已停止上游常规安全维护，基础镜像必须来自组织内部镜像仓库，并由运维给出审查后的 digest，禁止直接使用 `python:3.8` 这类可变标签。

默认 Dockerfile 构建 **API/CPU Worker 基线镜像**。`PYPI_INDEX_URL` 必须指向组织内部审核过的通用 Python wheel 镜像源，`PYTORCH_CPU_INDEX_URL` 必须指向独立的 CPU wheel 镜像源；两个 URL 都不得包含账号、令牌或其他凭据。运行依赖由 `requirements-service-py38.lock` 精确锁定，构建阶段禁止再次解析项目依赖，并在最终层执行 `pip check`。PyTorch 固定为 2.4.1，CPU 镜像会拒绝任何带 CUDA 运行时的版本。这样 CPU 服务不携带数 GB 的 CUDA/cuDNN 依赖。GPU 训练已提供独立 `Dockerfile.gpu` 和 `compose.gpu.yaml`，必须使用受审查的 CUDA 12.1 + cuDNN 基础镜像及独立镜像 digest，不能复用 CPU 镜像。

```bash
docker build \
  --build-arg PYTHON_BASE_IMAGE=registry.example.com/base/python:3.8@sha256:<digest> \
  --build-arg PYPI_INDEX_URL=https://packages.example.com/pypi/simple \
  --build-arg PYTORCH_CPU_INDEX_URL=https://packages.example.com/pytorch/cpu \
  -f deployment/docker/Dockerfile \
  -t registry.example.com/dsnnml/service:<version> .
```

本地验证时可以临时使用 `https://pypi.org/simple` 和 PyTorch 官方 CPU wheel 源 `https://download.pytorch.org/whl/cpu`；生产构建不得依赖公网源。更新锁文件必须从通过完整 Python 3.8 回归和容器冒烟的 CPU 镜像提取，并在代码评审中说明依赖变化，禁止只因发现新版本而批量升级。推送后，把仓库返回的镜像 digest 写入由 `.env.example` 复制出的部署环境文件。镜像用途、版本和 digest 应分别记录，CPU 与 GPU 镜像不得共用同一个可变标签。

### GPU 镜像与启动

宿主机必须安装与驱动匹配的 NVIDIA Container Toolkit，并先通过
`docker run --rm --gpus all <reviewed-cuda-image> nvidia-smi`。GPU 镜像中的 CPython 3.8、CUDA
12.1、cuDNN 和 Torch wheel 必须来自组织内审查源并以 digest/精确版本固定：

```bash
docker build \
  --build-arg CUDA_PYTHON_BASE_IMAGE=registry.example.com/base/python-cuda:12.1-cudnn@sha256:<digest> \
  --build-arg PYPI_INDEX_URL=https://packages.example.com/pypi/simple \
  --build-arg PYTORCH_CUDA_INDEX_URL=https://packages.example.com/pytorch/cu121 \
  -f deployment/docker/Dockerfile.gpu \
  -t registry.example.com/dsnnml/service-gpu:<version> .

DSNNML_GPU_IMAGE=registry.example.com/dsnnml/service-gpu@sha256:<digest> \
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml \
  -f deployment/docker/compose.gpu.yaml up -d api
```

GPU override 默认只保留一块可见 GPU，且 `DSNNML_MAX_WORKERS` 应保持 `1`，直到目标机完成显存、
并发、取消和进程回收压测。启动后先查询 `/capabilities/devices`，必须看到
`cuda_available=true` 和对应 `devices[].id=cuda:0`；再运行 `scripts/check_cuda_runtime.py` 及至少一条真实生产单。
独立 POD/DMD/Krylov/BT 即使部署在 GPU 镜像中也仍选择 `cpu`。

## 首次部署

```bash
sudo install -d -o 10001 -g 10001 -m 0750 /srv/dsnnml/jobs
sudo install -d -o 10001 -g 10001 -m 0750 \
  /srv/dsnnml/control /srv/dsnnml/worker/state /srv/dsnnml/worker/workspace
docker network create platform_integration
dsnnml-deployment-preflight \
  --mode production \
  --config /etc/dsnnml/deployment-preflight.json \
  --output /srv/dsnnml/control/preflight-$(date -u +%Y%m%dT%H%M%SZ).json
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml config
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml up -d api
```

预检配置参考 `configs/deployment_preflight.example.json`。默认 `production` 模式严格要求原生 Ubuntu
Linux（拒绝 WSL）、宿主机 Python 3.8、
Docker/Compose 可用、数据目录归属 `10001:10001` 且位于本地文件系统、镜像使用 SHA-256 digest、
容器安全/资源限制完整、集成网络已存在、remote 仍由 profile 隔离，以及 Worker 标签与宿主机隔离
配置一致。命令只读取状态，报告遵循 `contracts/deployment-preflight-report.schema.json`；任一项失败
返回退出码 2，禁止继续启动容器。报告文件拒绝覆盖，便于审计留存。

### WSL 本地预验证

本机 WSL2 Ubuntu 可用于 Compose 渲染、镜像构建前检查和只读预验证，但必须显式使用非生产模式：

```bash
dsnnml-deployment-preflight \
  --mode wsl-prevalidation \
  --config /home/<user>/dsnnml-prevalidation/deployment-preflight.json \
  --output /home/<user>/dsnnml-prevalidation/prevalidation-report.json
```

代码目录可以从 `/mnt/c` 读取，
但 SQLite、任务目录、Worker 状态和工作空间必须放在 WSL 的 ext4（例如 `/home/...`），不能放在
`/mnt/c` 的 9p 文件系统。报告使用 `wsl_docker_read_only_prevalidation` scope；统一生产门禁会拒绝
该 scope，因此它只能证明工具链可运行，不能替代物理服务器上的磁盘、GPU、systemd、证书轮换和
告警送达验收。部署预检入口本身只依赖 Python 3.8 标准库；模型训练和 HTTP 服务仍按各自依赖组安装。

只有隔离的 R4.4 演练环境允许显式执行 `--profile remote-preview up -d`。启用前必须准备 Worker 专用
证书、状态/工作目录和 HTTPS 对象网关；这不会自动注册公开 DAG 的 remote executor。

外部后端应加入同名外部网络，并只调用算法 API；无需映射 DSNNML 主机端口。若需要从宿主机调试，可临时使用单独 override 文件绑定 `127.0.0.1`，不要修改生产模板对公网暴露端口。

## 资源与存储

- Compose 已设置 CPU、内存、PID、只读根文件系统、去除 Linux capabilities 和 `no-new-privileges`。
- `/srv/dsnnml/jobs` 必须位于本机 SSD，属主 UID/GID 为 `10001:10001`；SQLite 不放 NFS/CIFS。
- GPU 服务通过 NVIDIA Container Toolkit 和独立 GPU 镜像部署，一块 GPU 默认只运行一个训练进程；目标机压测前保持 `DSNNML_MAX_WORKERS=1`。
- DSNNML 容器禁止挂载 `/var/run/docker.sock`。
- 0.1.3 的异常 NPZ 预检使用系统临时目录展开，训练则使用任务工作区临时目录。容量按解压后的
  四数组及可能的 float32/int64 转换副本估算，不按压缩文件大小估算。模板 `/tmp` 是 1 GiB
  tmpfs，会计入容器内存；大文件由运维将 `TMPDIR` 指向权限受控、配额足够的本地 SSD 临时
  挂载，并维护崩溃残留清理。正常退出和协作取消会由服务清理本次展开目录。禁止为了通过
  预检关闭只读根文件系统或扩大挂载范围。

## 宿主机隔离与恢复

`dsnnml-docker-isolation` 在宿主机运行，不在容器内运行。默认只读查询；只有 `isolate --apply` 才停止同时匹配项目标签、角色标签和 Worker ID 的唯一容器。工具不会修改任务账本。

```bash
dsnnml-docker-isolation \
  --config /etc/dsnnml/docker-worker-isolation.json \
  --worker-id worker-cpu-01 query

dsnnml-docker-isolation \
  --config /etc/dsnnml/docker-worker-isolation.json \
  --worker-id worker-cpu-01 isolate --apply \
  --output /srv/dsnnml/control/worker-cpu-01-isolation.json
```

生成的证据文件再交给 `dsnnml-remote-reconcile --isolation-evidence ...`。该两阶段流程有意把“停止执行”和“修改控制账本”分开，任何一步失败都不能把旧任务错误地判定为已隔离。

R4.4 目标隔离、D5/D6 的每份验收材料还必须通过 `dsnnml-remote-evidence-record` 封装为结构化记录；
工具自动计算同目录证据包内附件的 SHA-256，并拒绝路径逃逸和覆盖既有记录。统一生产门禁要求
manifest `schema_version=1.1`，并复核记录的环境、代码版本、场景、kind、时间窗、结论及附件哈希。
生成记录时只保存脱敏命令，禁止把证书私钥、对象存储凭据或通知渠道令牌写入 JSON/附件。
记录完成后优先使用 `dsnnml-remote-production-review` 一次性预校验并封存 manifest 与统一门禁报告；
底层 `dsnnml-remote-evidence-manifest` 仍可用于分步诊断。两者都读取
`configs/remote_production_evidence_plan.example.json` 自动组装 manifest；工具要求 13 类记录完整且唯一、
全部记录位于输出目录对应的证据包内，并从记录推导场景结论和所有摘要，禁止手工填写哈希或通过标志。

## Python 3.8 离线 wheelhouse 交付

`requirements-service-py38.lock`只锁定版本；生产还需实际Linux x86_64 wheel及受审摘要。准备工具必须在CPython3.8/Linux CPU环境运行，默认v1.0为47个wheel（43运行依赖、三个构建工具、CPU Torch）；添加`--feature`后为v1.1的对应闭包，三类全选65个。只接受已存在空目录、HTTPS源和二进制wheel，禁止URL内嵌凭据/查询/片段；失败不写完成清单。

本地验证可使用公网源，生产交付应改为运维提供的内部预发布镜像源：

准备工具只在下载子进程中清除继承的 `PIP_*` 设置并通过空配置文件禁用宿主pip配置，禁用下载缓存，防止额外索引或find-links绕过显式来源。系统配置和代理不变；若内部源依赖pip专用证书/认证设置，不会静默继承，须另行评审接入方式。此限制不证明镜像返回的链接或重定向全部属于同一域名，生产仍需审核下载来源和制品摘要。

```bash
mkdir -p /srv/dsnnml/wheelhouse-staging
docker run --rm --read-only --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  --mount type=bind,src=/srv/dsnnml/wheelhouse-staging,dst=/wheelhouse \
  registry.example.com/dsnnml/service:<reviewed-digest> \
  dsnnml-prepare-wheelhouse \
    --output-dir /wheelhouse \
    --lock-file /opt/dsnnml/deployment/docker/requirements-service-py38.lock \
    --index-url https://packages.example.com/pypi/simple \
    --pytorch-cpu-index-url https://packages.example.com/pytorch/cpu
```

完成清单记录目标ABI、基础/所选扩展锁身份和摘要、完整wheel集合及有序整包摘要，不保存本机绝对路径或源URL。基础仍47项；扩展以明确选择和锁重算，不套用固定47。运维在获得独立批准后，使用下面的断网重建入口及相同选择，再执行运行验收；不要把本地公网下载或合成档案测试当已批准生产制品。

复制、上传或导入后，必须在相同目标镜像中执行只读复核；该命令重新计算锁文件摘要、文件集合、逐文件哈希与整包摘要，任何额外文件、缺失文件或内容变化都会失败：

```bash
dsnnml-verify-wheelhouse \
  --wheelhouse-dir /wheelhouse \
  --lock-file /opt/dsnnml/deployment/docker/requirements-service-py38.lock
```

最终离线重建应从空白的同版 Python 基础镜像开始，显式禁用容器网络并调用 `deployment/docker/verify-offline-wheelhouse.sh /wheelhouse /src "$REVIEWED_MANIFEST_SHA256"`。第三参数须来自可信审批记录，格式为 `sha256:<64位小写十六进制>`，不得把收到的目录自行计算摘要当作审批。脚本先以标准库校验目标运行时、清单及47文件闭包/摘要，失败时不运行pip；随后仅安装固定pip/setuptools/wheel/packaging，使用指定源码中的校验器复核所有wheel名称、版本和当前目标标签，通过后才安装算法运行依赖。最后以 `--no-build-isolation --no-deps` 安装本项目，执行 `pip check`、隔离原生导入检查和 CPU PyTorch 断言。旧两参数调用直接失败；不应在系统Python运行此安装脚本。摘要及标签检查不替代已审wheel来源或成功安装后的服务验收。

上述是不传扩展的基础调用。已批准扩展的重建在同一三个固定参数后追加特性，例（会安装，只在批准的隔离环境执行）：

```bash
sh deployment/docker/verify-offline-wheelhouse.sh \
  /wheelhouse /src "${REVIEWED_MANIFEST_SHA256:?independent approval required}" \
  --feature grpc --feature fmu --feature optuna
```

尾部仅允许`--feature NAME`成对参数，不能覆盖清单、锁或批准摘要；同一选择传给两个校验层，通过后才安装同目录固定扩展锁。基础、构建工具和扩展安装全部使用`--no-index --no-deps`，不再次解析扩展依赖；任一安装失败不继续其余安装、项目安装或验收。`pip check`仍为最终必经步骤。源目录、锁与wheel应来自受审交付并保持只读；使用干净隔离环境和断网限制，不在已混用第三方包的宿主环境运行。

### 生产离线镜像构建

`Dockerfile.offline`是受审wheelhouse复核后的断网构建入口。运维先准备以digest固定的CPython3.8基础镜像；wheelhouse通过BuildKit命名只读上下文挂载，不复制到最终镜像层。清单文件SHA-256须独立批准，不同于清单内`aggregate_sha256`：前者绑定JSON文件，后者校验实际wheel有序集合（基础47个，扩展按所选锁计算）。

```bash
WHEELHOUSE=/srv/dsnnml/wheelhouse-approved
MANIFEST_SHA256="${REVIEWED_MANIFEST_SHA256:?Set independently approved manifest SHA-256}"
WHEELHOUSE_FEATURES=""  # 基础配置；已批准全选时改为 "grpc fmu optuna"

docker buildx build --load --pull=false --network=none \
  --build-context wheelhouse="$WHEELHOUSE" \
  --build-arg PYTHON_BASE_IMAGE=registry.example.com/base/python:3.8@sha256:<digest> \
  --build-arg WHEELHOUSE_MANIFEST_SHA256="$MANIFEST_SHA256" \
  --build-arg WHEELHOUSE_FEATURES="$WHEELHOUSE_FEATURES" \
  -f deployment/docker/Dockerfile.offline \
  -t registry.example.com/dsnnml/service:<version> .
```

标准库bootstrap先核验独立批准摘要、CPython3.8/Linux目标、基础及所选扩展锁、固定工具/CPU Torch和完整文件集合；选择必须与清单相符。安装受审packaging后再检查wheel身份、标签、RECORD及扩展闭包。`WHEELHOUSE_FEATURES`为以空格分隔的名称，不是自由命令或额外pip参数，未知/重复值拒绝且禁用通配符展开；默认为空。所有安装使用`--no-index --no-deps`；`--network=none`限制RUN联网，`--pull=false`不主动刷新镜像。仍需已存在且已核对digest的本地基础镜像和支持命名上下文的BuildKit。本轮只验命令编排，未构建镜像；FMU工具、可选模块原生加载及实际服务调用需目标环境另验。

构建成功后先在隔离网络运行健康检查和最小 API 冒烟，再推送内部镜像仓库；以仓库返回的 RepoDigest 写入部署环境文件，不能把本地镜像 ID 当作 RepoDigest。
