# DSNNML 离线快速启动

两份 ZIP，启动一个算法 API 容器。使用前核对版本和独立传递的摘要；本说明以解压工作目录为起点。旧包与新包不能混配，旧版操作记录中的摘要不能用于本次核验。

先读包外 `交付与联调清单-20261214-1.md` 的冻结 ZIP 勘误。接后端 MinIO 时，完成 §1–2 和存储准备后直接按文末 MinIO 指南启动，跳过 §3 的纯本地启动命令。

**20261214.1 离线受控候选**：仅配对 `ENV-PY38-LINUX-AMD64-20261213.3` 和 `REL-0.1.18-20261214.1`。Python3.8.20 / PyTorch 2.4.1，3.12仅留存历史证据。仅适用于离线受控环境、可信数据及模型，不作为联网生产安全基线。目标为 Ubuntu WSL2 x86_64；宿主变更须复验。Linux TPE暂停、WIN01待审、FMU暂缓。

历史包不自动复用；复用检查为 `review_required` 时先停止并复核。仓库见 `design/当前推进计划-20261124.md` 与 `deployment/docker/SPLIT_DELIVERY.md`，解压后从 `release/source/` 下查阅。

环境包包含 Python 3.8.20、S3 客户端、gRPC、Optuna 及 CPU、GPU（CUDA 12.1）两种运行镜像，按需任选其一。GPU 指 PyTorch 训练；内置 ONNX Runtime 只作 CPU 回读。独立 SDK 的可选 CUDA 推理环境不在包内，不在运行容器内临时安装依赖。算法包包含 wheel、源码、样例和资料。独立 MinIO 服务及任何密钥均不随包交付。默认 Compose 仅使用本地数据。
宿主需 Docker Engine、Docker Compose v2 或兼容版本、支持 `docker build --provenance=false` 的 Buildx/BuildKit、unzip、sha256sum、curl；不需要宿主 Python。GPU 另需 NVIDIA 驱动与容器支持。先确认磁盘能同时容纳两份 ZIP、解压目录、镜像层与任务数据。

## 1. 核验、解包、离线构建

从独立可信渠道取得两个 ZIP 的 SHA-256及两份 `SHA256SUMS` 文件的 SHA-256。不要只相信包旁边同来源的摘要。以下填入批准值；在全新空目录操作，不覆盖旧发布。

```bash
set -euo pipefail
ENV_ZIP_SHA=填入环境ZIP摘要
REL_ZIP_SHA=填入算法ZIP摘要
printf '%s  %s\n' "$ENV_ZIP_SHA" dsnnml-environment.zip | sha256sum -c -
printf '%s  %s\n' "$REL_ZIP_SHA" dsnnml-release.zip | sha256sum -c -
unzip dsnnml-environment.zip
unzip dsnnml-release.zip
ENV_TABLE_SHA=填入环境SHA256SUMS摘要
REL_TABLE_SHA=填入算法SHA256SUMS摘要
bash release/start-offline.sh "$PWD/environment" "$PWD/release" \
  "$ENV_TABLE_SHA" "$REL_TABLE_SHA" cpu dsnnml-service:release-local-cpu
```

脚本核验、拒绝冲突标签、导入环境、断网构建并核对源码／wheel与环境层；只构建，不启动或替换服务。保存打印的 `sha256:...` 应用镜像ID。GPU将 `cpu` 改为 `gpu` 并使用新标签。不要运行未核验ZIP内的脚本；不匹配即停止，不自动补包。

## 2. 准备目录和样例

以下目录必须全新且专用；已有目录先由运维核对，不清空、不递归改权限。

```bash
sudo install -d -m 0755 -o 10001 -g 10001 /srv/dsnnml/data
sudo install -d -m 0750 -o 10001 -g 10001 /srv/dsnnml/jobs
DSNNML_IMAGE=sha256:填入应用镜像ID
docker run --rm --pull=never --network=none --read-only \
  --cap-drop=ALL --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,size=256m,mode=1777 \
  --mount type=bind,src=/srv/dsnnml/data,dst=/data \
  "$DSNNML_IMAGE" python -B -m scripts.prepare_sample_data --output-dir /data/samples-001
cp release/offline.env.example ./deploy.env
```

编辑 `deploy.env` 填写实际镜像ID、数据／任务绝对路径和端口。配置放在`release/`外的解压工作目录，不修改已封存 `release/`。样例准备不训练；仅预检及来源依赖样例遵守 `release/source/sample_data/WORKFLOWS.md`。历史合成模型不授予目标服务的父Run或恢复资格。

## 3. Compose 启动和检查

确认 `docker compose up --help` 支持 `--wait` 和 `--wait-timeout`。等待健康最多 120 秒；失败时先用相同项目名、环境文件及叠加配置执行 `ps`、`logs --tail 80 api`，排查挂载和端口，勿继续提交或删除任务卷。

首次启动先执行 `docker ps -a --filter label=com.docker.compose.project=dsnnml`。若已有容器（含停止状态），暂停交维护者确认，不能用新解压目录覆盖同名项目。需要改端口时编辑外部 `deploy.env` 的 `DSNNML_PORT=18080`，下方命令从 deploy.env 读取端口，容器内部仍为 8080。

```bash
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml config
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml up -d --wait --wait-timeout 120 --no-build --pull never api
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml ps
DSNNML_PORT=$(awk -F= '$1=="DSNNML_PORT"{print $2}' deploy.env)
[[ $DSNNML_PORT =~ ^[0-9]{1,5}$ ]] || { echo '检查 deploy.env 的唯一端口值'; exit 1; }
base="http://127.0.0.1:$DSNNML_PORT"
curl --fail "$base/health"
curl --fail "$base/capabilities/components"
curl --fail -H 'Content-Type: application/json' \
  --data-binary @/srv/dsnnml/data/samples-001/minimal_lstm_blackbox/production_order.local.json \
  "$base/production-orders/validate"
```

GPU须在每条Compose命令的 `config/up/ps` 前追加 `-f release/compose.offline.gpu.yaml`，使用GPU应用ID。CPU-only算法不能强制CUDA。

**多卡宿主如何选卡**：启动前用 `nvidia-smi -L` 核对宿主编号。在外部 `deploy.env` 写 `DSNNML_GPU_ID=1` 选择宿主第二张卡（默认 0）。本模板每实例只暴露一张卡，不填逗号列表。启动后请求 `GET /capabilities/devices`，用 `devices` 中 `available=true` 的 CUDA **逻辑编号**提交，例如 `"device":"cuda:0"`。即使选了宿主 1 号卡，容器内唯一可见的卡通常仍是 0 号。不要给运行中的任务换卡。多实例需分开配置项目名、端口、任务卷和私有缓存。

API仅绑定回环端口，使用普通桥接网络；禁止外连由离线宿主／运维出站策略保障，Compose本身不作禁止外连保证，也不自动修改宿主防火墙。目标机接入前须验证出站策略；外部API接入由运维配置受控入口。默认只启HTTP API；gRPC推理仍按源码指南显式启动，不因安装依赖自动监听端口。
预检HTTP 200后还须同时确认`valid=true`和`submission_ready=true`，处理错误及告警，再由用户明确选择`POST /production-orders`；`GET /jobs/{id}`查询终态，202不是成功。样例不是业务精度验收集。

## 4. 更新和边界

只换 release 时，必须有复用检查和新版本验收记录，并核对环境清单、镜像 ID 和版本。依赖或启用特性改变时不能靠相同 Python 版本判断。升级前停止新任务准入，确认终态和停止证明，保存一致备份，再用独立目录与标签验证；不要覆盖历史包或跨容器补造停止凭据。
普通Compose重建不提供跨容器续训资格，不删除任务卷、不补造凭据、不自动fresh。维护者计划停机见 `release/source/deployment/docker/MAINTAINER_SUPERVISOR.md`，仅限固定宿主、镜像和容器。
## 接入后端 MinIO（0.1.18，可选）

优先读包外修订 4 的 `MinIO训练与交付闭环.md`（含缓存硬链接检查和 J5），代理例外及计划重启等待步骤见交付目录 04 运维手册；`release/source/design/MinIO训练与交付闭环.md` 仅供参考，在启动前准备输入 v2、发布 v9、私有缓存和独立凭据。使用 `-f release/compose.offline.yaml -f release/compose.offline.s3.yaml`，GPU 再追加 `-f release/compose.offline.gpu.yaml`。宿主仍只发布回环端口，除健康检查外须传后端 Bearer。仅预置 LSTM、FieldSurrogate 和 POD→GNN→PODDecoder 支持本动态闭环，命令与样例见上述指南。默认本地模式不变。旧版 S3 预备模式仍为受控 CPU，不要给默认启动命令简单追加 S3 参数。
