# DSNNML 离线快速启动

2026-12-03现行边界：开发/检查/测试仅Python3.8.20，3.12仅留存；以[当前队列](../../design/当前推进计划-20261124.md)为准。本页历史包、运行及清理记录保留原身份，不代表当前源码或目标环境已获资格。不自动安装、部署、打包、清理或提交；命令只作操作说明，须满足各自前提。Linux TPE暂停、WIN01待审、FMU暂缓。

> **2026-11-25 运行时变更：**开发入口已回迁至 Python 3.8.20 / PyTorch 2.4.1，限定离线/受控环境与可信输入，不是联网生产安全基线。Windows/Linux本轮CPU兼容范围已验，旧Windows主环境已清理；GPU和更广恢复范围未复验。Windows使用 `.venv38`；S3依赖使用 `deployment/validation/requirements-s3-py38.txt`。本轮实测、待验与清理见[回迁记录](../../design/Python38受控回迁与清理记录.md)。本文此前3.12和旧候选通过数均按历史保留，不自动继承到新运行时；旧两包不回写、不重打包。

本页仅适用于保留的Python3.8历史两包；当前源码已回迁3.8受控基线，但尚未生成新包，不能因版本相同而混用。见[回迁记录](../../design/Python38受控回迁与清理记录.md)。两份包、一个算法 API 容器。历史环境包包含 CPU/GPU 两个 Python 3.8.20 环境镜像；算法包包含 wheel、源码、文档、原始样例及21个历史合成模型附件。FMU不包含。
宿主需要 Docker Engine、Docker Compose、unzip、sha256sum；常规部署不需要宿主 Python。GPU另需 NVIDIA 驱动与容器支持。本机候选不代表目标 Ubuntu 或生产已批准。

## 1. 核验、解包、离线构建

从独立可信渠道取得两个 ZIP 的 SHA-256及两份 `SHA256SUMS` 文件的 SHA-256。不要只相信包旁边同来源的摘要。以下填入批准值；在全新空目录操作，不覆盖旧发布。

```bash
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

## 3. Compose启动和检查

首次部署按[交付说明](交付说明.md)先用`docker ps -a --filter label=com.docker.compose.project=dsnnml`检查同名项目；若已有容器（包括停止状态），暂停交维护者确认，不直接执行`up`覆盖。新解压目录不会隔离同名项目。

```bash
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml config
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml up -d --no-build --pull never api
docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml ps
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/capabilities/components
curl --fail -H 'Content-Type: application/json' \
  --data-binary @/srv/dsnnml/data/samples-001/minimal_lstm_blackbox/production_order.local.json \
  http://127.0.0.1:8080/production-orders/validate
```

GPU须在每条Compose命令的 `config/up/ps` 前追加 `-f release/compose.offline.gpu.yaml`，使用GPU应用ID；训练请求仍须明确 `device: cuda`。CPU-only算法不能强制CUDA。
API仅绑定回环端口，使用普通桥接网络；禁止外连由离线宿主／运维出站策略保障，Compose本身不作禁止外连保证，也不自动修改宿主防火墙。目标机接入前须验证出站策略；外部API接入由运维配置受控入口。默认只启HTTP API；gRPC推理仍按源码指南显式启动，不因安装依赖自动监听端口。
预检HTTP 200后还须同时确认`valid=true`和`submission_ready=true`，处理错误及告警，再由用户明确选择`POST /production-orders`；`GET /jobs/{id}`查询终态，202不是成功。样例不是业务精度验收集。

## 4. 更新和边界

只有环境身份、运行依赖/原生库/启用特性等经复用门禁及新候选验收通过，才只传新算法包；不仅比较Python版本。当前源码相对旧两包的既有判定为`review_required`，含S3新增依赖，尚未批准只换release，见[复用说明](SPLIT_DELIVERY.md#71-维护者先判定环境能否复用)。错配拒绝。升级前关闭新任务准入、确认终态和停止证明、保存一致备份，再用独立目录与标签验证新版本。
普通Compose重建不提供跨容器续训资格，不删除任务卷、不补造凭据、不自动fresh。维护者计划停机见 `release/source/deployment/docker/MAINTAINER_SUPERVISOR.md`，仅限固定宿主、镜像和容器。
API示例见 `release/source/design/api/HTTP_API_REFERENCE.md`；前后端边界见 `release/source/EXTERNAL_INTEGRATION_TASKS.md`。Python3.8保留，WIN01待审、FMU暂缓；目标Ubuntu/GPU及生产批准另行确认。
