# 目标 Ubuntu 服务器生产测试清单

本文用于 DSNNML 独立算法服务首次部署。外部后端和前端不进入本 Compose 项目；外部后端只通过共享 Docker 网络调用 `http://dsnnml-api:8080`。
当前本地验证结果和未关闭门禁见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本清单只记录目标机实际执行结果。

## 1. 发布物与身份

- 只使用本次生成的 `dsnnml-source-rc-20260812.zip`，禁止使用项目根目录的历史 `dsnnml.zip`。
- 在目标机执行 `sha256sum dsnnml-source-rc-20260812.zip`，结果必须与交付摘要一致。
- 解压后复核 `RELEASE-MANIFEST.json` 中每个文件的大小和 SHA-256。
- wheelhouse 必须单独传输并通过 `dsnnml-verify-wheelhouse` 复核；当前清单应包含 47 个 wheel。
- 正式启动只接受内部镜像仓库返回的不可变 `repo@sha256:<digest>`。本地 image ID、可变 tag 和源码包哈希不能替代 RepoDigest。

任一身份不一致立即停止，不解压覆盖旧版本、不启动容器。

## 2. 宿主机前置条件

- 原生 Ubuntu 物理机，不是 WSL；宿主 Python 为 3.8，Docker Engine 和 Compose v2 可用。
- `/srv/dsnnml/jobs` 位于本机 SSD 的 Linux 文件系统，不能位于 NFS、CIFS 或其它共享文件系统。
- 预留至少 4 CPU、8 GiB 可用内存及足够的任务产物空间；生产初始配置只启动一个训练 worker。
- 由运维预创建共享网络：`docker network create platform_integration`。若已存在，只做检查，不重复创建。
- 外部后端加入同一个共享网络，调用别名 `dsnnml-api`；不映射 DSNNML 主机端口，不读取 DSNNML SQLite 或任务目录。

## 3. 目录、环境和预检

```bash
sudo install -d -o 10001 -g 10001 -m 0750 /srv/dsnnml/jobs
sudo install -d -o 10001 -g 10001 -m 0750 /srv/dsnnml/control
cp deployment/docker/.env.example /etc/dsnnml/dsnnml.env
```

将 `DSNNML_IMAGE` 改为内部仓库 RepoDigest，再执行：

```bash
dsnnml-deployment-preflight \
  --mode production \
  --config /etc/dsnnml/deployment-preflight.json \
  --output /srv/dsnnml/control/preflight-$(date -u +%Y%m%dT%H%M%SZ).json
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml config
```

预检退出码必须为 0，报告中全部检查必须通过，scope 必须是生产物理机范围。退出码 2、WSL scope、数据目录属主/文件系统错误、镜像非 digest、资源或安全限制缺失时均停止。

## 4. 启动与真实 HTTP 全链路

```bash
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml up -d api
docker compose --env-file /etc/dsnnml/dsnnml.env \
  -f deployment/docker/compose.dsnnml.yaml ps
```

容器必须为 healthy。随后用相同不可变镜像，从共享网络运行已内置的双模型冒烟：

```bash
set -a
. /etc/dsnnml/dsnnml.env
set +a
docker run --rm --network platform_integration \
  "$DSNNML_IMAGE" python scripts/verify_deployed_service.py \
  --base-url http://dsnnml-api:8080 \
  --timeout 120 --poll-interval 0.2
```

必须同时满足：

- FieldSurrogate 订单成功，验收结论为 `passed`，包含三个 `node_process` 阶段并可下载非空 ONNX。
- LSTMBlackbox 订单成功，包含一个 `node_process` 阶段、模型卡和非空 ONNX。
- `/health` 返回正常，OpenAPI 路径集合与当前 19 个正式路径完全一致，包含设备目录及三个 `/coupling/*` 路径。
- 在共享网络使用 `python scripts/verify_coupling_api.py --base-url http://dsnnml-api:8080` 验证四个同步耦合案例；重算案例必须返回 `recompute` 而非成功校正。
- 容器以 `10001:10001` 运行，根文件系统只读，Linux capabilities 全部移除，并启用 `no-new-privileges`。

## 5. 重启恢复与后端联调

1. 记录两个冒烟订单 ID 和任务 ID。
2. 执行 `docker compose ... restart api`。
3. 重新查询 `/production-orders/{id}`、`/jobs/{id}`、阶段、模型卡和模型下载，必须全部可恢复。
4. 外部后端使用 `POST /production-orders` 提交新任务，并轮询 `GET /jobs/{id}`；`POST /jobs` 仅为旧兼容入口，不用于新对接。
5. 验证后端的超时、幂等键、取消、错误码映射和产物下载，不让浏览器直接访问算法容器。

## 6. 本轮明确不启用

- 不运行 `--profile remote-preview`；远程执行尚需目标环境 R4.4、D5、D6 证据门禁。
- CPU 基线轮次不启用 GPU 镜像；GPU 候选必须另按下一节验收，不能继承 CPU 结论。
- 不把主机端口暴露到公网，不在算法服务内实现外部用户认证和业务数据库。

## 7. GPU 候选附加验收

GPU 部署使用 `Dockerfile.gpu`、独立不可变镜像和 `compose.gpu.yaml`。除前述全部 CPU/接口门禁外，
还必须满足：

1. 宿主机 `nvidia-smi` 与 `docker run --rm --gpus all <reviewed-cuda-image> nvidia-smi` 均成功；
2. `GET /capabilities/devices` 返回 `cuda_available=true`，且目标 `devices[].id` 可用；
3. 容器内 `python scripts/check_cuda_runtime.py` 完成真实反向传播和优化器更新；
4. 分别以 `--device cuda` 运行 LSTM、固定 FieldSurrogate、显式 POD→GNN→Decoder 三个最小验证脚本；
5. 保持单 GPU、单 Worker，验证训练中取消、整体超时和容器重启后 GPU 进程/显存能够释放；
6. 记录镜像 RepoDigest、驱动、CUDA/Torch、GPU 型号/显存、订单与任务 ID、峰值显存及日志。

任一项失败只能保留 CPU 候选结论，不得把 GPU 显示为已验收生产能力。POD/DMD/Krylov/BT
独立降维仍提交 `device=cpu`。

## 8. 上线判定

只有发布身份、生产预检、双模型全链路、容器安全属性、重启恢复和外部后端联调全部通过，才可把本镜像标记为目标机生产候选。任何失败均保留预检报告、Compose 渲染结果、容器日志、订单 ID 和镜像 RepoDigest，停止扩大部署范围。
