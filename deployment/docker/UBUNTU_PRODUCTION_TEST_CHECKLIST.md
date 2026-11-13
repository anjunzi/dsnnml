# 目标 Ubuntu 服务器生产测试清单

两份式单API入口使用普通桥接网络、仅绑定宿主回环端口；禁止外连由离线宿主／运维出站策略保障。目标方必须验证容器出站拒绝策略及受控API入口，不能把`--network=none`独立测试当作Compose出站围栏。本项目不会自动修改宿主防火墙。

本文用于 DSNNML 独立算法服务目标机验收。外部后端和前端独立部署；平台集成可经受控共享网络调用`http://dsnnml-api:8080`，新两份式首次本机检查则仅绑定宿主loopback，不默认开放平台或公网。
当前本地验证结果和未关闭门禁见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本清单只记录目标机实际执行结果。

2026-11-13新增两份式交付验收：按[新方案](SPLIT_DELIVERY.md)核对两个独立批准摘要、环境与算法兼容绑定、导入身份、无宿主Python的断网应用构建、单API Compose、容器数据URI、权限与持久化；新工具和新包尚待实施，不能勾选为已通过。普通升级重建与维护者固定容器停机恢复分别验收，不混用凭据。

2026-11-12历史：CPU/GPU完整镜像曾完成本机导出、导入与断网运行，见[历史部署记录](历史部署记录.md)。当时采用完整镜像导入，无需目标机重建；新两份式方案增加目标机离线应用构建，旧结果不覆盖该步骤。目标Ubuntu项目仍未勾选通过。

本机验收按受核验tar及镜像ID选择候选，不把本地ID冒充仓库RepoDigest。正式生产仍保留既有发布身份门禁；完全离线生产采用内网镜像仓库还是单独批准的离线登记清单，需要目标环境和运维审批确认，不由本轮本机通过自动更改。

## 1. 发布物与身份

- 只使用本次发布单明确指定的源码包及其SHA-256；不要按历史日期文件名或根目录的`dsnnml.zip`自行选包。
- 在目标机用`sha256sum`核对收到的源码包实际文件名，结果必须与独立提供的本次交付摘要一致；文件存在或文件名相同不代表已批准发布。
- 解压后复核 `RELEASE-MANIFEST.json` 中每个文件的大小和 SHA-256。
- 历史来源记录：10月29日本地已有基础/grpc/optuna/grpc+optuna四组真实来源完整候选，摘要见[交付表](历史部署记录.md#进入真实依赖验收前需要维护者运维提供什么)，该批没有安装或发布批准。后续本机候选已获必要安装授权并完成镜像验收，但不替代目标生产批准。FMU仍暂缓；官方FMPy0.3.20文件被RECORD拒绝，含FMU配置没有完成清单。不得用包含被拒文件的原始`files/`目录、重打包或忽略该检查进行安装。
- 本地可选配置新候选已有源码2229文件、wheel659文件的身份及解包工具检查，但不是pip安装/干净环境/目标机证明。版本号同为0.1.16不能区分旧候选；依照发布单摘要选包，并另行核对本机命令启动器与真实原生功能。当前候选摘要见演进计划首节，不能从“测试通过”推断发布已批准。
- 基础HTTP/CPU使用v1.0/47包；gRPC、FMU、Optuna须显式选择对应v1.1候选锁与受审wheel。两个校验入口均传相同`--feature`，离线shell同样追加这些参数，Docker用`WHEELHOUSE_FEATURES`；不要由收到的清单自动决定批准范围。独立批准摘要、完整文件与来源核对通过后才进入隔离安装，功能仍须目标机实际验收，不能凭命令编排测试勾选通过。见[离线交付说明](历史部署记录.md#python-38-离线-wheelhouse-交付)。
- 正式启动只接受内部镜像仓库返回的不可变 `repo@sha256:<digest>`。本地 image ID、可变 tag 和源码包哈希不能替代 RepoDigest。

任一身份不一致立即停止，不解压覆盖旧版本、不启动容器。

## 2. 宿主机前置条件

- 原生 Ubuntu 物理机，不是 WSL；Docker Engine 和 Compose v2 可用。容器方案的Python由镜像提供（本候选3.8.20），宿主无需另装Python；源码/虚拟环境部署才需单独满足Python3.8条件。GPU还需宿主NVIDIA驱动与容器GPU支持。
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

冒烟参数在创建订单前校验：等待时限须为有限正数，轮询间隔为0.1～30秒。等待超时会对本次新提交的Job请求取消并以失败退出；请求取消不等于终态或资源释放已确认，取消失败时应按报出的Job ID继续核查。`--timeout`约束轮询等待，不是整个命令的硬截止；在途HTTP请求及取消请求各自受客户端网络超时控制。

- FieldSurrogate 订单成功，验收结论为 `passed`，包含三个 `node_process` 阶段并可下载自包含 ONNX。
- LSTMBlackbox 订单成功，包含一个 `node_process` 阶段、模型卡和自包含 ONNX；该样例未提交验收规则，状态须为 `not_requested`，不能称验收通过。
- 工具在读取产物前自动核对请求与 `acceptance_status`：有规则必须 `passed`，无规则必须 `not_requested`，其它值或缺失均失败。运行 `succeeded` 本身不等于验收通过；通过合成样例规则也不等于真实业务批准。
- 模型卡须匹配本次 `job_id` 与提交图的 `graph_id`，使用当前1.0单产物合同，并明确请求/主格式为ONNX、产物已就绪且可下载。此检查不将业务变量名与ONNX张量名直接等同，也不证明图的数值语义或下载字节与模型卡存在密码学绑定。
- 下载模型须通过 ONNX 解析与结构检查，拒绝错误文本、非法图及引用外部权重的单文件产物；报告记录实际下载字节的 `onnx_checksum` 和 `onnx_structure_valid`。此检查不运行推理，不证明数值精度、输入输出与模型卡一致或业务验收通过。
- `/health` 返回正常，OpenAPI 路径及HTTP方法与同一源码/镜像中的 `deployment/docker/public-api-operations.json` 完全一致（2026-10-25：130条路径、131个操作）。基线包含模型/组合Shape推导、统一生产预检及多目标TPE入口；接口已注册不表示受控提交开关已开启。冒烟工具逐项比较，不只比较数量；新增/删除接口时须同步审查基线，并运行 `tests/deployment/test_deployed_service_smoke.py` 的当前服务Schema对照测试。样例摘要检查覆盖全部16份 `production_order*.json`，包括不带 `.local` 后缀的Conv1d/Conv3d与模态补偿请求，只重定位URI而不改来源。此检查不代替字段Schema、真实部署或业务能力验收。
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
