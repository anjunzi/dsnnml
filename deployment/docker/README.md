# Ubuntu 物理机 + Docker 部署边界

本目录只部署 **DSNNML 独立算法服务**。外部后端、前端由对应团队维护自己的 Compose 项目；双方只共享一个由运维预创建的 `platform_integration` Docker 网络。不得把三套服务合并为一个 Compose 项目，也不得让外部系统直接读写 DSNNML 的 SQLite、任务目录或模型产物目录。

首次部署到目标 Ubuntu 服务器时，按
[目标 Ubuntu 服务器生产测试清单](UBUNTU_PRODUCTION_TEST_CHECKLIST.md) 逐项执行；任一失败停止扩大部署范围。
本地发布候选的当前验证结论统一记录在
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)，目标机结果不得回写为通过，除非已实际留存对应证据。

## 当前可启用范围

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

`requirements-service-py38.lock` 只锁定版本；生产离线构建还应交付实际 Linux x86_64 wheel 及其哈希。`dsnnml-prepare-wheelhouse` 必须在本项目已验证的 CPython 3.8 Linux CPU 镜像中运行，输出固定为 47 个 wheel：43 个服务运行依赖、`pip/setuptools/wheel` 三个构建工具和 `torch==2.4.1+cpu`。工具仅接受已存在的空目录、HTTPS 镜像源和纯二进制 wheel，禁止 URL 内嵌账号、密码、查询参数或片段；失败时不会写完成清单。

本地验证可使用公网源，生产交付应改为运维提供的内部预发布镜像源：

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

成功后以 `wheelhouse-manifest.json` 为导入清单。它记录目标 ABI、锁文件逻辑身份及摘要、47 个文件的逐文件 SHA-256 和按文件名排序计算的整包摘要，但刻意不记录执行机绝对路径或镜像源 URL，避免本机信息、凭据或内部拓扑进入交付物。运维将这批 wheel 导入生产内部仓库后，应在断公网环境使用 `pip install --no-index --find-links=<wheelhouse>` 重建并执行 `pip check`、PyTorch CPU 断言和服务冒烟；不要直接把本地公网 wheelhouse 当成已批准的生产仓库。

复制、上传或导入后，必须在相同目标镜像中执行只读复核；该命令重新计算锁文件摘要、文件集合、逐文件哈希与整包摘要，任何额外文件、缺失文件或内容变化都会失败：

```bash
dsnnml-verify-wheelhouse \
  --wheelhouse-dir /wheelhouse \
  --lock-file /opt/dsnnml/deployment/docker/requirements-service-py38.lock
```

最终离线重建应从空白的同版 Python 基础镜像开始，显式禁用容器网络并调用 `deployment/docker/verify-offline-wheelhouse.sh /wheelhouse /src`。脚本仅从 wheelhouse 安装全部 47 个固定版本，再以 `--no-build-isolation --no-deps` 安装本项目，执行 `pip check`、核心模块导入和 CPU PyTorch 断言；任何缺包都会在无网络条件下直接失败。

### 生产离线镜像构建

`Dockerfile.offline` 是 wheelhouse 导入内部仓库并复核后的正式断网构建入口。运维应先把受审查且以 digest 固定的 CPython 3.8 基础镜像导入本机；Dockerfile 不声明外部 frontend，wheelhouse 通过 BuildKit 命名只读上下文挂载，不会复制进最终镜像层。构建前独立记录清单文件自身的 SHA-256，注意它不同于清单中的 `aggregate_sha256`：前者审批 JSON 文件，后者校验 47 个 wheel 的有序集合。

```bash
WHEELHOUSE=/srv/dsnnml/wheelhouse-approved
MANIFEST_SHA256="sha256:$(sha256sum "$WHEELHOUSE/wheelhouse-manifest.json" | cut -d' ' -f1)"

docker buildx build --load --pull=false --network=none \
  --build-context wheelhouse="$WHEELHOUSE" \
  --build-arg PYTHON_BASE_IMAGE=registry.example.com/base/python:3.8@sha256:<digest> \
  --build-arg WHEELHOUSE_MANIFEST_SHA256="$MANIFEST_SHA256" \
  -f deployment/docker/Dockerfile.offline \
  -t registry.example.com/dsnnml/service:<version> .
```

标准库 bootstrap 会在执行任何第三方 wheel 内容前核验：清单文件审批摘要、CPython 3.8/Linux x86_64 目标、锁文件摘要、固定构建工具与 CPU PyTorch 身份、47 个文件的闭包/大小/SHA-256 和整包摘要。安装 `packaging` 后再复核 wheel 名称、版本和目标标签。所有 pip 命令使用 `--no-index`；`--network=none` 禁止 Dockerfile `RUN` 阶段联网，`--pull=false` 防止主动刷新基础镜像。空气隔离主机仍必须提前具备本地基础镜像和支持命名构建上下文的 BuildKit，构建前应以 `docker image inspect` 核对本地镜像 digest。

构建成功后先在隔离网络运行健康检查和最小 API 冒烟，再推送内部镜像仓库；以仓库返回的 RepoDigest 写入部署环境文件，不能把本地镜像 ID 当作 RepoDigest。
