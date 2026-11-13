# 两份式离线交付与服务器操作规范

2026-11-13确认。交付拆成环境镜像包和算法代码资料包，运行时仍为一个完整算法服务容器。

现阶段两包已生成，源码冻结于`d495d90`；环境包3.29GB、算法资料包12.75MB。本机最终CPU/GPU Compose各完成2条最小HTTP链路；独立断网专项54项基于明确登记的B镜像，675个算法／资源载荷及环境父层与最终C一致，复用范围见[实际验收记录](split-delivery-acceptance-20261113.json)。不合并成C上的54次新执行。Ubuntu脚本完整执行、目标配置／出站控制及生产批准尚未完成。之后的仓库提交只补本次验收资料，不回写已封存包。
本页是已确认的实施合同；拆分打包器、绑定校验器、`Dockerfile.application`及`compose.offline.yaml`已加入。本轮用户确认生成两包，真实构建和验收独立登记；目标环境与生产批准不因此开放。接收方优先使用[快速操作](QUICKSTART_OFFLINE.md)。

## 1. 两份包分别包含什么

| 交付物 | 内容与身份 | 更新规则 |
|---|---|---|
| 环境镜像包 `environment/` | `images.tar`、`environment-manifest.json`、`SHA256SUMS`；操作系统用户空间、Python3.8、锁定依赖、CPU或CUDA类型、平台架构、镜像ID、依赖清单与摘要、验收范围 | 依赖或系统运行库改变才产生新环境版本；不含项目算法、任务、权重或私钥 |
| 算法代码资料包 `release/` | `release-manifest.json`、`SHA256SUMS`、算法wheel、配套源码、脚本、配置／合同、两种Compose配置、离线应用Dockerfile、README、`sample_data/`和经审样例模型附件 | 每次算法／资料发布独立版本；绑定允许的环境清单摘要、镜像ID、平台和依赖身份 |

第二份包不重复携带Python或完整wheelhouse。样例模型可作为该包内独立附件，清单分别标记数据、模型、资料的大小和摘要；需要减小时可明确选择不含模型附件的配置，不能悄悄缺失承诺的样例。
算法wheel、源码与实际加载模块必须一致；不能只比较`0.1.16`等版本字符串。资料变化也应产生新的发布清单，原批准摘要不复用。

环境与应用采用Docker镜像层复用，不是两个互借Python环境的容器。常规`docker save`包含父层，分别导出环境镜像和完整服务镜像不会得到小型应用增量包。因此第二份交付选择代码资料，而非再次导出完整镜像。
依据：[Docker镜像分层](https://docs.docker.com/get-started/docker-concepts/building-images/understanding-image-layers/)、[镜像导出](https://docs.docker.com/reference/cli/docker/image/save/)。

## 2. 首次部署前确认

目标机需要Docker Engine、Compose插件、已验的本地离线构建能力和充足空间；不依赖宿主Python、pip或互联网。
GPU版还需要宿主兼容驱动及NVIDIA容器支持。Ubuntu版本、CPU架构、GPU／驱动、内存与存储由目标方提供，不能从本机结果直接推断。
镜像内Debian用户空间与宿主Ubuntu不是同一发行版；以实际平台和驱动兼容验收为准。

运维准备独立目录：

| 宿主目录示例 | 容器用途 | 权限 |
|---|---|---|
| `/srv/dsnnml/releases/release-001` | 已核验代码资料；构建输入，不在运行时覆盖算法源码 | 运维维护，不让服务写入 |
| `/srv/dsnnml/data` | `/data`，数据版本和准备后的样例请求 | API容器只读；独立准备过程可写新子目录 |
| `/srv/dsnnml/jobs` | `/var/lib/dsnnml/jobs`，Run及算法内部状态 | UID/GID `10001:10001`可写，仅算法服务使用 |

以上目录必须经运维核实，不对未知既有目录递归改权限或清空。数据方与业务后端不直接读写任务目录。任务卷只能由一个获准实例排他使用。

## 3. 核验和导入环境包

通过独立可信渠道获得两个清单的批准SHA-256。包内自带的SHA256SUMS不是信任根。
清单必须绑定完整文件集合和相对路径，拒绝额外文件、路径逃逸、符号链接、缺件和摘要不符；如果以ZIP/TAR运输，先核验运输包摘要并安全解包。
自动入口为包内`start-offline.sh`及`tools/split_delivery_verify.py`。先用独立批准的运输ZIP和SHA256SUMS摘要完成信任引导，再借环境Python校验精确文件集合、OCI内容和两包绑定；不依赖宿主Python。以下仅说明低层步骤，完整操作使用快速指南。

```bash
# 在接收目录；逐项与独立批准的值比对，不是与旁边同来源文本自证
sha256sum environment/environment-manifest.json release/release-manifest.json
# 完整清单校验通过后，再使用清单绑定的SHA256SUMS复核文件
(cd environment && sha256sum -c SHA256SUMS)
(cd release && sha256sum -c SHA256SUMS)

docker load --input environment/images.tar
docker image inspect --format '{{.Id}}' "$ENVIRONMENT_TAG"
```

`ENVIRONMENT_TAG`及预期ID来自已批准清单，导入后必须逐字比对。离线导入可能没有仓库RepoDigest，不要求伪造`repo@sha256`；本地镜像ID和仓库manifest摘要是不同身份。导入前检查同名标签，冲突拒绝而非覆盖。
这里的本地身份用于限定验收，不替代正式生产批准。无内网仓库时，正式投产仍需运维独立批准离线身份登记方案；不能用本机通过自动放行。

## 4. 离线组合算法镜像

发布包须提供只安装本项目wheel、不解析新依赖的应用Dockerfile，并将配套源码／脚本／合同放入`/opt/dsnnml`。
安装使用`--no-index --no-deps`，不得联网或构建时临时补包；完成后检查`pip check`、原生库导入、加载源码与wheel一致性。
Dockerfile不得引入需在线拉取的构建前端或其他外部构建输入。环境身份、依赖、wheel和配置绑定在构建前校验，不能只靠FROM标签。

以下变量均取自已审发布配置，必须先赋值；应用标签是新标签，不覆盖现有服务：

```bash
: "${ENVIRONMENT_IMAGE_ID:?填入已核验的本地环境镜像sha256 ID}"
: "${ENVIRONMENT_TAG:?填入清单中的本地环境标签}"
: "${APPLICATION_TAG:?填入本次独立服务镜像标签}"
test "$(docker image inspect --format '{{.Id}}' "$ENVIRONMENT_TAG")" = "$ENVIRONMENT_IMAGE_ID" || exit 1
SOURCE_MANIFEST_SHA256=$(cat release/source-manifest.sha256)
TORCH_VERSION=2.4.1+cpu # GPU环境改为2.4.1+cu121，必须与已批准环境一致
docker build --pull=false --network=none \
  --build-arg RUNTIME_IMAGE="$ENVIRONMENT_TAG" \
  --build-arg SOURCE_MANIFEST_SHA256="$SOURCE_MANIFEST_SHA256" \
  --build-arg TORCH_VERSION="$TORCH_VERSION" \
  --file release/Dockerfile.application --tag "$APPLICATION_TAG" release
docker image inspect --format '{{.Id}}' "$APPLICATION_TAG"
```

保存构建回执：环境ID／批准摘要、发布清单摘要、Git提交、wheel与源码摘要、实际应用镜像ID及检查结果。
FROM使用已核验的本地标签，不把镜像配置ID拼成仓库摘要；构建期间标签禁止改指向。必须使用已验的本地镜像存储构建器，并核对产物实际继承的环境层；单次标签检查不能替代身份校验。语法见[Dockerfile FROM](https://docs.docker.com/reference/dockerfile/#from)。
不承诺不同机器重建的应用镜像ID相同；每次产生新回执。不需再导出完整服务镜像，除非另行要求。

## 5. Compose启动算法API

正式发布包的`compose.offline.yaml`应只有普通API服务；CPU/GPU差异由明确配置控制。
要求：`pull_policy: never`、UID/GID10001、只读根文件系统、独立tmpfs、丢弃多余能力、禁提权、固定资源边界、只读`/data`、可写任务目录、`GRPC_ENABLE_FORK_SUPPORT=0`。
初验仅绑定宿主`127.0.0.1:8080`，不开放公网。2026-11-13本机最小复现确认`internal=true`不发布宿主端口（内部健康正常但发布列表为空）；用户已批准改为普通桥接网络。禁止外连由离线宿主／运维出站策略保障，Compose本身不保证禁止外连，不自动修改宿主防火墙。构建及独立运行专项仍使用`--network=none`；不能据其结果声称Compose已有出站围栏。目标Ubuntu须另验网络策略。[Docker内部网络说明](https://docs.docker.com/reference/cli/docker/network/create/#network-internal-mode-internal)。
专用配置不需要远程worker变量或自动启用搜索；API健康检查不代表gRPC推理服务已启动。

新发布包验收完成后使用：

```bash
# deploy.env放在封存release目录之外；DSNNML_IMAGE使用本次核验过的应用镜像ID
docker compose --env-file deploy.env -f release/compose.offline.yaml config
# 核对镜像、目录、端口、权限与资源；以下才实际启动普通API
docker compose --env-file deploy.env -f release/compose.offline.yaml up -d --no-build --pull never api
docker compose --env-file deploy.env -f release/compose.offline.yaml ps
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/openapi.json
curl --fail http://127.0.0.1:8080/capabilities/components
```

GPU配置必须另外绑定已审GPU环境和设备，不靠`device=cuda`请求代替容器授权。正式平台连接由运维配置受控网络及鉴权入口；不得直接暴露开发API到公网。
上述普通Compose入口不包含维护者停机监督。需要该模式时必须使用单独受管配置，遵守PID1、`restart=no`、无init代理及固定容器ID约束；见[维护者规范](MAINTAINER_SUPERVISOR.md)。

## 6. 在容器路径中准备sample_data

不要直接提交从Windows或构建机复制的绝对URI。使用已安装算法的服务镜像，在与API一致的`/data`挂载位置生成新请求；准备容器可写，API仅只读。
下面是现有准备器的用法，后续镜像必须包含其脚本与原始样例；目录须事先按10001权限准备：

```bash
: "${DSNNML_IMAGE:?填入已核验的应用镜像ID}"
# 先做仓库样例只读检查
docker run --rm --pull=never --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,size=256m,mode=1777 --workdir /opt/dsnnml \
  "$DSNNML_IMAGE" python -B -m scripts.prepare_sample_data --check

# /data/samples-001必须不存在；不训练、不启动API、不覆盖旧样例
docker run --rm --pull=never --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,size=256m,mode=1777 --workdir /opt/dsnnml \
  --mount type=bind,src=/srv/dsnnml/data,dst=/data \
  "$DSNNML_IMAGE" python -B -m scripts.prepare_sample_data --output-dir /data/samples-001

# 宿主从宿主路径读取JSON，JSON内部URI则使用API可见的/data路径
curl --fail -H 'Content-Type: application/json' \
  --data-binary @/srv/dsnnml/data/samples-001/minimal_lstm_blackbox/production_order.local.json \
  http://127.0.0.1:8080/production-orders/validate
```

统一生产预检检查顶层`valid`、`submission_ready`及告警后，才由用户明确选择提交`POST /production-orders`；图校验的`production_ready`不能替代统一预检的`submission_ready`。
准备器覆盖18份生产请求、5份仅预检请求、三条CNN来源工作流及六类操作顺序；仅预检请求不能当生产订单。
样例模型用于格式与推理联调；历史模型卡Run ID不授予目标服务的候选／恢复资格。继承与恢复必须先在目标服务真实产生来源。详见[sample_data说明](../../sample_data/README.md)。

## 7. 升级和回滚

依赖不变时只传新算法包；依赖改变时同时传匹配的新环境包。任何错配都停止，不自动升级Python或依赖。
升级前关闭新任务准入，确认旧任务终态及进程停止，保存一致的任务／配置备份和旧发布身份；不得把活动SQLite文件随意复制当完整备份。
普通Compose重建只能作为部署动作，不提供运行中任务跨容器续训资格。维护者首版固定镜像和容器，升级不能借其停止回执绕过新容器限制。
回滚也要确认代码／内部状态兼容性和任务卷排他；不自动回滚数据库、不删除新旧Run、权重或失败证据。优先用独立目录验证新版本，不能让两个实例争用同一任务卷。

## 8. 实施顺序与验收

| 编号 | 待实现或验证内容 | 完成依据 |
|---|---|---|
| SPLIT-01 | 环境／算法清单和兼容合同、严格校验入口 | 缺件、篡改、多余文件、路径逃逸、平台／CPU-GPU／依赖错配均拒绝；独立批准摘要必需 |
| SPLIT-02 | 从现有固定依赖流水线分离纯环境镜像和应用构建 | 旧联合流程保留；环境不含算法；离线安装wheel且源码身份一致，构建失败保留现场 |
| SPLIT-03 | 单API离线Compose、GPU覆盖、数据／任务目录和停机边界 | 不拉取、不启远程预览；只读／权限／网络／卷排他、宿主健康访问和容器URI预检均验收 |
| SPLIT-04 | 样例与资料装包、搬迁、更新／回滚 | 完整文件清单；样例与模型分别绑定来源；换目录重新准备；无Run库、私钥或停止凭据 |
| SPLIT-05 | 用户确认生成后，CPU先行，再GPU及目标Ubuntu | 新两包真实导入、断网构建与运行；无宿主Python路径；同环境仅传新算法包演练；独立回执，不沿用旧镜像结果 |

P1限定CPU范围已闭合，用户已确认生成新包。本轮新增`scripts.split_delivery`（environment/release/archive）与便携校验器；环境包导出只含环境镜像，应用包从已提交源码准备、离线构建wheel并校验载荷。运行回执独立登记，不沿用旧镜像的通过数。
Python3.8保留，FMU暂缓，WIN01待审；旧联合交付工具说明见[OFFLINE_DELIVERY](OFFLINE_DELIVERY.md)，历史身份与已删除归档见[历史部署记录](历史部署记录.md)。
