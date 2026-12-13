# 独立 MinIO 合成验收服务

**20261213.2**：[本机 CPU/GPU 真实 MinIO 验收](../docker/交付核对-20261213-2.md)使用独立临时实例，不自动启动或操作历史实例。Python3.8.20，3.12仅留存；见[当前计划](../../design/当前推进计划-20261124.md)。下方历史记录不证明当前容器正在运行，也不证明证书/会话此刻仍有效。再次使用前核验身份与权限，不关闭证书校验。

**20261213.1 追加验收**：CPU 和 GPU 应用镜像分别以 CPU 订单完成真实读写和服务重启回放，原 838、842 个对象版本分别保持不变，各增加 4 个。GPU 应用中的直接 CUDA＋S3 请求返回 422、无任务创建。测试实例已恢复停止状态，见[交付核对](../docker/交付核对-20261213.md)。

**2026-12-13：真实 MinIO 验收完成，测试容器已恢复停止状态。** 复用下方固定版本的独立社区版容器，不是模拟存储，也不是生产镜像。旧证书已备份，原私钥、账户、持久卷和系统信任未变。新证书有效期至北京时间 **2026-12-20 01:13:21**。重用前先核对容器身份、端口、标签、卷和证书有效期，再执行 `docker start dsnnml-minio-acceptance-20261123`，核对 TLS 指纹并签发新的限权会话。不得复用本轮临时会话。验收结束用 `docker stop --timeout 15 dsnnml-minio-acceptance-20261123`，不删卷。

- Windows、Ubuntu WSL 访问 `https://127.0.0.1:19443`，TLS 1.3 证书 SHA-256 为 `494954ba0e6ccd2101807a199430b1dc82288b6d4589c06dd2ac3e2500ba5eb4`。
- 本机测试专用：算法与存储运行在两个容器。为使用回环证书，验收客户端通过 Docker 的 `--network=container:<已核实的存储容器ID>` 共享网络命名空间，内部访问 `https://127.0.0.1:9000`，不发布算法端口，不挂载存储数据卷、管理员配置或 Docker 套接字。此方式不作为后端部署拓扑。后端应提供有独立 DNS、匹配证书和最小权限的 HTTPS 端点。
- 先验收发布失败后仅交付恢复（原831版本不变，新增3个），再用新前缀完成输入到发布闭环（原834版本不变，新增1个输入与3个输出）。[镜像与证据](../docker/SPLIT_DELIVERY.md)按版本记录。算法仅持有分离的短期权限，凭据不写入配置或回执。

## 以下为原搭建与验收记录

STOR-02C最新：`scripts.verify_minio_production_inputs`已用同一受控实例、新合成前缀和新发一小时STS会话，完成真实只读S3＋维护者prepare/check＋原S3 HTTP输入＋1epoch LSTM＋ONNX＋应用重建幂等，共9项检查。算法HTTP为TestClient，不是目标环境部署；算法不持有根凭据。新回执见[02C记录](../../design/S3维护者配置与真实HTTP验收记录.json)，正式命令见[接入指南](../../design/S3生产输入接入指南.md)。原服务/对象/旧证据均保留。

本目录仅用于用户于2026-11-23批准的**社区版临时隔离验收**，不作为生产存储基线。公开说明、Dockerfile与Compose模板可能随源码资料收集；独立MinIO服务/镜像、实例数据和凭据不随算法包交付，也不由算法Compose自动启动。生产另选受维护服务及有效许可。算法服务、任务卷、模型和旧两包均不替换。

2026-11-23 首次验收地址：`https://127.0.0.1:19443`，镜像ID `sha256:8716ebaf1858c6978b1b830ac24b8a1229c696b424492f147c3b5c8bf5f57736`。真实SDK/限权10项、LSTM 1epoch及容器重启4项通过，见[独立回执](../../design/MinIO本机隔离验收记录.json)。端口为S3接口，无浏览器控制台；应使用受审CA和STS会话，不关闭证书校验。

## 固定来源

首次验收和02C通过数是2026-11-23历史记录，不证明当前服务正在运行。见[S3指南](../../design/S3生产输入接入指南.md)和[后继故障验收](../../design/真实存储准备失败验收-20261128.md)。配置失效即停止，不关闭证书校验、不切换管理员凭据。此文不要求重新初始化已存在实例。

- 官方源码标签：`RELEASE.2025-10-15T17-29-55Z`，提交 `9e49d5e7a648f00e26f2246f4dc28e6b07f8c84a`。
- 本次官方 GitHub 源码归档 SHA-256：`c0fa910bc7b546291fd0460e26cc965df8d1ef22dd039cb40a257e14f619b26f`。这是本轮下载身份，不是第三方安全批准。
- 按该源码的 toolchain 使用官方 Go1.24.8 Linux amd64 归档；官方发布元数据 SHA-256：`6842c516ca66c89d648a7f1dbe28e28c47b61b59f8f06633eb2ceb1188e9251d`。仅放专用构建目录，不安装系统 Go，不将停维软件及其历史依赖宣称为当前生产安全版本。
- `build.sh` 保留原 go.mod/go.sum，`-mod=readonly`、Go checksum database校验，限制两线程；本地输出名称明确带 `DSNNML-ISOLATED`。不使用官方示例里的浮动 `latest` 基础镜像。

实际启动镜像必须按本轮构建后 inspect 的完整ID选择；Dockerfile固定现有官方Alpine摘要。构建上下文只放 `minio` 可执行文件和原 `LICENSE`，**不能放密钥、证书私钥、任务、模型或整个工作区**。源码归档及许可留作本机证据，不重新打包给外部。

## 本机启动

以下命令是维护者入口，不能由前端或生产请求触发。先检查19443端口和同名容器/卷是否已存在，存在时核对来源，不覆盖别人的实例。

以下`/approved/venv38/bin/python`是Linux解释器占位路径，须换为实际受审Python3.8.20；Windows用`& .\.venv38\Scripts\python.exe`并保留参数。不是要求安装新环境或运行留存3.12。

1. 仅在另获批准的新隔离实例准备中，使用Python3.8.20和全新的Git忽略目录生成合成配置（随机凭据及7天临时自签CA，不输出凭据值）。不能覆盖或重新初始化既有实例；`NEW`须替换为全新批次，后续路径同步绑定这个目录。恢复既有测试服务使用原受审配置，不重复此步：

   ```text
   /approved/venv38/bin/python -B -m scripts.prepare_minio_test --output .artifact-work/minio-test-config-NEW
   ```

2. 使用已校验源码、工具链和全新构建输出目录执行 `build.sh`。在Windows上建议WSL的Linux临时文件系统构建，避免大量跨盘小文件I/O。已有下载和失败证据不要自动删除。
3. 将编译出的 `minio` 和原 `LICENSE` 复制到独立镜像上下文，用本目录Dockerfile构建测试镜像；inspect后设置 `DSNNML_MINIO_TEST_IMAGE` 为完整本地镜像ID，`DSNNML_MINIO_TEST_CONFIG` 为第1步的绝对路径。
4. 启动前检查Compose配置，再执行：

   ```text
   docker compose -f deployment/minio-test/compose.yaml config --quiet
   docker compose -f deployment/minio-test/compose.yaml up -d --no-build --pull never
   ```

只有 `https://127.0.0.1:19443` 对宿主开放；不发布管理控制台。容器非root、根文件系统只读、无额外capability、无Docker socket，CPU1核、内存768MiB；独立卷名 `dsnnml-minio-acceptance-data-20261123`。普通Docker桥接的回环端口**不等于禁止出站**；本机测试不自动修改宿主防火墙，生产内网出站控制由运维负责。

证书/密钥以只读文件挂载；Linux原生宿主需要另行核对文件UID/读权限，本次Windows Docker Desktop配置不直接授予目标Ubuntu资格。不要把凭据复制进命令行、模型卡或Git。

## 验收与保留

首次运行（要求测试桶不存在；只创建自己固定名称的测试桶）：

```text
/approved/venv38/bin/python -B -m scripts.verify_minio_sandbox --config <已受审绝对配置目录> --output <新的SDK证据目录>
```

该入口启用版本化，只用合成字节；根账户仅引导测试基础设施，算法传输使用限前缀/动作的STS临时会话，验证拒绝越权、删除和错误签名。STS约1小时有效，过期须由维护者重新授权，不能降级为管理员访问。

本轮首次脚本客户端关闭错误的桶/报告已保留；修复后通过的是新桶 `dsnnml-acceptance-20261123-b`，通过 `--bucket` 显式选择，不覆盖前桶。新 `algorithm-profile.json` 位于对应SDK证据目录；会话文件在配置目录的 `secrets/<bucket>-writer.json` / `secrets/<bucket>-reader.json`，不得显示内容或复制入源码。后续再次测试使用新桶与证据目录，不把“测试通过”当自动删除旧对象的授权。

容器重启验收入口 `scripts.verify_minio_restart` 会先核对镜像ID、用途标签及专用卷，然后仅重启这一测试容器并按固定版本回读；**不是算法任务的可信停止证明**。实际已执行结果见上方回执。

之后使用测试写入会话运行[最小LSTM入口](../../design/S3适配器与算法接入验收.md)。它先物化再走现有本地HTTP订单，不代表正式API已经接受S3引用。检查点/祖先/累计预算/停止证明仍保留原校验。

上述旧入口保留其原验收含义；新直接S3请求的复验入口为：

```text
/approved/venv38/bin/python -B -m scripts.verify_minio_production_inputs --config-root <已有本机测试配置目录> --output <全新证据目录> --prefix acceptance/http-<全新批次> --expected-image <已核对完整镜像ID> --run-minimal-cpu
```

仅接受本页固定回环实例/卷及既有合成桶`dsnnml-acceptance-20261123-b`，前缀必须全新。会创建受限一小时会话、上传一个合成Parquet并训练1epoch；根账户只用于测试桶核对及签发会话，在算法启动前关闭，算法使用只读会话。拒绝已有前缀和证据目录，不删除远端对象；会话密钥只在进程内存及子进程环境传递，不写入报告或配置。报告保留到期时间，过期不能复用为长期生产凭据。

测试结束只停止这个测试容器即可，保留独立卷、源数据、产物、来源和报告。**不要运行 `down -v`、删除对象版本或清理实际算法任务**。恢复本测试实例不等于算法Run失败恢复。实际结果以[本批记录](../../design/S3适配器与算法接入验收.md)为准，命令示例本身不是通过证据。
