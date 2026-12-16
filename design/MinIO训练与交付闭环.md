# 后端 MinIO 与 CPU / GPU 订单闭环（0.1.18）

先读[三方交付与联调清单](交付与联调清单-20261214-1.md)的包外勘误，按 B1 → O3 → B2 接入。适用于受控离线网络。一个算法容器，MinIO 由后端独立维护。算法不会替用户授权、创建桶、管理资产或把训练检查点上传到对象存储。以下路径从两包解压目录起算。旧版 0.1.16 的 CPU 限制不因更换配置而解除。

## 1. 运维准备

**先备存储，再启动 S3 模式。** 后端与运维核对下列权限；前缀以实际配置为准。不要把 writer 的当前对象读取误删，也不要用管理员账号代替。

| 身份 | 示例范围 | 所需对象操作 | 用途 |
|---|---|---|---|
| reader | `datasets/*` | `s3:GetObjectVersion` | 只读指定输入版本。 |
| writer | `models/*` | `s3:PutObject`、`s3:GetObject`、`s3:GetObjectVersion` | 条件写入；响应丢失或写入冲突时先用不带版本的 `HeadObject` 确认当前版本，再按版本回读校验。 |

1. 按 release/README.md 验证环境和 release，选择 CPU 或 GPU 应用镜像。准备外置 deploy.env、数据目录和任务卷。不要同时在同一任务卷启动两个实例。
2. 后端开启桶版本控制，提供容器可达的 HTTPS 地址。示例使用桶 dsnnml；datasets/ 只授算法读取固定版本，models/ 另用独立身份授予条件写入、读取和版本回读。上传数据、下载交付物使用后端自己的权限。不要使用管理员密钥。容器内的 localhost 不是宿主机或另一个容器。代理连接错误时，分别核对 SDK 和算法容器的 NO_PROXY/no_proxy、DNS 和证书 SAN，见交付目录 04 §2。
3. 在宿主创建独立目录 /srv/dsnnml/storage-config、/srv/dsnnml/cache 和 /srv/dsnnml/private。配置与凭据只读，任务卷与缓存可写，供容器 UID/GID 10001 访问。缓存不可与任务卷、本地数据或其他实例共用。下列只复制无密钥模板，目标文件须不存在。

```bash
cp -n release/source/contracts/examples/s3-production-service-v2.json /srv/dsnnml/storage-config/input.json
cp -n release/source/contracts/examples/s3-publication-service-v9.json /srv/dsnnml/storage-config/output.json
```

编辑这两个文件：改 endpoint_url、bucket、region 及前缀。ca_bundle 为 null 时使用系统信任；私有 CA 复制公开证书至 storage-config/ca.crt，两份配置均填写容器路径 /etc/dsnnml/storage/ca.crt，不关闭证书校验。保持 cache_root=/var/lib/dsnnml/cache。输入 v2 的 approved_sources 固定为空数组，表示按服务端读前缀受控接收新版本；不是全桶任意读。输出 v9 的 components 仅保留需要的预置路径，输出读写前缀一致且不与输入重叠。

在受保护的 /srv/dsnnml/private/backend.json 填入以下结构。api_token 使用随机生成的 32 字节小写十六进制值（64 个字符），仅后端持有。临时会话分别在 reader、writer 内增加 session_token，读取身份与 API 令牌固定到启动时，变更前须计划停机；v9 写入身份支持在不重启容器的情况下轮换，见第 4 节。禁止把此文件放入源码、镜像、数据目录或 Git。不要把凭据写入订单、浏览器或日志。

```json
{
  "api_token": "替换为独立的64位随机十六进制值",
  "reader": {"access_key": "输入账号", "secret_key": "只读密钥"},
  "writer": {"access_key": "不同的输出账号", "secret_key": "发布密钥"}
}
```

用 `sha256sum /srv/dsnnml/storage-config/{input,output}.json` 核对配置并由维护者独立确认摘要。向外部 deploy.env 追加以下内容，替换两个摘要（不带 sha256: 前缀）：

```ini
DSNNML_S3_CONFIG_DIR=/srv/dsnnml/storage-config
DSNNML_S3_CACHE_DIR=/srv/dsnnml/cache
DSNNML_S3_SECRET_FILE=/srv/dsnnml/private/backend.json
DSNNML_S3_INPUT_SHA256=替换为输入配置摘要
DSNNML_S3_OUTPUT_SHA256=替换为输出配置摘要
```

### 启动前：检查缓存卷硬链接

在首次启动前，确认专用缓存目录已创建、未被其他实例使用。以下命令在解压工作目录运行，使用已核验的应用镜像 ID 和实际缓存路径，以服务身份 10001:10001 在卷内新建临时目录，退出时仅清理自己的探针。若失败，先检查挂载、权限、硬链接支持及余量，修正后复测；不要清空已有缓存或放宽校验。

```bash
docker run --rm --pull=never --network=none --read-only --user 10001:10001 \
  --cap-drop=ALL --security-opt=no-new-privileges:true \
  --mount type=bind,src=/srv/dsnnml/cache,dst=/var/lib/dsnnml/cache \
  "${DSNNML_IMAGE:?请先设置已核验的应用镜像ID}" python -B -c '
import os, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(dir="/var/lib/dsnnml/cache") as d:
    src, dst = Path(d)/"probe", Path(d)/"linked"
    src.write_bytes(b"ok")
    os.link(src, dst)
    if not os.path.samefile(src, dst):
        raise SystemExit("link check failed")
print("cache link OK")'
```

只有退出码为 0 且打印 `cache link OK` 才继续。这不验证 MinIO 读写权限。

## 2. 启动与检查

在 Bash 中执行。默认 CPU；GPU 须先选择 GPU 应用镜像，再取消第二行注释。若已有旧容器，先停止接单，核对无待恢复任务并备份；不要就地替换在跑服务。 需支持 `--wait` 和 `--wait-timeout` 的 Compose，若等待健康失败，先查 `"${dc[@]}" ps` 和 `"${dc[@]}" logs --tail 80 api`，不要继续提交或直接删除数据。

```bash
dc=(docker compose -p dsnnml --env-file deploy.env -f release/compose.offline.yaml -f release/compose.offline.s3.yaml)
# dc+=(-f release/compose.offline.gpu.yaml)
"${dc[@]}" config --quiet
"${dc[@]}" up -d --wait --wait-timeout 120 --no-build --pull never api
"${dc[@]}" ps
"${dc[@]}" port api 8080
DSNNML_PORT=$(awk -F= '$1=="DSNNML_PORT"{print $2}' deploy.env)
[[ $DSNNML_PORT =~ ^[0-9]{1,5}$ ]] || { echo '检查 deploy.env 的唯一端口值'; exit 1; }
base="http://127.0.0.1:$DSNNML_PORT"
curl -fsS "$base/health"
```

宿主端口用 DSNNML_PORT 设定（示例 8080），容器内仍为 8080。宿主仅发布至 127.0.0.1。跨机器由运维提供受控 TLS 代理、访问控制和必要的出站规则，不直接开放明文服务。除 GET /health 外，调用须有 Authorization: Bearer 加空格和 api_token。健康检查只表示服务已启动，不验证对象权限。不要将令牌交给前端。

S3 模式固定 thread、一个训练工作线程，保留同宿主恢复约束；无 process 硬超时。纯本地模式不加 S3 叠加文件，默认 process、DSNNML_WORKERS=1、DSNNML_TIMEOUT_SECONDS=21600。两种模式均可按资源设置 DSNNML_CPUS 和 DSNNML_MEMORY。样例输入和输出单对象上限 1 GiB，缓存 8 GiB，单次发布 2 GiB，1 MiB 分块校验；不是性能承诺。单对象配置上限 5 GiB，发布总量上限 16 GiB，非分段上传。按磁盘、网络、超时和具体模型内存调整，不自动清旧缓存。

## 3. 后端按顺序执行

1. GET /capabilities/devices 读取 s3_routes；input_mode 应为 dynamic_versioned，preset_publication 是配置可发布的预置组件，cuda_s3 表示当前可见 CUDA 与动态输入及发布范围有交集。只提示能力，不代替预检。前端只通过业务后端访问。
2. 后端上传下表文件，保留返回的非空、非 null VersionId、完整文件 SHA-256 和字节数。示例相对 release/source/sample_data/。每份订单都是完整 JSON，不需把前端结构图转成 Python。

| 订单模板 | 要上传的文件 | 数据合同 |
|---|---|---|
| minio/LSTMBlackbox.json | minimal_lstm_blackbox/lstm_training_minimal.parquet | timeseries-supervised-v1 |
| minio/FieldSurrogate.json | minimal_field_surrogate/field_surrogate_training_minimal.npz | temporal-field-surrogate-v1 |
| minio/FieldChain.json | minimal_field_chain/field_training_minimal.npz | annulus-field-pairs-v1 |

3. 复制模板到工作目录的 order.json。替换所有 data_bindings 中的 uri 为 `s3://dsnnml/datasets/文件名?versionId=实际版本`，key 和版本各按 URI 规则编码一次。保留模板原字节时 checksum、metadata.size_bytes 已填写；换数据须同步更新 artifact_id、业务 version、checksum（sha256: 加 64 位小写摘要）、合同和大小。场组合两个端口引用必须完全一致。每个新业务意图分配新 idempotency_key；网络重发用同键和相同请求。订单必须 fresh、onnx；device 明确选 cpu 或服务实例可见的单张 CUDA 卡（默认 GPU Compose 通常为 cuda:0，以 devices[].id 和 available 为准，不直接套用宿主编号），publication_required=true。不要把数据库的业务版本当成 VersionId。
4. 先预检，只有 valid=true、submission_ready=true 且 checks 中 delivery.details.publication_available=true 才提交。预检对未缓存对象临时下载、验证后清除，不创建订单；首次提交另行校验并持久化。大文件须为两个阶段分别预留超时。使用本机受保护的 curl 头文件（单行 `Authorization: Bearer 实际令牌`，只给调用者读权限）：

```bash
base=${DSNNML_API_BASE:-${base:?同机先执行第 2 节，跨机请设置已核验的 HTTPS 入口 DSNNML_API_BASE}}
auth=${DSNNML_AUTH_FILE:-/srv/dsnnml/private/curl-header}
# 保留错误正文，状态码打印在下一行；非预期状态立即停止。
curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" "$base/capabilities/devices"
curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" -H 'Content-Type: application/json' --data-binary @order.json "$base/production-orders/validate"
```

**停在这里。** HTTP 200 不代表通过。核对第 4 条并保存完整请求与报告，用户确认后才能在同一 Bash 中单独执行下一段，预期 202。

```bash
if read -r -p '已核对预检和请求，输入 CONFIRM 执行：' answer </dev/tty && [[ $answer == CONFIRM ]]; then
  curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" -H 'Content-Type: application/json' --data-binary @order.json "$base/production-orders"
fi
```

只在收到 202 后填写返回的 job_id，再单独查询：

```bash
job=替换为响应中的job_id
curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" "$base/jobs/$job"
```

5. HTTP 202 只是受理。按 2–5 秒轮询，终态停止。status=succeeded 且 publication.status=succeeded 后，后端用自己的读取权限按 publication.objects 中每份 uri 的固定版本下载，核对 size_bytes 和 checksum；至少有 model、model_card、manifest，场类另含 inference_metadata。publication=null 不算回存成功。acceptance_status 独立判断，not_requested 不是业务精度通过。
6. 建模端或后端按 ONNX 的真实输入名、形状和推理说明初始化。LSTM 状态按 [层,batch,宽度] 回传，x_t、y_t 的 batch 轴为 0；FieldSurrogate 单步固定 batch=1；显式场组合按 cond 输入。不能将 R²、存储回执或文件存在当作推理成功。示例为微型合成数据，不证明业务精度。

## 4. 故障与维护

**J5 仅补发布演练（仅限独立测试实例、隔离测试桶及合成 LSTM 订单）**

1. 先完成一次 B4–B7 正常回存。确认没有其他运行或排队任务，保存测试 writer 原策略。无独立身份或无法恢复策略时停止，登记未测；禁止修改共享账号。
2. 按示例输出前缀，仅为该测试 writer 保留 `models/publications/*/objects/model.onnx` 的 B1 三项对象权限，不允许写 `model_card.json` 和清单；排除其他继承写权限。使用原配置与同一实例，按 §3 用新幂等键预检并提交一份新测试单。
3. 等待原 Run 终态，必须同时看到 `status=failed`、`publication.status=failed`，且 `publication.objects` 仅含 `model`。记录原 job_id、模型 URI、VersionId、大小和摘要。若条件不符，恢复原策略、停止演练并排查；不得把其他失败当作本例通过。
4. 无论演练是否成功，均恢复并复核原策略。满足第 3 步才按下方流程验证重试资格并仅补发布，不重启、不重提生产单。验收时核对原模型版本及摘要未变、缺失对象补齐、新 Run 未重新训练，并重新完成 B7。

**写权限失效时不要先重启容器。** 停止新接单，等待当前上传结束。运维可恢复原权限，或仅更新已挂载 backend.json 的 writer 字段（保持原文件挂载可见、读身份和令牌不变）。每次发布、仅发布重试准入和执行会重新读写入凭据，目标始终由原配置摘要约束；错误文件不会退回旧权限。客户端不可在请求中提供新凭据。普通 Compose 重启可能改变 PID/挂载命名空间；无法证明原进程已停止时，重试应返回 409，保留原任务和部分对象，联系维护者。终态幂等查询与失败续接不是同一种操作。

- 401 先检查服务令牌。S3_INPUT_NOT_READY 检查对象版本、摘要、大小、合同、读权限、CA 与缓存余量；S3_PUBLICATION_NOT_AVAILABLE 检查输出配置、模型图、设备和初始化方式。两者均不应通过切换到本地或 CPU 绕过。
- 若发布失败，保留任务卷、缓存、输出配置、部分版本和来源。恢复权限后，先 POST /jobs/{job_id}/retry/validate（必须发送 JSON 请求体，使用与 retry 相同的幂等键；不要发送空请求），发布专用预检提示 S3_PUBLICATION_RETRY_RECHECK_REQUIRED 时须由真实 retry 校验。示例：
```bash
curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" -H 'Content-Type: application/json' -d '{"idempotency_key":"retry-001"}' "$base/jobs/$job/retry/validate"
```

仅在核对预检结果符合三方清单 J5 后，由授权人员单独执行（示例键仅限一次重试意图，须与预检一致）：

```bash
if read -r -p '已核对预检和请求，输入 CONFIRM 执行：' answer </dev/tty && [[ $answer == CONFIRM ]]; then
  curl -sS -w '\nHTTP %{http_code}\n' -H "@$auth" -H 'Content-Type: application/json' -d '{"idempotency_key":"retry-001"}' "$base/jobs/$job/retry"
fi
```
- 查询返回的新 job_id；仅发布恢复须见 publication_only=true、source_run_id 指向原始产物，已登记对象版本不变。若不具备可恢复发布意图或缺少停止证据，不得自动 fresh。训练中断另按该执行器检查点和同宿主停止证明判定。
- 计划维护先停止新提交、等待终态，再用 `"${dc[@]}" stop api`，一致备份后用 `"${dc[@]}" start api`。按交付目录 04 §3 等待 healthy 并核对 /health；不能把 start 返回视为服务已就绪。不要删除任务卷、缓存或私自补证。验收的是已完成任务重启后幂等重放，以及已失败发布的专用重试，不代表任意容器重建、宿主迁移或运行中断后均能续训。
