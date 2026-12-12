# 本地样例与 MinIO 一致性

当前范围（2026-12-03）：下列目录、107文件、18/5请求及版本清单是**2026-11-26历史快照**，不是当前源码样例总数，也不证明该实例现在在线。当前仓库为17份静态生产模板，准备器生成19份生产请求及5份预检请求，见[样例总入口](README.md)。本页不自动同步新文件、不回写旧版本；仅本机隔离MinIO与合成数据，不构成生产批准。

## 1. 已封存快照使用哪份数据

| 项目 | 当前值 |
|---|---|
| 本地完整样例包 | `.artifact-work/sample-data-current-20261126` |
| MinIO endpoint | `https://127.0.0.1:19443`（不是管理控制台地址） |
| 桶 | `dsnnml-acceptance-20261123-b` |
| 对象前缀 | `acceptance/sample-data/8a8998e2fe94ce80549023d8eb47f2e012140b6d289b8a5baae5acb4417d353c/` |
| 文件与请求 | 107文件、301370字节；18份生产模板、5份仅预检模板 |
| 版本与摘要 | [逐文件清单](MINIO_SAMPLE_BASELINE.json)，包含真实VersionId及SHA-256 |

本轮发布107文件，随后只读下载107个固定版本逐字节核对通过、0上传。旧20261125快照和历史验收对象保留；“一致”指上述本地包与专用快照，不指整个桶与仓库目录完全相同。

仓库 `sample_data/` 是输入和模板来源，部分模板含历史绝对路径；应使用准备器生成的本机包。远端保存的JSON与本地原JSON字节相同，**其中仍是本地URI，不会自动变为可提交的S3订单**。修改资料或重新准备会形成新快照，不回写旧快照。

## 2. MinIO连接配置在哪里

分成两类，不能混用：

| 配置 | 本机位置与作用 |
|---|---|
| 样例同步工具配置 | `.artifact-work/minio-test-config-20261123/profile.json`：endpoint、CA及测试配置 |
| 本机测试证书 | 同目录 `certs/public.crt`、`certs/private.key`；私钥不提供给算法调用者 |
| 维护者同步凭据 | 同目录 `secrets/root-user`、`secrets/root-password`；仅同步工具内部签发限定快照目录的临时权限，不作为算法凭据 |
| 算法服务输入配置 | 由启动参数 `--s3-config <service.json>` 显式指定，**没有自动读取全局默认配置**；还须提供 `--s3-config-sha256 <独立批准摘要>` |
| 本轮LSTM配置候选 | `.artifact-work/sample-post-examples-20261126/service.lstm.candidate.json`：仅一个LSTM数据对象、只读、新缓存目录；只通过离线解析，未批准或准备输入、未用于启动 |
| 历史已验LSTM配置 | `.artifact-work/python38-minio-http-20261125/service.json`；绑定旧对象，不能当作本轮所有样例已登记 |

算法 `service.json` 的合同是 `s3-production-service-v1`，包含 `profile`、`cache_root`、`approved_sources`。profile指定endpoint、桶、只读前缀、CA；每个approved_source绑定完整ArtifactRef和size_bytes。只读输入配置的 `write_prefixes=[]`。

算法凭据仅由受控环境注入 `DSNNML_S3_ACCESS_KEY`、`DSNNML_S3_SECRET_KEY`，临时会话另注入 `DSNNML_S3_SESSION_TOKEN`；不写在POST JSON、URI或service.json，不使用测试根账户。后端/运维提供独立服务及最小只读权限，算法维护者审核配置并准备输入。

维护者先登记固定版本，再显式准备和检查，最后启动（下列为操作模板，不是本轮已执行启动）：

```powershell
$py = '.\.venv38\Scripts\python.exe'
# 先通过安全方式注入上述凭据环境变量，不在命令记录中粘贴密钥
& $py -B -m scripts.s3_inputs prepare --config <service.json> --config-sha256 <独立批准摘要>
& $py -B -m scripts.s3_inputs check --config <service.json> --config-sha256 <独立批准摘要>
& $py -B -m scripts.serve --host 127.0.0.1 --port 8080 --jobs-dir <绝对任务目录> --s3-config <service.json> --s3-config-sha256 <独立批准摘要>
```

现场计算摘要只用于候选定位，不能代替独立批准。启动只验已准备副本，不自动下载、修复或扩大权限。Docker中的endpoint/CA/cache路径须是容器可见路径；容器内127.0.0.1指容器自身，不能照抄本机地址。

## 3. 本地与MinIO的POST JSON是否只差URI

**同一算法、同一份字节、同一训练设置时：ArtifactRef只改uri，其它数据身份保留；独立提交另换幂等键。**

| 字段 | 规则 |
|---|---|
| `data_bindings.<端口>.uri` | 本地 `file:///...` 改为真实 `s3://桶/key?versionId=...`；多个输入逐一替换 |
| `checksum`、`format`、`kind` | 数据字节未变则保持，不通过重算摘要掩盖损坏 |
| `artifact_id`、`version`、`metadata` | 同一业务数据版本保持，包含contract、列/变量顺序、单位、轨迹/基底身份；ArtifactRef.version不是S3 VersionId |
| `recipe_snapshot`、训练参数、交付选项 | 同一任务意图保持，不因S3擅自缩小数据、改epoch或fresh/runtime_policy |
| `idempotency_key` | 不同请求内容使用新键；相同S3请求重试使用同一个键，避免冲突或重复任务 |
| 来源Run/候选/恢复字段 | 必须引用当前服务真实来源，不能仅换URI迁移恢复资格 |
| endpoint/密钥/CA/cache | 服务端配置，不增加到业务POST体 |

本轮已生成18组完整对照，位于 `.artifact-work/sample-post-examples-20261126/`，入口 `index.json`。例如LSTM：
- 本地：`minimal_lstm_blackbox__production_order.local/local.json`
- S3：`minimal_lstm_blackbox__production_order.local/s3.json`

已机械比较18对请求：**只修改各数据绑定URI和idempotency_key**，其余字段完全相同；未提交或训练。这些是映射示例，不代表18种配方全部获准S3。

LSTM的URI示意（完整真实URI查版本清单或上述s3.json）：

```json
{
  "local": "file:///C:/Users/anjun/Desktop/dsnnml/.artifact-work/sample-data-current-20261126/minimal_lstm_blackbox/lstm_training_minimal.parquet",
  "s3": "s3://dsnnml-acceptance-20261123-b/acceptance/sample-data/8a8998e2fe94ce80549023d8eb47f2e012140b6d289b8a5baae5acb4417d353c/minimal_lstm_blackbox/lstm_training_minimal.parquet?versionId=7a7bf97c-5f65-482a-9964-ded92de9c394"
}
```

提交顺序：同一个完整请求体先发 `POST /production-orders/validate`，确认 `submission_ready=true`，再发 `POST /production-orders`，随后 `GET /jobs/{job_id}`。图预检通过不等于允许提交；本轮只做样例同步，没有执行这条训练链。例：

```powershell
$request = '.artifact-work/sample-post-examples-20261126/minimal_lstm_blackbox__production_order.local/s3.json'
curl.exe -X POST http://127.0.0.1:8080/production-orders/validate -H "Content-Type: application/json" --data-binary "@$request"
# 仅在准入通过且已授权执行后提交：
curl.exe -X POST http://127.0.0.1:8080/production-orders -H "Content-Type: application/json" --data-binary "@$request"
```

预置POD→LSTM→PODDecoder的CPU固定版本S3输入已限定接通，见[同网格时序S3接入验收](../design/同网格时序S3接入验收-20261126.md)；不从本页18组URI映射推导资格。CNN→LSTM还需真实成功来源，JointTemporalField等不能仅替换URI变成可提交S3组合。输入和输出分别授权；当前限定范围以[接入指南](../design/S3生产输入接入指南.md)、实时能力及完整生产预检为准。

## 4. 下次如何更新

```powershell
$py = '.\.venv38\Scripts\python.exe'
& $py -B -m scripts.prepare_sample_data --check
& $py -B -m scripts.prepare_sample_data --output-dir .artifact-work\sample-current-next
$sampleImage = docker inspect --format '{{.Image}}' dsnnml-minio-acceptance-20261123
& $py -B -m scripts.sync_sample_data_minio --source-pack .artifact-work\sample-current-next --config-root .artifact-work\minio-test-config-20261123 --expected-image $sampleImage --report .artifact-work\sample-sync-next-publish.json --publish
& $py -B -m scripts.sync_sample_data_minio --source-pack .artifact-work\sample-current-next --config-root .artifact-work\minio-test-config-20261123 --expected-image $sampleImage --report .artifact-work\sample-sync-next-check.json
```

目标与报告文件必须是新路径。默认只读；发布只补缺失对象，发现不符拒绝覆盖。两份报告通过、固定对象版本一致后才更新本页及版本清单。工具拒绝隐藏/私有文件、重定向路径和超限包；不自动启动服务、训练、清理、生产授权或打包。

## 5. 验收与历史

本轮：仓库16生产/4预检检查通过；新完整包18/5。真实MinIO回执：
- `.artifact-work/sample-minio-sync-publish-20261126.json`：107上传并固定版本核对。
- `.artifact-work/sample-minio-sync-check-20261126.json`：107核对，0上传。
- `.artifact-work/sample-post-examples-20261126/index.json`：18组字段差异及只读LSTM配置候选，未提交。
- 同步保护原5项本轮通过/1.60秒，回执`.artifact-work/sample-sync-only-20261126.xml`，覆盖固定版本复用、补缺回读、本地变化/私有文件/远端损坏拒绝。
- 额外13项组合回归未完成：前5项通过后，首个本地HTTP工作流用例长时间未返回，已中断自己的诊断会话并保留现场；原因未定，不把该批记为13项通过。记录`.artifact-work/sample-check-incomplete-20261126.json`，未改源码或放宽规则。

历史20261125发布/检查报告及旧本地包保留，旧快照摘要 `fd9f9551f0bdc7904d4520d4afea0661620b875002caffc3064a823e1c72f29d`，不删除、不覆盖。样例小规模旨在验链路，不保证业务精度；源文件、正式任务、模型、数据库和旧两份交付包均未改。
