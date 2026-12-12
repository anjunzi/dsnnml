# STOR-04：发布准备失败恢复合同与实施顺序

2026-12-03现行边界：Python3.8.20用于全部开发、检查与测试，3.12仅留存。以[当前执行队列](当前推进计划-20261124.md)和部署实例的能力/维护者配置为准；下文日期化候选、研究与通过数保留历史身份，不自动继承为当前全仓或生产资格。不自动安装、部署、打包、清理或提交；Linux TPE暂停、WIN01待审、FMU暂缓。

## 当前适用范围与历史分界

准备记录、固定草稿、持久失败结算、停止事实及祖先/原预算重验仍是共用要求；后续固定/显式场、同网格和预置CNN→LSTM已按独立v2/v3/v4输出合同接通限定准备与仅交付恢复，见[输出方案](对象存储接入方案与开发计划.md)及[真实窗口](真实存储准备失败验收-20261128.md)。以下“仅单LSTM”“组合未验”等属于2026-11-27候选，不覆盖后续批准，也不让自定义/GPU/任意故障自动取得资格。

## 历史状态（2026-11-27）

**自定义单LSTM已复用本恢复合同。** 当前增加CPU/fresh/ONNX受控component_definition，原订单/本地快照保留完整定义，模型卡不在发布或恢复时改写；发布失败与意图前准备失败均通过最小CPU/HTTP。正常自定义父模型的候选、合法PINN组合仍只本地交付。最终证据`.artifact-work/stor04-custom-lstm-complete-20261127.json`与[输出方案](对象存储接入方案与开发计划.md)说明范围；此自定义片是模拟存储资格，下方真实MinIO仍仅预置模型，不混用证据。

**真实存储补验已通过。** `R38-STOR04-real-preparation-20261127.1`复用下述全部生产实现，新增显式验收模式。现有隔离MinIO全新前缀的一轮CPU任务在真实SQLite意图及返回凭据提交处失败，准备拥有者仍活动时HTTP409；进程真实退出78后，原模型临时不可用仍409，恢复原测试文件后在原输入不可访问时新Run仅发布成功。原负向停止结算保持false，只有准备日志按真实退出更新；原模型/卡/检查点、结果、原意图预算/祖先保持，3个固定版本回读通过。原294条远端版本身份清单未变。证据`.artifact-work/stor04-realprep-minio-20261127/acceptance.json`，最终绑定见`.artifact-work/stor04-realprep-acceptance-20261127.json`。此处是新真实MinIO准备失败资格，不改写下方先前模拟候选的历史范围。

本批不是物理网络故障或真实MinIO服务崩溃：故障注入限新合成数据库，退出的是自有准备进程。只证明本机预置独立LSTM/CPU/fresh/ONNX；组合/GPU、跨宿主及生产仍未验。没有生产代码/依赖变化，也没有重新打包。

Python3.8.20受控基线。准备记录、持久交接、准备失败/取消独立收尾及**独立新Run仅发布恢复已接入既有retry接口**。仅接受有当时固定草稿、独立失败结算、未消费门禁、当前停止事实、原模型/卡/结果及完整祖先的来源；无正式意图本身既不自动允许也不自动拒绝。缺失当时证据仍拒绝、不补造。此准备恢复片使用合成S3传输与最小CPU/HTTP验收；前片真实MinIO证据不冒充本片新运行。

历史服务接线与交接检查见`.artifact-work/stor04-handoff-acceptance-20261127.json`，候选`R38-STOR04-preparation-handoff-20261127.1`；更早`preparation-evidence-20261127.1`的142同组/另4项Linux检查也保留原身份，不算最新片新执行。单独的发布成功回归不是准备恢复成功验收，当前进度以下方准入片为准。

前一收尾片`R38-STOR04-preparation-closure-20261127.1`见`.artifact-work/stor04-prepclose-acceptance-20261127.json`，当时准备retry仍409。准入片`R38-STOR04-preparation-retry-20261127.1`见`.artifact-work/stor04-prepretry-acceptance-20261127.json`：实际CPU一轮训练后意图提交失败，原训练数据移为不可访问，新Run只补发布成功，原模型/卡/检查点摘要和结果不变。两次真实准备子进程退出的前后意图窗口及三代连续发布失败亦有专项；真实物理断网和生产环境未由此证明。

收尾候选`R38-STOR04-preparation-complete-20261127.1`补齐只读预检说明、准备根后继Run的HTTP取消与停止负向证据，本阶段限定完成。新跑Windows2项、Linux同2项及HTTP5项通过；前片203/216项保留原身份，未重复训练。完整需求映射、变更文件和证据范围见`.artifact-work/stor04-prepcomplete-acceptance-20261127.json`。仅两处生产预检分支调整，训练/恢复核心与依赖未变；不是整个项目或真实MinIO准备恢复已全部验收。

源码：`s3_publication_repository.py`防止旧快照丢失输出义务/结果或改绑Run；`order_repository.py`阻止未完成发布准备走普通训练retry；`s3_publication_preparation.py`提供拥有者登记、返回和同宿主进程停止事实。内部[Schema](../contracts/s3-publication-preparation.schema.json)不是外部HTTP请求，不得由前后端构造或上传。尚无新业务API、数据库迁移或训练行为变更。

## 必须保持的边界

- 只复用已经接受且当时固定了字节身份的原模型、模型卡和评估结果。文件现在存在、扩展名正确或失败状态本身都不能补足历史证据。
- 准备调用记录只证明同步准备调用的拥有者和返回/退出。它不是训练子进程树证明，不伪装成发布进程凭据，不单独授权retry。
- 原Run、订单、输出配置、数据库位置、原产物摘要、summary/acceptance、完整祖先及费用必须保持；不重新训练、重导出、重新计算指标或改卡。
- 输出仍默认关闭，仅单LSTM（预置或规范化受控自定义结构）/CPU/fresh/ONNX；预置真实MinIO与自定义模拟存储资格分开。输入只读、检查点不上传；当前交付包不随开发自动重打包。

## 故障窗口与预期处理

| 窗口 | 可依赖事实 | 本片现状／后续动作 |
|---|---|---|
| 原产物未固定，或准备记录未成功持久提交 | 只有输出义务/文件或内存计算 | 继续拒绝；不在恢复时重新采集摘要来冒充当时固定版本 |
| 准备草稿和原结果已固定，但正式意图尚未登记 | 原Run中拥有者准备记录及固定草稿 | 独立失败结算后，当前停止/原文件/原结果重验通过才可新Run仅发布；原Run不补意图 |
| 正式意图已登记，但发布者未启动 | 准备记录、意图及持久派发门禁 | ready及准备失败结算可供严格新Run准入；不能只凭日志不存在放行 |
| 发布者已启动后失败 | 原发布日志、部分回执和现有失败结算 | 继续用现有发布恢复；准备日志不能代替或绕过发布停止证明 |
| 来源字节/订单/配置变更、证据缺失、观察未知、旧执行仍活跃 | 原证据与现场检查不一致 | 拒绝、不登记新Run；保留来源和失败现场 |

## 本片内部记录

维护者服务内部调用仓储`publication_preparation(expected, intent, config)`，仅接受未取消的running原Run、独立输出要求、完整原结果和已固定且可再次重验的意图草稿。文件检查在写事务外；开始事务内对权威Run/订单做精确比较，再登记实际进程/线程和一次性身份。记录不上传、不启动训练、不改变Run终态。

拥有者返回时只能更新自己的记录；其它线程或普通状态写入不能代为关闭。`confirm_publication_preparation_stopped(job_id)`复用现有本机进程身份模块，返回或现场观察退出后形成有限事实，并明确`recovery_authorized=false`。未知观察/缺失日志不能获得事实；Windows/Linux实际合成子进程退出用例不等于服务全后代链验收。

普通状态快照可以补写合法失败/取消，但不得移除输出要求、草稿、结果，或重置pending/报告succeeded/换订单、设备、来源链。新日志仅由其拥有者事务创建，历史失败来源不允许补登记。

## 准备失败收尾（已接服务）

沿用仓储`settle_publication`，对未消费的preparing/ready来源写入独立`s3_publication_preparation_settlement`，见[中文内部Schema](../contracts/s3-preparation-settlement.schema.json)。固定原准备/交接/原结果/可选意图的摘要；不补正式意图、不伪造发布日志，不调用存储或模型。活动/观察未知只记`stop_confirmed=false`；`source_verified`及`recovery_authorized`始终false。之后真实返回/退出保留原始负向结算，不把它升级成恢复许可证。已started来源仍走原发布结算，不能回退到准备路径。

服务异常、取消和重启协调均使用该收尾入口，保留模型/卡且不隔离。`GET /jobs/{id}`现有`publication.status`可显示failed/canceled；内部日志仍不暴露。失败前连原草稿都未持久化的任务不会补造准备记录。

外部团队展示示例（`GET /jobs/{id}`响应摘录，不是提交参数）：

```json
{
  "job_id": "example-preparation-run",
  "status": "failed",
  "publication": {
    "contract": "s3-service-publication-v1",
    "qualification": "storage_receipt_only",
    "status": "failed",
    "source_run_id": "example-preparation-run",
    "publication_only": false,
    "objects": {}
  }
}
```

此时模型可能已在本地完成，但尚无远端回执；前端不能显示“模型发布成功”。维护者配置原独立输出权限后，业务后端沿用下例显式重试；服务核对来源后返回202及新job_id。证据/权限/来源不满足时409且不新增Run，不能自动替换为fresh/retrain。业务侧不上传内部结算或进程凭据。

```http
POST /jobs/example-preparation-run/retry
Content-Type: application/json

{"idempotency_key":"prepare-publication-retry-1","reason":"publication"}
```

后端保存响应的新`job_id`并轮询`GET /jobs/{job_id}`。成功响应的`publication.publication_only=true`、`source_run_id`仍指原准备Run；原Run仍failed，新Run不要求复制ONNX到自身目录。相同来源及幂等键返回同一Run，不从旧祖先分叉并行发布。原模型及原卡、输出配置上限/清单预算不变，多代完整祖先逐次重验；不是重新获得训练或交付额度。

此限定路径保留的是已有固定交付大小上限、32KiB清单预留、原订单/结果和逐代attempt；不重置原意图。它不执行训练，也没有新增“跨重试网络流量计费/限额”能力，不能将文件大小预算当作累计上传流量承诺。

## 后续实施与验收出口

1. 已接：评估完成及文件固定后，服务同步登记准备上下文；文件固定前失败仍拒绝恢复。
2. 已接：准备与preparing门禁同事务、意图与ready同事务、发布日志与started同事务。新Run内部要求标记为`s3-service-prepared-publication-v1`，外部响应合同不变；删除准备/门禁不能降级为旧发布路径。已覆盖事务回滚、幂等重放、异常类型拒绝及意图已提交后真实进程退出。历史Run不补门禁。
3. 已接：独立新Run校验原草稿并登记仅发布状态，保留失败原Run及来源全文摘要，不回写原意图或虚构发布启动。已有固定版本GET复核、未确认成功按原键条件核对；没有证据的历史来源仍拒绝。
4. 已验：仓储多代失败、并发单一尾端、幂等、排队后来源/祖先/取消变化、权限拒绝及最终原卡重验；CPU/HTTP准备恢复和真实准备进程退出。已补HTTP活动/排队取消：保留根来源和部分远端回执，排队取消不伪造执行记录，取消Run不能retry；只读预检区分准备与发布拥有者，不授权执行或写入停止事实。
5. 已补：旧准备调用仍活动时拒绝；实际延后退出后重新观察可恢复，但原`stop_confirmed=false`结算保持不变。返回凭据提交失败不推断停止，继续拒绝；不凭函数曾返回补造凭据。完成审计绑定源码、合同与原始回执。真实MinIO准备恢复、物理断网、生产、跨宿主及组合/GPU资格另验，不自动部署或打包。

## 只读预检与取消的接入示例

```http
POST /jobs/example-preparation-run/retry/validate
Content-Type: application/json

{}
```

准备来源响应摘录如下。`eligible=false`表示只读预检没有授予执行资格，不表示该来源永远不可恢复；真实停止观察可能持久化事实，必须由显式retry执行，前端不可自行填成true。

```json
{
  "eligible": false,
  "checkpoint_eligibility": "not_evaluated",
  "pending_checks": ["publication_source", "preparation_evidence", "preparer_stop", "fixed_version_readback", "execution_recheck"]
}
```

已登记的普通发布失败仍返回`publisher_stop`，不误写成准备停止。业务后端显式重试后保存新`job_id`，可对新Run执行以下取消，再轮询至终态：

```http
POST /jobs/example-publication-retry-run/cancel
Content-Type: application/json

{"reason":"用户取消本次发布恢复"}
```

取消不是删除：原模型、原卡、祖先和已提交对象保留；活动上传的返回与收尾完成前不能声称已停止。排队取消没有执行记录，不伪造停止成功。终态canceled的Run重试返回409，不自动另建训练订单。

外部团队本片无需新增字段或页面操作。仍查询Run、展示失败原因、显式retry；拒绝时不能自动调用fresh/retrain。准备记录与停止证明属于算法内部持久状态，不写入业务请求。
