# 最小样例操作流程

D94为真实存储验收共用四类CNN来源＋保存LSTM样例；明确指定`--cnn-saved-lstm`选择独立v6，无该标志仍沿原预置LSTM范围。样例在每次新验收目录生成，不改本目录数据；四类实际CPU/HTTP通过，但真实S3四窗口未执行。完整参数和v4/v5/v6对应关系见[验收说明](../design/对象存储接入方案与开发计划.md)，不得将候选或示例视为已开放输出资格。

D93用新独立源码候选验收四类CNN→保存LSTM的实际模型发布；合成来源、数据和新Run均生成在独立验收目录，不改本目录样例。外部存储为内存SDK，真实S3尚待；主源码v5/v6仍关闭。恢复必须保持原说明、回执、祖先和预算，不可重新生成定义或把旧模型补注记后当成合格来源。范围及结果见[当前存储方案](../design/对象存储接入方案与开发计划.md)。

D92新增[独立v6输出配置示例](../contracts/examples/s3-publication-cnn-saved-lstm-service.json)，仅供维护者理解预置/自定义CNN→保存LSTM的`cnn_saved_lstm`范围，不能与旧v4/v5混用。域名为占位值且不含凭据；只完成合同及合成文件事务验收，真实模型/HTTP和真实S3发布尚待补齐，主服务准入仍关闭。不是可直接执行的部署配置，不改本目录原数据、模型或旧两包。

2026-12-04当前边界：使用已核对Python3.8.20，3.12仅留存；顺序见[唯一执行队列](../design/当前推进计划-20261124.md)。下面日期段是原候选历史，不覆盖现行输入/输出资格。正式提交前核对完整订单`valid=true`且`submission_ready=true`；任何拒绝都不能由客户端自动fresh绕过。D-83两类epoch执行器已改为严格拒绝：同网格候选缺来源清单、普通本地异常检测无效来源均不能静默重训；D83～D85已补有效恢复、坏来源HTTP拒绝及本地/全局替代拒绝、准备失败边界，不能据此宣称全恢复范围验收完成。Linux TPE暂停、WIN01待审、FMU暂缓，不自动运行本文训练命令。

CNN时序样例的成功Run可调用`POST /jobs/{job_id}/cnn-temporal-semantics/validate`（无请求体）。D86允许原生产8线程与只读观察1线程分离，但保留原生产身份并核验完整载荷；不重新提取特征、不训练。`semantics_verified`不代表可跨线程恢复或可删除；`invalid`应排查来源/文件/运行条件，`incomplete`只表示未完成，不能自动fresh。详见[语义接口合同](../design/CNN-LSTM制品保留与安全清理规范.md)。

D87自定义CNN时序样例的新CPU/fresh/ONNX任务可生成[原始v2说明](../contracts/examples/cnn-temporal-inference-metadata-v2.json)，[Schema](../contracts/cnn-temporal-inference-metadata-v2.schema.json)保留Conv1d/2d/3d完整定义、输入尺度和空间排列，三维度已补batch1/2/4数值对照。该JSON是合成Run的格式示例，不是订单或发布凭据；不能据它上传模型、恢复训练或迁移旧任务。当前远端仍不接受自定义CNN来源；旧v4零上传，待新许可及真实S3验收后再按明确范围开放。原样例数据/模型未改写，不重新打包。

D88新增[独立v5输出配置样例](../contracts/examples/s3-publication-cnn-variant-service.json)，仅供维护者理解合同，域名是占位值；不含凭据，不是启动命令或已开放资格。`variant_scope=custom_cnn_preset_lstm`绑定原意图和远端清单，旧v4不能增加该字段。D89独立源码候选已验三维度真实模型CPU/HTTP仅交付恢复及二维准备/多代失败等；真实存储因现有Docker引擎不可用而未执行。主工作区仍关闭，不要使用v5启动正式输出；原样例及旧两包不变。

D90为明确的真实存储故障验收共用三维度样例构造：独立CNN与组合各1epoch，生成在每次新验收目录，不覆盖本目录数据。准备失败/服务退出/三代验收须显式选择变体并绑定v5配置；真实MinIO尚未运行，不把样例CPU通过当作存储故障通过。参数与限制见[验收窗口说明](../design/对象存储接入方案与开发计划.md)。

D91保存LSTM定义的CNN组合现有样例可在新CPU/fresh/ONNX执行中产生v3原始说明；[预置CNN来源](../contracts/examples/cnn-temporal-saved-lstm-builtin-v3.json)与[自定义CNN来源](../contracts/examples/cnn-temporal-saved-lstm-custom-v3.json)为实际合成输出格式示例，完整LSTM定义不能改写为无身份的层宽列表。旧Run不补写；这些示例不是订单、模型文件或远端发布许可，独立输出资格仍待验收。不扩展同网格自定义组合，不改原样例数据、旧两包或依赖。

2026-11-27输出补充：预置独立LSTM/CPU/fresh/ONNX的本机隔离MinIO输出已限定验收。维护者先独立配置输出；客户端仍预检→提交→查询，发布失败后显式`POST /jobs/{id}/retry`，以新Run终态及`publication.objects`的固定版本回执确认交付；`publication.source_run_id`保留原模型来源。仅发布retry不再读取训练数据、不训练/导出/改卡；撤权时拒绝，不能自动fresh。真实HTTP本批为原任务TestClient和恢复独立回环CLI；并非所有模型或生产资格。完整[配置和请求示例](../design/对象存储接入方案与开发计划.md)是准据，不在样例中存放临时凭据或伪造版本。

当前入口（2026-11-26）：Python3.8.20受控基线，Windows使用`.venv38`；实际回迁、恢复范围和限制见[回迁记录](../design/Python38受控回迁与清理记录.md)。真实隔离MinIO已接入限定模型；预置同网格CPU组合的输入／严格恢复资格以[本批S3专题](../design/同网格时序S3接入验收-20261126.md)为准，不开放任意组合、候选或GPU。Linux TPE暂停。下面日期段落是历史候选，不能把“未启动”或旧通过数当作当前状态；跨版本不兼容仍严格拒绝，不静默重训。

2026-11-22跨版本补充：[最小LSTM验收](../design/跨版本严格恢复验收记录.json)仅用新建合成任务，不改本目录数据。Torch2.4.1→2.15严格拒绝不兼容优化器状态，不能把旧Run样例复制到新环境后视为可续训。先预检、显式retry并查询新Run终态；失败不自动转fresh/retrain。新[真实S3测试方案](../design/真实S3服务选型与测试配置建议.md)仍未启动，不提供伪造桶版本或上传成功样例。

Python3.12补充：PyTorch2.15 CPU独立候选复用现有合成测试，在Windows/Linux各完成225项限定回归，见[实际记录](../design/Python312修复版PyTorch与Linux验证记录.json)。各平台来源与恢复在同一运行时，尚不是跨版本恢复；不改sample_data原文件、不上传真实S3、不迁移历史任务，也不授予未知远程模型可信资格。真实桶/版本必须由后续验收实际生成。

对象存储合同示例见[草案引用](../contracts/examples/object-storage-reference.draft.json)：摘要/大小取自现有LSTM合成parquet；bucket/profile/version_id是占位、对象未上传，不能直接提交现有接口。本轮不改样例原文件；真实上传下载与训练闭环仍待[接入计划](../design/对象存储接入方案与开发计划.md)后续验收。

2026-11-21当前增量：[成功导出后退出接管](../design/LinuxTPE成功导出后退出接管验收记录.json)的闭合与副本修复已完成限定验收：4项子Run最小合成CPU／HTTP通过；4项旧根Run按原身份复用并核对，不冒充新候选重跑。不修改样例输入、实际任务模型或封存两包，不迁移或重签历史候选。公开提交／retry仍未开放；该新来源的仅交付和迟到取消完整闭合须独立验收。本阶段后按用户要求暂停自动推进，不自动运行后续样例。

本轮重启接入示例：调用 `GET /jobs/{job_id}`，成功导出后、发布前原服务退出的来源在证明核验和闭合后返回 `status: "failed"`；其服务端内部导出终态与监督账单仍为 `phase: "exported"`，不能改写为早前“导出被中断”场景的 `interrupted`。这里的阶段字段是内部证据说明，不是新增HTTP响应字段；导出成功不等于整个Run交付成功。若失败已入库而状态副本未同步，只有原闭合、停止证明、完整祖先、费用、产物和旧副本摘要均符合时，由服务内部同步，无需客户端调用新接口；不足时保留原状。发送 `POST /cnn/tpe/jobs/{job_id}/retry`、请求体 `{"idempotency_key":"export-replica-01"}`，本批有效失败来源仍返回503 `TPE_RUNTIME_UNAVAILABLE`，不派发新Run。既有取消来源仍返回409 `TPE_RETRY_NOT_AVAILABLE`，不代表本批迟到取消已完整闭合；前后端不能上传停止凭据、重置预算或把拒绝自动转成从头训练。

Linux TPE 的[导出中取消](../design/LinuxTPE监督选择后导出取消验收记录.json)及[发布凭据提交前取消](../design/LinuxTPE发布凭据前取消验收记录.json)已完成限定内部 CPU／HTTP 验收；发布文件即使存在，也不代表成功产物，模型／模型卡读取仍返回409。查询得到`canceled`后，不生成失败重试操作；`POST /cnn/tpe/jobs/{id}/retry`对此来源返回409 `TPE_RETRY_NOT_AVAILABLE`。已消耗费用、检查点和原数据保留，不静默重训。其它公开Linux成功提交样例仍不新增；预算和停止证明由服务端核对，样例不能自行构造。发布其余窗口／间隙取消、退出及正式准入仍待，既有[导出失败恢复](../design/LinuxTPE监督选择后导出失败恢复验收记录.json)及下述段落保留各自历史范围。

本说明随样例准备目录一起交付。`sample_catalog.json`列出真实数据与生产请求；
`operation_workflows.json`列出操作顺序，但不是可自动执行的任务计划。所有模型能力均以
目标服务的能力目录和实际预检为准，不把样例存在、Shape通过或历史模型ID当作执行许可。

## 先准备数据与服务

使用已有命令 `python -m scripts.prepare_sample_data --output-dir <新目录>`。
搬迁旧包则加 `--source <解压后的data目录>`，重新计算本机URI，不能直接提交旧绝对路径。
准备器不训练、不访问网络、不生成Docker镜像；原始数据不修改。新目录包含19份基础生产单、
5份数据预检请求以及匹配的CNN来源链；自定义输入子集按目录实际内容生成，不补造缺失父数据。
服务必须能读取数据；物化目录、变量顺序、版本与SHA-256在运行期间必须保持不变。

新增`minimal_image_classifier`是1,000张整数图案，不是真实CIFAR数据；`source_indices`只是合成槽位，元数据`synthetic:true`、`source_provenance_verified:false`。该固定ResNet18仅Linux/CPU/fresh/本地文件/ONNX；禁止GPU、S3、架构编辑、父权重和失败retry。`dataset-validation.production_order.image.training_data.json`的parameters为空，训练参数只在production_order.json中。先POST `/production-orders/validate`，确需训练且预检通过后才提交；准备器本身不训练。输出是100类logits，内部除255，模型卡采用分类指标。本新增输入没有对应预训练附件；旧离线包、旧MinIO快照不回写。

## TPE搜索的平台与恢复边界

正常选择的监督预算已贯通私有正常导出／发布，根／训练子Run与强化拒绝回归通过；导出／发布失败的仅交付恢复已补限定验收，取消／退出等其它窗口及默认调度仍待。这不是可提交的用户参数，也不新增Linux成功运行样例。原响应和预算边界见[正常贯通记录](../design/LinuxTPE监督预算交付贯通验收记录.json)，最新范围见本页开头的导出失败恢复记录；此前[预算绑定记录](../design/LinuxTPE有效导出预算绑定验收记录.json)按原身份保留。

独立CNN的TPE走专用入口，不把搜索请求提交到普通生产单接口：

1. 读取 `GET /capabilities/cnn-tpe`，结合目标平台与实际运行门禁确认是否可用；配置开关为真并不等于运行环境已获准。
2. 使用接入样例生成器中的TPE订单，重新物化CNN数据路径并核对实文件摘要，再调用 `POST /cnn/tpe/orders`。
3. 已证明失败的来源使用 `POST /cnn/tpe/jobs/{job_id}/retry`；新Run继承冻结配置、祖先与累计预算，不修改来源。仅交付恢复不能重新训练权重。
4. 当前Linux事务/恢复工作仍为内部验收，公开提交保持关闭；即使显式打开服务配置，Linux仍返回 `503`、错误码 `TPE_RUNTIME_UNAVAILABLE`，且不创建Run。不要自动改走普通新训练、删除HPO字段或伪造停止凭据绕过它。

内部CPU探针与恢复夹具不是用户可执行的生产样例。最新已接选择验证中断的严格失败闭合和新Run仅交付；根→第二代、训练子→第三代两条链通过，原停止、账单、祖先及检查点须重验，后继禁止更新权重。各候选实际范围见[选择中断仅交付记录](../design/LinuxTPE选择中断仅交付验收记录.json)和[现行计划及历史证据](../design/算法服务演进计划.md)。正常选择监督、取消、交付退出、预算、正式重试登记、真实队列及正向HTTP尚未全部闭合；不新增可提交Linux样例，不将探针合成Run ID交给外部团队使用。封存release不会自动获得工作区新能力。

最新交付窗口：正常成功训练后，交付选择及费用已提交、导出尚未启动的原服务退出链已通过，精确候选与补充回归见[选择后退出记录](../design/LinuxTPE交付选择后退出验收记录.json)。原选择费用计入后继累计预算，不重新训练；选择尚未完成／费用未提交的窗口仍待补齐，不能通过复制样例字段补造账单或停止证明。

选择未提交窗口已接私有费用结算、失败闭合及历史重验，实际验收见[选择中断闭合记录](../design/LinuxTPE选择中断闭合验收记录.json)；新Run仅交付和默认控制器切换尚未完成。接口读取 `failed` 也不表示已开放重试，不补造选择结果、不增加训练轮数。因此不新增公开Linux成功提交样例，不让外部团队填写监督基线、停止凭据、费用或闭合记录。

终态文件写着“训练完成”也不能代替数据库提交和原停止证明。未提交终态经严格重验后按提交未确认闭合；后继Run仍须验证／导入原检查点并重新核对候选进度。已完成候选不再次更新权重，未完成候选仅补剩余训练；原终态不补写为成功，不退款或重置累计预算。

同样，缺少执行开始文件不等于未训练或可重试。算法服务须重验原登记／停止凭据和实际导入状态；结算期间启动或终态标记发生变化会拒绝。前后端不补写文件、不自行声明“未开始”、不把已预扣轮数归还。

失败终态已入库也不等于外层Run已经失败闭合。算法侧须确认原服务退出、原监督停止、终态与数据库一致后完成结算；原终态缺失不能降格为普通中断，取消不能改称失败。外部团队等待API返回已证明的失败状态，再按原幂等键申请重试；公开Linux入口仍受上述门禁限制。

工作进程“已返回”也不等于训练成功。失败返回需保留原响应和停止摘要，结算后的接管不得再次收费；错误文字可能经过节点包装，客户端不据错误前缀决定恢复资格。正常已闭合失败的历史读取可在服务在线时进行，与接管旧服务遗留的未闭合Run不是同一权限。

内部Run中的 `.linux-tpe-stages`、原 `baseline/start/exit`、正式停止凭据及 `recorded.json`、成功／失败账单、闭合记录和检查点均须保留；它们不是缓存，也不能复制到另一Run、另一宿主或新启动周期充当恢复资格。`reserved`／`prepared`、成功封存或文件存在本身不授权执行，必须结合原订单、数据库权威及全部祖先重验。下一阶段已有启动痕迹、原服务仍活动或停止证明不足时拒绝；不清除原目录，不退回预扣预算，不自动从头训练。取消与普通失败分别处理。

成功状态按API及绑定数据库的完成清单确认，不仅看目录中的旧 `status.json`。本批HTTP验收是实际应用重启后的状态读取及503拒绝，不是公开正向提交／重试，也不是生产部署批准。

内部根Run重启观察示例（不是公开恢复放行）：`GET /jobs/{job_id}` 可返回已证明的 `failed`；随后 `POST /cnn/tpe/jobs/{job_id}/retry` 请求 `{"idempotency_key":"retry-001","reason":"继续剩余搜索"}` 在当前Linux服务仍返回503。前后端应展示受控未开放状态，不循环创建新订单。维护者必须保留原始 `stopped.json`、正式阶段退出凭据、`recorded.json` 完成标记、闭合记录、数据库及检查点；缺少任何必须证明时不事后补证。失败状态本身不是恢复许可证。

## 设计一个新组件并新训练

1. 查询 `GET /capabilities/component-designs`，选该类实际开放的受控字段。
2. 使用生成目录中的 `component-validation.*.json` 调用 `POST /component-definitions/validate`。
   例如一维CNN的文件位于 `minimal_cnn_1d`。新设计要使用独立ID／版本，不能改写已使用的定义。
3. 业务后端保存验证后的完整定义；算法服务负责验证和构建，不替业务平台管理组件资产。
   将定义放到生产单对应节点的 `parameters.component_definition`，不要把单模型内部层当成组合节点。
4. 调用 `POST /model-graphs/validate` 和 `POST /production-orders/validate`，检查有效性、
   `submission_ready`与告警。若选择从头训练，生产单使用受支持的 `initialization_policy="fresh"`。
5. 用户确认后 `POST /production-orders`；HTTP 202返回新 `job_id`，轮询 `/jobs/{job_id}`。
   `succeeded`后下载 `/model` 或 `/bundle`，不得把错误JSON保存成模型。数值成功不是业务精度批准。

## 从成功父模型继承权重

先在当前服务中提交对应的基础CNN或FieldSurrogate样例并等待成功。然后使用新生成的
`workflows/cnn-candidate-request.json` 或 `workflows/field-candidate-request.json`。
这两份请求附带真实合成候选数据：在原标签上加0.01，保持输入布局、坐标和变量顺序不变。
它们只检验调用链，保留集来自原样例、适应集来自该偏移样例，不证明独立数据上的改进。

```bash
curl -sS -X POST "${BASE_URL}/jobs/${PARENT_JOB_ID}/candidates/validate" \
  -H "Content-Type: application/json" --data-binary @workflows/field-candidate-request.json
# eligible=true后才提交；PARENT_JOB_ID必须是当前服务真实成功父Run。
curl -i -X POST "${BASE_URL}/jobs/${PARENT_JOB_ID}/candidates" \
  -H "Content-Type: application/json" --data-binary @workflows/field-candidate-request.json
```

真实接入为同一次提交配置唯一且稳定的`idempotency_key`。候选获得新订单／新Run，不覆盖父权重，
也不继承父优化器训练进度。Field候选限CPU，冻结父POD、RBF、归一化及变量语义；不是重拟合基底。
修改架构／局部继承须走该模型已批准的专用参数，不把本例通用候选请求当作任意结构迁移。
SAC使用专用`sac-candidates`接口；其它不支持候选的组件不得调用通用候选接口。

## 失败续训与仅交付恢复

对`failed` Run先 POST `/jobs/{job_id}/retry/validate`，请求`{}`，再根据`eligible/issues`
决定是否提交 POST `/jobs/{job_id}/retry`，例如`{"idempotency_key":"sample-retry-001"}`。
成功接收后轮询新的Run，原Run和原数据保留。重复同一操作使用相同键，不能把等待超时当失败重开任务。

已实现严格恢复的路径在训练未完成时从已保存且有效的完整epoch／batch继续；完成训练的来源继续评估和交付，不再新增训练轮次。两类epoch修复及未完成验收见本页开头，不能据本段宣称全部恢复资格已验证；客户端不得自动从头重训。
没有独立的“跳过训练”客户端开关：是否可仅交付由服务验证来源决定。检查`summary.resumed_from_epoch`、
`summary.resume_source_job_id`和`/events`。普通Field仍可重装配POD/RBF进行校验，不承诺零拟合。
预检不锁定来源，执行时会复验。`409/RECOVERY_STOP_UNVERIFIED`、损坏检查点、身份不符等须明确展示；
不得自动改fresh、不复制停止凭据、不删除来源。`canceled`不自动恢复，重新训练另走`/retrain`并按其Schema提交。

## 维护者计划停机

这不是前端或业务后端的功能。维护者须预先按宿主监督规范登记同一宿主、同一容器和固定任务卷；
算法容器不持有Docker控制权限或签名私钥。已有登记后，维护者显式执行`stop --checkpoint-stop`，
工具核实停止与卷排他，再执行`start`；最后业务后端才使用上述retry流程。
不要对未知容器直接套用命令，不以`docker restart`替代工具流程。宿主重启、容器重建、迁移及未知停止不开放。
本包不附带维护者密钥、启动记录、停止回执或任何可直接使用的注册控制目录。

## 外部团队职责

| 团队 | 负责内容 | 不得替算法服务判断 |
|---|---|---|
| 业务后端 | 保存组件定义和业务版本、物化数据、幂等提交、轮询和新旧Run关联 | 父模型合格、旧进程停止、可恢复／可发布 |
| 前端 | 展示能力、参数、预检问题、进度和候选对比，区分新训练／候选／失败恢复 | Shape有效不等于可提交；训练成功不等于批准上线 |
| 数据方 | 不可变版本、字节摘要、变量／单位／坐标／时间顺序及来源独立性 | 数据字段齐全不等于适配某配方或满足业务精度 |
| 算法维护者 | 执行与恢复验证、接口合同、监督及交付门禁；运维管理宿主工具 | 不能给历史无凭据任务补造恢复资格 |

当前源码已回迁Python3.8受控基线，旧两包按原身份封存且本轮不打包；FMU暂缓。旧检查点不兼容时严格拒绝，不静默重训，见[回迁记录](../design/Python38受控回迁与清理记录.md)。
