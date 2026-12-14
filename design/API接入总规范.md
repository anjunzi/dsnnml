# DSNNML API 接入总规范

**0.1.18 后端对象存储接入**：先读[三方交付与联调清单](交付与联调清单-20261214-1.md)，再看[MinIO 训练与交付闭环](MinIO训练与交付闭环.md)。查询 GET /capabilities/devices 的 s3_routes，用完整订单预检；普通生产订单需要远端回存时必须声明 publication_required=true。不得以训练成功代替发布成功或业务验收。下文的预备模式和历史验收不扩展该范围。 CNN TPE 只接受本地数据，`publication_required` 省略或为 false。

**外部接入从这里开始**：[职责分工](#1-接口与职责边界) → [接口顺序](#3-接口地图与使用顺序) → [CNN 请求示例](#4-普通-cnn-生产闭环可复用的请求示例) → [状态、事件与下载](#5-状态事件下载与错误)。查字段见 [HTTP 索引](api/HTTP_API_REFERENCE.md) 和 [OpenAPI](api/openapi.json)；推理见 [gRPC / SDK](#7-grpc--sdk-对外推理)。

先调用 `POST /production-orders/validate`，仅在 `valid=true` 且 `submission_ready=true` 时提交同一份请求。以返回的 `job_id` 查询 `GET /jobs/{job_id}`；202 不是训练成功。恢复被拒时保留来源和错误，不自动重训。下列带日期的条目是专项证据，不是操作步骤；[当前队列](当前推进计划-20261124.md)优先。

**同网格时序（2026-12-12）**：D208 限定读取窗口已修复。`POST /jobs/{job_id}/retry` 在准入检查发现来源受保护时返回 409，不创建新 Run。已受理的任务在交付检查或解码时发现保护则以 `failed` 结束，不能按成功下载新模型。两者均应保留来源并由维护者核查，不要自动改成 fresh。此项不是全程文件租约。

## 严格时序阶段与投影证据保护（2026-12-07 D207）

现有`POST /jobs/{job_id}/retry`请求体仍为`{}`。读取POD阶段清单、按声明大小检查投影摘要或读取投影载荷后，若发现不可核验维护目录，本批准入返回409、`error.code=RECOVERY_STOP_UNVERIFIED`，不新增Run，也不继续打开原来源文件或静默重训。它仍是恢复证据校验未完整通过的总括错误，不等于旧进程一定存活；前后端展示原失败任务和错误，由维护者核对，不自行删除阶段文件。

正常恢复查询`GET /jobs/{job_id}`及事件/模型接口：部分训练仅执行剩余epoch，完整训练来源不增加epoch，来源与数据保留。本批真实客户端连接的是本机合成HTTPS存储夹具，不是生产MinIO/IAM资格；还有独立引用摘要、原数据和Run交付读取未完成专项，不授实际隔离/删除权限。

## 严格时序恢复的目录保护（2026-12-07 D206）

现有`POST /jobs/{job_id}/retry`仍提交`{}`，无新增参数。预检扫描检查点目录时，目录打开、逐项读取或关闭期间出现不可核验维护保护，须停止后续目录推进/文件读取；本批既有入口返回409、`error.code=RECOVERY_STOP_UNVERIFIED`，不创建恢复Run。目录关闭异常同样不能忽略，不应改用fresh规避；维护者核查原因，前后端只展示错误和原任务，不宣称可自动清理。

正常受理202后查询任务终态及恢复位置，原训练预算、来源/祖先及最终重验保持。当前专项使用真实监督子进程、真实客户端连接本机合成HTTPS存储夹具；不是生产S3/IAM或实际维护隔离验收。尚有投影和Run交付等读取缺口，不得据此开放移动/删除文件。

## 严格时序恢复观察的维护拒绝（2026-12-07 D205）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务/事件/模型查询，不增加请求字段。`POST /jobs/{job_id}/retry`请求体仍为`{}`。父端读取清单、独立数值校验及最终重验中发现不可核验维护保护时，本批入口返回409、`error.code=RECOVERY_STOP_UNVERIFIED`，不登记新Run；不要改为fresh来规避。该码是恢复证据未完整通过的总括拒绝，不代表一定是进程仍存活，维护者还需核对检查点完整性和目录残留。

正常受理返回202后继续查询终态；`summary.resumed_from_epoch`与`summary.resume_source_job_id`说明实际来源，部分训练仅执行剩余轮次、已完成训练不新增epoch。已提交清单外的未解释检查点仍保留并拒绝，不自动删除或任选一个继续。本批新增HTTP采用真实客户端连接本机合成HTTPS存储夹具，不是MinIO服务、IAM或生产S3验收；数值观察不是停止证明/维护授权，目录/投影和Run交付全部读取尚未覆盖。

## 冻结CNN时序严格来源读取（2026-12-07 D204）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务、阶段、事件、模型卡和模型查询，请求/响应不变。CNN→LSTM恢复期间，即使检查点摘要有效，来源清单或载荷读取后发现维护保护也必须失败，不继续训练、重存目标进度或交付模型，不静默重训。202仅代表接收，请查询终态和阶段错误；不新增客户端维护豁免字段。

正常恢复由模型卡`training.resumed_from_epoch`、`training.resumed_from_batch`、`training.resume_source_job_id`说明位置；原训练已完成时不新增epoch，原CNN父模型、失败来源和数据保留。当前14项新增HTTP覆盖二维预置/自定义CNN来源的epoch/batch，另有88项原回归。不是Conv1d/Conv3d、GPU、真实S3或全部维护协调验收，也不授予隔离/删除权限。

## 严格同网格时序恢复读取保护（2026-12-06 D203）

现有生产提交、任务查询和retry请求/响应不变，不增加维护豁免字段。严格节点恢复即使已有来源观察，仍需检查当前目录是否可访问；清单、摘要或载荷读取及目录扫描后发现保护时拒绝，不改选来源或静默重训，已有来源与部分产物保留。调用方仍须查询Run终态，不能把202或来源观察当恢复成功。

本批57项为Linux CPU节点执行/只读校验，包含8项新保护窗口及49项正常、损坏、多代和隔离预检回归；不是本批真实HTTP/S3验收，也不代表全部观察器/交付读取已覆盖。严格来源身份、祖先/预算和最终重验保持；尚无连续维护租约，不授权移动或删除制品。

## 分阶段同网格时序普通恢复读取（2026-12-06 D202）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务/阶段/模型查询。普通POD→LSTM→PODDecoder恢复读取期间来源进入不可核验维护目录，恢复Run失败；不继续训练或运行后续解码交付，不静默从头训练。202仅表示接受请求，须查询任务终态及阶段结果。

正常来源按`summary.resumed_from_epoch`、`summary.resumed_from_batch`、`summary.resume_source_job_id`报告位置，完整训练完成后不新增epoch。原来源及数据保留，无新增维护豁免参数；保存的POD/LSTM定义仍按原身份执行，不等于任意DAG。严格S3来源采用另一套有界读取与证明复核，本批普通读取验收不替代其专项，也不授予维护隔离/删除权限。

## 联合时序恢复读取（2026-12-06 D201）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务/模型查询。普通`JointTemporalField`读取来源期间发现不可核验维护保护时，恢复Run失败，不继续使用已读状态训练、重存进度或交付。202仅表示接受请求，请查询终态。候选仍沿已有独立来源校验，不新增豁免参数。

正常来源用`summary.resumed_from_epoch`、`summary.resumed_from_batch`、`summary.resume_source_job_id`报告恢复位置；完成训练不新增epoch。`retrain`生成独立新训练，随后retry只恢复该新订单自身进度，不继承被引用候选的训练身份。维护拒绝不能当作普通缺失回退处理；原epoch/batch支持范围和缺失策略不由本批改变，不代表全部组合或连续维护排他已经完成。

## 普通FieldSurrogate恢复读取（2026-12-06 D200）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务/模型查询。固定POD＋LSTM＋RBF执行器在读取来源检查点期间发现不可核验维护保护时，恢复Run失败，不继续训练或交付，即使来源已完成全部epoch也一样。202不代表恢复通过，前后端必须查询终态及错误。

正常恢复仍通过`summary.resumed_from_epoch`、`summary.resume_source_job_id`说明起点，已完成epoch不重复训练。显式来源损坏或缺失仍拒绝，普通新订单不借用其它订单进度；不新增API或请求字段，候选路径沿用已有检查。原来源和数据保留，不代表支持任意组合、普通batch恢复或实际维护隔离。

## 模态补偿恢复读取（2026-12-06 D199）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`及任务/模型查询。`ModalTruncationCompensator`恢复读取期间来源进入不可核验维护目录时，恢复Run失败；即使来源已完成训练，也不能据此继续交付。没有新增请求参数或维护豁免，202只表示已接收，须查询任务终态。

正常来源继续使用原`summary.resumed_from_epoch`和`summary.resume_source_job_id`说明恢复起点；已完成epoch不新增训练轮次。保留原来源及数据，不静默重训；`modal-cleanup/preview`仍只读且不授权删除。这不是batch、候选、GPU或所有独立权重读取的新增支持。

## 异常检测恢复读取与全局候选（2026-12-06 D198）

沿用`POST /production-orders`、`POST /jobs/{parent_job_id}/candidates`、`POST /jobs/{job_id}/retry`和任务/模型查询。Transformer异常检测恢复来源在读取期间进入不可核验维护目录时，Run失败，不把已读取状态用于后续训练或交付；普通全局epoch查找同样拒绝，不把受保护候选当失效记录删除或跳过。202不代表恢复成功，请继续读取任务终态。

正常来源仍按原epoch/batch继续，报告见`summary.resumed_from_epoch`、`summary.resume_source_job_id`，batch另有`summary.resumed_from_batch`；候选关系见`summary.incremental.parent_job_id`。未受保护但确实失效的索引仍沿普通runtime_policy处理；显式retry不能替换为其它候选。没有新增维护豁免参数，不改变异常阈值、归一化或评估字段，不代表搜索、GPU及所有独立权重读取已验收。

## GNN普通／候选恢复读取（2026-12-06 D197）

沿用`POST /production-orders`、`POST /jobs/{parent_job_id}/candidates`、`POST /jobs/{job_id}/retry`和任务/模型查询接口。普通及候选GNN的进度读取分别绑定服务端维护检查；来源在读取期间变为不可核验目录，恢复Run失败，不重存该状态、不交付模型，不修改父版本和原失败来源。202仍不是恢复成功，前后端必须查询任务终态。

普通CPU按完整epoch恢复；候选沿原epoch或batch合同恢复，继续冻结父POD基底和均值。正常结果用`summary.resumed_from_epoch`、`summary.resume_source_job_id`解释来源，候选batch另显示`summary.resumed_from_batch`，父模型关系见`summary.incremental.parent_job_id`。已完成POD阶段仍按原阶段复用规则处理；本次不开放普通GNN的任意batch恢复或跨订单选源，不新增删除/隔离入口。

## CNN恢复读取与访问拒绝（2026-12-06 D196）

沿用`POST /production-orders`、`POST /jobs/{job_id}/retry`、`GET /jobs/{job_id}`及模型下载接口，请求与响应Schema不变。CNN进度读取绑定服务端保护；来源在读取期间变为不可核验维护目录时，恢复Run失败，不交付模型、不改选来源或静默从头训练。普通`runtime_policy`全局恢复同样遵守，不能把维护拒绝当一般坏检查点处理。

合法来源仍按原完整epoch或batch恢复；一般未受保护的失效候选保持既有策略。前后端展示任务`summary.resumed_from_epoch`、`summary.resume_source_job_id`，按批次恢复另看`summary.resumed_from_batch`，CNN模型卡`training`同样记录恢复信息。202仅表示接收，请继续轮询终态；不得据此宣布恢复成功。限定最小CPU验收不等于所有CNN模式、所有布局或生产维护执行资格，没有新增绕过保护、隔离或删除参数。

## LSTM共享恢复读取与epoch索引（2026-12-06 D195）

原`POST /production-orders`与`POST /jobs/{job_id}/retry`合同不变。LSTM执行器在共享进度存储绑定独立读取策略：读取完成后来源进入保护，也须在恢复训练前拒绝；全局epoch索引候选检查发现维护目录不可核验时，不得删除其索引记录、跳到其它候选或从头训练。保护拒绝可发生在202之后，须通过任务终态与模型下载结果判断。

普通新订单的`initialization_policy="runtime_policy"`仍可按既有身份选择全局候选；未受保护但确实失效的索引行仍按原规则处理。这不表示显式retry可回退到无关订单，也不改变`fresh`的独立订单身份。LSTM恢复信息读取任务响应的`summary.resumed_from_epoch`、`summary.resume_source_job_id`；不要套用其它算法模型卡字段位置。

内部读取与写入策略相互独立，未绑定的SDK保留默认行为；绑定读取检查与调用级检查共同生效。当前实际接入和验收以LSTM及本批回归范围为准，不宣称其它所有执行器、stage索引、启动重建或持续排他租约已覆盖。没有新增维护豁免、删除或隔离接口。

## SAC恢复来源读取保护（2026-12-06 D194）

`POST /jobs/{job_id}/retry`请求/响应不变。SAC普通和候选的进度读取复用同一服务端校验：独立说明文件读取前后、载荷完整性检查及模型状态加载后重新检查目录保护。前置预检通过不保证来源此后一直可读；若排队或读取期间来源变为不可核验维护目录，已返回202的Run也可失败，客户端仍须轮询`GET /jobs/{job_id}`并检查终态。

这类拒绝不当作“检查点不存在”，不会改选恢复来源或静默从头训练；已读取的受保护状态不用于后续训练或在新Run重存进度，原失败来源和父模型保留。正常来源仍按原回合/按步粒度恢复，完整进度仅继续交付。受保护与正常两类最小CPU/HTTP验收各自留证，非生产维护执行资格。读取复核不是连续租约，不覆盖独立原生权重、所有算法或D157待批的更严格后代树停止合同。

## SAC普通／候选进度写入及报告判读（2026-12-06 D193）

沿用`POST /production-orders`、`POST /jobs/{parent_job_id}/sac-candidates`、`POST /jobs/{job_id}/retry`及任务查询/模型下载接口，不增加维护豁免参数。两类SAC执行器在`checkpoints/in_progress`绑定服务端写入守卫：保存、发布进度指针或裁剪旧代时发现不可核验维护目录，拒绝后续受保护操作，Run失败并保留部分产物，不自动重训。正常交付后仍按原规则清理自身进度，不清理父模型和失败来源。

前后端按`summary.recovery_granularity`区分报告：`completed_episode`返回`resumed_from_episode`，不要求存在按步字段；`completed_step`才另有`checkpoint_interval_steps`和`resumed_from_step`。例如新任务按回合为`{"recovery_granularity":"completed_episode","resumed_from_episode":0}`，按步为`{"recovery_granularity":"completed_step","resumed_from_episode":0,"resumed_from_step":0,"checkpoint_interval_steps":1}`；这里只展示报告片段，不是提交参数。

普通SAC的epoch事件在保存之后，候选SAC以`summary.history`、任务终态及交付结果判断，不能用没有epoch事件推断未训练。已有失败任务若缺可信停止凭据，retry仍可返回`409 / RECOVERY_STOP_UNVERIFIED`；旧测试改用真实监督不等于补造历史凭据。D157更严格整棵后代树的证明合同另待确认。来源读取、独立policy.pt及完整连续使用协调不由本批写入守卫覆盖；无实际维护执行或删除授权。

## 模态进度写入保护与日志判读（2026-12-06 D192）

原`POST /production-orders`提交的ModalTruncationCompensator在`modal/in_progress`进度存储绑定服务端写入守卫。保存或旧代裁剪过程中发现不可核验维护目录时，维护拒绝立即传播，Run失败并保留已有部分文件，不作为一般保存警告继续训练。原`POST /jobs/{job_id}/retry`仍校验来源和完整状态，不自动重训；请求响应无维护豁免字段，也不新增batch或候选训练能力。

模态的epoch事件在进度保存之前：出现第1轮日志不证明第1轮检查点已成功提交，客户端须以任务终态和交付下载结果判断。成功持久化后的自身进度清理是建议性维护，清理拒绝不会把成功Run改为失败；保留受保护进度，不删除恢复来源。`POST /jobs/{job_id}/modal-cleanup/preview`仍仅只读说明，不能授权隔离或删除。独立best.pt、modal.pt及来源读取不因进度守卫自动获得保护，完整使用协调仍待。

## 冻结CNN→LSTM进度写入保护（2026-12-06 D191）

原`POST /production-orders`提交的冻结CNN→LSTM组合，在独立`cnn_temporal_training`进度存储绑定服务端写入守卫；epoch、已启用batch以及`POST /jobs/{job_id}/retry`复用完整进度后的重存共用原保存逻辑。维护目录不可核验时拒绝后续受保护写入和旧代裁剪，保留已产生的部分文件，不自动更换来源或重新训练。冻结CNN父模型、原数据及已生成特征不因失败被清理。

请求响应不增加维护豁免字段。前后端继续以`GET /jobs/{job_id}`终态和模型下载结果判断交付；epoch事件在检查点保存之后，没有事件不等于没有计算。该组合成功后仍保留最新进度，不能套用其他模型的batch成功清理规则；文件检查通过也不是可删除授权。来源目录观察与读取、独立原生权重及连续使用协调仍须分别核对，不将单次路径检查作为完整租约。

## 联合时序普通/候选进度写入保护（2026-12-06 D190）

JointTemporalField沿用`POST /production-orders`和`POST /jobs/{parent_id}/candidates`；普通与候选的进度存储均绑定服务端写入守卫。epoch、已启用batch及恢复重存使用同一存储，在构造、保存和旧代裁剪时复核目标；出现不可核验维护目录即拒绝后续受保护操作，已产生的部分字节保留。原`POST /jobs/{job_id}/retry`的来源身份、父模型、数据、训练状态和停止证明规则不变，不静默重训。

请求/响应不新增维护豁免字段。epoch事件在保存后，缺少事件不等于没有计算；交付仍以`GET /jobs/{job_id}`终态和模型下载结果为准。正常epoch模式保留最新进度并裁剪旧代；batch模式按原规则在成功提交后清理自身进度，父模型及恢复来源不清理。写入绑定不代替普通路径的来源load读取保护；候选既有独立读取复核保留，但二者均不是连续排他租约，不据此开放隔离删除。

## 异常检测进度写入保护（2026-12-06 D189）

`POST /production-orders`及`POST /jobs/{parent_id}/candidates`的Transformer异常检测执行入口在创建进度存储/索引前检查路径，并绑定服务端写入守卫；epoch/batch保存及旧代裁剪会复核目标。遇到不可核验维护目录时拒绝后续受保护操作，已产生的部分文件保留；`POST /jobs/{job_id}/retry`原有来源、数据、状态与停止证明校验不变，不静默重新训练。

请求响应不新增维护或豁免字段。异常检测epoch日志在保存后，缺事件不等于没有计算；前后端继续通过任务终态、失败原因和模型下载判断结果。服务在成功持久化之后才进行自身进度的建议性清理，清理失败不把已成功Run改回失败，也不删除父模型或恢复来源。写入检查不代替load/restore读取保护或持续排他协调；搜索、GPU、独立原生模型文件及真实隔离删除不因本批CPU检查自动获准。

## GNN候选进度写入保护（2026-12-06 D188）

现有`POST /jobs/{parent_id}/candidates`创建的固定POD→GNN→PODDecoder候选在进度存储构造时绑定服务端写入守卫。epoch与已启用batch保存、旧代裁剪逐处复核目标；保护生效时拒绝后续受保护操作，保留已有字节，不静默重新训练。请求响应不新增维护字段，客户端不能指定豁免路径；原`POST /jobs/{job_id}/retry`仍校验候选身份、父模型、数据与完整训练状态。

候选GNN的epoch事件在保存后产生，与普通GNN不同：缺少事件不等于没有训练计算，出现事件也不等于整个Run已成功交付。后端继续以`GET /jobs/{job_id}`终态及模型下载结果判断交付。正常候选交付后只按原规则清理自身进度，父模型与恢复来源保留。此绑定是写入检查，不是load读取守卫或连续租约；独立模型文件及完整使用协调仍待，不开放隔离删除。

## 普通GNN进度写入保护（2026-12-06 D187）

固定POD→GNN→PODDecoder普通执行入口在创建进度存储/索引前复核目标，并绑定服务端写入守卫。保存过程中出现维护保护即拒绝后续受保护操作，保留已有字节；原来源身份、数据与状态校验不变，不静默从头训练。维护拒绝独立于普通存储容错向上传递，不能在非CPU分支被忽略；本批只验证CPU，不以此授予GPU维护资格。

普通GNN的epoch事件在保存前写入，出现第1轮事件不能推断第1轮检查点已成功提交。后端以任务终态和模型下载判定交付，保留失败原因与来源，不自行修改检查点。候选GNN、独立权重/来源读取及持续使用协调另行核对；原生产与retry接口不新增字段，也不开放隔离删除。

## CNN进度写入保护（2026-12-06 D186）

CNN生产执行入口在创建进度存储及索引前检查目标路径，并将既有写入守卫绑定到进度存储。epoch、batch及恢复后重存共用该存储；保存期间进入维护保护时拒绝后续受保护操作，失败不自动切换来源或重新训练，已产生字节保留。现有生产/任务/retry请求响应不新增维护字段，客户端不能声明豁免路径。

训练epoch事件在保存后，不记录事件不等于没有进行训练计算。成功提交前的保存拒绝与成功提交后的建议性清理失败是不同阶段：后者仍按原规则不能把已持久成功改回失败，也不能删除来源Run。只读进度检查仍不得训练、写进度或更新索引；写入绑定不代替读取守卫，不说明所有独立权重文件、控制模式或维度布局已完成维护验收。

## 同网格时序候选进度写入（2026-12-06 D185）

现有`POST /jobs/{parent_id}/candidates`创建的同网格时序候选，在进度存储构造时绑定服务端写入守卫。epoch与已启用batch的保存/旧代裁剪都会复核路径；维护保护生效后拒绝后续受保护操作，不静默重训，原父模型及数据不改。来源读取仍使用原独立读取守卫，不以写入绑定替代来源、身份或完整训练状态校验。

请求与响应不增加维护字段，客户端不可传入豁免路径。候选成功后仍执行原有自身进度清理，不清理父Run或恢复来源；这与普通时序epoch成功后保留最新进度不同。前后端仍以任务终态及模型下载判断交付，不能把未记录epoch事件解释为没有训练计算。此项不是全量使用协调，也不开放实际隔离删除。

## 同网格普通时序进度写入（2026-12-06 D184）

预置POD→LSTM→PODDecoder普通生产单的进度存储接入写入守卫，覆盖完整epoch及已启用的完整batch保存。维护保护在保存期间生效时拒绝后续受保护操作，Run失败且不自动改为从头训练，保留数据及已有字节；源检查点仍按原身份、摘要和训练状态校验。请求、响应、训练参数及原retry接口不变。

时序组合epoch事件在进度保存后记录，第1轮保存拒绝可能没有epoch事件，不代表没有计算。使用任务终态与下载结果判定交付，不用事件数量或临时文件推断成功、恢复资格或可删除性。普通epoch成功后仍按原规则保留最新进度、裁剪旧代；batch成功后执行其原有自身进度清理，不能混用。写入绑定不是完整读取协调，候选时序、其它模型及可信子身份仍逐项核对；本批不开放隔离删除。

## LSTM进度写入保护与完成事件（2026-12-06 D183）

现有生产单、候选及retry请求不增加维护参数；写入守卫由算法服务内部绑定到进度存储，客户端不能提交回调或豁免目录。LSTM保存遇到维护拒绝时停止执行，不再被普通存储错误容错吞掉；已产生的受保护字节保留，不自动重训。无保护时原正常训练、严格来源、batch及仅交付恢复规则保持。

训练器的`run_end`只表示训练循环完成，不是Run已成功交付。该事件落盘后、进度清理之前出现保护，仍应拒绝清理并使尚未成功提交的Run失败；调用方使用`GET /jobs/{id}`终态与模型下载结果，不以训练事件或文件存在代替交付状态。已持久成功后的延迟清理规则仍见D179，不能混用两个时点。

绑定写入守卫覆盖进度存储目录创建、save和clear，不替代读取守卫，也不是排他租约。独立best.pt、源检查点读取、其它执行器及受管子身份仍需继续核对；本批不开放维护执行权限。未绑定守卫的独立SDK调用保留原默认策略，Trainer.fit未新增参数。

## Field候选保存保护与训练事件（2026-12-06 D182）

`POST /jobs/{parent_id}/candidates`提交的Field候选现已使用共享检查点保存/裁剪守卫。载荷、清单或旧代裁剪期间进入保护，Run失败并保留已有字节、父模型及来源数据，不自动重训；正常路径不改变原候选合同，不新增字段。

候选的`epoch`事件在保存成功后记录，普通固定Field则在计算完成后记录，两者不能直接作为同一含义的持久恢复凭据。候选保存第1轮失败时可能没有`epoch`事件，但不能解释为完全没有进行训练计算。调用方仍以任务终态、原严格恢复预检及有效检查点为准；临时文件存在不代表恢复已获准。当前不授予任何隔离或删除权限，也不宣称已完成连续排他协调。

## 普通Field检查点保存与维护保护（2026-12-06 D181）

沿用生产单提交、任务查询及模型下载接口。普通固定Field保存检查点时，如果目录在载荷/清单发布或旧代裁剪期间进入维护保护，应停止后续保存操作和训练，使Run失败；不得把保护拒绝当作可忽略的普通存储错误，也不得自动从头重训。已经写出的临时文件、新旧检查点及部分清单继续保留，不因失败自动清理。

`epoch`事件表示该轮计算已结束，不证明对应恢复点已完整提交。临时载荷或未发布清单不能自行作为恢复依据；重试仍走原严格来源、完整性及语义校验。前端以Run终态和正式恢复资格为准，不凭文件存在判断可续训。保存守卫是限定操作前后检查，不是全程排他租约；共享保存能力本批接入普通固定Field，其它调用者及可信子进程身份仍须逐项接通。

## 普通Field完成前的进度保护（2026-12-06 D180）

固定FieldSurrogate仍通过`POST /production-orders`提交，使用`GET /jobs/{id}`及模型下载接口确认交付。不新增字段。执行器完成训练、导出和推理描述文件后，清理自身进度前发现维护保护，或清理清单读取期间出现保护，须拒绝清理并使本次尚未提交成功的Run失败；保留检查点及部分交付文件，不自动重训，失败模型不可作为成功交付下载。

这与D179的“成功已持久提交后拒绝清理，仍保持成功”属于两个不同时间点。前端必须读Run终态，不能凭ONNX、描述文件或训练完成事件判成功。本批3项真实HTTP覆盖两个保护窗口及正常对照；无保护时原正常清理与交付保持。当前仅固定Field直接清理入口接入，未证明其它执行器、保存/裁剪路径或连续排他协调完成；受管子进程身份仍待补齐，不允许伪造目录豁免。

## 成功后的恢复进度清理与维护保护（2026-12-06 D179）

沿用候选提交、`GET /jobs/{id}`及`GET /jobs/{id}/model`，不新增清理API或字段。任务已持久提交成功后，清理自身恢复进度前须检查目录、清单及载荷保护；嵌套清单读取后再次检查，再处理索引与文件。若保护校验拒绝，保留进度并记录警告，不能把已提交的`succeeded`改成失败；调用方仍按任务终态与模型下载接口使用交付物，不应自动重训或手动删进度。

本批以Field候选的4个真实HTTP场景验证：成功发布后、外层清单关闭后、载荷路径解析后、内层清单关闭后出现保护，均无后续受保护内容读取、删除尝试或索引删除，服务重启后仍成功且模型可下载。这是限定边界复核，不是连续排他租约；其它执行器直接清理、写入期间保护变化及维护者子进程身份协调仍待补齐。没有授权实际制品隔离或删除。

## 候选检查点实际加载后的保护复核（2026-12-06 D178）

继续沿用`POST /jobs/{source_id}/retry`（请求体示例`{}`）、任务查询和模型下载接口。对分阶段POD→LSTM→PODDecoder候选与FieldSurrogate候选，来源检查点摘要有效、训练状态已加载也不能免除保护复核：文件关闭后出现维护保护，Run拒绝恢复、不增加训练轮次，不自动fresh/retrain。正常对照从已完成第1epoch恢复并交付，同样0新增epoch。4新真实HTTP与19原检查点回归通过，来源保持；不新增字段、未扩成任意模型/任意阶段保证，也不是全程排他租约。

## CNN可选训练样本行与维护保护（2026-12-06 D177）

沿用`POST /jobs/{parent_id}/candidates`、`GET /jobs/{id}`与模型/模型卡接口，不新增字段。提供完整`metadata.sample_provenance`且声明ID分离时，评估还核对候选训练数组行数；该训练数据即使已读取完，在后续retention_data或adaptation_data读取期间进入保护，也须拒绝评估完成。调用方读取Run终态，不把已完成epoch当交付成功；失败保留进度，不自动fresh/retrain。3新真实HTTP及28原回归通过，复用既有算法。`declared_ids_disjoint`仍仅是声明及行数证据，`source_independence_verified=false`，不证明物理样本独立或父训练集无重叠。

## FieldSurrogate评估阶段的模型保护（2026-12-06 D176）

仍使用`POST /jobs/{parent_id}/candidates`、`GET /jobs/{id}`和`GET /jobs/{id}/model`，不新增字段。即使训练与ONNX导出已完成，之后父阶段/父模型或候选模型进入维护保护，评估应失败；模型已读入内存也不能免除评估结束时的检查。前端不得把出现ONNX文件、完成epoch或受理202展示为交付成功，应读取Run终态。失败保留已完成检查点及部分产物，不自动重训，也不作为可下载成功模型。本轮6真实HTTP、41原回归通过；原评估公式、训练和严格恢复合同不变，不等于持续排他保护。

## FieldSurrogate候选的恢复进度读取保护（2026-12-06 D175）

沿用`POST /jobs/{source_id}/retry/validate`、`POST /jobs/{source_id}/retry`和`GET /jobs/{id}`，请求仍为原合同，例如重试请求体`{}`。预检合格、提交返回202后，如果来源检查点进入维护保护，实际Run仍须失败，调用方应查询终态和错误；不得自动fresh/retrain。清单读取后或payload摘要读取后出现保护变化也拒绝，不新增训练轮次，原来源保留。本批3拒绝与1正常恢复的真实HTTP通过；正常对照从已完成第1epoch恢复交付，0新增epoch。45原回归通过，未加字段、未改变训练预算或恢复合同，不代表连续排他租约。

## FieldSurrogate候选的数据与配对评估保护（2026-12-06 D174）

继续沿用候选预检/提交、任务查询及模型下载接口，不新增字段。训练、retention_data、adaptation_data文件进入维护保护后，实际读取拒绝；后读角色不能掩盖先读角色的保护变化。准备阶段拒绝不新增训练轮次；训练完成后评估拒绝则任务失败、不交付成功模型，但保留已完成进度和部分产物，不自动fresh/retrain。本轮8真实HTTP与81原回归通过；不保证数据业务独立性或持续排他租约。

## FieldSurrogate候选的父来源读取保护（2026-12-06 D173）

继续使用POST /jobs/{job_id}/candidates及GET /jobs/{job_id}，不新增请求字段。预检或受理成功后，父配方、阶段、ONNX或原生快照目录进入保护状态，实际节点会失败，不开始候选训练或交付模型。快照读取中、后续新数据读取中发生的父保护变化也会再核对；本批6真实HTTP均0候选epoch，父/原数据保留。58原回归通过，未改冻结继承或strict retry，不代表数据/进度所有读者已完成。

## Joint候选评估的额外父读取保护（2026-12-06 D172）

沿用候选提交、任务/阶段查询与模型下载接口。即使前置父模型检查已通过，之后父阶段目录或ONNX目录进入维护保护，实际评估仍须拒绝，不能把已受理任务当成功交付。本轮2真实HTTP拒绝均保留完成的1epoch检查点及来源，不返回成功模型/评估摘要。89原回归通过，未改指标或恢复合同；不是所有专用读取器或连续租约资格。

## 分阶段时序候选的恢复进度读取保护（2026-12-06 D171）

沿用POST /jobs/{job_id}/retry/validate、POST /jobs/{job_id}/retry及GET /jobs/{job_id}，不新增参数。预检通过后若来源检查点进入维护保护，已受理的新Run仍会失败，不能因此自动fresh/retrain。本批3故障场景拒绝且0新增epoch，正常对照从完成的第1epoch恢复并交付、也不新增epoch；父和失败来源保留。仅分阶段候选加载显式启用本次守卫，不宣称其它所有模型或持续租约已经完成。

## 分阶段时序候选的上游与解码器读取保护（2026-12-06 D170）

沿用现有候选提交、任务/阶段查询及模型下载接口，不新增字段。上游投影/模型目录受保护时下游失败，不交付成功模型；解码器额外父ONNX读取前后同样检查。HTTP受理成功不代表执行成功，调用方须查询终态和错误，不自动重建训练。解码器拒绝时已有1epoch检查点/清单保留，不静默重训。3新真实HTTP＋13原回归通过；进度读取与连续协调仍待。

## 分阶段时序候选的父来源保护（2026-12-06 D169）

沿用`POST /jobs/{parent_id}/candidates`、`GET /jobs/{id}`及`GET /jobs/{id}/stages`。实际节点准备时检查父配方、阶段、快照和新数据；准备完成及节点正常返回后再核对已读路径。受理202不保证完成，任务可能返回`{"status":"failed"}`。

本批4个真实CPU/HTTP场景中，读前或新数据读取后发生保护变化的3例均无成功阶段、无候选epoch；完整epoch后变化的1例保留已成功POD阶段与训练进度，但LSTM阶段不标为成功、模型不可下载。前端应同时显示任务/阶段状态，不能由一个成功阶段推断整单成功，也不能自动从头训练。来源及已有检查点保留，原恢复接口合同不变。额外ONNX、上游与进度读者仍待核对，不授维护隔离/删除资格。

## 时序候选配对评估的跨数据保护（2026-12-06 D168）

Joint与`PODReducer → LSTMBlackbox → PODDecoder`候选继续使用`POST /jobs/{parent_id}/candidates`，请求的`assessment`仍包含`retention_data`和`adaptation_data`两份固定引用。两角色分别读完并不表示全次评估一直有效：返回配对报告前还会重验已读路径，后读角色期间先读目录出现维护保护时，任务失败而不是交付成功报告。

调用`GET /jobs/{id}`应以终态为准；本批两个故障场景均返回`{"status":"failed"}`，候选已完成1epoch但无成功模型交付，检查点、清单和来源字节保留。不要将失败解释为未训练或自动重训许可。请求/响应字段、评估公式和严格retry规则不变；其它额外模型读取及全生命周期连续协调未在本批完成，不授维护隔离删除权限。

## Joint恢复准备的来源副本保护（2026-12-06 D167）

沿用`POST /jobs/{id}/retry`及`GET /jobs/{id}`，无新字段。即使已通过恢复准入，运行准备阶段读取直接来源`status.json`、`order.json`前后仍核对维护保护，返回前重验；新Run受理202后可能失败，不自动从头训练。来源目录受保护或文件关闭后保护发生变化时，调用方应保留来源并处理失败，而非自行移除标记重试。

本批3项真实HTTP拒绝均观察到`{"status":"failed"}`、无新增epoch、无可下载模型，来源字节不变；另50项原回归通过。它不授予完整组合评估、持续使用租约或维护隔离/删除资格。

## Joint实际恢复节点读取保护（2026-12-06 D166）

沿用`POST /jobs/{id}/retry`与`GET /jobs/{id}`。即使恢复预检合格且提交返回202，实际节点启动时仍会重新检查直接失败来源的进度目录、清单和payload；出现维护保护变化时任务失败，不搜索祖先、不静默重新训练。清单或进度文件关闭后变化也需拒绝，不把读取前一次合格当永久许可。

新增3个真实HTTP场景中，查询任务得到`{"status":"failed"}`且无候选模型交付；来源文件保留。39原回归包括epoch/batch恢复和完整训练后不重复更新。接口字段不变，运行准备阶段来源副本及其它评估读取的保护仍待，不将本批解释为完整连续锁或维护删除授权。

## Joint执行期间父模型与数据读取保护（2026-12-06 D165）

沿用既有候选提交、`GET /jobs/{id}`和失败恢复接口，不新增请求/响应字段。提交返回202只表示受理：若实际执行子进程启动时父Run、原生模型、阶段、ONNX或新数据目录已受维护保护，任务会失败而不是继续训练；原生模型/数据文件关闭后才发生保护变化也会在本批对应边界拒绝。调用方应查询任务终态，不把202视为完成或自动改用fresh/retrain。

例如受理后查询`GET /jobs/{id}`，本批故障验收观察到`{"status":"failed"}`，无可下载候选模型且未产生候选epoch；原父模型、数据和证据保留。7个真实CPU/HTTP场景及126项相关回归通过。此说明仅覆盖共享Joint父读取及共享时序候选数据读取，不代表全部恢复payload、额外评估读取、完整训练期间连续锁或维护删除许可；其它窗口可能已产生训练进度，不应推断所有失败均0epoch。

## Joint嵌套恢复文件与阶段保护（2026-12-06 D164）

`POST /jobs/{id}/retry/validate`和`POST /jobs/{id}/retry`现在同样检查直接失败来源的嵌套`checkpoints/in_progress`，不只检查Run根。检查点读完后、父与来源重验完成后，还会重验已观察路径。`POST /jobs/{id}/restart/validate`和`POST /jobs/{id}/restart`在检查无进度及枚举阶段前核对目录，读完阶段后重验；不存在的进度/交付路径也不是永久豁免。

请求不加字段，仍按既有合同区分失败retry与显式`from_parent`重启。例如对受保护来源发送`POST /jobs/{failed_run}/retry/validate`、请求体`{}`，200响应片段为：

```json
{"eligible": false, "checkpoint_eligibility": "not_evaluated", "issues": [{"code": "JOINT_CANDIDATE_RETRY_INVALID", "description_zh": "Joint候选的权威父/订单、直接失败来源或完整epoch文件检查未通过；不会搜索祖先或静默从头训练。"}]}
```

此后提交retry仍409且不创建Run。restart沿原拒绝封装，不允许前后端移除标记、修改阶段文件或换新键绕过；应由维护者处理读取资格。7新真实HTTP＋63原回归通过，包括正常epoch/batch恢复及process重启；仍不代表worker全程持续保护或任意历史来源可恢复。

## Joint权威副本读取保护（2026-12-06 D163）

沿用`GET /jobs/{id}/candidate-parent-validation`、`POST /jobs/{id}/candidates/validate`、`POST /jobs/{id}/candidates`、`POST /jobs/{id}/retry/validate`及`POST /jobs/{id}/retry`，不加请求字段。服务对用于准入的订单/status磁盘副本在读前、读后及返回前核对维护边界；此共享检查也接入restart和执行前后。外部团队继续传Run ID及原业务参数，不能代写算法订单、副本、维护标记或会话。

预检用原`eligible=false`和`issues`表达拒绝，提交沿原409错误封装；不得把预检结果当永久通行凭据，也不能换幂等键静默重训。新增5真实HTTP用例验证父/配置预检与提交读前拒绝，以及thread/process候选真实导出失败后，原retry预检合格、目录转为不可核验后两个retry入口拒绝且无新增Run/副本读取。原有98回归通过；没有全量持续读取保护、受管子进程身份或生产部署批准。

## PINN候选前置配方读取（2026-12-06 D162）

预置/自定义LSTM＋固定PINN仍使用原候选提交、状态和恢复接口。真实worker在核对冻结物理配方时，对父任务及当前任务的`order.json`读前读后检查维护边界；读完父快照、安装父权重前再复核。目录在提交后失去读取资格时，任务失败且不进入候选epoch，不以“后续必然失败”为理由先读取受保护配方。外部后端继续引用任务ID，不直接修改或代写算法订单文件。

6项新增真实CPU/HTTP及18项原物理候选/恢复回归通过。没有新增前端参数或错误合同，既有物理方程/权重、训练轮数及严格恢复规则不变。此范围不包括Joint/Field专用权威读取或完整持续租约，不授隔离删除权限。

## 配对评估跨数据角色复核（2026-12-06 D161）

CNN/LSTM候选的两类评估数据分别读完不等于整次评估最终合格。返回评估报告前，算法会再次检查本次已读取的数据路径；如果后读数据期间，先读数据所在目录变得不可核验，任务仍应失败，不交付成功候选。沿用原`POST /jobs/{id}/candidates`和`GET /jobs/{id}`，没有新增请求字段、指标公式或自动重训行为。外部前后端按任务终态展示，不自行根据某个已完成评估角色判定候选可用。

本批2新真实CPU/HTTP、6原读取窗口、37原评估回归通过。普通候选的跨角色最终复核不是全部组合/Joint专用读者覆盖，也不构成连续文件锁；受管身份和清理许可仍按维护规范处理。CNN样本声明若实际读取训练数据，该路径同样纳入最终检查，但其专门跨角色故障未在本批独立验收。

## 候选运行期间的读取拒绝与进度保留（2026-12-06 D160）

入口保持不变。`POST /jobs/{id}/candidates`返回202不表示之后一直拥有读取许可：真实worker再次核对父快照，LSTM/CNN配对评估及CNN EWC读取各自的数据，并在最终ONNX读取前后复核。目录在启动后、训练epoch完成后或读取期间变得不可核验时，`GET /jobs/{id}`可以返回失败，例如响应节选`{"status":"failed","error":"ManagedStorageError: 维护任务卷或不可核验目录不能用于未登记推理；请使用独立交付副本及专用目录。"}`；这是共享读取守卫的现有提示，不表示任务已切换成推理。错误文字仅展示，不作为前后端分支条件；失败任务不能领取成功模型，原父模型及已有进度保留。

普通LSTM候选现在不在训练器返回时立即清除进度，以防后续导出/评估失败丢失证据。保留仅改变文件生命周期，不改变训练轮数、状态格式、epoch完成合同或严格恢复要求；“文件还在”不等于retry合格，也不保证任意失败阶段都能仅交付恢复。成功epoch候选暂时同样保留进度，后续由算法侧接受保护清理，外部团队不要自行删除或补写检查点。普通非候选新建训练策略不变。

本批17项新增真实CPU/HTTP及163项原回归通过，含异常检测/GNN/同网格组合共享快照的正常链路回归；不代表这些模型的全部专用读者已受保护。未覆盖连续文件租约、任意并发别名、全部组合/Joint/结构迁移前置读取或合法受管根的子进程身份传递；后续按当前队列推进，不新增用户可填的路径豁免字段。

## 候选提交与排队输入维护检查（2026-12-06 D159）

`POST /jobs/{id}/candidates`中`assessment.retention_data`、`assessment.adaptation_data`、`cnn_ewc.old_training_data`会映射到冻结配方的`parameters.incremental.assessment`及`parameters.incremental.ewc`，现与`data_bindings`一起检查，不能因它们不是图输入端口而绕过维护限制。只检查明确制品角色，不把任意模型参数字符串当文件路径。

提交前读取边界不可核验时沿用HTTP422/`PRODUCTION_ORDER_INVALID`，例如响应节选：`{"error":{"code":"PRODUCTION_ORDER_INVALID","message":"生产单校验失败","location":{"field":"recipe_snapshot"},"details":{"errors":["维护任务卷或不可核验目录不能作为未登记服务的读取来源；请使用独立副本。"]}}}`。不创建Run；父模型文件本身被拒绝时仍可能是既有409/`PARENT_ARTIFACT_INVALID`，二者不要混淆。提交后排队期间发生变化，`GET /jobs/{id}`返回`status=failed`及维护读取错误，训练前停止；这不是原202响应自动撤销。

普通`POST /jobs/{id}/retry/validate`仍返回200但`eligible=false`；对应retry返回409，不创建新Run、不静默重训。前后端展示实际错误，不自动换幂等键或删除来源。Linux新增12项真实CPU/HTTP覆盖LSTM/CNN-EWC正常对照、拒绝、队列及重开恢复；26项原回归通过。训练开始后的每次读取、Joint专用权威入口、持续租约及受管子进程正向链仍待，不授维护隔离或删除许可。

## 普通候选维护读取边界（2026-12-06 D158）

沿用`GET /jobs/{id}/candidate-parent-validation`、`POST /jobs/{id}/candidates/validate`和`POST /jobs/{id}/candidates`。普通父制品预检/提交检查父目录、配方、所需阶段清单、权重与ONNX的读取边界；配置预检还检查新数据、保留/适应评估数据及EWC旧训练引用。维护目录不可核验时，两个预检仍HTTP200但`eligible=false`、`observed_hashes={}`并给出`issues`；父制品提交拒绝为409/`PARENT_ARTIFACT_INVALID`，不新增Run。前端不能只凭HTTP200显示“可训练”，也不得删除来源来绕过检查。

父制品不可安全读取时，预检关键字段为`{"eligible":false,"observed_hashes":{},"issues":[{"code":"PARENT_ARTIFACT_INVALID","description_zh":"父任务配方或制品不可安全读取。"}]}`（响应节选）。新数据读取边界拒绝可为既有`CANDIDATE_VALIDATION_FAILED`；应展示实际`issues[].description_zh`，不要用错误码猜测可删除文件。已开始读验后出现维护标记亦不得返回合格观察。

这不是连续文件租约或恢复/隔离许可。配置预检新增一次有界父制品读取；原45秒限制仍约束数值子进程，不承诺整个HTTP请求的硬45秒时限。真实受管根的子进程身份传递尚未实现，Joint专用受理及实际训练阶段的评估/EWC读取仍在后续范围；本批不声明这些链完整可用。新增17项真实CPU/HTTP及95项原回归通过，SAC整树停止D157限制继续独立保留。

**2026-12-14 D157：** Linux CPU/thread 的 SAC 候选恢复现要求本次启动绑定的整树停止回执。旧直接进程凭据不足时预检拒绝、retry 返回 409；不据此推断可删除文件。见[准入范围与历史反例](SAC候选训练接入规划.md)。

## SAC候选持久监督与恢复绑定（2026-12-06 D155）

新SAC候选由服务端登记原启动/停止身份，retry必须核实来源及全恢复祖先；前后端不提供或修改凭据。无旧登记/损坏/未停止仍以`RECOVERY_STOP_UNVERIFIED`拒绝；模型父来源或恢复来源在登记事务前变化以`SAC_AUTHORITY_CHANGED`拒绝。合法来源形成新Run，完整进度不重训，同键重放不重复执行。已登记且所有记录进程停止后的恢复，与仅凭“重启失败”猜测停止不同；[准确范围、示例与未验证项](SAC候选训练接入规划.md#当前持久监督与恢复事务d1552026-12-06)。本批Linux93个不同用例通过（新增真实HTTP16），不视为任意训练中断或真实受管容器资格，公开请求/响应字段未新增。

## SAC候选失败重试的停止证明拒绝（2026-12-06）

沿用`POST /jobs/{id}/retry/validate`和`POST /jobs/{id}/retry`。直接来源或恢复祖先存在停止未证实的重启观察时，预检HTTP200但`eligible=false`且`issues[].code=RECOVERY_STOP_UNVERIFIED`；实际retry返回409、相同错误码，不登记新Run。已入队后出现该变化则目标失败、不继续恢复。前后端不能只看HTTP200，也不能自动降级为fresh/retrain。来源及检查点保留，见[SAC请求/响应示例及未验证边界](SAC候选训练接入规划.md#服务退出后的恢复拒绝d1542026-12-06)。这是负向准入修复，不是完整SAC持久停止证明或生产资格；公开字段未新增。

## ResNet-18 图片分类基准接入（0.1.18）

`ResNet18ImageClassifier` 是独立分类组件，不是 `CNNFieldEncoder` 的架构选项。后端按[完整订单生成与调用示例](../benchmark/cifar100/README.md#http-训练与下载linux-cpu-或单卡-cuda)绑定服务可读的本地 NPZ、固定版本及 SHA-256，依次调用整单预检、提交、任务查询、分类卡和 ONNX 下载。预检通过不创建 Run；下载只对成功 Run 提供。前端按分类卡展示 Top-1/Top-5 和逐类计数，不套用网格回归精度配置。Linux 本地支持 CPU 或单卡 CUDA，支持 fresh 和独立重新训练，ONNX 默认 CPU 回读；不支持 MinIO、断点续训或父权重，训练通过不等于业务发布批准。

## 同网格时序的输入/输出区别（2026-11-28）

同网格四角色发布及仅发布恢复已接通。维护者v3配置使用`execution_shape=same_grid_temporal_v1`，不是新的HTTP请求字段；只限预置CPU/fresh/ONNX，默认关闭。原解码器回执、原说明/订单/模型重验后进入发布事务；准备失败、连续多代发布失败恢复、预算/篡改/停止证明拒绝已具Linux CPU/HTTP证据。本机隔离MinIO已验原说明提交后撤权、失效权限409、新权限独立HTTP仅发布成功；后续已补该组合限定真实准备失败、单次服务退出及连续多代窗口，精确范围见[真实存储记录](真实存储准备失败验收-20261128.md)；不代表任意训练中断、宿主断电或生产资格。不把配置通过或本地说明存在显示为“已发布”。原请求/响应不变，内容合同见[同网格说明Schema](../contracts/temporal-field-inference-metadata-v1.schema.json)。

仍沿用生产预检、提交、任务查询和retry；前后端不得将三节点图标为单LSTM或FieldSurrogate。只有`publication.status=succeeded`及四个固定版本回执才表示存储交付成功，恢复新Run的`publication_only=true`且`source_run_id`不变；不等于精度或业务资产批准。请求端不添加密钥、发布角色或内部停止证明。完整命令、请求示例和职责见[同网格接入说明](对象存储接入方案与开发计划.md#同网格调用示例与职责)；公开状态仍v1、远端清单为v3，不新增HTTP接口。

## 当前S3输出与仅发布恢复（2026-11-27）

显式POD/GNN/PODDecoder已接通原执行推理说明及限定S3输出；独立维护者v2配置须选择`GNNTopologyModel`，CPU/fresh/ONNX、SAGE/GAT、可选既有固定场PINN，默认关闭。无新增业务或下载接口。它的`cond[batch,条件数]→field[batch,节点数*变量数]`无h/c、无输入归一化、无RBF空间提升，环/扇区索引不等于物理坐标；前后端不能套用固定FieldSurrogate的规则。四角色、固定版本读取与retry示例见[独立说明](对象存储接入方案与开发计划.md#显式场图限定输出接通默认关闭)。固定场和显式SAGE＋固定场PINN样例另有真实MinIO提交/撤权/仅发布恢复证据，不代表所有变体或生产批准。

维护者独立启用后，CPU/fresh/ONNX沿原生产预检、提交、查询和retry接口完成输出交付：v1为预置/受控自定义单LSTM，v2为预置固定FieldSurrogate（POD/LSTM/RBF）或上述限定显式场图。预置LSTM及两类场限定样例已有本机隔离MinIO证据；自定义LSTM等变体保留模拟输出CPU/HTTP范围，均不是生产批准。v3另支持预置POD→LSTM→PODDecoder同网格时序，v4另支持预置冻结CNN→预置LSTM；这两条CPU/fresh/ONNX路径须维护者独立启用且默认关闭。超出限定图或自定义变体仍须独立确认，不按目录production标志自动放行。请求不接受桶地址/密钥，输出配置不扩展输入权限。任务与订单查询的`publication`投影只返回固定版本回执、发布状态及最初`source_run_id`；内部意图、本地根路径和发布调用/祖先凭据不对外返回。

对符合仅发布恢复资格的失败Run，`POST /jobs/{id}/retry`仍创建新Run，但仅补发布，不重训/重导出/改卡/重新读取原数据；LSTM成功须模型、卡、清单全部回读并持久结算，固定FieldSurrogate另需`inference_metadata`，共四项回执。请求示例：`{"idempotency_key":"field-publish-02","reason":"仅补原场交付"}`；202后查询新ID，成功时`publication_only:true`，`source_run_id`仍为最初产物Run。新Run不复制本地模型或重建元数据，后端按固定版本引用读取，前端按原网格和变量顺序展示；存储成功与`acceptance.publishable`分开。只读`retry/validate`返回重验待执行，不登记停止事实。完整配置、字段和响应示例见[对象存储方案](对象存储接入方案与开发计划.md#当前服务接线默认关闭按组件限定)；字段类型见[源码生成参考](api/HTTP_API_REFERENCE.md)。没有新增业务HTTP接口。

## 当前同网格时序 S3 接入（2026-11-26）

预置POD→LSTM→PODDecoder的CPU/fresh/固定版本NPZ输入已接入现有预检、生产单提交、任务查询和retry；真实MinIO及独立HTTP通过，Windows/Linux同候选各35项通过并核对身份，工作区版本可按限定范围配置使用，非生产批准。限定条件、成功／拒绝响应和完整请求示例统一查[同网格时序S3接入验收](同网格时序S3接入验收-20261126.md)，不要据旧“全部关闭”记录或组件production状态推断可用性。没有新增HTTP接口或请求／响应字段；没有开放候选、GPU、任意组合或模型自动发布到S3。

以下阶段编号与失败记录是历史过程；当前开发队列以[推进计划](当前推进计划-20261124.md)为准。

**当前第二十片（2026-11-25，跨平台验收未通过）：**Windows100项通过/753.84秒；Linux98通过、2失败/1702.32秒。失败均为多代交付PODDecoder触发原30秒限制，涉及成功POD根的再次交付与旧两失败根第五代；名单一致、11文件摘要未变。优先复用失败合成祖先定位并优化校验/交付成本，保留祖先、最终重验及30秒限制，不重新训练。导入失败凭据仍待，公开时序S3保持关闭。 详见[当前计划](当前推进计划-20261124.md)；下文较早片次为历史候选。Linux TPE暂停、WIN01待审、FMU暂缓，不安装部署、打包推送或历史删除。

**当前第十七片（2026-11-25，限定分批验收完成）：**连续两代真实POD失败后，第三代原Run首次训练2轮并完成ONNX交付，祖先保留；读取期间旧清单变化或出现训练进度，新增全祖先末尾重验会拒绝。Windows/Linux基础106项分别377.68/815.93秒通过，补丁后同22项分别90.79/215.52秒通过；两批分别核对名单/摘要、无跳过，不冒称最终候选全量108项一次重跑。索引`.artifact-work/temporal-repeated-phase-candidate-20261125.json`保留原失败。下一片已复现多代未启动后已训练交付失败的混合链缺口，仍待修复；公开时序S3保持关闭。 证据和下一步见[当前计划](当前推进计划-20261124.md)；第十六片及以前为历史候选。Linux TPE暂停、WIN01待审、FMU暂缓，不安装部署、打包、推送或历史删除。

**当前第十六片（2026-11-25，限定验收完成）：**可信恢复观察提供直接父代POD/检查点字段的分离副本，manager带入原登记提案；原事务仍拒绝缺失/冲突，未启动阶段不造训练进度。Windows/Linux同78项均通过（353.94/750.16秒，各7项CUDA未选、无跳过），名单一致且4文件摘要未变；索引见`.artifact-work/temporal-retry-fields-candidate-20261125.json`。实际MinIO时序提交/重试仍待，不能把内部接线或门禁拒绝当作已开放。下一片连续两代真实POD发布失败反例已复现（单列1失败，不计本批78项），须补完整未启动祖先链。manager仍有7处既有导入格式问题，留P4处理。 证据与后续顺序见[当前计划](当前推进计划-20261124.md)；下文旧批次为历史。Linux TPE暂停、WIN01待审、FMU暂缓；任务/模型/证据/当前环境/旧两包保留，不安装部署打包推送或历史删除。

**当前第十五片（2026-11-25，限定分批验收完成）：**原 Run runner 已保留持久来源、真实启动及固定交付身份；最终写卡前后复验祖先、检查点和实际 ONNX。严格交付节点最多30秒，其它训练预算不变。首轮Linux62通过，Windows60通过/2项长路径失败；已复用现有路径规范化修复，最终Windows/Linux同136项专项通过（55.82/111.04秒），逐项名单一致、9文件摘要未变。原62项与补验136项分开记录，不宣称末轮全量62同候选重跑；中断及失败证据保留。

**公开时序 S3 仍关闭**，不新增 API/字段；样例仍按本地物化使用，不填写私有监督字段。接下来核对 manager/队列、连续失败及准备/导入窗口，再完成真实 MinIO 的预检、提交、retry/fresh 与 HTTP 验收；新数值适配的2MiB边界仍待。Linux TPE暂停、WIN01待审、FMU暂缓；保留任务、模型、环境、证据和旧两包，不安装部署、打包、推送或历史删除。 详见[当前计划](当前推进计划-20261124.md)。下文第十四片及更早“当前/尚待”是历史候选记录，以本段为准。

**最新进度（2026-11-25，P2-C7a第十四片，限定回归通过）：**严格同网格PODDecoder已绑定当前启动、已停止上游、完整检查点最佳权重和全部祖先，导出及写卡前后最终复验。冻结候选Windows73通过/546.26秒、Linux同73通过/1188.43秒，各8项CUDA未选、17条既有ONNX提示，用例一致、8文件摘要未变；包括重签模型、上游运行中、写卡/祖先变化及槽忙拒绝。Windows另分批取消1项、原30秒阻塞终止1项通过，Linux同两项通过/152.89秒；两项为矩阵外分批证据，不称末轮一次75项。**同网格时序S3仍关闭**：新适配2MiB边界未专项验收，整单runner来源传递已真红复现；还需限定交付节点预算、通用最终写卡复验及manager/真实MinIO/HTTP。73项不等于整仓或正式接入完成。实际证据及保留失败见[统一计划](当前推进计划-20261124.md)与[S3指南](S3生产输入接入指南.md)。Linux TPE暂停、WIN01待审、FMU暂缓；任务/模型/环境/证据/旧两包保留，不安装部署打包推送或历史删除。以下为前置记录。

**最新进度（2026-11-25，P2-C7a第十三片，限定验收完成）：**已接通“根POD失败/LSTM未启动→子Run首次训练→第三Run实际继承检查点”的混合祖先链。完整Run/停止链保留，根代无虚构检查点；首个有效POD作为基底起点，首次训练身份绑定失败阶段。只读观察、Run事务和派发核对全部来源，数值校验保持整链30秒及最终字节复验。Windows三代实际续训、登记/队列20项及数值边界8项均通过；首轮Windows283通过/1失败、Linux282通过/2失败；监督顺序及启动连接延迟关闭已修复，Linux原失败3项补验通过，修复后Windows156通过/755.32秒、Linux同156通过/1593.11秒，场景逐项一致、七文件摘要未变；首轮未受影响132项复用，不称最后一次全量重跑，见[统一计划](当前推进计划-20261124.md)与[S3指南](S3生产输入接入指南.md)。**同网格时序S3仍关闭**；PODDecoder/交付、连续未启动阶段、准备/导入失败、manager/runner与真实MinIO/HTTP仍待，不能当作生产资格。P3/P4继续，Linux TPE暂停、WIN01待审、FMU暂缓；保留任务/模型/环境/证据/旧两包，不安装、部署、打包、推送或历史删除。下文旧“当前”为历史。

**最新进度（2026-11-25，P2-C7a第十二片，限定验收完成）：**已把失败根Run的未启动观察接到CPU/thread实际POD与首次LSTM节点执行。父进程准备和真实子进程分别核验当前调用、直接来源、请求及订单身份；新检查点保存`source_pretraining`，不清空来源伪装fresh。来源变化或残片拒绝，提交一轮检查点后来源变化会保留部分进度但不生成成功模型。Windows及Linux同213项CPU受影响回归均通过（534.35秒/1017.97秒），7项真正CUDA未纳入，各30条既有ONNX提示；API快照1项通过，具体以[统一计划](当前推进计划-20261124.md)及[S3指南](S3生产输入接入指南.md)为准。**这不是多代混合阶段或完整交付资格，同网格时序S3仍关闭。**下一步贯通完整阶段祖先、PODDecoder/交付及准备/导入失败，再接manager/runner与真实S3/HTTP/MinIO。Linux TPE暂停、WIN01待审、FMU暂缓；任务/模型/环境/证据/旧两包保留，不安装、部署、打包、推送或历史删除。下文旧“当前”为历史。

**当前P2-C6d第二片（2026-11-25）：**独立RBFLifter已接通受控S3五数组float32 NPZ、CPU/fresh/ONNX与同宿主thread严格完整阶段retry。逐代停止/Run事务/来源观察、排队复验及执行传递贯通；真实MinIO第三代网络HTTP恢复与显式fresh通过，不重新拟合恢复来源、不覆盖模型。数值校验合并为有界隔离批次，同次受理仅复用精确字节身份的数值观察，仍复验全部文件/Run/停止证据；未放宽超时。详细合同、实际结果和保留的超时/坏归档红测见[S3指南](S3生产输入接入指南.md)。按[统一计划](当前推进计划-20261124.md)继续其余组合/候选/搜索S3、P3发布和P4。主进程硬退出、任意深度、跨宿主/GPU及生产资格未据此开放；原病态状态严格拒绝。Linux TPE暂停、WIN01待审、FMU暂缓；任务/模型/证据/旧两包保留，不安装、打包、部署、推送或历史删除。以下旧“当前”为历史记录。

**当前P2-C4c（2026-11-25）：**PODIdentification固定基底＋多轨迹S3输入已接通，3至32个专用NPZ端口，CPU/runtime_policy/bundle；保留组互斥、重复轨迹、形状与数值检查，执行最小二乘辨识，不重新拟合基底、不使用epoch优化器。双平台专项、真实MinIO/独立HTTP和回归见[S3指南](S3生产输入接入指南.md)。内部v4绑定不改旧v1/v2/v3。S3辨识严格retry尚未接通，明确POD_IDENTIFICATION_RECOVERY_NOT_READY拒绝，不照搬本地重新辨识；下一片按[统一计划](当前推进计划-20261124.md)补独立完成阶段/拟合状态与专用停止、祖先事务及导入校验。PODProjection已验严格复用范围保持；其余P2、P3发布、P4和生产资格仍未完成。Linux TPE暂停、WIN01待审、FMU暂缓；任务模型、旧两包和失败证据保留，不安装、打包、部署、推送或历史删除。下文旧“下一片”仅为历史。

**当前P2-C1：**预置Transformer异常检测的`window-anomaly-v1`四数组NPZ可作为受控S3输入；仍使用原生产预检/提交/查询/retry/retrain。S3显式retry新增服务端严格来源约束，坏检查点不回退全局来源或从头训练；不改变普通本地任务策略。Windows/Linux各21项专项及真实MinIO/独立HTTP已验，完整请求与边界见[S3指南](S3生产输入接入指南.md)。自定义/候选/搜索仍未开放，以下P2-B2等为前批记录。

**当前P2-B2：**预置POD→GNN→PODDecoder及可选固定场PINN已接入S3；两个外部端口须共享同一完整`annulus-field-pairs-v1`引用，服务逐端口保存v2来源，原单输入v1不变。沿用预检/提交/查询/retry/retrain；新训练、阶段复用及严格epoch恢复、fresh重训已有Windows/Linux及隔离MinIO/网络HTTP限定证据。完整调用与内部字段说明见[S3指南](S3生产输入接入指南.md)。不允许任意多文件/拓扑、派生组件或候选；以下P2-B1/A2段落为历史范围。

**当前P2-B1：**S3输入已扩展到固定`FieldSurrogate`的`surrogate.training_data`五数组NPZ，沿用现有预检/提交/查询/retry/retrain；Windows/Linux及真实MinIO/独立HTTP新训练、严格epoch恢复、原配置fresh重训已验。数据引用应声明`metadata.contract_id:"temporal-field-surrogate-v1"`，前端同时检查`valid`与`submission_ready`，不能将缺合同的未就绪报告当成完整预检通过。完整示例/证据见[S3指南](S3生产输入接入指南.md)。这是固定执行器，不是显式多输入组件组合；后者下一片实现，GPU及生产资格未开放。下文P2-A2“其它模型未开放”按本段的限定增量更新。

**2026-11-24 P2-A2更新：**[S3输入指南](S3生产输入接入指南.md)已包含预置二维和受控自定义一/二/三维CNN/NPZ的调用示例；新训练、原配置fresh重训、严格epoch恢复已完成限定Windows/Linux及逐维度真实MinIO验收。沿用现有预检、提交、查询、retry/retrain，不新增HTTP字段；202仅为受理，前端仍须看预检`valid`和Run终态。重复提交需显式幂等键；自定义结构摘要与对象摘要分别核对。其它模型/多输入、S3候选/搜索/控制计划、远程检查点与生产资格尚未开放。下文“限定LSTM”和“Linux/真实MinIO待验”为历史范围，各模型的故障窗口仍以独立记录为准。

2026-11-24当前：[S3生产输入](S3生产输入接入指南.md)沿用`POST /production-orders/validate`、`POST /production-orders`、`GET /jobs/{id}`和订单查询。维护者显式配置且提前物化后，现有ArtifactRef可携带受审固定S3 URI；限定预置LSTM/CPU/ONNX，默认不启用。预检不下载，提交/执行再次核验；原来源与副本映射由服务写入订单/Run事务，客户端不能提交内部凭据或连接密钥。`S3_INPUT_NOT_READY`须交维护者核查；同键变更来源返回`ORDER_CONFLICT`。此类订单可经原retry入口按可信停止证明、祖先事务和严格检查点恢复；或经原retrain入口按原配置显式fresh重训，不能静默改成本地引用或重训。202仅表示受理；本批Windows证据不代表Linux、真实MinIO恢复或生产部署资格，详见[S3严格恢复](S3严格恢复验收.md)。以下2026-11-21草案状态保留历史，不覆盖当前入口。

跨运行时补充（2026-11-22）：同宿主最小LSTM已验Torch2.4.1→2.15在训练前严格拒绝，见[验收记录](跨版本严格恢复验收记录.json)。`POST /jobs/{id}/retry/validate`请求`{}`可返回200、`eligible:true`，但`pending_checks`仍含`runtime_compatibility`；随后`POST /jobs/{id}/retry`请求`{"idempotency_key":"migration-check-001"}`返回202仅代表新Run受理。继续查询`GET /jobs/{new_id}`，本批实际终态为`failed`，错误文本包含`required resume rejected: checkpoint_state_invalid`，模型下载返回409。前端以状态展示失败和来源，错误文本供诊断，不把文案匹配作为自动迁移逻辑；后端不得自动fresh/retrain、改权重或补来源字段。重复同一幂等请求返回原新Run。HTTP Schema不变，停止证明仍由服务端核对，不能因换Python或上传S3就获得恢复许可。其它模型、跨宿主、GPU迁移不由本批放行。

对象存储说明（2026-11-21）：[引用合同](../contracts/object-storage-reference.draft.schema.json)仍是草案，现有接口不接受该对象，也不会自动下载S3 URI；不要把草案嵌入metadata绕过准入。正式适配与预检验收后才统一更新API。后端仅传受授权的固定对象身份，不传密钥或任意endpoint；算法持久状态及恢复授权不转交MinIO，见[接入计划](对象存储接入方案与开发计划.md)。

2026-11-21当前增量：[成功导出后退出接管](LinuxTPE成功导出后退出接管验收记录.json)的闭合与副本修复已完成限定验收：4项子Run CPU／HTTP通过，4项旧根Run按原身份复用并核对。GET /jobs/{job_id}以数据库已提交状态为准；旧状态文件只能在原闭合、停止证明、完整祖先、累计费用及产物重验后修复。导出成功不等于Run交付成功，内部exported账单不构成发布或重试许可。公开Linux提交／retry继续关闭，不新增业务接口；本阶段后按用户要求暂停自动推进。

本轮重启接入示例：调用 `GET /jobs/{job_id}`，成功导出后、发布前原服务退出的来源在证明核验和闭合后返回 `status: "failed"`；其服务端内部导出终态与监督账单仍为 `phase: "exported"`，不能改写为早前“导出被中断”场景的 `interrupted`。这里的阶段字段是内部证据说明，不是新增HTTP响应字段；导出成功不等于整个Run交付成功。若失败已入库而状态副本未同步，只有原闭合、停止证明、完整祖先、费用、产物和旧副本摘要均符合时，由服务内部同步，无需客户端调用新接口；不足时保留原状。发送 `POST /cnn/tpe/jobs/{job_id}/retry`、请求体 `{"idempotency_key":"export-replica-01"}`，本批有效失败来源仍返回503 `TPE_RUNTIME_UNAVAILABLE`，不派发新Run。既有取消来源仍返回409 `TPE_RETRY_NOT_AVAILABLE`，不代表本批迟到取消已完整闭合；前后端不能上传停止凭据、重置预算或把拒绝自动转成从头训练。

Linux 单目标 TPE 当前内部增量：[导出取消](LinuxTPE监督选择后导出取消验收记录.json)及[发布凭据提交前取消](LinuxTPE发布凭据前取消验收记录.json)的根／训练子Run检查分别通过；后者保留已写文件，但模型／模型卡读取仍返回409，文件存在不等于成功交付。取消后保留已消耗费用、原轮数与部分产物；`GET /jobs/{job_id}`返回`status: "canceled"`。对该来源调用`POST /cnn/tpe/jobs/{job_id}/retry`，请求`{"idempotency_key":"retry-canceled-01"}`，返回409且`error.code`为`TPE_RETRY_NOT_AVAILABLE`，不登记新Run。取消来源拒绝先于平台门禁，不能笼统当作503。其它符合来源条件的公开Linux提交／重试仍受未开放门禁限制；状态查询、原型操作或本批私有取消链均不构成执行许可。

既有[导出失败仅交付恢复](LinuxTPE监督选择后导出失败恢复验收记录.json)保留原身份。前后端不得上传或替换停止凭据／预算，不把取消改写成失败来重试，也不得自动改用从头训练。发布其余窗口／阶段间隙取消、退出、预算、默认调度及正式公开准入仍需独立验收，HTTP Schema未改。

P1操作样例入口（2026-11-12）：[六类操作指南](../sample_data/WORKFLOWS.md)及准备器生成的`operation_workflows.json`串联已有API；没有新增请求字段或恢复许可。CNN/Field候选请求必须引用本服务真实成功父Run，先预检再提交；导入旧样例须重准备本机URI。机器操作列表不是自动执行授权，完成点仅交付也不是客户端跳过训练开关。

维护者计划停机后的恢复仍沿用 `POST /jobs/{job_id}/retry/validate` 和 `POST /jobs/{job_id}/retry`，不新增业务HTTP接口，也不接受前后端上传停止证明。限定范围、请求示例及 `RECOVERY_STOP_UNVERIFIED` 处理见[维护者宿主监督规范](../deployment/docker/MAINTAINER_SUPERVISOR.md)；受管任务目录须使用维护者入口，旧非受管目录策略不变。实际放行范围以当前验收台账为准，不由原型或旧镜像推导。

DELIV-07当前增量（2026-11-12）：普通GPU训练已复用CPU持久启动/停止证明，默认服务恢复时核对来源及祖先；API字段不变。
先POST `/jobs/{job_id}/retry/validate`（`{}`），检查eligible、issues和pending_checks；再显式POST `/jobs/{job_id}/retry`，202只表示受理。
停止证明不足返回409 `RECOVERY_STOP_UNVERIFIED`，排队后仍重验，不补造旧GPU凭据、不自动改为fresh或从头训练。
详见[GPU持久监督与恢复接入说明](GPU持久监督与恢复接入说明.md)及[当前镜像交付](../deployment/docker/README.md)。
已验同一可信OS/容器作用域内服务进程退出，不代表跨容器、宿主或系统重启后恢复；旧镜像不自动更新，Python3.8保留，FMU暂缓。

SAFE-02B当前工作区增量：GET `/jobs/{job_id}/references`报告1.1，补引用方已提交状态、7个已知字段及有界间接链；POST `/jobs/{job_id}/cnn-temporal-cleanup/preview`补可空retention_plan，只分类保留、无执行授权。观察变化或权威记录缺失时不生成计划；即使scanned/files_verified仍blocked、cleanup_allowed=false、observations_atomic=false。前后端需接纳新scope与可空字段，不显示删除按钮。详见[引用接口](Run反向引用盘点接入说明.md)、[清理预演](CNN-LSTM只读清理预演说明.md)及[计划首节](算法服务演进计划.md)。完整并发围栏/隔离执行未实现，WIN01待审、FMU暂缓，旧归档不回写。

历史候选核对（CLOSE239，2026-11-11）：合同原92项含复用2项，新增90项双平台通过。成功下载的二进制媒体类型与失败JSON分开；任务成功、数值验收、制品可下载和外部发布是四个判断。不得把失败Run的部分产物当成功模型公开。该批算法与CLOSE192冻结wheel一致，未新增API；这不是当前增量源码的身份声明。WIN01仍待审、FMU暂缓。历史通过数不迁移，当前证据与限制见[演进计划首节](算法服务演进计划.md)。

## 接入状态判定：执行、验收、下载、发布分别处理

| 判断 | 读取与处理 | 不能推断 |
| --- | --- | --- |
| 执行状态 | `GET /jobs/{job_id}`；pending/running/canceling继续等待终态 | HTTP 200 不等于训练成功，canceling不等于已停止 |
| 数值验收 | 模型卡及任务返回的验收结果；区分passed/failed/error/not_requested | succeeded不等于验收达标，空规则不是默认达标 |
| 制品下载 | 根据交付格式使用`/model`或`/bundle`，检查HTTP与Content-Type | succeeded不保证所有格式都有文件；失败Run的部分产物不公开下载 |
| 业务发布 | 外部平台执行业务审批和适用场景确认 | 算法publishable只表达本次验收判断，不等于平台已批准上线 |

外部后端代理API并保存业务关联、授权和明确重试意图；前端分别展示上述状态，错误按`error.code`分支。数据方负责真实列含义、单位、工况独立性及版本摘要，不能以合成测试通过代替真实数据验收。算法内部订单/Run、来源证明与制品校验仍由算法服务维护，不由外部业务数据库替代。

最小只读查询示例（JOB_ID替换为真实任务，不触发重训或恢复）：

```bash
curl -i "${BASE_URL}/jobs/${JOB_ID}"
curl -i "${BASE_URL}/jobs/${JOB_ID}/card"
```

`GET /jobs/{job_id}/model`成功为`application/octet-stream`，`/bundle`成功为`application/zip`；不存在或不可下载时仍是JSON错误。客户端不要将409错误体按扩展名保存后当模型加载；下载失败也不应自动调用`retry`或`retrain`。FMU入口存在不代表本轮离线包已获放行。

### LSTM导出、评估与参数唯一来源（2026-11-10复核）

- 单步ONNX：`x_t/y_t`的batch轴为0，各层`h/c`为`[1,batch,hidden_dim]`，batch轴为1。训练batch_size不能作为推理batch限制；具体HTTP/gRPC会话能力仍按其合同，不因文件支持多batch而自动扩大。
- 当前评估采用`regression-evaluation-v2`：逐变量读取`evaluation.per_variable.F.rmse`等；原量纲汇总移到`evaluation.diagnostics.raw_aggregate`，其`acceptance_eligible=false`，不得当综合精度或验收阈值。`summary.r2/mape`是等权宏平均，不是业务综合评分；退化目标还必须检查`metric_validity`。
- 训练参数只提交到`recipe_snapshot.nodes[].parameters`，例如`{"batch_size":4,"epochs":2}`。不提交顶层或内部runtime的`overrides`；生产提交/统一预检、失败retry/retry预检均拒绝该字段（HTTP 422），包括空对象、null、false、0和空字符串，不创建Run。公共节点runtime校验及分发在缓存/执行之前拒绝旧字段，CNN、LSTM、Transformer/搜索和模态执行器也保留直接调用防护。不可恢复旧覆盖优先级来兼容调用。
- `POST /jobs/{id}/retry`与`POST /jobs/{id}/retry/validate`只接受`{"idempotency_key":"retry-001","reason":"继续原计划"}`两项字段；额外字段全部拒绝，不再静默忽略。需要改变训练参数时使用新生产单或明确的retrain合同，不能借retry改参数。
- 历史Run保持原始证据。`minimal-lstm-blackbox-j/4089ec9d5660`的原配方batch_size=4、旧运行overrides=1，模型卡training记录1；这是历史请求/有效配置差异，不是推理batch=1的原因。前端不得合并这两个字段为同一值；后端不得改旧订单、模型卡或摘要伪装为当前合同。复用配置应明确创建新单，旧模型的重新导出/重新评估须生成独立交付及来源记录，不就地覆盖旧产物。

## P0-1：指标有效性与验收门禁（2026-11-10，已纳入CLOSE192）

新计算的回归报告在`evaluation.metric_validity`提供`regression-metric-validity-v1`证据。它与数值指标分开，**由算法根据本批真值生成，不接受前后端自行声明**。请求入口和验收阈值结构不变；`GET /capabilities/acceptance-metrics`新增`requires_metric_validity`及`description_zh`，R²、MAPE及`holdout_field_r2`要求有效性证据。

| 字段 | 类型/含义 |
| --- | --- |
| `metric_validity.per_variable.<变量>.sample_count` | 正整数，实际参与该变量计算的观测数；可包含窗口时刻、空间点，不等于独立工况数 |
| `zero_target_count` | 非负整数，精确零真值数量，不按小量纲阈值排除非零真值 |
| `target_constant` | 布尔值，全部真值是否相等；流式计算使用全局极值，避免浮点中心矩把常量误认成非恒定 |
| `target_variation_positive` | 布尔值，实际计算的中心平方和是否大于零；数值无法分辨的变差不能靠epsilon补成有效R² |
| `metrics.<指标>.valid/reason` | 有效性及原因；有效时reason为null。保留诊断数值不等于该指标可验收 |
| `metric_validity.summary.r2/mape` | 含valid、reason、invalid_variables；所有组成变量均有效才允许宏平均参与验收，不静默删除无效变量重新平均 |

R²：少于2个观测、常量目标、变差无法分辨时不可验收。MAPE：只要含零真值就不可验收；任意非零小量纲仍按实际值计算。RMSE/MAE/最大误差的逐变量规则不变，异常检测、策略收益及其它指标保留既有合同，不套用回归证据规则。

例如常量目标的R²诊断值仍可能为1，但新验收结果为以下字段节选：

```json
{
  "status": "error",
  "publishable": false,
  "criteria": [{
    "criterion_id": "r2-quality",
    "metric": "r2",
    "actual": 1.0,
    "passed": false,
    "reason": "metric_invalid_constituent"
  }]
}
```

前端根据`metric_validity.summary.r2.invalid_variables`定位变量，再查看其`metrics.r2.reason`（如`constant_target`），展示“指标不适用于该批样本”，不要显示为已达到精度要求。`insufficient_samples`、`zero_targets`、`target_variation_unresolved`同理；`metric_validity_missing/invalid`表示证据缺失或不一致。新增原因代码均属于原`reason`字符串字段。

必需指标不可用：`acceptance.status=error`、`publishable=false`。有效但未达阈值：`status=failed`。仅可选指标不可用：记`optional_warning_count`，不阻断其它全部通过的必需项。训练成功与验收通过是两个维度；指标无效不会把已成功训练的Run改成训练失败。后端读取`GET /jobs/{id}`的`acceptance_status`和模型卡`acceptance`，不能只看Run的`succeeded`决定发布。

数值与有效性必须来自同一评估报告；有模型卡时不回退到运行摘要、`extra`或诊断区中的高分。缺证据的历史报告可原样读取，但不得据此重新判定R²/MAPE合格；本批不补造证据、不重算或改写历史卡片及其既有验收记录。复用旧交付物进行新的验收时，证据缺失会明确拒绝，需要基于可信原数据另行评估，不能只填一个valid=true。已有制品身份、摘要与来源校验仍必需，本字段不是签名或原数据真实性证明。

有效性仅用于评估报告，不写入训练恢复检查点的`best_metrics`；优化器、历史指标数值、选优和恢复状态结构保持不变。

## 回归指标与有状态 ONNX 修正（2026-11-10，CLOSE192本地候选，未发布）

新生成的回归模型卡 `GET /jobs/{job_id}/card` 使用 `evaluation.metric_contract="regression-evaluation-v2"`。不修改已有 Run、模型卡、来源摘要或 ONNX；无此标记的历史报告保留旧计算结果，不能视为已按新公式重算。算法版本号不代替交付摘要。旧 `summary.rmse/mae/max_error` 等读取方须调整；模型卡顶层 `schema_version` 不变，评估子合同单独标识。

```json
{
  "evaluation": {
    "metric_contract": "regression-evaluation-v2",
    "summary": {"r2": -0.5, "mape": 0.3611111111111111},
    "per_variable": {
      "F": {"r2": -0.5, "rmse": 1.0, "mae": 1.0, "mape": 0.3611111111111111, "max_error": 1.0},
      "SFC": {"r2": -0.5, "rmse": 0.000000001, "mae": 0.000000001, "mape": 0.3611111111111111, "max_error": 0.000000001}
    },
    "diagnostics": {
      "raw_aggregate": {"rmse": 0.5000000005, "mae": 0.5000000005, "max_error": 1.0},
      "acceptance_eligible": false,
      "description_zh": "原始量纲汇总仅用于诊断，不是综合精度。"
    }
  }
}
```

以上为字段节选，实际还返回 `metric_policy` 和执行器已有来源、样本数等信息。

| 字段/规则 | 后端与前端要求 |
| --- | --- |
| `evaluation.per_variable.<变量名>` | 精度展示和验收的主入口，关联订单/数据契约声明的物理单位；不可把 F、SFC、T4 的原始误差直接平均为总分 |
| `evaluation.summary.r2/mape` | 仅逐输出等权平均，不代表业务综合合格；MAPE 为比例，展示百分数时乘 100 |
| `evaluation.diagnostics.raw_aggregate` | 原 `rmse/mae/mse/max_error/max_abs_error/relative_l2` 等原始汇总（按执行器可用字段），只在诊断详情展示，不作跨变量精度验收；没有逐变量语义的整体 R²/MAPE 也置于此区 |
| `GET /jobs/{id}.summary`、阶段 `metrics`、训练日志 | 运行诊断/内部恢复与候选比较证据，保留既有数值结构，不是新模型卡的精度展示协议；不要从这里抄一个 RMSE 当综合评分 |
| 数据与单位 | 外部后端负责可靠的数据版本、变量名称/单位及工况划分；算法服务负责按已绑定样本计算，不推定业务测试独立性 |

R² 使用双精度 `1-SSE/SST`，分母不再加入固定 epsilon、不用相关系数平方替代。少于两个观测返回诊断约定 0；常量真值精确预测为 1，否则 0，这些不是数学上已定义的 R²。模型卡 MAPE 对非零真值直接除以绝对值；仅精确零真值用 `1e-8` 保持有限诊断值，含零真值 MAPE 不用于标准精度验收。Benchmark 公共接口更严格：R² 拒绝常量/单观测；相对误差拒绝零真值，但允许任意非零小量纲，MAPE 返回百分数而非比例。

单步 LSTM ONNX：`x_t=[batch,input_dim]`、`y_t=[batch,output_dim]`；每层 `h_i/c_i/h_i_new/c_i_new=[1,batch,hidden_i]`。输入/输出 batch 轴为 0，状态 batch 轴为 1；`batch_first` 不改变状态布局。归一化与反归一化内嵌模型，不在调用方重复处理。推理 batch 与训练 `batch_size` 无直接等价关系。固定 FieldSurrogate 单步导出仍为原有 batch=1 合同，本次不擅自升级其批推理能力；其它无外露状态的 CNN/GNN/RBF/时序组合按各自输入第 0 轴批量合同运行。

本次不改变 loss、优化器、选优策略、已有权重或数据划分，也不以修正指标来声称模型精度改善。原最小 LSTM 样例 SFC 的重算 R² 约为 **-7.9311**（不是旧卡 0.9823）；F/T4 的差效果仍需独立数据/训练质量工作。新指标会影响以这些指标为依据的业务判断，后端不得自动沿用旧“合格”状态。

训练入口的简明调用与前后端分工见[模型生成与训练五种形式接入规范](模型生成与训练五种形式接入规范.md)；详细字段仍以本规范及运行时 OpenAPI 为准。

历史冻结台账的当前候选标识：`close192-20261110`，不是 12 月工作区的发布身份。算法版本号仍为0.1.16，不能仅凭版本号识别内容；候选摘要、逐域结论及未验项以[冻结验收范围](当前版本验收范围.json)、[交付基线](项目当前状态与交付基线.md)和[开发计划](算法服务演进计划.md)为准。历史批次通过数不迁移为当前资格，Linux单平台观察不等于双平台通过；当前不安装、不部署、不放行含FMU的离线包。

普通CNN显式失败retry：只恢复本次声明来源；检查点缺失、损坏或身份不符时拒绝，不自动从零训练或替换为其它索引进度。要从头训练，须由调用方明确选择fresh/retrain；普通新订单未指定来源时原有runtime_policy不变。接口请求字段不变，202仍只是受理，后端必须读取新Run终态及错误；前端分别展示来源、恢复起点和执行结果，不自动新建订单绕过拒绝。

CLOSE192包含独立预置/自定义LSTM普通及候选的严格显式retry：直接来源缺失、损坏、身份/数据不符或状态无法安装即拒绝，不回退从头或重新从父权重开始，不使用其它订单epoch替代。无来源的新建普通订单策略不变，固定PINN及batch继续遵循原精确状态合同；此规则不把普通epoch升级为随机轨迹保证。调用示例及新建候选/重新训练的区别见[LSTM候选指南](LSTM候选模型接入说明.md)与[快照恢复边界](LSTM原生训练快照说明.md)。限定CPU验收结果见当前范围，不能把接口声明当具体来源合格证明。

2026-11-10补充（CLOSE169-LSTM02，已纳入CLOSE192并完成限定复验）：LSTM显式epoch重试还会在加载前拒绝NaN/Inf、类型不符及不一致的优化器、调度和选优状态；文件摘要匹配不能代替数值校验。接口路径、请求/响应Schema未变；`POST /jobs/{id}/retry`的202仍只是受理，新Run可在执行校验后失败，错误消息包含`required resume rejected: checkpoint_state_invalid`。前后端保留失败和来源，不自动改成重训；实际调用示例见上述快照指南。原各158项工作区修复记录单独保留；当前冻结包的深层状态32项、严格HTTP48项及声明/派发10项双平台通过，不代表当前部署或整个LSTM域已验收。

FieldSurrogate及其它组合恢复按各自合同执行，不将CNN规则机械推广为所有组件相同的阶段复用方式。普通FieldSurrogate坏源拒绝且不借用其它任务；内部装配一致性核对不是零拟合交付，`checkpoint-validation`的files_verified不代表完整恢复资格。来源证据、祖先关系、累计预算和部分产物必须保留，不重新训练历史Run；[详细范围及示例](FieldSurrogate候选模型开发分解.md)。

来源/图预检保留原POST路径、请求/响应、错误码和45秒监督期限，不承诺HTTP端到端恰好45秒。Windows所属进程树与Linux直接子进程范围不能混读；检查进程停止不代表旧训练Run停止，也不产生恢复或清理许可。后端检查valid/error_items并保留错误，不补造来源、摘要或停止凭据；[只读来源与制品边界](CNN-LSTM制品保留与安全清理规范.md)。

Linux gRPC约束仍适用：独立服务及验收入口在初始化前显式设置`GRPC_ENABLE_FORK_SUPPORT=0`；冲突配置或已导入gRPC时拒绝，SDK导入不改宿主环境。子进程仅支持spawn或fork后立即exec；外部后端负责宿主启动顺序、单活持久目录及安全网关，这不开放Linux TPE执行。[启动与会话恢复说明](../dsnnml/inference/README.md#linux-启动约束2026-10-30)。

Shape入口选择见[架构能力对照](模型架构设计能力对照.md#0-当前shape覆盖矩阵graph-03收尾2026-10-25)：单模型走`/model-architectures/infer-shapes`，实际固定组合/模板/约束走`/model-graphs/infer-shapes`，完整生产单走`/production-orders/validate`。前两者是声明尺寸的纯解释，后一者会检查真实数据/受控来源；不能互相当作生产权限证明。API当前134操作/252Schema；ResNet-18 复用单模型与整单预检接口，不新增路由。

更新：2026-11-03。对象：外部后端、前端、数据工程和联调测试。

当前实现口径：统一预检、GRAPH-03、固定CNN→保存LSTM及双目标TPE公开受理/恢复已有实现。实现存在不等于当前候选的全部必要验收完成，也不代表任意组合、GPU、生产SLA或业务发布批准。各域以当前验收范围为准；旧阶段记录集中在文末附录，不用于决定接入按钮或权限。

DSNNML 是独立算法服务，不是业务平台。本文说明如何调用；[完整 HTTP 索引](api/HTTP_API_REFERENCE.md)列出全部注册方法、路径、请求/响应字段、限制和逐接口 curl 模板；[OpenAPI 快照](api/openapi.json)供离线查阅。上线接入时必须再读取目标环境的 `/openapi.json` 和能力目录，不能用开发工作区快照代表已部署版本。

## 1. 接口与职责边界

| 接口面 | 面向谁 | 负责什么 | 不负责什么 |
|---|---|---|---|
| 算法 HTTP | 外部后端调用，前端经业务后端访问 | 能力发现、结构与图校验、数据预检、订单/Run、训练/恢复、评估、下载、受控分析；显式启用时按合同发布指定产物 | 用户登录、租户权限、业务资产库、审批、任意文件上传或管理存储服务 |
| 推理 gRPC / Python SDK | 受信运行时、仿真集成方 | 已加载模型推理、会话、受控切换/回退、显式配置的算法注册/双轨持久模式 | 任意 ONNX 训练、业务发布审批、业务模型资产库 |
| 内部远程执行协议 | 算法维护者及受信 Worker | 节点派发、执行证据、资源和进程管理 | 前端或业务后端的通用任务接口 |
| 参考原型 / 手册 | 产品、外部前后端与用户 | 说明操作意图和交互 | 正式页面工程、能力已实现的证明 |

外部后端负责认证授权、业务映射、数据物化和网关；算法维护内部订单、Run、阶段清单、恢复凭据及累计预算。禁止外部团队直接读写算法 SQLite、修改任务目录或伪造 Run 终态。`created_by` 是审计文本，不是认证凭据。

完整可分配任务见[外部团队任务与验收清单](外部团队任务与验收清单.md)。

## 2. 调用前必须知道的规则

- HTTP 示例使用 `BASE_URL`（如本机已运行服务的 `http://127.0.0.1:8000`），JSON 为 UTF-8。本文不自动启动服务。
- 字段类型、必填、默认值、枚举、数值范围见运行环境 OpenAPI；组件嵌套参数见 `parameter_schema`。`description_zh` 是组件参数目录的中文解释；普通 HTTP Schema 通常使用 `description`，不要要求所有响应都具有同名中文字段。
- 对象和数组保持 JSON 原类型，不把 `parameters`、`node_contracts` 或整个请求序列化为字符串。
- `200` 只代表请求处理成功；图/数据/候选校验还必须读取 `valid`、错误、警告和适用能力。`202` 代表已受理或幂等重放，不代表训练成功。
- 结构校验、数据预检、生产准入、运行完成、算法验收、业务批准是六个不同环节。来源文件变化会导致后续重验拒绝；预检不是长期有效许可证。
- 提交使用固定 `idempotency_key` 和完整请求快照。响应丢失时保留原键、原正文查询或按该接口幂等协议重放；不能换键盲目再提交。不是所有 POST 都支持幂等。
- 缺失字段、显式 `null`、空对象含义不同；尤其重训对象是完整替换，不是深层合并。旧 YAML、旧组合提交及 `overrides` 已移除。
- 参数推荐值只用于初始化表单，不覆盖用户已保存的配置，不代表业务精度承诺。

## 3. 接口地图与使用顺序

| 功能 | 主要路径 | 调用与副作用 | 专题 |
|---|---|---|---|
| 能力发现 | `GET /capabilities/components`、`/devices`、`/training-modes`、`/training-parameters`、`/component-designs`、`/acceptance-metrics`、`/dataset-contracts` | 读取当前能力；不能只依据组件状态开放所有训练模式 | [参数规范](前端参数配置规范.md) |
| 单模型架构设计 | `POST /component-definitions/validate`；各类型 `/plan` | 校验/规划完整定义，不保存业务组件；外部后端保存返回定义及摘要 | [架构能力对照](模型架构设计能力对照.md) |
| 组件组合 | `POST /model-graphs/validate`、`/composition-designs/pod-lstm/plan`、`/composition-designs/pod-gnn/plan` | 仅已声明的固定执行图；端口来自所选 `node_contracts` | [模型设计](DSNNML_V4统一模型生产设计.md) |
| 数据预检 | `POST /datasets/validate` | 检查物化文件和本次适配参数；不上传、不登记业务版本、不训练 | [数据规范](数据集与数据库对接规范.md) |
| 统一生产预检 | `POST /production-orders/validate` | 使用与正式订单相同的正文聚合图、绑定、真实数据、Shape解释、设备、交付、验收和运行时准入；不创建订单或 Run | 本文第 4.2 节 |
| 模型逐层Shape | `POST /model-architectures/infer-shapes` | CNN预置2D/自定义1D、2D、3D；LSTM序列/step，Transformer整窗重构，GNN系数与未知秩R；SAC须选policy/networks；POD区分encode系数与forward/decode全场及中间未知R；DMD显式predict/reconstruct/谱诊断，RBF区分lift/lift_channels空间轴；ROM显式reduce阶段或降阶后transfer_function循环；模态补偿低阶到高阶系数，未知Q及末层计数保留；PODProjection区分project/五种方法/rollout的T+1与T；PODIdentification仅identify/rollout，按独立轨迹构造转移，训练残差不等于预测误差；不读数据、不创建模型 | [Shape合同与完整样例](模型架构设计能力对照.md#6-graph-03逐层shape推导2026-10-24优先主线) |
| 固定图Shape | `POST /model-graphs/infer-shapes` | 已覆盖声明支持的POD→GNN→Decoder、同网格POD→LSTM、JointTemporalField、FieldSurrogate及冻结CNN→LSTM等固定路径，统一预检已复用同一Shape内核；区分数据端口、阶段制品、训练监督和最终输出，未知R保留。不是任意DAG、来源权重核验或生产授权 | [完整当前覆盖矩阵与请求](模型架构设计能力对照.md#0-当前shape覆盖矩阵graph-03收尾2026-10-25) |
| 普通生产 | `POST /production-orders`，`GET /production-orders[/{order_id}]` | 创建冻结订单及 Run；可查询历史订单 | [控制面](../dsnnml/service/README.md) |
| 任务状态/证据 | `GET /jobs`、`/jobs/{job_id}`、`/events`、`/logs`、`/stages` | JSON 状态、事件快照、SSE 和阶段清单不是同一种响应 | 本文第 5 节 |
| 取消/恢复/重训 | `POST /jobs/{job_id}/cancel`、`/retry/validate`、`/retry`、`/retrain` | 取消是请求；恢复保留来源/预算；重训建立独立 fresh 任务 | [重训](重新训练接口接入说明.md)、[训练模式](训练模式能力接口说明.md) |
| 无进度重启 | `POST /jobs/{job_id}/restart/validate`、`/restart` | 只适用声明支持的路径，不是任意失败的通用兜底 | [Joint 接入](JointTemporalField重训与恢复接入规划.md) |
| 继承父权重的候选 | `GET /jobs/{job_id}/candidate-parent-validation`，`POST /jobs/{job_id}/candidates/validate`、`/candidates`；SAC 使用专用 `/sac-candidates` | 显式创建新候选，不修改父模型、不自动发布 | [候选对比](CNN候选模型对比评估接入指南.md)、[SAC](SAC自定义组件接入指南.md) |
| 下载 | `GET /jobs/{job_id}/card`、`/model`、`/bundle`、`/fmu` | 最终状态、实际格式及证明门禁；不能读取半成品替代下载 | 本文第 5 节 |
| CNN 特征与时序组合 | `/component-features/cnn/*`、`/jobs/{job_id}/cnn-temporal-*` | 数据/来源/图预检与固定CPU组合；保存LSTM的1D/2D/3D来源、生产/恢复/fresh及完整请求已验 | [CNN→LSTM](CNN-LSTM网格时序数据与接入说明.md) |
| 成功组合限定语义检查 | `POST /jobs/{job_id}/cnn-temporal-semantics/validate` | 只读1.1范围：特征/来源、完整模型/优化器载荷及最佳权重交付绑定；不重算特征或ONNX预测，不实际恢复、不授权删除 | [完整请求/响应/状态](CNN-LSTM制品保留与安全清理规范.md#独立只读语义检查maint-01107批实现限定范围) |
| CNN 受控训练 / TPE | `/capabilities/cnn-training-control`、`/capabilities/cnn-tpe`、`/capabilities/cnn-tpe-seeded`、`/capabilities/cnn-tpe-multi`、`/cnn/tpe/*` | 维护者配置资格/目录/开关；双目标根提交与恢复独立默认关闭，公开受理/恢复专项已验，仍须按部署能力和来源资格准入 | [受控训练](CNN受控训练与恢复接入指南.md)、[TPE](CNN自动调参接入指南.md)、[双目标完整示例](CNN_TPE多目标合同.md) |
| POD 投影/辨识、ONNX 导入 | `/pod-projections*`、`/pod-identifications*`、`/onnx-initializations*` | 部分 POST 会计算并登记算法制品；导入含 CPU 探针，不是任意 ONNX 可训练 | [评审手册](评审回流开发与验收手册.md)、[ONNX](ONNX批准架构训练适配规划.md) |
| 覆盖/Benchmark/敏感性/平滑评估 | `/coverage/*`、`/benchmark/*`、`/sensitivity/*`、`/transitions/*` | `evaluate`、保存报告 `reports`、异步 `tasks` 分开；task_id/report_id 不能当 job_id | [覆盖](样本覆盖性分析接入说明.md)、[Benchmark](Benchmark评估接入说明.md)、[敏感性](敏感性分析服务接入规划.md)、[平滑](双模型平滑评估接入说明.md) |
| 在线观测/漂移 | `/online-observations/*`、`/online-drift/*` | 只读评估不自动训练；明确的候选提交端点才创建 Run | [评审手册](评审回流开发与验收手册.md) |
| 耦合计算 | `POST /coupling/conservation`、`/redistribute`、`/time-align` | 同步数值计算，不创建训练 Run；`recompute` 不自动重算 | [耦合指南](耦合运算API对接指南.md) |

上表是分组导航，带 `*` 或方括号的写法不是可直接调用的 URL。134 个精确方法/路径及 Schema 均见[完整索引](api/HTTP_API_REFERENCE.md)。现有固定组合的Shape推导已通过 `POST /model-graphs/infer-shapes` 提供；单模型使用 `POST /model-architectures/infer-shapes`。两者不是任意DAG、自动reshape或生产执行许可，范围见[模型架构设计能力对照](模型架构设计能力对照.md)。

三个 TPE 能力查询都只返回代码合同和维护者配置，不检查当前操作系统或运行依赖。`training_submission_supported=true` 不表示 Linux 已支持执行；当前 TPE 仍要求 Windows 默认线程管理器及受监督节点进程。`training_submission_enabled=true` 也只是开关，不能覆盖实际提交的运行环境、数据、来源及停止证明门禁。前端应分别展示“代码支持”“维护者开关”“环境未检查”，不能据此标为“已具备恢复资格”；后端须处理实际提交的拒绝，不提交自制停止声明。字段解释与只读调用示例见 [TPE 指南](CNN自动调参接入指南.md#能力查询的正确解释)。

2026-11-15内部Linux增量：训练成功终态与数据库均已提交、但工作进程尚未返回时，原服务退出可按原监督者的真实停止证明结算并闭合失败，在新Run仅交付。内部账单 `phase=committed_interrupted` 与原训练 `terminal_phase=trials_completed` 分开保存，保留非零退出结果；不补造成功响应，也不套用正常返回证明。不新增客户端字段或接口，客户端不得填写该账单、闭合证明或强制重训。现有HTTP仅验重启状态读取和`503 TPE_RUNTIME_UNAVAILABLE`拒绝，正式重试登记新闭合类型及公开正向验收仍待完成，见[本批记录](LinuxTPE训练提交后未返回验收记录.json)。正常成功返回的前批证据继续独立保留。

随后补齐正常成功训练后的 `tpe_delivery_reservation.phase=reserved` 间隙：选择已提交、导出尚未启动时，原服务退出可保留选择费用并闭合失败，后继Run仅交付。选择账单没有执行结算标志，不得由后端补写 `settlement_performed`；算法使用原闭合记录绑定预算，再在受监督进程中完整重验。`verifying`／选择未提交、独立取消及已启动导出不属于这项通过范围，见[交付选择后退出记录](LinuxTPE交付选择后退出验收记录.json)。接口和Linux关闭状态不变。

选择仍为 `verifying` 的私有路径已接独立费用事务、严格失败闭合和新Run仅交付，见[选择中断仅交付记录](LinuxTPE选择中断仅交付验收记录.json)。停止、原账单、完整祖先及闭合事务必须一致；新Run监督启动绑定闭合，受监督验证／导入／导出／发布及最终重验保留原费用和轮数，不重新训练。内部账单的 `recovery_authorized=false` 不变，不是客户端可填的批准字段，原选择也不补写成功。HTTP已验 `GET /jobs/{id}` 读取来源失败和私有恢复成功；`POST /cnn/tpe/jobs/{id}/retry` 在Linux仍返回 `503 TPE_RUNTIME_UNAVAILABLE` 且不创建Run。默认调度、自动接管及正向公开重试尚待，不增加客户端参数或Linux成功提交样例。

正常返回的私有选择账单新增 `phase=selected`，仅表示原响应／停止／全祖先已核对并结算受监督进程完整耗时，不是导出许可或Run成功；原选择记录不改写，迟到取消不退款。独立预算已贯通私有正常导出／发布及最终重验；导出／发布失败后按最新阶段账单的新Run仅交付恢复也已验，取消／退出等其它窗口和默认调度仍待。预算的 `export_authorized=false` 不变：必须另有绑定该预算的原监督启动与各阶段验收，不能仅凭预算文件执行。账单和预算不属于请求Schema，前后端不能填写、相加或选择较低费用。精确范围见[正常贯通记录](LinuxTPE监督预算交付贯通验收记录.json)与[导出失败恢复记录](LinuxTPE监督选择后导出失败恢复验收记录.json)，Linux公开提交／重试仍保持503，不新增成功提交样例。

在线父模型漂移 `POST /online-drift/parents/{job_id}/evaluate` 的 `parent_binding.run_state_sha256` 绑定评估当时的服务 Run 视图，`assessment_identity_sha256` 绑定整份报告，不是模型版本号。服务重启后加载的持久监督元数据可能与原内存视图不同，因此即使模型、检查点、订单和漂移数值未变，报告摘要也可能改变。后端应保留每次完整报告及其来源摘要，不能只因报告摘要改变就判定模型权重改变，也不能删掉 Run 绑定字段以维持旧摘要。视图与输入均未变的重复只读评估应返回一致报告；评估期间来源变化仍须拒绝。该评估不授予恢复、候选训练或发布资格。

## 4. 普通 CNN 生产闭环：可复用的请求示例

### 4.1 准备数据和请求文件（不调用服务）

在仓库根目录使用 Python 3.8：

```powershell
python -m examples.api_integration.prepare_requests --output-dir .artifact-work/api-example-NEW
```

输出目录必须不存在。脚本复用仓库的最小 CNN 数据和配方，计算真实 SHA-256，生成图预检、数据预检和生产单 JSON；不会训练或发送 HTTP。样例只有合成数据，`acceptance_criteria=[]`，不满足发布验收。

服务和脚本不在同一台机器时，先由后端物化相同字节文件，再用 `--service-data-uri file:///srv/dsnnml-data/cnn_grids_minimal.npz` 指定**服务端**路径；这不是自动上传。平台需确保服务有只读权限。容器宿主路径与容器内路径不能混用。

主要请求字段：

| 字段 | 类型/要求 | 示例与含义 |
|---|---|---|
| `name` | string，必填 | 用户可读生产单名称 |
| `recipe_snapshot` | object，必填 | 固定图；`nodes[].component` 是执行器类型，`node_id` 是本图实例标识 |
| `data_bindings` | object | `cnn.training_data` → ArtifactRef；键为真实节点和输入端口 |
| `device` | string | 示例显式 `cpu`；其它设备先查部署能力，不静默回退 |
| `initialization_policy` | string | 省略默认 `runtime_policy`，保留算法已有恢复策略；本例显式 `fresh`，按新单隔离旧权重；本单失败恢复仍走恢复门禁 |
| `requested_delivery_format` | string | 示例 `onnx`，不是所有组件都支持 |
| `acceptance_criteria` | array | 示例 `[]`：未申请验收，不可据成功状态宣称可发布 |
| `idempotency_key` | string | 本次用户提交固定键；重新建任务才换新键 |

**新订单不等于从零训练。** 对支持的CNN/Transformer等路径，省略`initialization_policy`时按`runtime_policy`执行；数据与训练身份一致且检查通过，可能发现已有完整训练进度。前端若提供“从头新训练”，后端应在首次完整生产单请求中显式加入`"initialization_policy": "fresh"`，并先核对该执行路径是否支持；不能仅换`name`、订单ID或幂等键来表达从零初始化。这里的字段片段需加入已有完整请求，不是可单独提交的正文。重新训练入口`POST /jobs/{id}/retrain`固定使用fresh；fresh以订单身份隔离其它订单，但不会禁用本订单后续合法失败恢复。失败retry不接受修改该策略。

`runtime_policy`的索引发现不是用户选择父模型的微调入口，实际来源与起点需读取`summary.resume_source_job_id`、`resumed_from_epoch`等适用字段及模型卡。显式retry应优先自己的声明来源，不能仅因索引中另有更新进度就替换来源。取消仍不可直接retry；本轮验收中人工明确创建新订单来核对索引行为，不意味着外部后端可在取消后自动创建订单绕过用户意图。SAC的新订单不借用其它订单的完整回合状态，不能把CNN/Transformer的索引行为泛化到所有算法。

### 4.2 能力、图、数据预检

以下 PowerShell 命令在已有本机测试服务上手动执行；`curl.exe` 避免 Windows PowerShell 的别名差异。

```powershell
$base = 'http://127.0.0.1:8000'
$requests = '.artifact-work/api-example-NEW'
curl.exe -sS "$base/capabilities/components"
curl.exe -sS "$base/capabilities/devices"
curl.exe -sS "$base/capabilities/training-parameters"
curl.exe -sS -X POST "$base/component-definitions/validate" -H 'Content-Type: application/json' --data-binary "@$requests/component-definition-validation.json"
curl.exe -sS -X POST "$base/model-graphs/validate" -H 'Content-Type: application/json' --data-binary "@$requests/graph-validation.json"
curl.exe -sS -X POST "$base/datasets/validate" -H 'Content-Type: application/json' --data-binary "@$requests/dataset-validation.json"
curl.exe -sS -X POST "$base/production-orders/validate" -H 'Content-Type: application/json' --data-binary "@$requests/production-order.json"
```

图请求外壳为 `{"graph": {...}}`，不是 `{"recipe_snapshot": {...}}`；数据请求为 `{"contract_id":"grid-supervised-v1","artifact":{...},"parameters":{...}}`。检查两份结果的 `valid`、图的生产适用性、警告及错误，不能只看 HTTP 200。

数据预检的“文件质量通过”不等于“某个训练方案可执行”：例如未提供时序窗口或LTI降阶阶数时，`/datasets/validate`可以返回valid=true，同时给出`TRAINING_WINDOW_NOT_PROVIDED`或`TRAINING_ORDER_NOT_PROVIDED`。外部后端须带上实际配方相关parameters，展示findings中的warning，再调用完整订单预检，不把质量检查当训练准入。

| `/datasets/validate`常见结果 | HTTP/响应 | 调用方处理 |
|---|---|---|
| artifact_id或uri缺失/空白/类型错误 | 422，REQUEST_VALIDATION_FAILED | 修正请求标识，不创建训练单 |
| s3等远程URI尚未物化 | 200，valid=false，DATASET_ARTIFACT_NOT_LOCAL | 数据方先把文件物化到算法服务可读位置；算法不自动下载 |
| 摘要不符或读取失败 | 200，valid=false；摘要不符专项为DATASET_ARTIFACT_UNREADABLE，artifact_checksum为空 | 核对版本与文件，不删除checksum后绕过 |
| 合同或训练参数不适配 | 200，valid=false，查看DATASET_CONTRACT_MISMATCH或DATASET_VALIDATION_PARAMETER_INVALID等findings | 修正真实合同/参数，不把200显示为成功 |

`GET /capabilities/training-parameters`提供现有请求Schema和组件参数Schema，default是接口默认值，不是业务推荐值；也不授予候选父或检查点资格。设备目录同样只说明探测与路径支持：gpu/cuda归一化为cuda:0，cuda:N核对实际索引；设备不可用为COMPUTE_DEVICE_UNAVAILABLE，路径不支持为COMPUTE_DEVICE_UNSUPPORTED。不要把目录列有GPU解读为所有派生组件、候选或完整batch恢复都支持GPU，也不要自动退回CPU。这里的错误代码来自设备准入，完整订单预检仍以其结构化报告为准。

定义校验演示是独立分支，示例生产单仍使用预置CNN。若要生产自定义组件，须把规范完整定义绑定到节点参数并重新做图/数据适配校验；仅运行一次定义校验不会自动改写生产单。

统一预检直接接收与 `POST /production-orders` 完全相同的 `ProductionOrderSubmit`，不会使用另一套简化参数。响应重点如下：

```json
{
  "schema_version": "1.0",
  "validator_version": "dsnnml-0.1.16",
  "validated_at": "2026-10-24T08:00:00+00:00",
  "request_sha256": "sha256:完整规范化请求摘要",
  "valid": true,
  "submission_ready": true,
  "side_effects": false,
  "order_id": "cnn-minimal-v1",
  "resolved_device": "cpu",
  "execution_shape": "grid_regression",
  "checks": [
    {"name": "graph", "status": "passed", "description_zh": "模型图、节点参数、执行计划和生产形状检查通过。", "details": {"execution_shape": "grid_regression"}},
    {"name": "datasets", "status": "passed", "description_zh": "所有适用的真实数据文件及数据相关训练参数检查通过。", "details": {"validated_count": 1, "issue_count": 0, "warning_count": 0, "unverified_count": 0}}
  ],
  "dataset_validations": [{"binding_name": "cnn.training_data", "contract_id": "grid-supervised-v1", "valid": true}],
  "error_items": [],
  "warning_items": []
}
```

- `valid=false`：存在阻断项，禁止正式提交；按 `error_items[].code` 分支并用 `location.field` 定位表单。
- `valid=true, submission_ready=false`：已执行检查没有阻断项，但至少一个数据绑定缺少通用数据合同或只能由专项校验器覆盖；须补充合同或完成对应专项联检。
- `warning_items` 不得隐藏；普通质量告警不一定阻止提交，但应让用户明确知情。
- `side_effects` 固定为 `false`：预检不登记生产单、不创建 Run、不入队、不生成检查点或模型。
- 后端应把 `request_sha256`、`validator_version` 和 `validated_at` 与预检报告一起保存；用户修改任一订单字段后旧报告即失效并重新预检。
- 正式 `POST /production-orders` 会重新执行权威校验。预检报告不是许可证，不能作为跳过复验的令牌；文件、服务能力或维护者资格发生变化时，正式提交仍可能拒绝。

统一生产预检已实现并持续回归，不重复开发。基础检查组为graph、data_bindings、datasets、shape、device、delivery、acceptance、runtime_admission；独立POD投影和辨识另含pod_inputs、pod_numerics及pod_submission。前置失败时后续可能为not_applicable或未返回，并非一次返回所有错误。设备接受cpu/gpu/cuda/cuda:N，**不接受auto**；显式CPU不探测CUDA，GPU请求可查询设备状态，不代表显存预留或GPU训练验收。ArtifactRef可选checksum字段的校验不能证明数据采集真实或持续不可变，平台交付仍应固定版本和摘要。side_effects=false是无训练持久状态，不是不读物化文件/来源记录或不启动短时数值检查子进程。GRAPH-03e1已嵌入同一Shape内核的解释报告；正式提交/执行继续权威复验。

#### 4.2.1 统一预检内嵌Shape（GRAPH-03e1）

当前232补验：固定229包的生产预检/Shape、能力及fresh/retry隔离九文件在Windows、Linux各222项通过，各2 CUDA用例未选；包含实际预置/自定义微型CNN来源，非全部模型训练或恢复资格。前端分别展示结构解释、来源核验和顶层`submission_ready`；后端提交时发送原完整订单，不能将`shape_validation`或前端计算的尺寸作为可信来源凭据回填。数据方负责真实布局、有序变量、单位、分区和版本；样例通过不证明业务质量。来源忙/超时/失败映射仍使用替身，真实进程停止资格按独立专项。接口、字段和45秒来源期限未改变，旧197/195结果不转移，[本轮证据与剩余计划](算法服务演进计划.md)。

请求不增加第二套架构或尺寸字段，继续使用上面的完整生产单。服务只从本次成功的数据预检取真实尺寸，不接受客户端伪造`observed`、拟合秩或来源结构。以下调用**只预检，不启动训练**：

```powershell
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -InFile "$requests/production-order.json"
$preview.checks | Where-Object name -eq 'shape'
$preview.shape_validation | ConvertTo-Json -Depth 100
# 这只是界面条件，不自动提交，也不跳过后续正式准入。
$canRequestSubmission = $preview.valid -and $preview.submission_ready
```

**不要把响应回填到ArtifactRef.metadata。** metadata内任意扩展描述不是服务端证据：即使写入`observed`、`shape_validation.status=passed`或`submission_ready=true`，也不能替代本次真实文件检查。这些扩展键不会因此获得信任；不承诺仅因出现这些metadata键就返回422。合同规定的contract_id、dataset_version及其它实际使用的metadata字段仍按各自合同校验，不能据此理解为“全部metadata都忽略”。

| CNN联调例 | 调用方metadata中的声明 | 真实文件/配方 | 应读取的结果 |
|---|---|---|---|
| 合格文件，虚假大尺寸 | observed.members.train_grids.shape=[8,2,99,99] | 文件[8,2,4,5]，配方4×5 | 本次dataset_validations.observed为[8,2,4,5]，Shape空间[4,5]；不按99×99构造模型 |
| 不合格文件，虚假通过 | observed形状[8,2,4,5]及submission_ready=true | 文件[8,2,3,6]，配方4×5 | 顶层valid=false、submission_ready=false、datasets检查failed；即使可显示配方结构也不允许提交 |

以上为POST /production-orders/validate的返回判断示例，不是新增请求字段或自动提交逻辑。后端保留算法响应原文，并将本次dataset_evidence.artifact_checksum与固定数据版本关联；前端分别显示数据检查、结构解释和顶层提交准备状态。SHA-256绑定观察到的文件字节，不证明数据采集真实，也不保证后续文件未变。正式提交仍复验，不把历史报告或客户端展示值当作授权。

| 返回字段 | 类型及取值 | 后端/前端解释 |
|---|---|---|
| `shape_validation` | object或null | 前置准入失败而未执行时为null，不能画成功结构图 |
| `contract` | `production-shapes-v1` | 预检解释外壳合同；不是生产凭据 |
| `status` | passed/warning；Schema亦保留not_applicable | passed表示已解释，不表示每个维度为具体整数；warning必须显示原因 |
| `scope`、`node_id` | model/graph/none；string或null | 独立模型标明节点，组合报告仍按图分层 |
| `report` | 原ModelShapeResult或GraphShapeResult的完整JSON；或null | 使用已有设计接口相同字段及Schema默认值；内层valid仅表示Shape可解释 |
| `task_dimensions`、`input_shapes` | object | 本次实际传给纯推导内核的尺寸；B不是数据N或训练batch_size |
| `dataset_evidence` | 对象数组 | 记录实际消费的binding_name、contract_id、artifact_checksum；不保证采集真实性 |
| `source_evidence` | 对象数组 | 冻结CNN来源专项的独立证据；详见下表，其他模型通常为空 |
| `specialized_observation` | object或null | POD专用文件观察，见4.2.2；不执行拟合、投影或评估 |
| `ignored_parameters` | 节点ID到字符串数组 | 单模型不参与结构推导的训练/数据参数；不表示生产忽略它们 |
| `unresolved_fields` | 字符串数组 | 缺失来源/尺寸或错误位置；不可用默认结构补齐 |
| `description_zh`、`limitations` | string、string[] | 中文说明及不能外推的能力 |
| `side_effects`、`dispatch_authorized` | 固定false | 适配器无新增读取/构造/执行，不是整个预检不读文件 |

当前映射覆盖CNN、Transformer、独立POD/DMD/RBF/ROM、SAC、模态补偿及独立LSTM、固定GNN场、FieldSurrogate、同网格/Joint图和冻结CNN→LSTM。DMD用实际80%训练分区作为fit_samples，预测时域仍是完整N；POD数据依赖秩保持R。Transformer搜索只解释搜索前基础结构，明确warning/selected_search_candidate，不冒充选优结构。PODProjection/PODIdentification实际专用文件观察已接通，范围和未验事项见4.2.2；并非完整数值准入。

冻结CNN组合在数据预检成功后，会复用原`/jobs/{job_id}/cnn-temporal-graph/validate`背后的来源检查：服务解析owned Run，单并发子进程、45秒超时、请求/报告各1MiB预算，禁用CUDA。此阶段会读取并验证CNN权重、构造冻结CPU编码器但不前向、不训练；临时报告在结束时清理，不创建新订单/Run。为不削弱原来源校验，专项独立重读同一数据文件，再与本次通用数据观察的摘要、身份、尺寸、参数和窗口数核对；并非零I/O或只读文件头。接口调用方应允许这段时延；忙/超时不自动重试、不退回猜测结构，显示告警并由用户决定重验。每次预检重新获取，不跨请求缓存。

| `source_evidence[]`字段 | 类型 | 含义 |
|---|---|---|
| node_id / source_job_id / source_identity | string | 原图CNN节点、固定来源Run及请求绑定摘要 |
| status | passed / warning | 本次来源观察成功或不可用；摘要只在passed时确认匹配 |
| weights_verified | boolean | 来源专项确实核验权重才为true；不证明独立样本、物理适用或发布资格 |
| dataset_rechecked | boolean | 来源专项复验数据且与同次观察一致；不是取消原数据校验 |
| artifact_digests | object | order_sha256、stage_sha256、checkpoint_sha256、model_sha256；失败为空 |
| error_codes / description_zh | string[] / string | 失败、忙、超时或观察变化的稳定代码和中文说明；不泄露路径 |

内层`report.source_bindings.cnn.weights_verified`仍固定false：它是纯设计内核的结构声明语义，与上层来源专项的`source_evidence[].weights_verified`不是同一项。前端应分别标注“结构解释”和“本次来源权重核验”。最终输出仍为next_targets[B,K]；保存自定义LSTM固定组合已完成GRAPH-02本期验收，范围见专题，不开放任意DAG。来源变更、缺失或失败时source_models不提供，内层report=null、外层Shape warning；**原正式执行仍重验，不能用旧报告跳过**。

来源与本次数据观察的匹配不是“形状差不多”：服务同时比较来源Run/固定身份、权重已验证标记、文件SHA-256，以及dataset_identity、grids_shape、targets_shape、frames、parameters、window_counts。任一对不上返回`SHAPE_SOURCE_OBSERVATION_MISMATCH`，该次不提供source_models，证据weights_verified/dataset_rechecked均为false、artifact_digests为空；缺少必要来源字段等结构错误走`CNN_TEMPORAL_SOURCE_FAILED`。不要用上次成功报告补齐本次失败。

满足来源预检前置条件的每次调用都会重新取得来源专项结果，不跨请求缓存成功资格；数据未验证、绑定不符/重复或来源不存在时不启动来源检查。已返回的旧报告可以留作审计，但不是当前证据。来源忙/超时/失败仅报告原代码，不在接口内自动重试。前端展示“本次未核验/观察不一致”，后端保留两次报告和对应请求摘要，不修改历史来源或自动重新训练。这些是统一预检的解释/来源观察边界，正式执行仍按原准入复验，不新增公开字段或改变Shape告警的门禁语义。

当前接入提示：统一预检的Shape和真实CNN来源核验均已接通，早期进度保留在文末历史记录。请勿把来源阶段通过改写成纯结构接口已读取权重，也不要因Shape为warning直接跳过原提交准入检查。后端保留各阶段原始状态；前端单列结构、来源及`submission_ready`，以免两个不同范围的`weights_verified`显示成相互矛盾。

完整[真实来源ID→来源核验→组装完整订单→只预检的PowerShell示例](../examples/cnn_temporal_preflight/README.md#统一生产预检与真实来源shape2026-10-25)可直接用于外部团队联调，不自动提交训练。原dataset_validations内“来源尚未核验”警告描述的是数据阶段，来源阶段成功证据位于source_evidence，不能把两个阶段混为一项或删除原观察。

验收补充（53批）：固定候选已用保留的预置/自定义CNN在Windows实际执行上述来源与统一预检链，包含错误身份拒绝，原制品不变；并非仅使用模拟来源返回值。为保护历史证据，测试将内部SQLite连接定向到字节一致副本。**“预检不创建订单/Run、不训练”不等于“启动服务不写任何文件”**：服务初始化会维护内部数据库/索引，不能直接启动在历史证据库上并承诺字节只读。外部后端通过HTTP调用运行中的算法服务，不需要复制或维护这些内部表；前端不增加数据库字段。本次是TestClient进程内HTTP与真实校验子进程，非远程网关、Linux迁移或发布资格证明，详见[实际证据](算法服务演进计划.md)。

54批在Linux原生保留来源上也完成相同两项真实预检，原模型、数据、任务及数据库不变，父/子进程算法字节已核对。它补齐该平台来源场景，不是把Windows来源搬到Linux或证明任意历史来源可迁移；数据库副本与TestClient验收边界不变，调用方仍以本次来源核验和正式执行复验为准。

`SHAPE_PREFLIGHT_UNRESOLVED`是解释告警，**不额外改变原生产提交条件**，也不能覆盖原图/数据/运行时阻断错误。原数据检查失败的观察不会用于Shape；只靠配方可推导的CNN仍可能显示结构，但顶层valid=false禁止提交。缺合同的数据仍会令submission_ready=false，不能因为Shape成功而绕过。原静态设计预算窄于生产预算时，也不能反过来删除已有生产能力。API示例上方为响应节选，完整新字段以[自动生成字段表](api/HTTP_API_REFERENCE.md)和OpenAPI为准。

前端按下面的层次展示，不从某一个绿色状态推断其它阶段已通过：

| 情况 | 结构展示 | 提交处理 |
|---|---|---|
| 前置图检查失败，`shape_validation=null` | 显示“未执行”，不是成功空图 | 按顶层错误阻断 |
| 数据失败，但配方足以解释结构 | 可以显示已解释部分，同时明确数据失败；不使用失败数据的尺寸 | `valid=false`仍阻断，Shape成功不能覆盖 |
| 数据缺合同或尚无适用核验 | 展示警告和未解析字段，不猜测秩/默认骨干 | `submission_ready=false`仍阻断 |
| 仅Shape解释不足，原准入均通过 | 展示`SHAPE_PREFLIGHT_UNRESOLVED`，不能虚构完整结构 | 不增加新的算法准入门禁；依据顶层`valid && submission_ready`及业务授权，仍须用户明确提交 |
| 来源专项失败、忙或超时 | 展示来源错误，不把`weights_verified=false`改为成功或自动重试 | 原准入/正式执行继续权威复验；旧Shape报告不能授权或绕过来源重验 |

批次52在固定候选两平台各64项核对映射、真实文件预检与来源错误传播；来源故障16项使用显式替身，不能据此宣称真实CNN权重预检链已在该候选重新验收。保留制品复用及每批实际范围见[开发计划](算法服务演进计划.md)。

#### 4.2.2 POD专用输入观察（GRAPH-03e2-POD）

仍发送原完整ProductionOrderSubmit，不新增客户端可填的观察字段。PODProjection要求source/basis/trajectory；PODIdentification要求basis及连续编号training_0…、evaluation_0…。独立轨迹按原端口编号排序，不跨轨迹拼接状态转移，不把评估行混入训练Shape。

| `shape_validation.specialized_observation`字段 | 类型/取值 | 中文解释 |
|---|---|---|
| contract | pod-input-observations-v1 | 专用输入观察合同，不是计算/交付合同 |
| node_id / component | string | 当前独立节点与PODProjection/PODIdentification |
| status | passed/warning | 有界读取和当前观察规则通过，或忙/失败；不代表数值算法可执行 |
| task_dimensions | object | 实际文件确定states、pod_modes、inputs、outputs；辨识另含独立训练区间列表training_trajectory_steps |
| input_evidence | array | binding_name、专用contract_id、实际固定artifact_checksum；失败不保留部分成功 |
| array_shapes | object | `节点.端口.数组`到整数轴列表；包含独立评估轨迹，不表示评估已执行 |
| cross_file_consistency_verified | boolean | 本次整单声明、对齐、去重及适用预算通过；不是正交/可辨识性或物理来源认证 |
| cross_file_checks | string[] | 实际完成的跨文件检查中文清单；失败或繁忙时为空 |
| budget_evidence | object，整数值 | 辨识累计输入元素/估算运算及上限，或投影推进输出元素/估算运算及上限；不是耗时、内存SLA |
| error_codes / description_zh | string[] / string | POD_SHAPE_OBSERVATION_BUSY或POD_SHAPE_OBSERVATION_INVALID及中文说明；不泄露文件路径/原始内容 |
| numerical_admission_verified | 固定false | 未执行全部基底正交、设计矩阵秩/条件数等数值准入 |
| projection_artifact_identity_verified | 固定false | 没有构建投影包，不能验证轨迹声明的最终projection_sha256；不以声明代替真实制品身份 |
| limitations | string[] | 读取范围、未验证事项、非生产许可边界 |

范围说明（POD02i）：实际投影包身份的独立`POST /pod-projections/validate`与统一订单数值阶段已接通，见[调用规范](#pod投影实际包身份检查)。它不改变本表输入观察范围，本表仍按上述固定false展示；数值结果另看pod_numerical_validation，不能用独立接口报告替代正式重验或自行声明整单合格。实际验收见[当前计划](算法服务演进计划.md)。

投影共享原有连续源/固定基底读取、摘要、NPY头与维度规则，并核对源/基底/轨迹有序坐标和单位、T控制/T+1状态/T输出轴、固定时间网格、参考初态以及原推进输出/运算预算；不调用矩阵指数、投影、推进或评估。正交性及最终投影包身份仍需原执行器核验。辨识共享原读取段，保留有序坐标、训练/评估角色、来源组互斥、重复ID/字节/数值轨迹拒绝、时间网格与累计元素/运算预算；不执行最小二乘、基底拟合、仿真或产物写入。整单检查与Shape共享本次专用观察，不为两份响应再读一次；通用单文件检查仍独立。后续执行继续读取固定字节重验。单进程单并发观察，忙时立即告警；不宣称硬墙钟时限或压力验收。

纯模型内核分别解释`mode=project`和`mode=identify`，固定秩来自实际basis.shape而非能量阈值猜测。轨迹轴另列array_shapes，不把投影阶段报告冒充已评估轨迹。设计接口仍只接声明、不读文件。

以下命令只预检已有完整订单文件。可使用既有POD演示脚本生成的production_order.json（[投影脚本](../scripts/run_pod_projection_example.py)、[辨识脚本](../scripts/run_pod_identification_example.py)）；注意这两个脚本本身会运行真实最小CPU计算/订单，辨识脚本会拟合，**不是只生成数据工具**，不要为了页面预览自动运行它们。

```powershell
$base = 'http://127.0.0.1:8000'
$podOrderPath = Read-Host '输入已有POD完整production_order.json的本地路径'
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -InFile $podOrderPath
$preview.checks | Where-Object name -eq 'pod_inputs' | ConvertTo-Json -Depth 100
$preview.shape_validation.specialized_observation | ConvertTo-Json -Depth 100
$preview.shape_validation.report | ConvertTo-Json -Depth 100
# 不自动调用生产提交、投影构建或辨识拟合接口。
```

最小辨识数据的Shape结果节选（不是生产就绪证明）：

```json
{
  "status": "passed",
  "scope": "model",
  "task_dimensions": {"states": 2, "pod_modes": 1, "inputs": 1, "outputs": 1, "training_trajectory_steps": [3]},
  "specialized_observation": {
    "contract": "pod-input-observations-v1",
    "status": "passed",
    "cross_file_consistency_verified": true,
    "budget_evidence": {"input_elements": 40, "input_element_limit": 1048576, "estimated_work": 77, "estimated_work_limit": 50000000},
    "numerical_admission_verified": false,
    "projection_artifact_identity_verified": false
  }
}
```

五类专用合同已纳入通用`datasets`的单文件检查；`checks`额外返回POD专属的`pod_inputs`整单分组（其余模型不增加此组，前置准入失败未执行时亦不返回）。单文件合格不代表文件之间合格，例如各自有效的训练/评估轨迹仍可能分组重叠、数值重复或累计预算超限。`pod_inputs`复用读取器作为阻断性数据检查，Shape本身仍是解释项。

| 本次整单情况 | `pod_inputs.status` | 错误 / 告警 | 调用方处理 |
|---|---|---|---|
| 一致性、对齐及适用预算通过 | passed | 保留单文件整单未完整核验告警 | 展示已完成检查及预算，但不得自行放行 |
| 明确冲突、不可读或超预算 | failed | `error_items[].code=POD_ORDER_INPUTS_INVALID`；`valid=false` | 修正输入后重新预检；失败时清空所有部分观察 |
| 专用观察槽繁忙 | warning | `warning_items[].code=POD_ORDER_INPUTS_UNVERIFIED`、retryable=true；观察内为`POD_SHAPE_OBSERVATION_BUSY` | 本次未核验，不排队、不自动重试；稍后主动重验 |

这些结果是HTTP200的业务校验报告，不是HTTP成功即业务成功。请求Schema非法仍是422。整单通过的响应节选如下（数值仅为本仓库最小辨识夹具的观察值，不能当成其它订单的默认预算消耗）：

```json
{
  "valid": true,
  "submission_ready": false,
  "checks": [{
    "name": "pod_inputs",
    "status": "passed",
    "description_zh": "整单POD声明/对齐/适用预算检查通过，数值资格仍未验证。",
    "details": {
      "cross_file_consistency_verified": true,
      "budget_evidence": {"input_elements": 40, "input_element_limit": 1048576, "estimated_work": 77, "estimated_work_limit": 50000000},
      "numerical_admission_verified": false,
      "projection_artifact_identity_verified": false,
      "physical_provenance_verified": false
    }
  }]
}
```

单文件或整单声明通过不单独授予提交资格。独立POD节点仅在本次全部文件成功、精确绑定/来源一致、整单声明与预算通过、数值前提通过且投影实际包身份适用时也通过，才在`checks[name=pod_submission]`显示passed。此时对应绑定从`checks.datasets.details.unverified_count`扣除；原单文件缺口数保留为`single_file_unverified_count`，本次专项覆盖数为`specialized_verified_count`。无其它错误且剩余未核验数为0才令`submission_ready=true`。忙/超时或缺证据仍false，`valid=true`本身不够。投影的`projection_sha256`在输入观察阶段只检查格式，不构建包比对；之后独立数值阶段才核验真实包身份。单文件与输入观察中原有false及告警保留，不改写早期阶段的事实。

#### POD提交前汇总与运行后验收

`checks[name=pod_submission].details`如下；该汇总只消费同一HTTP调用的服务端报告，无新增I/O、数值计算或持久状态，不接受客户端上传证据：

| 字段 | 类型 / 示例 | 中文含义 |
|---|---|---|
| scope | string / submission_prerequisites_only | 只证明提交前必要条件，不是执行或业务资格 |
| node_id / component | string | 本次独立节点与POD执行器类型 |
| prerequisites_verified | bool | 所有适用提交前阶段是否完成；不以Shape或单文件通过替代 |
| verified_bindings | string[] / ["pod.basis", "pod.source", "pod.trajectory"] | 本次已由整单与数值阶段完整覆盖的精确绑定；失败/未验为空 |
| unresolved_bindings | string[] | 未能完成提交前核验的绑定；全通过时为空 |
| execution_checks_pending | string[] / ["execution", "trajectory_accuracy", "acceptance", "delivery"] | 必须在正式运行后检查的执行、轨迹误差、验收和交付结果 |
| full_execution_verified | false | 未执行正式拟合/推进/交付，不把结果预判为成功 |
| physical_provenance_verified | false | 服务不证明物理采集来源真实；外部数据/业务团队负责 |
| reusable_authorization | false | 报告不是免检令牌，不为未来提交预留资源 |

前端只有在顶层`valid && submission_ready`且外部业务授权满足后才提供提交操作，同时保留运行后待验提示。后端原样提交同一完整正文到`POST /production-orders`，不上传checks或预检报告；正式提交检查结构/引用，实际执行重读固定字节并重新数值校验。预检后文件变化即使被202受理，也会在执行重验失败，不能把202或旧报告当成功交付。数据库、来源授权与真实业务验收仍由外部团队维护。辨识正式执行会求解最小二乘；投影正式执行构建并推进验收轨迹，二者不能为了预检而提前执行这些步骤。

61批固定候选在Windows/Linux各完成94项选定回归，以下是已验证的调用处理，不是新增接口或免检承诺：

| 发生情况 | 实际结果与外部团队处理 |
|---|---|
| 统一预检HTTP200、valid=true，但数值槽忙/超时 | submission_ready=false，不放行；保留已完成的输入/Shape结果，不把它们显示为全部失败。只有BUSY标记retryable=true |
| 把checks或pod_numerical_validation作为请求证据上传 | Schema拒绝422；后端应提交原订单，不能上传服务报告代替重验 |
| 原预检成功后基底文件被修改 | 再次预检不通过；直接提交可能仍返回202，但执行重读后任务failed。前端轮询任务终态，不能依据旧报告或202显示成功 |
| 投影交付失败，来源与已完成节点产物未变 | 通过POST /jobs/{id}/retry创建新Run，按现有资格复用完成节点；幂等键重放返回同一重试任务 |
| 投影重试前源算子、基底或轨迹被篡改 | 执行失败，不提供成功交付包；不改写旧产物以迎合新输入 |
| 仅隔离测试中的投影节点bundle损坏，输入仍有效 | 现有策略不复用损坏包，可重新计算投影并交付；这不是训练，也不表示其它算法允许静默重训 |

其中85项只作预检/资格判断；9项新建提交与恢复包含一次三转移的辨识拟合。交付失败通过异常注入，不能作为服务进程硬退出的证据；来源真实性、真实业务误差、目标部署及全版本验收仍独立。执行证据见[演进计划](算法服务演进计划.md)。

POD辨识数值前提现有独立入口`POST /pod-identifications/validate`，见4.2.4；统一生产预检在输入检查通过后也调用同一限时CPU入口，结果位于独立的`pod_numerical_validation`与`checks[name=pod_numerics]`，不塞进纯Shape报告。上述`specialized_observation.numerical_admission_verified=false`仍表示输入观察本身没有完成数值准入，不能用它覆盖独立阶段的结果。外部后端使用HTTP，不直接导入内部Python函数，不发送自造检查报告。正式辨识仍复查自身最小二乘谱，前提通过不保证最终模型、评估效果或投影包身份。

| `pod_numerical_validation`字段/状态 | 类型及处理 |
|---|---|
| null | 非独立PODIdentification/PODProjection或更早准入已拒绝，未进入该阶段 |
| contract / node_id / component | production-pod-numerics-v1、当前节点ID、PODIdentification或PODProjection |
| status=passed | 本次数值前提通过，report为与独立接口相同的完整报告 |
| status=failed | 数值/来源无效或与输入观察不一致；report=null，整体valid=false |
| status=warning | 数值槽忙或子进程超时；report=null，未核验，不自动重试 |
| status=not_applicable | 到达本阶段，但前置输入失败/未核验，未启动数值进程；不是数值检查成功 |
| numerical_prerequisites_verified | 仅passed为true，不能视为整体资格 |
| projection_artifact_identity_verified | 仅PODProjection且passed时true；辨识、失败、未执行为false，不能覆盖输入观察的固定false |
| report.contract | 辨识为pod-identification-numerical-inspection-v1；投影为pod-projection-identity-inspection-v1，按合同解析而不是猜字段 |
| full_execution_verified | 固定false，未拟合/自由推进/验收，不自动放宽submission_ready |
| error_codes / description_zh | 稳定代码和中文解释；失败时不保留部分数值报告 |

统一接口仍返回HTTP200业务检查报告（请求Schema非法为422），不要沿用独立接口的HTTP状态判断：`POD_IDENTIFICATION_INSPECTION_INVALID`和`POD_NUMERICAL_EVIDENCE_MISMATCH`进入error_items并阻断；`POD_IDENTIFICATION_INSPECTION_BUSY`/`TIMEOUT`进入warning_items，本次未核验，只有BUSY标记retryable=true。数据错误时不重复启动数值工作。输入观察与数值报告须匹配精确绑定/摘要、节点、维度、排序轨迹步数、周期和预算，失败不会伪造Shape失败或吞掉原数据错误。

投影对应`POD_PROJECTION_INSPECTION_INVALID`阻断、`POD_PROJECTION_INSPECTION_BUSY`/`TIMEOUT`告警（只有BUSY可重试）；观察/数值报告不一致统一使用`POD_NUMERICAL_EVIDENCE_MISMATCH`阻断。投影报告必须匹配源/基底/轨迹标识版本摘要metadata、n/r/m/p及全部数组轴和T、周期、原预算、实际包摘要；重复证据/多余绑定拒绝，不显示部分通过报告。纯Shape仍可passed，不用数值失败伪造形状失败。

完整订单提交前检查全部成功时的响应节选：

```json
{
  "valid": true,
  "submission_ready": true,
  "pod_numerical_validation": {
    "contract": "production-pod-numerics-v1",
    "node_id": "identify",
    "component": "PODIdentification",
    "status": "passed",
    "numerical_prerequisites_verified": true,
    "full_execution_verified": false,
    "error_codes": []
  }
}
```

节选省略的report包含完整数值前提与来源证据，不是空对象。完整订单只预检调用见[辨识样例](../examples/pod_identification_preflight/README.md#完整生产单只预检)和[投影样例](../examples/pod_projection_preflight/README.md#完整生产单只预检)。PODIdentification增加短时SVD，PODProjection增加原投影构建/回读及身份比对，均有独立来源重读开销；子进程30秒上限不等于HTTP总耗时，无跨请求缓存或新队列。投影不调用辨识SVD，两个分支均不拟合/推进/登记。

### 4.2.3 POD单文件通用预检

仍调用`POST /datasets/validate`，请求外壳是`contract_id + artifact + parameters`；五个新增合同与完整生成请求见[样例](../examples/pod_dataset_preflight/README.md)。源/基底参数可为空；两种轨迹必须传`{"sample_period_seconds":0.25}`等实际正数周期，不允许其它参数或默认猜测。ArtifactRef必须固定version/checksum并带该合同精确metadata，不读取HTTP、S3或网络共享。

| 返回内容 | 中文含义 / 调用方处理 |
|---|---|
| `valid=true`及`observed.single_file_verified=true` | 固定字节、文件预算、内部形状和声明检查通过，不表示整单合格 |
| `observed.validation_scope=single_file_only` | 本次只有单文件范围，不做拟合、投影、模型构造或Run派发 |
| `observed.array_shapes` / `task_dimensions` | 实际NPZ数组尺寸，以及states、pod_modes、inputs、outputs或trajectory_steps；不同合同返回适用字段，不估计拟合秩 |
| `observed.sampling_period_verified` / `sample_period_seconds` | 轨迹按请求周期检查后为true/实际秒数；源和基底为false/null，不伪造时间检查 |
| `artifact_checksum` / `observed.size_bytes` | 实际检查的固定字节摘要与文件字节数；检查失败时不发布部分观察 |
| `observed.whole_order_admission_verified=false` | 整单未核验；同时保留跨文件、数值、投影身份、物理来源等false字段 |
| `POD_WHOLE_ORDER_NOT_VERIFIED` | 单文件范围告警保留；不得单靠它判定整单结果，须同时看pod_submission汇总及顶层submission_ready |
| `POD_DATASET_INVALID` | 文件引用/摘要/合同/预算/尺寸/声明不合格；报告不泄露原始异常或本地路径 |
| `DATASET_VALIDATION_PARAMETER_INVALID` | 采样周期缺失/非法或多余参数；未读取文件 |
| `POD_DATASET_VALIDATION_BUSY` | 当前进程已有通用POD文件检查；本次未读取，不排队、不自动重试，由调用方稍后主动重验 |

上述执行报告均为HTTP200，失败看`valid=false`与`findings`；请求外壳/未知合同等Schema错误仍是HTTP422。通用POD检查在每个服务进程内限一个并发槽，非全服务/多进程容量保证；Shape专项仍独立重读固定摘要，不能解释为整单只读一次或跨请求缓存。校验不赋予文件访问授权：部署侧仍应限定服务可读目录，后端只提交已授权物化文件。

### 4.2.4 POD辨识数值前提检查（显式调用，不拟合）

`POST /pod-identifications/validate`使用原`IdentificationRequest`，外壳精确为`basis`、`training[]`、`evaluation[]`、`sample_period_seconds`；不是完整生产订单，也不是通用单文件校验请求。基底与每条轨迹均须含固定版本/摘要及完整专用metadata。完整生成器、数据含义和可执行命令见[数值前提样例](../examples/pod_identification_preflight/README.md)。不要误调用`POST /pod-identifications`，后者会实际拟合并登记制品。

```powershell
python -m examples.pod_identification_preflight.prepare_request --output .artifact-work/pod-inspection-example-01
$base = 'http://127.0.0.1:8000'
$result = Invoke-RestMethod -Method Post -Uri "$base/pod-identifications/validate" -ContentType 'application/json' -InFile '.artifact-work/pod-inspection-example-01/request.json'
$result.design | ConvertTo-Json -Depth 100
# 不自动提交订单、拟合、登记或下载模型。
```

上述生成器不启动服务，只生成三个最小合成文件，以及独立数值检查/完整生产单预检两份请求。服务在远程时，由后端先物化到服务可读的授权位置，并按实际位置设置URI；前端不直接提交其本机文件路径。`GET /pod-identifications/contracts`的`numerical_prerequisite_validation`可发现入口、范围、30秒子进程上限及共享单槽。

| 响应位置 | 中文含义与限制 |
|---|---|
| `contract=pod-identification-numerical-inspection-v1` | 本次整单输入及训练数值前提报告，不是模型制品 |
| `basis / training[] / evaluation[]` | 实际固定文件的artifact_id/version/checksum/metadata，父进程返回前重验字节；评估文件不进入训练矩阵 |
| `design.scope=training_design_only` | 只分析训练设计矩阵，不计算自由预测误差 |
| `design.basis_orthonormal` | V转置乘V按绝对容差1e-5、相对容差0核验；不自动改变基底 |
| `design.design_rank / design_width` | 成功时均为r+m+1；独立轨迹内转移数相加，不跨轨迹拼接 |
| `design.scaled_condition_number` | 列缩放后的奇异值比≤1e8；严格大于最大奇异值×1e-8才计入秩 |
| `design.training_input_sha256` | 原模型身份前缀的归一化数值摘要，覆盖basis/mean/states/controls/outputs/dt；不等于源文件摘要或训练后模型身份 |
| `design.numerical_prerequisites_verified=true` | 本次正交/设计矩阵检查已通过，不是完整数值执行或提交许可 |
| `cross_file_consistency_verified / estimated_work` | 已过原坐标、角色、分组/去重/对齐与整批预算；估算量不是时间SLA |
| `training_performed=false / full_execution_verified=false / physical_provenance_verified=false` | 未拟合权重、未评估最终模型/交付，也未认证物理来源，必须分别展示 |

成功HTTP200；数值/输入/证据失败为422 `POD_IDENTIFICATION_INSPECTION_INVALID`，请求Schema非法仍为422 `REQUEST_VALIDATION_FAILED`；繁忙503 `POD_IDENTIFICATION_INSPECTION_BUSY`（retryable=true），子进程超时504 `POD_IDENTIFICATION_INSPECTION_TIMEOUT`。均不创建Run/登记；失败不返回部分成功报告，不泄露文件路径。完整成功响应节选见上述样例，所有字段中文说明见生成的Schema索引。

与原POD计算共用每个服务进程一个槽，不排队或自动重试；子进程禁用CUDA、计算最多30秒、请求/报告各2MiB。父进程复读固定字节而不重复SVD，因此不保证HTTP端到端30秒，也不代表多进程容量验收。报告由服务自有进程计算，不是对恶意执行器的独立数值证明；不接收客户端自称通过的报告。正式拟合重验自身最小二乘谱，阈值附近可受底层数值误差影响；本次通过仍不保证有限拟合权重、自由推进结果、验收达标或投影包身份。统一订单`submission_ready`不因此自动改变。

### POD投影实际包身份检查

`POST /pod-projections/validate`接收`ProjectionInspectionRequest`，响应`ProjectionInspectionReport`。它实际构建并回读核验当前源/基底/周期对应的投影ZIP，随后比对固定轨迹声明；不是纯Shape或只检查摘要格式，也不是根`POST /pod-projections`的构建登记操作。

| 必填请求字段 | 类型 / 中文名 | 规则 |
|---|---|---|
| source | ProjectionBuildInput / 连续源算子 | 完整ArtifactRef：dataset/npz、固定version/checksum、授权绝对本地URI；metadata.contract_id=pod-continuous-source-v1，A/B/C/D未压缩NPZ，≤64MiB |
| basis | ProjectionBuildInput / 固定基底 | metadata.contract_id=pod-fixed-basis-v1，basis/mean未压缩NPZ，≤8MiB；有序状态/单位/坐标系须与源一致，不拟合或自动正交化 |
| trajectory | ProjectionTrajectoryRef / 参考轨迹 | metadata.contract_id=pod-projection-trajectory-v1，五数组未压缩NPZ≤32MiB；包含固定projection_sha256及完整坐标、时间和对齐声明 |
| sample_period_seconds | number / 采样周期（秒） | 有限正数，不接受布尔或字符串；同时校验时间网格和实际投影包身份 |

所有引用保留原`artifact_id/uri/kind/format/version/checksum/metadata`，不传空metadata或旧检查证明。服务只读已授权本地文件，不替代后端访问授权。完整无占位请求由[最小样例](../examples/pod_projection_preflight/README.md)生成：

```powershell
python -m examples.pod_projection_preflight.prepare_request --output .artifact-work/pod-projection-inspection-01
$body = Get-Content .artifact-work/pod-projection-inspection-01/request.json -Raw -Encoding UTF8
$report = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/pod-projections/validate -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$report | ConvertTo-Json -Depth 20
```

生成器会做最小CPU投影以取得真实摘要，不是纯数据文本生成器；没有训练、自由推进、服务启动、包保存或模型登记。必须新目录；真实数据不能为了通过校验篡改其轨迹来源摘要。准备环境应与目标算法服务数值环境一致，不承诺跨数值库ZIP字节相同。

| 成功报告字段 | 中文解释 |
|---|---|
| contract | 固定pod-projection-identity-inspection-v1 |
| source / basis / trajectory | 本次实际文件的标识/版本/摘要及精确metadata；父进程返回前重读三份固定字节 |
| dimensions | 实际states、pod_modes、inputs、outputs、steps整数；steps为轨迹控制区间数，不表示推进已执行 |
| artifact_sha256 / artifact_bytes | 内存构建并回读核验的实际ZIP摘要和字节数；与轨迹声明一致，但没有登记ID或下载URL |
| sample_period_seconds / budget | 实际周期及原轨迹返回元素/估算运算预算；不是内存或耗时SLA |
| projection_artifact_identity_verified=true | 本次包与轨迹声明身份一致，不认证提供方业务来源 |
| numerical_prerequisites_verified=true / cross_file_consistency_verified=true | 原构建器数值核验和整单输入声明通过，不是轨迹误差达标 |
| training_performed=false / rollout_performed=false | 未训练、拟合基底、辨识动力学，也未推进或评估参考轨迹 |
| full_execution_verified=false / physical_provenance_verified=false | 未完成订单、交付或业务/物理真实性认证 |

成功为HTTP200完整报告。失败不返回部分报告：422 `REQUEST_VALIDATION_FAILED`为请求外壳/来源合同不合法；422 `POD_PROJECTION_INSPECTION_INVALID`为实际输入、数值或身份不匹配；503 `POD_PROJECTION_INSPECTION_BUSY`为共享槽繁忙（retryable=true）；504 `POD_PROJECTION_INSPECTION_TIMEOUT`为子进程超时、本次未核验。失败不泄露文件路径。父进程信任服务自有进程的数值计算，不宣称对恶意执行器独立证明。

`GET /pod-projections/contracts`返回的`projection_identity_validation`字段说明此入口与限制。每个应用进程与原POD计算共享一个CPU槽，不排队、不自动重试。子进程30秒、请求/报告各2MiB；父进程重读文件不含在30秒内，不是端到端SLA或压力验收。重复调用不创建登记/订单/Run，但每次重新读取和计算；不接受客户端上传成功报告跳过验证。

统一订单已自动接同一投影身份阶段，无需先调用独立接口再上传报告；完整[生产单只预检样例](../examples/pod_projection_preflight/README.md#完整生产单只预检)可直接使用。只有同次完整提交前汇总通过才影响`submission_ready`，独立接口返回不能单独授予资格；前端明确展示身份与运行后误差/完整执行未验证的区别，后端不直接导入内部Python。正式执行继续独立重验，身份通过不能替代业务验收。

### POD独立制品登记与下载（会计算和写入，不是预检）

需要算法订单/Run、幂等受理和失败重试时，使用4.3的生产订单流程。以下独立入口适用于明确要求同步获得POD制品的调用方，不是生产订单的前置步骤，不创建订单/Run，不能把`artifact_id`当`job_id`去轮询。

| 根入口 | 请求字段（精确外壳） | 成功响应 | 数值行为 |
|---|---|---|---|
| `POST /pod-projections` | `source`、`basis`、`sample_period_seconds` | HTTP201，`artifact`与`provenance` | 固定源算子与已有基底构建投影，不拟合基底 |
| `POST /pod-identifications` | `basis`、`training`、`evaluation`、`sample_period_seconds` | HTTP201，`artifact`与`report` | 实际最小二乘辨识及独立轨迹评估，不重新拟合基底 |

两个POST均非幂等；响应未知时不能盲目重试，也不能自行添加`idempotency_key`（请求不接受该字段）。每次成功生成新制品ID。需要任务级幂等/恢复时应在提交前选择生产订单流程，不能在结果未知后自动切换流程重复计算。后端保存完整制品引用、版本、摘要和报告；前端区分只读检查、构建登记和生产任务，不将HTTP201等同于业务发布批准。

下例复用前文生成的完整合成请求，**只在明确要构建登记时执行**，不启动服务。远程调用须由后端先物化到算法服务可读的授权位置，URI不能是浏览器本机路径。

```powershell
$base = 'http://127.0.0.1:8000'
# 投影预检多一个trajectory；构建登记只选三个字段，不能原样提交预检正文。
$projectionInput = Get-Content '.artifact-work/pod-projection-preflight-demo/request.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$build = @{source=$projectionInput.source; basis=$projectionInput.basis; sample_period_seconds=$projectionInput.sample_period_seconds} | ConvertTo-Json -Depth 100
$projection = Invoke-RestMethod -Method Post -Uri "$base/pod-projections" -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($build))
$projectionId = $projection.artifact.artifact_id
Invoke-RestMethod "$base/pod-projections/$projectionId"
curl.exe -fS "$base/pod-projections/$projectionId/model" -o projection.zip

# 辨识外壳与预检相同，但根POST实际拟合并登记，不是只读操作。
$identification = Invoke-RestMethod -Method Post -Uri "$base/pod-identifications" -ContentType 'application/json' -InFile '.artifact-work/pod-inspection-example-01/request.json'
$identificationId = $identification.artifact.artifact_id
Invoke-RestMethod "$base/pod-identifications/$identificationId"
curl.exe -fS "$base/pod-identifications/$identificationId/model" -o identification.zip
```

查询/下载对应`GET /pod-projections/{artifact_id}`、`GET /pod-projections/{artifact_id}/model`与`GET /pod-identifications/{artifact_id}`、`GET /pod-identifications/{artifact_id}/model`，下载是ZIP而非ONNX。核对下载字节SHA256与`artifact.checksum`，不要修改来源摘要掩盖不匹配。投影与辨识分别为`pod-source-projection-v1`和`pod-identified-discrete-v1`，不可互换。读取已登记辨识包不重新拟合；原来源随后不可用不等于登记包损坏，但也不授予修改历史来源或恢复任务的许可。

查询/下载缺失为404 `POD_REGISTRATION_NOT_FOUND`或`POD_IDENTIFICATION_NOT_FOUND`；损坏为422 `POD_REGISTRATION_INVALID`或`POD_IDENTIFICATION_REGISTRATION_INVALID`，停止使用，不回退重训。构建503 `POD_BUILD_BUSY`/`POD_IDENTIFICATION_BUSY`表示共享CPU槽繁忙，504 `POD_BUILD_TIMEOUT`/`POD_IDENTIFICATION_TIMEOUT`表示计算未完成；不排队、不承诺端到端30秒。结合错误码和retryable处理，未知响应不能当作未登记。

服务在自有目录写入并校验后发布登记，外部团队不得直接写内部目录或记录。本期验收含正常重新打开、受控发布失败与篡改，不代表机器断电持久性或对恶意维护者的认证。摘要绑定字节与声明，不认证物理来源、实验真实性、稳定性或业务精度。数据提供方负责真实组归属、坐标顺序、单位与版本；算法拒绝不一致、重复轨迹及不可辨识输入，不自动换算、重排或用正则化掩盖秩不足。

### POD三种计算与样例选择

页面不要把下列三种操作合并成一个含义不明的“POD训练”。它们复用降维思想，但输入、学习内容和交付合同不同：

| 组件/操作 | 输入和实际计算 | 是否学习新内容 | 对接注意事项 |
|---|---|---|---|
| `PODReducer.fit`（库内核，不是新增HTTP路径） | 从`(N,D)`快照减均值后做SVD，学习`field_mean`和`basis(D,r)`；encode输出系数，forward输出重构全场 | 学习基底，无神经网络优化器 | `n_modes`显式指定时优先，否则按`energy_threshold`选模态，内核默认0.99；页面可配置范围仍取所选组件/执行器能力，不直接暴露Python调用 |
| `PODProjection` | 固定连续源算子、已有`basis/mean`和周期，构建离散投影 | 不学习基底，不辨识动力学 | `POST /pod-projections/validate`仅验证实际包身份；根POST构建登记，生产订单另行提交 |
| `PODIdentification` | 固定`basis/mean`和训练轨迹，最小二乘辨识离散仿射动力学；独立轨迹验收 | 学习动力学，不重新拟合基底 | `POST /pod-identifications/validate`仅检查训练设计的数值前提；根POST才拟合、评估并登记 |

辨识预检的SVD不求解模型权重；验收轨迹不进入训练设计矩阵。即使预检通过，正式拟合仍检查自己的最小二乘秩，不能由前端缓存一次成功后永久跳过检查。投影预检虽然`training_performed=false`，仍会构建并回读内存包以核对摘要，不能解释为“没有计算”。两者均保留`full_execution_verified=false`，不是业务发布批准。

需要本机完整合成演示时，在仓库根目录使用**现有Python 3.8环境**运行以下命令；仅在明确允许计算时执行，不是页面预览或只读预检命令，不会安装或启动监听服务：

```powershell
python -m scripts.run_pod_projection_example --output-dir .artifact-work/pod-projection-chain-demo
python -m scripts.run_pod_identification_example --output-dir .artifact-work/pod-identification-chain-demo
```

每个输出目录必须不存在；重复运行应选新的目录，不删除旧目录绕过保护。两个样例都先同步登记制品，再提交一个新生产订单并查询Run结果，因此不是只生成请求文件。投影样例使用固定基底、不拟合；辨识样例先从4×2训练状态学习基底，再以3个训练转移辨识，另3个转移独立验收，验收数据不参与基底学习。这项样例准备行为不代表辨识HTTP接口会替调用方学习基底。

输出保留`build_request.json`、`registration.json`、`production_order.json`、`production_run.json`及下载ZIP，供前后端理解同步制品ID与异步Run ID的区别；示例URI只适用于生成它们的本机，跨机器接入须重新物化并核验字节与声明。`PODReducer`内核的ONNX重构一致性测试，不表示投影/辨识接口支持ONNX交付；后两者仍按各自ZIP合同使用。合成样例精度不代表实际工况资格。

### POD评估指标展示与验收解释

投影`POST /pod-projections/evaluate`返回`metrics.state_error`和`metrics.output_error`，配合`coordinates.states/outputs`按相同索引读取名称与单位。辨识登记报告中的`report.fit`是仅训练数据的拟合诊断，`report.evaluation[].metrics`才是逐条独立验收轨迹的自由推进误差；不能用训练残差替代验收误差。

| 字段/位置 | 前端中文名 | 展示规则 |
|---|---|---|
| `rmse_per_coordinate` | 各坐标均方根误差 | 与对应坐标相同物理单位；不混合不同单位求总RMSE |
| `max_abs_per_coordinate` | 各坐标最大绝对误差 | 与对应坐标相同物理单位 |
| `relative_l2_per_coordinate` | 各坐标相对L2误差 | 无量纲；null显示“未定义/不可有限表示”，不是0或通过 |
| `initial_projection_residual` | 初态投影残差 | 展示被固定基底丢弃的全阶坐标分量；输出误差小不代表所有状态重构准确 |
| 模型卡`evaluation.per_variable` | 各物理量验收误差 | 辨识`aggregation=maximum_over_evaluation_trajectories`，对每个坐标/指标取各验收轨迹最大值，不是均值 |
| 节点摘要`max_output_relative_l2` | 最大输出相对L2误差 | 仅全部相关输出相对误差可定义时出现；字段缺失不能补0 |

相对误差的参考坐标全零而误差非零时为null；若误差恰为零则返回0（包括预测/参考均零）。数值比值无法有限表示也可为null。下例只是误差函数示意，不是完整HTTP响应或真实业务验收：参考两行均为`[0,0]`、预测两行均为`[0,2]`。

```json
{
  "rmse_per_coordinate": [0.0, 2.0],
  "relative_l2_per_coordinate": [0.0, null],
  "max_abs_per_coordinate": [0.0, 2.0]
}
```

后端保留数组顺序、null、坐标单位和逐条来源身份，不自行填零或合并指标；前端明确区分拟合诊断、单轨迹评估和模型卡最差值。`evaluation_scope=supplied_trajectory_only`仅针对所给轨迹，不证明稳定性、其它工况或业务发布资格。验收规则应指定物理量与单位，并以服务实际验收结果为准，不能单凭HTTP200/201或某个误差很小自行判定全部达标。

### 普通FieldSurrogate恢复（194安全收紧）

交付状态以[当前候选摘要](BASE-03b_安装交付一致性.md)和[当批验收计划](算法服务演进计划.md)为准；229/230及195等历史批次仅是实现与检查经过，不是当前候选或目标环境的通过证明。调用字段不因文档校准而变化，前端无新增准入开关。

沿用`POST /jobs/{job_id}/retry`和既有请求字段；202是新Run受理，不是恢复成功，后端须轮询终态。普通固定组合只恢复指定来源，缺失/损坏检查点、缺装配凭据或装配变化时明确失败，不借用其它任务、不静默重训。内部`assembly_sha256`不可由前后端传入或补造，文件校验通过不能代替执行重验。原历史推理模型保持，候选路径根装配合同不变；普通恢复仍会重新计算装配作一致性核对，不是零拟合仅交付模式。[请求示例、拒绝处理及数据边界](FieldSurrogate候选模型开发分解.md#普通固定组合恢复边界194修复)。

### RBF自动选参与误差展示（193数值修复）

独立`RBFLifter`仍使用`POST /production-orders`，选择[原配方](../configs/recipes/reconstruction_rbf.yaml)，将[五数组NPZ](../sample_data/minimal_rbf_reconstruction/README.md)绑定到`lifter.interpolation_data`，按返回的`job_id`查询任务、模型卡和ONNX；没有新增RBF专用HTTP入口。修改配方节点`parameters`，而不是把下列对象作为完整生产请求：

```json
{"c": null, "ridge": 0.000001, "field_variables": []}
```

`c=null`使用拟合样本的留一交叉验证（LOOCV）选择形状参数；显式有限正数`c`跳过选参。`GET /jobs/{job_id}/card`中`extra.fit_report.c`记录实际值，`extra.fit_report.loocv_error`与任务`summary.loocv_error`记录选参误差；显式`c`时后者为null，页面应显示“未计算”，不能填0。该误差不是独立验证误差，不能直接作为业务发布资格；验收仍读取实际验证指标及`acceptance_status`。无验收规则不等于已经验收通过。

193工作区修复了逆矩阵负对角线被错误截成正数的问题：现在保留符号，零分母或非有限评分明确拒绝，不生成伪造的有限误差。修复会改变自动选参的误差，也可能改变所选`c`与新算子；显式指定`c`的构建路径未变。FieldSurrogate默认样本选参复用此内核，也在影响范围内，不能把旧模型与新训练的指标变化直接解释为数据退化。

前后端保存实际参数、报告及算法交付身份，不自动重训旧Run或覆盖旧ONNX。数据提供方保持坐标顺序、数据版本和拟合/验证角色，不能修改数据掩盖结果变化。原冻结157候选仍含此缺陷，193工作区修复尚待新的交付候选封装与一致性验收；旧包通过的测试不证明已包含修复，版本号相同也不能替代源码/包摘要核对。

### 4.3 显式提交与查询（此步骤会启动真实训练）

只有用户确认配置且预检满足要求后才执行：

```powershell
$accepted = Invoke-RestMethod -Method Post -Uri "$base/production-orders" -ContentType 'application/json' -InFile "$requests/production-order.json"
$job = $accepted.job_id
$order = $accepted.order_id
Invoke-RestMethod "$base/production-orders/$order"
Invoke-RestMethod "$base/jobs/$job"
Invoke-RestMethod "$base/jobs/$job/stages"
Invoke-RestMethod "$base/jobs/$job/events"
curl.exe -N "$base/jobs/$job/logs"
```

`202` 响应包含 `order_id`、`job_id`、`status`、`idempotent_replay`、`delivery_capability`。ID 必须取真实响应；幂等重放可能返回已经终止的任务，不应要求状态总是 pending。

成功后先查任务和模型卡，再按真实交付格式下载：

```powershell
Invoke-RestMethod "$base/jobs/$job/card"
curl.exe -fS "$base/jobs/$job/model" -o model.onnx
```

输出路径只是调用者本地文件，不是算法任务目录。测试下载文件存在不代表精度达标或生产批准。

### 4.4 取消、失败恢复与独立重训

这三项是不同用户操作，不要依次自动执行。取消时必发 JSON，只有 `reason` 可省略。没有原因也要发 `{}`，漏正文返回 422；任务已结束返回 409，重新查询实际终态。

```powershell
# 向活跃任务请求取消；随后重新查询状态，不以响应到达当作已停止。
Invoke-RestMethod -Method Post -Uri "$base/jobs/$job/cancel" -ContentType 'application/json' -Body '{"reason":"用户停止本次测试"}'

# 仅对适用的 failed Run：先预检，再按相同冻结配置重试。
# 若刚才取消成功，应停止，不能对此 canceled Run 执行以下 retry。
$retry = '{"idempotency_key":"example-retry-001","reason":"修复外部文件可用性后重试"}'
Invoke-RestMethod -Method Post -Uri "$base/jobs/$job/retry/validate" -ContentType 'application/json' -Body $retry
Invoke-RestMethod -Method Post -Uri "$base/jobs/$job/retry" -ContentType 'application/json' -Body $retry

# 独立用户操作：复制允许的来源配置建立 fresh 新单，不继承学习权重。
Invoke-RestMethod -Method Post -Uri "$base/jobs/$job/retrain" -ContentType 'application/json' -Body '{"name":"独立重新训练","idempotency_key":"example-retrain-001"}'
```

恢复请求不传新训练参数、检查点路径、祖先数组或新预算；TPE 使用对应专用恢复接口，不能套通用 retry。微调使用 candidates，不能用 retrain 代替。不可恢复时向用户说明原因，不静默改为从头训练。

#### POD投影／辨识的失败重试边界

这两种算法没有优化器断点续训。统一使用上述`POST /jobs/{job_id}/retry`，正文只传幂等键和原因；保留原订单的数据版本、摘要和参数，新Run不覆盖失败Run。

| 来源情况 | PODProjection投影 | PODIdentification辨识 | 外部团队应如何展示 |
|---|---|---|---|
| 节点成功回执及可复用阶段完整，后续交付失败 | 重新验证固定输入和产物；满足条件才复用完成阶段 | 重新执行固定基底的最小二乘及验收，不复用完成阶段 | 失败重试，不统称断点续训或仅交付 |
| 节点在计算前、发布前或发布后直接退出，监督服务已观察失败 | 没有成功回执的文件不能作为成功阶段；新Run重建 | 新Run重新辨识与验收 | 原Run保持failed，即使内部目录已有ZIP也不能下载为成功模型 |
| 固定基底或其它输入字节变化 | 原固定摘要不匹配时拒绝执行/交付 | 同左 | 不自动修改摘要、不换键绕过；需要新数据版本时另建合法生产单 |
| canceled或succeeded Run | 不适用通用失败retry | 同左 | 不把取消后的重新操作当作失败恢复 |

`202`只表示重试受理，仍须查询新`job_id`到终态，再读取模型卡和下载接口；不可据预检或受理响应提前认定文件仍有效。相同来源及相同幂等键重放返回同一新Run，不重复派发。恢复时原输入物化副本必须可用，数据方与后端不得覆盖既有版本。

当前源码还要求POD节点建立父进程退出约束；`execution_mode=process`时，中间Run进程同样受约束。Windows使用Job，Linux使用父进程退出信号及启动时父身份复查；Windows无法建立所需Job时在放行算法前失败，不静默降级到无约束执行。不新增依赖或修改数值算法，适用范围为当前Windows/Linux本机进程链；不保证其它系统可运行。

POD03c2已将内部进程身份/持久记录接入真实生产启动：在隔离Run及节点执行门放行前提交Run绑定，失败时不放行并保留残留证据。POD03c3在此基础上接入下述公共重试停止准入，本批双平台实际验收见[计划](算法服务演进计划.md)。前后端不得传入PID、停止状态、记录路径、内部令牌或自行计算的证据摘要来获得许可，原请求字段不变。外部团队仍按原订单/Run ID调用，不访问算法内部SQLite或为此维护数据库表。

节点退出及服务突然退出的实际验收范围见[当前计划](算法服务演进计划.md)。HTTP没有新增客户端持久停止凭据字段。历史旧Run的所有权/停止未知、机器断电、数值内核中强杀和跨环境仍未完成；启动后将孤儿任务标为failed，也不等于已证明旧进程停止。不要仅因服务重启就由前端自动批量重试。这里没有新增API、后台自动恢复或生产部署承诺。

### POD失败重试停止准入（POD03c3）

适用独立`PODProjection`和`PODIdentification`。服务读取自己维护的Run/原订单及逐代启动记录，核对记录摘要、请求绑定、服务/适用隔离Run/节点的原进程身份和当前停止观察。最多64代，超过限制拒绝，不省略祖先。未闭合调用要求原服务也停止；正常已返回调用允许服务继续提供其它请求。已经进入调用者若记录缺失/篡改、启动意图未闭合、宿主范围改变或原执行进程仍存活，不能授予新重试资格。

POD03c4新增另一种内部证据：登记时存在、同库事务已关闭的**未调用许可**。仅这种证明可以使队列拒绝/执行前失败的Run进入重试检查；并非“没有启动记录就是没运行”。关闭与进入算法互斥，旧服务即使还活着，其迟到回调也不能消耗已关闭许可。历史缺少此许可的Run不会自动补造。全祖先身份、提交事务和实际执行前复验不变；专项当前状态与证据见[计划](算法服务演进计划.md)。

后端先调用只读预检（不创建Run、不执行投影/辨识、不清理文件）：

```bash
curl -X POST "$DSNNML_URL/jobs/$FAILED_RUN_ID/retry/validate" \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"pod-retry-001","reason":"修复交付环境后重试"}'
```

通过时仍应读取完整报告，关键字段为：

```json
{
  "eligible": true,
  "checkpoint_eligibility": "not_evaluated",
  "idempotent_replay": false,
  "checked": ["failed_source", "idempotency", "order_snapshot", "device_admission", "production_graph", "pod_source_authority", "pod_stopped_lineage", "pod_launch_records"],
  "pending_checks": ["data_artifacts", "completed_stage_integrity", "runtime_compatibility", "device_capacity", "execution_recheck", "actual_recovery"],
  "issues": []
}
```

以上是关键字段节选，不是额外请求体。随后使用**完全相同的幂等键和原因**正式提交：

```bash
curl -X POST "$DSNNML_URL/jobs/$FAILED_RUN_ID/retry" \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"pod-retry-001","reason":"修复交付环境后重试"}'
```

成功受理仍为202；事务会固定全部来源快照，排队后执行前重新检查。预检不是长期许可证，文件或来源随后变化可导致新Run在执行前失败，不会偷偷运行算法。相同请求已有Run时返回既有任务、不会重新派发；此时`idempotent_replay=true`不表示再次证明来源安全。

拒绝时，预检返回200、`eligible=false`及`issues[0].code="POD_RECOVERY_NOT_READY"`；正式新重试返回409、`error.code="POD_RECOVERY_NOT_READY"`，附中文提示。前端展示原因并停用这次新重试，后端交算法维护者核对，不要通过更换幂等键、补造PID/摘要或修改原订单绕过。无可信启动/停止证据且无已闭合未调用许可的历史Run、尚未闭合的排队失败仍拒绝，闭合由算法服务维护，不由外部团队实现。

### 普通重启中断任务停止阻断（SAFE-01c）

#### 搜索终态与停止证明（SAFE-01c3）

CNN串行有限候选HPO也使用已有retry接口，但**搜索日志的failed/canceled/completed不是监督停止证明**。无合格回执时，即使有检查点或模型文件，也不得自动放行；这包括“搜索完成、最终Run提交失败”的来源。正常新建搜索、受控并行及专用TPE合同不因此改变。

```bash
curl -X POST "$BASE/jobs/$SOURCE/retry/validate" -H "Content-Type: application/json" -d '{}'
```

无回执时HTTP200响应关键字段（节选）：

```json
{"eligible":false,"checkpoint_eligibility":"not_evaluated","issues":[{"code":"HPO_RECOVERY_NOT_READY","description_zh":"HPO恢复来源、监督凭据、检查点、数值状态或剩余预算未通过检查；未创建新任务。"}]}
```

同条件`POST /jobs/{id}/retry`（例如`{"idempotency_key":"search-retry-01","reason":"恢复原搜索"}`）返回409及`error.code="HPO_RECOVERY_NOT_READY"`，不创建新Run。该错误还可能表示来源、数值或预算检查失败，前端不能仅凭此码断言唯一原因是“缺回执”。若已受理后证据变化，新Run会在实际候选导入/训练前失败；同键重放只取既有Run，不再次执行，202不代表恢复成功。

后端：保留每代Run、原错误和幂等键，调用预检/提交/状态接口，不传PID或自行补回执。前端：展示“恢复条件未满足”与实际原因，不把搜索日志终态当完成或停止，不自动改为fresh/retrain。数据方：保留原数据版本、摘要和物化副本，不重签损坏数据或删除部分产物。算法服务负责资格与累计预算；新执行Windows和Linux CPU串行恢复分别按下节凭据合同限定开放，不把底层SDK数值恢复当生产许可。完整边界见[HPO指南](CNN自定义架构HPO接入指南.md)及[当前计划](算法服务演进计划.md)。

#### 新执行串行搜索终态恢复（SAFE-01c4）

范围：同实现身份的Windows CPU独立CNN串行有限候选HPO/ONNX，服务默认隔离节点本次真实执行产生v1.2监督凭据。正常报错、完成候选后导出/发布失败，以及节点成功但Run最终登记失败，均可进入原有恢复检查；不是任意失败都可恢复。v1.2不追认旧无回执Run；新增Linux v2.0与Windows终态硬退出v1.3范围见下节，GPU及取消Run仍不开放。

调用顺序不变（URL中的job_id替换为失败Run，幂等键由平台生成）：

```bash
curl -X POST "$DSNNML_URL/jobs/$JOB_ID/retry/validate" -H "Content-Type: application/json" -d '{}'
curl -X POST "$DSNNML_URL/jobs/$JOB_ID/retry" -H "Content-Type: application/json" -d '{"idempotency_key":"cnn-terminal-retry-001","reason":"按原方案恢复交付"}'
curl "$DSNNML_URL/jobs/$NEW_JOB_ID"
```

预检成功返回HTTP200且`eligible=true`，仍不能代替执行时复验；提交接受为HTTP202，使用返回的`job_id`轮询。若缺少合格凭据/来源/检查点/剩余预算，预检为HTTP200、`eligible=false`、`issues[].code=HPO_RECOVERY_NOT_READY`，提交为HTTP409、`error.code=HPO_RECOVERY_NOT_READY`，不创建新Run。排队后证据改变则已接受Run转failed，不悄悄新训练。

成功Run的`summary.resumed_candidate`说明未完成候选恢复点；`resumed_trials`表示已完成候选复用数量；`search_budget.prior_elapsed_seconds`与`reserved_epochs`保留累计消耗；`supervised_exit_recovery`标明来源及监督依据。仅交付恢复不新增训练epoch，但仍受时间预算限制。前端不得将exitcode=0、日志completed或预检通过显示成最终模型已交付，须等待Run成功并读取模型接口。

后端不传监督文件、PID或“已停止”布尔量，不手工修改Run/摘要；算法服务产生并核对原请求、实际响应、搜索日志和所属空进程树。数据团队保留原数据版本、摘要及可访问物化副本；来源检查点、部分产物和监督文件由算法服务保留，本批不做业务资产管理/审批或删除。

#### 搜索服务退出与Linux开放边界（SAFE-01收尾）

SAFE-01收尾：新执行的独立CNN、CPU/ONNX、串行有限候选HPO（workers省略或1）已支持Linux v2.0持久监督和原接口恢复；服务或独立Run退出后，只有原监督者完成所属后代停止、原请求/日志绑定及累计结算才可能获准。Linux逐代核对祖先并在事务中预留唯一后继，不允许换幂等键分叉重复使用预算；同键重放仍返回原Run。Windows新增v1.3终态日志提交后硬退出凭据，既有v1.2正常返回合同保留；旧v1.0/v1.1不扩阶段。无凭据、部分写入、监督者强杀、平台/身份不符、预算耗尽均拒绝，不补旧凭据、不静默重训。只有failed Run可申请，用户取消Run仍拒绝；Linux并行/异常/TPE、GPU和整机故障恢复不自动开放。最小CPU/HTTP实际记录见演进计划及`.artifact-work/safe01-final-closure.json`，旧冻结包不含本增量。

不增加公开接口或请求字段，沿用以下调用。`eligible=true`只表示当前受理检查通过，执行时仍重验；前端不能显示为“保证恢复成功”。

```bash
curl -X POST "$DSNNML_URL/jobs/$FAILED_RUN_ID/retry/validate" \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"search-resume-001","reason":"继续原失败搜索"}'
```

HTTP200关键字段节选（不是完整响应）：

```json
{"eligible":true,"checkpoint_eligibility":"not_fully_evaluated","pending_checks":["runtime_compatibility","device_capacity","execution_recheck","actual_recovery"]}
```

```bash
curl -X POST "$DSNNML_URL/jobs/$FAILED_RUN_ID/retry" \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"search-resume-001","reason":"继续原失败搜索"}'
```

首次受理HTTP202，返回新`job_id`、`source_job_id`、`root_job_id`和递增`attempt`；同键同请求返回原Run及`idempotent_replay=true`，不重复派发。随后查询`GET /jobs/{job_id}`及原事件/模型接口。停止凭据、数值或剩余预算不合格：预检200/eligible=false，提交409/HPO_RECOVERY_NOT_READY；幂等或恢复链占用冲突以实际error.code为准，不能换键绕过。取消Run仍返回JOB_NOT_RETRYABLE。

算法侧负责持久监督、祖先/累计预算、事务预留、训练状态验证和实际执行。外部后端只保存订单/Run关联、幂等键及错误，不能上传PID、停止凭据、内部claim或“已停止”标记；前端展示“预检通过但待执行复验”“来源不可恢复”等实际状态，不自动切fresh/retrain。数据团队保持原数据版本/摘要及可访问物化副本；来源、检查点、监督证据和部分产物由算法服务保留，本轮不实现业务资产审批或删除。

#### 普通CPU任务的停止准入

当前工作区补强通用重试：普通任务被服务重启标为失败，不代表它及旧执行已经停止。原任务或祖先有服务端未证实停止标记时拒绝新恢复；POD/导入CNN/搜索/受控训练仍遵循各自专用合同。本次不增加接口或请求字段，客户端不能上传停止证明、内部标记或PID。

```bash
curl -X POST "$DSNNML_URL/jobs/$FAILED_RUN_ID/retry/validate" \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"retry-after-restart-001","reason":"申请恢复原失败任务"}'
```

HTTP200响应关键字段节选（不是完整响应）：

```json
{
  "eligible": false,
  "checkpoint_eligibility": "not_evaluated",
  "checked": [],
  "issues": [{"code": "RECOVERY_STOP_UNVERIFIED", "description_zh": "原任务或祖先曾因服务重启中断，缺少可信停止凭据；拒绝恢复，不自动重新训练。"}]
}
```

同一条件直接调用`POST /jobs/{id}/retry`，返回HTTP409及`error.code="RECOVERY_STOP_UNVERIFIED"`，零新Run。若已受理后阻断才出现，执行前复查会令该Run失败，`202`不能视为已恢复；既有幂等键只返回原Run，不再执行。

SAFE-01c2补充：默认隔离服务的普通本机CPU Run在执行前持久登记服务身份、启动意图、Run/节点身份和请求绑定，复用退出联动；恢复时重新观察原进程并逐代核对来源。正常监督收尾和服务退出后的来源均需通过该检查。没有新合同凭据的旧失败任务、未完成绑定的意图或未知身份仍拒绝，不补写旧凭据。范围仅为`recorded_processes_only`，不是任意后代树停止证明；GPU、自定义进程内SDK及专用搜索等合同不因此获得资格。

使用现有接口，**不要添加任何凭据请求字段**：

```bash
curl -X POST "$BASE/jobs/$SOURCE/retry/validate" -H "Content-Type: application/json" -d '{}'
```

例如满足停止准入时的响应关键字段（节选，省略既有字段）：

```json
{
  "eligible": true,
  "checkpoint_eligibility": "not_evaluated",
  "checked": ["failed_source", "idempotency", "order_snapshot", "device_admission", "production_graph", "ordinary_source_authority", "ordinary_launch_records", "ordinary_recorded_processes_stopped"],
  "pending_checks": ["checkpoint_integrity", "data_artifacts", "runtime_compatibility", "device_capacity", "actual_recovery", "execution_recheck"],
  "issues": []
}
```

用户明确选择恢复后，后端提交`POST /jobs/{id}/retry`，请求例如`{"idempotency_key":"recover-20261111-01","reason":"继续原失败任务"}`；202返回新Run ID，随后轮询`GET /jobs/{id}`。受理事务固定祖先观察；排队后变化会在执行前拒绝，202不是恢复成功。`eligible=true`也不承诺检查点可恢复，更不承诺重新训练。

外部后端保留Run ID、幂等键、请求和原错误，交算法维护者核对；不能清除标记或修改算法内部SQLite。前端分别显示“停止准入已通过，待检查点/执行验证”与“旧执行停止状态未证实，暂不能恢复”，不要展示“所有后代已停止”或自动切换fresh/retrain。数据方保持来源版本和部分产物稳定，不通过重签、删除或重新生成文件绕过。没有可信未启动记录时，目录缺失/pending也不足以放行。普通新建订单训练策略不变；旧失败来源不能继承新合同资格。

同来源、同幂等键的**已登记重试重放**只返回已有Run，不再次派发；原凭据后来不可用，也不能据这次重放响应推断当前仍具备新恢复资格。新建另一代或新键重试仍须核验全部祖先。预检中的`checkpoint_eligibility=not_evaluated`也不是“已有完整检查点”；POD停止准入只说明可进入后续检查，不承诺阶段复用。前后端应分别显示“恢复资格”“已登记任务”和“实际执行结果”，不要把三者合并。

排队故障可能在订单/Run已经登记之后才返回服务错误，不应据HTTP错误认定“未创建任务”。后端保留原请求与幂等键：同一提交重放用于取得既有Run（不重新派发），再按`GET /jobs/{id}`确认。若为failed，使用上面的独立retry预检和新重试键；若为canceled，不提供直接retry按钮。本批不把底层队列异常改造成新的稳定公开错误码，也不承诺任意500均能安全重放不同内容。前端无需理解或编辑内部`pod_dispatch_gate`；数据团队仍须提供原版本、摘要及可物化输入，不能用改写旧数据代替恢复。

POD03c5取消与连续恢复验收不改变接口：`POST /jobs/{id}/cancel`请求例如`{"reason":"用户停止本次生产"}`，受理后仍按`GET /jobs/{id}`区分canceling与canceled。节点配合退出或监督宽限后停止，最终canceled均无公开交付、重启后仍不可retry；不要把canceling展示为已停止，也不要为取消任务自动提交重试。失败任务连续重试到第三代已完成最小真实CPU/HTTP验收，前后端保存每代Run ID并分别显示，不覆盖原失败记录。取消测试用有限等待节点控制时序，连续硬退出测试使用真实最小投影/辨识计算；不代表任意数值内核、进程树、64代性能或机器断电已验证。算法侧负责证据与状态，外部业务审批仍由平台负责。

63批在固定候选上两平台各58项通过，补验启动放行、同库未调用许可竞争、迟到回调、三代队列失败及协作/强制取消。特别注意：旧服务进程仍存活时，只有服务端已关闭且从未调用的许可，才能证明该调用不会再启动；这不等于证明旧进程退出，也不能扩展为执行中任务的停止证明。关闭许可失败时先拒绝恢复，重启修复闭合后保留原错误再判断；外部团队不能补造许可。取消状态无论闭合发生于取消时还是重启时都保持canceled，retry预检eligible=false、正式retry为409，同键原订单重放仍返回原取消Run而非新执行。实际取消使用有限等待节点，不是任意数值内核的中断保证。完整证据及未验边界见[演进计划](算法服务演进计划.md)。

这些检查不是数据/数值结果或业务发布许可。投影完成阶段仍需按固定输入及制品身份复验后才可复用；辨识仍重新执行CPU最小二乘，不宣称断点训练或优化器恢复。外部数据方需保留原版本、摘要和可访问物化副本；算法侧维护内部Run/证据，外部后端维护业务关联，前端负责展示及原接口调用。

## 5. 状态、事件、下载与错误

228补强本机节点进程的成功结果校验：外层request_id正确仍不足以接受成功，内部component/node_id/stage_id必须与本次请求一致，否则在发布成功证据前拒绝并按既有错误路径处理，不启动替代训练。外部HTTP请求/响应Schema不变；后端保留原Run和错误，前端展示实际失败，不靠改节点ID或更换幂等键绕过。此处是算法内部进程传输合同，不是新前端字段或外部Worker API；229新候选已包含修复，Windows/Linux包内节点、预算及选定恢复/交付检查通过；完整版本和本节所有接口并非本批重验范围，采用时核对交付摘要，不继承215旧结果。

内部检查点索引仅用于寻找候选：命中组件/节点/执行指纹及epoch不表示文件字节、模型状态或恢复资格已经通过。索引查询可能清除指针已不存在的索引行，但不因此删除来源检查点或补造凭据；索引数据库自身不属于“整目录字节不变”的承诺。外部团队不读取或编辑checkpoint_index.sqlite3，用公开状态/恢复接口确认资格。

旧epoch检查点保留清理默认关闭；显式启用的内部维护按身份、年龄、数量和保护Run处理，会实际删除符合条件的文件，不等于通用业务资产清理接口或任意祖先引用保护证明。外部后端不能因索引为空、cache miss或任务失败自行删Run；前端不暴露内部清理选项为训练参数；数据方仍保留原数据版本及摘要。227批仅在测试自建目录核验保留/删除、无效指针处理和双线程首次建库，不在真实jobs目录运行清理，也不声称生产引用协调已完成。

阶段读取与执行策略是服务内部机制，不是外部调用参数。父FieldSurrogate阶段读取在解码前后核对Run状态、唯一阶段记录和制品绑定；即使状态仍为succeeded，读取期间记录或导出文件变化也可能拒绝本次读取，不能以先前成功覆盖本次错误。外部后端保留来源job_id和原错误，前端展示“来源已变化，当前不可复用”，不要改摘要或请求静默重训。226批新增的是内部读取时变化注入检查，数值解码为替身，不代表新增HTTP能力或任意篡改证明。

节点后端由算法服务选择；执行器支持某组件不等于该组合通过生产准入，也不证明实际子进程已停止。服务端指定后端仍受隔离开关/本地活动载荷约束，这些内部选项不提供为前端训练参数。阶段缓存miss后的内部模拟节点执行，不得解释成公开retry或仅交付恢复允许重训；来源身份、祖先、预算及深层状态校验仍以对应生产/恢复合同为准。

阶段缓存不等于恢复许可：`GET /jobs/{job_id}/stages`中的`cache_reusable`或既往`cache_hit`描述阶段制品及该次执行观察，不能单独授权下一次恢复，也不保证损坏产物可通过重训补齐。外部后端必须使用对应生产/恢复接口，保留订单、Run、数据版本和来源身份；前端不直接调用内部执行器。231固定229包内120项共享合同两平台通过，其中缓存miss调用模拟节点；这不是公开“仅交付恢复”允许静默重训的合同。230普通Field有效/坏源及Joint自身恢复另有实际CPU/HTTP证据，已有用户任务的祖先、累计预算和最终复验要求不变。

进程诊断不等于恢复资格：若响应包含`process_termination`，`process_terminated=true`只说明被监督的直接进程已结束。`backend="direct_process"`且`tree_termination_succeeded=false`表示进程树终止失败后使用直接进程回退，不能展示为“所有子任务已安全停止”。外部后端仍须调用适用的恢复预检/提交入口，由算法服务核验来源、祖先及停止证据；不能把状态改为failed或补传PID绕过。`canceled`也不因存在检查点变成可retry。隔离的部分产物和检查点由算法服务保管，前端不得当作正式下载结果，外部数据方不负责清理算法工作目录。

隔离执行器的内部JSON结果当前上限为16 MiB（含封装字段及UTF-8编码开销），超限、未完成JSON、请求身份/版本不匹配或异常子进程退出均拒绝，不截断后冒充成功。该限制不是HTTP上传数据集或模型下载的大小上限，也不是前端新增参数。大结果应作为算法制品管理；外部调用方按真实任务错误处理，不自动用新键重复启动。64批采用模拟runner验证这项传输边界及共享生命周期，不能替代各算法数值验收，见[计划](算法服务演进计划.md)。

| 内容 | 正确用法 |
|---|---|
| `pending/running/canceling` | 尚非终态；正在取消不表示已停止；TPE 还可能以 `cancel_requested` 表达请求已记账 |
| `succeeded/failed/canceled` | 终态；成功后还要核对验收和真实制品；失败/取消不公开最终模型冒充成功 |
| `GET /jobs/{job_id}` | 权威状态读取；推荐前端经后端 2～5 秒轮询，失败退避，终态停止；这是接入建议，不是服务推送保证 |
| `GET /jobs/{job_id}/events` | 返回 JSON 数组的事件快照；不是 SSE、不是分页游标 API |
| `GET /jobs/{job_id}/logs` | `text/event-stream`，每条 `data:` 是 JSON；收到 `stream_end` 后再读任务；`stream_timeout` 或断线不等于任务失败 |
| SSE 重连 | 当前未声明事件 ID / Last-Event-ID 断点协议；后端应处理重复显示，并以状态/事件快照补查，不发起新训练 |
| 下载模型/包 | `/model` 为 `application/octet-stream`；`/bundle`、`/fmu` 为 ZIP；失败先读 JSON 错误，不能保存为模型文件 |
| 异步分析任务 | 使用该模块的 task 查询/取消和 report_id，不通过 `/jobs` 猜测状态；遵循专题持久性与重启边界 |

下载前先查状态，下载时仍检查本次HTTP状态和Content-Type。普通失败Run的`/model`、`/bundle`、`/fmu`返回409 JSON `JOB_ARTIFACTS_UNAVAILABLE`，不带附件头；不存在的Run返回404。TPE或不支持的制品还有各自404/409规则，不把所有失败统一写成409。GET下载不发起训练或retry；后端保留原job_id和错误正文，前端展示错误，不把JSON保存为模型、不自动创建新任务。数据方无需为下载错误改动原数据。

以下仅示范用户明确点击后的单次模型读取；网络超时先查询原Run，不在此函数内重试写请求。认证和业务下载代理由外部后端按部署配置实现。

```javascript
async function readModel(apiBase, jobId) {
  const response = await fetch(`${apiBase}/jobs/${encodeURIComponent(jobId)}/model`);
  const media = (response.headers.get('content-type') || '').split(';')[0].trim();
  if (response.status !== 200) {
    const body = media === 'application/json' ? await response.json() : null;
    throw new Error(body?.error?.message || `模型下载失败：HTTP ${response.status}`);
  }
  if (media !== 'application/octet-stream') {
    throw new Error('响应不是模型文件，请保留任务编号并联系维护者');
  }
  return await response.blob(); // 返回给业务下载逻辑；不启动训练或恢复
}
```

225批新增三类普通失败Run下载反例，两平台完整响应专项各7项通过；故障runner不训练，不能作为成功模型有效性、TPE交付或FMU构建验收。

成功与后台维护边界：部分执行路径在持久化 `succeeded` 后，才清理本 Run 的临时续训凭据；清理异常不反转已持久化的成功，成功响应也不承诺内部检查点目录瞬间为空。外部后端/前端应按 `/jobs/{job_id}`、模型卡和实际下载接口判断结果，不读取工作目录猜状态、不因临时文件仍在而重试训练或自行删除。失败来源和祖先 Run 的证据不属于这项成功后清理。本仓库涉及临时文件清理的集成测试会等待其自有 Run 后台工作结束，这是测试同步，不是新增公共 API 或额外轮询要求。

TPE的`runtime_observation`是每次请求生成的本机观察，不写入Run。即使外层`status=failed`，`owner_active`仍可能在后台收尾时从true变为false；这不表示失败记录被重写。它不证明子进程已停止，不能作为恢复许可或客户端停止凭据。前端分别显示任务状态和诊断观察，不因整段JSON变化而自动重训；集成测试等待自身后台收尾也不改变正式恢复准入。

超时分层：客户端HTTP等待时间、完整验收流程的外层观察时间、算法冻结请求的累计预算是三个不同概念。客户端或验收工具等候超时，不证明Run已失败、已停止或可以恢复；先用原job_id查询服务端状态，未知时保持未知。TPE恢复仍继承祖先累计预算，不能因为提高客户端等待时间而获得新预算，也不能用新订单静默替代原任务。69批三代专项的240秒外层观察仅为测试配置，不是HTTP超时承诺或新增API参数；其合成任务的算法累计预算仍120秒，详见[本批验收证据](算法服务演进计划.md)。

TPE制品读取：`GET /jobs/{job_id}/card`和`GET /jobs/{job_id}/model`仍完整验证成功绑定、祖先证据与交付字节。70批优化只复用同次读取内的证明，返回前再次检查，不是跨请求成功缓存；上一次200不能替代本次核验。已成功Run的证据后来发生变化时，制品请求可返回409 `JOB_ARTIFACTS_INVALID`，但这次读取失败不会重写Run为failed。前后端应显示“任务已完成，但制品当前核验失败”，交由维护者检查，不自动重训或修改来源。状态轮询仍使用`GET /jobs/{job_id}`，不要用重复下载代替状态查询；具体部署是否包含优化以当前版本为准。

统一错误结构示意（具体 code、location 和 details 取实际响应）：

```json
{"error":{"code":"REQUEST_VALIDATION_FAILED","message":"请求参数校验失败","location":{"field":"name"},"suggestion":"请按字段位置修正请求后重新提交。","retryable":false,"details":{"errors":[]}}}
```

| HTTP | 外部后端/前端动作 |
|---|---|
| 400/422 | 修正请求或数据；422 不都是相同错误，展示稳定 code 和字段位置 |
| 403 | 当前功能/来源未授权或未启用；由维护者检查，不让前端自行改资格 |
| 404 | 核对 ID、端点和制品是否存在；不能视为允许重建 |
| 409 | 状态、身份、摘要或幂等冲突；查询现状并提示，不自动换键 |
| 503 | 资源忙或执行环境不可用；按接口建议退避，不能假定尚未登记 |
| 500/504/网络超时 | 结果可能未知；保留原请求/ID/键，先对账，不伪造失败或重复创建 |

`error.retryable=true` 不是“可以任意重发所有写请求”；仍受该接口幂等和状态规则约束。领域预检也可能以 HTTP 200 加 `valid=false` 返回错误，需一并呈现。

TPE提交/恢复的错误状态不单独证明“没有创建任务”：请求Schema或已确认登记前的拒绝不会创建新Run，但登记后的排队异常仍可能返回500，部分校验异常也可能映射422。保留原订单/来源ID、幂等键和完整正文，按原接口协议查询或原样重放，不自动换键重训；重放返回pending也不是重新入队许可。具体前后阶段、示例和已验边界见[多目标合同](CNN_TPE多目标合同.md)。

## 6. 单模型设计、组合设计和数据的示例关系

单模型：前端读取 `/capabilities/component-designs` → 编辑内部架构 → 后端调用 `/component-definitions/validate`，正文 `{"definition": {...}}` → 后端保存服务返回的完整定义、ID、版本、摘要 → 生产节点在 `parameters.component_definition` 携带冻结定义。服务校验不替代业务保存，通常返回 `persisted=false`。

组合：前端选择组件及对应 `node_contracts` → 后端提交 `{"graph": {...}}` 校验 → 绑定实际 `node_id.port` 数据 → 生产单。图节点的端口与组件目录不应强行扁平为一套字段；同一 POD 组件在独立降维与场代理中使用不同合同。固定模板不代表任意组合均可执行。

完整 CNN 定义例见[自定义组件指南](CNN自定义组件接入指南.md)，POD/LSTM、POD/GNN 计划例见各自专题。GRAPH-02固定CNN冻结编码→已保存自定义LSTM定义已完成Shape、统一预检、CPU生产、完整epoch/batch及完成后恢复、fresh与1D/2D/3D来源验收。LSTM节点用完整component_definition代替hidden_dims/dropout，组合限4层/512，模型卡extra.training_parameters保留实际定义；[接入边界](CNN-LSTM网格时序数据与接入说明.md)及[完整请求生成与调用示例](../examples/cnn_temporal_preflight/README.md#已保存lstm生成完整请求graph-02c)。

耦合流量再分配的完整小请求（同步 CPU，不训练）：

```bash
curl -sS -X POST "${BASE_URL}/coupling/redistribute" -H 'Content-Type: application/json' \
  --data '{"flows":[1.0,1.0],"target_total":3.0,"ratios":[1.0,1.0],"mass_tol":0.001}'
```

必须检查 `action`：只有允许的分支才能继续下游；`recompute` 表示需外部协调，服务不会自动调用仿真求解器。

## 7. gRPC / SDK 对外推理

独立协议见 [inference.proto](../dsnnml/inference/protos/inference.proto) 和 [推理 README](../dsnnml/inference/README.md)。不要拼成不存在的 HTTP `/predict`。

| RPC 分组 | 实际方法 | 边界 |
|---|---|---|
| 模型发现 | `ListModels` | 运行时已注册模型，不等于业务资产目录 |
| 会话 | `CreateSession`、`GetSession`、`Step`、`ResetSession`、`CloseSession`、`GetStats` | 版本绑定；Reset 不是模型切换；Step 超时可能已推进隐藏状态 |
| 无状态 | `Predict` | 展平二维向量批次；不是原生多输入/多维 CNN 网格通用接口 |
| 模型切换 | `SwitchSession`、`RollbackSession` | 显式版本/摘要与状态策略，回退不撤销外部已消费结果 |
| 双轨平滑 | `CreateTransition`、`GetTransition`、`StepTransition`、`CloseTransition` | 固定双模型、零初态、步号约束；可由维护者显式配置持久模式，普通Session不因此持久化；不是外部仿真状态自动迁移 |

调用骨架（需要集成方已有 channel、已注册模型和真实输入维度）：

```python
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc

stub = rpc.InferenceServiceStub(channel)
models = stub.ListModels(pb.Empty())
# model_id 必须经业务批准并从真实 models 中选择；inputs 长度等于该模型 input_dim。
session = stub.CreateSession(pb.CreateSessionRequest(model_id=model_id))
result = stub.Step(pb.StepRequest(
    session_id=session.session_id, inputs=inputs,
    expected_revision=session.binding_revision,
    expected_model_sha256=session.model_sha256,
))
stub.CloseSession(pb.SessionRef(session_id=session.session_id))
```

这是协议示例，不自动建立认证通道或注册模型。模型摘要证明字节身份，不证明业务批准、单位一致或物理正确性；不能对有状态调用盲目网络重试。

## 8. 当前未完成项和源码合同差异

1. 多目标TPE内部管理器、队列祖先绑定、多代证明及公开受理/恢复已有实现；当前候选的必要双平台收尾尚在进行，不使用历史H4f2b通过数代替。`GET /capabilities/cnn-tpe-multi`、`POST /cnn/tpe/multi/orders`和`POST /cnn/tpe/multi/jobs/{job_id}/retry`的应用/CLI根提交及恢复仍独立默认关闭，Linux不因合同检查或跳过而获得Windows受监督执行资格。完整请求、响应、错误和团队分工见[多目标合同](CNN_TPE多目标合同.md)。新请求先检查数据授权再读取证明；同键重放不重新读取数据或派发，队列拒绝保留原Run；禁止自动重训、重置累计预算或修补凭据。
2. 保存的自定义LSTM已有固定组合复用实现；当前候选按同网格时序、Joint、冻结CNN→LSTM及FieldSurrogate等域分别验收，不能以历史固定组合838项或646文件安装副本的记录宣称本期完成。当前源码与wheel身份、各平台实际执行、最终资料归档同步是不同证据；本轮不安装、不部署。目标宿主、真实数据/业务验收和发布批准仍独立保留，未完成的本地检查不能转成外部排除项。
3. 已校准四个下载/SSE接口的OpenAPI成功响应：`/jobs/{job_id}/model`为`application/octet-stream`二进制，`/bundle`和`/fmu`为`application/zip`二进制，`/logs`为`text/event-stream`文本流；错误响应仍为JSON。后端先按状态码和Content-Type解码，前端逐个消费SSE事件；不能把错误JSON保存为模型、把事件流当单个JSON对象或无限等待一次性返回。此修改只调整路由合同声明，不修改制品发送或事件生成逻辑。
4. 已校准`ProductionOrderSubmit.training_control`和`RetrainRequest.initialization_policy`过时中文说明：fresh重训使用新Run/预算，其后失败可按能力恢复完整epoch或仅交付；恢复仍逐次校验资格、检查点及同根剩余预算，不重置预算或从零回退。普通受控CNN以`/capabilities/cnn-training-control`、专用预检及[受控训练指南](CNN受控训练与恢复接入指南.md)为准；默认关闭和Windows受监督运行时限制不变。说明更新不是执行许可。

## 9. 文档维护与验收

```powershell
python -m scripts.build_api_documentation --check
python -m scripts.audit_documentation --check
python -m pytest tests/contracts/test_api_documentation.py -q
```

前两项只读核对；测试只使用临时目录和禁止训练的 runner，不做训练、部署或依赖升级。修改路由后重新运行生成器更新参考与 OpenAPI 快照，并在隔离测试环境核对；示例通过静态/预检检查不等于训练全链路已重新验收。

## 附录：Shape 接入历史记录（非当前状态）

### 历史接入快讯与交付计数（原文保留，不授予当前资格）

以下迁自原页首和第8节，保留当时的“当前”“已通过”措辞供追溯；当前状态只由页首链接的现行台账决定。

普通FieldSurrogate恢复当前口径（230复验）：沿用`POST /jobs/{job_id}/retry`及原请求，无新客户端字段。模型/best、history、AdamW或随机状态违反一致性合同，以及声明batch进度的来源，在新Run执行时明确拒绝，不退回fresh；202仍只表示受理，失败无训练epoch、模型下载409。后端查询新Run终态，前端保留来源与失败原因，不自行修复检查点；数据方不覆盖原版本。`checkpoint-validation`的files_verified不代表完整恢复资格。修复已进入229候选，完整65项普通恢复专项两平台通过；不是所有同形张量恶意替换检测，也不重算历史损失。相邻Joint配置重训/自身恢复7项独立通过，不混为Field范围；[原调用示例及详细边界](FieldSurrogate候选模型开发分解.md)、[实际证据与未验项](算法服务演进计划.md)。

来源/图预检当前口径：Windows监督修复已在122批实现，123批工作区及124批候选分别覆盖管道超时、完成/超时后的所属后代回收、原生收容/停止查询失败拒绝；此范围无需再次确认或重复开发。原POST路径、请求/响应、错误码与45秒监督期限不变，不承诺HTTP端到端恰好45秒。当前冻结候选为229；230补验限定Field/Joint恢复，未重验本段全部预检范围，旧124证据不能替代当前候选或本轮工作区检查；各轮实际结果见[计划](算法服务演进计划.md)，候选按[摘要](BASE-03b_安装交付一致性.md)识别。后端必须检查valid/error_items，前端不能把HTTP200、可重试提示或检查子进程已停止当成历史Run的训练/恢复/清理许可；Linux直接子进程范围不扩为所属树。存储/登记错误不允许覆盖模型ID、清库或从零重建替代会话，须由算法维护者核对。下方各批仅保留当时验收范围。

历史122批来源预检监督首批修复：原`POST /jobs/{job_id}/cnn-temporal-source/validate`、`cnn-temporal-graph/validate`请求/响应和45秒期限不变。Windows共用检查器先收容子进程再传入请求，将管道写入纳入截止等待；超时且可证明停止时为HTTP200、valid=false、report=null及CNN_TEMPORAL_SOURCE_TIMEOUT，收容/退出无法证明则CNN_TEMPORAL_SOURCE_FAILED，不暴露路径或给出通过。当时已验来源阻塞写入及两个接口正常/原有拒绝；当时尚待补齐的后代回收及未知停止专项，随后已由123—124批完成上述限定范围，不代表任意监督故障均已验收。Linux仍为直接子进程限时，不取得Windows树资格。后端保留原请求并展示错误，前端不把retryable当作训练/恢复许可，不改历史Run；[实际证据](算法服务演进计划.md)。

112批权威记录补充：`POST /jobs/{job_id}/cnn-temporal-semantics/validate` 无请求体，请求及响应字段不变。组合Run入口按数据库已提交状态判定（非成功为 `not_checked / RUN_NOT_SUCCEEDED`）；CNN来源状态/订单绑定不满足文件规则、来源Run或绑定订单记录缺失均为 `invalid / FILES_NOT_VERIFIED`。已知Run仍在执行缓存但组合Run或其订单的数据库记录缺失时，为 `incomplete / SEMANTICS_FAILED`；完全未知job_id仍沿原404，不能假定所有缺失都为200。观察期间变化为 `invalid / SEMANTICS_CHANGED`，数据库读失败为 `incomplete / SEMANTICS_FAILED`。后端保留响应，交算法服务维护者核对持久层后再检查，不能自行补记录；前端不得用HTTP200或旧文件预检通过替代新语义拒绝，不自动重训、发布或清理。这不是锁、生产受理事务或多实例写入许可，[实际验收](算法服务演进计划.md)。

108批资源边界：限定只读语义接口现要求Windows检查进程先收容后读取，成功和超时均核验所属树已停止；无法建立收容或取得退出证明时仍用原`incomplete/SEMANTICS_FAILED`，无新请求/响应字段。后端和前端不能把HTTP200、该检查的停止观察或semantics_verified当成旧训练Run可恢复证明。Linux只维持既有直接子进程路径；[范围及示例](CNN-LSTM制品保留与安全清理规范.md#独立只读语义检查maint-01107批实现限定范围)。旧103候选不含此能力。

SAFE-02A当前工作区扩展：`POST /jobs/{job_id}/cnn-temporal-semantics/validate`仍无请求体，由成功固定CNN→LSTM Run的权威订单确定数据和CNN来源，不接受替换路径/摘要。报告版本1.1、check_scope=feature_source_model_and_optimizer，新增model_identity；成功checks包含model_and_optimizer_payload与selected_model_binding。核验当前/最佳权重、冻结来源/归一化、完整Adam/随机状态和训练上下文，交付原生模型必须等于已验证最佳权重，报告/卡片及阶段输出引用一致。HTTP200必须继续判断status，原1.0只覆盖特征/来源，不能升级解释旧报告。仍不重算特征/ONNX预测，不实际恢复或授权清理；原文件接口、训练行为和严格恢复门禁不变。后端保留版本与范围，前端显示已验/未验项目，数据方保持原物化字节/版本，不补签或替换历史来源。[调用与响应示例](CNN-LSTM制品保留与安全清理规范.md#独立只读语义检查maint-01107批实现限定范围)，[实际验收](算法服务演进计划.md)。旧冻结候选及既有部署不自动包含此增量。

99批接入核对：完整请求准备器及真实来源HTTP示例两端各19通过。生成5份请求不读数据/权重、不提交；仍需真实来源/完整预检与显式POST，202后继续查询终态。同键原正文重放不重复训练；示例补齐提交、查询及防覆盖下载步骤。[完整示例](../examples/cnn_temporal_preflight/README.md)、[实际范围](算法服务演进计划.md)。接口字段不变，97批TPE的422登记存续约束保持。

74批交付提示：本批不新增或修改HTTP/gRPC字段，独立新候选已包含Windows搜索身份v2及完整证明读取优化；运行版本同为0.1.16时必须进一步核对[包摘要](BASE-03b_安装交付一致性.md)。旧身份来源不会自动迁移，恢复拒绝仍须保留来源与响应，禁止改摘要或静默重训。Linux独立gRPC初始化、SDK宿主责任及外部前后端分工不变；解包验收不代表安装或目标宿主放行。[实际验收和待办](算法服务演进计划.md)。下方为历史增量说明。

73批身份边界：Windows控制台/编码造成的搜索身份不稳定已通过原生版本采集修复，内部合同为`cnn-search-resume-v2`，不新增HTTP字段。后端继续传原有恢复请求；旧v1来源不会被自动转换或重写，发生身份拒绝时保留来源与响应，不自行改内部摘要、不静默重新训练。新包仍待独立构建验收，服务版本号0.1.16不等于候选内容相同。[实际验收与交付计划](算法服务演进计划.md)。下方72待修描述为历史。

72批接入提示：多目标准备失败来源只读核验已减少同操作重复证明，未新增请求参数、提高预算或放宽恢复资格。三代准备/校验失败CPU/HTTP恢复均已通过；前后端继续沿原端点和幂等键调用。当前发现Windows控制台/编码影响Python 3.8系统版本身份探测，交付前须稳定这一来源；收到身份拒绝时不要由外部团队改内部摘要、伪造停止证明或转为静默重训，应保留失败响应与来源供维护者核对。[实际证据与待办](算法服务演进计划.md)。

Linux gRPC 接入约束：独立 `scripts.serve_inference` 和 `scripts.run_grpc_acceptance` 在 gRPC 初始化前显式设置 `GRPC_ENABLE_FORK_SUPPORT=0`；已有非字面量 `0` 配置或已导入 gRPC 时拒绝，不静默覆盖。子进程仅支持 spawn 或 fork 后立即 exec，SDK 导入不改宿主环境。外部后端负责宿主启动顺序、单活持久目录及安全网关；前端无需新增字段，也不能据此开放 Linux TPE。调用示例、双轨提交前/后退出的恢复边界见 [gRPC 接入说明](../dsnnml/inference/README.md#linux-启动约束2026-10-30)。本约束不涉及安装、部署或依赖升级。

68批补充：Transformer数据解压临时目录、ONNX导出及报告写入的长路径遗漏已修复，工作区Windows124/Linux123项回归通过。新候选包内Windows130通过/16项Linux专属跳过、Linux145通过，资料/归档另两端各65通过。无需外部团队改字段或自行转写内部路径；保持原数据版本/摘要和标准路径引用，算法内部处理IO适配。验证范围含短SQLite父目录下的长Run工作目录及更长数据临时目录，不承诺任意数据库根路径、所有组件或所有第三方库无限路径支持。候选和完整源码支撑文件要求见[交付说明](BASE-03b_安装交付一致性.md)与[当前计划](算法服务演进计划.md)；旧47包未因此更新，后文67批“新候选待完成”仅为历史进度。

67批版本提示：Transformer推理快照超长临时路径写入已在工作区修复，CPU/HTTP恢复回归Windows43/Linux42通过；旧47候选不含修复，不能仅按0.1.16版本号判断已更新。无需新增请求字段、改模型参数或由外部后端操作内部检查点；仍按原恢复资格和幂等合同调用，不因交付IO失败自动换来源或从零训练。新候选交付待完成，见[当前计划与证据](算法服务演进计划.md)。

ONNX-02c-4交付提示：含固定统计/展平公共链的新候选已通过两端各22组23项选定包内CPU/HTTP，以及各35项共享训练模式/参数目录只读检查；不代表全部版本或目标服务已更新。版本仍0.1.16，后端须按候选独立摘要识别包，并读取实际目标/openapi.json与能力目录；前端不能仅按版本号开放入口。[候选状态和环境边界](ONNX批准架构训练适配规划.md#交付候选与目标环境02c-4)、[本轮证据](算法服务演进计划.md)。无新API字段，不安装、不部署，FMU暂缓。

ONNX-02c-3b验收补充：固定统计网格/展平Conv2d在thread/process服务单次及连续两次退出后恢复已通过双平台专项，不新增接口字段。实测所属进程停止，服务端全祖先资格通过后才恢复；后代只交付，权重/统计/布局及祖先部分产物不变。未知、存活或缺可信记录仍拒绝，不接受客户端停止声明，不补造旧任务凭据。Windows31、Linux32项实际范围见[计划](算法服务演进计划.md)，调用方处理见[服务退出边界](ONNX批准架构训练适配规划.md#固定统计服务主进程退出02c-3b)。当前工作区通过不代表旧候选包或已部署服务更新，下一步是新候选包内验收。

ONNX-02c-3a验收补充：固定统计网格/展平来源的三次交付失败、第四代恢复及缺最早祖先停止凭据拒绝已通过双平台专项，不新增接口字段。保留全部祖先制品；checkpoint_eligibility=not_evaluated不是完整性合格证明，直接来源损坏可在retry202之后使新Run明确失败，不自动回退祖先或重训。边界及外部处理见[固定统计多代恢复](ONNX批准架构训练适配规划.md#固定统计多代交付恢复02c-3)，服务退出由3b另验，不外推宿主断电。

ONNX-01f-4b公共合同：POST /onnx-initializations新增source_input_layout（默认grid；展平须显式flat_channel_first_c_order并配fixed_source_constants），返回只读input_layout及input_layout_sha256。订单使用专用flat合同和完整登记artifact，source仍只有四字段；训练数据仍为六数组网格。完整字段表、后端调用示例、错误码及前后端/数据职责见[展平接口](ONNX批准架构训练适配规划.md#展平来源公共调用01f-4b)。CPU/HTTP终态以[计划](算法服务演进计划.md)为准，不借旧证据；固定统计四代由02c-3a另验，二维服务退出由3b另验。

ONNX-01f-4a内部链已被4b公共入口复用：外部团队不直接写注册目录或上传自造ZIP，内部flattened_input仍不是HTTP参数。源布局、固定统计和权重由服务核验；不能把mapping、探针或登记成功当生产许可。恢复继续严格检查全祖先停止资格，不补造旧凭据。

ONNX-02c-2接入补充：`POST /onnx-initializations`增加可选normalization（默认identity_preserve_source_semantics；固定源统计网格须显式fixed_source_constants）。返回normalization、只读normalization_sha256及loss，根订单initialization_source须将模式与返回artifact的专用合同严格配对；客户端不能提供统计数组或更改loss。前端区分登记、受理与交付，标清原单位MSE与源归一化输出MSE；后端保留完整登记引用，数据方负责单位/有序变量/分区真实性。展平Reshape另须4b的明确布局选择，默认仍按网格处理。字段表、可调用示例及拒绝码见[固定统计接入](ONNX批准架构训练适配规划.md#新字段及后端调用示例02c-2)，实际CPU/HTTP验收见[计划](算法服务演进计划.md)。失败恢复继续要求服务端停止资格，不因新模式绕过，不安装部署。

ONNX-02b-13接入补充：主动取消使用`POST /jobs/{id}/cancel`，200可能仍为`canceling`，须查询最终状态。`canceled`不是失败重试来源，预检返回`eligible=false/JOB_NOT_RETRYABLE`、实际retry为409；保存了检查点也不改变此规则。原单幂等重放不重新执行，不应自动改用新建或重训绕过。完整请求、产物隔离及外部分工见[取消说明](ONNX批准架构训练适配规划.md#主动取消不是失败恢复)，实际验收以[当前计划](算法服务演进计划.md)为准。

2026-10-29 ONNX-02b-9：独立批准CNN/import_onnx的失败重试新增服务端全祖先停止资格。`POST /jobs/{id}/retry/validate`不合格为200、eligible=false及ONNX_RECOVERY_NOT_READY；实际retry为409同码且零新Run。客户端不提供停止标志、PID或内部凭据，旧任务记录缺失不补造；通过预检后执行前仍复查，202不是恢复成功。请求示例、已查/待查字段与前后端分工见[ONNX恢复接入说明](ONNX批准架构训练适配规划.md#后端如何续接前端如何显示)，实际CPU/HTTP验收见[计划](算法服务演进计划.md)。不增加接口路径、业务权限或数据库职责。

当前增量（POD02j，验收状态以计划首节为准）：统一预检新增`checks[name=pod_submission]`，将本次单文件、整单输入及数值检查汇总为提交前资格，不再永久把运行后结果作为提交前置。投影实际包身份沿用同一受限数值检查；完整[订单样例](../examples/pod_projection_preflight/README.md#完整生产单只预检)与[独立调用](#pod投影实际包身份检查)。前置失败、证据缺失、忙/超时不放行，不训练/推进/登记；提交前资格与运行后验收分别展示。

当前交付补充：229候选包含普通恢复深层校验及节点身份补强，230已完成完整65项普通恢复CPU/HTTP专项的两平台验包；版本仍0.1.16，须进一步核对[当前候选摘要](BASE-03b_安装交付一致性.md)。不代表既有部署已更新；后端不因版本号相同而认为旧包包含修复，前端无新增请求字段或准入开关。下方195及更早只代表当时交付范围。

1. 多目标 TPE 内部管理器、队列祖先绑定、多代证明及公开受理/恢复已完成。H4f2b已补齐公开三代训练/准备失败续接、四代最终化失败仅交付及负向验收，终态Windows42通过、Linux29通过/13平台跳过；Linux跳过不代表Windows受监督运行时已移植。`GET /capabilities/cnn-tpe-multi`、`POST /cnn/tpe/multi/orders`和`POST /cnn/tpe/multi/jobs/{job_id}/retry`的应用/CLI根提交及恢复仍独立默认关闭。完整请求、响应、错误与分工见[多目标合同](CNN_TPE多目标合同.md)，历史验收身份见[计划当前记录](算法服务演进计划.md)，不冒充本轮最终发布验收。新请求先检查当前数据授权再读取证明；同键重放不重新读取数据或派发，队列拒绝保留原Run。文件存在或能力enabled不代表成功或运行资格，前后端不得自动重训、重置累计预算或修补凭据。

2. GRAPH-02保存自定义LSTM的固定组合复用本期已验收，双平台固定组合影响面各838通过。当前新包已完成源码/wheel/两平台安装副本646文件逐字节一致核验，恢复Windows24通过、Linux21通过3平台跳过，Field两平台各15通过；不是本轮重新训练全部历史功能。源码资料包已有经清单核验的快照；完整发布、受审Linux依赖字节来源、目标宿主和真实业务验收仍未完成，不能以专题通过替代发布批准。

### Shape历次接入记录

以下保留各批次原文；其中“最新”“仍待”、128操作及旧Schema计数仅描述当时进度。当前能力、接口计数和待办以本文页首、第8节、部署能力目录及交付基线为准，不使用历史段落关闭已接通功能或开放未经批准的能力。

最新GRAPH-03e2-POD（2026-10-25）：统一预检已接PODProjection/PODIdentification真实专用输入尺寸观察，新增specialized_observation；API128操作/237Schema。它不执行投影/辨识，也不把专用合同伪装成通用数据准入，原submission_ready限制保留。完整[字段、示例与边界](#422-pod专用输入观察graph-03e2-pod)。下方旧“投影/辨识观察未实现”仅为历史，整体Shape覆盖收敛仍待。

最新GRAPH-03e2-CNN（2026-10-25）：统一预检Shape已接本服务冻结CNN实际来源，API当前128操作/236Schema。请求不变，新增字段、状态判定和只预检不训练的完整命令见[4.2.1](#421-统一预检内嵌shapegraph-03e1)。下方早期“预检集成未实现”及旧Schema计数属于历史；投影/辨识专项观察仍待。

2026-10-25黑匣约束增量：图Shape已支持独立LSTM及真实PINN训练分支，最终predictions[B,T,K]，不取最后时刻。calculation按contract区分blackbox-residual-shapes-v1和固定场；返回strict_rules、penalty_enabled、实际变量列、诊断/训练引用、符号批量条件和跳过警告。普通多个节点合并一次，不将质量输入检查误认为严格候选训练损失。完整[请求、字段与公式](模型架构设计能力对照.md#lstm黑匣约束序列预测训练惩罚与诊断)。API128操作/233Schema；下段旧“LSTM说明待实现”由本条更新，统一预检Shape集成仍待。

2026-10-25固定场约束增量：组合Shape的constraints[].calculation提供training_loss说明、逐运算layers、固定常量尺寸、规范残差名及unweighted/weighted标量输出来源。operators_verified固定false，不构造数值算子、不新增推理节点或改变模型输出。[完整请求与字段](模型架构设计能力对照.md#固定场训练约束残差规约与固定权重)。LSTM黑盒训练约束/诊断说明和统一预检Shape集成仍待，现有生产准入不变。

2026-10-25冻结CNN增量：图Shape支持cnn_temporal_v1。新增请求source_models按CNN节点ID声明完整来源结构及与原图一致的任务/摘要，不读取来源；新增返回parameter_counts区分训练/冻结/持有总数，source_bindings.weights_verified固定false。最终为next_targets[B,K]，不是内部LSTM序列。三份[二维/一维/三维完整请求及接口边界](模型架构设计能力对照.md#冻结cnn到lstm来源声明逐帧特征与最终目标)。未知来源结构拒绝，不猜默认；统一预检Shape集成仍待，原来源预检/生产执行继续核验真实文件。

2026-10-25时序增量：组合Shape还覆盖同网格POD→LSTM→Decoder及JointTemporalField；完整[字段与三份请求](模型架构设计能力对照.md#同网格时序与joint完整历史到下一时刻物理场)。mode=inference/forward返回实际forward，输入展平历史[B,T×D]、最终下一场[B,D]；新增transport解释值temporal_checkpoint。Joint保留单节点/internal_calls，残差头计入总参数。Shape不执行训练、读数据或生产批准；冻结CNN及统一预检Shape集成仍待。

组合Shape增量：`POST /model-graphs/infer-shapes`已支持显式POD→GNN→Decoder及原单节点FieldSurrogate模板；后者增加mode、五数组尺寸声明、internal_calls/adapters/window_counts，`nodes[].call`可为null。完整字段/示例见[模板接入](模型架构设计能力对照.md#fieldsurrogate模板内部调用与空间适配)。这是只读解释，不是生产提交或训练能力扩张；统一预检仍独立执行。
