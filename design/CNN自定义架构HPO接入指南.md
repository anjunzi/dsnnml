# CNN 自定义架构 HPO 接入指南

SAFE-01收尾：新执行的独立CNN、CPU/ONNX、串行有限候选HPO（workers省略或1）已支持Linux v2.0持久监督和原接口恢复；服务或独立Run退出后，只有原监督者完成所属后代停止、原请求/日志绑定及累计结算才可能获准。Linux逐代核对祖先并在事务中预留唯一后继，不允许换幂等键分叉重复使用预算；同键重放仍返回原Run。Windows新增v1.3终态日志提交后硬退出凭据，既有v1.2正常返回合同保留；旧v1.0/v1.1不扩阶段。无凭据、部分写入、监督者强杀、平台/身份不符、预算耗尽均拒绝，不补旧凭据、不静默重训。只有failed Run可申请，用户取消Run仍拒绝；Linux并行/异常/TPE、GPU和整机故障恢复不自动开放。最小CPU/HTTP实际记录见演进计划及`.artifact-work/safe01-final-closure.json`，旧冻结包不含本增量。 计划见[演进计划](算法服务演进计划.md)。

Windows v1.2合同（SAFE-01c4；新范围以页首为准）：新执行的Windows CPU独立CNN串行有限候选HPO/ONNX，可凭服务新写v1.2终态监督回执恢复正常报错、导出/发布失败及最终Run登记失败；完成候选只复用交付，不新增训练epoch，仍扣累计时间。无合格回执、预算不足或来源改变仍按原retry接口拒绝；旧Run不追认，取消Run与GPU仍不开放；Linux串行及新终态硬退出范围见页首。阶段缓存不能绕过监督复验。调用示例与分工见[API总规范](API接入总规范.md#新执行串行搜索终态恢复safe-01c4)，实际检查见[演进计划](算法服务演进计划.md)。底层SDK回放不是HTTP资格；`verify_hpo_partial.py`仍为Windows CPU两轮微型监督验收。

OPT-01i-5t验收补充（2026-10-14）：16个完整架构候选、2启动/最多3训练配置下，Conv1d/2d/3d的第三候选训练中断后，内部跨Run恢复与连续训练的历史、数值检查点、选中架构及ONNX预测均一致（3项实际CPU验收）。不代表全部候选空间/故障窗口，也不是本批新增HTTP验收；接口与冻结恢复要求不变。多种子、多目标及并行TPE仍未开放。

## 当前TPE接入合同（OPT-01i-5r，2026-10-14）

本节及下方“TPE与固定自定义架构的参数边界”为当前接入规则。其余按日期/批次记录的“未开放”“尚未实现”是当时状态，不应复制为当前页面开关；以 `GET /capabilities/cnn-tpe` 的实时启用状态和 `parameter_schema` 为准。架构候选公共合同已接通，本批HTTP验收范围与结果见[回流对照](../CODEX_RECONCILIATION.md)。

| 前后端需要提供/执行 | 当前要求 |
|---|---|
| 顶层基准 | CNN节点parameters.component_definition提供一个已校验、带definition_sha256的完整定义，保留实际变量和网格尺寸 |
| 搜索结构 | parameters.hpo.search_space.component_definition提供1～16个完整候选定义，不是组件名称、ID或摘要列表；可与lr、batch_size组合，不可混用channels/kernel_size |
| 候选身份 | 每项绑定component_id、component_version和definition_sha256；同身份/版本不得指向不同定义。先通过既有架构设计校验得到定义，不自行拼摘要 |
| 预检 | POST /cnn/tpe/preflight/configuration，再POST /cnn/tpe/preflight/data；两者请求均为order包装。字段Schema通过不等于完整订单或实际数据有效，预检不创建Run或授予执行权 |
| 提交与查看 | POST /cnn/tpe/orders直接提交完整订单与稳定order_id/idempotency_key；查询/jobs/{id}终态，成功后读取/card和/model；最终卡片中的完整定义才是实际选中架构 |
| 失败恢复 | POST /cnn/tpe/jobs/{id}/retry只传稳定幂等键及原因，不改候选列表、结构、种子或预算；需要改配置时创建新订单 |
| 服务条件 | 默认禁用；维护者配置允许数据目录并显式启用。当前Windows/thread、CPU/ONNX、串行单目标；不因此开放多种子、多目标、workers、GPU或组合TPE |

基准定义不一定被训练：实际搜索只遍历候选列表产生的建议；若希望搜索基准，请显式把它列入候选。候选组合乘积≤256，实际不同候选上限≤16，建议额度包含重复建议；失败续训不重置累计时间/epoch预算。不保证搜索精度提升或在指定建议额度内完成全部候选。

可重建的[完整架构最小样例](../examples/cnn_tpe_architecture/README.md)提供二维启动/自适应包及1/2/3维生成命令。OPT-01i-5s使用16个定义、2个启动候选、最多3次训练和64次建议，三维均完成第三个不同架构的真实HTTP交付；每候选1epoch，不证明搜索收益。原8定义版本在相同额度下耗尽，真实日志重放确认不是去重故障；不要把示例参数当任意业务数据的成功保证。

## 历史交付记录（按批次阅读）

## 2026-10-14 OPT-01i-5k：准备阶段失败后的第三代恢复

专用 `POST /cnn/tpe/jobs/{job_id}/retry` 已用预置CNN最小CPU数据验证：根训练失败→第二代检查点导入后失败→对第二代发起第三代恢复→成功读取卡片和模型。前后端应将最新失败Run作为直接来源，不返回根Run另开分支；服务内部可从祖先选取有效检查点，`source_job_id`不等于检查点实际存储位置。第三代继承原订单与累计预算，不重设额度，前两代记录和文件不变。同键重放返回同一代Run，不重新训练。

OPT-01i-5l另行验证了第二代恢复训练batch安全点再次失败后，第三代从第二代检查点继续并成功交付；累计预算、祖先不变及幂等同样通过。两项是预置单候选最小CPU路径，不表示全部故障窗口、全部自定义架构、多候选数值等价或跨实例恢复已完成。内部检查点来源覆盖字段可以省略，省略表示直接父Run；前后端始终只向专用retry提交实际失败Run ID，不自行指定检查点来源。

## 2026-10-14 OPT-01i-5e/5f：自适应阶段恢复对照

固定自定义Conv1d/2d/3d均完成“两启动候选＋第三个自适应候选内部故障”的最小CPU HTTP恢复对照：完整建议日志、验证分数、模型权重、优化器、随机状态和最终ONNX预测与连续基线一致。来源失败Run保持不变。具体配置为16个学习率、seed7、建议额度64、最多3候选、每候选2epoch；不外推到任意结构、原生算子中断、多代恢复或GPU。

恢复和最终制品读取仍有完整证据复核开销，最小训练规模不代表低接口延迟。OPT-01i-5i已对同一操作内重复的已提交导出检查增加完整字节保护下的复用；未提交检查仍完整执行，不跨请求缓存，不跳过实际状态与制品校验。相同最小合成配置的单次完成读取从27次减至6次数值检查，带分析器59.844→13.640秒；不是业务数据基准，不能承诺生产吞吐或响应时限。前后端无需新增缓存参数或更改请求合同。

## 2026-10-14 OPT-01i-5c/5d：多维恢复对照与Schema说明

固定自定义Conv1d/2d/3d已完成两个启动候选、每候选2epoch的HTTP连续/故障恢复对照，包含BatchNorm和Dropout：候选顺序、参数、验证分数及最终ONNX预测逐值一致，原失败来源不变。本批不覆盖自适应阶段故障、多代恢复或所有组件定义。

接口生成的中文Schema已校准专用受理默认关闭、固定自定义架构仅允许搜索lr/batch_size，以及重复建议可能耗尽额度；修正共享Schema描述覆盖问题，字段类型/默认值/校验行为不变。

## 2026-10-14 OPT-01i-5b：固定架构多维自适应验收

固定自定义Conv1d/2d/3d均已用真实最小CPU HTTP订单验证两个启动候选之后的第三个自适应候选及最终ONNX交付，组件定义不变。示例使用16个学习率、最多3个训练候选、每候选1epoch和64次建议额度；这不是推荐业务参数或精度承诺。二维用例原32次建议额度曾耗尽，日志重放显示第39次才产生第三个不同候选，说明建议额度与训练次数不能混为一谈。

多维自定义架构跨Run恢复、架构候选搜索、多种子/多目标/并行TPE仍未全部完成。本批不验证真实业务收益或GPU能力。

## TPE与固定自定义架构的参数边界

TPE专用合同与有限候选HPO不是同一个请求合同。自定义CNN可固定 `component_definition` 搜索 `lr`、`batch_size`，也可通过 `hpo.search_space.component_definition` 搜索完整架构候选；两种模式均不能同时搜索顶层 `kernel_size`，后者只适用于预置结构。channels、多种子、多目标及workers目前不属于专用TPE请求，不应直接从有限候选HPO页面复制。采样器内部将定义摘要作为分类值，日志与候选收据保留完整定义；外部不需要提交内部采样版本或自行编码分类值。

`max_trials` 是期望完成的不同候选数，`max_suggestions` 是包含重复建议的总额度。TPE不保证在额度内遍历搜索空间：重复建议不再训练，也不作为新分数反馈；额度耗尽时明确失败，不随机补候选、不返回虚假的搜索成功。若要改变这些配置，应创建明确的新订单，不能通过失败retry修改冻结参数。

## 2026-10-14 OPT-01i-11t/11u：恢复取消与启动配置

训练恢复、交付恢复子Run的导出后/发布前HTTP取消均已最小CPU验收：取消子Run不修改原失败来源，原恢复键重放返回同一个canceled子Run，不重新恢复或发布。该边界之外的完整恢复取消矩阵仍未验收。

维护者现在可通过启动脚本配置 `--tpe-data-root`（可重复）及 `--enable-tpe-submission`。前者仅配置数据预检目录，后者才显式启用训练/恢复；默认都关闭。启用需要Windows/thread及批准目录，依赖仍按每次准入校验。详见[服务配置与启动示例](../dsnnml/service/README.md)，外部前后端不能通过请求覆盖维护者开关或目录；CLI测试未实际启动网络服务。

## 2026-10-14 OPT-01i-11s：训练安全点取消已验收

根TPE任务的HTTP取消已补真实训练子进程验收：完成首个epoch后，在下一batch安全点接收取消，执行器确认进程树退出后关闭为canceled，不继续导出；导出完成后/发布前取消也已回归通过。接口仍按“请求取消→查询最终状态”使用，不承诺立即中断当前底层计算。尚未覆盖原生算子卡死的强制终止、恢复子Run全部阶段或跨实例取消。

## 2026-10-14 OPT-01i-11r：取消状态展示

根TPE任务可沿用 `POST /jobs/{id}/cancel`。真实CPU导出完成、发布前的阶段边界已验收：取消响应可能仍是 `status=running`、`cancel_requested=true`，前后端应展示“正在取消”并继续查询，不能立即当成已停止。最终查询变为 `canceled` 后，卡片/模型下载不可用，且不能通过专用失败retry恢复取消任务；再次取消返回409。

原订单同键重放仍返回原canceled Run，不重新启动。该验收不覆盖训练计算中的子进程取消、所有恢复阶段或跨服务实例协调；不要将本节解读为完整取消矩阵通过。

## 2026-10-14 OPT-01i-11p/11q：交付恢复与受理异常

专用 `POST /cnn/tpe/jobs/{job_id}/retry` 已完成两种最小CPU HTTP交付恢复验收：来源在导出或发布阶段失败时，由算法服务根据冻结证据选择交付恢复，不要求前后端重新提交训练配置。恢复不更新模型权重，累计预算不重置；新Run成功后读取其 `/jobs/{id}/card` 和 `/jobs/{id}/model`，原失败来源保持不变。不能据此推断任意失败状态都可恢复。

若提交返回 `500/TPE_SUBMISSION_FAILED`，订单可能已经登记，只是任务入队失败。保留原订单ID、幂等键和完整请求；原样重放可能返回202、`idempotent_replay=true`、`status=pending`。这不表示已重新入队：重放不自动派发，查询中的 `runtime_observation.coordination_required=true` 提示维护者协调，前后端不要换键制造新订单或显示训练成功。

本批21项专项通过，非全仓或生产验收；默认关闭策略不变。真实运行中取消与更完整架构矩阵仍待验收。下方历史“交付失败HTTP矩阵未完成”由本节更新。

## 2026-10-14 OPT-01i-11o：失败恢复HTTP（与提交同开关）

新增 `POST /cnn/tpe/jobs/{job_id}/retry`，job_id为直接失败来源，请求示例 `{"idempotency_key":"retry-001","reason":"恢复失败训练"}`。不允许任何训练参数、数据路径或目录覆盖。返回202及新job_id、source_job_id、root_job_id、attempt、status、idempotent_replay，按新job_id查询状态/卡片/模型；原失败Run保持不变。

使用相同重试键和原因重放仅返回已有子Run；同键改原因返回409，不要把重放作为重新派发。来源不存在404，尚未失败或非TPE来源409；并非所有failed都可恢复，还须支持的关闭证据、目录/摘要、检查点数值与累计预算校验。202只表示恢复受理，不是成功保证。

能力查询现在返回failure_retry_supported=true、failure_retry_enabled（实际维护者开关）和retry_endpoint_template。默认仍关闭，需与根提交一样显式启用并配置目录；通用/jobs/{id}/retry不因本批而放宽。下方历史“公共恢复未开放”由本节更新；交付失败HTTP矩阵、运行中取消等未完成验收仍保留。

## 2026-10-14 OPT-01i-11n：待接线的失败恢复准入

内部retry_configured已要求维护者启用及非空允许目录。新恢复子Run会再次检查冻结源订单的数据引用、目录与摘要；幂等重放只返回既有子Run，不重复读取或执行。请求只允许idempotency_key与reason，不接受模型/训练参数或目录覆盖。

这只是恢复登记准入，执行前仍必须通过已有检查点数值验证与累计预算规则，不能把预检结果当恢复授权。真实配置恢复链路已验收；本批尚未增加公共retry路由，failure_retry_supported仍为false。

## 2026-10-14 OPT-01i-11m：TPE专用提交入口（默认禁用）

维护者通过 `create_app(..., tpe_data_roots=[绝对数据目录], tpe_submission_enabled=True)` 显式启用；缺省false，不配置目录时不允许启用。未增加CLI/环境变量参数，也未替用户启动生产服务。

先查询 `GET /capabilities/cnn-tpe`：training_submission_supported说明专用入口已实现，training_submission_enabled说明本机是否配置启用；两者不能混用。提交到 `POST /cnn/tpe/orders`，请求使用11k的生产单字段（直接提交对象，不包order），必须包含稳定order_id/idempotency_key、CPU/ONNX及完整TPE配方/摘要数据引用。请求仍须现场检查环境和目录/数据，不接受预检结果作为许可。

成功返回202及order_id/job_id/status/idempotent_replay。之后查询GET /jobs/{id}，成功后按需读取/card和/model。202不是训练成功；验收不达标与运行成功须分别展示。相同请求重放只返回原始Run，不重复训练。若受理返回500，可能已经登记任务，保留原身份原样查询/重放，勿换键重复创建。

通用POST /production-orders仍不接受TPE。failure_retry_supported=false：失败续训HTTP本批未开放，不能用通用retry绕过；内部恢复能力不等于公共接线完成。当前范围是受控独立CNN串行CPU/ONNX合同，不代表多种子、多目标、并行或组合TPE全面支持。下方历史章节“公共训练未开放”由本节更新为“专用入口已实现、默认禁用”。

## 2026-10-14 OPT-01i-11k：待接线的训练提交请求

新增TPEOrderSubmit请求模型，沿用生产单字段但要求显式稳定order_id、非空白idempotency_key及requested_delivery_format=onnx；device只能cpu，delivery_options只能省略或{}。显式onnx_simplify/fmu_readiness_check也拒绝，不静默忽略。created_by保留到冻结订单，验收规则仍按既有v2合同校验。

不生成随机订单身份或时间戳，重复相同请求生成一致快照；请求模型通过不代表已完成图/数据/环境/目录检查。该模型尚未接入公共训练路由，training_submission_supported仍为false，不据此启用前端训练按钮。

## 2026-10-14 OPT-01i-11j：预检提前校验验收规则

TPE完整订单预检现复用已有v2验收规则及变量单位校验。acceptance_criteria省略或[]仍表示未申请验收；旧对象、null、未知指标、错误比较方向或单位声明等会提前拒绝。通过预检只证明规则合法，不证明指标一定可得或精度达标；最终仍以实际交付的acceptance结果为准。此补齐不开放TPE训练提交。

## 2026-10-14 OPT-01i-11i：前后端先查询预检能力

调用 `GET /capabilities/cnn-tpe` 获取configuration_endpoint、data_endpoint、data_directories_configured及带中文说明的parameter_schema。data_directories_configured只说明服务端有非空目录配置，不表示目录当前可读、依赖可用或数据有效；runtime_checked固定false，每次预检另行检查。

当前training_submission_supported=false，必须保持TPE训练按钮禁用。http_cancellation_supported和client_disconnect_cancels也为false，不要展示不存在的HTTP取消功能；数据预检默认30秒、最大45秒。该能力查询不返回服务端目录，不读取数据或创建Run，不能作为预检结果或执行凭据。

## 2026-10-14 OPT-01i-11h：数据预检HTTP（维护者显式启用）

服务维护者构造应用时传入 `create_app(..., tpe_data_roots=[绝对本地数据目录])`；不配置或空列表时禁用数据预检，返回503/TPE_DATA_PREVIEW_DISABLED。目录须存在、不可重定向，不能是整个卷根；应由维护者管理并禁止不可信主体修改。当前未增加CLI或环境变量配置入口。

调用 `POST /cnn/tpe/preflight/data`，请求体为 `{"order": <完整TPE订单>, "timeout_seconds": 30}`。超时为1～45整数秒，默认30；order数据引用须为允许目录内的绝对本地NPZ路径/file URI并包含规范sha256摘要。不接受远程/UNC、路径穿越、目录外文件或客户端传入allowed_roots。父进程拒绝访问时为403/TPE_DATA_ACCESS_DENIED，父子进程均校验目录；其它返回沿用11d合同。

这是有界同步观察，不创建训练Run。HTTP断连不自动取消子进程，服务端继续按本次超时监督；没有独立HTTP取消句柄，不能向用户显示“断开即已取消”。可返回200不等于锁定文件/训练许可，TPE生产单提交仍关闭。下方历史章节关于数据预检未注册HTTP的描述由本节更新，关于训练未开放仍有效。

## 2026-10-14 OPT-01i-11f：隔离预检依赖一致性

内部数据预检会比较父进程与子进程实际导入的Optuna、torch、numpy、onnx、onnxruntime版本，并在数据读取前检查子进程满足既有版本/CPU provider要求。版本不一致时拒绝；返回的runtime_versions不能被理解为包文件或原生二进制摘要认证。此改进不开放数据预检HTTP或TPE训练提交，已开放的仍仅为配置预检HTTP。

## 2026-10-14 OPT-01i-11e：配置预检HTTP现已接通

调用 `POST /cnn/tpe/preflight/configuration`，请求体为 `{"order": <完整TPE订单配置对象>}`。order使用内部冻结订单字段（必需身份与完整配方/数据绑定等），不是把包含idempotency_key、created_by等提交封装直接放入order；不接受额外顶层字段。返回及错误合同见11c章节，完整结构可查当前OpenAPI。

本接口不读取训练文件、不创建订单/Run、不授予执行许可。即使返回200，`POST /production-orders`仍不支持TPE采样；前端只能展示“配置预检通过，数据未检查”，不能显示“可开始TPE训练”。目前没有 `/cnn/tpe/preflight/data` 或 `/cnn/tpe/submit` 路由。下方11b～11d是历史批次记录，其中“未注册HTTP”现仅对数据预检与训练提交仍成立。

## 2026-10-14 OPT-01i-11d：待接线的数据预检合同

内部 `data_preflight` 返回实际数据摘要、train/validation/test行数、输入通道、输出变量和空间形状，并明确data_validation=observed_valid、process_stopped=true。writes_performed=true只代表写过临时报告；write_scope=temporary_report_only，persistent_state_modified/data_identity_reserved/dispatch_authorized均为false。它不创建Run，不锁定数据文件，也不能代替提交时重新校验。

新增错误映射：TPE_DATA_PREVIEW_BUSY/409、TPE_DATA_PREVIEW_TIMEOUT/504（仅已确认停止）、TPE_DATA_PREVIEW_CANCELED/409、TPE_PREVIEW_OWNERSHIP_UNKNOWN/503（需维护者协调，不自动重试）、TPE_DATA_PREVIEW_REJECTED/422；其它内部错误为TPE_PREFLIGHT_FAILED/500。原始进程回执和本机异常信息不对外返回。当前仍是内部合同，未开放对应HTTP路由或TPE订单提交。

## 2026-10-14 OPT-01i-11c：待接线的配置预检返回合同

内部 `configuration_preflight(manager, order)` 返回contract、configuration_valid、runtime_versions、order_fingerprint、data_validation、dispatch_authorized、writes_performed。其中data_validation固定not_performed，后两项固定false；配置通过不表示训练文件存在或内容有效，也不创建Run或允许执行。

错误码及建议HTTP映射为：TPE_CONFIGURATION_INVALID（422，参数/架构/预算不符合合同）、TPE_RUNTIME_UNAVAILABLE（503，算法服务运行环境不满足要求）、TPE_PREFLIGHT_FAILED（500，预检或内部报告异常）。对外显示固定中文消息，不展示原始异常或本机路径。当前仅内部合同，尚未注册HTTP路由；前后端不得据此自行开放TPE订单提交。

## 2026-10-14 OPT-01i-11b：待接线的TPE参数合同

算法侧新增 `CNNTPEParameters` 严格参数模型，可生成带中文description/description_zh的JSON Schema；尚未发布到HTTP或能力目录。八项全部必填：sampler、search_space、max_trials、timeout_seconds、seed、startup_trials、max_suggestions、max_reserved_epochs，不接受workers、repetitions或multi_objective等额外字段。

此Schema仅作接口合同准备，不能让前端提前开放TPE提交。候选范围和静态预算通过后，实际CNN架构、epochs×max_trials、完整冻结订单、数据摘要与运行环境仍须服务端校验；尤其不能以Schema通过代替预检或执行许可。当前公共接口继续使用既有有限候选HPO合同。

## 2026-10-14 OPT-01i-10z：内部显式队列协调

首次入队失败或服务重启后，pending不代表正在执行。先查看 `runtime_observation`；`coordination_required=true` 仅提示需协调，不授予恢复权限，也不能据此断言旧进程已停止。

算法维护者内部可调用 `dsnnml.service.tpe_queue_coordination.requeue_pending(manager, run_id)`，仅针对仍为pending、冻结order/status副本完整且无队列转换或执行痕迹的Run。返回 `{run, enqueued}`；本机已有正常排队owner时enqueued为false，不重复提交。实际执行权仍由原有队列事务授予，调用成功不等于已开始训练或保证训练成功。

此操作保留同一Run与attempt，不是失败续训（后者创建子Run），也不是重放提交自动重跑。缺文件、状态不符、已有转换/执行痕迹或残留owner均拒绝，不自动修复。线程池拒绝后保持pending，可在环境恢复后再次显式调用。当前没有对应公共HTTP路由，外部团队不要直接实现或调用此Python内部入口；公共TPE受理仍未开放。

## 2026-10-14 OPT-01i-10u：内部TPE数据身份要求

内部根订单提交已要求 `data_bindings.<CNN节点ID>.training_data.checksum` 为 `sha256:` 加64位小写十六进制摘要，针对实际NPZ文件全部字节计算。无摘要不登记；摘要随订单冻结。外部数据维护方应保存版本化文件及对应摘要，不能在同一路径原地覆盖已提交版本。

新Run登记前执行独立受控进程的数据校验，实际摘要和订单必须匹配；执行时仍再次检查。配置预检通过不代表数据有效，数据观察也不是文件锁、不可变存储租约或永久有效的执行许可。相同订单的幂等重放只返回原始根Run，不重新检查数据或派发；首次排队失败留下的pending不会因重放自动重跑。

本节是算法内部已实现合同，公共TPE Schema/订单受理与重试尚未开放，不能据此向当前生产订单接口新增sampler=tpe。

## 2026-10-14 OPT-01i-10o：TPE模型下载

资源释放补充（OPT-01i-10p）：已通过ASGI 2.0/2.4小型故障模拟，覆盖发送响应头/正文失败、提前断连、取消、读取失败，另模拟临时写入失败；响应最外层finally负责释放流。仍不代表实际网络中断、磁盘满、大文件或并发容量已经验收。

内部TPE成功Run的 `GET /jobs/{id}/model` 现在先完整验证完成记录和交付证据，并将模型响应固定到独立临时流；返回字节SHA256须匹配已登记publication，不能仅凭磁盘文件存在放行。字节或证据失配返回409 / JOB_ARTIFACTS_INVALID，不退回旧模型。非TPE下载行为不变。

TPE暂不支持FMU和降维bundle，对应接口返回404，即使目录中有同名文件。模型/卡片按需读取，不作为轮询接口；验证会增加请求延迟，模型超过8MiB使用临时文件缓冲，继承发布1GiB上限。未验证并发容量、大模型、临时盘满及断连行为，不据此提供生产容量承诺。

## 2026-10-14 OPT-01i-10n：TPE成功状态与最终卡片

仅针对内部已登记TPE：`GET /jobs/{id}` 和任务列表以仓库Run为准。成功后根目录status.json可能保留running阶段快照，根card.json保留发布阶段原文；它们是冻结证据，不可自行覆盖或据此判断当前任务状态。

`GET /jobs/{id}/card` 对成功TPE完整核验已提交完成记录和交付证据，返回独立最终卡片，包含与Run一致的acceptance。证据损坏返回409 / JOB_ARTIFACTS_INVALID，不退回根目录阶段卡片；未成功仍返回409 / JOB_ARTIFACTS_UNAVAILABLE。成功与验收通过是两个概念，应继续读取acceptance的结果，不把succeeded等同工程精度达标。其它组件卡片接口行为不变。

前端用任务状态接口轮询，终态后按需读取最终卡片，避免高频重复完整交付核验。本批不宣称其它制品下载出口已具备相同TPE门禁，公共TPE订单受理仍关闭。

## 2026-10-14 OPT-01i-10j：内部 TPE 查询观察（公共受理仍未开放）

重启协调补充（OPT-01i-10k/10l）：已提交failed/canceled但状态文件未同步时，算法服务只重放已有且唯一的关闭记录；证据损坏、冲突时保留现场，不重跑。若状态文件已与仓库规范快照逐字节一致，启动时不再重复关闭器的数值核验。这只是副本无需修复，不是制品或恢复已验收；重试与发布仍须各自完整校验。成功副本协调与更多阶段重启矩阵仍待完成。

仅针对已由内部可信路径登记的 `cnn-tpe-order-v1` Run，`GET /jobs/{id}` 与 `GET /jobs` 增加 `runtime_observation`。其它执行合同返回 null；本节不授权提交 TPE 订单，也不改变现有 HPO 受理范围。

| 字段 | 类型 | 展示含义 |
| --- | --- | --- |
| scope | string | 固定 local_tpe_owner，仅当前服务进程观察 |
| observed_status | string | 观察时的仓库状态；与外层 status 分次读取，可能发生并发变化 |
| owner_active | boolean | 本机存在未结束 Future 和取消 token，不证明子进程存活或已停止 |
| cancel_request_status | string | absent 未记录、recorded 有效已记录、unreadable 无法可靠读取 |
| cancel_requested | boolean/null | 是否有效记录取消请求；证据不可读为 null，不代表已取消 |
| coordination_required | boolean | 非终态无本机所有者，或请求证据不可读；需算法服务维护者协调 |

TPE `POST /jobs/{id}/cancel` 响应增加 `cancel_requested`；running 请求记录后仍可返回 running，前端应显示“已请求取消，等待停止确认”，不能提前显示“已取消”。pending 可通过队列事务直接成为 canceled。非 TPE 取消响应不增加该字段，保持原结构。终态已提交但本机缓存滞后，或终态提交赢得取消竞争时，返回 409 / JOB_NOT_CANCELABLE，不覆盖终态。

查询不改变 Run、账单、文件或取消 token。`coordination_required=true` 不允许前后端自动重跑、改状态或自行宣布恢复安全；`owner_active=false` 也不是进程停止证据。真实交付和重试仍须通过各自权威状态及证据校验。

## 2026-10-07 OPT-01e-40：多架构双目标的展示语义

两个不同通道规模CNN并行候选的HTTP恢复与选优已验证。candidate_groups.objective_values用于展示验证标准化MSE与实际可训练参数量；pareto_candidates为非支配候选，不保证只含一个。selected_candidate/selected_trial由请求中预声明的lexicographic优先级决定。本轮参数量优先选中48参数模型而非94参数模型，不表示精度一定更优，也不等同延迟或显存优势。不要将单次最小合成数据验收解释为工程精度证明。任意自定义架构与多种子多架构联合验收仍需独立证据。

## 2026-10-07 OPT-01e-39：发布中断不等于交付成功

并行CNN发布中途或所有文件写盘后、成功登记前发生节点硬退出，Run仍为failed，磁盘可能保留部分甚至全套产物。外部后端不得扫描目录或仅凭ONNX/card文件存在导入为正式模型；应依据权威Run成功状态及交付引用。恢复仍先retry/validate，再retry创建新Run；本轮两窗口均验证候选reuse、无新增训练、新Run重新导出，源文件不修改。前端应展示失败与可重试状态，不把残留文件显示为成功交付。服务整体重启及任意写盘时刻不在本轮验收范围。

## 2026-10-07 OPT-01e-38：硬退出提交窗口接入边界

显式CPU并行CNN（hpo.workers=2）可处理检查点完整写盘、父搜索日志尚未登记时的硬退出：监督方确认受控进程树结束并封存观察，再执行来源/预算/数值预检。前后端继续使用POST /jobs/{id}/retry/validate和POST /jobs/{id}/retry，无强制采纳文件参数，不修改原Run日志或凭据。文件存在或Run为failed不代表可恢复，以预检结果为准。

内部凭据升级1.1，不兼容旧1.0；原journal不变。报告recovery.actions.required_progress表示恢复起点。本轮未登记epoch1→新Run续训1epoch→ONNX通过，不代表发布中断或任意损坏均可恢复。发布硬退出、混合候选仍待。

## 2026-10-07 OPT-01e-34：执行方式与选优策略分列

并行报告的`execution_mode=parallel`用于显示执行方式，`max_workers`表示并发上限；`strategy`仍描述单目标、重复种子或Pareto选优，不应从strategy字符串推断串行/并行。本轮1个候选、种子17/29、均值聚合、验证损失和参数量双目标的HTTP失败恢复通过，按预声明seed29交付；这不是多架构Pareto竞争验收。包含种子的评估总数必须≤16，不能只按候选组数判断并行预算。

## 2026-10-07 OPT-01e-33：恢复报告与完整批次恢复

并行HPO报告新增`recovery`，Job summary新增同义`search_recovery`：`mode`为fresh/retry，`source_run_id`为来源Run或null，`prior_reserved_epochs`/`prior_elapsed_seconds`是继承预算，`actions`逐候选列出start/resume/reuse、`required_progress=[completed_epoch, completed_batches]`及`additional_reserved_epochs`。后者是预扣额度，不是实际完成训练轮数。应使用这些字段展示搜索的恢复起点；选中候选导出阶段的`resumed_from_epoch`不能代替搜索来源进度。

本轮真实HTTP完整batch恢复从[0,1]续训到2epoch，导出及源文件不变检查通过。只覆盖单候选有序异常后的完整batch，不涵盖更新中间状态、硬退出或并发混合候选状态。

## 2026-10-07 OPT-01e-30：提交边界与双候选恢复

`hpo.workers=2` 在生产单提交/重试构造时要求独立CNN、显式`device=cpu`、ONNX交付；`auto`、CUDA、FMU和组件组合当前拒绝，不隐式降级为串行。默认workers=1不受本次新增限制。两个候选各1epoch的真实HTTP恢复现已通过，均reuse且累计训练预算保持2；损坏监督凭据的重试返回409且不新增Run，相同幂等键重放返回原Run。该证据不覆盖压力、GPU、其它平台或并行多种子/多目标恢复。

## 2026-10-07：CPU 并行候选与重试

`recipe_snapshot.nodes[CNN节点].parameters.hpo.workers`：整数，允许1或2，默认/推荐1；中文名“候选并发进程数”。1保持原串行搜索；2显式选择CPU隔离进程并行，最多同时两个候选，包含重复种子的总评估次数不得超过16。每候选独立状态，验证集选优，只交付一个模型；不表示GPU并行、吞吐保证或参数量/内存硬限额。

独立CNN、CPU/ONNX是当前接入范围。恢复现阶段要求Windows受控进程退出凭据；先调用`POST /jobs/{id}/retry/validate`，通过后调用`POST /jobs/{id}/retry`。服务核对来源链、阶段、进程退出、文件和数值检查点以及累计预算，再在数据库事务中比对来源并创建新Run；来源或预算不符不能静默从头训练。缺凭据、硬退出未封存日志、发布中断窗口仍可能拒绝恢复。

本轮实际证据：1候选1epoch的HTTP发布前失败→预检→恢复reuse→ONNX交付通过，无新增恢复epoch。双候选HTTP、并行重复种子/多目标、GPU和其它平台恢复尚非本轮验收；不得用此记录宣称完整发布。

## 2026-10-01 OPT-01c-1：受控双目标首链

hpo.multi_objective已支持validation_standardized_mse和trainable_parameter_count（两者均minimize），须列明两个objectives及selection.strategy=lexicographic、selection.priority的完整目标排列。不得自动代填权衡顺序；首目标不同即决定选择，当前不支持容差/约束阈值/自动折中。未知目标明确拒绝，真实延迟、显存和其它目标仍为后续范围，不能把参数量当替代测量。

训练节点返回实际可训练张量元素数，选优时与预置/自定义架构精确计算交叉核对（不计BN运行统计buffer）。生成非支配候选集合，按事先声明优先级选一个；可与repetitions组合，误差按mean/worst聚合，参数量各seed相同，交付预定seed。模型仍只交付一个，不能把Pareto列表理解成所有候选都可下载。报告1.2包含objective_definitions、candidate_groups.objective_values、pareto_candidates和selection_values，test不参与选择。

78项联合检查通过，包括预置Conv2d单种子/多种子真实CPU HTTP、原搜索回归和自定义1d/2d/3d张量计数（无训练）。多目标跨Run恢复、硬中断、其它架构训练和业务验证尚待；不能沿用旧单目标恢复测试冒充多目标已验收。字段及示例见前端参数配置规范5.1节。

## 2026-10-01 OPT-01b-3：CNN多种子生产首链

可选hpo.repetitions已开放，必含training_seeds（唯一有序uint32列表1..16）、aggregation（mean/worst）、delivery_seed（列表中的预定种子）、max_evaluations（1..256）。max_trials仍是参数候选数量，展开为候选×种子的独立训练试验，覆盖节点seed；次数不得超过显式额度，epochs×候选×种子不得超过256。原未启用请求不变。字段与推荐值见前端参数配置规范第5节。

每试验独立检查点、参数和编号，累计预算/直接来源恢复沿用原机制，恢复身份额外绑定聚合及重复合同实现。先按聚合验证损失选候选，再交付该候选预先指定的种子模型，不选最好种子、不平均权重、不新增交付训练。candidate_groups记录各seed损失、均值、总体标准差、最差值；selection_value是候选分数，不等于交付模型best_val_loss。test只用于交付模型验收，不选候选或种子。

本轮真实预置Conv2d单候选双种子、各1epoch CPU HTTP默认node_process→模型卡/下载通过；进程内真实首种子完成后取消、从直接Run恢复仅执行缺失种子3个Adam步，累计2轮、源日志不变。坏交付种子/次数/重复种子HTTP422零Job。联合53项通过含原单种子回归；没有GPU/压力/部署。跨服务HTTP retry、多种子硬中断、自定义/Conv1d/3d多种子和真实业务未专项验证。当前仍单目标验证MSE，库内帕累托能力不代表HTTP多目标已开放；新实现摘要变化也意味着旧搜索的实现身份可能不符，不绕过恢复门禁。

2026-09-23，B4-CNN-4a；需求 OPT-01/02、STATE-01、DES-01/03、PAR-01、ASSET-01。
本仓库负责算法计划、训练、恢复、选优及交付；外部团队负责正式控件、组件目录和业务权限。
这是有限候选搜索，不是TPE、无限搜索、SAC训练控制器、任意DAG或继承权重搜索。

## 1. 两种用法

| 用户意图 | 节点参数 | 搜索空间 |
|---|---|---|
| 固定一个自定义架构，只比较训练设置 | `component_definition` 为完整已校验定义 | `lr`、`batch_size` 的候选列表 |
| 比较不同自定义架构 | 顶层仍提供完整 `component_definition` 标识自定义路径 | `component_definition` 为完整已校验定义列表，可再组合lr/batch_size |
| 继续使用预置CNN | 省略顶层 `component_definition` | 原lr/batch_size/channels/kernel_size列表，行为不变 |

顶层定义不是一个自动追加的试验；搜索空间有定义列表时，列表会替换每个试验中的顶层定义。
若希望顶层定义参与比较，显式把它放入列表。不同定义可以是不同ID，也可以是同ID的不同版本。
同一 `(component_id, component_version)` 在整单中只能对应一种完整内容（含顶层定义）；
完全重复的定义候选禁止。不同身份但相同架构并不保证值得重复计算，前端可提示冗余但不可静默合并版本。

自定义路径禁止顶层或搜索空间中的 `channels/kernel_size`，以免两个结构来源竞争。
不接受层路径自由覆写，例如 `architecture.blocks.0.out_channels`。
要比较层宽、卷积核、激活、池化、隐藏头或Dropout，先构造完整新定义并校验，再将结果放入列表。
所有候选共享同一数据、输入输出变量及网格；每个试验独立初始化、新建Adam、从头训练，不使用cnn_transfer。

## 2. 前后端调用顺序

1. `GET /capabilities/component-designs`：`hpo_supported=true`；再从
   `GET /capabilities/components` 的CNN `parameter_schema.properties.hpo` 读取有限搜索Schema。
2. 对每个架构草稿调用 `POST /component-definitions/validate`，请求 `{"definition": 草稿对象}`。
   必须检查响应 `valid=true`，保存返回的完整 `definition`（带摘要）；不能只保存architecture。
   该接口只校验定义、不创建业务目录；外部后端维护不可变ID/版本。摘要不是签名。
3. 生产图节点仍为 `component=CNNFieldEncoder`。自定义节点删除预置channels/kernel_size，填入顶层定义；
   根据两种用法配置 `parameters.hpo`。全部试验受同一个节点epochs、训练seed及数据契约约束。
4. `POST /model-graphs/validate`，检查 `production_ready`；结合原数据预检确认NPZ及绑定。
   图校验会检查所有提供的定义，即使max_trials较小、某个定义未抽中，也不能携带无效定义。
   每个定义按本单实际输入C、输出K检查≤5,000,000参数；这不是显存、RSS或时长保证。
5. 原 `POST /production-orders` 提交；建议新建显式 `initialization_policy=fresh`。
   语义/图非法返回422，不创建任务；运行中的数据/预算/存储故障按既有异步失败合同处理。
6. 轮询 `GET /jobs/{id}`；展示 `summary.hpo.trials` 和 `selected_trial`，不要拿进度试验当可下载模型。
   成功后使用 `/card`、`/model` 等既有交付接口；外部团队不要读取、修改内部搜索日志或原生检查点。

下面是后端组装逻辑（`definition_a`、`definition_b` 为步骤2真实返回的完整对象；`request` 为已完成数据绑定的生产请求）：

```python
node = request["recipe_snapshot"]["nodes"][0]
node["component"] = "CNNFieldEncoder"
p = node["parameters"]
p.pop("channels", None)
p.pop("kernel_size", None)
p["component_definition"] = definition_a
p["epochs"] = 2
p["hpo"] = {
    "search_space": {"component_definition": [definition_a, definition_b]},
    "max_trials": 2,
    "timeout_seconds": 120,
    "seed": 9,
}
request["initialization_policy"] = "fresh"
# 随后图/数据预检，再POST /production-orders；这段本身不发起训练。
```

仅调学习率时，将search_space替换为 `{"lr":[0.001,0.003]}`，顶层定义不变。
若同时比较2个定义和2个学习率，乘积为4；max_trials=2只抽取其中2组，不保证每种架构都被覆盖。

## 3. 字段、约束及推荐值

以下路径相对 `parameters.hpo`，推荐值仅用于小规模链路验收，不保证工程精度或收敛。

| 参数 | 中文名 | 类型 | 范围/联动 | 推荐值 | 中文解释 |
|---|---|---|---|---|---|
| `search_space` | 搜索空间 | object | 至少1项；自定义仅lr/batch_size/component_definition | 先只搜索lr | 列表笛卡尔积，经固定种子打乱后取max_trials组 |
| `search_space.lr` | 学习率候选 | number[] | 1..16个唯一有限数，每项(0,1] | [0.001,0.003] | 未提供则沿用节点学习率 |
| `search_space.batch_size` | 批量候选 | integer[] | 1..16个唯一整数，每项1..1024 | 初次不搜索 | 未提供则沿用节点批量；数据/容量另行预检 |
| `search_space.component_definition` | 架构候选 | object[] | 1..16个完整定义，身份/版本无冲突，摘要有效 | 初次固定1个架构调参；需要结构比较时2个定义 | 不自动生成或改写业务组件；定义字段见自定义组件指南 |
| `max_trials` | 实际试验数 | integer | 1..16且≤组合数；乘节点epochs≤256 | 2 | 不随retry重新获得新额度 |
| `timeout_seconds` | 累计协作时间预算 | number | 有限1..3600秒 | 120 | 搜索及交付共用；沿重试链累计，非操作系统硬超时 |
| `seed` | 候选顺序种子 | integer | 0..2^32−1 | 9 | 只决定候选顺序；网络初始化仍由节点训练seed控制 |

候选乘积≤256、每轮搜索最多16个试验，整条重试链累计预扣训练轮≤256。
定义的所有候选在采样前校验；每个试验保存自己的完整定义，候选之间不共享可修改对象。
无新增默认HPO；省略hpo关闭搜索，不能传null。epoch、数据轴、设备、损失函数不属于本版搜索维度。

## 4. 选优、产物与恢复身份

- 目标固定为最低 `validation` 标准化MSE；分数相同时取候选计划中靠前者。
- 测试集不参与排序；只有选中试验进入最终test和ONNX导出。选中模型从完成检查点恢复，不再训练一遍。
- `summary.hpo.trials[].parameters` 保留每个有效配置；`selected_trial` 为1起始编号。
  模型卡 `extra.component_definition` 和原生快照定义必须对应选中试验，不是顶层默认架构。
- 失败retry复用直接来源中可信的已完成试验或候选内部epoch/batch点。Dropout RNG、BN状态、Adam和数据顺序一起恢复。
  自定义构造器/结构校验实现摘要加入搜索身份；定义、顺序、数据、设备或环境变化均拒绝续跑。
- 源日志/检查点保持不变；新Run拥有导入副本。内部部分恢复额外预扣1轮重放额度，不返还已用时间。
  缺失、损坏、无可信终态且无有效监督证据或预算耗尽时失败关闭；不搜索全局其它订单、不悄悄从头重跑。Windows独立CPU/ONNX受控监督退出恢复已连接受理数值预检与执行复验，具体边界见[CNN自动调参指南](CNN自动调参接入指南.md)。自定义Conv2d双架构（BN/dropout）的首批、选优/发布前及半发布硬退出已实际验收，权重和选优与连续训练一致；完成训练后的恢复实测零Adam更新。该证据不覆盖Conv1d/3d、自定义fresh硬退出、其它平台或真实生产规模。

### 重新训练的两个不同选择

`POST /jobs/{id}/retrain` 不提供新recipe时复制**整份原搜索计划**，创建fresh新订单并重新搜索。
若用户选择“按最佳配置重新训练”，后端从实际结果中取选中trial的完整parameters（它已不含hpo），
替换复制配方中CNN节点的parameters，并在retrain请求显式提交完整 `recipe_snapshot`。
这只是配置复制，不继承搜索模型权重；原搜索及产物不变。不能只复制顶层默认component_definition。
HPO任务本身仍不能作为candidates父模型；不能通过此次新增能力绕过原父资格校验。

## 5. 验收与外部任务

算法侧本批包含候选计划、中文能力Schema、构造身份、严格恢复以及公开HTTP故障/重启/retry/选中配置重训验收。
实际命令与结果见[回流记录](../CODEX_RECONCILIATION.md)，当前交付范围见[基线](项目当前状态与交付基线.md)。

前端：区分固定架构调参与多定义比较；显示候选版本、预算、验证分数、选中版本和恢复状态；隐藏不兼容字段。
后端：保存每个已校验定义，冻结完整请求及数据引用；分开“复制整搜索”和“按选中配置重训”；不自行复制权重或重置恢复预算。
原型仅补能力说明与指南链接，未实现正式HPO控件或浏览器联调；不以界面演示证明训练支持。

未开放：CNN特征组合、更多算子、TPE/多种子/组合HPO、权重继承搜索、硬中断恢复。
本轮未做GPU、压力、真实业务精度、Linux/干净环境、FMU、新wheel、部署、依赖升级或commit/push。
