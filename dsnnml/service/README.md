# DSNNML HTTP 训练控制面

2026-11-28当前入口：[唯一执行队列](../../design/当前推进计划-20261124.md)。已完成的限定存储故障验收和剩余Git范围核对均以该队列为准，本页不复制历史下一步；Python3.8.20唯一执行，3.12仅留存，Linux TPE暂停、WIN01待审、FMU暂缓。以下带日期的进度与授权是历史记录，不扩大本轮权限。

离线运行入口见[部署README](../../deployment/docker/README.md)及[两份式交付方案](../../deployment/docker/SPLIT_DELIVERY.md)。环境镜像和算法资料分发分开，运行仍是一个完整服务容器；拆分工具与环境复用校验已实现，但旧两包不含当前全部源码，本轮不重新打包。数据URI必须使用容器可见路径；Compose重建或换镜像不授予旧Run恢复资格。

2026-12-04 D116现行范围：精确v5～v8已限定接通、默认关闭。v7为预置POD＋保存GNN定义；v8为派生POD定义＋保存GNN定义；均接原PODDecoder，可含既有固定标量场PINN。v8支持固定/自动选阶，定义不是继承权重；请求阶数与实际拟合阶数分开。仅CPU/fresh/ONNX，v2/v4不扩权，维护者提供独立配置/批准摘要/凭据；前后端沿用生产预检/提交/查询/retry，不自行指定存储目标或资格。恢复不训练/重新拟合/导出，不回填旧Run或自动启用服务。配置和HTTP示例见[存储方案](../../design/对象存储接入方案与开发计划.md#当前派生pod输出准入d1162026-12-04)，以下日期化状态仅为历史。

2026-12-04 D113补充：保存GNN保留D97候选已完成四类配方、四类真实失败恢复窗口共16项；不训练恢复、不重复上传，batch1/2/4与原检查点一致。此为旧候选的限定资格，当前主源码11文件差异待验，v7/v8仍关闭；v5/v6现行边界不变，无新增业务接口。下一派生POD真实窗口及各自当前准入，见[存储方案](../../design/对象存储接入方案与开发计划.md#保存gnn四配方真实恢复矩阵d1132026-12-04)。

2026-12-04 D114补充：派生POD保留D101候选五类配方、四类真实失败窗口共20项通过，恢复不训练或重新拟合POD，原始说明v3与交付v8身份保留。当前主源码仍有6文件差异，v7/v8均未开放；下一逐类独立当前候选验收，不新增业务API、不改v5/v6边界。见[实际矩阵](../../design/对象存储接入方案与开发计划.md#派生pod五配方真实恢复矩阵d1142026-12-04)。

## 历史进度与既有接口说明

2026-12-04 D111：保存LSTM四类CNN来源的四类真实存储恢复窗口，已在保留D93候选全部通过（16项）。当前主源码有11文件差异，需受影响回归后才接通v6；不新增业务接口，不因旧候选成功扩大权限。v5保持D110限定接通，v6～v8仍关闭；当前证据见[存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-12-04 D110现行补充：v5自定义Conv1d/2d/3d冻结CNN＋预置LSTM已接通限定输出与仅交付恢复，默认关闭，须维护者提供独立配置及批准摘要。沿用生产预检/提交/任务查询/retry，不新增业务API；v6～v8仍关闭，旧v4不扩权。前后端不能在订单里指定上传目标、凭据或自行声明资格；输入和输出许可独立。准确配置、HTTP流程及实际验收范围见[存储接入方案](../../design/对象存储接入方案与开发计划.md)。以下D102及之前的关闭/待验结论保留历史身份，不覆盖本条。

2026-12-04 D94：真实存储验收命令新增显式`--cnn-saved-lstm`，独立选择v6；可与明确的自定义CNN维度组合，旧v4/v5默认不变。四窗口入口及错误配置前置拒绝已补，四类共享样例CPU/HTTP已验；真实MinIO尚待Docker恢复，主准入仍关闭。没有新增业务HTTP接口或生产启动许可，选择和未验证项见[当前存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-12-04 D93：新独立VAR-03候选接通v6输出范围与原始v3说明、权威CNN来源及保存LSTM定义；CPU/HTTP专项使用最小真实模型和内存存储SDK，结果见[批次记录](../../design/阶段收敛与Git审查清单-20261128.md)。主源码v5/v6正式准入仍关闭；真实MinIO及其失败窗口未完成，不自动安装、部署或更新旧两包。配置未命中的合法本地订单不因此获得上传权限。

2026-12-04 D92：VAR-03已补独立v6维护者输出合同，`variant_scope=cnn_saved_lstm`；配置、意图、Run登记及清单与旧v4/v5分开。准备/连续交付失败后的原事务恢复已用合成文件验收，但真实模型/HTTP及真实S3发布尚待补齐，v5/v6主服务准入仍关闭。无新增业务API，不要把加载配置成功当作上传许可。合同及无凭据示例见[当前存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-12-04 D91：预置二维或自定义Conv1d/2d/3d冻结CNN→已保存LSTM定义的新CPU/fresh/ONNX任务已补原始v3推理说明，保存完整LSTM定义与实际结构，原回执绑定原订单/模型；旧Run不补写。四类来源定向CPU/HTTP和数值检查通过，旧v4仍零上传；独立远端许可/发布恢复和真实S3尚未完成，不能使用旧v4或VAR-02的v5代替授权。字段和样例见[VAR-03接入说明](../../design/对象存储接入方案与开发计划.md)。

2026-12-04 D90：独立候选的真实存储验收入口已补三维度自定义CNN的准备失败、发布服务退出及三代恢复选择，并复用同一组合样例；CPU/HTTP与范围检查通过，真实MinIO故障尚未运行（Docker引擎不可用）。这些是维护者验收参数，不是新增业务API或公开输出资格。v5仍关闭，原恢复准入、预算及停止证明规则不变；详见[当前存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-12-04 D87～D89：自定义Conv1d/2d/3d冻结CNN＋预置LSTM已生成原始v2推理说明；独立v5配置/意图/回执/清单及共享事务已接通。D89独立源码候选完成三维度CPU/HTTP仅交付恢复及二维准备/多代失败、预算/停止证明拒绝；真实MinIO因Docker引擎未运行而尚未执行。主工作区公开提交仍关闭，不能用v5启动正式输出服务；旧v4不扩权。先补真实S3验收再开放准确范围，不回填旧Run、不重新训练恢复任务。字段、Schema和合成示例见[VAR-02接入说明](../../design/对象存储接入方案与开发计划.md)。

当前交付主线（2026-11-12用户确认）：保留Python3.8、FMU继续暂缓，优先离线导入运行；先做进度收敛、文档/样例完善及本机最小真实GPU验收。允许必要的隔离安装更新和审核后的Git提交推送，不自动全量升级依赖、不上传运行数据或镜像到Git。目标Ubuntu/GPU配置待提供，本机结果不等于目标机资格。以下历史“不安装/GPU/推送”约束仅描述当时批次，不覆盖本次授权；不补造旧凭据、不静默重训，WIN01仍待审。

当前 DELIV-07（2026-11-12）：已复用 CPU 机制接通普通 GPU 训练的持久启动、停止观察及恢复准入；停止证明不足拒绝，不补造旧凭据、不静默重训。Windows CPU/CUDA 监督22项通过；Linux新镜像监督CPU/CUDA各11项、GPU恢复12项、重启围栏6项通过。仅两处服务实现改变，依赖、训练算法及API字段不变；旧镜像/归档不会自动获得新能力。新候选身份与验收见 deployment/docker/gpu-stop-image-candidates.json；接口示例及限制见 design/GPU持久监督与恢复接入说明.md。同一可信OS/容器作用域内的服务退出已验，不代表跨容器/宿主、驱动挂起或未知目标Ubuntu资格。Python3.8保留，FMU暂缓，WIN01待审。

历史 DELIV-04/06 离线交付增量（2026-11-12；以下仅描述旧候选）：CPU/GPU两个linux/amd64镜像已完成本机导出、重新导入及断网运行验收，Python3.8.20，FMU未安装。CPU通过2个真实HTTP订单及21模型重生成；GPU通过10个CUDA订单及3个CPU-only拒绝场景。镜像身份不变，新增gRPC两镜像各7项、GPU限定恢复12项、CPU监督/恢复6项全部通过，0跳过；算法代码未改。gRPC限容器回环TCP；GPU数值/HTTP恢复不等于GPU服务退出后的持久停止证明资格（该机制仍限CPU）。非全新Docker或目标Ubuntu认证，ONNX推理仍为CPU，Linux TPE不扩大。本批只读挂载测试工具，不将开发依赖安装进镜像；旧包和失败证据保留。镜像、验收边界与重跑入口见deployment/docker/README.md、offline-image-candidates.json及offline-image-runtime-acceptance.json。Git历史已按冻结候选与敏感/运行文件清单核对，提交推送进度以Git交付核对记录为准。

历史NEXT-05D1记录：已修复CNN→LSTM可信启动凭据传递；独立候选0.1.16 / 1next05d1的Windows、Linux各85项限定CPU/HTTP验收通过，旧无凭据/未知停止仍拒绝、完成点不重复优化。仅两处算法文件变更；NEXT-04原包、失败证据及413/488项历史台账保留，不转计新包。其余精确需求在该批结束时尚未完成；当前进度以[P1收敛记录](../../design/P1交付收敛与需求复核.md)和演进计划首节为准。WIN01待审、FMU暂缓。

SAFE-02B接口接入：GET `/jobs/{job_id}/references`报告1.1，返回直接声明、引用方已提交状态及有界间接祖先链；POST `/jobs/{job_id}/cnn-temporal-cleanup/preview`新增可空`retention_plan`，仅说明保留组、状态计数和隔离前置缺口。两个请求均无正文；观察变化时不生成计划，始终不授权隔离/删除。详细字段、失败码与示例见[引用说明](../../design/Run反向引用盘点接入说明.md)及[预演说明](../../design/CNN-LSTM只读清理预演说明.md)。

<details>
<summary>历史冻结基线与当时执行约束（非当前授权）</summary>

当前进入已确认第二阶段：SAFE-01 Linux监督已完成本地限定收尾，SAFE-02A完整载荷语义及SAFE-02B已确认只读引用/保留计划均完成本地限定验收；完整引用围栏和隔离执行仍未实现。当前工作区已有增量，以下数值仅属于冻结候选基线，不授新代码资格。CLOSE192候选已冻结（0.1.16，2292源码文件/664包文件，Python3.8）。31能力域当前30个限定CPU域通过、0待执行、1待审。当前候选累计Windows5554通过、Linux5412通过/164跳过；Windows另有22平台跳过。资料域为当前外置文档检查，不增加冻结算法矩阵通过数；本地候选不是正式发布，未安装部署。


已登记：CLOSE192原31域/58批要求保留，补3批，共61批（61通过、0待执行）：60批冻结候选限定执行，1批当前外置资料。CLOSE239双平台各新增341通过、复用12项，旧98份同候选回执完整保留。CLOSE239资料复验保留在原handoff；CLOSE240归档资料核验另见原归档回执；旧冻结资料失败不改写，跳过不授资格。

已完成与未完成：SAFE-01已完成已确认范围的本地限定收尾：只读预检监督、普通CPU持久准入、Linux串行搜索所属后代/持久结算/五代恢复、Windows新终态硬退出及未知停止拒绝均有专项；SAFE-02A已补固定CNN→LSTM模型/优化器及最佳权重交付绑定的只读校验；SAFE-02B已补状态/有界间接引用、不可执行保留计划及隔离设计；剩余为完整引用协调/持久围栏、隔离实现（另需批准）、新候选剩余全版本回归（NEXT-04已冻结），不把任意后代、整机故障、取消Run恢复或Linux TPE视为已开放。CLOSE02-WIN01历史10秒延迟未归因，继续待审，不重复正常路径复测；P0不能写成全部通过。原限定P1与补充选择完成不等于1149文件全量回归；独立批准、目标环境及真实业务验收仍待确认，GPU、生产SLA及FMU未放行。

执行边界：保留来源、祖先、累计预算及部分产物，不放宽120秒、不静默重训。FMU暂缓；不安装部署、升级、GPU/压力测试、删除真实资产或commit/push。

冻结包与工作区状态（CLOSE192，2026-11-10）：CLOSE169深层恢复、CLOSE172导出/评估、CLOSE173有效性门禁、旧overrides拒绝及样例更新均已纳入。原工作区各158项、Windows253项、Windows234项仅作历史，不相加；本候选实际结果已独立登记。P0-1已完成，P0-2只统一资料，不代表14个P0域全通过。冻结后当前状态资料外置维护，原包/失败证据不回写，不重构未变算法wheel。

下一步：保留WIN01待审，SAFE-01/02A及SAFE-02B已确认只读范围已完成本地限定验收（本轮取演进计划首节及safe02b-final-closure回执）；NEXT-01已核对新候选范围与31域回归矩阵（同输入复用各115项、当前新增各17项，不授新候选资格）；NEXT-02/03选定监督、搜索及订单/跨模型恢复衔接已验（回执next23-final-closure）；NEXT-04新包身份已核验；NEXT-05D新增231项/平台；CNN时序传递修复已在独立新候选限定验收；继续剩余精确需求；完整使用围栏/隔离执行单独规划批准；真实清理另需授权。旧无凭据、未知停止和取消Run继续拒绝恢复，Linux并行/异常/TPE不自动开放。CLOSE192/CLOSE240原件保留，新代码不得继承旧候选通过数。最小CPU授权继续有效；已清除持续目标，无新目标或小时任务，不安装部署或自动删除。

交付核对与归档入口：[最终交付清单与外部确认项](../../design/最终交付清单与外部确认项.md)（CLOSE240，资料包非安装包）。

</details>


SAFE-01c普通重启中断恢复阻断：`POST /jobs/{id}/retry/validate`以200/eligible=false报告`RECOVERY_STOP_UNVERIFIED`，正式retry为409同码，不创建新Run；已受理后来源出现阻断则在runner前失败。来源和祖先以已提交记录复核，内部负向标记不能由客户端或普通状态更新清除。它不证明旧执行已停止，不自动fresh/retrain；POD、导入CNN与搜索/受控训练仍走各自专用准入，Linux TPE仍拒绝。正常新单和正常失败重试保持。请求示例和前后端处理见[API总规范](../../design/API接入总规范.md#普通重启中断任务停止阻断safe-01c)，当前代码与限定验收见计划首节。

来源/图预检当前口径：`POST /jobs/{job_id}/cnn-temporal-source/validate` 与 `POST /jobs/{job_id}/cnn-temporal-graph/validate` 共用既有监督实现，请求、响应和45秒监督期限不变。CLOSE192已按原builtin/custom各10项重新验收Windows管道等待、所属后代回收及原生收容/停止查询失败拒绝，原49秒断言也未放宽；不声称旧合并组600秒或生产性能保证。当前候选身份和实际检查见[计划首节](../../design/算法服务演进计划.md)，候选按[摘要](../../design/BASE-03b_安装交付一致性.md)识别。无法证明检查树停止时走既有FAILED；Linux仍为直接子进程限时，不具备Windows树资格。不改历史Run，不将预检结果视为恢复/清理许可，未安装部署；123/124及229—232等历史专项不并入本轮数字。

历史122批：既有CNN来源/图预检的Windows管道超时修复进入工作区，来源真实45秒阻塞写入回归通过，原来源/图两平台各107通过；接口与Schema不变。当时后代/未知停止/图故障专项尚待补齐，随后已由123—124批完成上述限定范围。正常结果只在所属进程树停止可证明后消费，未知监督走既有FAILED拒绝。Linux仍为直接子进程限时，113旧候选不含修复。[分批记录](../../design/算法服务演进计划.md)。以下旧批次描述仅保留当时范围。

## 当前接入入口（2026-11-01）

请先读 [API接入总规范](../../design/API接入总规范.md)：包括完整调用流程、JSON请求生成、状态/SSE、幂等、错误、下载和gRPC边界。
[完整HTTP参考](../../design/api/HTTP_API_REFERENCE.md)从源码生成134个方法/路径、249个Schema及逐接口curl模板；[外部团队任务清单](../../design/外部团队任务与验收清单.md)明确后端、前端与数据交付。
算法维护内部订单/Run和恢复证据，外部后端维护业务库/权限/资产审批，前端经业务后端访问。普通生产用production-orders，专用TPE使用独立入口；固定双目标已接`POST /cnn/tpe/multi/orders`及`POST /cnn/tpe/multi/jobs/{job_id}/retry`，维护者分别通过`--enable-tpe-multi-submission`/`--enable-tpe-multi-retry`启用，默认关闭。公开合同不等于目标环境就绪或允许任意多目标，须查询能力并遵守批准数据目录及Windows监督限制。

SAFE-02A当前接入：同一语义POST报告改为1.1，scope为feature_source_model_and_optimizer，新增model_identity及完整载荷/最佳权重交付绑定checks。请求仍无正文，训练与恢复门禁不改；原文件接口和清理预演不自动采纳语义通过。中文字段和完整示例见[语义规范](../../design/CNN-LSTM制品保留与安全清理规范.md)。

`POST /jobs/{job_id}/cnn-temporal-semantics/validate`（无请求体）：SAFE-02A已扩为特征、来源、完整模型/优化器载荷及最佳权重交付绑定的只读检查。D86区分原生产线程条件与单线程观察条件；保留原生产身份，其它源码/运行条件仍严格比较。响应仍为1.1，`semantics_verified`不是实际恢复、特征重算或删除许可。原文件接口不变，详见[完整调用/响应/失败边界](../../design/CNN-LSTM制品保留与安全清理规范.md#独立只读语义检查maint-01107批实现限定范围)。工作区实现不代表旧包或部署已更新。

历史108批该语义接口的Windows检查器复用受控预览监督，收容后才释放读取门，正常完成和超时都要求所属树停止可证明；未知情况返回incomplete/SEMANTICS_FAILED，不发恢复凭据。CPU环境只在新子进程内设置，SDK/服务宿主不修改。当时Linux仅直接子进程限时；SAFE-01b当前工作区已接入独立Linux监督，完成三层后代及语义请求期间主服务退出专项，停止证明不足仍拒绝。连接中断不等于通过，服务恢复后重做只读检查；部分报告不授训练恢复或删除资格。来源/图预检Windows监督由122—124批完成，Linux工作区由SAFE-01a补齐。实际回执见计划首节，不把新代码资格倒填旧冻结包。

独立POD失败重试使用原`/jobs/{job_id}/retry/validate`及`/retry`：逐代核对服务端启动/停止证据，或同库事务已关闭的未调用许可；未知来源拒绝。队列错误可能发生在Run登记之后，保留原幂等键查询既有任务，再对failed显式retry；canceled不能直接retry。前后端不传PID或内部凭据，数据团队保持版本/摘要及物化输入。[请求、响应和错误示例](../../design/API接入总规范.md#pod失败重试停止准入pod03c3)。最新源码验收与旧包覆盖范围见[当前计划](../../design/算法服务演进计划.md)，不能以旧安装报告代替本批验收。

普通生产在真正创建任务前应先调用 `POST /production-orders/validate`。它复用完整
`ProductionOrderSubmit`，聚合图、ArtifactRef绑定、适用数据合同、数据相关训练参数、设备、交付、
验收规则及运行时准入，返回固定分组 `checks`、逐绑定 `dataset_validations`、`error_items` 和
`warning_items`。接口不登记订单、不创建Run、不入队也不训练；只有 `valid=true` 且
`submission_ready=true` 才适合尝试正式提交，正式 `POST /production-orders` 仍会重新权威校验。

下面按批次保留的增量是历史过程，具体是否可用须核对目标环境能力与预检；不是所有条目的“未开放”都仍适用。

### CNN TPE 维护者配置（OPT-01i-11u）

`scripts/serve.py` 默认不开放TPE提交或数据预检。重复传入 `--tpe-data-root` 配置批准目录后仅开放数据预检；另外显式传 `--enable-tpe-submission` 才开放专用提交与失败恢复。仅支持Windows、thread管理器、默认owned节点进程和当前批准运行依赖；启用开关不是运行环境已就绪的证明。

配置示例（由维护者确认目录及运行依赖后手动执行，本轮未启动部署）：

```powershell
python scripts/serve.py --host 127.0.0.1 --jobs-dir D:/dsnnml/jobs --execution-mode thread --tpe-data-root D:/dsnnml/approved-data --enable-tpe-submission
```

目录必须预先存在、为本地绝对路径、非整盘且无重定向，至多16个；启动时由现有目录策略复核。不要批准由不受信任用户任意写入的目录。该配置不是用户权限系统，也不是不可变数据租约；提交的数据必须为目录内NPZ并声明SHA256。未提供目录或启用时使用process模式会在创建服务前拒绝。仅配置目录不隐式启用训练，外部请求不能覆盖这两项配置。

先查询 `GET /capabilities/cnn-tpe` 的supported/enabled，再按[HPO指南](../../design/CNN自定义架构HPO接入指南.md)预检及调用 `/cnn/tpe/orders`、`/cnn/tpe/jobs/{id}/retry`；不要改用通用production-orders或通用retry。CLI映射已通过无服务器启动测试，实际部署、端口权限和完整平台验收未执行。

模型登记持久化（ONLINE-02i）：SDK新增可选`InferenceEngine(registry_dir=...)`，CLI新增`--registry-dir 专用目录`和`--host 127.0.0.1`。登记固定ONNX字节，重启无需原始路径，损坏条目拒绝启动，不静默跳过；单模型128MiB、同ID不覆盖。未配置目录仍为内存模式。仅模型登记可持久化，下文会话/状态/快照仍仅内存；不是业务数据库或自动发布。详细机制和并发/故障边界见[推理手册](../inference/README.md)。

CNN推理接入核实（ONLINE-02h）：正式CNN产物已接二维物理量展平输入，不需要新增原生网格RPC。Conv1d/2d/3d分别按模型卡NCL/NCHW/NCDHW的C-order将单样本展平，SDK Predict使用`[B,C×空间大小]`，gRPC Predict再按行展平成一维inputs并传batch=B；Step传一行并可附版本前置条件。ONNX内部已重塑网格、输入归一化和输出反归一化，调用方不得再归一化。输出为模型卡有序目标物理量`[B,K]`。预置Conv2d/自定义Conv1d/3d正式各两版本1轮CPU专项已验证模型卡RMSE与SDK/gRPC结果、切换和回退。算法引擎只核对数值宽度，不能识别同宽度下错误通道/网格语义；外部团队切换前仍须核对input_variables/output_variables、单位、input_shape和flatten_order。详细见[多维卷积接入指南](../../design/CNN多维卷积接入指南.md)。此前02e～02g中“CNN网格尚未接入”的推断有误，实际缺口已用本批正式产物切换验收补齐；任意直接多维ONNX输入不是当前接口承诺。

最小切换接入样例（ONLINE-02g，无训练）：从仓库根目录运行 `.venv38/Scripts/python.exe -m scripts.run_inference_switch_example --output-dir artifacts/inference-switch-example`，目录必须不存在。生成两个合成ONNX（不是训练好的业务模型）并仅在127.0.0.1随机端口启动临时gRPC，执行完关闭。`verification.json`保存每次请求/响应/状态码、模型摘要和验收边界；protobuf JSON中uint64版本按字符串表示，默认空字段可能省略。预期成功Step输出依次为`[0,1,0,10,2]`，绑定版本依次`[1,1,2,2,3]`；旧版本Step为FAILED_PRECONDITION且不推进状态，回退恢复切换前状态，关闭后GetSession为NOT_FOUND。外部团队可复用调用顺序，不应将演示模型纳入预置业务算法或把本地明文服务当生产部署。样例不验证外部仿真时间回退、业务效果或恰好一次执行。

会话切换SDK/gRPC（ONLINE-02e）：`session_info(session_id)`/`GetSession`返回绑定快照，`binding_revision`初值1，仅切换/回退递增，不是步号。SDK调用`switch_session(session_id, target_model_id, expected_revision=..., expected_model_sha256=..., target_model_sha256=..., state_policy="reset")`，gRPC调用同字段的`SwitchSession(SwitchSessionRequest)`。要求已注册新ID、相同推理类型和输入/输出维度、支持单样本。先核对版本/摘要，再在会话锁内保存切换前状态并重置为目标模型的零状态；不继承不同模型的隐藏状态。`rollback_session(session_id, expected_revision=..., expected_model_sha256=..., state_policy="restore_snapshot")`/`RollbackSession`恢复最近一次切换前模型与状态，消费快照，版本继续递增。会话信息含rollback_model_id/rollback_model_sha256；连续切换只保留最近一份快照。冲突SDK抛EngineConflictError，gRPC返回FAILED_PRECONDITION，不应盲重试；重新读取状态后由调用方决定。非法参数INVALID_ARGUMENT，未知模型/会话NOT_FOUND。切换/回退清空延迟统计，ResetSession只归零当前状态而不换模型/不改绑定版本/不删除回退快照。回退不能撤回外部已消费的输出、重置外部仿真时钟或代替业务审批，外部团队须协调重放/暂停。注册/会话/快照均仅进程内，重启不保留。

外部对接顺序：重新生成proto客户端 → ListModels核对目标摘要 → GetSession取得当前revision/摘要 → 暂停该会话Step请求 → 显式SwitchSession → 校验返回身份后继续输入。请求超时不代表未切换，先GetSession确认结果再决定下一动作。回退前同样暂停输入并读取当前身份，明确接收restore_snapshot的时间回退含义；无快照或重复/过期回退返回FAILED_PRECONDITION。服务仍明文且未实现调用认证，不能将这一机制直接开放到不可信网络；网络隔离、授权和生产部署由外部接入团队规划，不是本批验收。

单次执行身份（ONLINE-02f）：gRPC StepResponse新增model_id=3/model_sha256=4/binding_revision=5，来自本次执行所在的会话锁内快照，不是事后查询。StepRequest可成对提供optional expected_revision=3/expected_model_sha256=4：只提供一个或版本0返回INVALID_ARGUMENT；与实际绑定不符返回FAILED_PRECONDITION且不执行、不更新状态/统计；同时省略则按执行时绑定运行，但响应仍带真实身份。建议可切换会话的客户端每次携带这两个前置条件并核对响应，保留proto字段存在性，不把未填和显式0混同。SDK使用`step_with_identity(..., expected_revision=..., expected_model_sha256=...)`获得StepResult（outputs/latency_us及三个身份字段）；普通`step`仍返回输出和耗时并共用同一执行实现。binding_revision仅标识绑定变化，不是仿真步序、输入顺序或幂等键；超时的Step可能已推进状态，禁止盲重试，不保证恰好一次。并发版本保护不能代替外部仿真暂停、顺序控制或回退协调。

推理张量合同（ONLINE-02c）：SDK/gRPC当前是二维向量接口：单一float32数据输入/输出`(batch, features)`，特征维必须静态正整数；单步batch=1。可选隐藏状态输入以`h_`/`c_`开头，每个必须有同形状float32的`输入名_new`输出，按名字绑定，不依赖输出排列。所有输入/输出必须有限；全部输出通过校验后才回填状态和统计，拒绝不完整状态输出或额外数据输出。静态batch按声明执行，动态batch沿用已有支持。标量、多数据输入/输出、CNN原生多维网格不是这一向量协议已支持的内容，不能直接平铺后假定语义一致；其算法HTTP评估/训练能力不受本批影响。状态形状匹配也不证明跨模型状态可迁移。

推理身份变更（ONLINE-02e）：`InferenceEngine.register_model`的model_id对应不可变ONNX字节版本，同ID同字节幂等、不同字节拒绝覆盖；新版本使用新ID。读取至多128MiB自包含ONNX快照并按该快照加载，SDK ModelInfo/SessionInfo提供model_sha256，返回元数据为独立副本。gRPC的ListModels和各SessionInfo响应也提供该字段（ModelInfo编号5、SessionInfo编号6），值是已加载模型字节的64位小写SHA256。SessionInfo新增binding_revision=7、rollback_model_id=8、rollback_model_sha256=9，既有编号不变。外部团队从`dsnnml/inference/protos/inference.proto`重新生成客户端；未提供摘要的旧服务不能当作已验证身份。摘要自身不是业务批准、来源认证或生产发布证明。原有会话不会通过同名重注册静默换模型；显式切换/回退已接SDK/gRPC，持久化注册仍待。

ONLINE-01ab当前验收范围：预置Conv2d及自定义Conv1d/3d父漂移HTTP已通过真实各1轮CPU父训练、第二通道末端网格点绑定、服务重启报告一致、越界/额外来源/旧数据损坏拒绝、父模型不变且零新增Run。带漂移候选生命周期见01aa。CNN受控漂移首版阶段收敛；下方历史“ND父HTTP仍待”已由本批关闭，不代表所有结构、联合漂移或真实业务完成。下一步推理版本/会话绑定与显式切换回退。

ONLINE-01aa验收补充：带漂移的预置CNN候选已验超阈值（合成距离1）最终保存故障→服务重启retry复用epoch1、零新epoch/模型一致，以及协作取消隐藏model/card并拒绝retry。每场景父/候选各最多1轮CPU，父及源检查点保持；不是硬退出、业务效果或ND父HTTP保证。下文ONLINE-01z“恢复/取消、超阈值仍待”为历史范围，现剩ND父HTTP专项和算法侧发布切换/回退等。

候选审查现接受可选`input_drift`（ONLINE-01y），结构同父漂移接口请求。其inputs必须与cnn_inputs完全一致，当前窗口的样本/时间声明及实际时间数组须与observation一致；服务重算后把证据纳入review摘要。漂移样本不足返回`insufficient_drift_evidence`，不能从审查绑定入口提交。超限/未超限均不自动授权训练，原标签/历史/数值/预检门禁保持。提交时重审、摘要确认和创建前漂移来源复验；旧review摘要须重新生成，receipt仅审计。ONLINE-01z已验真实父/候选各1轮CPU、样本不足及审查后参考/当前文件变化拒绝、合法提交/receipt/幂等/父模型不变；仅未超阈值场景。带漂移恢复/取消、超阈值与ND父HTTP仍待。

CNN父绑定漂移（ONLINE-01x）：`POST /online-drift/parents/{job_id}/evaluate`请求`drift`（独立漂移请求对象）、`inputs`（online-cnn-input-window-v1网格ArtifactRef）、`feature_mapping`（逐特征feature_name/channel/spatial_index）。父参数/参考数据只能由保存的独立CNN父订单选择；原训练引用须有SHA256、grid-supervised-v1、dataset_version、input_variables/output_variables及sample_provenance，参考ID仅取train。缺必要固定来源时拒绝，不补造来源。响应report.parent_binding证明评估时服务父来源一致，内层binding_report保留网格证据及drift_report；真实预置Conv2d父1轮CPU、重启复验、父模型不变/零新增Run已验。其它架构父HTTP未验；已关联可选候选审查与受理，见上段验收范围。

CNN映射按features同序显式选择通道及零起始空间位置：1D为[L]、2D为[H,W]、3D为[D,H,W]，拒绝重复位置，不隐式池化；比较的是实际float32输入值，不认证物理单位/真实来源。内部值报告仍parent_ownership_verified=false，只有父HTTP外层包含服务绑定，不可拿内层报告或摘要当执行许可。404父不存在、409父状态/制品异常或变化、422来源/映射无效、503共享槽忙、504子进程超时；不训练、推理或发布。

漂移只读API（ONLINE-01u）：`GET /online-drift/contracts`查询与读取器共享的文件/策略规范；`POST /online-drift/evaluate`请求四项reference/current/thresholds/minimum_samples。阈值按特征列序，每项[0,1]，严格大于才超限；最小样本数为整数1..10000，两项必填无通用推荐值。响应report.status为threshold_exceeded、within_thresholds或insufficient_samples（metrics=null）；metrics.per_feature给出各列距离。CPU隔离与POD/观测共享每应用进程单槽，子进程30秒，请求/报告各2MiB，422校验失败、503忙、504超时。零Run、不推理/训练/发布，来源访问授权由外部接入方负责。

漂移窗口：reference/current各为固定版本SHA256的本地未压缩NPZ，含inputs[N,K]、times_seconds[N]；metadata合同online-input-drift-window-v1含window_id/sample_ids/sample_namespace/features[{name,unit}]/coordinate_frame/time_origin/time_unit。两窗同物理列、命名空间及显式UTC原点，当前时间完全晚于参考、样本ID声明不重叠，可不同N。每文件16MiB、每窗最多10000行/512列、两窗数值和阈值合计100万元素。只核验字节/声明一致，不证明模型绑定、采样真实性、精度、联合分布或显著性。运行`.venv38/Scripts/python.exe -m scripts.run_online_drift_example --output-dir NEW_DIRECTORY`生成双样本合成NPZ、三组请求/报告、contracts.json与verification.json；输出目录必须不存在。使用真实TestClient及CPU隔离计算，无监听端口，无模型或训练。示例阈值仅检验分支，不是业务校准结果。

EWC受控CPU首版验收范围现包括预置Conv2d全量/head-only，以及自定义Conv1d/2d/3d首卷积块选定更新、BN freeze/update_selected的首batch故障重启对照。后者父/候选/对照各1轮，未选权重与冻结缓冲区保持。不是全部结构枚举、硬中断或跨平台保证；前端四字段和联调示例见[参数规范](../../design/前端参数配置规范.md)。

`POST /jobs/{id}/candidates`及其`/validate`现接受可选`cnn_ewc`：仅CPU、同结构独立CNN，须同时提供配对`assessment`，与`cnn_transfer`互斥。对象必须含`old_training_data`（父原训练ArtifactRef）、`lambda_ewc`（有限正数）、`sample_count`（1..1024）和`batch_size`（1..32）。旧文件摘要必须匹配父原生快照，按存储顺序只取前N条train，输入和目标合计≤100万元素；不从validation/test估重要性，不保证改善遗忘。

EWC训练损失为新数据标准化MSE加惩罚，选优仍只看新validation MSE，test只作最终评估。旧数据使用冻结父归一化，重要性为批次MSE梯度平方等权均值，随分批规则变化；不是逐样本Fisher。检查点同时保存EWC状态与来源证据，重试须旧文件仍可用：固定父快照重读后复算重要性，与保存状态逐项一致才恢复，不从候选当前权重估计、不静默关闭EWC。证据记录PyTorch版本、线程数、MKLDNN及确定性设置，类型敏感核对；相同设置也不等同于跨平台逐位保证。已验预置Conv2d完整epoch/首batch、head-only及协作取消，自定义ND范围见本节首段；硬中断及跨平台仍待专项。

审查绑定候选创建前会复验父链及7类数据/模型来源；变化409且不新建Run。创建后的失败续训和取消沿用`/jobs/{id}/retry`、`/jobs/{id}/cancel`，保留原订单审计记录；取消不允许失败retry。已验最终提交故障后的服务重启恢复及协作取消，非硬中断/完整发布验收。

在线CNN审查现核对最多8代、源文件累计≤256MiB的不可变父链。`parent_history.complete_declared_history`表示已核对保存清单和固定权重引用，不是真实来源认证；缺祖先/循环/摘要变化拒绝，导入初始化或缺清单仍为历史不足。完整受限父链可让成功候选继续作为显式提交的父模型；受理前重检全部祖先。

`POST /online-observations/parents/{job_id}/candidates`用于显式提交审查绑定的CPU CNN候选：提供review完整请求、expected_review_sha256及严格布尔true的acknowledge_unverified_provenance。review中的候选幂等键须在审查前固定；提交重新审查且匹配摘要，复用原候选生产单/Run和训练器。不会自动发布；审查不足或变化409、无键/未确认422。与只读candidate-review区分，此接口确实创建候选任务。

`POST /online-observations/parents/{job_id}/candidate-review`汇总CPU独立CNN的父观测评估、拟提交候选文件预检及直接父样本声明核对；请求为observation、candidate、observation_namespace。仅读不可变订单，不提交候选或登记报告。缺标签/缺父历史不能判通过，review_required也不是执行许可；详见[手册](../../design/评审回流开发与验收手册.md)。

`POST /online-observations/parents/{job_id}/evaluate`使用同一观测请求，额外由服务查询成功父Run并核对当前配方/原生快照/模型摘要，评估后再次复核；返回`parent_binding`及新的整体评估摘要。只是只读来源绑定，不创建Run，不证明预测执行/物理轴/候选准入。未知父404，变化/模型不匹配409，不支持父类型422；已有候选门禁继续独立执行。

`POST /online-observations/evaluate`已接外供观测只读评估，输入model、observations、可选labels、runtime_hours及可选policy，返回`{report: ...}`。共享POD单应用进程CPU槽/子进程30秒，请求与报告各2MiB；不创建Job/登记/训练/模型推理。422/503/504分别表示校验失败/忙碌/子进程超时。物理声明、标签不足和不授权更新的含义见[接入手册](../../design/评审回流开发与验收手册.md)。

POD源算子投影支持`POST /pod-projections`构建登记、查询/下载及轨迹评估；另有独立PODProjection CPU订单、bundle、逐坐标验收及失败重试/阶段复用。采样动力学辨识支持`POST /pod-identifications`及登记查询/下载，另已接独立PODIdentification CPU订单、默认节点进程、多轨迹验收和bundle。两类独立构建API共享单槽30秒、不创建Run且创建非幂等；生产订单使用既有Job接口。辨识重试从固定来源重建，完整生命周期待专项。详见[数据合同与接入边界](../../design/评审回流开发与验收手册.md)。

受控ONNX导入：`POST /onnx-initializations`显式CPU两行一步探针并登记，`GET /onnx-initializations/{id}`查询；`POST /production-orders`使用`initialization_policy=import_onnx`和结构化`initialization_source`提交批准CNN/CPU训练，失败沿用retry。注册不创建Job、不等于训练许可；字段、范围和外部团队步骤见[ONNX接入说明](../../design/ONNX批准架构训练适配规划.md)。

自定义SAC已接通CPU fresh配置重训及完整回合续训：retrain创建新单、不继承来源进度，新单自身retry仍可恢复；图级恢复粒度为`completed_episode`，失败Run使用原checkpoint-validation/retry接口；缺失或损坏拒绝，不从policy.pt恢复、不搜索祖先或全局，不改变预置SAC路径。参见[SAC接入指南](../../design/SAC自定义组件接入指南.md)。

独立无 PINN 的 LSTM 已接通候选预检、父权重微调、固定窗口配对评估与候选自身 epoch 重试。
继续使用现有 candidates 接口，新建 AdamW、冻结父归一化、不自动发布；
数据、参数和计数解释见 [LSTM 候选接入说明](../../design/LSTM候选模型接入说明.md)。
独立 Transformer 也已接通候选：新 Adam、冻结父归一化和校准分位数，正常校准窗口重新确定阈值；见[候选规则](../../design/Transformer候选模型开发分解.md)。
同网格 POD/LSTM/Decoder 候选已接通，使用 same-grid-temporal-v1 NPZ、新 Adam、冻结父 POD/尺度/时序合同，
见[接入说明](../../design/同网格时序场候选接入说明.md)。独立 LSTM+PINN、attention 及未明确列出的其它组合候选仍未开放。

固定 POD→GNN→PODDecoder（可附单个冻结规则场 PINN）已接 candidates/validate、candidates、配对全场评估及自身 epoch 重试；
冻结父 POD/拓扑/变量/切分，新 Adam 与调度器，候选按批训练和评估。普通 GNN 不接受候选专用 batch_size/seed。
通过 stages 查看 native_snapshot（含恢复后的路径），具体范围与前后端分工见[GNN 开发分解](../../design/GNN候选模型开发分解.md)。
普通显式 GNN 场代理的有效 PINN 约束使用固定权重、单变量、至多 2048 节点；未知/重复物理项和未实现的权重策略明确拒绝。
原生快照和模型卡保存 physics_contract，描述实际面积净偏差/图拉普拉斯正则，而非完整动量 PDE 证明。
四节点 PINN 候选要求父快照保存有效规则证明，前端须先检查具体图能力及候选联检，不能仅凭组件名称或单个字段开放微调。

`POST /jobs/{job_id}/retrain` 已接通复制配置、新单 fresh 和 configuration_source；
不要求来源模型文件，也不继承来源权重，见[重训接口说明](../../design/重新训练接口接入说明.md)。

`POST /production-orders` 新增 initialization_policy；支持路径显式 fresh 按新单隔离旧恢复状态，
同单 retry 仍可恢复。默认策略保持不变，见[从头初始化说明](../../design/从头初始化策略接入说明.md)。

新增 `GET /jobs/{job_id}/checkpoint-validation`：对失败任务的直接节点恢复文件进行只读检查，
与实际恢复共享身份/大小/摘要校验，不加载张量或修改索引，不保证续训。
预算、状态及 HPO/来源链范围排除见[接入说明](../../design/失败任务检查点预检接入说明.md)。

> 当前源码已移除旧 YAML/旧组合提交和 `overrides`。旧试验数据不提供迁移，详见[清理说明](../../design/旧兼容清理说明.md)。冻结的 0.1.16 安装包不包含本次改动。

0.1.16：HPO 通过已有 retry 接口恢复失败任务的完整候选及已验证的候选内部进度，继承累计预算。
不新增请求字段或业务数据库要求；模型卡增加 `resumed_candidate`，事件增加 `hpo_trial_resumed`。
取消任务仍不可 retry；硬中断或不可信来源拒绝恢复。后端不要直接读取任务目录，字段说明见
[HPO 搜索恢复开发记录](../../design/HPO搜索恢复开发记录.md)。

0.1.13：CNN/JointTemporalField/SAC 的 FMU 成功节点支持在既有 retry 来源链中复用。
无需新增请求字段，实际命中见 `/jobs/{id}/stages` 的 `cache_origin`、`cache_hit_count`；
不匹配则重算，不开放独立订单全局 FMU 缓存。见 [复用说明](../../design/FMU重试阶段复用说明.md)。

0.1.12：`POST /jobs/{id}/candidates` 新增可选 `assessment`，包含版本与 SHA-256 固定的
`retention_data`、`adaptation_data`。完成选优后比较父子 ONNX，结果位于任务摘要和模型卡的
`candidate_assessment`；只提供待审核证据，不自动发布。详见
[CNN 候选模型对比评估接入指南](../../design/CNN候选模型对比评估接入指南.md)。

当前工作区新增：固定 `JointTemporalField` 联合训练、`SACAgent` 模拟训练，复用生产单接口；
`POST /jobs/{id}/candidates` 创建已声明路径的独立 CNN/LSTM/Transformer 增量候选，`GET /jobs/{id}/fmu` 下载显式请求的真实 FMU。
这些是受限首版，不自动发布模型；实现范围、运行依赖和前后端分工见
[四条主线接入说明](../../design/算法演进四条主线接入说明.md)。历史基线中“尚无 FMU/SAC 接线”不适用于上述新路径。

0.1.10：CNN 的 `parameters.hpo` 开启受控有限候选搜索，仍用生产单/任务/模型卡接口，
不新增 HTTP 路径或业务数据库。候选只按验证损失排序；首版失败重试会重新搜索。
嵌套字段见组件目录，操作与边界见 [HPO 指南](../../design/CNN自动调参接入指南.md)。

0.1.9：CNN 节点可显式设置 `parameters.checkpoint_interval_batches`，正整数表示保存间隔，
省略/0 保持完整 epoch。沿用 `/jobs/{id}/retry`；摘要/模型卡在启用时返回
`resume_granularity=completed_batch` 和 `resumed_from_batch`，第一轮恢复可能
`resumed_from_epoch=0`，应结合 `resume_status` 判断。后端不接触内部检查点。
完整语义见 [CNN 接入指南](../../design/CNN规则网格回归接入指南.md)。

> 外部平台后端的完整实施步骤、数据归属、SSE、幂等和验收清单见
> [外部后端对接实施指南](../../design/外部后端对接实施指南.md)。本文是算法 HTTP
> 控制面的接口语义说明，运行环境 `/openapi.json` 是字段契约权威。
> 当前已验证版本、容器与部署门禁见
> [项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。

本文面向调用 DSNNML 的平台后端开发。DSNNML 是独立算法服务，负责模型图校验、生产运行、
内部任务持久化、事件、评估、恢复、模型导出和推理；外部平台后端负责自己的业务持久化、
权限、资产、发布与部署编排，只通过公开 API 和契约与本服务交互。

## 1. 接口优先级

新产品流程使用 V4 接口：

1. `GET /capabilities/components`、`GET /capabilities/devices`、`GET /capabilities/dataset-contracts`
2. `POST /model-graphs/validate`、`POST /datasets/validate`后，对同一完整订单调用 `POST /production-orders/validate`；仅当 `valid=true` 且 `submission_ready=true` 才进入提交
3. `POST /production-orders`
4. `GET /production-orders`、`GET /production-orders/{order_id}`
5. `GET /jobs/{job_id}`、`/events`、`/logs`、`/card`、`/model`、`/bundle`
6. `GET /jobs/{job_id}/stages`
7. `POST /jobs/{job_id}/cancel`（排队运行原子取消；运行中任务协作取消）
8. `POST /jobs/{job_id}/retry`（仅失败运行的原样重试）

普通新建训练提交入口为 `POST /production-orders`；重训、候选及受控TPE使用各自明确公开的专用入口，不要求外部伪造内部订单字段。`POST /jobs` 已移除。

## 2. 启动

使用已核对、锁定依赖齐全的Python3.8.20环境；Windows为`.venv38`，Linux使用独立已批准3.8解释器，不能复用Windows环境。本说明不授权安装或升级依赖。以下是本地开发服务，会写入指定的新任务目录，不是生产部署或旧Run恢复命令：

```powershell
.\.venv38\Scripts\python.exe -B scripts/serve.py --host 127.0.0.1 --port 8080 --jobs-dir D:/dsnnml-local-jobs-new --execution-mode process --cancel-grace-seconds 30 --run-timeout-seconds 21600
```

原共享网络集成模板与离线单容器模板不能混用：当前两包的`compose.offline.yaml`默认映射`127.0.0.1:${DSNNML_PORT:-8080}:8080`，宿主后端可用回环端口；容器后端须按运维审核的网络配置接入，不把宿主127.0.0.1当容器地址。端口、出站控制及启动步骤见[交付说明](../../deployment/docker/交付说明.md)。前端通过业务后端调用，不直接暴露算法服务。

`jobs_dir` 必须使用持久盘。算法订单与运行状态以内部 `control_plane.sqlite3` 为主存储，
`status.json/order.json` 为兼容和恢复副本；已有数据库记录不会被陈旧的 `status.json` 覆盖。
订单与首个 pending Run 在同一 SQLite 事务中保存，之后才派发；受理中断不会丢失任务身份，
重启后标记 failed，由现有 retry 接口显式创建新 Run。外部后端不得直接读写这些内部文件，应在自己的
数据库中保存业务对象以及 `order_id/job_id` 映射；需要留存的大文件由外部平台通过下载接口
获取后写入其对象存储。

默认 `execution_mode=thread`，用于兼容现有部署和测试 Runner。生产环境可显式选择
`process`：每个 Run 使用 Windows/POSIX `spawn` 子进程；取消后先共享信号协作退出，超过
`cancel_grace_seconds` 则终止 Runner 进程树；`run_timeout_seconds` 到期则标记 failed 并隔离
半成品。Windows 子进程在执行 Runner 前加入 kill-on-close Job Object，POSIX 子进程建立独立
进程组；容器建立失败时先尝试系统树终止，再回退到直接子进程终止。Runner 必须能由 spawn 序列化，
返回摘要必须为有限值 JSON 对象；含通信头的 UTF-8 响应上限 16 MiB，超限明确失败，不截断。
外层 Run 和节点进程都使用各自私有的临时响应文件，读取时校验身份/大小/退出码，退出后清理；
避免先等待子进程退出、再读取 Queue 导致大报告堵塞。大数组应交付为制品引用，不塞进摘要。
真实孙进程心跳已有自动回归，但 GPU 上下文初始化成本和驱动级资源释放仍必须在目标
部署环境验收。

epoch 断点自动清理默认关闭。生产环境可显式设置
`checkpoint_retention_days`；服务只在启动时清理“超过每个精确训练身份的保留数”且
“断点文件修改时间超过保留天数”的候选。`checkpoint_retention_per_identity`
默认为 3；启动时仍处于 pending/running/canceling 的 Run 不清理。这是算法服务内部
存储策略，外部后端不应读取或修改索引数据库。

## 3. 外部平台后端接入主流程

```text
GET  /capabilities/components
  → 前端只展示 production 组件，library 组件可显示为“尚未接通”
GET  /capabilities/devices
  → 后端只允许用户选择当前实例实际可用且与生产形状兼容的设备
GET  /capabilities/acceptance-metrics
  → 后端按目录生成 v2 验收表单并校验方向、单位策略和作用域
GET  /capabilities/dataset-contracts
  → 后端按 contract_id 选择文件格式、成员、端口和最小规模
POST /datasets/validate
  → 外部后端物化本地单文件后，执行摘要、内容和训练适配预检
POST /model-graphs/validate
  → valid=false：图结构错误
  → valid=true + production_ready=false：结构可保存，但当前不能提交生产
POST /production-orders/validate
  → 对同一完整订单核对 valid=true 且 submission_ready=true；否则只展示原因，不提交
POST /production-orders
  → 202 {order_id, job_id, status}
GET  /jobs/{job_id}/logs
  → SSE 展示阶段和训练曲线
GET  /jobs/{job_id}
  → 终态 succeeded / failed / canceled
POST /jobs/{job_id}/cancel
  → pending 原子取消；running 先 canceling，再协作或由隔离进程宽限期终止
POST /jobs/{job_id}/retry
  → 失败任务创建新的 Run；原任务和产物不覆盖
GET  /jobs/{job_id}/card
  → 端到端评估、stage_results、接口和交付能力
GET  /jobs/{job_id}/model
  → 下载当前主交付 ONNX
GET  /jobs/{job_id}/bundle
  → 下载 POD/DMD 降维或 Krylov/BT ROM ZIP；不得当作 ONNX/FMU
```

生产单提交前，平台后端还应完成：

- 数据对象存在性、版本和权限校验；
- `data_bindings` 是否满足图的命名输入端口；
- `acceptance_criteria` 项目/场景模板、单位和阈值审批；算法服务负责 v2 指标、方向、作用域、单位和有限阈值校验；
- 生产单、配方快照、数据版本、创建人和来源配方持久化。

## 4. 端点契约

| Method | Path | 用途 | 常见错误 |
|---|---|---|---|
| GET | `/health` | 存活与活动任务数 | — |
| GET | `/capabilities/components` | 组件目录及 `production/library/planned` 状态 | — |
| GET | `/capabilities/dataset-contracts` | 九类数据集格式、成员、端口和形状规则 | — |
| GET | `/capabilities/devices` | 当前实例的 Torch/CUDA 状态、设备目录和 GPU 适用范围 | — |
| GET | `/capabilities/acceptance-metrics` | 验收指标、方向、单位策略与作用域目录 | — |
| POST | `/coupling/conservation` | 同步界面质量/比焓守恒校正 | 422 输入错误或数值退化 |
| POST | `/coupling/redistribute` | 同步抽气总流量残差重分配 | 422 输入错误或数值退化 |
| POST | `/coupling/time-align` | 同步多速率时间对齐及可选积分守恒 | 422 输入错误或数值退化 |
| POST | `/model-graphs/validate` | 图结构、执行计划和生产就绪检查 | 返回业务校验结果 |
| POST | `/datasets/validate` | 已物化本地单文件的只读数据质量与训练适配预检 | 200，读取 `valid/findings/artifact_checksum`；422 请求结构错误 |
| POST | `/production-orders` | 提交一单一模型生产 | 400 参数覆写；422 图/生产形状错误 |
| GET | `/production-orders` | 生产单及关联运行列表 | — |
| GET | `/production-orders/{id}` | 读取不可变订单快照 | 404 |
| POST | `/jobs` | 旧配置兼容提交 | 400 |
| GET | `/jobs` | 运行列表 | — |
| GET | `/jobs/{id}` | 运行状态与摘要 | 404 |
| POST | `/jobs/{id}/cancel` | 取消 pending 或请求 running 协作式停止 | 404；409 已终态/非本实例 |
| POST | `/jobs/{id}/retry` | 按失败运行的原执行快照创建新 Run | 400 快照缺失；404；409 状态/幂等冲突 |
| GET | `/jobs/{id}/events` | 全量事件数组 | 404 |
| GET | `/jobs/{id}/logs` | SSE 实时事件 | 404 |
| GET | `/jobs/{id}/card` | succeeded Run 的模型卡 | 404 未生成；409 Run 未成功 |
| GET | `/jobs/{id}/model` | succeeded Run 的主 ONNX 交付物 | 404 未生成；409 Run 未成功 |
| GET | `/jobs/{id}/bundle` | succeeded Run 的离线降维/ROM 包 | 404 非离线包任务/未生成；409 Run 未成功 |

数据预检响应是可持久化审计报告：`schema_version` 表示报告结构版本，`validator_version` 和
`validated_at` 标识执行者与校验完成时间，`artifact_checksum` 是服务计算的文件摘要。
后端必须将它与 DatasetVersion 摘要比对，并保存完整 `findings/observed/summary`；不能只保存
`valid`。ArtifactRef 的 `metadata.contract_id` 如存在，必须与请求 `contract_id` 一致。
有效请求必须提供非空字符串制品 ID 与 URI；请求结构无效返回 422，文件内容/训练适配问题仍
返回 200 报告。`valid=true` 不代表省略的适配检查已执行：缺少窗口或阶次时分别返回
`TRAINING_WINDOW_NOT_PROVIDED` / `TRAINING_ORDER_NOT_PROVIDED`。生产前须携带实际参数并
处理缺参告警；参数范围和示例见 [数据接入规范](../../design/数据集与数据库对接规范.md)。

取消请求在验收过程中也有效：一旦接受取消，就不会被随后的成功结果覆盖。前端保持
`canceling` 展示，直到收到权威终态；只有 succeeded Run 允许下载和登记交付物。

已处理的 HTTP 错误只返回稳定的 `error` 对象，不再返回旧 `detail`：
`code/message/location/suggestion/retryable/details`。前端只能按 `error.code` 分支，
字段、节点和阶段定位必须读取 `error.location`。模型图校验只返回 `error_items` 和
`readiness_error_items`，删除重复文本数组；400/404/405/409/422 响应通过 `ApiErrorResponse`
写入 OpenAPI，框架默认的请求校验错误也使用这一模型。完整错误码与验收规则见
`design/DSNNML_V4错误码与验收标准规范.md`。

耦合接口固定使用 CPU float64，无状态且不创建 Job/生产单；调用方不轮询。HTTP 200 后仍必须
检查 `action`，`recompute` 的输出仅供诊断，不得自动送入下游。参数、单位、规模限制和示例见
[耦合运算 API 对接指南](../../design/耦合运算API对接指南.md)。本轮不包含独立 RBF HTTP 端点或
联合仿真调度器；模型图训练阶段不自动调用这些耦合接口。

核心 HTTP 请求/响应模型的每个公开字段均在 OpenAPI 中提供 `description`，说明用途、状态取值、
可空条件、血缘/审计含义及内部兼容字段的使用限制。后端以运行时 `/openapi.json` 为机器基线，
可在 Swagger 中直接查看；不得另行复制字段表后独立演进，也不得按描述文本代替 Schema 校验。

### 4.1 计算设备目录 v1.0

`GET /capabilities/devices` 是运行实例的动态能力，不是静态硬件配置。调用方应关注：

- `devices[].id`：可提交值；CPU 为 `cpu`，GPU 为规范化的 `cuda:N`；
- `cuda_compiled/cuda_available/cuda_unavailable_reason`：PyTorch 是否带 CUDA、驱动是否可用及不可用原因；
- `gpu_accelerated_execution_shapes`、`gpu_accelerated_components`：执行形状与组件提示，含 JointTemporalField、SACAgent 等；不能据此跳过设备、训练方式和订单预检；
- `onnxruntime_providers`：当前服务进程的 ONNX Runtime 提供器列表，探测失败为空。即使 `cuda_available=true`，也可能只有 Azure/CPU 提供器。外部 SDK 应在自己的进程内验证 [CUDA 推理与实际算子](../inference/README.md)，不要依据训练卡或此列表填报推理验收；
- `devices[].total_memory_bytes`、`devices[].compute_capability`：用于展示和调度提示，不作为永久资源承诺。

每个订单只选一张对当前服务可见的卡。例如目录同时返回可用的 `cuda:0` 和 `cuda:1`，可在完整订单中填写 `"device":"cuda:1"`。先调用 `POST /production-orders/validate` 检查 `valid`、`submission_ready` 和 `resolved_device`。不接受多卡列表，不提供单任务多卡并行或自动选空闲卡。默认离线 Compose 只暴露一张卡，宿主编号与服务内编号可能不同，见[选卡说明](../../deployment/docker/QUICKSTART_OFFLINE.md)。

请求也接受 `gpu` 和 `cuda`，但服务会在持久化前归一化为 `cuda:0`。非法选择、当前实例没有
CUDA、显卡索引不存在或生产形状只支持 CPU，均在创建订单/任务前返回 HTTP 422，不会先排队再
异步失败。独立 POD/DMD/Krylov/BT 属于 CPU/NumPy/SciPy 路径；LSTM/PINN、FieldSurrogate 和
显式 GNN 场代理可使用 CUDA。外部平台多实例部署时必须按其实际路由实例刷新本目录。

### 4.2 组件能力目录 v2.0

当前工作区增量（不在已封存的 20261213.2 中）：

- 独立 CNN 的未识别参数（如 `early_stopping_patience`）、非法轮数/学习率等现在会在图编译阶段报错，预检返回 `valid=false`，直接提交返回 422。使用 `error_items` 提示用户修改，勿静默丢弃参数。搜索按展开后的候选检查。
- 本地 [ResNet-18](../../sample_data/minimal_image_classifier/README.md) 支持 Linux CPU / 单卡 CUDA 新建和独立 fresh 重训，无失败恢复。冻结 [CNN→LSTM](../../examples/cnn_temporal_preflight/README.md) 支持 CPU / 单卡 CUDA 训练 LSTM，特征与交付前 ONNX 回读留在 CPU。显卡训练时 LSTM 的 `checkpoint_interval_batches` 必须省略或设为 0。
- 通用训练模式的 `editable_fields` 包含 `publication_required`；重训省略时继承。服务端没有匹配路径则拒绝 `true`，不因上述本地 CUDA 扩展而开放新 MinIO 路径。

训练操作另读 `GET /capabilities/training-modes`，图校验通过后返回图级
`training_capabilities`。该声明不等于具体父模型微调资格，不改变本节组件目录。
四入口、初始化限制与前后端处理见[训练模式能力接口说明](../../design/训练模式能力接口说明.md)。
`POST /jobs/{job_id}/retry/validate` 与正式 retry 共用请求和受理准备，检查原任务/订单/幂等/设备/图；
不创建任务、不消费幂等键、不检查恢复制品，不能把 eligible=true 当作可断点续训。
训练能力的 `recovery` 按已校验图的节点说明 epoch/batch/HPO 候选恢复粒度；
始终未评估具体检查点，不能替代 retry 门禁或实际运行结果，也不承诺所有节点可阶段复用。
`GET /capabilities/training-parameters` 将入口声明、同源请求 JSON Schema 与组件参数目录聚合，
便于前端建表单；各份 `$defs` 独立解析，默认值不是数据推荐值，不代替具体图与运行预检。
候选完整请求可提交到 `POST /jobs/{job_id}/candidates/validate` 做限时子进程文件/配置预检，
包括父权重/归一化、新增训练数据和设备选择/可用性/执行路径，返回 resolved_device。
不创建任务、不训练、不预留资源；通过不等于显存足够、训练成功、精度达标或获得发布资格。
提供 assessment 时同时检查两份评估文件，返回 assessment_status/assessment_files；不执行 ONNX 或计算评估指标。
读取 eligible、checked、pending_checks 和中文 issues，详见上述接口说明。
选定父任务后可读取 `GET /jobs/{job_id}/candidate-parent-validation`，检查状态、配方、
服务内制品边界和本次摘要；eligible=true 只表示满足提交前提，未验证权重和新数据。
不要将其用于轮询或作为提交授权，候选提交及训练仍重新校验。

`GET /capabilities/components` 返回组件“类型能力”，不是某张配方中已经实例化的节点。主要字段：

v2.0 删除旧 `parameters` 类型映射，参数定义只读取 `parameter_schema`。
`parameter_schema.properties.<参数名>.description_zh` 提供中文解释；
已声明的嵌套参数和数组元素（如 HPO 搜索空间）也带此字段。保留既有 `description`、
类型、默认值及校验约束。`description_zh` 是展示注释，
不是新增训练参数；提交生产单时不要把 schema 或说明文本混入参数值。

例如 POD 的 `parameter_schema.properties.energy_threshold`：

```json
{
  "type": "number",
  "default": 0.99,
  "description_zh": "累计能量保留比例；例如 0.99 表示目标保留 99% 的能量。自动选阶时比例越高通常保留更多模态；显式 n_modes 的行为以所用模型合同为准。"
}
```

后端原样透传嵌套 JSON，不二次字符串化、不丢弃未知注释字段；如果缓存了 v1.x 能力目录，
应刷新缓存。前端显示优先级为 `description_zh` → `description` → 参数名，使用普通文本呈现；
校验仍依赖 schema 和服务端规则，不从中文说明解析约束。未声明子属性的对象当前只有整体说明。

| 字段 | 用途 |
|---|---|
| `parameter_schema` | 可驱动表单和校验的标准 JSON Schema |
| `default_parameters` | 组件级默认值 |
| `node_contracts_complete` | 端口契约是否完整；false 时不得自动创建/连线 |
| `node_contracts[]` | 一种受支持用法的端口、参数范围、执行形状和示例配方 |
| `export_formats/planned_formats` | 当前/规划交付格式，不是节点输出端口 |

一个组件可以有多个 `node_contracts`。`PODReducer` 当前有：

- `standalone_reduction`：用于 `reduction-pod-v1`，`snapshots(parquet) → bundle(zip)`；
- `staged_field_encoder`：用于 `field-surrogate-staged-v1`，`snapshots(npz) → coefficients(application/x-pytorch)`。

因此平台创建节点时应先确定配方/使用契约，再复制该契约的端口；不能在组件顶层寻找唯一一组
`input_ports/output_ports`。`library` 组件在端口未生产化时返回
`node_contracts_complete=false` 和空数组，前端只能展示，不能据此构图。响应中的
`parameters`、`parameter_schema`、`default_parameters`、`node_contracts`、格式列表均是原生 JSON
对象/数组；外部平台不得转成字符串后透传。

### 4.3 验收指标目录 v1.0

`GET /capabilities/acceptance-metrics` 是新验收表单和后端预校验的权威目录。每个指标返回固定
`operator`、`unit_policy`、`fixed_unit` 和 `supported_scopes`：

- `fixed`：单位由目录固定，例如 R²/相对误差为 `1`，延迟为 `us`；
- `output_variable`：只允许 `output.<variable>`，单位必须匹配数据 ArtifactRef 的
  `metadata.variable_units[variable]`；
- `output_variable_squared`：规则相同，但验收单位为变量单位的平方，例如 `K^2`；
- v2 至少包含一个 `required=true` 的 `end_to_end` 规则；可选规则失败只形成告警。

目录仅声明支持 `v2` 规则数组。旧对象已删除；客户端不得自行推断指标方向、单位或
作用域，也不得把目录数组二次序列化为字符串。

Transformer 异常检测的 `roc_auc/f1/precision/recall` 固定为 `gte`，
`false_positive_rate` 固定为 `lte`；五者只支持 `end_to_end`，单位均为 `1`。最终指标来自独立
测试窗口上的 CPU ONNX Runtime 预测，不能用校准分位数代替测试误报率。

当前已有排队原子取消、运行中协作式取消、可选隔离进程强制终止/硬超时、任务级故障重试，
以及 LSTM/GNN/FieldSurrogate/Transformer 的 epoch 边界断点续训。暂停、batch 内恢复和更多组件恢复属于
算法服务演进；调参业务流程、资产发布和部署属于外部平台。前端不得用删除任务代替取消，
也不得把 `canceling` 显示成已经停止。

```http
POST /jobs/{pending_or_running_job_id}/cancel
Content-Type: application/json

{"reason": "operator withdrew queued run"}
```

取消约束如下：

- `pending` 且 `Future.cancel()` 成功时直接写入 `canceled`；
- worker 已领取或状态为 `running` 时写入 `canceling`，令牌由阶段、epoch 和 batch 边界检查；
- Runner 真正退出后才写入 `canceled/finished_at/cancel_reason/cancel_safe_point`；
- 写入 canceled 前，将顶层和组合轨模型卡、ONNX、bundle/FMU 移到
  `_incomplete/final-artifacts/`，并生成 `artifact-quarantine.json`；checkpoints、事件和阶段
  清单保留原位；
- 若隔离清单因磁盘或权限故障无法写入，Run 仍结束为 `canceled`（重启孤儿任务为 `failed`），
  `artifact_quarantine.complete=false` 且 `manifest_error` 保存故障；前端必须告警，不能把它
  展示为完整隔离；
- `/card`、`/model` 和 `/bundle` 仅对 succeeded Run 开放；其他状态返回
  `JOB_ARTIFACTS_UNAVAILABLE`，即使标准路径因移动失败仍有残留也不会配信；
- 取消完成追加 `run_canceled`，SSE 随后发送 `stream_end(status=canceled)`；
- 重复请求 `canceling` 为幂等读取；终态或非本实例任务返回 `JOB_NOT_CANCELABLE`；
- 线程模式下，POD/SVD、一次 ONNX 导出等不可拆分调用只能在返回后检查令牌；进程模式超过
  `cancel_grace_seconds` 后终止 Runner 进程树；
- 服务重启前遗留的 `pending/running/canceling` 按孤儿任务记为 `failed`，不能伪造取消完成；
- `run_timeout_seconds` 仅允许用于进程模式；超时 Run 进入 failed，半成品迁入隔离区；
- 服务关闭会取消当前进程拥有的活动 Run，并在宽限期后回收隔离子进程；
- `GET /jobs/{id}` 的 `process_termination` 返回 `requested_scope/attempted_backend/backend/`
  `tree_termination_succeeded/process_terminated/exitcode/error`，前端必须在整树回收失败时告警；
- Windows Job Object 与 POSIX 进程组的真实孙进程回收已有自动测试；GPU 驱动资源仍需平台部署验收。

失败重试：

独立批准CNN的`import_onnx`订单须通过服务端停止资格校验。先调用
`POST /jobs/{id}/retry/validate`，再提交下方重试；预检不合格返回HTTP200、
`eligible=false`及`issues[].code=ONNX_RECOVERY_NOT_READY`，实际重试返回HTTP409同码、零新Run。
即使状态是failed，凭据缺失/损坏/未知、旧进程仍活或启动意图未闭合也拒绝；不补造历史凭据，
不接受外部停止声明。通过时checked包含`onnx_source_authority/onnx_stopped_lineage/onnx_launch_records`，
检查点与执行前复查仍是后续检查。[完整示例和责任边界](../../design/ONNX批准架构训练适配规划.md#后端如何续接前端如何显示)。

```http
POST /jobs/{failed_job_id}/retry
Content-Type: application/json

{"idempotency_key": "ui-retry-001", "reason": "worker transient error"}
```

返回 `202`，字段为
`job_id/status/source_job_id/root_job_id/attempt/idempotent_replay`。约束如下：

- 仅 `failed` 可重试；`pending/running/succeeded` 返回 `JOB_NOT_RETRYABLE`；
- 始终创建新 Run，不覆盖原运行、事件或产物；
- 复制原 Run 的 `device/delivery_options` 和不可变订单快照；
- 同一来源与同一 `idempotency_key` 返回同一 Run；不同请求复用时返回
  `JOB_RETRY_CONFLICT`；
- `reason` 只用于审计，不允许借此改参数；成功后的调参重训使用后续独立接口；
- 当前确定性任务标识和 SQLite 持久化保证单实例、重启后的幂等，多实例互斥仍由平台数据库和
  调度器实现。

## 5. 图校验

请求：

```json
{
  "graph": {
    "schema_version": "1.0",
    "graph_id": "field-v1",
    "name": "畸变场代理",
    "training_mode": "staged",
    "nodes": [
      {"node_id": "pod", "component": "PODReducer", "kind": "reduction"},
      {"node_id": "network", "component": "GNNTopologyModel",
       "kind": "neural_network", "trainable": true},
      {"node_id": "decoder", "component": "PODDecoder", "kind": "reconstruction"}
    ],
    "edges": [
      {"source_node": "pod", "target_node": "network"},
      {"source_node": "network", "target_node": "decoder"}
    ],
    "output_node": "decoder"
  }
}
```

响应语义：

| 字段 | 含义 |
|---|---|
| `valid` | 节点、端口、边、环和输出节点在结构上是否合法 |
| `error_items` | 可定位的结构化错误对象 |
| `execution_plan` | 拓扑阶段和节点顺序 |
| `production_ready` | 当前 Runner 是否已支持该完整形状 |
| `execution_shape` | `blackbox`、`field_surrogate`、`reduction`、`reconstruction`、`anomaly_detection`、`legacy_composite` |
| `readiness_error_items` | 未接生产组件或不支持拓扑的结构化原因 |

保存草稿时允许 `valid=true, production_ready=false`；提交生产时必须两者都为 true。

生产执行使用 `NodeRunnerRegistry`。当前已注册：

- `LSTMBlackbox`
- `FieldSurrogate`
- `PODReducer`
- `DMDReducer`
- `KrylovReducer`
- `BalancedTruncationReducer`
- `GNNTopologyModel`
- `PODDecoder`
- `RBFLifter`
- `TransformerAnomalyDetector`

注册表根据模型图补充 `stage_id/node_id/component`，并将组件异常包装为可定位的节点错误。
GNN 场代理按三个节点顺序执行；固定 POD+LSTM+RBF 场代理由一个 `FieldSurrogate` 复合节点执行；
单节点 POD/DMD 使用 `snapshots`、Krylov/BT 使用 `lti_system`、RBFLifter 使用
`interpolation_data`
外部输入端口执行。训练数学、事件
格式和产物目录保持兼容。尚未注册的组件不会被视为
`production_ready`。独立降维/ROM、固定 `FieldSurrogate`、参数完整的 LSTM/PINN 图和显式
POD→GNN→Decoder 图均不再读取 YAML；显式场代理从同一 NPZ 加载逐行对齐的条件与场快照。
POD/GNN 节点已按输出端口发布带 SHA-256 的 `ArtifactRef`，下游输入由图边解析并进入执行
指纹；阶段缓存和跨 Run 导入会持久化、恢复并重写引用 URI。显式图的 GNN 从 POD 输出重建
reducer、拟合报告和训练系数，Decoder 从自包含 GNN v2 检查点重建 GNN 与 POD，不再依赖
上游阶段的活动模型对象。`NodeExecutionEnvelope` 现已把图/节点/阶段身份、声明端口、节点参数、
输入 `ArtifactRef` 和指纹序列化为公开 v1 契约；注册表的 `execute_envelope()` 不要求持有完整
`GraphExecutionProfile`，阶段清单也会保存信封。所有生产节点现在构造 `NodeExecutionRequest`；
独立 POD/DMD/Krylov/BT、固定 `FieldSurrogate` 与显式场代理的 POD/GNN/Decoder 节点已不再接收本地
`payload`，默认由
`NodeProcessExecutor` 使用同一请求在 Windows `spawn` 子进程执行，并通过 JSON 结果、阶段缓存、
协作取消和真实 HTTP 测试。强制取消或节点硬超时时，Windows Job Object/POSIX 独立进程组会
回收整个节点进程树，失败则降级为直接终止；实际后端、回收结果和错误写入对应阶段清单的
`process_termination`，真实孙进程停止已有自动测试。FieldSurrogate 的覆写、模型相对路径和直接来源 Run 通过受控运行时
元数据传递；工作目录及同级恢复目录均验证边界。显式 POD 节点通过 NPZ ArtifactRef、确定性
切分元数据和自包含检查点在工作进程执行；GNN 节点通过条件 NPZ、POD 制品、训练参数及恢复
来源元数据在工作进程重建；Decoder 从 GNN v2 制品及再次校验的源 NPZ ArtifactRef 完成留出
评估、模型卡、ONNX 与 FMU 自检。参数完整的图原生 LSTM/PINN 也从 JSON 训练快照和 Parquet
ArtifactRef 在工作进程重建；旧 YAML/旧组合路径已移除。

`StagedDagExecutor` 已提供不依赖组件名称的分阶段 DAG 调度内核：按 `ExecutionPlan` 和
`node_id` 确定执行顺序，只向节点传递真实上游结果，并在下游启动前验证每条边要求的
`output_artifacts` 已发布；阶段内依赖、计划节点缺失/重复、无类型端口的边和结果身份不一致
会直接拒绝。显式 POD→GNN→Decoder 生产链已迁入该内核，同任务缓存、篡改回退、跨 Run
导入和真实 HTTP 生产保持通过。同一阶段的独立节点当前确定性串行派发，为后续并行/远程
执行器保留边界。

`NodeExecutionAdapterRegistry` 已补齐调度与节点 Runner 之间的每节点适配层：优先按
`node_id` 解析适配器，再回退到组件适配器；`prepare()` 只生成可 JSON 序列化的受控运行元数据
和 SHA-256 上游依赖，`complete()` 校验节点身份并登记阶段检查点摘要。显式
POD→GNN→Decoder 的运行元数据构造和阶段完成处理已从 `DefaultJobRunner` 迁入独立适配器，
同时保留原缓存指纹输入和恢复语义；注册表具有 Windows `spawn` 序列化测试。该内部迁移不
改变公开 API 或能力目录：任意组件组合、重复同类组件和 `library/planned` 组件仍需对应适配器、
执行器与生产验收后才能开放。

`NodeExecutorPolicy` 已把节点使用进程内执行还是独立工作进程的判断从 `DefaultJobRunner`
分离：进程隔离关闭或存在仅本进程可用的本地 payload 时强制内联，其后才应用服务端受控的
节点覆写和组件默认值；现有十一个生产 Runner 组件默认走 `NodeProcessExecutor`。策略会拒绝未实现的
`remote` 值和没有可启动处理器的进程覆写，用户提交的图元数据不能选择执行器。阶段清单继续
只记录既有 `inline/node_process`，公开请求和响应 Schema 均未改变。远程执行传输、派发器及
生产对象存储访问由 R4.3 的受控 HTTPS 对象网关适配器实现，但尚未接入公开生产任务路径。

`NodeExecutionBackendRegistry` 已继续把“策略选择后如何派发”从 `DefaultJobRunner` 分离，
注册 `InlineNodeExecutionBackend` 和 `NodeProcessExecutionBackend` 两个已实现后端；两者消费
同一 `NodeExecutionRequest`，共享阶段观察器和取消令牌。进程后端仍按组件构造 spawn-safe
Runner 注册表，并在派发前二次拒绝本地 payload。该迁移保持阶段清单、缓存、取消、超时和
进程树回收语义不变；12 行最小显式场数据已通过真实 HTTP 三节点及 ONNX 验证。注册机制不
代表 remote 已实现。`remote_execution_protocol.py` 现已定义传输无关的任务、资源需求、递增状态、
租约、成功结果、稳定错误和幂等取消契约，并校验 attempt 关联、节点身份、输出端口及远程制品
SHA-256；三份公开 Schema 位于 `contracts/remote-node-*.schema.json`。
`remote_artifact_materializer.py` 已实现 Worker 边界的输入流式下载、总量限制、SHA-256 校验、
隔离工作区、受控格式后缀、输出目录越界防护、内容寻址 URI、幂等原子发布接口和安全错误映射。
存储访问仍是传输无关的 `RemoteArtifactStore` 协议，没有内置密钥或具体厂商 SDK。
`remote_loopback.py` 已把 R0 消息、R1 物化器和现有 `NodeRunnerRegistry` 串成本机闭环：本地
`loopback://` 存储以 URI 摘要定位文件，同一 attempt 重复投递直接返回既有终态，不同任务复用
幂等身份会被拒绝；取消、Runner 安全点、租约丢失、硬超时、下载/上传失败和执行错误均产生合法
递增状态。Loopback 是同步测试后端，attempt 记录仅在内存中，租约和超时使用确定性故障注入；
它未加入 `NodeExecutionBackendRegistry`。R3 已在
`design/ADR-R3_远程节点传输与服务认证.md` 冻结首个生产方案：Worker 主动拉取 HTTPS 长轮询，
控制面使用 mTLS，任务/状态仍使用现有 JSON v1，产物继续带外传输；首版限定为单调度器实例，
远程 attempt、状态、取消和 outbox 由算法服务内部 SQLite 持久化，不要求外部业务后端建表。
`remote_execution_repository.py` 已完成 R4.1 单调度器持久化基线，使用独立
`remote_control_plane.sqlite3`，不修改现有生产单 `control_plane.sqlite3`：task 与初始 queued/outbox
同事务入账；claim 使用 `BEGIN IMMEDIATE` 原子领取并按能力、资源和空闲槽位匹配；状态序号、正文、
任务关联、Worker 服务身份和服务端租约窗口均验证；终态释放槽位并关闭待处理取消；queued claim
过期可以安全释放，running/canceling 租约过期只列为待隔离，绝不自动重派。相同 task/status/cancel
重放幂等，不同正文冲突；attempt、事件、取消、Worker 和未确认 outbox 均可跨仓库重建恢复。
`remote_execution_http.py` 和 `remote_execution_client.py` 已完成 R4.2：内部应用独立于公开
`create_app()`，关闭 OpenAPI/docs，限制单条消息 1 MiB，提供请求关联 ID、Worker 登记、1..30 秒
claim 长轮询、状态/续租、attempt 对账和取消确认；身份只接受 ASGI scope 中的
`VerifiedMTLSPeer`，证书相关普通请求头无效，静态授权策略限制 Worker 池、能力、资源和槽位。
客户端强制 `https://`、TLS 1.2+、CA 和客户端证书/私钥，不对有歧义的网络失败自动重试。
claim 响应丢失后同一 Worker 重放会返回原有效分配，不会占用第二个槽位。公开业务 HTTP Schema
保持不变。

`remote_worker.py`、`remote_worker_repository.py`、`remote_artifact_store.py` 和
`remote_worker_cli.py` 已完成 R4.3 单槽生产 Worker：claim 在执行前写入 Worker 自身 SQLite，
所有状态和取消确认先落盘再发送，响应丢失后按同正文重放；重启时先读取服务端 attempt，已进入
running 的旧进程不会被重复执行，而是报告可重试的 `REMOTE_WORKER_RESTARTED`。运行期间按
服务端时间校准续租并登记真实心跳，Runner 默认使用 `spawn` 子进程；Windows 必须加入
kill-on-close Job Object，Linux 使用 parent-death containment，建立失败即拒绝执行。取消超过
宽限期、守护进程停止和整体超时都会回收进程树。HTTPS 对象网关只允许配置的源站，输入流式读取，
输出使用 SHA-256、`If-None-Match: *` 和可证明摘要一致的幂等冲突处理。命令行入口为
`dsnnml-remote-worker`。

`remote_control_server.py` 与 `remote_control_cli.py` 已完成 R4.4 的第一段生产边界。独立命令
`dsnnml-remote-control` 固定使用 uvicorn H11、TLS 1.2+ 和必需客户端证书，从已验证 TLS 会话的
单一 SPIFFE URI SAN 注入身份，不信任代理证书头。启动前校验服务端证书用途、SAN、有效期、
客户端 CA、可选 CRL 和私钥匹配；`--check` 只输出无敏感信息的预检报告，不创建数据库或监听端口。
`configs/remote_worker_grants.example.json` 展示 Worker 池授权、证书 SHA-256 双指纹轮换窗口和独立
监控观察者身份，完整约束见 `contracts/remote-worker-grants.schema.json`。CRL、CA 或授权快照变更
通过预检后受控重启生效，不支持运行时静默热替换。

私有 `/internal/remote/v1/metrics` 只允许显式配置的观察者 mTLS 身份读取，提供 Worker/槽位、各状态
attempt、队列年龄、claim、活跃/过期租约、待确认取消/outbox、账本操作延迟、重放、稳定错误码和
证书/CRL 剩余时间的 Prometheus 指标。账本现要求旧 Worker 租约未过期才接受任何后续状态；部署层
确认隔离后，`fail_isolated_expired_leases()` 才以可重试 `REMOTE_WORKER_LOST` 终结原 attempt，且不
自动重派同一 attempt。

失联恢复由本机命令 `dsnnml-remote-reconcile` 执行。部署系统必须先真正停止进程、驱逐 Pod、隔离
主机或撤销证书，再生成符合 `contracts/remote-worker-isolation.schema.json` 的证据快照。命令默认
dry-run，只列出过期租约、可终结 Worker 和被阻止原因；只有显式增加 `--apply` 才写入账本：

```powershell
dsnnml-remote-reconcile `
  --jobs-dir C:\dsnnml\jobs `
  --isolation-evidence C:\dsnnml\control\worker-isolation.json

dsnnml-remote-reconcile `
  --jobs-dir C:\dsnnml\jobs `
  --isolation-evidence C:\dsnnml\control\worker-isolation.json `
  --apply
```

隔离确认时间必须不早于该 Worker 全部过期 attempt 中最晚的租约时间。缺少、过旧、字段非法或验证器
异常的证据一律阻止终结。该文件是部署系统产生的安全证据，不是业务后端请求，也不能由用户上传。

部署平台也可以通过 `--isolation-adapter` 自动查询隔离状态。配置遵循
`contracts/remote-isolation-adapter-config.schema.json`，命令必须使用绝对可执行路径并且恰好包含一个
`{worker_id}` 占位符。算法服务不经过 shell 调用适配器，限制为 60 秒内和 64 KiB 输出，并按
`remote-isolation-adapter-response.schema.json` 严格核验 Worker 身份、布尔隔离结果和证据字段：

```powershell
dsnnml-remote-reconcile `
  --jobs-dir C:\dsnnml\jobs `
  --isolation-adapter C:\dsnnml\control\isolation-adapter.json
```

默认仍为 dry-run；超时、非零退出、非 UTF-8 JSON、身份不一致、仍在运行或陈旧证据均失败关闭。
已确定的 Ubuntu 物理机 + Docker 部署由算法项目提供宿主机命令 `dsnnml-docker-isolation`：它只匹配
同时具备 DSNNML 项目标签、remote-worker 角色标签和目标 Worker ID 的唯一容器，默认只查询；显式
`isolate --apply --output` 后才停止容器并生成不可覆盖的证据快照。配置遵循
`contracts/docker-worker-isolation-config.schema.json`。工具必须在宿主机运行，算法容器禁止挂载
`/var/run/docker.sock`；部署边界和操作步骤见 `deployment/docker/README.md`。

`dsnnml-remote-capacity-gate` 已通过 R4.4 单调度器正式基线：64 个注册 Worker、32 个活跃租约、
1,000 个初始排队 attempt，以及 20 次/秒 claim/status 混合负载持续 300 秒。实测吞吐 20.0018 次/秒，
claim p95 7.23 ms、status p95 23.90 ms、混合 p99 50.31 ms，重复领取和过期租约均为 0，SQLite
账本重开恢复 21.88 ms。报告位于 `outputs/r4.4-capacity-baseline-rerun/report.json`。这是当前开发机
单调度器 SQLite 的准入证据，不是目标生产硬件或多调度器容量承诺；工具拒绝复用已有账本目录。

首版 Prometheus 告警位于 `configs/prometheus/remote_execution_alerts.yml`，覆盖过期租约、无在线
Worker、容量耗尽、排队超时、控制面 5xx、outbox 堆积和证书/CRL 到期。当前仍未注册 remote 后端。
`dsnnml-remote-fault-gate` 使用全新专用账本自动执行本地 D1–D4：控制面重启恢复、断网后租约栅栏、
缺失/陈旧隔离证据失败关闭，以及 fresh 证据 dry-run/apply 后安全产生 `REMOTE_WORKER_LOST`。工具拒绝
复用已有账本，报告遵循 `contracts/remote-fault-gate-report.schema.json`：

```powershell
dsnnml-remote-fault-gate `
  --jobs-dir C:\dsnnml-drill\local-ledger `
  --output C:\dsnnml-drill\local-report.json
```

当前本机 D1–D4 已通过，报告位于 `outputs/r4.4-fault-gate-local/report.json`；WSL2 + Docker Desktop
11 项只读预验证也已通过，报告位于
`outputs/019f9311-wsl-docker-prevalidation/prevalidation-report.json`。预检现显式区分原生 Linux
`production` 与非生产 `wsl-prevalidation`，统一门禁拒绝 WSL 报告。Ubuntu/Docker 宿主机隔离工具、
部署模板和 11 项只读生产预检已实现。`dsnnml-remote-production-gate` 已实现统一失败关闭
验收：`dsnnml-remote-evidence-record` 先把每份目标机观察封装为不可覆盖的严格记录并自动绑定附件
SHA-256；`dsnnml-remote-evidence-manifest` 再按演练计划校验 13 类记录完整性和时间窗，自动推导
场景结论及全部 SHA-256；统一门禁最后绑定预检、D1–D4、目标 Docker 隔离、D5/D6 记录及操作/复核人员，校验环境、
代码版本、场景、kind、时间窗、结论一致性，并复算记录和附件 SHA-256。manifest 已升级到 v1.1；
旧版、非结构化或篡改证据失败关闭。推荐现场入口 `dsnnml-remote-production-review` 会在写入两个
最终文件前预先运行完整组装和门禁校验，避免可预见的半完成封存；WSL 报告不会产生最终输出。
四个工具都不会执行故障注入或启用 remote。R4.4 尚待在目标物理服务器运行原生 Linux 生产预检、完成 Docker 隔离实机验证、D5
证书轮换/撤销和 D6 告警通知/恢复；完整步骤和证据要求见
`design/R4.4远程执行生产故障演练手册.md`。DAG 按组件白名单注册 remote 属于 R5。

### 5.0 图原生 LSTM/PINN

0.1.8 新增 `same-grid-temporal-v1`，接入步骤及参数位置见
[同网格时序场指南](../../design/同网格时序场开发与验证说明.md)。原八类合同保留。
外部数据库中的 DatasetVersion、九类数据格式、单位/形状/顺序规则和对象存储物化流程，统一见
[数据集与数据库对接规范](../../design/数据集与数据库对接规范.md)。DatasetVersion 的
`artifact.object_uri` 是平台长期记录，ArtifactRef 的 `uri` 是一次运行可访问的本地物化路径，
不得直接互换。

- 图包含一个可训练 `LSTMBlackbox`，并声明 `input_ports: [training_data]`；
- 节点 `parameters` 至少声明非空且无重复的 `input_variables`、`output_variables`；
- 生产单绑定 `network.training_data`。算法运行时接受本地 Parquet 文件或目录，远程对象仍由
  平台后端物化；
- `hidden_dims/attention_heads/seq_len/stride/dropout/epochs/batch_size/lr` 等训练参数均来自
  节点快照，缺省值由算法服务固定提供；不接受临时训练参数覆写；
- 可添加一个或多个指向 LSTM 节点的 `PINNConstraint`。`equations` 合并去重；多个约束节点
  必须使用相同 `lambda_pde`，避免训练权重含义不明确；
- 数据按时间先切为训练/验证/测试段，再分别造窗；输入输出列名来自模型图，不再固定为某一
  科目或固定三输出；
- 图必须完整，不完整的参数或端口直接拒绝，不再通过 YAML 补齐。

黑匣成功节点额外保存 `lstm/lstm_blackbox.pt` 原生推理快照，固定实际结构、预处理、
最佳权重、归一化和加载后的窗口身份。执行契约已隔离不含原生快照的旧阶段缓存，
首次运行可能重新计算，但不迁移或删除旧制品。候选新数据/评估只接受摘要固定的单个 Parquet，
不能把普通训练的目录支持推断为候选也支持目录。

### 5.1 图原生显式 GNN 场代理

- 图按 `PODReducer → GNNTopologyModel → PODDecoder` 连接；POD 输入端口为 `snapshots`，
  GNN 输入端口为内部 `coefficients` 加外部 `conditions`；
- GNN 节点必须声明非空且无重复的 `condition_variables`、`field_variables`，拓扑、网络、
  切分、训练和早停参数均来自节点快照；POD 模态数或能量阈值来自 POD 节点；
- 生产单必须把同一个本地 NPZ 同时绑定到 `pod.snapshots` 和 `network.conditions`。文件必须
  包含二维有限数值数组 `conditions` 和 `fields`，两者行数一致；不同文件会被拒绝，避免条件
  与场快照错位；
- `conditions` 列数必须等于条件变量数；`fields` 列数必须等于
  `n_rings × n_sectors × n_vars`；当前场物理约束只支持一个场变量通道；
- 样本按 `split_seed` 固定打乱后划分训练、验证和留出集；POD 只拟合训练集，避免验证/留出
  泄漏；模型卡记录本地来源、平台 Artifact ID、加载器和实际切分数；
- 不接受配置文件路径；远程对象仍须由平台后端先物化为本地
  只读 NPZ；
- POD 与 GNN 阶段检查点可在同任务命中或从直接来源 Run 导入；上游摘要变化会自动使下游缓存
  失效，PODDecoder 始终在当前 Run 重建模型卡和最终交付。

### 5.2 独立降维与 ROM 输入、交付

- 图必须只有一个 `kind=reduction` 的 `PODReducer` 或 `DMDReducer` 节点，并声明
  `input_ports: [snapshots]`；
- 生产单必须绑定 `reducer.snapshots`；算法服务只解析本地 `file:`/本地路径 Parquet，远程对象
  下载、鉴权和临时物化由平台后端完成；
- 不接受配置文件路径；执行指纹由不可变模型图、节点参数和 ArtifactRef 生成；
- `columns` 可显式指定场变量；省略时选择除 `time_column` 外的全部数值列；
- POD 至少需要 3 个快照，DMD 至少需要 4 个；前 80% 拟合，后 20% 做时间留出评估；
- `GET /jobs/{id}/bundle` 返回 `reduction_bundle.zip`，内含 `manifest.json`、`reducer.pt` 和
  `report.json`；DMD 的复数模态保留在 Torch 检查点中，因此不声明 ONNX/FMU 能力；
- 模型卡 `delivery_type=offline_reduction_bundle`，前端应显示“下载降维包”，不能显示“部署
  FMU”。

Krylov/BT 使用同一 `reduction` 执行形状，但输入契约不同：

- 图节点输入端口必须是 `lti_system`，生产单绑定一个本地 `.npz`，文件至少包含二维数值矩阵
  `A/B/C/D`；
- 算法服务校验矩阵维度、有限值、连续时间稳定性及严格真有理条件 `D=0`；Krylov 当前只承诺
  单输入系统，MIMO block-Arnoldi 未实现；
- 必填 `order`，并支持频率评估范围/点数；Krylov 另支持 `expansion_point`；
- 模型卡使用 `delivery_type=offline_rom_bundle`，报告 H2 相对误差、频响误差、降阶前后阶数
  和稳定性；BT 额外报告 H∞ 误差上界；
- ZIP 固定包含 `manifest.json`、`rom.pt`、`rom_matrices.npz` 和 `report.json`。

### 5.3 POD+LSTM+RBF 时序场代理

- 图必须只有一个可训练 `FieldSurrogate` 节点，并声明 `input_ports: [training_data]`；
- 生产单绑定 `surrogate.training_data`。本地 NPZ 必须包含二维有限数组
  `conditions/coarse_fields/dense_fields/coarse_coords/dense_coords`；
- 不接受配置文件路径；训练超参数来自节点 `parameters`；
- `coarse_fields` 与 `dense_fields` 的样本数必须和 `conditions` 一致，场宽度必须分别等于
  坐标节点数乘以变量通道数；
- 原始时序先按 70%/15%/15% 划分训练、验证和测试段，再在各段独立生成窗口；POD、归一化和
  RBF 只使用训练段，避免跨集合窗口泄漏；
- 模型卡报告稠密场 R²、RMSE、MAE、MAPE、最大误差、相对 L2，以及系数空间指标、POD 能量
  和 RBF LOOCV；
- 交付 `delivery_type=realtime_model` 的有状态 ONNX step 模型，模型卡公开
  `internal_components=[PODReducer,LSTMBlackbox,RBFLifter]`；
- 当前支持固定复合配方、同任务完整阶段复用，以及失败重试时从直接来源 Run 的完整 epoch
  恢复；模型、优化器、最佳权重、历史、DataLoader 和 Torch 随机状态均纳入检查点；
- POD/DMD/Krylov/BT/GNN 的已完成阶段，以及 LSTM/GNN/FieldSurrogate 的训练中 epoch
  检查点都会进入全局 SQLite 索引；直接重试来源优先，无可用直接来源时选择相同执行身份下
  完成 epoch 最高的候选。组件/节点/执行指纹、目录边界、大小和 SHA-256 全部一致后才恢复；
  batch 内恢复、分节点可视化和任意 DAG 联合训练尚未承诺。

### 5.4 Transformer 离线窗口异常检测

当前源码的原生推理快照采用 schema 2.0：CPU 权重、固定结构/传感器/归一化/校准规则，
以及实际数组身份和单独的训练窗口摘要。原子保存，不包含优化器进度；旧完成阶段隔离，
不迁移旧快照。独立 Transformer 候选已接入统一 API；文件存在并不代表合格，仍须通过父资格与新数据预检。

单节点 `TransformerAnomalyDetector` 使用 `transformer-anomaly-v1` 配方，声明
`training_data → anomaly_scores`，对应 `window-anomaly-v1` NPZ 数据契约。图校验返回
`execution_shape=anomaly_detection`，默认由独立节点进程执行。

正常训练窗口只用于归一化和重构训练，正常校准窗口只拟合阈值，带标签测试窗口只用于最终
评估；三集合来源独立性、正常性及窗口时间语义由平台数据方审查。所有参数写入节点快照，
任何 `overrides` 字段在受理前返回 `422 REQUEST_VALIDATION_FAILED`。0.1.3 已支持完整 epoch 续训与全局索引：
失败任务 retry 优先指定来源，取消任务另建生产单查找兼容断点。按实际摘要中的
`resumed_from_epoch/resume_status/resume_source_job_id` 展示，不保证新单必然恢复。
NPZ 在本地临时磁盘展开为内存映射，训练统计和归一化分批进行；预检亦需系统临时磁盘。
参数、数据字节摘要或设备不兼容时从头重训，最终推理快照不等于训练检查点。
API 流程把异常检测 checkpoint 清理延后到 Run 成功持久化之后，阶段/验收/终态写失败仍保留
完整 epoch；清理维护错误只记录服务告警，不反转已成功状态。直接节点函数无 Run 管理时仍在
节点成功后清理。0.1.3 对异常/固定 FieldSurrogate 的旧执行缓存及 epoch 做版本隔离，升级可能重训。

训练可使用 CPU/CUDA，交付验证和报告使用 CPU ONNX Runtime。交付类型为
`offline_anomaly_detector`，只提供 ONNX；输入为完整物理值窗口展平后的 `(B,T*C)`，输出
`(B,2)` 为标准化重构 MSE 与 0/1 异常标志。它不是概率、因果逐步模型或 FMU；未新增 HTTP
预测路由，使用现有推理 SDK/gRPC。完整样例、参数和分工见
[Transformer 异常检测接入指南](../../design/Transformer异常检测接入指南.md)。

### 5.5 CNN 规则网格监督回归

`CNNFieldEncoder` 使用单节点 `cnn-grid-regression-v1` 配方，端口为
`training_data → predictions`，`execution_shape=grid_regression`，不接受 `config_path`。
数据合同为 `grid-supervised-v1`，六个数组显式区分训练、验证、测试网格和目标。
图中必填 `input_variables/output_variables/grid_height/grid_width`，只支持 staged。
其它参数读取组件目录的 Schema；任何 `overrides` 字段在受理前返回 `422 REQUEST_VALIDATION_FAILED`。

默认独立节点进程，CPU/CUDA 训练。输入与目标的统计量仅拟合训练集，验证集选择 best_epoch，
独立测试集计算逐目标物理量指标。下载的 ONNX 直接接收 `(B,C*H*W)` 原始物理网格，
按 NCHW C-order 展平（W 最快），输出 `(B,K)` 物理目标；仅 batch 动态变化。
`delivery_type=grid_regression_model`，默认 ONNX；安装可选依赖后可显式请求无状态 FMU。
不承诺稠密场重建或 CNN 特征组合，FMU 下载不代表目标宿主已验收。

六成员未压缩合计上限仍为 256 MiB。0.1.6 预检和训练使用分块解压、只读内存映射与分块统计，
预检使用系统临时目录，训练使用本 Run 临时子目录；需预留原始 NPY 和格式转换副本空间。
这不是 RSS/显存配额；硬终止可能留下临时目录，按算法任务保留策略处理，平台不得自行删除。
历史CNN执行契约从2.0升至3.0时，旧阶段/epoch状态不兼容。当前显式retry来源不兼容须拒绝；确需重新训练时明确fresh/retrain，不能把升级解释为自动重训许可。
0.1.7 最终指标逐批累计实际 ONNX 输出，保留 float64、逐输出和宏平均定义；不保留全测试集
预测/目标副本。训练过程及契约未变，0.1.6 的兼容断点和已完成产物仍可复用，不要求重训。
指标浮点归约可能存在舍入差异，临界验收值应按用户批准的精度/容差要求解释。
0.1.5 起 `training.resume_supported=true`，复用完整 epoch 索引恢复当前/最佳权重、Adam、
归一化和随机状态；同数据/参数/设备才恢复。最终交付权重仍为不可续训的推理快照。
最终 epoch 保留到 Run 成功持久化，导出/模型卡收尾失败可重试；仅清理本 Run 的 CNN 断点。
使用既有 retry 和 `Predict` SDK/gRPC，无新增续训或 HTTP 预测路由。完整参数、模拟数据、
前后端分工见 [CNN 接入指南](../../design/CNN规则网格回归接入指南.md)。

**显式失败重试的严格规则（CLOSE02-CNN01）。** 普通预置CNN与原自定义等严格路径一样，
显式retry仅读本Run或直接来源的有效进度。来源缺失、摘要/身份不符、模型/Adam/RNG或
epoch/batch状态损坏时拒绝，不改查其它Run，也不自动从头训练。没有显式来源的新建普通
订单保留既有运行策略；需要确定从头训练时明确使用fresh或retrain。

```http
POST /jobs/{failed_job_id}/retry/validate
Content-Type: application/json

{"idempotency_key":"cnn-retry-001","reason":"故障修复后恢复原进度"}
```

预检通过后使用相同请求体调用`POST /jobs/{failed_job_id}/retry`，从202响应取得新
`job_id`，轮询`GET /jobs/{job_id}`直到终态。普通CNN深层训练状态由执行器复验，
因此预检通过或202受理都不是续训成功证明；坏状态可导致新Run为`failed`，模型不可下载。
前端应展示恢复失败原因，不自动替换来源、修改参数或触发重训；后端保留原Run及部分制品。
用户决定从头训练时，调用`POST /jobs/{failed_job_id}/retrain`，请求体可为`{}`，
它复制配置创建独立fresh订单，不继承失败进度。修改参数也应通过新订单/重训，而不是retry。

## 6. 统一生产单

```json
{
  "name": "畸变场代理模型 2026-07",
  "recipe_snapshot": {"schema_version": "1.0", "nodes": [], "edges": []},
  "data_bindings": {
    "pod.snapshots": {"artifact_id": "dataset-version-id", "uri": "file:///data/field.npz", "format": "npz"},
    "network.conditions": {"artifact_id": "dataset-version-id", "uri": "file:///data/field.npz", "format": "npz"}
  },
  "acceptance_criteria": [{"criterion_id": "overall-r2", "metric": "r2", "operator": "gte", "threshold": 0.95, "scope": "end_to_end", "unit": "1", "required": true}, {"criterion_id": "mass-check", "metric": "mass_residual", "operator": "lte", "threshold": 0.02, "scope": "end_to_end", "unit": "1", "required": true}],
  "requested_delivery_format": "onnx",
  "created_by": "user-id",
  "idempotency_key": "web-submit-20260726-001",
  "device": "cpu",
  "delivery_options": {"onnx_simplify": true, "fmu_readiness_check": true}
}
```

`data_bindings` 只支持 `node_id.port → ArtifactRef` 对象：

```json
{
  "network.training_data": {
    "artifact_id": "dataset-version-id",
    "uri": "file:///data/run.parquet",
    "kind": "dataset",
    "format": "parquet",
    "checksum": "sha256:<64位十六进制>",
    "version": "v4"
  }
}
```

`acceptance_criteria` 仅接受 v2 数组；拒绝旧对象（包括 `{}`）和 null。
省略或 `[]` 表示未申请验收，非空数组至少包含一条必选端到端规则。
`threshold` 为有限数值（不接受字符串/布尔值），`required` 为严格布尔值，未知规则字段拒绝。

请求示例：

```json
{
  "data_bindings": {
    "network.training_data": {
      "artifact_id": "dataset-v4",
      "uri": "file:///data/run.parquet",
      "format": "parquet",
      "metadata": {
        "variable_units": {"outlet_temperature": "K"}
      }
    }
  },
  "acceptance_criteria": [
    {
      "criterion_id": "overall-r2",
      "metric": "r2",
      "operator": "gte",
      "threshold": 0.98,
      "scope": "end_to_end",
      "unit": "1",
      "required": true
    },
    {
      "criterion_id": "outlet-rmse",
      "metric": "rmse",
      "operator": "lte",
      "threshold": 2.0,
      "scope": "output.outlet_temperature",
      "unit": "K",
      "required": false
    }
  ]
}
```

提交阶段会拒绝未知指标、方向冲突、重复 ID/指标作用域、非有限阈值、非法作用域、固定单位错误、
物理单位无法验证或与数据元数据冲突。运行结束后 `GET /jobs/{id}` 返回顶层
`acceptance_status` 和完整 `acceptance`，同一快照写入 `card.json.acceptance`。v2 结果还返回
`optional_warning_count/optional_warning_criteria`，逐项携带可获得的 `sample_count` 和
`dataset_version`。只有必选项决定 `passed/failed/error`；验收失败不改变 Job 的
`succeeded`，但 `publishable=false`，平台不得发布。省略规则或空数组返回 `not_requested`，同样不可发布。

不再接受字符串引用、`id` 别名或未限定节点的绑定键。ArtifactRef 只接受 `artifact_id`、
`uri`、`kind`、`format`、`checksum`、`version`、`metadata`；扩展信息放入 `metadata`。
除 `metadata` 为对象外，其余字段均为字符串，不自动转换数字/null。所有未由内部边提供的
`input_ports` 都必须绑定，未知端口（包括节点未声明输入端口）和与内部边冲突的绑定返回
422。本地路径和 `file://` 可由算法运行时读取并校验 SHA-256。普通HTTP远程输入不自动下载；S3仅在维护者独立配置、固定版本/摘要及已接通模型范围下支持显式物化和提交绑定，不能由订单字段自授权限。具体命令、限制与例子见[S3生产输入接入指南](../../design/S3生产输入接入指南.md)；范围以目标服务预检为准，不支持的输入仍须后端物化为授权本地文件。输入权限不授予模型输出或恢复资格。

训练只接受完整模型图，不接收 `config_path`、`shared_defaults_path` 或 `overrides`。
未知顶层字段明确返回 422，不静默忽略。`GET /jobs` 及运行查询/重试/取消接口保留。

`delivery_options` 可声明两个严格布尔值（默认 true）：

- `onnx_simplify`：LSTM ONNX 图简化开关；其它路径的导出器不使用该开关。
- `fmu_readiness_check`：LSTM 和显式 GNN 场代理的模拟就绪检查；不等于真实 FMU 打包。

训练参数统一来自节点 `parameters`；ONNX 生产形状始终生成模型，不再提供关闭导出的临时开关。

### 交付能力检查

`POST /model-graphs/validate` 和 `POST /production-orders` 都返回
`delivery_capability`：

- `downloadable_formats` 是当前执行形状真正产生的 `onnx` 或 `bundle`；
- `readiness_checks=fmu_emulation` 只表示 ONNX 可在 FMI 生命周期模拟器中完成兼容性和
  时延检查，不等同于生成 `.fmu`；
- `planned_formats=fmu` 表示该路径当前不能交付（可能尚未实现或未安装可选依赖），不能开放下载；
  CNN/JointTemporalField/预置SAC 安装可选依赖后可在 `downloadable_formats` 声明 FMU，成功任务还须检查 `available_formats`；自定义SAC仅CPU/ONNX，不继承FMU能力。
- 任务完成后，`summary.delivery_capability.available_formats` 来自实际文件检查，
  `primary_artifact_ready` 可作为发布前置条件。

生产单可选声明 `requested_delivery_format`。不支持的格式返回
`DELIVERY_FORMAT_UNSUPPORTED`。省略交付格式时仍按生产形状生成默认交付物，不代表“只训练不导出”。

### 幂等与不可变语义

- 相同 `idempotency_key` + 相同请求：返回原 `order_id/job_id`，
  `idempotent_replay=true`，不创建第二个任务；
- 相同 `idempotency_key` + 不同请求：返回 409；
- 相同显式 `order_id` + 相同请求：视为安全重放；
- 相同显式 `order_id` + 不同请求：返回 409；
- `job_id` 由服务生成，提交生产单不能指定或覆盖运行 ID。

`order_id/job_id` 是文件和数据库技术标识，仅允许字母、数字、点、下划线和连字符，长度不超过
128；用户可读名称使用 `name`。非法 ID 返回 422，不能作为路径使用。

当前 SQLite Repository 已提供事务化订单预留、订单/运行查询、并发幂等和跨服务重启恢复。
启动时只读取当前 SQLite，不导入历史 JSON 索引。外部业务后端应在自己的 PostgreSQL
等数据库中实现业务分页、筛选、访问控制和调参重训流程，并保存算法 `order_id/job_id` 映射；
它不迁移、替换或直接查询本服务的内部 SQLite。

## 7. 运行状态与事件

状态机：

```text
pending → running → succeeded
   │         │    └→ failed
   │         └→ canceling → canceled
   └→ canceled
```

当前控制面已实现上述取消路径。`canceling` 不是终态，健康检查仍把它计入活动任务；只有
`canceled` 才结束 SSE。隔离进程已提供进程树硬超时和服务关闭回收基线；平台后端仍需
完成目标 GPU 环境资源验收。

成功事件基础顺序保持；取消路径以 `run_canceled` 收尾：

```text
run_start → epoch × N → run_end
run_start → epoch × N → run_canceled
```

`run_start` 的 `resumed_from_epoch/resume_status/resume_source_job_id` 说明是否从来源 Run
续训。恢复粒度以具体模型合同和本Run的checkpoint配置为准，不能一概写成只有完整epoch。
已收敛的显式严格retry路径中，来源身份/执行指纹变化必须拒绝，不改查其它Run或自动重训。没有显式来源的新建普通订单仍保留各自既有策略。2026-12-03 D-83两类epoch执行器已统一严格来源拒绝：同网格候选缺来源清单、普通本地异常检测无效来源均不得从头训练；D83～D85已补有效恢复及缺失/损坏清单、NaN载荷HTTP拒绝，本地/全局替代拒绝和准备失败边界，见[当前队列](../../design/当前推进计划-20261124.md)。客户端不得自动fresh。

阶段执行事件会带：

- `stage_id`
- `node_id`
- `component`

SSE 额外发送：

- `stream_end`：任务进入终态且历史事件已推完；
- `stream_timeout`：连接超时，客户端应改查 `GET /jobs/{id}`。

前端应以 `/logs` SSE 作为实时过程通道，以 `GET /jobs/{id}` 作为权威状态快照。收到
`stream_end` 后再读取一次状态和摘要；连接断开或收到 `stream_timeout` 时先用状态接口校准，
再重连 SSE。只有 SSE 不可用时才降级轮询，活动任务建议 2～3 秒一次，进入
`succeeded/failed/canceled` 后立即停止。`/events` 返回全量历史，不应作为高频轮询接口。
当前 SSE 重连会从头推送事件，前端需要按事件标识或稳定字段去重。

`GET /jobs/{id}` 的 `submitted_at/started_at/finished_at` 使用带明确偏移的 ISO 8601 北京时间，
例如 `2026-08-12T16:51:25+08:00`。历史任务可能仍为等价的 UTC `Z` 格式；消费者必须按带时区
时间解析后计算排队、执行和总耗时，不得直接按字符串相减或自行重复加 8 小时。算法超时仍使用
单调时钟，不受系统墙钟或显示时区影响。

前端应按 `stage_id` 聚合，不能假设一个任务只有一条 Loss 曲线。节点没有 epoch 时，应展示
拟合/重构/导出等阶段状态而不是空图。

### 阶段清单

`GET /jobs/{job_id}/stages` 返回每个节点的持久化执行清单：

- `stage_id/node_id/component/status`
- `execution_fingerprint`
- 输入 `ArtifactRef`
- `execution_envelope`
- `execution_request_id`
- `execution_runtime`（仅记录 `run_id/device/executor`，不记录工作目录 URI）
- `metrics/artifacts/output_artifacts`
- `artifact_integrity/outputs`
- `started_at/finished_at/error`
- 可选 `process_termination`（仅节点进程被强制回收时出现）
- `cache_reusable/cache_hit_count/cache_validation/cache_origin`

清单采用原子 JSON 写入。POD、GNN 和黑匣节点会登记检查点，失败节点也会留下错误清单。
每个本地产物记录大小与 SHA-256；恢复时同时校验阶段、节点、组件、执行指纹、任务目录边界和
全部产物摘要。Torch 检查点只有在完整性通过后才以 `weights_only=True` 加载。

后端解析清单时以 `contracts/stage-manifest.schema.json` 的公共最小字段为准。`metrics`、
`artifacts`、`artifact_integrity`、`output_artifacts`、`outputs` 和缓存诊断是状态相关扩展，
读取时必须容忍缺失和新增字段，不能把当前任务目录布局复制成数据库表结构。

`artifacts` 是阶段内部文件名到物化路径的映射；`output_artifacts` 是输出端口到公开
`ArtifactRef` 的映射。显式 GNN 当前发布 `pod.coefficients` 和
`network.predicted_coefficients`，下游阶段的 `inputs` 会出现对应引用。跨 Run 导入复制内部
文件后会重写 `output_artifacts.uri`，但内容摘要和用于执行指纹的身份保持不变。GNN 输出
使用制品版本 `2.0`，检查点内嵌经验证的 POD 状态，因此 Decoder 不需要回读 POD 路径或共享
Python 模型对象；制品契约版本同时进入阶段指纹，旧缓存会安全重建。

`execution_envelope` 使用 `contracts/node-execution-envelope.schema.json`。它是可重新派发的节点
边界描述，不包含 `JobContext`、Torch 对象、设备句柄或其他本地运行时对象；后端不应修改节点
参数或解析 Torch 检查点。`contracts/node-execution-request.schema.json` 在信封外增加
`request_id` 与 `NodeRuntimeResources`，描述 Run、已物化工作目录和目标设备；生产 Runner 已按
该请求调度，独立 POD/DMD/Krylov/BT、固定 `FieldSurrogate`、显式场代理全部三个节点及完整
LSTM/PINN 均默认由工作进程消费同一 JSON；不再保留旧 YAML/旧组合执行分支。
当前请求只允许算法服务自身注册的 Runner，不是外部代码执行接口；阶段清单的
`execution_runtime` 只保留安全的执行方式、Run 和设备审计信息，不暴露 `workspace_uri`。

只有“全部产物验证通过且 `outputs` 可无损 JSON 恢复”的节点才会得到
`cache_reusable=true`。命中后不调用节点 Runner，并递增 `cache_hit_count`；文件缺失、越界、
摘要或指纹不一致时会记录 `cache_validation.reason` 并正常重跑。黑匣终端节点以及
POD/DMD/Krylov/BT/GNN 现已支持同一任务目录内的安全恢复：降维/ROM/GNN 清单只保存版本化
`stage_state` 描述，实际 reducer
和模型从经 SHA-256、任务目录边界、组件/节点身份校验的检查点以 `weights_only=True` 重建。
GNN 和 Decoder 指纹包含上游检查点摘要，上游重算会使下游自动失效。任务重试仍创建全新的
Run，但 POD/DMD/Krylov/BT/GNN 已可从直接来源 Run 导入。LSTM/GNN/FieldSurrogate 另有完整
epoch 边界的运行中断点恢复。

全局检查点索引保存在 `jobs/checkpoint_index.sqlite3`。服务启动时集中扫描既有阶段清单和
`checkpoints/in_progress/*-resume.json` 重建索引，节点成功或每个 epoch 完成后增量登记；
Runner 不逐任务扫描目录。以下查找说明限允许全局缓存候选的既有路径，不覆盖显式严格retry：其来源缺失/损坏/身份不符须拒绝，不能回退到其它Run。两类epoch执行器的D-83修复及剩余验收见[当前队列](../../design/当前推进计划-20261124.md)。允许全局候选时，查找顺序为当前Run、直接来源、全局索引。阶段
候选会原子复制到当前 Run；epoch 候选选择已完成 epoch 最高者，并由当前训练进程受限加载。
索引只是候选目录，不是可信证明：命中后仍走与直接来源相同的组件/节点/执行指纹、目录
边界、文件大小和 SHA-256 校验。陈旧、篡改或越界条目会从索引剔除并尝试下一个候选，最终
无有效候选时是否重算由该路径策略决定；不能套用于显式严格恢复。成功训练按所属组件生命周期清理临时epoch文件及索引条目。当前全局索引登记范围为
POD/DMD/Krylov/BT/GNN已完成阶段，以及JointTemporalField、LSTM、GNN、FieldSurrogate、Transformer、CNN的epoch状态；可登记不代表具体来源有恢复资格，也不能由这张索引表推断batch恢复支持。可选的启动保留清理会始终保留每个精确身份最新的 N 个候选，只删除同时超期且超额的
epoch 清单与检查点；清单不可读、身份不匹配或文件名越界时，只丢弃不可信索引，不追随异常路径删除文件。
执行指纹使用生产单中冻结的
ArtifactRef 身份，外部后端必须为数据版本提供稳定 `artifact_id/version/checksum`，不得让同一
身份指向已被原地覆盖的内容。

失败 Run 重试时，控制面只把直接 `source_job_id` 的阶段目录交给新 Run。
POD/DMD/Krylov/BT/GNN 在来源清单
的节点身份、执行指纹、任务边界和全部 SHA-256 均通过后，将检查点原子复制到新任务的
`restored/` 目录并写入自己的清单；`cache_origin.source_job_id` 记录来源。来源文件篡改、配置或
数据变化、目录越界和不支持的组件均回退正常执行。直接来源无可用产物时才查询全局索引；
不复用终端 `PODDecoder` 阶段。LSTM 通过全局登记的独立 epoch 检查点恢复，而不是直接复用
旧 Run 的最终阶段产物；`resume_source_job_id` 始终记录实际选中的 Run。
因此新 Run 的日志、模型卡和最终交付始终在自身目录产生。

## 8. 模型卡与阶段结果

`card.json` 是运行评估结果，不等同于“已发布资产”。建议展示：

- 订单、运行、配方和数据版本；
- 输入输出变量、单位和顺序；
- 端到端 `metrics` 与物理残差；
- `stage_results`：每个节点的状态、指标、产物和耗时；
- PINN 约束、权重、诊断残差与警告；
- ONNX/bundle 实际产物、FMU 兼容性检查与规划状态；
- 配置快照和环境信息。

发布判定必须使用用户在生产单中确认的 `acceptance_criteria`。平台只有在
`acceptance_status=passed` 且 `acceptance.publishable=true` 时才能进入人工发布审核；算法
指标通过仍不代表自动发布，用户必须显式确认。

`card.json` 和 `events.jsonl` 的公开格式分别由
`contracts/model-card.schema.json`、`contracts/training-event.schema.json` 定义。平台后端
负责存储、版本迁移和 API 适配；前端不得直接 tail 文件或绕过业务 API 读取任务目录。

## 9. 任务目录

```text
jobs_dir/
  control_plane.sqlite3
  _orders/
    <order_id>.json       # 旧版本遗留，只读迁移源
  <job_id>/
    status.json           # SQLite 的兼容/恢复副本
    order.json            # 订单快照兼容副本
    events.jsonl
    card.json
    onnx/
    checkpoints/
      in_progress/        # epoch 代际文件与原子 resume 清单；成功后自动清理
    restored/             # 从直接来源 Run 验证后导入的阶段产物
    _incomplete/          # 取消或恢复时隔离的非交付产物；不得发布
      artifact-quarantine.json
      final-artifacts/
    stages/
      <stage-node-hash>.json
```

兼容组合任务可能仍有 `primary/`、`auxiliary/` 子目录。新业务不得依赖该布局，统一从
`summary/card.stage_results/artifacts` 读取。`_incomplete/` 仅供审计和人工恢复，不属于
模型交付或发布输入。

## 10. 外部后端接入清单

以下内容是对调用方的实现指导，不是 DSNNML 算法服务的缺失功能。

| 外部后端工作 | 验收口径 |
|---|---|
| 业务数据库/对象存储 | 保存业务对象与算法 ID 映射；不得迁移、替换或直连算法服务内部 SQLite |
| 幂等提交 | 透传或映射幂等键，重放不重复创建业务单或算法任务 |
| 状态与日志 | SSE 为主、状态快照为准；SSE 不可用时 2～3 秒轮询，终态立即停止 |
| 取消与重试 | 调用正式端点，不以删除代替取消；重试返回的新 `job_id` 与来源 Run 均可追溯 |
| 产物持久化 | 只在 succeeded 后下载模型卡、ONNX 或 bundle，并校验交付类型和摘要 |
| 发布资产 | Order→Run→AssetVersion 完整追溯 |
| 权限与审计 | 查看、提交、发布、部署动作可审计 |
| 资源调度 | GPU/CPU 队列、配额和资源指标不混入训练事件 |
| 统一错误码 | 按 `error.code/location` 适配，不解析 `message/detail` 做业务分支 |

## 11. 测试

全量测试有训练、拟合、子进程、服务退出和文件写入等副作用，不能把`tests/service`或全仓命令当成只读健康检查。执行前核对具体用例与目录，使用Python3.8.20和新合成任务目录；Linux TPE暂停、FMU暂缓、WIN01不重跑正常路径。本批未授权全量运行。只读资料入口检查示例：

```powershell
.\.venv38\Scripts\python.exe -B -m pytest tests/contracts/test_current_execution_queue.py -q -p no:cacheprovider
```

服务应用使用 lifespan 关闭任务线程池。测试和嵌入式调用应使用 `with TestClient(app)`，确保退出
时等待后台任务完成并释放资源。
