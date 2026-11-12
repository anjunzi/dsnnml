# HPO 搜索恢复开发记录

## 2026-10-08 OPT-01h-74：监督清理与落盘故障，主表校准

修改anomaly_preview_process.py、test_anomaly_preview_process.py、test_anomaly_retry_report.py及三基线/指南/两记录。finally分层：即使关闭Job句柄抛错，仍尝试直接子进程kill/wait/stdin close；清理成功本身不返回进程树停止证明。新增两项注入SystemExit及关闭异常的生命周期顺序检查，使用明确的假进程对象，不冒称OS停止验收。

HTTP测试参数化为监督错误、真实微小Python进程已退出但凭据写入失败、残缺凭据写入后失败；后两者实际Windows Job空树观察通过后注入写故障，来源authority仍为桩。均409/HPO_RECOVERY_NOT_READY、不泄漏本地路径、保留active、不生成child、不派发，重复请求不重复启动，重启扫描仍不释放缺失或残缺证据占用。实际process8+retry_report9+receipt19共36 passed/10.11秒；Ruff通过，全程无模型训练。

同时核对总体待办，发现ARCH-02/OPT-01与基线组件表仍写Transformer HPO未开放/内部h4。已按实际h系列证据校准为Windows独立CPU/ONNX受控有限搜索、完整定义候选和监督失败恢复；控制器HTTP未开放、3epoch验收待授权及TPE环境等独立待办继续保留。不是把全部搜索标完成。

下一阶段按BASE-02只读盘点最新测试和源码覆盖，整理明确缺口与安全验收批次；不再将已通过受控预检恢复重复列为从零开发。真实宿主强杀、断电、多实例所有权、未知spawn、硬退出checkpoint续训及完整版本依赖环境仍未完成。无GPU/压力/部署/依赖变更/commit/push。

## 2026-10-08 OPT-01h-73：退出凭据严格类型与主线回归收敛

修改anomaly_preview_receipt.py、新增test_anomaly_preview_receipt.py，同步三基线/指南/两记录。写入与读取对reservation要求精确5字段、合法标识、有限非布尔prior/reserved及0<reserved<=45；不仅依赖字典相等，避免布尔值与数字相等绕过。读写请求<=8MiB，退出文件仍<=16KiB；过深JSON抛ValueError，使重启按无效证据保留占用而非RecursionError破坏初始化。不自动修复旧/损坏记录。

新增19项无训练、无子进程解析检查：空/截断/超长/过深/重复键/多余字段、耗时bool/NaN/Inf/负数、预留数值bool、树活跃数及PID bool、超时/恢复许可数字混淆、预留额外字段、两次读取之间改变、请求精确绑定。这组使用显式合成树记录，只证明解析，不冒充真实进程退出证明。局部连重启/HTTP35 passed/10.53秒。

随后合并实际运行8文件：preview_receipt19、preview_restart9、preview_gate29、preview_budget14、preview_process6、retry_report7、retry_reservation3、restart_compare_and_set4，共91 passed/18.39秒；均无模型训练，进程监督/重启组含微小本机受管Python进程。Ruff通过。此前CPU和公开HTTP训练记录保持原日期/结果，本批没有重跑或冒称它们。

本主线当前可交付：正常预检监督与付费结算、pending关闭、请求绑定空树凭据支持started遗留失败结算、完整记录CAS、未知所有权409且不派发、幂等和损坏拒绝。后续优先监督清理中断/证据落盘失败；真实宿主强杀、断电、多实例所有权及未知spawn仍保留待办。无GPU/压力/部署/依赖变更/commit/push。

## 2026-10-08 OPT-01h-72：未知预检退出HTTP错误映射修复

修改job_manager.py、test_anomaly_retry_report.py及三基线/指南/两记录。先使用diagnosing-bugs流程编写无训练HTTP复现：真实SQLite、真实budgeted/isolated调用路径，来源authority为测试桩，在监督调用注入含私有路径的OSError，真实包装PreviewOwnershipUnknown。首次1 failed/3.68秒，HTTP500而非预期409，确认新增RuntimeError子类未被现有恢复异常映射覆盖。

JobManager.retry仅显式加入PreviewOwnershipUnknown到既有HpoRecoveryNotReadyError映射，不捕获所有RuntimeError/Exception。预算层仍对该类型保留整笔预留，不改变启动门禁、计费或训练行为。回归断言409/HPO_RECOVERY_NOT_READY、底层路径不外泄、active保留/started、无恢复执行claim、仓库仅source、无future；同key重复请求409且完整根记录不变、监督仅调用一次。

实际运行retry_report7项、preview_budget14项、preview_restart9项，共30 passed/11.93秒；Ruff导入排序修正后通过。均无训练，重启组使用微小受管Python进程；未假称真实来源训练。未增加临时调试日志。下一步检查监督清理异常和持久凭据读取边界，并整理本主线可交付范围；真实宿主强杀/断电和多实例所有权仍待。无GPU/压力/部署/依赖变更/commit/push。

## 2026-10-08 OPT-01h-71：预检结算竞态与公开链路回归

修改tests/service/test_anomaly_preview_restart.py及三基线/Transformer指南/两记录，本批未改生产逻辑。新增真实SQLite双线程协调：原请求正常成功结算与重启failed结算在检查后同步竞争，恰一成功，后续迟到结算拒绝且完整Run不变；新增首次退出凭据读取后改写仍合法凭据、以及事务前并发改Run，两者均拒绝、不释放占用。无训练用例中的来源权威为显式测试桩，退出凭据来自真实微小受管Python进程。

实际命令选择test_anomaly_preview_restart.py和test_anomaly_search_public_retry.py，共10 passed/22.95秒，Ruff通过。公开HTTP回归使用实际来源1epoch+恢复剩余1epoch：损坏checkpoint预检返回409且计费、不创建child，修复测试数据后同key恢复成功、重复请求不重复计费/训练、不同reason同key冲突。不是宿主强杀或多实例部署验收。

检查发现：PreviewOwnershipUnknown继承RuntimeError，而JobManager.retry当前只映射ValueError/OSError/TimeoutError，未知退出可能漏到服务器错误；预算保留逻辑已有测试，但公开错误语义尚未补齐。下一批优先增加无训练HTTP复现并显式映射为HPO_RECOVERY_NOT_READY/409，验证不派发、不释放占用。随后继续凭据损坏/读写边界与主线状态收敛。无GPU/压力/部署/依赖变更/commit/push。

## 2026-10-08 OPT-01h-70：凭据读取与已停止预检重启协调

修改anomaly_preview_receipt.py、anomaly_preview_budget.py、anomaly_search_isolated_preview.py、job_manager.py，新增test_anomaly_preview_restart.py，扩展test_anomaly_isolated_preview.py并同步三基线/指南/两记录。inspect_preview_exit采用16KiB上限、重复键拒绝、精确字段/schema/预留/请求摘要/空树统计校验与两次读取一致性。共享preview_request重建实际子请求字节，避免恢复侧另猜序列化合同。

reconcile_stopped_preview仅处理failed根Run、无恢复执行占用、有效started预检。重新检查完整来源链和监督失败证据，根记录必须等于扫描观测；请求摘要需等于实际退出凭据。事务再检查全部权威记录、复读凭据，才active清空/gate settled/last failed，并记receipt_sha256和restart_stopped_preview原因。Run保持failed，不复用未提交的数值预检结果、不派发训练。保守计费为prior+reserved+监督耗时：明确可能多计，绝非精确训练时间或未用额度退款。

实际无训练检查55 passed/11.08秒（真实SQLite/微小Windows受管进程；该组来源训练权威部分为桩）。覆盖有效关闭、缺失/摘要篡改/非空树/schema错误/并发Run变化均保留，以及重复扫描不重复结算。另以真实来源1epoch、真实隔离数值预检，凭据落盘后结算前SystemExit，重建JobManager完成权威重验与结算，1 passed/11.76秒；重启无训练、无future。Ruff通过。两类证据明确区分，不将桩用例冒充完整链路。

未验证与后续：真实宿主强杀/断电、未知spawn、跨实例所有权仍未解决；没有持久证明的started仍拒绝回收。继续补齐读写竞态/损坏边界及监督清理中断检查，再进行该主线公开API回归与状态收敛。本批无GPU/压力/部署/依赖变更/commit/push。

## 2026-10-08 OPT-01h-69：真实隔离预检监督接线与退出记录

修改anomaly_search_isolated_preview.py、anomaly_preview_budget.py、新增anomaly_preview_receipt.py，并更新三份预检测试与三基线/指南/两记录。真实调用以run_owned_preview替换subprocess.run，发送输入前建立Windows Job；子程序把读取输入移至ONNX导入之前。仅空树观察通过后判断超时/退出码和结果内容。预算预检将schema1.0、完整reservation、请求SHA256、停止观察（空树/退出码/耗时/超时）及recovery_authorized=false独占写至jobs_root/preview-exits/root_id/operation_id.json，flush+fsync；不改来源Run模型制品。不是跨介质原子性声明。

监督/通信/清理/凭据写入普通异常统一封装PreviewOwnershipUnknown，budgeted入口对此不结算，保留整笔预留；BaseException仍保守留占用。已证实停止后的错误退出/超时才按原失败逻辑计费。非Windows不伪造等价进程树证据，公开受控范围原本限定Windows。尚未增加启动后自动回收。

实际结果：无训练监督/凭据/门禁/预算/隔离失败路径52 passed/9.16秒，1 deselected；已逐项核对的真实SQLite数值预检与恢复专项1 passed/23.96秒，来源实际1epoch、恢复剩余1epoch。独占凭据测试验证真实空树记录、请求摘要、reservation绑定及重复写拒绝；未知所有权错误测试验证重开仓储仍保持占用。Ruff导入排序修正后通过。无GPU/压力/部署/依赖升级/commit/push。

下一步：实现持久凭据严格读取、请求/观测/当前owner核对及started遗留重启协调；缺失/篡改/旧schema拒绝，验证证据写完但预算结算前中断。当前有记录不等于恢复授权；真实宿主强杀、断电一致性、跨实例所有权仍待。

## 2026-10-08 OPT-01h-68：预检拥有进程树监督基础

新增anomaly_preview_process.py与test_anomaly_preview_process.py，同步三基线、Transformer指南及两记录。run_owned_preview仅支持Windows和<=45秒、<=8MiB请求；可信子程序约定先等stdin，父进程分配现有kill-on-close Job成功才communicate工作输入。读取现有Job句柄的空树统计及真实退出码，不凭PID重找。超时终止Job；直接进程结束但后代尚在时终止并短时复核空树。不能证明时抛PreviewOwnershipUnknown，BaseException只清理不返回证明。返回证据目前仅在内存中，不修改预算，不自动恢复。

实际检查：首次5项中3 failed/2 passed，2.52秒，原因是测试写死累计进程数（实测普通3、含后代4），并非退出/空树断言失败。按diagnosing-bugs流程对照，虚拟环境3、基础Python2、虚拟环境-S仍3，确认启动器影响统计；未声称识别所有附属进程。改为合理数量下界，严格保留空树和退出码要求。重跑5 passed/2.50秒，Ruff通过。覆盖0/7退出、超时、分配失败不释放输入、直接进程成功后清理后代；全为真实微小本机Python进程，无模型训练。

边界：新封装尚未替换isolated_anomaly_preview的subprocess.run；未保存持久退出证据，未开放started预检重启回收。下一批接入请求绑定和持久证据，并检查异常时预算不能因普通异常被错误释放。宿主强杀/断电、跨实例所有权、启动前未知窗口仍未验证。无GPU、压力、部署、依赖变更、commit/push。

## 2026-10-08 OPT-01h-67：预检持久状态校验收敛

修改dsnnml/service/anomaly_preview_budget.py、tests/service/test_anomaly_preview_gate.py及三基线、Transformer指南、两记录。新增共享active校验：精确字段集、合法operation/source标识、有限非负prior、0<reserved<=45、预留计费等式与总额上限；门禁要求精确字段及schema1.0。预算total必须为1至3600的有限非布尔数。启动、关闭、结算均使用；不迁移或自动修复损坏记录。不改变正常预检/训练参数，也不禁止结算测得耗时超过预留额度，超额仍如实记账。

本批实际运行Python3.8无训练真实SQLite测试49 passed/9.27秒（门禁29、预算13、重试预留3、重启CAS4），Ruff通过。新增7种损坏×3入口：未知schema、额外门禁字段、布尔总额、缺总额、计费不符、超范围预留、非法来源；每项拒绝后完整记录不变。未运行模型训练、隔离子进程、GPU、压力、部署或commit/push。

风险与未验证项：损坏/非规范记录现在更严格拒绝；本批不是已启动预检停止证明。下一步为隔离预检补充持久退出证据与监督，随后才评估started遗留占用的安全协调。跨实例所有权、未知spawn、真实宿主强杀及断电一致性仍未完成。

## 2026-10-08 OPT-01h-66：未启动预检重启协调

修改 anomaly_preview_budget.py、job_manager.py、test_anomaly_preview_gate.py，以及三份基线、Transformer指南和两份记录。reconcile_pending_preview仅接受failed根Run、无恢复执行占用及pending门禁；事务对完整观测记录再次比较，验证预留字段与计费等式后关闭。active清空，但全部预留额度保留；last.elapsed_seconds是保守扣费量，不是实测耗时。根Run保持failed，不自动重训。

上一执行批次实际检查：门禁8项、预算13项、重试预留3项、重启CAS4项，共28 passed/7.03秒；Ruff通过。全部无训练、无子进程的真实SQLite检查。覆盖pending关闭、started/缺门禁/篡改拒绝、迟到启动拒绝、重复扫描无变化及并发完整记录变化拒绝。本次续接核对源码并补齐记录，未将历史结果表述为重新运行。

尚未验证或实现：已启动预检持久进程停止证据、跨实例所有权、宿主强杀/断电、未知spawn；不按超时猜测解锁。下一步补齐损坏预算与门禁输入的拒绝边界，再推进已启动隔离预检监督。无GPU、压力、部署、依赖升级、迁库、commit/push。

## 2026-10-08 OPT-01h-65：预检持久启动许可与未启动关闭

新增根Run字段transformer_search_preview_gate（独立于恢复worker门禁），reserve_preview_budget同事务记录schema1.0/operation_id/pending。transition_preview_start验证当前active与reservation、门禁operation/schema匹配，BEGIN IMMEDIATE竞争pending→started或closed_without_start；后者清active、last.failed并保留原charged_seconds全额、elapsed标为reserved_seconds的保守消耗，不假称实测耗时或退还未证实额度。started不得按未启动关闭，迟到启动拒绝。

isolated_anomaly_preview在读取权威与构造子请求前取得started许可，后续快照因此含正确门禁；未取得许可不进入subprocess。正常settle_preview_budget核对pending/started对应操作，再将门禁改settled；pending允许用于启动前参数/忙碌等普通失败的计时结算。预算结果前后权威比较同时排除由本操作已知改变的预算与门禁字段，其余字段仍精确比较。ProductionOrderRepository普通upsert保护该字段不被陈旧状态擦除。旧预留缺门禁不猜测补齐，保守拒绝，不迁移旧记录。

新增test_anomaly_preview_gate.py无训练真实SQLite检查：未启动关闭后重开仓储/陈旧upsert仍不能启动、费用保留；已started关闭拒绝且记录不变；双线程启动/关闭恰一方成功。连预算中断/失败/超支和重试预留共19 passed/5.42秒。再执行真实公开HTTP坏checkpoint预检拒绝→同key恢复成功/幂等：来源1epoch+恢复1epoch、1 passed/19.79秒。Ruff导入排序修正后通过。

修改preview_budget、isolated_preview、order_repository、新gate测试、三基线/两记录/Transformer指南。自动重启pending扫描尚未接，当前关闭原语仅内部可用且经测试；它不是已启动预检停止凭据。后续仍需已启动进程监督/持久退出证据、遗留协调、跨实例所有权、未知spawn及硬退出checkpoint续训。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-64：预检宿主中断的未知占用保护

审查isolated_anomaly_preview使用subprocess.run及外层budgeted_anomaly_preview发现，外层finally不区分普通错误和宿主控制流中断，会在未获得可用停止证明时结算预留。新增无训练/无子进程确定性注入：在持久预留已存在时分别抛SystemExit和KeyboardInterrupt，期望根账本完整保留。原实现实际2 failed/2.94秒，两例active被清空、预留额被减少，明确复现权限边界问题。

将外层finally改为except Exception的失败计时结算和else的成功计时结算；BaseException直接传播且不触碰账本，不将宿主中断当普通已收尾的预检失败。新增断言重开ProductionOrderRepository后再次预检拒绝，不靠in-memory锁保护未知操作。该保护可能留下需要后续证据协调的预留，这是有意的安全行为，不按经过时间退还预算或移除active。

实际完整预算/重试预留事务16 passed/4.67秒、Ruff通过，全部无模型训练和子进程启动；测试中断是注入，不是实际Ctrl-C/进程强杀。修改anomaly_preview_budget、preview_budget测试及三基线/两记录/Transformer指南。普通失败/超时现有结算检查仍通过，但不将本批当进程树全平台监督完成。预检子进程持久启动/退出凭据、宿主死后遗留协调、跨实例独占、未知spawn与硬退出checkpoint续训仍未完成，继续主线。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-63：新训练根Run取消重启收尾

新增anomaly_restart_delivery.inspect_root_cancellation，只接受canceling、无source/恢复claim/预算/占用的根Run；沿既有root_execution+allow_canceling重建订单/CPU/磁盘/单根身份与上下文，完整观测Run必须一致。inspect_anomaly_cancellation验证请求摘要、计时、空受控进程树及回执，权威recheck与二次凭据相等后返回schema/receipt_sha256/elapsed上界。不把这是重试结算，不写根时间账本或授予续训。

JobManager重启在无来源canceling分支尝试核验，通过才附anomaly_search_root_cancellation审计并以canceled_exit_verified进入已有终态/隔离流程；完整expected快照仍为核验前的记录，由h62 CAS保障并发状态变化时无覆盖/隔离。缺失或损坏证据不标取消成功，沿既有保守failed收尾。取消原因保留；普通模型根记录无法通过Transformer HPO权威门禁。

新增test_anomaly_restart_root_cancel.py：真实公开新搜索受理，但worker被明确替换为仅等待取消/忽略取消的无训练探针。父监督完成实际协作退出或Windows Job强制终止（测试grace=.1秒）后，在_finalize_canceled入口SystemExit模拟终态前中断；根记录保持canceling。新manager对有效凭据恢复canceled、取消原因保留、无重试FIELD/EXECUTION_FIELD/settlement；删除本测试临时凭据或篡改request_sha256拒绝取消成功。重复协调不变/无future。

协作3项连CAS4项共7 passed/17.18秒；强制3项3 passed/15.81秒、3 deselected，Ruff通过，全批无模型训练。修改restart_delivery、job_manager、新root_cancel测试及三基线/两记录/Transformer指南。未强杀服务宿主或断电，不宣称任意孤儿进程停止证明；未知spawn、预检遗留、多实例运行所有权、硬退出checkpoint续训与全项目回归仍待。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-62：重启终态的完整快照比较写入

新增tests/service/test_restart_compare_and_set.py无训练复现：在真实JobManager读出running后、成功协调被拒绝前，另一持久写入将Run变成canceling/succeeded或同running但新增字段。原_recover_orphans用旧info无条件_persist，三个用例均把新记录覆盖failed，实际3 failed/3.27秒。

新增JobManager._persist_orphan：BEGIN IMMEDIATE内比较仓储完整Run与expected，不一致返回False且不写状态副本、不移动交付文件；一致才执行可选取消隔离、写Run和状态副本。_recover_orphans保存原始深拷贝快照；严格结算成功后把该已知结算结果显式纳入expected及info，不通过随意重读把并发外部更新当自己的状态。成功交付/未使用许可协调已经提交的结果也经完整快照比较后补状态副本，避免二次普通upsert覆盖新记录。普通_persist行为不改，仅抽出原有_write_status_snapshot共享写文件逻辑。

修复后原复现连重启门禁11 passed/5.02秒；再加磁盘副本精确保留、旧canceling观察不得触发quarantine的显式检查，联合真实exit7/协作取消/强制取消各凭据/结算窗口，16 passed/46.86秒，exit0。两批有重叠不相加，全部无模型训练。Ruff与限定diff检查通过。修改job_manager、新测试及三基线/两记录/Transformer指南。

此事务保护仓储竞争与隔离动作的前置条件；文件与SQLite仍非跨介质原子，状态副本提交失败/断电需另验。未宣称多实例并发worker所有权已解决，未修改活跃进程判定。根取消、未知spawn、预检遗留、宿主强杀、硬退出checkpoint续训与完整回归仍待。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-61：成功重启收尾再次中断

扩展tests/service/test_anomaly_restart_root.py为valid/corrupted/acceptance_interrupted/commit_interrupted，本轮仅运行后两项。每例公开单候选1epoch，在正常执行验收前中断得到真实成功节点交付；复用该交付调用reconcile_success，再分别在_apply_acceptance完成后、或_upsert_run已执行SQL但连接事务尚未提交时SystemExit注入二次中断。提交前用例明确确认card.json已经替换且acceptance passed，随后断言仓储完整Run仍精确等于running快照，验证SQLite回滚，不把文件写入视作成功提交。

两例均验证基础anomaly/card.json字节不变、临时.restart-card文件清理；恢复原函数后创建新manager，仍禁止新训练执行器，最终succeeded、card/Run/summary验收一致passed，重复协调无变化/无future、不创建子Run预算。中断模拟通过已关闭manager的同一无派发协调函数触发，再由真实新manager完成恢复；不在测试中杀死宿主。

实际2 passed/13.84秒、2 deselected，Ruff通过；每例1epoch、合计2epochs，无其他训练。修改root重启测试及三基线/两记录/Transformer指南，无运行实现变动。文件与SQLite不是跨介质单事务，SystemExit会执行finally和数据库回滚，与硬断电/os._exit不同，不宣称后两者已验证；进程强杀临时卡残留、多实例同时启动/并发取消、根取消收尾、未知spawn、预检遗留及硬退出checkpoint续训仍待。下一步核对并发状态改变时的终态写入保护及根取消生命周期。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-60：新训练根Run成功重启

anomaly_restart_delivery.reconcile_success扩展root_execution模式：running且无source的记录仅在独立Transformer+hpo原订单时进入，普通模型返回None；根记录出现恢复budget或owner拒绝，不混用子Run结算。复用既有root_execution严格单记录/attempt1/自根身份/CPU与订单磁盘快照检查，再成功停止/交付证据、整单验收、二次证据和事务权威核验。子Run仍要求恢复claim及node_started，成功结算逻辑不变。JobManager将成功协调尝试提升到running入口，之后才沿既有未启动/失败/取消分支。

新增test_anomaly_restart_root.py两个真实公开HTTP新单，各单候选1epoch，在节点成功后_apply_acceptance入口SystemExit注入中断。重启禁止execute_supervised_anomaly_new，正常交付成功且card/Run/summary验收一致passed；ONNX等长字节损坏则failed。两例都不出现FIELD/EXECUTION_FIELD/子Run结算，不凭根成功创建虚假恢复预算；重复协调无变更，无future。合成FPR lte1仅是验收接线。

实际两例连8门禁检查10 passed/15.53秒，另外已启动exit7失败重启4模式无训练回归4 passed/16.77秒（8 deselected）。Ruff与限定diff检查通过。修改restart_delivery、job_manager、新root测试及三基线/两记录/Transformer指南。未实现/验收取消中根Run的成功交付处理、验收过程中再次中断、模型卡替换后数据库提交失败、真实服务强杀/掉电、多实例运行所有权。未知spawn、预检遗留、硬退出checkpoint续训仍在计划。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-59：成功结算后窗口与真实ONNX损坏拒绝

扩展tests/service/test_anomaly_restart_success.py为before/settled/corrupted，本轮仅执行后两项。settled在真实成功节点之后执行原settle_recovery_exit事务，再SystemExit中断终态写入；重启后succeeded与acceptance passed，根完整记录严格等于中断前记录，证明不重复计时而不仅是占用为空。corrupted在未结算时中断，仅把测试临时ONNX改为等长不同字节；重启核验拒绝成功，Run failed、无成功结算，根预算和占用与中断前完整相等，证明大小一致不能绕过内容摘要。两例均禁止重启进入训练执行器，重复协调无变化/无future。

实际2 passed/31.16秒、1 deselected，Ruff通过。每例实际源1epoch+恢复1epoch，合计两个独立最小链，不追加原before用例训练。验收阈值FPR lte1仅用于合同接线，不是工程认证。修改上述测试及三基线/两记录/Transformer指南，无运行算法改动；测试损坏文件位于专属临时目录，不修改任何项目交付物或已有任务。

下一步扩展新训练根Run成功重启（当前只覆盖恢复子Run），并验收整单验收中断/文件替换后数据库提交失败/并发状态变化。宿主真实强杀、未知spawn、预检遗留与硬退出checkpoint续训仍未完成。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-58：恢复子Run成功交付的整单重启收尾

新增anomaly_restart_delivery.reconcile_success，仅running且有anomaly_search_recovery的Run可进入。重建服务权威上下文，完整Run观测一致，严格inspect_anomaly_delivery成功后settle_recovery_exit(succeeded)，再重建结算后的权威记录。以已核验基础卡创建独占临时卡，复用JobManager._apply_acceptance按原订单计算验收，不加载模型或训练；二次检查交付阶段/回执及谱系，SQLite BEGIN IMMEDIATE里_assert_authority成功后原子替换整单卡并_upsert_run写summary/acceptance/succeeded。临时卡finally清理；根card重定向拒绝。卡文件与SQLite不是跨介质单事务，提交失败时保留运行记录供后续协调，不宣称断电原子性。

JobManager重启在node_started+running时先尝试该路径；OSError/ValueError/OrderConflictError拒绝成功则沿既有失败/取消协调，不根据成功回执直接标整单成功。成功后不重新派发训练，也不清理本轮验收需要的epoch文件。取消中任务不进入成功路径。

新增test_anomaly_restart_success.py：公开新单实际1epoch失败、公开retry补1epoch成功节点交付后、结算前SystemExit注入中断，关闭原manager后重新create_app。重启禁止进入受监督训练执行器，验证最终succeeded、成功结算、根费用增加/占用释放，card/Run/summary验收结果一致，重复协调无变化/无future。显式false_positive_rate lte 1仅验证合成数据验收接线，非工程阈值。第一次测试误用<=被HTTP422校验拒绝（1 failed/3.99秒，无训练），改为接口规定lte后1 passed/17.75秒。

再运行无训练restart_stopped/restart_dispatch/delivery_evidence联合21 passed/51.01秒，Ruff和限定diff检查通过。修改新模块、job_manager、新成功重启测试及三基线/两记录/Transformer指南。未验证新训练根Run成功重启、成功结算后/验收中途/文件替换后中断、真实交付损坏整单拒绝、服务宿主强杀或掉电；未知spawn、预检遗留、硬退出续训仍待。无GPU/压力/部署/依赖升级/迁库/commit/push。下一批补这些成功收尾故障边界，不将本批首版当全部崩溃恢复完成。


## 2026-10-08 OPT-01h-57：成功交付证据与整单成功分离

检查发现成功监督回执绑定搜索进度/请求/实现与空进程树，但不单独绑定最终交付文件；成功阶段manifest另保存完整文件摘要与输出。因此新增anomaly_search_supervision.inspect_anomaly_delivery只读汇合两者：先严格inspect_anomaly_exit(succeeded)，要求既有stages目录、最多2MiB且无重复键manifest、execution_request_id一致；四个交付路径必须精确等于本Run的ONNX/原生快照/报告/基础卡位置，拒绝resolve重定向和单文件>512MiB。复用StageManifestStore恢复检查阶段/component/fingerprint/status/cache_reusable及逐文件摘要，要求summary对象；末尾再次比较manifest原字节与监督回执。返回结果与stage_sha256，但run_success_authorized固定false，不改变Run或预算。

新增test_anomaly_delivery_evidence.py：真实受控Windows worker生成明确非模型的合成交付字节与合成completed journal，由真实父监督和StageManifestStore封存。验证只读返回以及请求ID、阶段状态、执行fingerprint、路径字典、同长度模型字节篡改拒绝，恢复测试字节后仍通过且manifest不改。实际1 passed/4.84秒、Ruff通过，无模型训练或ONNX有效性声明。修改supervision、新测试及三基线/两记录/Transformer指南。

此为成功重启路径的证据层，不是完成整个成功协调：尚未接入JobManager、整单acceptance重放和CAS终态提交；还需真实训练交付验收，以及成功回执已生成但阶段记录未完成的窗口。不会因为只读核验通过就直接succeeded或重新训练。未知spawn、预检遗留与宿主强杀仍待。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-56：结算后、终态前的精确中断窗口

扩展test_anomaly_restart_stopped.py新增settled_missing：保留真实settle_recovery_exit引用，在受控exit7/协作取消/强制取消worker退出、监督证据形成后，先执行真实SQLite结算事务，再抛SystemExit阻断JobManager终态写入。验证旧Run仍running或canceling，但根占用已经释放；仅删除本测试临时停止凭据，再创建新manager。新终态为failed/canceled，根完整记录与中断前committed_root精确相同，子Run结算与原committed_run精确相同。重复协调仍无状态/计时变化。未结算缺凭据的既有参数保留，与已提交结算的权限边界区分。

本轮仅选settled_missing三项，实际3 passed/14.12秒、9 deselected；Ruff通过，无模型训练，无运行代码变动。修改restart_stopped测试及三基线/两记录/Transformer指南。注入的是线程控制流中断，不是宿主强杀或系统掉电；临时凭据删除仅在测试目录中，不影响可恢复的业务证据。

只读检查确认成功分支在节点返回后还调用_apply_acceptance并写summary/acceptance/status，因此节点成功凭据或结算不能直接等同整单成功。下一批须对齐持久交付摘要、制品完整性、验收重放与终态事务，避免跳过整单验收；当前成功重启协调、未知spawn、预检遗留占用、异常checkpoint续训和真实宿主故障验收仍未完成。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-55：取消停止凭据的重启终态恢复

JobManager._recover_orphans对node_started选择取消结算的依据是已有canceled结算记录或取消凭据文件存在；此选择只决定校验入口，不授予释放。仍调用settle_recovery_exit(outcome=canceled)完成请求/谱系/claim/预算/空进程树和凭据校验，只有成功返回才设置canceled_exit_verified。已证实取消的Run恢复canceled、error=None、cancel_safe_point=service_restart_verified_exit，取消原因保留，沿用交付物隔离；失败/无证据情形仍保守处理且不释放根占用。

扩展test_anomaly_restart_stopped.py：crash/cancel/forced三模式×valid/missing/tampered三凭据。协作worker检查取消令牌，强制worker忽略取消且测试专用grace=.1秒，由真实Windows Job终止；父监督记录完成后SystemExit注入结算前控制流中断，旧Run保留running或canceling，关闭manager后创建新manager。有效取消凭据结算canceled、原因和safe_point保留、预算增加/占用释放；缺失/active_processes=1拒绝结算、保持预算和占用；重复协调无副作用。删除仅涉及测试临时凭据，不触碰项目/生产证据。

实际9 passed/36.95秒，Ruff通过；无模型训练。修改job_manager及restart_stopped测试、三基线/两记录/Transformer指南。本批不等同真实宿主强杀验收，也未验证结算已提交后终态前中断（虽读取已有结算的路径已接）、成功交付重启收尾、未知spawn或预检子进程遗留占用。下一步补结算后窗口与成功交付完整性，再审剩余生命周期。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-54：停止凭据已落盘、结算未完成的重启窗口

JobManager._recover_orphans在未消费许可协调未处理且门禁node_started时，尝试已有settle_recovery_exit(outcome=failed)。仍由该函数重建当前运行/取消中Run与失败来源谱系、绑定请求/完整根claim及preview_budget、验证监督失败凭据和进程树为空、两次检查凭据及事务权威，再原子累计时间/清根占用/写子Run结算。重启本身、failed状态或经过时间都不代替凭据。校验异常记录内部告警后沿既有孤儿failed收尾，根占用保留；不因此授予checkpoint恢复资格。

新增test_anomaly_restart_stopped.py三场景，每例真实受控Windows Job worker主动exit7，无模型训练；父监督已确认退出并写停止凭据后，测试以SystemExit中断结算控制流，保留running持久状态，再正常关闭旧manager并创建新manager。此为精确窗口注入，不声称实际杀死服务宿主。有效凭据重启后failed结算存在、费用增加、占用释放；仅删除测试临时凭据或篡改active_processes=1时无结算、费用/占用保持。重复recover_orphans后根/子记录不变，无新future。

实际连h53重启事务专项11 passed/15.66秒，Ruff通过；Python3.8沙箱外独立短临时目录。不读取生产任务或启动训练。修改job_manager、新restart_stopped测试、三状态基线/两记录/Transformer指南。未验证正常成功响应的重启交付收尾、取消凭据重启收尾、终态后人工补回凭据、预检子进程遗留占用、未知spawn或真实宿主强杀，均保留待办；异常退出checkpoint续训仍不开放。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-53：重启关闭未消费节点许可

新增anomaly_search_dispatch.reconcile_unstarted：BEGIN IMMEDIATE中比较完整观测Run与当前记录，仅anomaly_search_recovery且schema1.0、pending/started门禁、pending/running/canceling状态可进入；根claim及preview_budget必须精确匹配。单事务清除根执行占用、保留预算、门禁closed_before_node并记录service_restart、Run标failed。并发迟到worker只能与关闭操作二者一胜，不以宿主死亡、时间或终态推断未启动。node_started、来源状态变化、根claim/预算变化不释放。

JobManager._recover_orphans先尝试此事务，成功后写状态副本；其余仍走既有孤儿标记而不借此解除占用。修正其docstring中把新manager启动等同旧worker已停止的表述。新增test_anomaly_restart_dispatch：真实构造manager，验证pending/started/canceling闭合，node_started保留，费用无变化，无future/结算伪造且迟到许可拒绝；另外完整快照、根owner、预算各篡改后事务无副作用。补真实SQLite双线程reconcile与节点start竞争单一胜者、状态/根占用一致。

实际无训练联合15 passed/6.63秒；新增竞争后重启专项8 passed/4.50秒，存在重叠不相加。Ruff通过。Python3.8、独立短临时目录沙箱外。修改dispatch、job_manager、新restart测试及三基线/两记录/Transformer指南。没有故障强杀真实宿主或训练进程，本验收是可控持久状态重建与事务竞争，不冒充OS宿主崩溃验收。已启动停止凭据结算/缺失凭据、预检进程遗留占用、未知spawn以及异常退出后checkpoint续训仍待。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-52：外层准备失败的持久许可收尾

使用diagnosing-bugs技能构建真实JobManager+SQLite、合成来源预检证据的无训练复现。既有observer.restore失败通过，新增NodeProcessExecutor构造抛OSError后，Run已failed但gate仍started，断言closed_before_node失败：1 failed/1 passed，3.58秒。技能要求的假设对照为清理分支遗漏、事务拒绝、后续持久化覆盖；同一事务在observer路径成功，外层构造位于execute_supervised_anomaly_recovery的try之前且JobManager普通失败分支未关闭许可，支持第一项。

在JobManager._run非取消失败收尾中，仅对anomaly_search_recovery调用transition_node_start(start=False)，再持久化failed。事务仍要求运行态、匹配根claim与预算、门禁pending/started；node_started不释放，不以失败或超时替代监督停止证据。清理异常只记录日志，原执行错误仍写入Run；不退款、不生成退出/恢复凭据。现有仓储保护确保陈旧info不能覆盖已关闭门禁。

扩展test_anomaly_prelaunch_failure四类：observer失败、executor构造失败、先消费node_started后失败、清理事务故障。逐项验证原错误、预算不变、无训练目录/伪造停止凭据/结算，前两类释放并拒绝迟到启动，后两类保留占用。联合真实SQLite启动竞争4项及结算异常保留2项，实际10 passed/5.43秒，Ruff通过，全批无训练/worker训练进程；未添加临时debug日志。修改job_manager、prelaunch测试及三状态基线/两记录/Transformer指南。预防措施是所有外层失败统一经过持久启动许可收尾，而不是依赖executor内部异常覆盖。

未解决：node_started后的spawn未知结果、宿主崩溃/重启协调、缺失或被破坏仓储证据、异常硬退出checkpoint续训。保守保留占用的这些情况不能宣称自动恢复完成。无GPU/压力/部署/依赖升级/迁库/commit/push。下一步核对这些剩余生命周期的可证明停止条件与协调接口。


## 2026-10-08 OPT-01h-51：完整自定义定义的公开多段恢复

参数化tests/service/test_anomaly_public_recovery_chain.py为preset/custom-definition，本轮仅执行custom-definition。使用显式完整component_definition候选，删除配方顶层结构字段；真实公开新单和两次retry，来源1epoch失败，第一次恢复补1epoch后发布失败，第二次恢复禁止Adam.step，完成候选直接复用交付。验证最终候选完整定义及摘要等于原始定义，原生交付快照config.component_definition也一致；同时保留根/直接来源/attempt、失败无最终ONNX、各次结算与根占用释放、累计计时递增、同来源幂等重放不再次派发/计时断言。

实际1 passed/28.15秒，Python3.8、Windows受控CPU、独立短临时目录沙箱外；Ruff导入排序修正后通过。总训练2epochs，最后一段零优化更新，不重复preset用例。修改测试及三基线/两记录/Transformer指南，无运行算法变更。未声明多自定义候选中途跨候选恢复、任意架构/平台或GPU完整验收。

同步只读审查确认：execute_supervised_anomaly_recovery中的authority重建、预算检查和executor构造位于try之前；JobManager通用异常分支直接写failed，不像取消收尾调用transition_node_start(start=False)。因此外层准备失败可能留下started但未获得node_started许可的根占用。下一批先以无训练故障注入复现，再用持久门禁作释放依据；不得直接按failed状态释放已获得节点许可的占用。未知spawn/宿主崩溃需独立证据，仍未完成。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-50：公开自定义候选交付身份与数值对照

补强tests/service/test_anomaly_search_public_submit.py的custom-definitions分支。真实公开新单两个候选各1epoch后，以Run hpo.selected_trial选择完整定义，验证交付原生快照config.component_definition完全一致，交付模型卡training.hpo与Run报告一致。严格加载快照权重及实际结构，沿快照训练归一化计算PyTorch整窗异常分数；真实ONNX Runtime CPU对batch=1和3推理，输出shape为(count,2)，分数rtol/atol均2e-5，二值标签同时满足PyTorch分数阈值与ONNX分数阈值判断。验证的是公开交付物，而不是另建未经交付的演示模型。

实际1 passed/7.69秒，1条PyTorch norm_first导致nested tensor快路径关闭的UserWarning，未隐藏；不把该告警视为数值错误或宣称性能验收。Ruff首次导入排序修正后通过。新增两候选各1epoch以运行补强断言；无其他训练、GPU、压力、部署、依赖升级、迁库或提交推送。修改测试、三状态基线/两记录/Transformer指南。未验证所有架构/数据尺寸/ONNX供应商；自定义候选失败恢复、异常硬退出checkpoint续训与宿主崩溃占用协调仍待。下一步自定义候选恢复全链及未启动异常占用窗口审计。


## 2026-10-08 OPT-01h-49：公开三Run受控失败恢复

新增tests/service/test_anomaly_public_recovery_chain.py，复用既有picklable故障worker，但全部订单及重试通过TestClient调用公开API。真实源训练1epoch后报错，第一次retry补剩余1epoch后注入_publish失败，验证failed及无最终ONNX、失败结算；第二次以失败子Run为来源retry，worker禁止torch.optim.Adam.step，验证verify_completed动作、succeeded和ONNX存在。逐次检查source/root/attempt、根预算active与执行占用为空、同源同key重放同Run且费用不变/无future。两个来源使用相同文本key仍各自独立，不混淆幂等作用域。

实际1 passed/28.13秒，Ruff通过，Python3.8沙箱外独立短临时目录。总训练2epochs，第二次恢复零优化步；延长90秒仅是累计墙钟预算。修改新增测试、三基线/两记录/Transformer指南。未改变运行实现，不把正常报告交付失败等同于硬退出恢复。未验自定义架构恢复、导出数值对照、未知spawn或宿主崩溃协调。无GPU/压力/部署/依赖升级/迁库/commit/push。下一步核对公开自定义候选交付身份与数值一致性。


## 2026-10-08 OPT-01h-48：完整自定义架构候选公开新训练验收

扩展tests/service/test_anomaly_search_public_submit.py现有公开链为preset/custom-definitions两模式。本轮仅执行custom-definitions：基础定义d_model=8与新component_id的d_model=16完整定义，移除顶层STRUCTURAL_FIELDS；显式CPU/五数组合同/摘要/幂等键，两个候选各训练1epoch。真实图production_ready、retry conditional及恢复粒度、POST新单202、Run succeeded、reserved_epochs=2和ONNX文件存在均通过。两候选记录中definition_sha256与输入一致，结构字段不被展平成参数；请求对象不变、同key重放同Run且仓储记录不变。

实际1 passed/7.89秒（Python3.8、Windows受控节点进程、独立短临时目录沙箱外）。Ruff首次报导入排序，自动修正后通过。不重复执行preset训练或上批训练，不把历史结果计入本批。仅测试和三基线/两记录/Transformer指南修改，无算法实现变更。未做导出模型额外ONNX Runtime数值对照、自定义候选恢复或多段公开HTTP重试；这些不因新训练通过而自动标记完成。未运行GPU/压力/部署/依赖升级/迁库/commit/push。下一步多段来源链公开恢复、导出身份与数值对照，未知进程占用/宿主协调保留。


## 2026-10-08 OPT-01h-47：共享checkpoint实现的CNN恢复身份覆盖

检查h38共享长路径修复时发现，Transformer身份已包含_paths.py，但cnn_search_resume.search_identity未纳入_paths.py、training/resume_checkpoint.py和service/checkpoint_integrity.py。这些文件改变checkpoint IO与校验语义，仅固定调用方代码不足以发现变化。本批把三文件纳入CNN搜索implementation摘要，parallel_search_identity通过已有复用同步继承，不改训练参数、优化器或执行路线。

新增tests/service/test_cnn_search_implementation_identity.py：串行/并行身份各验证三依赖真实SHA；只通过monkeypatch模拟read_bytes变化，确认唯一对应摘要变化，其他身份字段保持一致。不编辑实现文件来模拟篡改、不运行Trainer或worker。联合既有并行恢复规划5项、字节证据33项，实际44 passed/3.73秒（Python3.8，独立短临时目录沙箱外）；Ruff通过。

修改dsnnml/service/cnn_search_resume.py、新身份测试、三状态基线与本记录/回流对照。风险明确：旧搜索记录缺少新增依赖摘要或实现已变化时，原有严格身份比较会拒绝跨版本续训；不重写历史身份，也不把拒绝静默回退为新训练。此为恢复安全边界收敛，不宣称所有模型的传递依赖审计已完成。未执行模型训练、GPU、压力、部署、依赖升级、迁库、commit/push。下一步继续Transformer公开自定义完整架构候选与多段来源链HTTP验收，未知进程/宿主崩溃协调仍待。


## 2026-10-08 OPT-01h-46：失败数值预检的公开预算与幂等边界

扩展 tests/service/test_anomaly_search_public_retry.py，在真实受监督来源训练1epoch失败后，仅篡改该测试临时checkpoint字节。实际隔离预检拒绝为409 HPO_RECOVERY_NOT_READY；验证last.outcome=failed、elapsed_seconds>0、累计耗时>0、active与根执行占用均为空，预期子Run不存在且无future。finally恢复原字节后使用完全相同请求成功预留，idempotent_replay=false，补剩余1epoch成功，累计耗时大于失败预检后值；既有重放与reason冲突检查保留。

本批不改运行实现，复用已有预检finally结算与预留边界。实际CPU专项1 passed/19.74秒，Ruff通过；总计来源1epoch+恢复1epoch，失败预检不做优化步骤。此结果来自本轮连续开发实际执行，不是历史交接验收。修改上述测试、三状态基线、本记录/回流对照及Transformer指南。无GPU、压力、部署、依赖升级、迁库或提交推送。未验证公开自定义架构候选、多次HTTP来源链、硬退出checkpoint恢复与宿主崩溃协调，继续列入计划。


## 2026-10-08 OPT-01h-45：公开受控失败搜索恢复

衔接h44四基线/AGENTS无匹配。JobManager.retry在识别独立Transformer+hpo后走已有受锁lifecycle.retry，避免普通重试路径绕过预算/监督证据。复用budgeted_anomaly_preview、reserve_retry、节点启动门禁及受监督恢复/结算；已有key直接返回既有Run，不再次预检。OrderConflictError保留409；配置/文件/数值/超时错误转为不泄露本地路径的HPO_RECOVERY_NOT_READY，原因链仍在内部保留。

只读retry/validate不改为隐式收费：继续eligible=false/checkpoint not_evaluated，原因码改TRANSFORMER_SEARCH_SUBMISSION_RECHECK_REQUIRED，明确不等于已确定不可恢复；实际POST /retry才加载数值并累计预检时间。图级retry改conditional、恢复粒度completed_candidate/candidate_epoch，明确Windows/CPU、受监督失败来源、完整checkpoint/Adam/RNG/数据/身份、预算和占用要求。仅停止凭据、取消/成功来源、坏/缺checkpoint或未知占用不能自动续训。组件Schema/中文目录/自定义能力说明与README同步。

新增真实TestClient全链：POST新单，两epoch目标在第1epoch保存后明确注入失败；恢复原节点函数后只读validate不改账本，POST retry运行真实隔离数值预检与补剩余1epoch，最终ONNX/succeeded/结算根释放。再次相同key返回同Run/idempotent_replay=true且根账本完全相等，同key改reason返回409且预算不变。该测试实际总训练2epochs，未用mock替代预检/恢复。连六种只读诊断7 passed/23.37秒。

再补六种fixture无有效恢复证据的公开提交拒绝（状态/占用/预算场景），409 HPO_RECOVERY_NOT_READY、无路径泄露、无future且根记录不变；连既有图配置4项共10 passed/8.53秒，有重叠不相加。Ruff通过。后批无训练，全部沙箱外独立短临时目录。未做GPU/压力/部署/依赖升级/迁库/commit/push。

修改job_manager、anomaly_retry_report、anomaly_search_lifecycle、app、domain/anomaly_search/component_registry/training_capabilities/recovery_capabilities、新public_retry测试、public_submit和retry_report测试、README及三基线/两记录/指南。仍待：公开自定义完整架构候选全链、多次来源链HTTP专项、数值预检失败后的收费HTTP专项、异常退出后checkpoint恢复、spawn未知状态/宿主崩溃协调与非Windows。公共首版开放不意味着这些项完成。


## 2026-10-08 OPT-01h-44：公开有限搜索新训练

衔接h43四基线/AGENTS无匹配。JobManager.submit_production_order检测Transformer+hpo后进入同一受锁lifecycle.submit，不使用普通训练默认runner绕过搜索预检。显式CPU与内外交付选项一致；lifecycle允许空内部选项或HTTP补齐的默认onnx_simplify=true/fmu_readiness_check=true，保留原订单选项进request fingerprint/initial Run，不静默删除字段；非默认覆盖拒绝。

require_public_search_ready新增new_training模式，仅单节点staged合法候选可通过；公开图校验另检查实际manager运行配置。通用重试_prepare_retry仍用默认关闭模式，不能借新训练开放绕过来源权威/费用检查。组件hpo Schema/中文说明、自定义架构hpo_supported及training/recovery图声明同步：新训练可用，搜索retry unsupported、恢复粒度空，不套用普通Transformer epoch/batch能力。只读retry诊断明确新训练已开放，公开恢复未开放。

新增真实HTTP验收：五数组+checksum+idempotency_key，图production_ready且retry unsupported，POST /production-orders 202后等待真实future，两候选各1epoch（共2epochs CPU）选优/ONNX/succeeded，再同key提交同Run且仓储状态不变。连图门禁/运行配置/只读诊断18 passed/14.15秒。另五类缺项（幂等键、五数组合同、摘要、validation、非默认交付选项）真实HTTP422，无订单/Run且pool禁止入队，5 passed/6.25秒，无训练。Ruff通过。合成validation独立生成，不把合成数据或数值不同当业务数据独立证明。

修改domain/anomaly_search、component_registry、training_capabilities、recovery_capabilities；service/app、job_manager、anomaly_search_lifecycle、anomaly_retry_report；public gate测试、新public submit测试；README/三基线/两记录/指南。其他固定模型训练路径不改。当前未专项HTTP自定义完整架构候选搜索、非Windows（明确拒绝）或GPU；仅当前受控范围，不宣称全平台HPO。

下一步公开失败重试与收费数值预检合同、未知spawn/宿主崩溃占用协调及更完整HTTP恢复链。已确认的后续目标保留，停止凭据只允许结算不自动授予续训。无依赖升级/迁库/GPU/压力/部署/commit/push。


## 2026-10-08 OPT-01h-43：受理前运行配置门禁

衔接h42四基线/AGENTS无匹配。检查发现lifecycle原先只isinstance DefaultJobRunner+thread+CPU，未核实_enable_node_processes和实际NodeExecutorPolicy；关闭节点隔离、当前节点inline或移出process_components仍可进入数据预检/写订单/收费恢复，之后才失败。新增require_runtime集中验证，使用type精确限定当前已验收实现；Windows是现有退出证据使用owned Job的明确平台限制，不把POSIX进程退出或未知子类当等价证明。

submit首先检查基础配置，解析独立配方后按真实node_id检查策略，早于Graph/data preflight与reserve；retry基础检查及读取配方后节点检查均在reserve_anomaly_retry（收费预检/事务预留）前。当前节点显式node_process可用，无关节点inline不误拒。仍由实际执行器创建Job并确认退出，不将静态配置通过当未来启动/资源容量保证。不安装依赖或变更系统。

新增test_anomaly_runtime_admission.py六种拒绝配置（非Windows、禁隔离、process管理器、当前节点inline、无组件进程支持、未验证runner子类），同例检查新单与重试均不进入pool或恢复preview、来源仓储不变；另无关节点覆盖通过。平台是模拟配置测试，不声称在Linux运行过真实训练。連真实准备失败/HTTP只读诊断共14 passed/8.75秒，Ruff通过；逐项无Trainer.fit，无节点训练进程。

修改lifecycle、新测试与三基线/两记录/指南。公开执行门禁仍未解除；下一步公开受理接口/能力一致性和剩余生命周期协调。非Windows监督、外层process管理器、GPU及任意runner扩展仍在演进计划，不因当前拒绝而删除。没有GPU/压力/部署/迁库/依赖升级/commit/push。


## 2026-10-08 OPT-01h-42：公开重试预检的搜索状态诊断

衔接h41四基线与AGENTS检索无匹配。原公开重试预检对Transformer搜索只落通用配置错误，不能指导外部团队区分预算与占用。本批新增anomaly_retry_report.retry_report，在JobManager.validate_retry既有锁内识别独立Transformer+hpo；非该配方返回None沿用原路径。读取来源/根订单/根账本，不加载checkpoint、不运行数值预检、不扣账/预留/训练；前后重读变化则清已查项并报告OBSERVATION_CHANGED。

保持既有RetryValidation响应结构，eligible始终false、checkpoint_eligibility=not_evaluated。稳定原因码包含JOB_NOT_RETRYABLE、TRANSFORMER_SEARCH_ROOT_UNAVAILABLE、TRANSFORMER_SEARCH_EXECUTION_RESERVED、TRANSFORMER_SEARCH_PREVIEW_RESERVED、TRANSFORMER_SEARCH_BUDGET_INVALID、TRANSFORMER_SEARCH_BUDGET_EXHAUSTED、TRANSFORMER_SEARCH_PUBLIC_ADMISSION_CLOSED、TRANSFORMER_SEARCH_OBSERVATION_CHANGED。checked仅描述账本观察，不把仓储字段或终态当真实退出证据，pending仍列权威/空树/checkpoint/数值/执行复核。

新增六种真实TestClient场景（失败/取消/执行占用/预检占用/耗尽/非法预算），来源与预算为明确构造的fixture，验证200中文原因、eligible=false、无路径回显、前后仓储记录不变、pool禁止submit及无future。连既有公开门禁共10 passed/8.22秒，Ruff通过，无模型训练。未独立验证根记录丢失/并发改变分支，尚不宣称全部诊断分支验收。

修改新anomaly_retry_report.py、job_manager.py、schemas.py的checked中文说明、新test_anomaly_retry_report.py及三基线/两记录/指南。公开训练和retry提交仍拒绝，不把只读诊断发布当公开执行开放。下一步补诊断边界与公共首版准入接线所需的生命周期项；宿主崩溃/未知spawn与异常checkpoint恢复仍在计划，不因首版边界删除。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-41：监督器准备失败的未启动释放

衔接h40四基线/AGENTS无匹配。检查发现CancellationRequested已尝试关闭未取得的节点许可，但NodeExecutionError只尝试退出结算：例如observer.restore报错发生在Process创建前，没有退出凭据，本可安全关闭却永久保留。anomaly_search_admission统一两类错误：先transition_node_start(start=False)，仅门禁pending/started且根claim/预算/Run符合时原子关闭；node_started及其他已关闭状态返回False，仍按原失败/取消监督结算，不绕过证据。

新增test_anomaly_prelaunch_failure.py通过真实JobManager/DefaultRunner/NodeProcessExecutor，在StageManifestStore.restore明确注入OSError（来源预检fixture注入，非训练证据），future实际完成后验证failed及原错误、closed_before_node、根占用空、预算不变、没有子结算/停止凭据/搜索目录、迟到节点许可拒绝。其余流程未mock，不会创建训练进程。

实际检查：新准备失败1项+h39原错误保留2项+派发门禁4项，共7 passed/4.48秒；Ruff通过；经批准沙箱外独立短临时目录，无Trainer.fit/GPU/压力/部署/依赖升级/迁库/commit/push。修改admission、新测试及三基线/两记录/指南。

限制：仅保证进入监督器准备阶段、尚未消耗节点许可的错误；许可事务提交后process.start失败仍保留占用，不能将pid缺失视为跨进程未启动证明。更早runner/权威准备错误的统一协调、宿主崩溃、异常退出checkpoint恢复及公开API仍待。下一步先明确公共首版的已验证平台/失败恢复语义并补剩余入口，不把未实现的恢复能力在文档中删掉。


## 2026-10-08 OPT-01h-40：超时和异常退出的停止结算证据

衔接h39四基线/AGENTS无匹配。anomaly_search_supervision新增record/inspect_anomaly_stopped_failure：独立supervised-anomaly-stopped.json，严格字段/schema/kind、CPU组件、请求sha、有限父计时、实际exitcode及空Windows Job，独占fsync写/有界重复读、recovery_authorized=false。没有checkpoint/进度也可证明已停止，不能推定训练可恢复。

node_worker异常出口在必要的terminate_process_tree之后、关闭Job句柄之前观测本次所属Job；仅Transformer+hpo、非CancellationRequested、没有原完整supervised-exit.json时保存停止凭据。观测失败只记日志，仍保留占用。原有完整报告失败/成功和取消凭据路径不替换。anomaly_preview_budget仅outcome=failed且停止凭据存在时调用严格检查，继承已有根claim费用并加父监督用时，仍在权威检查与原子事务后释放。inspect_anomaly_failure保持原合同，不能把此凭据用为续训授权。

新增test_anomaly_stopped_settlement.py：真实JobManager/DefaultRunner/Windows受控worker分别os._exit(7)或sleep20触发测试限定7秒超时，确认探针实际开始、Run failed、原退出/超时错误保留、结算failed、预算增加、根释放。临时SQLite来源预检是明确注入的fixture，不训练模型。重建来源请求后检查停止凭据、非空树篡改拒绝、既有失败续训证据入口拒绝。连h39异常传播与结算回滚共6 passed/15.35秒；Ruff修正2项导入格式后通过。进程已终止且future完成，不靠状态文件猜测存活。

修改anomaly_search_supervision.py、node_worker.py、anomaly_preview_budget.py、新测试和三基线/两记录/指南。无Trainer.fit/GPU/压力/部署/依赖升级/迁库/commit/push。未完成：宿主崩溃后协调、取得许可后spawn失败、异常退出后的checkpoint恢复（本批仅停止结算）、非Windows、公开API/能力声明。下一步继续这些生命周期与公开准入缺口，不将停止凭据当全部恢复能力。


## 2026-10-08 OPT-01h-39：保留原始执行错误与结算失败证据

衔接h38四基线与AGENTS检索（无匹配）。此前实际长路径失败中，NodeExecutionError被settle_recovery_exit缺少supervised-request.json的FileNotFoundError覆盖，Run.error仅剩后者。本批新增test_anomaly_settlement_errors.py，以真实临时SQLite预留和明确注入的执行器/权威/结算异常复现；失败和取消两例均先失败（2 failed/3.29秒），证明原异常类型丢失，不声称这些mock为真实退出证据。

anomaly_search_admission合并CancellationRequested/NodeExecutionError处理，结算或未启动门禁关闭失败时记录日志并raise original from settlement_error。兼容Python3.8，不用add_note；保留原对象、类型和消息，让原执行原因继续作为主错误。成功执行后的结算失败仍直接失败，不返回成功。没有忽略结算错误或额外释放占用，也没有把异常链当恢复授权。结算信息目前在原因链/服务日志，尚未新增公共结构化Run诊断字段。

实际检查：新增两例断言原对象identity、secondary cause、日志及根Run/未结算子Run不变；连真实SQLite回滚两例、真实协作/强制取消两例，共6 passed/11.78秒。Ruff修正测试import顺序后通过。逐项确认无Trainer.fit，全批不训练模型；真实进程只运行取消探针。经批准在沙箱外新建短临时路径运行。

修改anomaly_search_admission.py、新test_anomaly_settlement_errors.py及三基线/两记录/指南。下一步超时/非取消硬退出的父监督停止凭据与费用结算，随后公开准入；spawn失败和宿主崩溃仍不得仅凭状态释放。本批没有宣称异常生命周期已全部完成。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-38：Windows长路径checkpoint导入与恢复

依diagnosing-bugs衔接h37，检查四基线/AGENTS无匹配/CONTEXT领域词汇。新增无训练最小复现test_anomaly_import_paths，目标>260字符且父目录已创建；_copy_verified的destination.open稳定报FileNotFoundError，1 failed/2.21秒。修复初步复制后1 passed/2.13秒，重跑原等长真实恢复链则继续暴露checkpoint_unreadable，1 failed/14.97秒，证明只修复制不足。

新增dsnnml/_paths.py的io_path/plain_path（本地盘与UNC转换），仅文件IO使用扩展路径，持久身份仍普通路径。cnn_search_evidence正则文件检查、checkpoint_integrity的manifest/代文件读取与真实resolve比较复用，既有大小/摘要/有限读取/不反序列化约束不减。RunCheckpointStore保存使用打开的文件流交torch.save，原子替换/hash/load/prune/clear使用IO路径；root及返回路径保持原有形式。Transformer实现身份加入_paths.py，避免新helper不计入恢复身份。

原长度联合检查62 passed/2 failed/19.74秒，其中原CPU来源1epoch→恢复1epoch全链已通过。两失败是测试按普通Path相等注入stat/open故障，扩展路径未命中；改为plain_path比较同一文件后，明确选择不调用Trainer.fit的长路径复制和save/load/prune/clear、CNN/Transformer字节证据、两项故障注入共47 passed/3.06秒，Ruff通过。未运行UNC网络或所有制品格式长路径，不能据此宣称整个服务任意长路径均已验证。尚需专项重定向/全平台验证。

执行偏差：中途误选择完整tests/training/test_resume_checkpoint.py，未事先逐项核实，其中test_trainer_restores_global_epoch_candidate_and_reports_actual_source含4epoch训练，超过既定每次2epoch预算。进程已结束，已向用户说明；不将这一批称无训练或追认授权。后续只运行逐项指定、确认无Trainer.fit的检查。没有GPU、压力、部署、依赖安装升级或commit/push。

修改_paths.py、cnn_search_evidence.py、checkpoint_integrity.py、resume_checkpoint.py、anomaly_search_import.py、anomaly_search_evidence.py、test_anomaly_import_paths.py、test_resume_checkpoint.py及三基线/两记录/指南。测试临时目录保留本轮证据，未删除用户文件。下一步原始节点错误被缺失结算凭据覆盖问题、超时/异常退出安全结算及公共准入，不能将本批视为主线完成。


## 2026-10-08 OPT-01h-37：调度后、节点启动前取消收敛

衔接h36四基线/AGENTS无匹配。使用codebase-design技能将数据库状态变更集中在anomaly_search_dispatch，通用NodeProcessExecutor只接受before_process_start回调。新增transition_node_start在BEGIN IMMEDIATE中校验Run/根claim/预算，将pending或started的运行中Run许可转node_started，或取消时转closed_before_node并释放根占用；并发一胜，node_started不可用未启动路径释放，旧status写回不能重开。

NodeProcessExecutor在process.start之前再次检查token并调用回调；Transformer恢复admission回调重核权威再取得许可。CancellationRequested在未取得节点许可时直接事务关闭，否则仍要求监督退出结算。JobManager取消终态收尾对搜索恢复执行同一关闭操作，覆盖调度started后、runner或准入检查中取消。普通模型无回调且无恢复claim，不访问此新门禁。若许可已提交但process.start抛错，仍保留占用，不能猜测没有进程；这一失败协调尚待。

测试：扩展真实Future取消测试到_invoke_runner入口，验证started→closed_before_node，保留费用、无搜索或虚构退出凭据；新增节点启动与关闭两线程竞争严格一胜、不可二次转换、旧状态保护。取消/门禁联合8 passed/12.39秒；新增竞争连既有事务4项通过。最小CPU来源1epoch失败→恢复补1epoch链在长临时目录失败（缺深层导入checkpoint），4 passed/1 failed/15.83秒；读取实际stage错误后，依diagnosing-bugs先仅缩短临时根路径，原链1 passed/15.70秒。支持路径长度假设，未根治或宣称长路径可用，记录待办。Ruff最终通过（1项导入格式已修正）。

修改anomaly_search_dispatch、node_worker、anomaly_search_admission、job_manager和两测试及三基线/两记录/指南。全部执行经批准沙箱外隔离临时目录，训练每次仍来源1epoch+恢复1epoch。未完成：长路径稳健性、许可取得后spawn失败、超时/原生硬退出结算、宿主崩溃与非Windows验证、公共API。下一步优先解决这些明确缺口，不将测试部分通过当整体完成。无GPU/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-36：Future运行与算法门禁启动的区分验收

衔接h35四基线与AGENTS检索（无匹配）。检查JobManager.cancel/_run和transition_dispatch，明确Future.running并不等于算法门禁started。已有实现对token在_run取得门禁前到达，会以canceled_before_start事务关闭pending门禁；此前只有future.cancel成功的排队取消和门禁事务竞争验收，未直接证明这一分支。

新增test_running_future_canceled_before_dispatch_cannot_start：使用真实单worker线程池、两个Event确定停在_run入口前，Future确认running；调用真实manager.cancel后确认future未取消、Run为canceling且根仍占用，再释放Event，让真实_run关闭门禁与完成终态。验证canceled/closed_without_start原因、预算不变、占用清空、没有搜索目录或虚构退出凭据、迟到start拒绝以及future/token清理。来源预检是明确注入的事务fixture，无模型训练或进程退出伪证。

实际测试：新增分支+既有排队取消+三个门禁测试5 passed/4.07秒，Ruff通过；沙箱外独立工作区临时目录，未修改权限。修改仅tests/service/test_anomaly_search_lifecycle.py及三基线/两记录/指南，生产代码复用现有实现，无重复开发。

仍待：_run已经将门禁置started后到节点监督器启动前的取消，当前不能依靠pending关闭路径释放；应增加独占执行者的未启动证明或调整启动状态边界，禁止直接按canceling/canceled释放。超时/非取消硬退出与服务重启协调也未完成。下一步修复started后的未启动窗口，再公共API；不将本批测试作为这些场景已完成的证据。无GPU/训练/压力/部署/依赖升级/迁库/commit/push。


## 2026-10-08 OPT-01h-35：强制取消的真实退出结算

衔接h34及四基线；AGENTS检索无匹配。检查发现node_worker取消宽限期结束会终止进程树，但Transformer无可用取消凭据，恢复根占用会保留。本批在已有terminate_process_tree之后、Job句柄关闭前，调用observe_owned_windows_job_exit；只有真实空树检查成功才写取消凭据，否则保留占用。anomaly_search_supervision新增forced参数及transformer_forced_cancellation_exit类型，保存并检验实际exitcode；协作类型仍要求exitcode=0。两类均recovery_authorized=false，不将取消来源开放恢复。

test_anomaly_search_cancellation参数化真实协作与忽略取消worker；强制案例仅在测试缩短cancel_grace_seconds至0.1秒，生产默认30秒不改。实际JobManager/DefaultRunner退出后验证canceled、根占用释放、结算记录、非零退出码和凭据类型，继续执行请求/时间/进程树篡改拒绝。来源付费预检仍明确为事务fixture，未冒充训练中断/数值恢复证据。

本轮检查：Ruff发现1项导入格式，修正后通过；取消两例+退出监督+结算共5 passed/14.10秒。另既有node_worker协作取消、强制取消子孙树、超时子孙树3 passed/16.21秒。均经批准在沙箱外独立工作区临时目录运行，不更改ACL，不训练模型，不触及其他进程。修改anomaly_search_supervision.py、node_worker.py、test_anomaly_search_cancellation.py及三基线/两记录/指南。

未完成：取消在执行准入/worker启动前到达、超时或非取消原生硬退出的结算、服务崩溃后的持久协调、训练中取消及非Windows验收。公开HPO门禁仍关闭；本批不是所有取消场景完成。下一步先处理启动前竞争与超时/异常退出证据，之后接公共API。无依赖升级/迁库/GPU/压力/部署/commit/push。


## 2026-10-08 OPT-01h-34：运行中协作取消监督结算

衔接h33未提交工作。search_run_authority/anomaly_search_authority新增受限allow_canceling；anomaly_search_supervision新增独立supervised-anomaly-cancel.json，绑定实际请求摘要、父监督用时和已退出的空Windows Job，不要求训练进度/checkpoint存在，也不提供恢复授权。node_worker仅在真实joined、exitcode=0且响应canceled时保存凭据；anomaly_search_admission接CancellationRequested，anomaly_preview_budget在完整权威与双读检查后将费用/根释放/子结算同事务提交。

新增test_anomaly_search_cancellation.py通过真实JobManager/DefaultRunner/受监督协作worker检验根占用保留至退出、最终canceled与释放；来源预检证据是明确注入的事务fixture，worker不训练模型，不冒充完整训练取消验收。追加请求摘要、recovery_authorized、负数/bool/无穷/超大计时、非空进程树篡改拒绝及原始凭据恢复检查；test_anomaly_recovery_settlement.py适配新权威参数。

实际检查：上一运行句柄84266已完成4 passed/9.21秒（添加篡改断言前）；修改后八个相关源码/测试文件Ruff通过。沙箱默认及工作区临时目录在pytest setup均遇Python3.8 WinError 5；沙箱外默认pytest历史目录亦访问被拒。经批准沙箱外使用新建工作区独立TEMP/TMP后，取消/结算/权威11 passed/8.41秒。前述setup错误不计业务失败或通过，不改目录ACL、不升级依赖。

修改文件：上述六个service模块、两项测试，以及三基线/本记录/回流对照/Transformer指南。未验证：训练中取消、worker启动前取消、强制取消/硬退出、服务崩溃后协调、process管理器与非Windows。缺真实退出证据仍保留占用，不按Run终态或过期时间猜测释放；公开HPO门禁仍关闭。下一步处理这些生命周期边界后再公开API。无GPU/压力/部署/commit/push。


## 2026-10-08 OPT-01h-33：未启动占用收敛与排队取消

衔接h32及四基线/AGENTS检查。为避免仅凭submit抛错就猜测worker未启动，新增anomaly_search_dispatch.transition_dispatch：reserve_retry在原子创建子Run时保存pending门禁；worker在写running前必须事务取得started，未启动释放以同一BEGIN IMMEDIATE从pending转closed_without_start并清根占用。核对根claim与预检budget完全相等，保留所有已计费用；started/closed不可再次start，started不能用此路径释放。普通Run不受影响。普通upsert保留独立gate字段，防止旧status写回重开门禁。

JobManager enqueue异常、future.cancel确认为队列取消、worker发现取消token而未启动时分别调用该事务；迟到worker不能取得门禁就停止，不重训。不把事务门禁当已经启动的操作系统进程退出证明；后者仍须父监督结算。添加实现身份摘要。

新增test_anomaly_search_dispatch.py真实SQLite晚到拒绝/费用保留/旧状态写回保护、已启动不可释放、两个线程start-vs-close严格一胜。更新原队列异常测试预期为已关闭且释放；真实最小CPU新单/恢复生命周期及重试事务联合11 passed/23.50秒。再补真实单worker队列占用+future.cancel，预检证据明确注入，仅测试队列/状态/账本：canceled、closed_without_start、根释放、费用不变且无搜索目录；连门禁4 passed/3.50秒，有3项重叠，不相加。Ruff通过。启动前token取消分支已接但尚未单独竞争专项，未宣称覆盖所有取消。

修改新dispatch、order_repository、job_manager、身份清单及两测试，三基线两记录指南。下一步运行中取消的真实监督退出凭据与结算、硬退出/崩溃所有权，再公开API。暂不实现按时间清除未知占用。无升级依赖/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-32：内部新搜索受理与根Run监督

衔接h31/四基线/AGENTS无匹配。anomaly_search_lifecycle新增submit，由JobManager._submit_anomaly_search持订单锁调用：限定thread管理器+DefaultRunner、CPU、独立staged Transformer+hpo、ONNX、无交付覆盖；共享图与初始化校验，显式window-anomaly-search-v1和摘要必需。首次订单执行真实五数组及候选预检后使用现有reserve同时写订单/初始Run，随后reserved enqueue。已有订单由仓储请求指纹验证幂等并返回现有Run，不重复训练；缺数据/错摘要入队前拒绝。未开放公共路由。

shared search_run_authority新增严格root_execution模式，仅Transformer、非source_only、单根运行中Run/no source；anomaly_search_authority据此重建新任务上下文。admission新增execute_supervised_anomaly_new，权威请求进入现有NodeProcessExecutor，timeout取搜索总秒数，强制parent-death containment，真实成功/报告失败凭据仍由父监督写。DefaultRunner对所有Transformer HPO使用内部仓储和隔离监督，按是否来源分流新任务/恢复；普通模型执行不变。

实际新JobManager任务两个候选各1epoch（总2epochs），五数组摘要绑定→预检→订单事务→队列→根Run权威→独立worker→选优/ONNX→succeeded完成，同key重读同Run且监督退出凭据存在。连公共门禁5 passed/9.46秒。另缺validation/错checksum测试pool禁止入队且仓储无订单，连既有权威专项10 passed/3.48秒，无训练；Ruff通过。未把目录/仅预检当实际训练，此批确经完整内部manager新单路径。

修改lifecycle、admission、authority、shared authority、runner、manager及lifecycle测试，三基线两记录指南同步。下一步为dispatch前失败/队列取消/运行取消占用协调与重启证据，再开放公共新单/重试API并更新能力；process模式管理器和非Windows监督未验收。不升级依赖/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-31：JobManager搜索重试队列接线

衔接h30/四基线，AGENTS无匹配。新增anomaly_search_lifecycle.retry并由JobManager._retry_anomaly_search持retry锁调用。限制已有验证的thread JobManager+DefaultJobRunner+显式CPU，校验独立Transformer HPO失败来源/ONNX、非空有界幂等键与reason，复用_new_submission_info生成完整Run字段；调用真实reserve_anomaly_retry收费预检和原子事务，只有新预留才_enqueue_run(reserved=True)，重复key返回已有Run，绝不因pending/丢响应擅自重派。公开retry仍受门禁，未暴露内部函数。

新增真实JobManager测试：临时SQLite及受监督来源实际第1epoch失败，内部manager入口创建/排队子Run，由真实DefaultJobRunner补剩余1epoch，父结算后JobManager完成交付和succeeded状态持久化；读取实际future等待，未以状态文件模拟存活。再次同key返回已成功Run，预算不变，ONNX存在。联合公开门禁5 passed/18.64秒。另用明确注入的预检证明隔离真实队列失败：pool.submit抛错，仓储Run失败、futures/token清理、根占用保留，无结算；再次key返回失败Run且submit只调用一次，1 passed/2.88秒，无训练。该失败测试不冒充数值预检或worker退出验收。Ruff最终通过。

修改新lifecycle模块、JobManager、实现摘要清单与新测试。限制：同步dispatch失败虽然确认本调用submit失败，尚无完整持久未启动证据协调，因此保持fence，不宣称已自动释放；服务重启/并发进程重派/取消协调也未完成。下一步新搜索受理生命周期、派发失败与取消占用收敛，再接公开HTTP/能力声明。三基线两记录指南同步，无依赖安装升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-30：DefaultJobRunner恢复监督接线

衔接h29，四基线与AGENTS检查完成。DefaultJobRunner._execute_registered_node在完成既有指纹/envelope/runtime构建后，对Transformer+hpo+直接来源Run分流至execute_supervised_anomaly_recovery；禁止本地payload、缺服务仓储或非node_process执行。复用既有StageManifestStore、取消token、返回artifact_flow与后续交付逻辑；不再将该恢复请求交给普通后端从而绕过结算。JobManager._run通过JobContext.extra注入真实_order_repository引用，仅父服务内部使用，不写订单JSON、不传子进程，worker仍只读打开SQLite。

真实test_anomaly_recovery_chain将两次恢复改为DefaultJobRunner._run_stateless_onnx_node，使用真实订单生成profile/绑定/config_digest，并由Runner构造上下文供权威适配核对；来源1epoch失败、第一次恢复补第2epoch后发布失败、第二次恢复零Adam步复用并导出与结算均通过。联合公共门禁5 passed/28.73秒；新增无仓储拒绝且无anomaly-search目录，连节点分流6 passed/2.82秒，无额外训练，Ruff通过。仍是内部手工预留Run+实际Runner的验收，不冒充JobManager公开提交/自动排队已完成。

修改runner、job_manager及链测试，三基线两记录指南同步。下一步接JobManager新搜索/恢复预留和enqueue生命周期，验证幂等与状态持久化；再撤公开门禁并同步能力。硬退出/取消/崩溃恢复仍待。无安装升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-29：搜索Schema、图校验与明确公共门禁

衔接h28及四基线/AGENTS检查。深入源码发现先前“公共HPO未开放”的判断只覆盖目录hpo_supported=false和普通执行器拒绝参数，并非完整提交门禁：预置GraphExecutionProfile不检查hpo；h25节点分流后可能让公共新任务进入内部搜索。未实际启动此路径。本轮修正该缺口，domain/anomaly_search.require_public_search_ready先调用共享完整候选规划，再以ProductionReadinessError明确拒绝未接通的公共受理。app/model-graphs/validate接门禁返回production_ready=false；JobManager._validate_production_order也在任何reserve/enqueue前执行，同样保护直接管理器调用，不依赖前端自律。

新增anomaly_search_schema，精确四键、max_trials1..16、timeout1..3600、uint32顺序seed和有限choices，字段中文说明；组件目录新增anomaly_hpo类型/hpo字段及节点参数名，明确仅配置预检，不将hpo_supported改true。GraphExecutionProfile异常节点调用共享plan_anomaly_parameters校验所有候选；自定义结构编译时仅剥去外层hpo做固定结构校验，候选规则仍完整检查，解除原先内部自定义恢复也会被hpo互斥阻断的问题。普通训练resolver仍拒绝裸hpo，实际运行必须通过搜索分流。execution加入实现摘要清单。

新增test_anomaly_public_search_gate.py，HTTP验证合法/非法搜索图均不就绪、production-orders返回GRAPH_NOT_PRODUCTION_READY且jobs为空（数据文件故意不存在证明不进入训练）；内部完整自定义定义可编译且未扁平化；Schema不误列workers/阈值搜索。联合24项规划/11项结构=39 passed/4.30秒，1条既有模型结构警告，无优化器训练，Ruff通过。未把字段可见误报为公共可执行。

修改anomaly_search、component_registry、execution、app、job_manager、身份清单与新测试，三基线两记录指南同步。下一步完成JobManager搜索新Run/重试派发与预算结算、明确失败状态后再移除门禁并更新能力；硬退出/取消/崩溃协调仍待。无安装升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-28：共享参数规则与预检配置适配

使用codebase-design技能将参数规则集中在只收字典、返回解析参数/候选列表的接口，避免公共校验反向依赖Run和训练执行上下文。新增domain/anomaly_parameters.py，原样迁移_DEFAULTS和解析约束为resolve_anomaly_parameters；anomaly_execution._parameters保留上下文适配。新增domain/anomaly_search.py承载有限候选规划/参数量计算，service/anomaly_search_plan仅保留上下文适配及候选context构造。不是第二套复制规则；原算法实现已从service迁走。新增模块加入search_identity实现摘要列表，保持实现变化严格拒绝恢复策略。

五数组预检在有hpo时调用同一plan_anomaly_parameters，报告candidate_count/reserved_epochs/objective；非法候选标DATASET_VALIDATION_PARAMETER_INVALID/training_fit，不误报数据不可读。未提供hpo则SEARCH_PARAMETERS_NOT_PROVIDED告警，仅声明数据检查。schemas描述同步。纯规划不读数据、不分配模型、不训练，预检随后执行原五数组数值校验。

新增domain测试验证字典接口与执行适配一致且不改输入，扩展预检测试验证真实候选可整除性和预算结果。联合最初63项62 passed/1 failed/10.34秒、28条既有警告，唯一失败为过强的无Torch导入断言；实查顶层dsnnml/__init__.py原有ONNX兼容垫片会导入Torch，新模块无新增模型/训练/service导入。未扩大修改全局初始化，改为验证相对于包初始化不新增模型/训练/service依赖；重跑纯规则/规划/预检35 passed/5.81秒，Ruff通过。先前已通过28项普通执行回归未重复跑，不合并重复计数。此限制如实保留，不声称整个包零Torch依赖。

修改两个domain新模块、三个执行/身份模块、dataset_validation/schemas及两测试，三基线两记录指南。下一步基于纯规则接公共hpo Schema和配方校验，再接JobManager/API；本轮仍未开放训练受理。无安装升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-27：搜索数据元数据贯通与包资源修复

衔接h26并读取四基线，AGENTS无匹配。本轮发现h26只改contracts/dataset-contracts.json，遗漏实际/capabilities/dataset-contracts读取的dsnnml.domain包资源，已补同内容并增加真实GET断言与既有包资源相等/脱离源码目录API检查，修复目录公开遗漏，不将上一轮预检成功当全部目录完成。

anomaly_execution仅在_selection_only/_require_completed内部搜索模式允许window-anomaly-search-v1；该合同在交付阶段也复用五数组验证，普通训练/微调仍拒绝。anomaly_search_execution在创建搜索目录前拒绝非窗口异常数据合同；原普通window-anomaly-v1内部样例仍可提供额外validation参与搜索，但公共训练受理仍未放开，后续公共HPO明确使用搜索合同。没有将新合同悄悄改写成旧ID，artifact元数据随实际候选上下文传递。

修改两个执行模块、包资源JSON、三个已有测试。实际两候选1epoch搜索通过生产注册且数据metadata明确新ID；三段监督恢复链也改用新ID，验证source/root/order绑定、选优/交付及恢复身份。联合5 passed/28.06秒，5条既有Torch/ONNX警告；预检HTTP/普通训练拒绝新ID/包资源相等/脱离源码目录API联合9 passed/12.02秒，无训练。后一包测试复制源码包到临时目录运行，不是安装wheel或依赖升级。Ruff通过。

下一步公共搜索参数纯校验/Schema与JobManager恢复预留/派发接线仍待，hpo_supported保持false；硬退出、取消、崩溃协调未完成。三基线两记录指南同步，无迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-26：五数组搜索数据预检合同

衔接h25，四基线/AGENTS已核对。正式预检此前只有window-anomaly-v1四数组合同，无法显式要求独立validation_windows；新增window-anomaly-search-v1至contracts/dataset-contracts.json、DatasetValidationRequest Literal和dataset_validation注册。复用现有open_anomaly_search_dataset的流式/临时memmap验证，不重复实现数值规则；报告增加validation样本数量/形状/运行dtype。普通四数组仍调用原读取器并允许未使用的额外数组，不把搜索要求强加给普通训练。语义告警明确数值不能证明train/validation/calibration正常性、来源与隔离。

新增test_anomaly_search_dataset_contract.py覆盖有效、缺失、NaN、T不符、只有1样本、原合同不受影响、文件不变、HTTP200有效预检与无jobs、机器目录必需成员。联同原异常预检34 passed/4.85秒，无训练；Ruff一处import排序修正后通过。服务只读原数据，HTTP测试在临时jobs目录初始化测试仓储，不迁移现有业务数据库。

该合同目前只开放数据预检：实际搜索内部尚沿用原artifact元数据，公共搜索参数Schema/完整配方校验及JobManager训练提交仍未放开，需要下一批显式接线元数据与候选数据绑定，不能将新contract直接宣传为可提交搜索训练。结构检查不证明业务切分独立或正常数据语义。参数校验统一仍待，本批优先完成它所需数据合同。三基线/两记录/指南同步，无安装升级/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-25：生产Transformer节点分流

衔接h24，四基线和AGENTS核对完成。源码确认build_production_node_runner仍直接注册普通训练器；本轮在anomaly_search_admission加入execute_transformer_node，由runner注册它。无hpo的上下文原样转给execute_transformer_anomaly；只要存在hpo键，就必须通过搜索合同，不允许非法/空hpo隐式退回普通训练。声明resume_source_run_id的搜索拒绝普通节点执行，要求现有服务独占受监督入口，防止绕过父结算。公共参数Schema仍未放开，本批不是外部能力发布。

修改两个服务文件，test_anomaly_search_execution实际两候选1epoch验收改为调用生产build_production_node_runner(...).run，仍验证两次Adam步、选优后零额外训练、源数据不变。新增test_transformer_node_dispatch.py验证普通上下文原样传递、恢复绕过拒绝、None/空/不完整hpo拒绝。联合普通执行和搜索共37项首次36 passed/1 failed/7.14秒，失败是新增测试误将已存在tmp_path传给要求新目录的_context；改为ordinary子目录后单独重跑分流5 passed/2.01秒，Ruff通过。未重复跑已通过训练回归；32条既有Torch/ONNX警告仍保留。

下一步仍须将公共组件参数校验、五数组搜索数据合同、JobManager预检/预留/恢复派发与API一致接线，不能仅凭内部路由更新hpo_supported。硬退出/取消/崩溃处理仍待。三基线/两记录/指南同步，无依赖升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-24：失败后再次恢复的真实监督链

衔接h23，四基线/AGENTS检查完成，上一轮为代码进展。本轮新增test_anomaly_recovery_chain.py，测试实际临时SQLite与Windows owned worker：根训练第1epoch后失败，收费隔离预检并事务建立attempt2；实际生产execute_supervised_anomaly_recovery补剩余第2epoch，在最终_publish处注入失败，由父监督生成真实failed凭据、自动扣账释放占用；将子Run标为failed并保存状态后，attempt3通过完整祖先链预检/预留，再次进入生产监督入口。attempt3在子进程将Adam.step设为禁止调用，实际完成候选verify_completed、导出ONNX及成功结算，证明无需额外训练。两次结算根占用为空，累计费用严格递增。

此测试实际训练总计2epochs，候选目标仍2epochs；总墙钟上限60秒仅用于三次spawn及隔离预检，并非提高训练预算。首次执行1 passed/27.10秒，Ruff修正import后通过。故障点与禁止Adam为明确测试注入，进程/仓储/预检/结算真实；未以模拟worker退出替代监督证据。本轮主要新增验收证据，确认前轮失败分支及祖先合同可以进入下一接线阶段，未改训练算法。

继续源码检查确认当前build_production_node_runner的Transformer仍直连普通execute_transformer_anomaly，runner尚未选择搜索入口；app能力声明hpo_supported=false、training_capabilities对hpo排除，以及自定义Transformer结构规范与公共hpo合同还需整体对齐。因此不能直接宣称公开HPO/恢复可用。下一步从公共参数准入/执行器路由依赖推进，保持普通Transformer路径与已有API测试不变；随后处理JobManager幂等派发与异常结算。硬退出/取消/崩溃协调仍待。更新三基线两记录指南，未安装升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-23：内部监督编排与结算重放

前轮h22为进展；已读取四基线，AGENTS无匹配。发现结算事务已提交但调用者失去结果时，原入口重复调用只能拒绝，不利于可靠服务接线。本轮settle_recovery_exit新增已提交结果只读重放：校验精确记录字段、outcome、不可变claim与Run ID、有限累计费用及凭据摘要；允许子Run进入终态或根被后续任务使用后读取历史交易结果，不重新检查worker、不重新扣账、不授予执行许可。修改结算事务测试验证终态重放与相反outcome拒绝。

anomaly_search_admission新增可pickle的_reserved_worker，仅用ReadOnlyRunRepository；新增execute_supervised_anomaly_recovery内部服务编排：执行前重建权威上下文、要求根独占声明且无已有结算，父进程限时取总预算减已计费用，使用现有NodeProcessExecutor和实际NodeRunnerRegistry；成功返回前自动结算，正常报告NodeExecutionError在重新抛出前结算失败。超时/未知退出/取消及缺凭据不擅自释放。仍不负责enqueue/改变Run状态，调用者须保持running到结算结束；正式JobManager路由和公共HTTP未接。

修改admission、budget、test_anomaly_isolated_preview.py、test_anomaly_recovery_settlement.py。真实SQLite+1epoch失败来源测试改为生产内部监督入口：补剩余1epoch、ONNX发布并自动结算，重复结算读取同结果、重复执行被拒绝、来源文件未改。与事务重放和准入联合10 passed/24.64秒，Ruff通过；未把已封装入口当成完整公共服务上线。子进程警告未在父结果中显示，不声称修复。

下一步：真实失败子Run自动结算后再次预检/恢复的祖先链，确认预算与状态合同，再推进JobManager/Schema/API；硬退出、崩溃所有权协调尚待。三基线两记录指南同步。无依赖升级/迁库/GPU/压力/部署/commit/push，目标active。


## 2026-10-08 OPT-01h-22：受监督退出结算

衔接h21及四基线，AGENTS搜索无匹配。anomaly_search_supervision抽出record/inspect_anomaly_exit，保持失败专用包装不变，新增成功completed进度与success kind；node_worker在真实owned Windows Job空树、join及合法成功响应后记录凭据。失败/成功均绑定请求、进度、恢复回执摘要及父监督用时，不能以任意调用者裸时间释放占用。

anomaly_preview_budget新增settle_recovery_exit，当前要求子Run仍running，由仓储重建请求，检查退出凭据与声明，事务CAS完整来源记录、根占用和预检预算；累计费用取声明/导入已计费用较大者加父监督全时长，保守可能重叠计费但不退回已耗预算。原子写根扣账/清占用及子Run结算记录，普通upsert保留新独立字段。缺证据不释放，重复结算拒绝而不重复扣账。尚未接入正式JobManager派发调用，不声称自动全生命周期完成。

修改supervision、node_worker、budget、order_repository、现有isolated_preview测试，新增test_anomaly_recovery_settlement.py。真实测试把子Run直接调用改为真实NodeProcessExecutor+只读仓储worker，来源第1epoch失败、子Run仅补剩余1epoch、ONNX导出，父退出后显式结算；运行前缺凭据拒绝且占用保留，退出后扣账释放、旧状态写回保留结算。联合隔离/监督/预算16 passed/28.60秒，无父测试警告输出，不表示子进程Torch警告已消除。两项额外真实SQLite事务测试显式注入监督观察，验证success/failure写子Run失败整笔回滚、重复结算不重扣，2 passed/2.96秒，无训练，不冒充进程退出验收。Ruff最终全通过。

未验证/下一步：失败子Run经过实际监督后再次恢复全链，正式派发和结算失败重试的幂等接线，cancel/硬退出/服务崩溃所有权协调，公开HTTP与Schema。保留全部既有改动，无安装升级/迁库/GPU/压力/部署/commit/push；持续目标active。


## 2026-10-08 OPT-01h-21：恢复执行权威准入

上一轮仅确认持续目标/小时任务状态，无新增开发；本轮继续h20。anomaly_search_admission新增execute_reserved_anomaly_recovery，读取运行中子Run及停止来源权威，复用recovery_claim验证声明与根恢复占用、已结算预算完全一致；核对来源progress SHA、监督回执、当前搜索实现身份和继承用时下界。入口检查耗时计入恢复预算。anomaly_search_execution仅允许声明来源与显式_recovery一致且具有内部权威回调的恢复请求；导入前、每候选前、交付前和发布前重检，训练算法不变。适配器不释放根占用，必须等待父监督确认退出后结算。

修改两个服务模块和test_anomaly_isolated_preview.py、test_anomaly_search_admission.py，三基线/两记录/指南同步。真实临时SQLite+受监督来源第1epoch失败后，构造运行中子Run目录并直接调用新适配器，补剩余1epoch、导出ONNX，来源文件不变、根占用和原预检账本仍保留。此子Run为测试直接执行，不冒充完整监督派发或退出结算。隔离/准入联合6 passed/21.22秒、5条既有警告；新增缺声明与绕过回调拒绝，连搜索恢复回归7 passed/6.99秒、13条既有警告，两组有重叠不相加。首次测试命令误用不存在文件，0项运行，修正后执行上述命令；Ruff导入排序修正后通过。未升级依赖/迁库/GPU/部署/commit/push。

仍待：worker退出后累计预算结算和根占用释放、异常/硬退出与崩溃所有权协调、公开HTTP/Schema接线；权威回调是边界复核，并非跨文件系统与发布的全局原子锁。目标保持active，下一批推进父监督结算生命周期。


## 2026-10-07 OPT-01h-20：收费预检到重试预留

前轮h19为进展；四基线/AGENTS无匹配衔接。新增anomaly_search_admission.reserve_anomaly_retry内部入口：新请求必须调用budgeted_anomaly_preview并立即recheck，使用实际返回的预算、来源progress摘要、搜索identity摘要以及完整来源/祖先记录调用现有reserve_retry，返回pending Run而不派发。已有Run走仓储幂等核对，不重开数值子进程、不重复计费；保存于恢复声明的preview_budget快照用于精确重建原证据，避免未来根账本变化使同一请求必须重复预检。来源ID/请求身份不符拒绝，dispatch_authorized始终false。预算claim复制快照，未开放客户端自报证据。

扩展真实临时SQLite+实际监督训练源测试，在原单候选目标2epochs、第1epoch后失败之后，实际隔离收费预检并原子建pending子Run；再次相同幂等请求回读同Run，账本完全不变，没有创建子Run工作目录、没有启动续训。与事务预留联合7 passed/18.33秒，无警告。新增test_anomaly_search_admission.py：明确注入preview观察，观察后根Run被修改时CAS拒绝且没有子Run、已结算预算保留；已有Run分支强制禁止preview函数仍成功回读，改reason拒绝。与事务预留5 passed/3.41秒，无训练；Ruff首次1处import修正后最终通过。两组包含重叠测试，不相加宣称12个独立验收。

修改新admission模块/测试、budget声明快照、实现身份清单和真实隔离测试，三基线两记录及指南。未完成：pending到实际执行的权威复核、根占用对完整训练/发布生命周期的保持与结算释放、硬退出/崩溃占用协调、公开HTTP/Schema。下一步推进执行入口，保留算法服务职责与未提交改动；无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-19：原子重试Run与根预算占用

前轮h18为进展；四基线/AGENTS无匹配衔接。扩展既有ProductionOrderRepository.reserve_retry的可选内部anomaly_recovery证据，不改公共Schema。先验证预算已成功结算、active为空、对应直接来源且仍有余额，以及来源progress与搜索identity摘要格式；生成不可由initial_run直接注入的anomaly_search_recovery声明。BEGIN IMMEDIATE中比较来源/祖先权威观察，要求根被观察且当前budget与预检完全相同、无已有恢复占用，写根transformer_search_recovery_reservation及待执行子Run；失败整事务回滚。已有同幂等Run核对恢复声明后一致返回，不重复占用。另一个key不可并发占用同根，预检reserve也会拒绝execution占用。

新增recovery_claim/claim_recovery_in_transaction集中上述逻辑。upsert_run保留根预检账本、根恢复占用以及子Run声明，防止普通状态写回擦掉独立事务字段；并非授权任意外部更新这些字段。实际执行/占用释放仍未接，当前只有pending reservation，不派发线程或训练。

新增test_anomaly_retry_reservation.py 3项真实临时SQLite：声明与根占用同步、同key幂等读取、其它恢复及新预检被占用拒绝；注入子Run写入异常证明根占用也回滚且无子Run；后续失败预检改变预算后旧成功证据不可预留。证据摘要为明确测试值，测试只验证事务合同，不冒充来源文件/模型验收。连预算11项/仓储11项=25 passed/5.26秒，无警告无训练，Ruff两处import修正后通过。

修改预算模块、order_repository与新retry_reservation测试，三基线两记录指南同步。下一步由真实budgeted_anomaly_preview生成这些证据并连接业务无关算法Run重试适配，再完成执行前根占用/来源复核、结算释放；公开API/硬退出/崩溃占用协调仍未完成。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-18：隔离预检持久扣账接线

前轮h17为进展，四基线/AGENTS无匹配衔接。anomaly_preview_budget.py新增budgeted_anomaly_preview服务内部入口：先观察权威停止来源，取持久账本/监督上界较大值并加前置检查耗时，生成唯一operation_id并事务预留<=45秒或实际余额；隔离预检在占用之后运行，finally不论成功/失败均以父单调时钟结算实际用时。异常中断不执行finally则仍保留预留与占用，不自动清空。成功结算后重新读取权威，只允许根预算字段发生预期变化，比较来源证据与去预算后的全部Run记录，返回fresh records/recheck以及budget_persisted=true，避免传递旧active快照给后续事务。

isolated_anomaly_preview新增内部_reservation，按当前根Run真实active字段逐项核对source/owner/prior/allowance，父限时取预留额度与余额更小值；无预留的原只读检查入口保留内部用途，不声称其收费。worker仍只读，持久写仅服务父进程进行。成功后的源证据复核位于结算之后，尚非重试占用事务；预检结果仍recovery_authorized=false。

测试：原真实临时SQLite+独立监督训练源（实际1epoch）测试继续执行真实收费预检，确认ledger active=None/outcome=succeeded、返回charge与数据库一致、返回records为新快照、recheck可用，来源文件不变；新增两类明确mock isolated失败（ValueError/TimeoutError），每类连续两次调用，在运行前确认已占用，finally落库failed并递增charge，非真实超时45秒。联合15 passed/15.84秒，无警告，Ruff一处import修后通过。未新增第二轮训练。

修改budget、isolated_preview及对应两测试，同步三基线/两记录/指南。下一步将已结算观察绑定到现有reserve_retry事务与执行前复核，避免另一次预检或Run变化后沿用旧许可；完整公共API、崩溃占用协调、硬退出恢复仍未完成。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-17：持久预检预算事务

前轮h16为进展；四基线/AGENTS无匹配衔接。新增anomaly_preview_budget.py，复用ProductionOrderRepository既有连接、BEGIN IMMEDIATE、_assert_authority与Run JSON，不建新表/不改schema。reserve_preview_budget验证完整失败来源链/同订单/根/attempt/独立Transformer HPO，按已存charge与监督上界较大者开始，限定<=45秒预留且总额不越搜索timeout；单root active占用，原观察CAS不符拒绝。预检执行前即把额度计入charged，异常中断留下占用和已占金额，不以时间到期自动释放；后续需证明owner退出再处理。settle按匹配operation/source/prior/reserved结算成功或失败，实际耗时可超预留且超额继续记录，使后续预算耗尽拒绝；无效时间不能解锁，重复结算拒绝。

order_repository.upsert_run增加同事务读取并保留已存transformer_search_preview_budget，防止JobManager等旧内存状态写回时清空独立账本；内部预算事务仍使用_upsert_run更新账本。没有修改订单模型/外部数据库职责。evidence实现身份清单纳入budget与order_repository，避免实现变化沿用旧临时证据。

新增test_anomaly_preview_budget.py 9项真实临时SQLite测试：成功/失败同样实际扣费、旧status写回不丢占用、后次不重置旧charge、重复settle、重新创建Repository对象仍保留active、两个线程各一次申请只有一胜（小规模事务竞争，非容量压力）、实际耗时超额后耗尽拒绝、非法/超大时间不释放。与现有仓储11项联合20 passed/4.58秒，无警告无训练，Ruff修1处import后通过。

修改新预算模块/测试、order_repository、身份清单以及三基线/两记录/指南。未接线：isolated_anomaly_preview目前仍只读，下一步在外层用账本预留/结算包住它，确保失败也finally扣账；公共retry事务/执行启动尚待，崩溃占用恢复策略未实现，不能默默释放。未安装/部署/生产迁库/GPU/压力/commit/push，目标active。

## 2026-10-07 OPT-01h-16：限时只读隔离预检

前轮h15为进展；四基线/AGENTS无匹配衔接。参考既有cnn_search_preview单槽/限时子进程约束，新增anomaly_search_isolated_preview.py：父进程获取权威停止来源快照，构造<=8MiB请求，隐藏子进程运行同模块，stdout/stderr丢弃、有界临时结果<=2MiB，timeout=min(45秒,剩余搜索预算)，单槽忙时拒绝。子进程先import onnx，使用既有ReadOnlyRunRepository(mode=ro)读真实SQLite，不初始化/迁移/写数据库；数值检查前后均对父观察records/sources比对，固定摘要输出。父进程再次recheck和检查结果身份/进度摘要，按父单调时钟将完整入口/spawn/import/执行/退出时间计入返回charge，非只计子数值耗时。临时目录自动清理，异常finally释放槽位；不是OS安全沙箱或硬RSS配额，也未声称跨服务实例单槽。

新增tests/service/test_anomaly_isolated_preview.py四项：真实临时ProductionOrderRepository建测试SQLite，真实受监督子进程完成第1epoch后失败，再启动独立只读数值子进程，识别resume，仓储记录和来源文件字节不变；另以明确mock覆盖超时/非零退出连续调用释放槽、45秒与余额限制，以及忙碌时拒绝。模拟超时不冒充实际耗尽45秒/进程树压力验收。首次4 passed/10.89秒；补子进程数值前快照检查后最终4 passed/11.13秒，无警告，Ruff首次1处import修正后通过。每次唯一来源fit实际1epoch/16样本2batch，预检零训练。

修改新isolated_preview模块/测试及Transformer身份清单，三基线/两记录/指南。未完成：失败预检时间持久扣账、事务占用/重试预留、权威执行适配与公开Schema/API；父子进程可能因读取同一WAL而受正常锁等待影响，此时限时失败不能忽略计费。下一步复用现有算法Run仓储建立预算操作记录并接事务准入，非外部业务数据库。无GPU/压力/安装/部署/生产迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-15：权威停止来源与数值预检连接

前轮h14为进展，四基线/AGENTS无匹配衔接。扩展anomaly_search_authority.py：inspect_anomaly_stopped_sources先重建权威上下文，然后逐来源核对真实StageManifestStore失败stage的request/envelope/inputs/fingerprint/runtime/cache_reusable，再以权威request核对监督回执；charged_elapsed_seconds使用继承上界+本进程监督上界。恢复来源必须存在相应父来源，recovery.json摘要/来源ID/父progress摘要必须一致，继承金额不得小于祖先监督上界；根Run不得凭空继承预算。所有观察前后recheck，返回独立证据副本，不授权恢复。

新增preview_authoritative_anomaly_recovery连接上述权威入口与已有统一数值预检，先绑定progress摘要，再从监督回执取charged_elapsed_seconds、从权威上下文取配方；外部调用不再需要传入裸source_status/时间。预检后再次检查仓储/stage/监督来源，仍返回persistent_preview_debit、transactional_retry_reservation、execution_recheck待办。同步预检仍需放入独立限时worker，失败调用也尚未持久扣账，不能宣称生产预算闭环。

新增test_anomaly_stopped_sources.py：注入仓储+真实NodeProcessExecutor/Windows Job/StageManifestStore。第一项明确合成失败journal、不训练，校验来源/child观察、stage请求篡改及仓储状态变动拒绝；第二项真实16×8×3最小数据，目标2epochs但第1轮持久化后异常（2个batch），监督回执生成后调用权威数值预检，识别resume/epoch1并新增预检用时。未执行第2轮或恢复训练，数据独立性为模拟，仅验证技术链路。初次与上下文测试9 passed/5.94秒；增加真实1epoch后最终10 passed/12.34秒、1条既有Transformer警告，Ruff修import后通过。

修改authority模块、新stopped_sources测试及三基线/两记录/指南。未验证：多祖先监督链实际训练案例、硬退出、真实SQLite事务争抢、失败预检持久扣账及预检进程隔离；公共API尚未开放。下一步优先限时预检与现有仓储准入/预算集成，保留未提交修改，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-14：真实监督退出回执

前轮h13为进展；四基线/AGENTS无匹配衔接，读取node_worker和既有CNN监督实现。新增service/anomaly_search_supervision.py，record_anomaly_failure仅用于父进程已join、exitcode=0且收到身份合法failed响应，拥有真实Windows Job且active_processes=0；拒绝用Run失败/PID推断所有权。node_worker在启动前记住Transformer搜索目录不存在，失败响应后调用记录；普通Transformer和CNN路径保持，监督记录失败只记录警告不覆盖原错误。

回执独占写入/fsync，不覆盖既有或半写证据；绑定完整request字节、progress摘要、当前搜索实现身份、run/node/CPU/失败阶段、监督用时上界；若导入恢复，绑定recovery.json摘要、目标Run/身份/继承charge，要求累计progress时间被继承charge+本进程上界覆盖。inspect入口从权威重建request核对全部字节/字段并前后重读，仍recovery_authorized=false。正常报告失败之外的hard exit/取消暂不建立此回执；恢复导入用时可能被保守上界重复计入，未宣称精确训练秒数。用_number拒绝bool/负数/inf/超大整数而不触发OverflowError。

新增tests/service/test_anomaly_search_supervision.py，真实NodeProcessExecutor创建/回收Windows Job，子进程写明确合成的最小失败progress再抛错；无Torch训练。验证空进程组/exitcode0/有限上界/不授权，progress加空格、活动进程数1、非法用时均拒绝。初次1 passed/4.40秒；补非法时间与既有CNN正常失败/硬退出进程专项联合3 passed/11.60秒，无警告，Ruff一处import修正后通过。这里CNN硬退出回归不是Transformer硬退出验收。

修改新supervision模块/测试、node_worker监督接线与Transformer实现身份清单（三者纳入当前版本证据），同步三基线/两记录/指南。下一步把权威上下文、失败stage及本回执组成可重检来源证据，再接累计预算/事务准入；尚未公开HPO/恢复接口、未训练/GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-13：权威上下文重建

前轮h12为进展；四基线/AGENTS无匹配衔接。查实际runner.py确认Transformer使用__anomaly_execution_contract__=3.0、node_process与defer_anomaly_checkpoint_cleanup；新增service/anomaly_search_authority.py重建入口，以共享Run链观察为起点，从仓储recipe_snapshot编译ModelGraph/执行计划/profile，要求独立training_data绑定，用现有stage_fingerprint与execution_config_digest建立执行身份，再建信封/runtime/request_id并调用真实plan_anomaly_search检查候选界限。配置不从progress读取，数据文件不在此读取，未新建业务数据库或页面。

可接受待核对active_context，但必须逐项匹配信封、runtime、最终参数、输入、执行指纹、组件/node/stage/request与空payload。首次测试1 failed/7 passed，发现有envelope时parameters忽略payload，单比较最终参数不能拒绝附加歧义；补明确payload一致性检查，不改变NodeExecutionContext一般行为。新增8项覆盖源/child重建、相同配置指纹一致、来源元数据、只读文件、不读取不存在的数据文件、6种active覆盖和非法权威候选数拒绝。修后与共享链和CNN权威回归联合30 passed/4.62秒、无警告、无训练，Ruff通过；末次仅合并or换行格式。

修改新authority模块/测试、Transformer实现身份清单（加入authority/stage_manifest/initialization），同步三基线/两记录/指南。当前提供真实仓储接口上的只读重建，测试仍注入仓储，未声称生产SQLite/监督进程验收。未接公共准入，resume_authorized=false；还需从监督器证明worker退出、固定来源日志与权威用时，建立持久预算/失败扣账并用reserve_retry事务绑定观察。执行器runtime来源元数据与新adapter的最终接线也需完成，不能直接把此对象作为开放接口。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-12：复用权威Run来源链检查

前轮h11为进展，四基线/AGENTS无匹配衔接。读取order_repository.reserve_retry确认已有BEGIN IMMEDIATE与authority_observations比较预留机制，未新增数据库或迁移。使用codebase-design技能，将cnn_parallel_authority原inspect_parallel_run_lineage的实际实现移入新service/search_run_authority.py，统一inspect_search_run_lineage(component=...)仅允许CNNFieldEncoder或TransformerAnomalyDetector；原CNN入口保留小适配，重建/进程检查调用方不变。共享检查仓储Run/订单与磁盘order/status快照、CPU/ONNX、独立HPO节点、运行child/失败ancestor、同订单/root、递增attempt、合法RunID与无重定向工作区；source_only最多32来源，执行最多child+32来源，循环拒绝。recheck重新读取权威并比对，返回deepcopy不能修改固定观察，仍resume_authorized=false，终态不等于进程退出证明。

新增tests/service/test_search_run_authority.py，复用可配置组件的测试fixture（注入仓储+临时JSON，不声称实际SQLite并发/生产状态）。覆盖Transformer源预览/child观察、返回副本、权威变动、订单/root/attempt/device/component/status/delivery/快照/缺记录/hpo错误、32层通过33层拒绝。与既有CNN来源链及上下文重建测试初次20 passed/3.32秒；补链长最终22 passed/3.75秒，无警告/训练，Ruff一项未使用import修正后最终通过。

修改共享模块、CNN适配与测试、CNN并行和Transformer实现身份清单（新共享代码纳入SHA，不绕过实现变化），同步三基线/两记录/指南。尚未将Transformer权威入口接到公开请求：上下文需从仓储订单重建，监督退出证据、实际来源链预算、失败预检扣账和事务预留仍待；不能用可注入source_status替代真实准入。下一步接权威上下文/运行证据，复用现有算法Run仓储，不实现外部业务后端。未GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-11：搜索级恢复编排

前轮h10为进展，四基线与AGENTS无匹配衔接。execute_anomaly_search新增仅内部_recovery精确来源参数；不是recipe字段，不路由HTTP。入口调用已有统一预检/安全导入，不接受外部任意回执跳过检查；导入后恢复完整候选记录、原active和reserved_epochs，沿用来源已扣时间加本次预检导入实际用时，后续progress.elapsed_seconds持续累加。已完成/已接纳候选仅检查并复用；resume保留原预留并调用实际执行器，start才新增预留。数据使用已校验导入副本，默认新训练行为不变。全部候选齐全后复用既有选优/校准/测试/ONNX/原子发布，报告附来源Run/进度摘要/动作/继承时间。仍resume_supported=false，表示公共恢复未开放，不掩盖内部已实现能力。

新增tests/service/test_anomaly_search_resume.py：源首候选第1轮保存后失败，目标1epoch恢复只训练第二个未启动候选（1step）；目标2epochs恢复首候选剩余1轮和第二候选2轮（3steps），reserved总数分别2/4不重复，发布成功、来源不变、目标再次恢复拒绝。另源两候选完成后发布失败，连续两个新Run恢复，第一个再发布失败、第二个成功，全程禁止Adam.step，累计时间逐次增加、reserved保持2。每个fit最多2epochs、12样本单batch；不是GPU或进程硬杀验收。

初次与原编排联合6 passed/5.35秒/13条警告；补连续恢复后7 passed/6.46秒/17条既有Transformer/ONNX警告，Ruff修1处import后通过。编辑测试时发现新函数插入切断原断言段，在运行前已移回正确位置。修改执行器、新resume测试及三基线/两记录/指南。未完成：权威失败Run查询/重试互斥、失败预检用时持久扣账、完整来源链防循环/上限、隔离限时worker、HTTP/Schema；当前调用方负责可信charged_elapsed_seconds，不能将本轮累计progress等同全局并发安全预算。下一步补这些准入边界，保持现有算法职责；未安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-10：跨Run安全导入与真实候选续训

前轮h9为进展；四基线/AGENTS无匹配衔接。新增service/anomaly_search_import.py内部import_recovery，要求不同新Run、全新且父路径无重定向的目标、不写来源或其子目录；先统一预检，再仅复制固定dataset、已观察checkpoint的manifest和PT，分块校验摘要/文件大小，复制后源/目标checkpoint再核验，progress摘要不能变化。使用目标同父目录独立TemporaryDirectory，完成后写recovery.json并一次rename交付；失败清理本次暂存，不暴露半成品目标。回执记录source/destination Run、已预留epochs、来源SHA、动作、包含预检/复制用时的累计charge和余额，status=imported_not_executed、recovery_authorized=false。全局权威扣账/重试互斥仍由后续admission实现，尤其失败调用耗时不能凭本函数回执自动持久化。

新增tests/service/test_anomaly_search_import.py两例实际最小CPU：源目标1epoch已持久化未登记，导入另一Run后selection-only执行Adam.step=0；源目标2epochs在第一轮持久化后抛错，导入另一Run后实际只执行1步（12样本单batch），完成第2轮。复用原实际执行器，不修改训练循环。来源文件全量字节不变，目标回执可读，已存在目标拒绝覆盖；另注入复制首文件后失败，目标不存在且临时目录清理。每条链最多2epochs，总训练未超授权规模；源中断是异常注入，不是进程/断电验证。

首次2 passed/4.16秒/3条警告；补失败清理后与统一预检联合5 passed/5.26秒/9条既有Transformer/ONNX警告，Ruff通过。修改新import模块/测试、evidence实现身份清单、三基线/两记录/Transformer指南。下一步接搜索编排的复用/续训/未启动候选以及来源链持久预算；本轮是真实单候选跨Run训练恢复，不是公开HTTP或搜索级完整恢复，未进行完整发布/GPU/压力/安装/部署/迁库/commit/push。目标active。

## 2026-10-07 OPT-01h-9：统一恢复预检

前轮h8为进展；四基线与AGENTS无匹配衔接。新增service/anomaly_search_preview.py，将真实候选规划、当前实现身份、read_recovery_plan、已完成/活动数值观察整合。来源进度有界读取并固定SHA，调用方独立提供失败Run状态、来源ID、已扣预算和可信数据SHA；完成候选复核、活动候选adopt_completed/resume、未启动候选start。未启动位置已存在目录/文件拒绝隐式重训。全部观察结束后再复核每个checkpoint、进度字节、数据SHA和当前实现身份，避免后续检查掩盖前面证据变化。返回总verification_seconds、已扣+本次用时、剩余秒、预留epochs、观察列表；总时间从入口计算，仍需调用方持久记账，并非恢复执行许可证，recovery_authorized=false。

新增tests/service/test_anomaly_search_preview.py三个真实最小CPU来源：最终epoch持久化后未登记、目标2epochs但只完成第1轮、已登记完成发布前失败；前两者另有未启动候选。每次检查禁止Adam.step、来源字节不变，三种动作符合实际状态；各测试再注入检查后progress改动，均拒绝结果。最初3 passed/4.59秒，最终连恢复计划27项=30 passed/6.27秒、11条既有Transformer/ONNX警告。Ruff一处import修正后通过；所有fit实际仅1epoch，未续训、未GPU。

修改/新增preview模块与测试、evidence实现身份清单（纳入preview），同步三基线两记录及接入指南。未验证/未实现：隔离限时worker、恢复权威数据访问层、持久累计预算、跨Run检查点导入/训练/发布及HTTP；同步预检仍是协作取消，不能硬终止原生Torch。下一步接持久恢复执行与来源链预算，不把只读通过视为服务开放。未安装升级/压力/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-8：活动候选状态分类

前轮h7为进展，本轮四基线/AGENTS无匹配衔接。修改anomaly_search_evidence.py的trial_checkpoint，增加默认true的require_completed，仅活动观察显式false；不放宽原完成候选要求。anomaly_search_numerical.py抽共用检查流程、新增inspect_active_candidate：缺失/损坏checkpoint直接拒绝，不将未知进度当作可从头训练。校验payload与manifest的completed_batches一致；实际完成epoch==目标轮次才验证集前向复算，返回adopt_completed和重新建立并校验的recovered_record；未完成返回resume、completed_epoch/batches，验证指标及记录为None，不以中途模型指标参与选优。现有完成记录路径仍验证来源指标。全部仍recovery_authorized=false，无权重更新或来源写入。

tests/service/test_anomaly_search_numerical.py新增两例真实最小CPU持久化后异常：目标1epoch和2epochs都在实际第1轮save成功后抛错，来源进度trials=[]/active=1；前者识别完成可复用、后者识别续训。检查阶段Adam.step禁止，来源文件字节不变；另补缺checkpoint拒绝。初次3 passed/4.45秒；加缺失用例时插入位置错误由Ruff发现未定义变量，已修正（未将错误版本视为通过）。最终与证据测试联合14 passed/4.86秒、7条既有Transformer/ONNX警告，Ruff通过。每个fit最多实际1epoch；测试目标2epochs没有运行第二轮，也未执行恢复训练。

修改上述两模块/测试，同步三基线、两记录与Transformer指南。未验证：batch中间态专项、计划与数值观察合并、独立限时worker、真正跨Run恢复及累计预算、HTTP开放；缺少可恢复checkpoint的活动尝试需明确重试策略，不能偷偷fresh fallback。下一步将只读进度/数据/数值证据组成统一预检，再接执行导入。无GPU/压力/安装/部署/迁库/commit/push，保留未提交改动，目标active。

## 2026-10-07 OPT-01h-7：完成候选数值复核

前轮h6为进展；重新衔接四基线，AGENTS无匹配。新增service/anomaly_search_numerical.py内部inspect_completed_candidate，调用方传入独立推导的候选执行身份和数据SHA；复核manifest/PT，读取大小受已有512MiB上限约束、ZIP最多4096项/展开1GiB，torch.load始终weights_only=True，未添加安全白名单。复用实际参数解析、训练fingerprint和_validate_epoch_state，按train-only统计对归一化/模型有限性/Adam步数与矩校验，独立Generator检查两类RNG编码；fork_rng保护调用方随机状态。用最终权重eval/no_grad分batch复算validation_standardized_mse，按rel_tol=1e-7/abs_tol=1e-9比对记录，前后重新核对数据和checkpoint字节。返回recovery_authorized=false。

新增测试用单候选1epoch真实CPU训练后注入发布失败产生来源；检查阶段禁止Adam.step，原记录复算一致、伪造MSE拒绝、来源文件集合/字节不变、调用方RNG不变。随后测试专门改写临时来源并重新生成合法摘要，分别注入NaN权重、错误Adam步数、错误归一化、无效RNG，均拒绝，证明不只依赖摘要。最初1 passed/4.14秒；补拒绝路径后与既有证据10项联合11 passed/4.65秒，各5条既有Transformer/ONNX警告，Ruff初次修1处import后最终通过；每次测试fit仅1epoch，没有恢复训练。

修改/新增：anomaly_search_numerical.py、anomaly_search_evidence.py（实现身份纳入新模块）、test_anomaly_search_numerical.py、三基线、两记录与Transformer指南。当前是内部完成候选观察，不等于公共接口或恢复许可；仍需活动候选完整/部分状态处理、进度计划与数值观察整合、独立限时worker、跨Run累计预算与恢复执行。协作检查不能硬中断Torch原生调用，未宣称恶意归档沙箱。无GPU/压力/安装/部署/迁库/commit/push；目标active。

## 2026-10-07 OPT-01h-6：恢复来源固定数据复核

前轮核实调度状态属于无开发进展，本轮重新读取四基线、AGENTS搜索无匹配，继续h5实际缺口。修改dsnnml/service/anomaly_search_recovery_plan.py与tests/service/test_anomaly_search_recovery_plan.py：固定dataset.npz要求普通无重定向文件，分块有界读取、大小变化拒绝，映射前后两次对可信身份中的SHA；复用五数组加载器检查数值/形状/标签，对所有候选核对seq_len和sensor_variables，对完成记录核对validation_samples。临时映射由加载器独立清理，不在来源写入。协作预算覆盖读数，预检用时单独返回并从余额扣除；调用方仍需权威持久扣账，尚未实现累计恢复账本。

新增8项数据损坏/缺失/样本数/匹配摘要但非法合同/读取后替换测试；修正合成记录样本数与真实fixture一致。专项两次分别27 passed/5.38秒和27 passed/5.30秒（后者含预算扣减），各5条既有Transformer/ONNX警告，Ruff通过。每次仅已有真实发布失败测试训练1epoch，其余无训练；没有执行恢复训练，不能作为全量发布证据。

同步三基线、两开发记录及Transformer指南。dataset_revalidated表示本次观察通过，requires_dataset_revalidation仍为true，因为执行导入时必须再次固定/复核，不能把计划当不变授权；数据独立性仍由数据方保证。下一步安全加载检查点、实际状态与验证误差复算，再接跨Run恢复和累计预算/HTTP。保留未提交改动；未GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-5：失败进度与条件恢复计划

前轮h4为进展；四基线/AGENTS无匹配衔接。进度初始化active_trial=0，捕获异常时记录interrupted_phase；抽取候选fingerprint使写入与来源验证共用同一算法。实现身份清单补恢复规划与batch进度依赖，旧内部临时证据不绕过实现身份变化。

新增read_recovery_plan只读入口：调用者必须独立建立source_run_id、source_status=failed和charged_elapsed_seconds；<=1MiB、普通无重定向文件、重复JSON键拒绝、严格字段/version及当前expected_identity、失败阶段/完成数/active一致，reserved_epochs必须等于前active个候选的预留总数。权威已扣时间不得少于源进度记录、不得非有限/负数，耗尽抛TimeoutError；取消/运行来源不接受。已完成记录重核字段/架构数，并与实际manifest/PT字节及期望执行fingerprint比对；交付/发布阶段选择必须对应验证误差最小候选。

输出仅条件动作verify_completed、inspect_active、start；已启动但未登记完成的候选不默认重训，仍需确认完整或部分检查点。明确requires_dataset_revalidation和requires_numerical_validation=true，没有将文件完整性等同模型状态正确，也不从进度文件自身建立Run权限或运行终态。当前仅首次尝试schema1.1，尚未实现跨Run来源链累计账本和恢复执行；函数不修改来源、不导入权重、不启动训练。

新增19项加既有字节证据10项=29 passed/5.24秒，5条既有Transformer/ONNX警告。大部分使用明确合成字典检查点；一项实际单候选1epoch/12样本单batchCPU、校准/ONNX完成后注入发布前异常，来源failed/interrupted_phase=publishing，计划verify_completed、来源progress字节不变且无根card。其它覆盖预算少扣/耗尽/非数/超大整数、非法源状态/阶段/数量/选中字段、重复键。Ruff一处import顺序修正后通过，Python3.8.10先import onnx；没有恢复训练。

修改搜索执行/evidence、新recovery_plan/测试及三基线/两记录/接入说明。下一步固定数据复核与安全反序列化/数值复算，然后接实际复用/续训及累计预算；HTTP仍未开放。CNN控制3epoch及Optuna环境授权仍待，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-4：搜索身份与完成候选检查点证据

前轮h3为进展；四基线/AGENTS无匹配衔接，读取checkpoint_integrity与既有CNN checkpoint_snapshot。复用有界文件、摘要、禁止重定向和完整epoch检查，不反序列化Torch文件；另核对预期候选执行fingerprint。新增anomaly_search_evidence，search_identity固定component/node/父执行/完整参数和候选/数据SHA/CPU/目标、Python精确版本、torch/numpy/onnx/ORT版本、14个直接实现文件SHA。身份不含Run号以便未来直接来源恢复对比，Run授权另行建立；这些文件清单不是全仓冻结证据。

进度/报告内部schema1.1，候选记录增加checkpoint快照。完成时捕获，选优前全部重检，选中模型交付后重检原代未变化；验证值有限非负、完成轮严格整数、验证样本>=2、实际参数数等于无模型架构公式。提取并复用anomaly_parameter_count，预置和完整自定义结构共享计算。身份采用规范JSON摘要并拥有独立副本；源码或依赖变化必须重新判断兼容，不能沿用旧声明跳过训练。此阶段不导入或授权恢复来源，metric真实数值复算/Run终态权威仍待。

新增10项无训练身份/证据测试，使用合成Torch字典只验证真实文件字节，不冒充有效训练模型；覆盖数据/计划变化、owned副本、依赖实现清单、执行身份错误、文件追加损坏、坏record轮次/样本/目标/参数量。连规划24项和真实两候选各1epoch编排4项，38 passed/4.73秒，5条既有Transformer/ONNX警告。Ruff两处import格式自动修正后通过，Python3.8.10先import onnx；真实fit均1epoch，最终交付零更新。

修改anomaly_search_plan/execution、新evidence模块/测试、三基线两记录、接入说明及OPT主待办行。下一步来源进度合同/累计预算/数值复算，再接显式恢复；公开API/新五数组合同登记仍未完成。CNN控制3epoch与Optuna环境授权仍待，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-3：串行候选编排与单模型交付

前轮h2为进展；四基线/AGENTS无匹配衔接，读取既有CNN搜索与发布回滚。按codebase-design复用现有Transformer执行器、通用协作预算及文件事务回滚，不另造模型/训练循环。新增内部execute_anomaly_search；未路由到runner/HTTP。

先验证计划与独立CPU上下文，再原子创建anomaly-search尝试目录；已有目录一律拒绝隐式重启。复制一次NPZ到尝试内，验证ArtifactRef与声明摘要，每个候选和交付前重检副本SHA。候选拥有独立目录、参数/序号/父执行/数据绑定fingerprint，保持训练seed不变；启动前持久记录预留epoch，所有候选/数据固定/交付共享同一个协作时限，不每候选重置。progress记录阶段、候选、选择、预留与用时；异常写failed/canceled并保留原错误类型和检查点，不自动训练重试。

只有全部候选返回有限非负最终轮验证MSE且无交付制品才选优，按误差最小、同分候选顺序选一个。选中候选_require_completed交付，校准/测试/导出不重训。复用现有staging/_publish回滚路径（当前内部文件名仍为CNN前缀，不是模型实现复用），只发布选中模型到Run根onnx/anomaly制品并写完整搜索报告。进度/报告明确resume_supported=false；不是已完成搜索恢复，已有候选检查点供下一阶段显式恢复设计。

新增真实两个d_model=8/16候选，各1epoch/12样本单batch CPU，总Adam.step严格2，独立重新按验证值计算selected_trial；只选中目录有ONNX，两个最终检查点保留，根输出及progress completed、原数据不变，重复调用拒绝且不新增更新。三项模拟训练失败/取消/NaN指标均无根发布、预留1且已有尝试拒绝重启。首次4 failed/2.08秒均在训练前：_budget_check遗漏必需cancellation_token参数；改为(seconds,None)，取消由wrapper按原安全点传播。最终4 passed/4.17秒，5条既有Transformer/ONNX警告，Ruff通过；没有超过每fit2epoch授权。

修改新anomaly_search_execution及测试、三基线/两记录/Transformer说明。未做硬退出/发布故障/自定义多候选/累计恢复/公共Schema/API验收，不能宣称生产HPO完成。下一步固化搜索身份与来源验证、进度恢复和累计预算，再公开五数组合同和接口。CNN控制3epoch及Optuna独立环境授权仍待；无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-2：独立验证集与候选/交付分离

前轮h1为进展；四基线/AGENTS无匹配衔接。检查anomaly_execution和anomaly_data发现原合同仅train/calibration/test，没有validation。不能用校准集或测试集选优，因此新增内部open_anomaly_search_dataset，要求第五数组validation_windows；复用有界映射/形状/有限值/转换/关闭逻辑，原open/load四数组行为不变。验证窗口同(N,T,C)、N>=2且共享T/C，数据方保证正常性及四个窗口集合的来源独立，数值校验不能代替证明。

执行器新增私有_selection_only及_require_completed：候选CPU训练按既有固定轮数最终权重，不擅改为best-epoch；仅对独立validation_windows计算标准化重构MSE并返回样本数/实际参数量，不校准、不读测试指标、不导出。候选恢复只读自身检查点，不从全局或其它Run偷取；坏来源拒绝fresh fallback。完成交付必须已有完整最后轮检查点，禁止重训，使用原校准/测试/ONNX路径；不旋转或清除该候选检查点，保留后续搜索journal与失败重交付依据。内部模型卡标识严格恢复策略，公开生产单仍不接受hpo。

新7项加原流式读取34项：两家族各1epoch、12样本单batch最小CPU，候选阻断np.quantile/ONNX导出，验证MSE由加载最终权重独立复算；交付禁止Adam.step、真实ONNX存在、恢复轮数1且manifest字节不变。无完整checkpoint交付拒绝；缺失/错shape/NaN验证集拒绝但普通合同忽略额外成员；验证映射关闭、训练统计不混入验证。首次2 failed/39 passed/5.51秒，原因测试错误读取report.training，源码显示训练元数据在base_card；改测试读取正确制品，最终41 passed/4.94秒，10条既有Transformer nested-tensor/ONNX tracing警告。Ruff修测试import格式后通过，末次注释/卡说明改后再静态通过。两轮实际测试均每fit1epoch，没有超预算训练。

修改anomaly_data.py、anomaly_execution.py、新test_anomaly_search_candidate.py、三基线两记录及Transformer接入说明。未实现搜索总编排/累计恢复/公共数据合同/Schema/API，多候选选优与外部团队资料还需接线；内部5数组不是已发布dataset contract。下一步串行有限候选编排与验证集选优、只交付选中最终模型。CNN控制3epoch及Optuna独立环境授权仍待，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01h-1：Transformer有限搜索候选规划

前轮g15为进展；重读四基线/主待办/AGENTS无匹配，确认OPT-01其它架构HPO仍缺口，转入Transformer主线，不重复CNN控制测试。检查anomaly_execution真实参数解析、transformer_architecture结构合同与CNN既有有限搜索；不重写模型或复制演示结构。

新增内部service/anomaly_search_plan.plan_anomaly_search(context)，复用真实_parameters验证每个候选。hpo固定search_space/max_trials/timeout_seconds/seed；候选列表每维1..16、积≤256、实际数1..16、预留epochs×count≤256、时间1..3600秒、搜索seed uint32，与训练seed分离。预置可搜索lr/batch_size/d_model/n_heads/n_layers/ffn_dim/dropout，自定义仅lr/batch_size/完整component_definition；不搜索threshold_quantile、seq_len、测试数据或训练seed，不承诺阈值优化。实际执行仍拒绝hpo。

先验证基准与全部笛卡尔组合再确定性洗牌，随机采样不能隐藏坏头数/宽度/巨大结构。复用结构上限并核对≤5M参数、单样本注意力元素≤16777216，非RSS保证。自定义同id/version不得对应不同摘要；每个返回候选为独立深拷贝且移除hpo，结构定义不展开为重复的结构字段，现有执行解析可直接消费。父权重更新不与本版搜索混合，多种子/并行/多目标及扩展架构搜索仍后续，不将阶段边界替代整体目标。

新增纯规划24项，验证无模型构造、确定性/训练seed不变/输入和候选隔离、完整自定义定义/执行解析兼容、身份冲突、所有候选校验、非法阈值/窗口/seed搜索、规模和预算。24 passed/1.81秒；Ruff首次测试import格式一处，修正后两文件通过。无读取数据/训练/评估/导出，未开放HTTP或搜索执行。修改新规划器/测试、Transformer接入说明、三基线/两记录。下一步内部候选执行仅用验证重构误差选优，并隔离校准/测试/交付；随后持久恢复、Schema/API与最小CPU验收，不能直接把规划器称作HPO完成。CNN控制3epoch及Optuna独立环境授权仍待；本轮无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-15：完整验收待授权用例与数值边界

前轮g14为进展；本轮四基线/AGENTS无匹配衔接，准备test_cnn_control_training_opt_in.py。默认skip，需明确授权后设置DSNNML_ALLOW_CONTROLLED_CNN_3_EPOCHS=1才能执行；环境变量本身不构成用户授权。本轮只--collect-only，1 test collected/3.19秒，没有运行测试体，更未把收集当验收通过。

待执行方案：固定合成ONNX策略、channels=[2]、9个训练样本、每epoch一个batch；连续3epoch，与第二轮动作落盘后中断（2epoch）加同Run恢复1epoch比较。检查第二轮lr_next供第三轮使用、原子快照内动作和梯度、无中途发布、resumed_from_epoch2、最终/最佳权重、Adam moments、history、物理指标和ONNX字节等价。合成常量策略即使通过也不能证明学习控制收益或生产资格。未扩张CPU授权，未设置开关。

检查数值边界时补_real的超大Python整数OverflowError处理，返回非有限数判定；非法建议按明确stop/hold_last，记录可JSON安全序列化，超大配置值按ValueError拒绝。新增正负10**1000建议及最大值、决策审计覆盖。规则/决策联合62 passed/2.04秒，Ruff四文件通过，Python3.8.10先import onnx。修改parameter_control及两测试、新待授权验收测试、三基线/两记录/说明。没有fit/backward/step。下一步处理不需扩大训练授权的资格/预算入站及剩余主线，受控完整训练验收和Optuna独立环境授权仍待，不重复询问。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-14：真实存储重开与缺控制器拒绝回退

前轮g13为进展；本轮四基线、AGENTS无匹配及实际store/数据统计源码衔接。新增实际CNN模型、数据统计、真实RunCheckpointStore的重开测试：epoch2、BatchNorm计数和Adam moments均手工合成，明确不代表权重更新历史；使用当前训练fingerprint/控制身份与规范参数，由生产执行器重新读取并验证，然后在cnn_before_training取消。

成功分支确证控制状态last_epoch2/current=.02、活Adam lr=.02及合成step恢复；负例分别改optimizer lr、history lr_next、training fingerprint，均拒绝且未attach控制会话。额外缺controller分支发现普通内置CNN允许不兼容检查点fresh fallback的原有语义可能误用在受控检查点上，新增明确拒绝：发现control_snapshot或受控合同而没有控制器时，不得隐式重新训练。普通非受控检查点行为未改。

所有分支禁止Adam.step且assert原manifest逐字节未变、无card发布。新重开5项加适配器14项=19 passed、1 deselected/4.75秒，deselected为普通1epoch训练回归；Ruff两文件通过。Python3.8.10先import onnx，无fit/backward/step。此证据覆盖真实存储及执行器恢复接线，不覆盖实际中断/训练等价/断电或控制收益。修改cnn_execution.py、新test_cnn_control_reopen.py及三基线/两记录/接入说明。下一步继续完善受控恢复与固定策略入站资格，完整3epoch验收及独立Optuna环境仍待授权；不重复要求继续。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-13：预热与权重更新安全点预算

前轮g12为进展；本轮四基线与AGENTS无匹配核对。实际代码此前只在到期决策读取剩余秒，预热阶段可能尚未检查即更新权重。新增CNNControlSession.check_budget，有限正数校验，读取可信调用者余额，不缓存为新预算、不重置；CNN循环check_training串联原取消门禁和可选控制预算。

检查点覆盖训练数据统计、训练前、batch前后、梯度采集后optimizer.step前、验证batch、快照准备前及epoch结束。普通训练仍只调用原取消门禁，不调用控制预算；控制专属step前和保存前检查不影响普通路径。不在文件提交与内存应用之间插入预算检查，保留已提交动作的一致性。仍是协作检查，不能打断正在运行的单次算子/ORT；读取/导出/发布非训练阶段尚不是此预算合同，权威持久累计账本由调用方负责，不能宣称整个Run硬限时。

新增余额0/负数/NaN/inf/bool均在预热前拒绝且禁止Adam.step的执行器测试，以及余额2→1→0逐次从owner读取、不重置测试。专项14 passed、1 deselected/4.12秒，deselected为普通1epoch训练回归，避免无必要重复训练；Ruff三文件通过，Python3.8.10先import onnx。本轮无fit/backward/step，受控仍未完整训练验收。修改cnn_control/cnn_execution/测试及三基线两记录、接入说明。下一步推进受控恢复及资格/预算入站设计；3epoch实际训练授权与独立Optuna环境授权仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-12：CNN实际训练安全点接线

前轮g11为进展，本轮读取四基线/AGENTS无匹配、实际CNN执行/恢复/导出和架构构建。使用codebase-design保持循环负责真实数据采集、适配器负责提交。新增内部CNNControlSession(initial, fixed_policy, remaining_seconds)，只接受固定ONNX策略，可信调用方负责资格与持久剩余预算；适配器不创建/重置预算，不宣称全局超时账本。架构SHA覆盖解析后的结构定义或channels/kernel_size、输入输出变量与网格尺寸，与已加载策略目标再比对。

execute_cnn_field新增私有_controller，不增加订单/HTTP字段；首批仅独立CPU、epoch级、同Run恢复，不接受HPO、incremental、时序、外部ONNX初始化或跨Run源。保留这些扩展为后续工作而非删除产品目标。控制身份必须匹配Run/node，控制原计划/策略身份加入训练fingerprint；恢复使用前批受控校验且禁止坏状态fresh fallback，单次会话attach后不可复用。反向传播后、optimizer.step前读取所有可训练参数的dense CPU梯度L2，最终观测为末batch值，不修改grad；拒绝缺失/非有限梯度。

验证结束后，同一save_progress路径处理新轮决策或普通快照：策略动作lr_next/outcome先更新待落盘history，连候选optimizer/control快照同步保存后再改内存history及lr。控制stop保存终态后抛出，阻止继续训练和模型发布；取消/超时/保存错误传播，保存结果不确定仍fence。普通调用无梯度额外采集/策略执行，history固定lr不变；训练报告明确内部控制合同和身份。剩余时间回调仅为观测/决策门禁，训练全程预算仍需调用方安全点和持久账本，不把它误称强制超时。

测试首轮48 passed/4.31秒，新增stop/预算/保存退出分支后最终68 passed/4.38秒。两次均含普通CNN 1epoch、1batch最小CPU训练并导出真实ONNX（分别独立临时目录，不是受控3epoch）；受控入口只运行到cnn_before_training取消，未执行backward/step。其余使用手工梯度与合成epoch3 Adam记录，验证保存历史可重放、梯度不变、坏梯度/范围拒绝、stop/预算/失败fence。Ruff曾发现测试import顺序一处，apply_patch修正后四文件通过。未执行受控完整训练/恢复/效果验收，不能据此认定生产控制器完成。

修改新cnn_control.py/测试、cnn_execution.py、control_policy.py及三基线/两记录/接入说明。下一步补控制实际最小训练恢复和预算/资格入站设计；此前3epoch与Optuna独立环境授权仍待，不重复询问。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-11：CNN受控恢复合同接入现有验证器

前轮g10为进展；本轮四基线和AGENTS无匹配核对，读取cnn_execution._validate_epoch_state的完整字段、history、Adam矩/RNG校验。原验证器强制每轮lr和Adam参数组等于初始值，不能直接用于受控训练。

新增内部cnn_control_history.validate_control_history：按相邻轮lr→lr_next重放accepted/hold_last/not_due，限定决策时机，核对损失/字段/有限数、完成轮数及终态快照，stop不允许恢复。它证明记录一致性而非模型确实产生该动作，来源验证仍必要。现有CNN验证器新增仅内部显式control_initial/control_identity参数，使用cnn-controlled-epoch-v1，要求CPU、epoch级、非incremental及原始轮数/lr一致；普通调用不接受控制字段且保持固定lr规则。受控路径仅将预期Adam组lr改为独立验证快照中的当前值，其余参数、moment、步数、模型/最佳模型、归一化和随机数校验照旧。

测试使用Linear模型和手工合成Adam moments/epoch历史，无fit/backward/optimizer.step，不能宣称CNN训练链路通过。覆盖预热/决策/间隔/最终轮、accepted与hold_last、history改动、缺历史、负二阶矩、Adam eps变更、快照lr冲突、合同混用、batch/GPU拒绝；额外普通合同通过及lr改动拒绝。初轮68 passed/2.79秒，补普通回归后最终69 passed/2.71秒，Ruff三文件通过，Python3.8.10先import onnx。修改新增history模块/测试、cnn_execution及三基线/两记录/接入说明；未接执行循环或HTTP，尚未验证实际梯度观测/策略控制/中断恢复。下一步在同一epoch保存路径接控制执行并补真实最小验收，3epoch授权仍待。无GPU运行/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-10：非决策轮检查点补齐

前轮g9为实质进展。本轮重读四基线、AGENTS无匹配，检查cnn_execution._execute_dataset实际训练/验证/save_progress及恢复源码；发现控制提交器只有决策提交，预热、间隔、最终轮尚无统一快照路径，不能直接宣称完整训练接入。

新增ControlCommitter.save_progress(checkpoint, save, cancellation_token=None)，不调用策略、不改lr；绑定当前活optimizer全部lr与控制状态，复用严格codec确认完成轮已包含最近必需决策。深拷贝payload、覆盖优化器与UTF-8快照，control_decision=None表示此代没有新决策而非复用调用者动作。保存开始前取消检查，开始后fence，保存异常须权威恢复，stop后拒绝普通进度。模型张量、训练进度单调性及来源仍归训练所有者验证，方法不替代完整CNN恢复校验。

新增10项零步测试，含epoch0/1/2真实临时RunCheckpointStore save/load、epoch4及最终8合成状态、跳过必需动作拒绝、保存异常fence、stop拒绝；epoch数字均合成元数据，未执行训练。control_commit/control_checkpoint联合45 passed/2.68秒，Ruff两文件通过，Python3.8.10先import onnx。修改提交器/测试及三基线两记录、接入说明。尚未把控制接入生产CNN循环：其恢复校验固定lr、history字段和batch进度也必须协调，不能仅加回调即开放HTTP。下一步完成训练合同与采集接入；3epoch训练和Optuna独立环境仍待授权，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-9：固定策略适用范围绑定

前轮仅核实定时任务和持续目标，无开发进展；本轮重新读取四基线、AGENTS搜索无匹配，保留大量未提交改动。按codebase-design将范围校验集中在固定策略加载器；新增必填target_component、target_architecture_sha256、initial_control，由可信配方提供，禁止把模型自述当授权。模型元数据必须精确匹配，初始控制计划以asdict→sort_keys=True、separators=(',',':')、allow_nan=False的UTF-8 JSON计算SHA256，包含初始lr及全部配置。架构摘要由调用者从权威架构取得，加载器不推断架构内容。

每次决策前复核不可变配置；current/last_epoch/stopped属于进度，但last_epoch=0时current必须等于初始值。配置冲突在策略异常回退捕获之外拒绝，不产生stop/hold_last动作；合法决策后lr变化允许。普通内部回调仍不是已认证策略。兼容性匹配不证明业务适用性、奖励质量或生产资格，尚无生产训练调用方。

修改control_policy.py、control_decision.py、test_control_policy.py、CNN自动调参接入指南及三基线/两记录。新测试覆盖组件/架构/控制计划不符且禁止创建ORT session、运行配置漂移且禁止推理、合法进度允许lr改变。真实合成固定ORT策略、决策、提交器、真实临时checkpoint、观测和仲裁联合121 passed/2.81秒；Ruff三文件通过，Python3.8.10，先import onnx。无optimizer.step或真实训练，不证明控制收益/中断训练恢复/生产HTTP。下一步接实际训练安全点与受控配置，不重复开发已完成HPO；3epoch最小训练及独立Optuna环境仍待授权。本轮无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-8：真实检查点重开与安全序列化修复

前轮提交器为进展；四基线/AGENTS无匹配衔接。新增ControlCommitter.from_checkpoint从已可信且模型验证过的payload恢复控制状态，随后加载新optimizer；加载失败须丢弃该optimizer。增加临时RunCheckpointStore真实save/load，成功及文件写完回调报错两分支，合成epoch3元数据，零optimizer.step。

首次联合2 failed、33 passed/2.49秒，实际load返回checkpoint_load_failed。按diagnosing-bugs技能建立原始红测试并缩小到BytesIO中torch.save({'control_snapshot':b'{}'})与weights_only=True加载，报Unsupported global _codecs.encode；等价字符串成功，排除模型/优化器/文件摘要作为必要原因。读取CONTEXT、相关恢复源码，未改远程ADR。保留安全加载，不允许不安全pickle、不添加codec白名单。

修复仅训练payload将独立codec bytes转UTF-8 str，restore_control_training_state严格要求有界文本再转回codec；不兼容此前未发布bytes字段，不迁移用户文件。独立encode/restore仍bytes。实际重开校验模型张量不变、新lr=.02、last_epoch3；文件已提交但回调异常时旧对象fence/旧内存lr=.01，新对象从文件恢复=.02，同轮动作不重复，坏状态先拒绝不改optimizer。

最终原始循环35 passed/2.48秒，Ruff通过。前轮g7末次复查4 passed/2.32秒仅历史补记。无调试日志或落盘临时脚本需删除。此bug说明内存回调不足以证明安全序列化，应保留真实store回归。修改control_commit/control_checkpoint及两测试、三基线和两记录。未实际训练、未证明进程崩溃/断电，3epoch授权仍待；下一步整合内部控制说明和策略适用范围/资格门禁。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-7：保存先于内存更新及不确定结果隔离

前轮固定ORT适配为进展；四基线/AGENTS无匹配衔接，3epoch授权仍未收到。使用codebase-design把保存副作用集中到内部ControlCommitter。调用者必须独占训练安全点，停止所有权重更新；检查活优化器全部参数组lr与旧控制状态一致，评估建议并准备独立payload副本，嵌入候选optimizer_state_dict、control_snapshot及control_decision。完成epoch严格整数并与观测一致。

先调用注入的同步save，再改内存lr和控制状态；进入save前fence，任何保存异常（包括写后报错）保持fence，不能在旧对象盲重试，应读取权威检查点重建。save后到内存更新之间不插入取消检查，避免人为制造已提交却继续旧状态；提交前仍检查取消。磁盘动作记录applied=false描述当时尚未修改内存，成功返回记录applied=true，不改既有持久记录。stop返回停止状态，不能继续控制，训练所有者后续须落实停训。

新增零步真实Adam测试4项：保存时旧lr，payload可经restore_control_training_state读取新lr；输入payload不变；保存前失败/模拟写后失败均旧内存且重复提交被fence；活optimizer冲突不调用策略/保存。连快照32 passed/2.43秒，Ruff通过，无optimizer.step、无训练。最后完成epoch类型门禁追加后专项复查另记工具结果。测试save为内存捕获/异常注入，不是文件原子提交或断电证明。

修改新提交器/测试、三基线及两记录。尚未接生产训练，持久保存须复用实际RunCheckpointStore、完整模型和优化器张量验证/来源授权另有责任；不能凭回调成功认定任意外部存储可靠。下一步真实临时检查点保存/恢复（仍零训练）及统一内部说明，实际3epoch待授权，整体未完成。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-6：有界固定ONNX策略加载

前轮决策链为进展；本轮四基线/AGENTS无匹配衔接，3epoch授权尚未收到，不扩大训练。使用codebase-design将固定制品适配与决策/优化器分离，新增control_policy.FixedLearningRatePolicy。加载≤1MiB bytes并比对独立identity SHA；元数据精确purpose=training_controller、策略id/version、观测合同、absolute-lr-v1及gradient_measurement=last-training-batch-preclip-l2，不把业务SAC或原型fixture直接当训练控制策略。

输入固定float32[1,9]，FEATURES依次为完成epoch、前轮/本轮trainMSE、前轮/本轮validationMSE、末训练batch裁剪前梯度L2、当前lr、剩余epochs/seconds；输出[1,1]绝对学习率。归一化/动作变换必须内置于被摘要绑定的图，不隐式猜测。限制≤32节点、≤65536权重元素、静态中间张量≤4096元素、标准opset13..17、Gemm/Relu/Tanh/Sigmoid/Identity/Add/Mul，禁止外部数据/函数/训练图/子图等。ORT显式CPU、单线程；这些上限不是恶意模型执行沙箱或硬超时。

决策链对该真实适配器强制其加载identity与动作identity相同；一般内部测试回调仍不是已绑定策略。真实合成Gemm固定权重（零权重+.02偏置）推理→仲裁accepted/applied=false通过，身份副本修改无影响、换身份拒绝；摘要/用途/外部权重/Loop/形状/NaN拒绝。最终24 passed/1.89秒、Ruff导入排序修复通过，无训练。首次24 passed/1.87秒后增加成功决策链断言再运行，未把两次计数相加。

修改新策略实现/测试、decision身份门禁、三基线和两记录。尚无学习策略收益/独立资格/生产注册、训练适配/控制权写入或HTTP；3epoch实际训练仍未执行。下一步明确固定策略资格与模型适用范围、接动作证据和优化器保存边界。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-5：只产出建议的内部控制决策链

前轮观测合同为进展；四基线/AGENTS无匹配衔接。使用codebase-design将策略调用与优化器写入分离，新增control_decision.evaluate_control_decision。重新通过观测builder校验不可变观测的字段/epoch/lr/剩余预算与当前状态，调用内部可信函数返回绝对标量lr，不隐式映射SAC动作或裁剪。策略前后及返回前共用协作时间/取消检查；CancellationRequested/TimeoutError不转为回退，普通策略异常按既有fallback决策。

返回新控制状态与JSON安全记录，含身份、观测、before/after、建议值、结果/原因和applied=false；NaN/Inf/非标量不写入JSON建议值，异常仅记有界类型不记可能敏感message。不写优化器/文件、不执行策略学习；传入identity只是调用方标签，尚无制品字节与回调代码绑定、资格验证，不能称固定策略已经可信加载。

新增17项合成回调检查，与规则/快照/观测联合96 passed/2.54秒，Ruff通过。覆盖合法建议、双fallback、异常信息隔离、篡改观测先拒绝、策略后取消/超时不采纳，无训练。修改新增实现/测试、三基线及两记录。

实际策略控制至少需要3epoch：最早1轮预热+1轮间隔在第2轮决策，第3轮才有权重更新。已向用户异步请求最小3epoch CNN合成CPU及中断恢复对照授权，未执行、未扩大现有2epoch范围；等待期间可继续固定策略加载与资格门禁等安全开发。下一步真实策略制品绑定、动作/优化器原子检查点与受控训练适配；整体仍未完成。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-4：训练控制观测的数据合同

前轮优化器一致性为进展；本轮四基线/AGENTS无匹配衔接。读取参考原型确认loss-trend-gradient-budget-v1是fixture_only样例而非真实策略规范；现有trainer日志有train_loss/val_loss/lr，没有完整梯度观测，不能捏造或把最终测试回流。使用codebase-design分离观测校验与训练采集，新增training/control_observation.py的dsnnml-lr-observation-v1内部合同，不复用演示策略名冒充适配。

build_control_observation只接受两相邻完整轮的精确字段epoch/train_mse/validation_mse（标准化MSE非任意损失）、有限非负显式梯度L2、有限剩余协作时间。复用仲裁时机/终态检查，返回不可变原单位观测（前后损失、当前lr、剩余epochs/seconds）；拒绝额外test字段/非法值/无梯度/预算耗尽。不决定策略向量顺序、缩放、奖励或动作映射，不证明调用方真的使用正确数据分区；可信训练适配仍待，梯度的具体轮内采集约定也须与策略绑定后才能接入。

新增13项合成标量检查，与规则/快照联合79 passed/2.45秒，Ruff通过。无训练、无策略推理、无学习率写入。修改新增模块/测试、三基线和两记录。下一步固定策略适用范围与观测/动作映射绑定、动作证据和训练适配准入；生产训练控制器、实际收益、恢复/HTTP均未完成。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-3：控制与优化器学习率/进度一致性

前轮控制编解码为进展；本轮四基线/AGENTS无匹配衔接。检查发现此前只拒绝未来控制epoch，仍可能接受落后的控制状态。restore_control_checkpoint现在明确检查点提交发生于本轮应有决策之后，last_epoch必须等于截至completed_epoch的最近计划控制轮；末轮不允许新动作，使用前一合法轮；stop后不能继续完成训练轮。

新增restore_control_training_state，仅读已可信解码的训练payload，复用completed_epoch/control_snapshot核验，拒绝stop续训；要求optimizer_state_dict.param_groups为1..64组且每组有限标量lr与控制状态严格相同。不改优化器、不读文件/加载pickle、不验证完整优化器张量或Run来源，后者仍由既有模型恢复流程负责。不是已接通生产恢复。

联合规则/快照66 passed/2.45秒，Ruff通过。新增最近决策缺失、最终轮、stop后前进、多组lr差异/缺失/NaN/bool/超限，以及真实torch.optim.Adam.state_dict只读检查；仅创建一元素参数与优化器，不做任何训练/step。修改control_checkpoint.py、测试、三基线和两记录。

下一步固定策略观测合同及单轮动作证据，再核对训练适配前置条件。当前没有控制策略资格验证/学习/HTTP，未改变现有生产学习率行为；仍需完整版本、真实Optuna与外部环境验证。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-2：控制状态与独立来源事实绑定

前轮仲裁规则为进展；四基线/AGENTS无匹配衔接。继续使用codebase-design的纯决策/副作用分离，新增training/control_checkpoint.py。encode_control_checkpoint/restore_control_checkpoint提供≤8192字节JSON、精确字段、重复键拒绝，不用pickle、不写文件；绑定调用方独立提供的源run/node/candidate与固定policy id/version/sha256，策略摘要仅身份不是资格认证。

恢复要求独立初始LearningRateControl及训练完成epoch，重新构造并校验初始/当前状态；配置不可变，决策epoch不能超出训练完成epoch，未决策初态不能带修改后的lr或stop，hold_last不能伪装stop。返回不可变状态，已消费epoch仍拒绝重复动作。必须未来嵌入同一可信训练checkpoint并核对optimizer学习率/策略资格/来源授权，当前未接，不能仅凭快照自洽宣称可恢复或可信。

新增纯字节测试15项，与仲裁规则联合53 passed/1.90秒：初态/正常/stop往返、下一计划轮、同轮拒绝、来源/策略逐字段不匹配、配置篡改、bool进度/未来进度、NaN/未知字段/重复键/超限/权威epoch不符拒绝。Ruff通过，无训练。修改新增模块/测试、三基线及两记录。

下一步观测输入与固定策略适配、优化器/控制状态同检查点一致性；尚未进行SAC控制器学习、策略资格、实际恢复、HTTP或新训练行为。完整发布及真实TPE/外部环境仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01g-1：内部训练参数控制权与终态合同

前轮多种子预算为进展；本轮四基线/AGENTS无匹配衔接。依据原产品受控学习率目标核对trainer余弦调度与CNN执行入口，不复制原型JavaScript或将业务SAC当训练控制器。使用codebase-design技能把纯决策与实际优化器写入分离，新增training/parameter_control.py，当前没有生产调用点，不能宣称训练已接入。

LearningRateControl不可变状态检查有限正上下界与初值、warmup/interval保留后续权重更新、scheduler=none唯一写者、HPO初始化须显式handoff。decide仅接受controller、running、新的计划epoch且非最后轮；重复/倒退/终态动作拒绝。越界/非有限/非数值动作不裁剪、不更改现学习率，按stop或hold_last记录已消费决策边界；stop后不可继续。合法动作返回新状态，不执行Torch更新。

tests/training/test_parameter_control.py纯规则38 passed/1.83秒，Ruff通过，覆盖冲突、交接、终态、调度时机、非法动作两回退及原状态不变。修改新增实现/测试、三基线及两记录。下一步固定策略身份/适用范围及观测合同、与检查点共同持久化的动作证据，之后才考虑受控训练适配。政策资格验证/策略学习/恢复重放/HTTP仍未实现，dataclass不是可信授权或持久恢复证据。本轮未训练、不改学习率生产行为，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01f-2：多种子评估共享预算

前轮通用预算为源码进展；本轮四基线/AGENTS无匹配衔接。抽取training.hpo._budget_check供optimize与evaluate_seeded_candidates共用；后者新增可选timeout_seconds/cancellation_token，一个monotonic起点覆盖全部候选×种子、统计和选优，目标前后及返回前检查，不在每个种子重置。缺省行为保持，回调失败/取消/超时不返回部分优胜结果，不能抢占在途目标，也没有持久恢复账本。

新增确定性时钟验证跨候选到第3调用耗尽、取消后不调用第二seed、非法预算拒绝、完整统计结果不变。联合test_hpo/test_seeded_hpo/test_hpo_budget：96 passed、1 skipped/1.93秒，纯标量无训练；skip仍是真实Optuna未安装。Ruff通过。CNN选择器使用seeded工具读取已经核验的指标，并非在其中训练；其已有外层搜索deadline未更换，也未加HTTP新字段。

修改hpo.py、seeded_hpo.py、budget测试、CNN接入指南的独立通用库说明、三基线和两记录。指南示例仅本地标量，明确生产入口与库边界。下一步按原需求继续训练参数控制权/终态动作合同核对，固定控制策略资格与训练适配仍未实现，不把业务SAC复用为已完成控制器。真实TPE、完整冻结回归/干净环境/外部验收仍待；无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01f-1：通用搜索的协作预算与取消

前轮新服务对象恢复为有限进展；本轮衔接四基线/AGENTS无匹配，转回整体OPT实际缺口。核对通用training/hpo.py原无时间预算/取消入口，CNN生产有限搜索已有独立预算，不重复替换。参考原型中的控制器范围仅作为需求，不复制演示JS，不将业务SAC当训练控制器；原交接zip本次未在Downloads发现，未伪称重新读取。

optimize新增可选timeout_seconds（有限正数，拒绝bool）与cancellation_token（既有raise_if_requested合同），以monotonic计整个调用；目标前后以及最终返回前检查，随机与可选Optuna共用包装。超时/取消抛出，不把过时结果选为成功、不启动后续目标；不能抢占在途目标，不能当硬终止或持久恢复账本。默认无预算/取消时采样结果保持一致。未开放新HTTP字段、不改变CNN训练路径、不安装依赖。

新tests/training/test_hpo_budget.py含非法预算、目标耗尽后停止、回调取消、模拟可选后端检查、默认结果一致。联合test_hpo：66 passed、1 skipped/1.96秒，纯标量无训练；skip是Optuna缺失，适配替身只证明包装边界不是TPE算法通过。Ruff通过。

修改hpo.py、新测试、三基线及两记录。下一步补通用库调用说明与预算在种子评估等适配入口的传播核对；训练控制权仲裁尚未实现、真实Optuna验证待授权环境，完整发布/目标环境仍未验。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-43：新服务对象的并行恢复及合同校准

前轮双槽混合恢复为进展；四基线/AGENTS无匹配衔接。扩展test_cnn_parallel_publish_exit为partial/complete/new_service。仅新增new_service实测：真实节点发布完成后exit23，关闭来源TestClient，使用相同临时jobs/SQLite创建全新create_app（默认生产runner，没有测试故障注册表），确认manager对象不同及源failed；HTTP预检/retry、reuse、无新增epoch、累计预算1、ONNX checker、源全文件SHA不变均通过。再关闭并创建第三服务对象，读得子succeeded、源failed。1 passed、2 deselected/25.95秒，来源仅1epoch CPU。

明确范围：应用与manager对象重建，不是独立服务器进程启动/崩溃/断电验证；不能把串行历史跨进程记录当本次并行证据。核对参数/准入/报告合同，16 passed/4.47秒（无训练），含workers类型/默认/种子总数、设备格式组合拒绝、只读来源与actual_recovery仍待检查标签。Ruff通过。

修正execution/pipeline/delivery的过时模块注释，不改运行行为。注意实现身份按源码字节计算，注释改动也会使之前版本检查点身份不匹配；不迁移或放宽身份。真实训练验收发生在注释调整前，之后只运行上述无训练合同检查，不冒称最终字节全量训练验证。修改三个模块注释、发布测试、三基线和两记录。

下一步回到OPT-01整体剩余能力及版本收敛，独立进程重建尚待、TPE安装授权尚缺、延迟显存/组合控制及其它架构未开放；避免无限扩展等价故障小批次。完整冻结回归与干净Python3.8/目标环境验收仍未完成，无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-42：双槽完成与部分完成混合恢复

前轮单槽混合恢复为有限进展；本轮四基线/AGENTS无匹配衔接。扩展test_cnn_parallel_mixed_retry.py的partial=True，来源与重试均公共workers=2。测试包装目标与journal回调：trial2实际首epoch检查点经父登记确认后在受控worker中有界等待30秒，父继续处理trial1，出现completed/有指针reserved后抛测试异常并回收owned进程；若trial1先完成则在trial2登记时触发。不靠运行速度碰运气，不阻塞父调度，协调超时会失败。

每候选epochs=2；来源trial1完成2epoch、trial2完成1epoch，日志max_workers2、completed/reserved、第二指针epoch1、退出记录2、预留4。HTTP预检与恢复通过，新Run动作reuse/resume[1,0]、额外预算0/1、累计预留5（非实际训练5轮）、epoch事件0/1，首候选记录一致，delivered、ONNX checker及源全文件SHA不变。只跑新增分支1 passed、1 deselected/27.67秒，Ruff通过，不重复旧分支训练。

修改测试、三基线和两记录；同时校准待办OPT-01旧行的并行状态。生产实现直接复用，无算法修改。下一步按搜索整体出口核对API/Schema/错误边界与跨服务恢复，避免无限细分已有窗口；TPE/真实延迟显存/其它架构/控制仲裁、完整冻结回归、干净Python3.8与目标环境仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-41：完成与未开始候选的混合恢复

前轮多架构竞争验收为进展；四基线/AGENTS无匹配衔接。新增test_cnn_parallel_mixed_retry.py，复用现有执行器、真实SQLite/监督/HTTP预检，不修改生产实现。为确定性停在首候选完成且第二候选未预留的位置，测试来源显式调用内部execute_parallel_search(max_workers=1)，原订单hpo.workers=2；完成回调先正常登记再抛测试异常。此处是单槽故障夹具，不能作为双槽源真实交错证据。

来源一候选1epoch后failed，日志completed/pending、已预留1；HTTP预检eligible、retry新Run走公共双槽路径，动作reuse/start，额外预留0/1、累计2，目标两个候选epoch事件分别0/1，复用指标记录完全一致，delivered、ONNX checker通过、源全文件SHA不变。实际1 passed/26.27秒，Ruff通过，无扩大单次训练轮数。

修改新增测试、三基线及两记录。下一步双槽来源的完成/部分完成混合恢复及未开始候选边界，不将本次单槽夹具替代；任意自定义架构竞争、完整发布回归与干净/外部环境仍待。无GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-40：不同规模架构的双目标HTTP竞争

前轮发布硬退出验收为进展；本轮四基线/AGENTS无匹配衔接。检查select_cnn_search/_multi_selection与有界候选规划，原实现已有多架构参数量核验和非支配集合筛选，直接复用，不改训练行为或重复实现选优。

扩展tests/service/test_cnn_parallel_http_retry.py参数architecture_multi，搜索channels=[[2],[4]]，两个候选各1epoch，双目标验证标准化MSE与可训练参数量，提前声明参数量优先。测试不调用生产Pareto函数计算期望：逐目标支配关系独立计算，报告集合一致；按Conv(2→w,3×3)+bias+BatchNorm仿射+Linear(w→2)独立公式23w+2验证实际计数48/94，选择channels=[2]、参数量48，不用test选优。

保留真实HTTP失败来源、坏凭据409不新增Run、预检后事务CAS变化409、恢复两个候选均reuse且累计预算2、ONNX checker与幂等重放检查。只跑新增分支1 passed、2 deselected/29.54秒；Ruff通过，无依赖安装/GPU/压力/部署/迁库/commit/push。两候选均为内置受控通道架构，不能扩称任意component_definition或多种子多架构组合均已验收。

修改HTTPretry测试、两接入规范、三基线和两记录。下一步真实混合候选恢复（完成/部分完成，随后未开始候选）；完整发布回归、干净环境与外部验收仍待，目标active。

## 2026-10-07 OPT-01e-39：发布硬退出的真实HTTP重新交付

前轮未登记提交窗口为开发进展；本轮衔接四基线，AGENTS无匹配，保留所有未提交改动。核对_publish逐文件提交及parallel delivery先delivering后delivered逻辑，已有监督/恢复实现覆盖此窗口，未重复修改算法或训练行为。

新增tests/service/test_cnn_parallel_publish_exit.py，两个测试各一候选一epoch CPU。仅替换并行根目录_publish入口：用实际_publish发布首个ONNX后os._exit(23)，或实际发布全部文件后os._exit(23)。因此前者有部分产物无report，后者全产物已落盘但未返回结果；两者原Run均failed、日志delivering、候选completed，真实owned Job active=0，硬退出凭据观察表为空。

HTTP预检与retry通过，新Run不同id、动作reuse、预算1、没有新增epoch事件、delivered、ONNX checker通过。前后对源Run所有文件SHA比对一致，源Run状态仍failed，不把已存在模型升级成成功。实际2 passed/48.86秒，Ruff仅导入排序修复通过，未重跑训练。该故障注入覆盖首文件后和全文件后，不宣称每个系统调用崩溃/服务整体重启已覆盖。

接入说明强调failed Run可能保留磁盘产物，外部团队不能按文件存在/扫描目录认定交付成功，应依据权威Run成功与交付引用。复用既有能力，无新前后端工程。修改新增测试、两接入规范、三基线和两记录。下一步混合候选状态和多架构竞争；完整发布回归、干净环境及外部验收仍待。无GPU/压力/部署/依赖安装/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-38：监督封存未登记检查点并通过HTTP恢复

衔接四基线、AGENTS无匹配及未提交改动，接续会话23570取得10 passed/10.12秒（source/window/supervision，无训练），未重复启动。定时任务保持暂停、目标active。

cnn_parallel_supervision将owned空Job后的提交窗口双读封存到schema_version=1.1凭据（最大2MiB），读方重新观察并比较；普通失败commit_window=null。旧1.0凭据不兼容，不迁移或重写旧文件。cnn_parallel_source只在重验硬退出证明后生成内存有效候选指针，原journal字节与摘要不变，仍核对身份/进度/预算/manifest/payload。cnn_search_numerical使用同一计划source_candidates；并行实现身份加入commit_window模块摘要。

HTTPresume新增hard_unrecorded：子候选完成epoch1保存、父节点record_progress登记前os._exit(23)，真实Windows Job树清空（total>=2）。原日志running/reserved、pointer=null，监督表仅trial1/epoch1；HTTP预检eligible、retry新Run动作resume/[1,0]，只新增1epoch，累计预留预算3，ONNX checker通过，源全部文件SHA不变。仅新增分支1 passed、3 deselected/26.67秒，原2epoch最小CPU范围。封存checkpoint_bytes篡改拒绝1 passed/3.01秒（合成证据）。Ruff通过。

修改supervision/source/numerical/execution四实现、hard_source/HTTPresume两测试、两接入规范、三基线及两记录。未运行GPU/压力/部署/安装/迁库/commit/push。孤立或不完整文件、进度回退、同进度换代仍拒绝，不宣称任意崩溃可续训。下一步真实发布硬退出的新Run重新交付，再补混合候选、多架构竞争；全量发布及外部环境未验，目标active。

## 2026-10-07 OPT-01e-37：未确认完整代次的有界只读观察

前轮已登记硬退出恢复为进展；四基线/AGENTS无匹配衔接。检查既有串行commit_window发现其也明确拒绝未登记代次，不能宣称可直接复用放行。新增cnn_parallel_commit_window.observe_parallel_commit_window：实际candidate计划≤16、Run/node/参数/fingerprint匹配，逐候选固定manifest名；不遍历发现任意模型，不从pending候选接受检查点；目录不重定向、≤128项、禁止额外resume指针；先读受限manifest并扣总字节512MiB，再hash实际payload。复用checkpoint_snapshot检查清单身份/文件/摘要/进度，观察期间manifest字节一致。

completed候选必须维持原指针；reserved候选只返回此前未登记或进度前进的完整代次。进度回退、同进度不同代次拒绝（不能将不明确重写猜作最新）。返回observations与checkpoint_bytes、recovery_authorized=false；不改原日志、不加载Torch、不改变当前恢复准入。来源退出与真实归属必须由外层监督方另行证明，并在使用前封存结果。

新增合成字节测试7 passed/1.94秒：首次未确认epoch1、从已登记epoch1前进epoch2、日志不变；未预留/回退/同进度替换/指纹错误/payload变化/超过总字节上限拒绝。Ruff通过，非真实训练或进程退出验收。

修改新观察器和测试、三基线及两记录。下一步监督凭据封存观察表，读方重验并导出有效候选视图、数值预检使用同一视图，再做checkpoint写盘但父日志未更新的HTTP硬退出验收。发布窗口等仍待；无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-36：已登记检查点硬退出HTTP恢复

前轮硬退出凭据为进展，四基线/AGENTS无匹配衔接。inspect_parallel_source新增supervised_exit，只有hard kind时用权威context重建NodeExecutionRequest、再次调用inspect_parallel_failure并比较凭据完整结果及当前日志SHA，才扩展允许running/delivering。不设裸allow布尔，不跳过candidate/manifest/payload字节一致性。evaluated/delivering/delivered仍必须全部completed。返回hard_exit_verified是文件观察结果不是Run授权。authority传入监督证据，recovery仅对已验证硬退出解除phase必须failed/canceled限制；累计预算继续用监督上界，源文件不重写。

合成专项与source/recovery/stopped_authority联合23 passed/6.07秒：普通凭据不能接受running，匹配硬退出可规划start；出现未登记检查点仍拒绝。实际扩展HTTP resume用例hard_epoch：父节点record_progress落盘后os._exit(23)，候选正等待确认，系统回收受控树。断言真实Job active=0、total>=2，源日志仍running；HTTP数值预检/重试通过，动作resume/[1,0]、只新增1epoch、预算3、ONNX通过、源文件SHA不变。1 passed、2 deselected/25.48秒；epochs上限2，不扩大训练。

为避免称未封存日志为terminal，报告checked标签更新为parallel_journal_checkpoint_binding，串行checkpoint_commit_window不变；两分支报告专项另测通过，Ruff通过。标签是本开发中接口校准，不作兼容保留。

修改source、authority、recovery、retry_validation，hard_source新增测试、HTTPresume/报告测试，三基线/两记录。下一步checkpoint已写盘但父日志未登记的窗口、发布硬退出；混合候选/多架构竞争仍待。实际本批仅登记完成窗口，不宣称任意时刻恢复。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-35：未封存并行日志的真实硬退出凭据

前轮重复种子/双目标为进展，四基线/AGENTS无匹配衔接。cnn_parallel_supervision.record_parallel_failure新增明确exitcode：零退出仍要求已验证失败响应与failed/canceled日志；非零对应新kind=cnn_parallel_hard_exit，允许running/evaluated/delivering/delivered等未封存阶段观察，但必须真实owned空Job证据。读方核对kind与退出码语义，绑定原始请求/日志摘要及时间上界；recovery_authorized始终false，未重写日志状态。缺凭据或树不空不能据Run失败推断已停。

NodeProcessExecutor原无响应非零退出分支先尝试并行凭据；不是并行日志则沿用串行record_abnormal_exit，旧路径未改语义。仅在启动前不存在hpo目录时记录，不能归因已有实验目录；源凭据仍exclusive写，失败保留原worker异常。

真实无训练专项用测试拥有的节点os._exit(23)，观察树为空且日志仍running；普通inspect_parallel_source继续拒绝not terminal，说明本批未放行硬退出恢复。正常失败/硬退出两分支均检测摘要及活动进程数改变。与串行supervision非训练子集联合17 passed、2 deselected/11.92秒，Ruff通过。显式排除串行实际训练及写凭据失败训练用例；无训练子进程被杀测试，不冒充该场景已验证。

修改cnn_parallel_supervision.py、node_worker.py、test_cnn_parallel_supervision.py、三基线和两记录。下一步绑定硬退出凭据下的检查点提交窗口、预算及新Run计划，再做拥有候选进程的最小CPU硬退出验收；发布窗口/混合状态仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-34：重复种子与双目标并行恢复

前轮batch恢复/报告为进展，四基线/AGENTS无匹配衔接。发现选择器strategy会覆盖初始parallel_seeded_finite_candidates，这是选优含义不应承担执行方式。cnn_parallel_delivery明确追加execution_mode=parallel，保留选择器strategy。无训练行为变化。

HTTP测试新增seeded_multi分支，1个架构候选×种子17/29各1epoch、aggregation=mean、预声明delivery_seed29、目标validation_standardized_mse与trainable_parameter_count、字典序选择。来源发布失败，坏凭据拒绝、事务CAS拒绝、正常数值预检/恢复和幂等重放沿用真实HTTP检查；两个候选均reuse、预算2，ONNX checker通过。报告strategy=Pareto、execution_mode=parallel、selected_trial2、seed29、均值与逐种子损失一致、不用test选优。1 passed、1 deselected/29.74秒，仅运行新增分支。只有1架构候选，非支配集合[1]不证明多架构排序。

新增并行上限按seed展开测试：2组×9种子18次并行拒绝，同配置workers1可计划18次；合同联合12 passed/3.12秒，无训练，Ruff通过。修改delivery、HTTP测试、contract测试、两接入规范、三基线及两记录。

下一步转入硬退出/未封存并行日志的监督恢复及发布窗口处理；混合候选状态、多架构竞争仍列待验，不能以本轮替代。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-33：HTTP批次恢复与搜索恢复说明

前轮轮边界HTTP为进展，四基线/AGENTS无匹配衔接。本轮扩展test_cnn_parallel_http_resume参数化epoch/batch，只实际运行新增batch项：checkpoint_interval_batches=1、单候选总2epoch，在完整首batch记录后有序异常；POST retry/validate及retry使用真实控制库/隔离节点/数值预检。恢复动作resume/[0,1]，完成两个epoch事件，phase=delivered，reserved=3（预算非实际训练轮数）、ONNX checker通过、源全文件SHA不变。1 passed、1 deselected/26.66秒；epoch项本轮未重复运行，其证据在前轮。

cnn_parallel_delivery新增报告recovery和summary.search_recovery，独立说明fresh/retry、source_run_id、prior_reserved_epochs/prior_elapsed_seconds及每候选actions/progress/追加预扣。完整深拷贝防止报告与账本共享可变引用。源进度和选中完成检查点再次导出时的resumed_from_epoch不同，避免前端将导出阶段进度误当搜索恢复点。单目标报告schema_version到1.1，复合选择报告仍沿用选择器自己的版本。没有改训练/选择逻辑。

修改cnn_parallel_delivery.py、test_cnn_parallel_http_resume.py，两接入规范、三基线、两记录；Ruff通过。实证是单候选完整batch，不是参数更新中间恢复，也不证明混合并发/硬退出。下一步混合状态、重复种子/多目标报告核对，硬退出与发布窗口仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-32：未完成候选HTTP轮边界续训

前轮CAS拒绝及报告修正为进展，四基线/AGENTS无匹配衔接。新增test_cnn_parallel_http_resume，临时FastAPI/SQLite/真实隔离节点和候选进程，workers2但计划仅1候选、epochs2。测试runner在来源ParallelSearchJournal.record_progress完成持久化后注入异常，恢复runner回到execute_cnn_field真实公开分流。来源保存epoch1进度并退出，HTTP retry/validate同时核验实际权威与数值状态、返回parallel_terminal_journal且不再声明checkpoint_commit_window。

实际POST retry创建新Run成功交付；日志动作resume、required_progress=[1,0]，只记录1个新epoch事件，reserved_epochs=3（原预留2+重放预扣1，不是训练3轮），phase=delivered。ONNX checker通过，来源所有文件SHA256不变。1 passed/25.56秒，.venv38 Python3.8，Ruff仅导入排序修复后通过，未重复训练。

修改新增测试、三基线与两记录；这是首次正式HTTP未完成候选数值resume的证据，区别此前内部恢复和HTTP完成候选reuse。单候选不证明并发中混合状态；轮边界不证明batch中间恢复；注入有序异常不证明硬退出。下一步真实batch/混合来源及重复种子/多目标、报告来源信息，随后处理硬退出和发布提交窗口。不GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-31：来源事务竞争拒绝与预检报告准确性

前轮范围前置/双候选HTTP为进展；四基线/AGENTS无匹配衔接。扩展真实HTTP测试，在文件/数值/recheck已完成、reserve_retry真正开始前，由测试钩子只修改临时SQLite来源Run的error字段；原reserve_retry执行BEGIN IMMEDIATE并比较完整观察记录，返回409。断言新id无数据库Run、无磁盘目录、任务列表不变，finally恢复来源记录。之后同一来源正常retry成功、两个候选reuse、预算2、ONNX通过，幂等键重放无新增Run。来源两个候选各1epoch，无额外候选训练。

本轮1 passed/31.01秒。属于HTTP→JobManager→真实SQLite事务证据，不是仅调用repository单测；时间窗口为确定性注入，不冒充压力或真实竞争负载。

检查响应发现并行沿用串行checkpoint_commit_window已检查标签，超出实证。JobManager传hpo_parallel标记；retry_validation改为parallel_terminal_journal，保留not_fully_evaluated及actual_recovery待验；串行标签不变。新增两分支报告单测2 passed/1.84秒，无训练，Ruff通过。没有宣称发布崩溃窗口已完成。

修改job_manager.py、retry_validation.py、test_cnn_parallel_http_retry.py、test_parallel_retry_report.py及三基线/两记录。下一步HTTP部分检查点resume、重复种子/多目标与报告校准；硬退出和发布提交窗口仍待。无GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-30：并行范围前置拒绝与双候选HTTP验收

前轮公开选择/事务首链为进展，四基线/AGENTS无匹配衔接。新增cnn_parallel_admission.validate_parallel_order，在JobManager.submit_production_order和_build_submission_info设备resolve/订单预留前运行：workers2只接受独立CNN、显式cpu、onnx，不默认降级、不调用GPU训练。workers1保持原路径；限制是当前服务支持范围，不表示其它场景已实现。

实际扩展test_cnn_parallel_http_retry为2候选各1epoch。来源发布失败后先破坏临时监督凭据，retry返回409且/jobs不变，再恢复测试文件；正常validate+retry成功，新Run两个候选reuse，reserved_epochs=2，ONNX checker通过；相同幂等键再次POST返回原job_id且列表不变。异常注入仅测试拥有的临时文件，finally恢复。联合test_cnn_parallel_contract的设备/交付/组合范围、workers类型/默认计划，共12 passed/29.55秒，Ruff通过。范围拒绝新增用例是函数级验证，不冒充4种HTTP拒绝专项；双候选训练及重试为真实HTTP/SQLite/隔离worker。

修改cnn_parallel_admission.py、job_manager.py、test_cnn_parallel_http_retry.py、test_cnn_parallel_contract.py，两个接入规范、三基线及两记录。下一步来源CAS变更不预留、部分检查点HTTP续训、重复种子/多目标与报告门禁核对。硬退出未封存和发布提交窗口仍未完成。本批不GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-29：公开选择与HTTP重试事务首链

前轮数值预检为进展，四基线/AGENTS无匹配衔接。cnn_search Schema与计划支持workers整数1/2（拒绝bool/float/string/null），默认1串行，2走现有CPU隔离并行pipeline；包含repetitions的总评估≤16。未更改候选顺序或参数内容。cnn_execution按显式字段分流，默认串行不变。

JobManager._prepare_retry对workers2调用prepare_parallel_retry_admission和限时数值preview，后置recheck；retry保留guard，不将其写入Run JSON，在reserve_retry事务内比较来源及全部祖先records，再以reserved=True入队。幂等已有Run沿用原返回；失败来源不能通过串行预检绕过。公开字段先支持独立CNN/CPU/ONNX接入，平台/组合与参数的早期联动拒绝尚需进一步核对，不能宣称全部设备场景就绪。

本轮真实HTTP专项：临时app/SQLite、实际隔离worker，1候选1epoch；自定义测试runner仅在来源发布前注入失败，retry用execute_cnn_field默认分流。POST生产单202、失败、retry/validate eligible、retry202、新Run成功，日志reuse、reserved1、ONNX checker通过。1 passed/27.93秒。参数默认等价/错误类型及仓储回归18 passed/3.97秒，无训练；Ruff仅测试导入排序修复，生产修改检查无其它问题。未重复训练。

修改cnn_search.py、cnn_execution.py、job_manager.py；新增test_cnn_parallel_http_retry.py、test_cnn_parallel_contract.py；CNN自定义架构HPO接入指南、前端参数配置规范、三基线与两记录。下一步多候选真实HTTP与坏证据不入队/来源CAS变化/幂等专项，设备及组合入口约束、报告状态对齐；硬退出未封存及发布窗口仍待。无GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-28：并行候选数值预检复用

前轮来源单独审计为进展；四基线/AGENTS无匹配衔接。cnn_search_numerical.inspect_numerical增加内部parallel模式，通过prepare_parallel_retry_admission取得权威来源/祖先/预算，绑定expected.sources+plan，再将并行completed/reserved候选规范化为既有记录循环；pending无payload不加载。与串行共用zip膨胀限制、torch.load(weights_only=True)、训练身份/数据/设备匹配、_validate_epoch_state（模型/优化器/归一化/进度）、已完成指标一致性和RNG保护，不另造训练标准。前后重新审计来源，输出仍recovery_authorized=false。

cnn_search_preview沿用同一单槽、45秒限时子进程，将parallel模式明确传递到CLI；父进程再核对来源摘要/计划。不训练、不导出、不写源，临时scratch由既有TemporaryDirectory管理。并行identity增加共享数值模块摘要，代码规则改变后旧实验身份拒绝复用。

扩展真实SQLite/隔离节点测试，在来源1epoch发布失败后先通过限时子进程preview，checked_trials为epoch1/batch0，再走实际恢复导出；源文件不变。与既有串行数值专项联合13 passed/71.29秒，覆盖weights NaN、optimizer step、超时、数据/实现改变、无训练/导出/保存调用以及RNG不变。串行fixture含两种初始化策略的最小首batch硬退出，全部在既有CPU预算内；不能称整批无训练。Ruff仅导入排序修复后通过，未重复运行训练。

修改cnn_search_numerical.py、cnn_search_preview.py、cnn_parallel_execution.py、test_cnn_parallel_sqlite_retry.py及三基线/两记录。下一步接JobManager并行预检分支和事务观察记录，再开放明确并行Schema/执行分流与HTTP验收。尚未多候选部分完成数值专项、并行数值篡改拒绝专测、硬退出/发布窗口。不GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-27：子Run预留前的来源单独审计

前轮真实控制库恢复验收为进展；本轮四基线/AGENTS无匹配衔接。authority三个既有函数增加source_only模式：首条也必须failed、全部为来源且最多32级，不要求running子Run；禁止同时传active_context，保留原执行模式行为。重建context和停止证据返回原仓储records，供后续创建重试Run时事务CAS比对。阶段/监督/身份/文件检查不绕过、不从来源日志构造虚假订单。

新增prepare_parallel_retry_admission，核对显式order与仓储订单完全相等，对当前真实source context作只读下一次恢复预算预览，不创建假子Run、不写目录或数据库。私有_source_preview只解除目标运行身份关系要求，不解除来源身份、祖先、预算、检查点校验；执行入口仍用原严格child模式。返回resume_authorized=false，待checkpoint_payload、transactional_retry_reservation、execution_recheck。

新增test_cnn_parallel_admission：仓储读取钩子要求仅root，预检不得查询child；记录/文件不变，计划prior=10，返回根记录；来源改变时recheck拒绝，订单不符及非failed拒绝。与stopped_authority、recovery、supervised_budget联合20 passed/7.05秒，现有Python3.8，Ruff通过，无训练。证据为合成仓储/退出结构，不是新增HTTP验收。

修改cnn_parallel_authority.py、cnn_parallel_recovery.py、test_cnn_parallel_admission.py、三基线和两记录。需求OPT-01e重试准入前置。下一步无训练数值checkpoint预检、JobManager事务接入，公开Schema/默认runner未改。硬退出/发布窗口仍待，无GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-26：真实控制库与隔离进程恢复验收

前轮内部入口开发为进展；衔接四基线/AGENTS无匹配。新增test_cnn_parallel_sqlite_retry，使用临时目录真实ProductionOrderRepository建立订单和Run，NodeProcessExecutor真实spawn外层节点、候选worker；StageManifestStore实际生成失败stage，监督方实际生成空Job退出凭据。不是模拟仓储，也不是生产库操作；Run状态转换由测试控制，不冒充完整JobManager/HTTP调度。

来源使用最小合成CNN数据、1候选1epoch；仅在最终_publish前注入受控失败，节点正常返回错误并产生监督凭据。新Run执行execute_parallel_search经ReadOnlyRunRepository、完整来源/阶段/监督/身份审计及预算扣减，候选reuse、完成检查点导出；断言新Run无epoch事件、reserved仍1、继承耗时等于来源监督上界、phase=delivered、ONNX checker通过，来源目录所有文件SHA256不变。

本轮实际命令.venv38/Scripts/python.exe -c "import onnx, pytest; raise SystemExit(pytest.main(['tests/service/test_cnn_parallel_sqlite_retry.py','-q']))"，1 passed/18.76秒；Ruff仅导入排序修复后通过，未额外重复训练。本用例仅1候选，双候选并发证据属于前批，不能据此声称新增并发压力验收。修改上述测试、三基线及两记录；需求OPT-01e真实控制库恢复验收，证明上一批内部恢复入口可执行。

下一步已定位JobManager.prepare_retry仍调用串行inspect_hpo_retry/preview_hpo_numerical，必须补并行预留前来源检查（此时还没有running子Run，不能直接使用执行时适配器），再接公开配置及HTTP。未完成硬退出/未封存日志与发布提交窗口。无GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-25：内部恢复入口与执行安全点来源复核

前轮监督预算接通为进展，四基线/AGENTS无匹配衔接。cnn_parallel_pipeline遇resume_source_run_id不再只报未接通，而使用工作区父目录control_plane.sqlite3的既有ReadOnlyRunRepository（mode=ro，不建库/迁移），调用prepare_parallel_service_recovery并核对活动context；候选来源context/祖先/监督证据只从适配结果取得。仍未注册公共runner或开放Schema。数据库缺失、来源不符不能回退fresh。

候选执行新增authority_recheck，在初始化、每次候选预留前、结果登记前、最终封存前运行；原deliver_parallel_candidate已有最终发布复核，现在入口实际传入同一闭包。来源变化失败会封存新attempt、清理已有worker，不能继续预留。pipeline起点传入候选started_at，初始数据库/来源审计也计入本次总时间，不因进入执行函数重置时钟。恢复payload继续由现有CNN数值校验负责，不凭来源凭据跳过。

本轮tests/service/test_cnn_parallel_pipeline_retry.py：真实缺库mode=ro报错且无新数据库/hpo目录；模拟仓储接完整适配，调度前将来源failed改running，before_start复核拒绝，日志failed、reserved=0、prior=10。与supervised_budget和execution非训练项联合16 passed、1 deselected/6.19秒，Ruff通过。没有训练；仓储替身测试不能证明真实SQLite/HTTP端到端恢复。修改pipeline、execution、上述测试、三基线及两记录。

下一步使用真实控制库和实际隔离节点验证失败来源→恢复→导出，之后接JobManager重试准入和公开并行参数。硬退出未封存日志及发布窗口仍待。无GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-24：监督耗时逐级累计与执行预算扣减

前轮来源联合校验为进展，四基线/AGENTS无匹配衔接。plan_parallel_recovery新增内部supervised_sources输入（仅服务适配器提供），逐级绑定来源日志摘要与监督凭据摘要对应的耗时上界，要求有限且不小于该attempt日志耗时。累计值为已经核对祖先计划的inherited prior加本attempt监督上界；用替换而非叠加避免同一次执行重复计费。继续逐字段检查继承账本与祖先计划一致，缺任何来源证据拒绝、不回退日志计费。无监督输入的既有内部实验路径保持原合同，不作为生产授权。

prepare_parallel_service_recovery连接权威来源/阶段/退出/文件校验与预算计划，执行后recheck，仍resume_authorized=false。evaluate_cnn_candidates传递同一监督证据生成计划，将修正累计耗时写继承账本并扣减真实调度timeout；没有source context时拒绝监督预算。未接公共HTTP，未将任意调用者dict当成授权。

本轮测试：首次预算/恢复12 passed/5.70秒；接候选入口后预算/恢复/来源阶段联合18 passed/6.61秒，.venv38 Python3.8，onnx先导入沿用REL-02规避。全部无训练：两次模拟监督10+20秒仅累计30秒、剩余90秒；祖先改为11秒拒绝既有继承账本；缺证据、摘要错、耗时低估、NaN、120秒耗尽拒绝。候选启动替身收到<=110秒，日志prior=10、total>=10、reserved=0，明确未spawn/训练。Ruff导入排序修复后通过。

修改：dsnnml/service/cnn_parallel_recovery.py、cnn_parallel_execution.py；tests/service/test_cnn_parallel_supervised_budget.py；三基线及两开发记录。需求OPT-01e累计预算。下一步把服务适配器和持续recheck接到真实生产恢复入口、验收最小CPU/HTTP；硬退出未封存日志、发布窗口、公开并行参数仍未完成。不GPU/压力/安装/部署/迁库/commit/push，目标active。

## 2026-10-07 OPT-01e-23：正式来源合同与停止证据联合校验

前轮外层监督开发为进展；本轮四基线/AGENTS无匹配衔接。cnn_parallel_authority.inspect_parallel_stopped_sources从现有仓储/磁盘来源链重建全部context，不接受日志自报执行参数；逐级来源stage必须failed、cache_reusable严格false，component/node/stage/fingerprint/request/envelope/inputs/runtime逐字段匹配。读取外层监督请求/空Job凭据并绑定摘要，再执行现有inspect_parallel_source（含数据环境/实现身份与检查点字节核验）；两次观察一致才能返回，保存stage字节和receipt摘要供后续recheck。返回resume_authorized=false，明确待累计预算/数值payload/执行准入。parallel_search_identity加入authority源码摘要，避免变更校验规则后继续旧实验身份。

新增test_cnn_parallel_stopped_authority：合成仓储和退出凭据、真实订单图编译，验证只读无写、stage字节改变被recheck发现、stage错Run/原始请求改变/凭据缺失/来源状态改变均拒绝。联合现有authority专项首次12 passed/5.38秒；加入实现摘要及Ruff导入排序修复后最终12 passed/4.06秒。无训练、无真实进程及HTTP，本轮模拟退出结构不得冒充外层真实观测（该观测属于前轮证据）。

修改：dsnnml/service/cnn_parallel_authority.py、cnn_parallel_execution.py，tests/service/test_cnn_parallel_stopped_authority.py，三基线及两开发记录。需求OPT-01e恢复来源授权前置核对。下一步把监督elapsed upper bound逐级纳入恢复累计账本，继续连接实际生产执行及HTTP；硬退出、未封存并行日志和发布窗口仍待。不GPU/压力/安装/部署/迁库/commit/push，持续目标active。

## 2026-10-07 OPT-01e-22：正常失败的外层监督退出证据

前轮索引修复与嵌套验收为进展；本轮衔接四基线、AGENTS检查无匹配。新增cnn_parallel_supervision，NodeProcessExecutor仅在启动前没有hpo目录、节点进程已join且exitcode=0、响应身份通过并报告failed/canceled时尝试记录并行证据。先观察持有的Windows Job句柄为空，再将原始NodeExecutionRequest和并行日志摘要独占写入parallel-supervised-request.json / parallel-supervised-exit.json。不存在并行日志不产生凭据；写证据异常只告警，不覆盖原始失败。未触及现有串行异常退出凭据合同。

process_tree.observe_owned_windows_job_exit和validate_tree_observation增加显式allow_success选项，默认仍拒绝exitcode=0；并行“业务执行失败但节点正常返回”入口才开启。读取器校验唯一本地attempt、请求字节、日志摘要、终态/身份/单attempt时间上界、真实监督记录结构及二次读取一致性；永远recovery_authorized=false，不将结构验证当独立进程所有权证明。并行实现身份增加监督模块和node_worker源码摘要。

本轮真实无训练节点专项先1 passed/6.70秒：合成失败日志，真实owned进程退出与空Job观测；修改日志字节、活动进程数均拒绝。之后.venv38/Scripts/python.exe -c "import onnx, pytest; raise SystemExit(pytest.main(['tests/service/test_cnn_parallel_supervision.py','tests/service/test_cnn_search_supervision.py','tests/service/test_cnn_search_exit_evidence.py','-q']))"联合52 passed/18.43秒。联合含既有最小CNN CPU首batch检查点后硬退出及写证据失败测试，不能称整批无训练。六个本批Python文件Ruff通过，未压力循环、GPU、安装、部署、迁库、commit/push。

变更：dsnnml/service/{cnn_parallel_supervision,cnn_parallel_execution,node_worker,process_tree,cnn_search_supervision}.py；tests/service/test_cnn_parallel_supervision.py；三基线及两开发记录。需求OPT-01e外层生命周期证据。尚未接入正式Run/失败stage联合授权；监督耗时上界还须替换来源attempt时间并计入链式累计预算，不能直接沿用当前日志耗时获得更多预算。硬退出/未封存并行日志、发布提交窗口与公共Schema/HTTP仍待。下一步绑定来源阶段和权威请求、累计预算，之后再开放恢复入口。持续目标active。

## 2026-10-07 OPT-01e-21：嵌套节点交付与共享索引初始化竞争

衔接四基线、CONTEXT及适用AGENTS检查（无匹配）；前轮实现/失败现场属于进展。使用diagnosing-bugs定位，不重新训练扩大预算。新增cnn_parallel_pipeline.execute_parallel_search内部入口，只接受fresh CPU、最多16候选/2 worker；独占创建Run/hpo，拒绝来源重试及同Run再次执行，不注册默认生产runner。并行身份增加pipeline和checkpoint_index源码摘要，代码变更后旧实验恢复身份会不匹配并拒绝；不降级绕过。

原始嵌套节点测试实际失败database is locked。无训练双线程同步首次初始化先1 passed/5.55秒，后联合复现同错误并定位checkpoint_index.py的PRAGMA journal_mode = WAL（该轮8 passed/1 failed，18.27秒）。这是实测初始化竞争证据，不能证明更早没有错误摘要的历史失败同源。新增父进程初始化契约测试先失败（1 failed/6 deselected，4.53秒），再由_prepare_payloads在启动子进程前完成共享attempt索引。索引自身仅对WAL模式切换的精确database is locked错误执行有截止重试，其他错误立即抛出；初始化连接在提交/回滚后关闭。未改表结构、未迁库、未调整优化器或训练语义。测试覆盖超时/非锁异常立即失败；不声称消除所有数据库锁情形。

最终本轮命令：.venv38/Scripts/python.exe -c "import onnx, pytest; raise SystemExit(pytest.main(['tests/service/test_checkpoint_index_startup.py','tests/service/test_checkpoint_index.py','tests/service/test_cnn_parallel_node.py','tests/service/test_cnn_parallel_execution.py','-q']))"，21 passed/19.55秒。现有NodeProcessExecutor隔离内运行两个各1epoch合成CPU候选，选择后导出、CPUExecutionProvider实际推理形状(1,2)且有限；同Run重复请求拒绝，全部Run文件摘要不变。所有本批Python文件Ruff通过。诊断无临时日志；并发最小复现保留为回归测试，不运行压力循环。

修改：dsnnml/service/{checkpoint_index,cnn_parallel_execution,cnn_parallel_pipeline}.py；tests/service/{test_checkpoint_index_startup,test_cnn_parallel_execution,test_cnn_parallel_node}.py；三状态基线、本回流记录及HPO搜索恢复开发记录。需求OPT-01e内部并行执行与嵌套生命周期。证据仅本机Windows/Python3.8最小CPU；不是HTTP全链验收或跨平台通过。下一步继续绑定生产Run/阶段/停止凭据与恢复准入，再开放Schema/HTTP；根发布与终态日志硬中断窗口仍未解决。REL-02仍仅onnx导入顺序规避，无GPU/安装/部署/迁库/commit/push。持续目标保持active。

## 2026-10-07 OPT-01e-20：交付耗时封存与失败后全候选复用

前轮选择交付为进展，本轮四基线/AGENTS无结果衔接。ParallelSearchJournal.delivery_transition约束evaluated→delivering→delivered/failed/canceled，均用同一时间账本更新；终态不可重复交付。交付包装器异常时记录失败、保留原异常及日志异常说明；delivering未封存来源继续拒绝读取。来源审计允许delivered但恢复计划仍只允许failed/canceled。交付deadline在身份重验前建立，核对耗时计入。

扩展真实CPU交付专项：首次正常选择只导出一次；另一次在最终根目录_publish前注入失败，失败日志耗时增长且无根ONNX，目标新Run两个候选均reuse、无epoch事件、累计reserved仍2，然后成功交付、ONNX checker通过，源日志不变。2 passed/14.88秒，Ruff通过；每个新训练候选仅1epoch，没有对复用候选训练。

未解决的明确窗口：根产物发布后、delivered日志提交前发生硬中断或写失败，可能已有产物但日志仍delivering；当前拒绝自动恢复，不冒充事务原子发布。生产Run/外层进程/阶段证明组合、公开Schema和HTTP仍未开放。下一步组合权威生产执行准入与窄范围端到端测试，随后处理该提交窗口。不GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-19：并行候选选择和单一模型交付

前轮退出证据为进展，本轮四基线/AGENTS无结果衔接。检查node_worker确认当前外层响应后join/退出码及异常finalizer存在，但并行生产阶段证明仍未组合。新增cnn_parallel_delivery.py：要求matching evaluated日志、完整worker_exits及搜索身份，重验全部候选checkpoint，复用select_cnn_search的验证指标/多目标/多种子逻辑，execute_cnn_field(_require_completed=True)只从选中终点恢复后评估导出。发布前再次重验checkpoint/数据环境，可调用authority_recheck，复用既有staging/_publish生成根onnx/native/report/card和ArtifactRef。实现身份摘要补交付模块。

新增test_cnn_parallel_delivery.py：两候选各1epoch CPU，交付父进程Adam.step替换为必失败断言仍完成，torch.onnx.export恰好一次，选择验证最优、test_used_for_selection=false、resumed_from_epoch1，根卡包含HPO记录且只有被选候选有ONNX。1 passed/7.36秒，ONNX checker、Ruff通过；未做真实业务精度或本轮ORT数值对齐。

尚缺：交付开始/结束/失败耗时持久记录及相应恢复，当前evaluated日志时间只覆盖候选阶段，不能据此开放重试；外层监督/阶段与Run授权组合及HTTP仍未接入。根产物发布复用已有逻辑，不另建业务资产系统。未GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-18：候选回收后的实际退出记录

前轮权威上下文为进展，本轮四基线/AGENTS无结果衔接。parallel_hpo的_release从自有Process句柄读取pid/exitcode，_release_all收集已回收记录；只有所有清理成功才record_cleanup，失败不发布完整退出声明。cnn_parallel_execution将回调接ParallelSearchJournal.record_worker_exits，日志1.3新增worker_exits，验证候选编号唯一/范围及PID/退出码类型，记录后不再允许reserve；来源读取校验结构。

新增成功/候选失败的真实句柄退出检查，以及注入清理失败不得发布声明的检查；真实CNN各1epoch专项确认退出编号[0,1]落盘。两个测试文件联合20 passed/28.75秒，六Python文件Ruff通过。不是清理失败后仍强行标记终态的恢复授权；未观察到的异常路径保持缺证据。

边界：日志记录是父端观察，不是签名证明，也不是整个外层节点进程已退出。生产准入还需权威Run/阶段/外层监督证据及source journal摘要绑定；不以PID存活查询替代句柄所有权。回调禁止派生后代，未扩展成任意进程树认证。下一步组合生产准入，再接选择交付和HTTP。未GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-17：权威订单执行上下文重建

前轮Run一致性为进展，本轮四基线/AGENTS无结果衔接。cnn_parallel_authority新增reconstruct_parallel_contexts，先检查Run链，再从各自权威order编译ModelGraph/ExecutionPlanner/Profile、精确training_data绑定、execution_config_digest和现有CNN执行合同3.0 stage_fingerprint，生成NodeExecutionEnvelope、独立Run工作目录及内部executor/来源/延迟清理metadata。可接active_context核对envelope、runtime、request_id、指纹和节点/输入；末尾再次recheck仓储/磁盘记录。

扩展test_cnn_parallel_authority.py，使用注入仓储+完整有效CNN图和最小NPZ但不训练：父子envelope相同、目录/来源隔离、活动参数篡改拒绝、磁盘未改。7 passed/3.51秒，Ruff两处导入排序修复后通过。不是实际数据库/HTTP授权验收，也未读取搜索日志来推导可信参数；返回resume_authorized仍false。

下一步与停止进程事实、阶段执行证据及源日志审计组合后再调用内部恢复，随后接选择交付及公开Schema/API。当前正式生产运行未改变，未GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-16：服务Run来源链权威记录一致性

前轮多次恢复为进展，本轮四基线/AGENTS无结果衔接，阅读JobManager.prepare_retry只允许FAILED来源及既有supervised authority。新增cnn_parallel_authority.py：注入repository.get_run_with_order，沿source_job_id最多当前+32祖先检查，当前running、祖先failed、普通CPU/ONNX独立CNN HPO、同一订单/root、attempt逐级减一、根attempt1且root=自身。读取受限无重定向order/status快照与仓储记录核对，前后双读并返回后续可调用recheck；不创建Run、不迁库、不加载模型。

新增test_cnn_parallel_authority.py：注入仓储+临时磁盘，覆盖只读、变化重验、订单/attempt/root/磁盘不一致与循环，6 passed/2.05秒，Ruff通过。不是实际数据库或生产HTTP授权验收；resume_authorized=false，明确execution_context、stopped_workers、source_journals和checkpoint_payload仍待检查。失败状态不证明工作进程退出，不能绕过现有监督事实。

下一步根据权威订单构造节点envelope/runtime上下文，并在执行接入处结合进程退出/阶段证据和日志审计，之后接候选选择交付及HTTP。未训练/GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-15：多次重试来源链与真实恢复

前轮完成候选复用为进展，本轮四基线/AGENTS无结果衔接。plan_parallel_recovery接受内部ancestor_contexts，逐级用可信调用者传入context核对同级工作区、唯一attempt、数据环境、来源摘要及继承前预算/耗时/动作；不从日志反向生成可信context。限制32来源，拒绝循环/缺失祖先/未声明却有继承账本，以及尚未导入的继承pending候选fresh回退。evaluate传递祖先映射，原首次流程不变。依然需要生产Run所有权/终态/停止事实授权，内部context不是权限凭据。

来源计划专项新增三代合成记录、缺祖先拒绝及祖先耗时篡改拒绝；首次测试代码追加位置错误导致NameError，修正后5 passed/3.21秒，Ruff通过。真实CPU新增两次中断：源训练至epoch1保存后失败；第二尝试恢复保存后再失败；第三尝试恢复至epoch2并首次训练另一候选2epoch。最终1 passed、2 deselected/16.89秒，累计预算2+1+1+2=6，直接源prior=3，两级源全部文件SHA不变，Ruff通过。没有扩大单次fit的2epoch上限；不是32级压力验收。

下一步正式Run状态/来源上下文装配、生产候选选择交付和HTTP受控参数接入，补嵌套监督、异常路径及文档。暂不宣称生产并行完成；未知子进程异常根因仍保留。未GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-14：完成候选不重训的真实复用证据

前轮partial续训为进展，本轮四基线/AGENTS无结果衔接。新增真实CPU专项：源候选训练1epoch、完成登记后注入失败，第二候选尚未启动；目标max_workers2同时复用第一候选并首次训练第二候选1epoch。检查目标reuse候选无epoch事件、checkpoint完整字节与源相同、记录指标相同，源全部文件SHA不变；累计预算1+0+1=2。专项1 passed、1 deselected/9.54秒，Ruff通过；deselected为已有partial专项未重跑。

修正恢复计划核对耗时遗漏：evaluate入口记录单调起点，传ParallelSearchJournal.started_at（有限且不能在未来），deadline与账本本次耗时都包含来源审计。无训练期限/失败封存专项另运行5 passed、1 deselected，具体耗时见本轮工具输出。不重训结论基于事件与字节以及_require_completed实际保护，不仅靠指标一致。

仍待多次重试的来源链审计、正式Run状态授权、HTTP准入及最终选择/发布；当前内部source_context不是授权凭证。未GPU/压力/安装/部署/迁库/commit/push；每次fit1epoch，目标active。


## 2026-10-07 OPT-01e-13：内部首次checkpoint导入与真实CPU续训

前轮账本为进展，本轮四基线/AGENTS无结果衔接。evaluate_cnn_candidates新增内部source_context参数（不是HTTP授权），显式直接来源计划后继承预算/扣来源耗时。子进程复用cnn_search_resume.import_candidate的指纹/字节/归档边界检查，再通过execute_cnn_field的_require_completed/_required_progress校验payload。reuse返回指标需与源完成记录相等；无来源上下文仍拒绝fresh回退，未改现有生产入口。

新增test_cnn_parallel_resume.py：max_workers=1，在第一个候选已保存epoch1后注入父端失败；新Run从该进度继续至epoch2，第二候选首次2epoch。累计预留2+1+2=5，源全部文件SHA不变，未导出ONNX。首次失败暴露导入后提前进度通知与CNN初始化同epoch重存冲突，移除导入通知，改由既有恢复器校验并保存后通知；最终1 passed/12.91秒，Ruff通过。没有放宽同位置内容改变的拒绝规则。

明确边界：本轮实际验收partial+pending，reuse代码存在但尚未真实验收；并行恢复并发2、多次重试、生产Run状态授权/HTTP/交付仍未完成。导入到CNN首次通知前异常会有未登记checkpoint，继续fail-closed，不回退fresh；来源计划核对耗时仍需与整体deadline进一步统一。CPU每次fit不超过2epoch，未GPU/压力/安装/部署/迁库/commit/push。下一步实际验收完成候选复用并接多次重试账本/授权，目标active。


## 2026-10-07 OPT-01e-12：累计预算账本继承

前轮期限修复为进展，本轮四基线/AGENTS无结果衔接。并行内部日志1.2新增inherited_budget及attempt_elapsed_seconds，elapsed_seconds=来源累计耗时+本次观测。inherit_budget只允许身份已绑定且未预留时一次安装，绑定source_run_id及来源日志摘要；恢复动作费用按start全额/resume最多1epoch重放/reuse零追加校验，原reserved_epochs保留，reserve只追加动作费用。校验非法进度/非整数费用/同Run来源/超256及来源少计已有训练；新日志不走旧版本兼容。

来源读取复用费用规则，重算原累计+本次已激活候选费用及耗时等式，未预留动作不提前计为已消耗。新增test_cnn_parallel_budget.py，调整恢复超时测试的总/本次时间字段；四文件联合30 passed/4.68秒，Ruff通过。新增先前费用下界校验后又执行预算专项（以本轮输出为准），无模型训练/导入。

继承方法接收内部已审计计划，不是外部授权接口；来源摘要和Run状态仍需调用方独立验证。计划尚未接入真正import/续训，多次重试禁止回退门禁仍保留，避免将账本原语误标完整恢复。下一步恢复导入与启动协议，再扩展多次重试和HTTP。未GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-11：候选准备与封存统一期限

前轮恢复计划为进展，本轮四基线/AGENTS无结果衔接。修复cnn_parallel_execution原来把全部timeout再次给候选执行器的问题：日志创建后建立统一deadline，身份计算/准备后检查，传剩余时间，末尾身份与检查点核对后封存前再次检查。ParallelSearchJournal.finish可在证据重验后执行check_before_seal并返回已核对记录，消除重复校验和成功封存前的漏检；仍为协作预算，非OS硬实时限额，初始化日志前的准入耗时不计入。

test_cnn_parallel_execution新增可控时钟：身份耗尽不准备/不派发，准备耗尽不派发，30秒准备扣除后仅给90秒；无实际子进程或训练。两文件13 passed、1 deselected/3.77秒，Ruff通过。deselected为本轮刻意不重复的真实CPU专项，不算本轮通过。源码/日志变化保持预算累计方向，不改变默认生产串行。

下一步回到累计恢复账本继承、检查点导入与多次重试；当前恢复计划仍不授权执行，生产HTTP尚未接入。未训练/GPU/压力/安装/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-10：直接来源恢复动作与预算计划

前轮身份绑定为进展，本轮四基线/AGENTS无结果衔接。新增cnn_parallel_recovery.py：显式不同source Run、校验sibling工作区、hpo内唯一32hex attempt，真实parallel_search_identity比较并调用来源字节审计。只接受failed/canceled日志，按已完成reuse、已登记partial resume、pending start生成动作；原reserved_epochs不退款，partial未到最终epoch保守额外预留1epoch，pending计全额；总额不超256，原耗时扣除后须仍有时间。输出来源摘要、所需进度、预计预算，resume_authorized仍false。执行身份摘要补本恢复模块。

当前日志只有新尝试账本；因此source本身带resume_source_run_id时明确拒绝，防止重试的重试清零预算。这是待实现的累计账本门禁，不把首次规划当完整恢复。Run数据库状态/所属订单的正式授权、停止进程证据仍需生产管理器落实，不能只信传入context。

test_cnn_parallel_recovery.py四项4 passed/3.55秒，Ruff通过；真实最小NPZ用于数据身份，checkpoint为合成非Torch字节，没有训练/模型导入，源字节不变、目标无hpo目录。覆盖混合reuse/resume预算、pending预算、预留无检查点拒绝、超时与歧义。未GPU/压力/安装/部署/迁库/commit/push。下一步累计账本继承及检查点导入，再接实际续训与HTTP；目标active。


## 2026-10-07 OPT-01e-9：数据环境身份及准备失败封存

前轮父死亡监督为进展，本轮四基线/AGENTS无结果衔接。并行日志schema1.1加入search_identity，绑定一次后才允许reserve。cnn_parallel_execution复用search_identity的数据校验和平台/依赖信息，并额外绑定并行执行、日志、来源读取、进程树与并行库文件SHA；训练后再次比较。来源只读审计支持expected_identity核对，仍不因此授予恢复权限。尚未正式使用的1.0并行内部日志不添加兼容路径；原串行日志未改。

准备候选目录/序列化请求移到受异常封存保护的流程，避免准备失败留下running日志；取消先检查再绑定。修改三实现及三个测试；联合23 passed/7.98秒，Ruff导入排序自动修复后通过。包括两个候选各1epoch CPU的实际训练、来源身份匹配、合成身份不匹配拒绝，以及注入准备失败后的failed/0预算证据；没有模型导出/GPU/压力/安装/部署/迁库/commit/push。

尚缺直接Run状态授权、累计重放预算及真正checkpoint导入/续训，来源expected_identity只是内容比较不是来源证明。仍有准备耗时并入统一deadline、嵌套Job训练及未知子进程异常根因待处理。下一步沿父日志与直接失败来源建立累计恢复计划，保持不回退fresh训练，之后接生产HTTP与交付。目标active。


## 2026-10-07 OPT-01e-8：并行候选父死亡保护

前轮进度握手为进展，本轮四基线/AGENTS无结果衔接。复用service/process_tree.py现有实现：子进程先arm_parent_death_containment并等待父进程start；Windows父端先create_windows_job，分配失败拒绝启动目标函数，保护建立后才释放；子端等待期间同时观察multiprocessing父进程sentinel，父先退出则不执行。Linux复用prctl父死亡信号，不支持的平台拒绝。父端回收时关闭自有Job后join/terminate，候选仍禁止派生后代，未扩展资源沙箱承诺。

parallel_hpo.py和新增test_parallel_parent_exit.py：原标量11 passed/18.08秒；Windows测试启动自有监督进程及标量候选，打开该候选精确进程句柄，终止该监督进程后等待候选退出，专项1 passed/6.12秒。测试finally仅清理其自有进程/句柄；未用户服务、未模型训练。Ruff导入格式修复后通过。

尚未Linux实际验收、生产节点嵌套Job下CNN训练验收、监督退出证据授权/恢复全链；此前未知子进程异常未定根，不因本专项通过消除。下一步准备失败封存及来源/环境绑定、累计预算与恢复计划，再接生产调度/HTTP。不安装/GPU/压力/部署/迁库/commit/push，目标active。


## 2026-10-07 OPT-01e-7：检查点通知与父进程确认

前轮真实CNN并行候选为进展，本轮四基线/AGENTS无结果衔接。parallel_hpo增加可选record_progress父进程回调；启用时目标函数接收progress()，子进程通过双向Pipe发单调序号后阻塞等待同序号确认。父进程验证序号/上限4096，执行日志回调并重查取消/期限后才确认。登记失败或取消抛出后清理所有自有候选，不能返回部分最优。未启用的标量目标签名不变。

cnn_parallel_execution把execute_cnn_field现有_checkpoint_observer接入协议，父端调用ParallelSearchJournal.record_progress，落实上一批要求的保存代次静止读取，而非并发轮询。新增纯标量暂停/确认检查及登记失败不得继续的真实子进程检查；联合原CPU专项（两候选各1epoch）13 passed/23.94秒，Ruff通过；无模型导出/GPU/压力/安装/部署/迁库/commit/push。

尚未证明父进程突然死亡时无孤儿进程（当前同步父进程异常路径可回收），未覆盖保存完成但通知未登记的硬中断窗口，未接入直接来源授权/累计重试预算/真实续训及HTTP交付。此前一次无摘要子进程异常仍未定根，本轮未复现，不作已解决声明。下一步接监督进程生命周期与准备异常封存，再接来源/恢复计划；默认生产串行行为不变，目标active。


## 2026-10-07 OPT-01e-6：真实CNN候选训练接通内部并行执行器

前轮来源审计为进展，本轮四基线/AGENTS无结果衔接。新增service/cnn_parallel_execution.py：纯CPU显式准入、拒绝resume_source_run_id的fresh回退；按日志候选生成独立工作目录、图参数和执行指纹，用现有ArtifactRef/NodeRuntimeResources序列化重建子进程context，调用execute_cnn_field(selection_only=True)训练并保留检查点。父进程启动前reserve，接收验证损失/最佳epoch/参数量后重新核对checkpoint并complete，全部完成封存evaluated。只返回候选记录，不选择/交付、不接HTTP。parallel_hpo调整为回收该候选进程后调用record_result，避免文件仍有写者；错误响应保留受限摘要供诊断。

新增test_cnn_parallel_execution.py，两个候选各1epoch CPU、独立检查点/无ONNX/来源审计/子进程回收及拒绝retry回退。首次1 failed/10 passed为未创建候选目录，已修复；随后1 failed/1 passed为子进程失败，当时无原因摘要，不能声称根因已解决。补摘要后专项2 passed/6.90秒；再次相同最小CPU预算复验+并行基础11 passed/18.89秒，三个Python文件Ruff通过。两次通过均为当前实测，不掩盖中间未知异常。沿用Windows onnx先导入工作绕行，REL-02仍未解决。

仍待：执行准备异常封存、多partial进度握手、直接来源/环境身份及累计重放预算、监督进程树与父进程死亡、正式HTTP准入与交付/恢复全链。当前失败子进程可能遗留未登记checkpoint，来源审计会拒绝，不自动回退。未GPU/压力/安装/部署/迁库/commit/push。下一步接入父子进程检查点通知/确认与失败证据，未知异常需带摘要再次观测而非标记稳定。目标active。


## 2026-10-07 OPT-01e-5：并行来源有界只读审计

前轮多候选进度为进展，本轮四基线/AGENTS无结果衔接。新增service/cnn_parallel_source.py inspect_parallel_source：调用者提供真实来源context，限定2MiB普通无重定向日志、拒绝重复JSON键/非有限数、精确Schema字段、来源及候选身份、终态与候选状态一致性；reserved_epochs精确等于已预留候选预算，活动数不得超过max_workers。重用checkpoint_snapshot重验全部已登记完成/partial证据；缺指针但目录存在检查点时拒绝，不回退fresh训练。审计前后核对日志字节未变，返回观察摘要和resume_authorized=false。

新增test_cnn_parallel_source.py并抽取日志测试context构造；日志/来源两文件19 passed/2.55秒，三个Python文件Ruff通过。证据全为合成manifest/非Torch字节，不加载模型、不训练、不修改来源；未安装/GPU/压力/部署/迁库/commit/push。

边界：这是停止写入来源的结构/字节审计，不证明来源可信，不授权直接Run恢复，不证明数据环境相同，也不保证检查后文件永不改变。当前版本账本只记录新尝试，尚无累计重试预算/重放导入；后续结合原项目Run状态与search_identity、监督退出事实，先产生明确恢复计划，再连接候选进程及HTTP。实际生产并行尚未实现，目标active。


## 2026-10-07 OPT-01e-4：多候选进度及终态封存

前轮逐候选日志为进展，本轮核对四基线/AGENTS无结果。修改cnn_parallel_journal.py：record_progress分别记录reserved候选的保存代次，拒绝epoch/batch倒退及同位置内容改变；候选指纹按现有执行器算法生成，并在进度/完成登记前与manifest核对。finish支持failed/canceled/evaluated，保留全部候选状态和预算、记录单次尝试单调时钟耗时，封存后不可继续写入；evaluated只代表候选验证完成，不代表交付发布成功。

调用约束：进度快照需要协调子进程暂停写入，终态封存需要自有工作进程全部停止；当前尚未有执行器落实该协议，不能直接并发轮询正在变化的文件。终态不是来源授权，recovery_ready/search_resume_supported仍false；没有恢复入口或自动重训。

test_cnn_parallel_journal.py新增双partial保留、封存不可写、进度倒退/同位置篡改、未全完成拒绝evaluated及跨候选指纹拒绝。初7 passed/2.45秒；补指纹绑定后最终8 passed/2.18秒，Ruff通过。全部是合成manifest及非Torch字节，没有模型训练/恢复；无安装/GPU/压力/部署/迁库/commit/push。下一步实现有界失败来源读取、重验及恢复计划，然后接父子进程进度协议和生产执行器，不以日志完成宣称生产并行完成。目标active。


## 2026-10-07 OPT-01e-3：逐候选持久证据日志

前轮父进程调用点为进展，本轮核对四基线/AGENTS无结果。新增service/cnn_parallel_journal.py，复用真实plan_cnn_search、validate_trial_record及checkpoint_snapshot。单父进程独占新attempt，parallel-search-state.json独立kind/version，不改变串行日志。按候选pending/reserved/completed记录，启动前原子落盘累计epochs（最多256）及并发额度（最多2）；支持乱序完成但选择时按候选编号输出，重复预留/完成拒绝，全部完成后再次核对manifest及checkpoint字节。状态返回副本；持久化异常冻结实例，避免不确定提交后再次预留。

新增tests/service/test_cnn_parallel_journal.py；4 passed/2.29秒，Ruff格式问题修复后通过。测试使用合成manifest和非Torch字节，仅证明日志顺序/副本/重复拒绝/落盘失败冻结/字节篡改拒绝，不证明训练正确或恢复可用。未训练/安装/GPU/压力/部署/迁库/commit/push。

日志明确search_resume_supported=false、recovery_ready=false；尚无重开读取、多partial恢复、来源授权、监督树接入或HTTP并行参数。完成登记必须在候选停止写入后调用；本日志不是多写者数据库。下一步接入逐候选进度快照、失败来源重验与执行器，保留单写者和预算不退款原则。codebase-design用于将持久状态与检查点核对集中到单一日志Interface。目标active。


## 2026-10-07 OPT-01e-2：父进程预算与证据调用点

前轮基础及回收修复为进展。本轮核对四基线，AGENTS搜索无结果。cnn_search_execution逐候选先预留epochs再执行，SearchJournal仅允许len(trials)+1登记、单active_checkpoint；cnn_search_resume强制该连续前缀及单partial。直接换并行循环会破坏恢复证据，因此没有开放HTTP字段或改变串行训练。

修改training/parallel_hpo.py的Interface：before_start(index)在启动前同步执行；record_result(index, values)仅收到已校验目标值的独立列表；均在父进程串行调用，不序列化回调。预留失败不启动该候选并回收已有工作进程；预留后重新检查取消/时间，已预留预算不自动退还；登记失败不返回部分搜索最优结果。调用点本身不提供持久日志或恢复授权。

test_parallel_hpo.py新增父进程归属/顺序、结果副本、预留失败、登记失败和预留后取消禁止spawn检查。首次1 failed/8 passed（目标值元组与约定列表不一致）后修复；最终9 passed/15.30秒，两个Python文件Ruff通过。仅纯标量目标及自有进程，未模型训练/GPU/压力/安装/部署/迁库/commit/push。现有脏工作区保留。

后续生产接入顺序：
1. 保留现有串行恢复语义，新并行日志显式版本/模式，按候选编号记录reserved/running/completed及检查点，不用连续前缀代表全部完成。
2. 父进程唯一写入者，启动前持久预留，重复预留/重复结果禁止；失败后仍核对每个候选身份、目录、检查点和预算，不能退款后重复训练。
3. 子进程只写自己的候选目录；父进程重新验证证据后登记，完成顺序不影响选择。多个partial的恢复需逐项授权并累计重放预算。
4. 接入现有监督进程树、取消和异常退出证据，验证全部回收，再开放CPU受控并行Schema及HTTP最小验收。真实训练授权沿用现有预算，不以纯标量测试替代。
5. Optuna独立环境仍待授权；生产TPE采样持久化另行推进，不以有限候选并行冒充TPE。目标保持active。


## 2026-10-07 OPT-01e-1：有限候选并行执行基础

新增dsnnml/training/parallel_hpo.py与tests/training/test_parallel_hpo.py。仅可信本地库接口：每候选独立spawn进程，最多16候选/2并发，输入序保留，有限结果验证，整体超时/取消/失败拒绝部分最优结果，清理失败仍尝试其余自有进程。回调必须可序列化、自行遵守CPU/训练预算且不得派生子进程；不是资源沙箱。默认生产串行路径不变。

本轮纯标量专项5 passed/9.52秒，未运行模型训练；回收句柄故障为注入测试，超时含进程启动时间，不证明已进入目标函数后中断。原4项测试为上一批证据，不替代本轮结果。现有未提交改动保留，无安装/GPU/部署/迁库/commit/push。生产HTTP调度、候选预算日志与持久恢复仍未接入；下一步沿生产执行器设计并行合同及恢复接入。Optuna独立环境安装仍待授权，不阻断无依赖工作。

记录校正：本次2026-10-07搜索库合同编号改为OPT-01d-1，避免与2026-10-01历史OPT-01b-1重复，历史正文不变。

## 2026-10-07 OPT-01d-1：通用搜索与生产搜索分层

通用training.hpo.optimize的random/可选Optuna后端现共用搜索空间及seed校验；分类候选限定None/bool/int/有限float/str且唯一，数值上下界合法，float仅支持显式bool log选项。回调拿独立参数副本，不能修改历史候选。纯标量目标检查80 passed、1 skipped/2.05秒，无模型训练；真实Optuna因未安装跳过。

CNN生产hpo合同仍是确定性有限候选，不能传sampler来启用TPE。TPE库真实验收需要独立环境安装授权（已请求，未执行）；自适应生产候选、采样状态持久化、重试预算及故障恢复仍须实现，不因依赖可安装就宣称接通。

## 2026-10-01 OPT-01b-3：CNN多种子生产首链

可选hpo.repetitions已开放，必含training_seeds（唯一有序uint32列表1..16）、aggregation（mean/worst）、delivery_seed（列表中的预定种子）、max_evaluations（1..256）。max_trials仍是参数候选数量，展开为候选×种子的独立训练试验，覆盖节点seed；次数不得超过显式额度，epochs×候选×种子不得超过256。原未启用请求不变。字段与推荐值见前端参数配置规范第5节。

每试验独立检查点、参数和编号，累计预算/直接来源恢复沿用原机制，恢复身份额外绑定聚合及重复合同实现。先按聚合验证损失选候选，再交付该候选预先指定的种子模型，不选最好种子、不平均权重、不新增交付训练。candidate_groups记录各seed损失、均值、总体标准差、最差值；selection_value是候选分数，不等于交付模型best_val_loss。test只用于交付模型验收，不选候选或种子。

本轮真实预置Conv2d单候选双种子、各1epoch CPU HTTP默认node_process→模型卡/下载通过；进程内真实首种子完成后取消、从直接Run恢复仅执行缺失种子3个Adam步，累计2轮、源日志不变。坏交付种子/次数/重复种子HTTP422零Job。联合53项通过含原单种子回归；没有GPU/压力/部署。跨服务HTTP retry、多种子硬中断、自定义/Conv1d/3d多种子和真实业务未专项验证。当前仍单目标验证MSE，库内帕累托能力不代表HTTP多目标已开放；新实现摘要变化也意味着旧搜索的实现身份可能不符，不绕过恢复门禁。

## 2026-10-01 OPT-01a-7：架构候选及真实提交边界

本机CPU/Windows受控首版新增6项真实故障验收：自定义Conv2d双架构BN/dropout首批；预置候选末轮已保存未登记；自定义搜索选优后、发布前、第一最终ONNX替换后；以及checkpoint指针已保存但journal未关联。前五条恢复与连续训练报告/选中参数/权重完全一致，后三个自定义交付窗口和预置末轮恢复均0次Adam更新，源字节不改。未关联窗口明确拒绝且不排队；半发布源即使存在ONNX也不可下载，须成功Run交付。

4 passed/106.53秒＋2 passed/35.23秒；半发布下载门禁追加单项重验1 passed/30.49秒，不重复计数。测试专用runner退出23，无生产故障接口。Conv1d/3d、自定义fresh硬退出、其它平台与GPU/FMU仍不外推；TPE可选依赖未安装，后续另处理。接下来ONNX-01a安全解析及身份合同，不继续循环已覆盖窗口。

## 2026-10-01 OPT-01a-6b：无训练的隔离数值预检

恢复受理接入cnn_search_preview及cnn_search_numerical：单槽45秒子进程、原环境、weights_only载荷和ZIP展开限制、只读权威前后观察；临时数据提取在父进程拥有的临时目录，不写源Run。复用执行器的参数规范化、训练指纹及完整epoch/batch状态校验，核对归一化、权重、最佳模型、Adam与RNG。不调用训练/导出/保存；模型构造只为形状/状态参考。

预检通过报告checkpoint_numerical_state/search_identity/data_artifacts已查，但checkpoint_eligibility保持not_fully_evaluated，未来设备/执行重验与实际恢复不由观察保证。坏源、进程失败/超时返回既有HPO_RECOVERY_NOT_READY且不登记；幂等重放不重做。34项联合专项98.39秒通过，包含真实恢复权重等价；超时仅故障注入，不是容量测试。更多身份补充结果见CODEX_RECONCILIATION。下一步01a-7自定义架构、完成候选及发布等中断窗口，跨平台范围仍待。

## 2026-10-01 OPT-01a-6a：新Run登记前文件受理

共享retry准备新增有界日志分类，独立HPO缺日志/歧义/不可信账本拒绝；非终态或存在监督凭据时调用原只读权威和提交窗口核对。提交409 HPO_RECOVERY_NOT_READY，预检200 eligible=false同原因码；两者不创建Run或消耗幂等键。受控文件通过增加checked项并标明not_fully_evaluated及数值/search_identity/执行重验待办。普通终态不额外要求Windows监督文件；已有幂等键返回既有Run，不重新检查源，不能当新恢复许可。

本批未更改训练算法，执行进程仍保留完整源重验及数值校验。首轮26项通过53.42秒（HTTP文件14、普通retry10、实际恢复2），补充分类与幂等回归结果见CODEX_RECONCILIATION。接下来01a-6b隔离数值预检，文件门禁不是完整资格。本轮仍仅既有≤2轮最小合成CPU，无GPU/压力/部署/依赖变更/提交。

## 2026-10-01 OPT-01a-5：执行进程内受控恢复

新增cnn_search_supervised_recovery：只有数据库中正在执行的CPU node_process直接retry，且源为同单/root、attempt连续的失败Run，才核对监督证据并继续；原请求envelope/源日志/两端磁盘副本与权威记录匹配。没有HTTP可填的授权标记。prepare_recovery仅对无终态来源调用，保留源phase/账本原字节，新Run日志与deadline扣除监督累计上界；沿用候选复制、ZIP展开限制、weights_only及CNN完整数值恢复。每候选前及发布前重验权威和源文件。正常终态路径不要求这套监督证据。

原POST retry已能运行此受控执行路径，但通用retry/validate仍是受理声明，尚未前置文件/数值资格；下一步OPT-01a-6专门受理前预检、无效来源不排队和执行二次校验。新增summary及模型卡training.supervised_exit_recovery（直接来源、凭据摘要、扣除时间及中文解释）。search_identity纳入新恢复/权威/提交窗口实现摘要；不迁移旧实现记录。

真实HTTP普通/fresh两条源在第1批硬退出后恢复，原候选2轮预算，retry从batch1继续，累计预扣3轮，最终网络与同配方连续训练逐张量一致，源目录字节不变且ONNX可下载。初2 passed/36.29秒；加入报告后与旧监督、提交窗口合计32 passed/46.28秒。这是本机预置CNN最小验收；自定义硬中断/GPU/FMU/Linux、更多中断窗口及完整版本不外推。

## 2026-10-01 OPT-01a-4：检查点提交窗口与余额

新增cnn_search_commit_window，复用确定性候选计划及checkpoint_snapshot，校验已完成候选指标/参数、活动候选位置、日志固定指针字节、原载荷摘要与候选执行指纹。只读、不反序列化Torch；所有候选载荷累计≤512MiB，目录遍历有条目上限。未知候选目录、未关联指针、日志指针与当前指针不一致均拒绝，不能静默找最新或回退旧快照。

预算保留原reserved_epochs并检查已完成/活动候选预扣下界；部分候选恢复额外预扣1轮，已完成但结果尚未登记的活动候选额外0轮，未开始候选按计划预扣。累计拟用轮数超过256或保守累计时间已达timeout则拒绝。源日志不改phase也不改金额。manifest本身没有Run ID；归属必须由源权威、尝试路径与密封日志建立，不能虚构字段。

inspect_hpo_recovery_files把权威观察与两次检查点读取包围起来，拒绝期间变化，仍recovery_authorized=false。真实普通/fresh HTTP异常退出来源已验证活动批检查点，预计累计预扣2+1=3轮；合成字节测试覆盖完成/未完成活动候选、未记账指针、数据损坏、计划/指纹/预扣/额度/大小与多余目录。下一步OPT-01a-5在隔离执行环境重验search_identity和数值状态，接内部受控恢复，再接受理/执行双重校验及HTTP；不能把本批文件检查当实际续训成功。

## 2026-10-01 OPT-01a-3：直接失败Run权威核对

新增内部只读`inspect_hpo_exit_authority(repository, jobs_root, job_id)`：SQLite失败Run/订单、磁盘order/status副本、原监督请求、失败阶段清单与1.1退出凭据两轮稳定观察。按真实runner合同从订单重新编译独立CNN图、绑定训练输入、delivery_options、CNN执行合同3.0及fresh订单摘要，重建阶段指纹与envelope；核对请求ID、CPU本地工作区、node_process及直接来源metadata，禁止额外overrides。读取不导入张量、无写入、无新Run。

本批入口限定独立CNN CPU/ONNX的runtime_policy/fresh失败来源；其它组合/GPU/FMU不能套用此指纹，仍待各自受控范围。通过只代表authority_status=verified，recovery_authorized=false；后续仍需search_identity/检查点提交窗口/余额/数值恢复及受理与执行重验。14项初验后增加运行metadata拒绝，最终16项权威＋34项凭据共50 passed/15.39秒。权威夹具真实HTTP入库、真实节点第1批检查点后退出23；两种初始化各1个两轮配置，实际仅1批，无完整搜索。篡改仅pytest临时目录，未新增生产故障注入接口。

下一步OPT-01a-4：对已关联日志的完整候选与active_checkpoint复核清单/载荷字节和预扣预算，检测检查点已提交但日志未提交的窗口，不静默采用新指针或回退旧数据；再接恢复准入。Linux树凭据、完整运行恢复及生产验收仍未完成。

## 2026-10-01 OPT-01a-2：监督请求与Windows空Job观察

节点监督器在已join的异常无响应节点、关闭原Job句柄之前，使用QueryInformationJobObject读取BasicAccountingInformation。只有该既有Job的ActiveProcesses=0且TotalProcesses≥1，才记录空组观察；直接PID退出不能替代这项查询。查询失败/缺句柄/仍有进程不产生空树证明；不主动杀进程，不修改取消/超时流程。

可记录时写新版监督凭据1.1及`supervised-request.json`（原始请求规范JSON，≤8MiB、独占写入、flush/fsync），凭据绑定请求字节摘要/长度、监督者PID/子PID/退出码和Job计数。原始请求写完但凭据未完成不能授权。既有1.0凭据可只读校验预算，但没有空树证明。读取再核对请求原字节与调用方原请求，明确tree_exit_status且recovery_authorized=false；不把磁盘文件视为防管理员篡改签名。

本机Windows真实CPU异常退出已产生1.1并核对原请求；纯模拟注入覆盖仍有存活成员/无成员记录/查询失败及请求/树字段篡改。当前累计59项通过；Linux尚无对应树级凭据，仍不能据此恢复。下一步OPT-01a-3将持久原请求、日志及监督凭据关联直接失败Run/权威订单/阶段，再核对检查点提交窗口和剩余预算；公共硬中断恢复仍未开放。

## 2026-10-01 OPT-01a-1：凭据只读核对与保守预算

新增内部`inspect_supervised_exit(request, attempt)`，只接受调用方持有的原始节点请求与其工作目录下尝试；不接受外部HTTP自由字段作为权威。凭据16KiB、日志2MiB，拒绝重复JSON键、未知凭据字段、错Run/节点/请求/尝试、字节摘要/长度不符、非法状态/输入/设备/预算、重定向路径和两次读取变化。返回保守累计耗时上界及原预扣轮数，不改源日志、不载入张量、不训练。

时间合并示例：此前累计20秒、该尝试最后记录3秒、监督上界7秒，则待扣累计为27秒，不是7/23/30秒。监督上界含启动/退出观察开销，不叫精确训练耗时；耗尽判断仍待接准入。27项合成纯文件检查通过；另真实CPU子进程第1批检查点后退出码23，读取凭据通过，现有硬中断retry仍拒绝，1项通过，每候选配置2轮但只执行到第1批退出。

`evidence_status=verified`仅说明证据结构/字节/预算一致，`recovery_authorized=false`不变。下一步OPT-01a-2补持久化原请求权威及进程树所有权/退出证明，再核对提交窗口和剩余额度、接恢复；不能仅凭PID不存在、退出码或此返回值放行。未升级依赖、未运行GPU/压力/部署；以下为既有规划与历史证据。

## 2026-10-01 OPT-01a：下一主线入口

已核对当前源码：cnn_search_supervision.record_abnormal_exit只写观察凭据；cnn_search_resume.prepare_recovery仍要求recovery_ready及可信终态，不能消费硬中断凭据。复用已实现有限CNN搜索与候选内部恢复，不重新开发。接下来先增加凭据有界只读解析、请求/Run/节点/尝试/原日志字节身份和保守预算合并，再建立树级退出/所有权与检查点提交窗口，最后才能接受控直接失败来源恢复。不会直接把phase改为failed，不返还预扣轮数或重置时间。TPE/并行/多目标及其它模型保持后续范围；最小CPU预算、无依赖安装与无GPU等边界不变。此段是开发安排，尚未实现或验收上述新恢复能力。

## 开发增量：监督退出凭据（尚未开放硬中断恢复）

父进程在新 HPO 节点启动前开始计时，确认所属子进程以非零状态退出且未返回响应后，
在同一搜索目录独占写入 `supervised-exit.json`。记录绑定请求、Run、节点、执行指纹、
搜索尝试及原始日志字节 SHA-256，同时保存退出码和监督耗时上界。
上界包括进程启动及退出观察开销，不能解释为精确训练耗时或直接替换累计账本。
父进程启动前已存在的搜索目录不允许补写这类凭据，防止把旧尝试归给新进程。

这是内部观察证据，明确 `recovery_authorized=false`；不修改搜索日志、不修改 retry 准入，
也不新增 HTTP 字段或要求外部业务数据库存储凭据。终态搜索仍走既有恢复路径。
写入失败保留原节点退出错误并告警；已有凭据不覆盖，未写完的文件不构成有效证据。
记录有固定大小/路径/身份检查，但不是防管理员篡改的签名证明。

本轮仅覆盖父进程存活且观察到所属节点异常退出；不覆盖父子进程同时丢失、整机掉电、
强制取消/超时或多实例接管。节点退出证据也不单独证明全部后代进程已回收。
下一步需完成恢复准入、树级存活与所有权约束、预算上界合并及检查点提交窗口校验，
之后才考虑开放相应恢复；不能把非终态日志直接改成 failed 或重置预算。

本轮 Windows Python 3.8 定向回归 67 项通过（94.84 秒），包括真实子进程在批次检查点后
`os._exit(23)`、凭据写入失败保留原错误、旧目录归属拒绝及现有 CPU/CUDA 候选恢复。
Ruff 与 Git diff 检查通过，日志 `.codex-tmp/supervision17-regression.log`。
未执行本增量的全量及 Linux 安装包验证，不覆盖下方已冻结的 0.1.16 交付包。

## 0.1.16：候选内部进度恢复

当前工作区新增 Schema 1.2，保存未完成候选的检查点关联。直接来源校验通过后，
新 Run 复制并严格恢复 epoch/batch 状态；不修改来源，不接受无效载荷后静默重训。
原候选预扣继续保留，部分恢复额外预扣 1 轮重放额度；已完成训练但尚未登记结果时额外预扣 0。
API 仍仅允许 FAILED 任务 retry，CANCELED 不可重试。完整字段与外部团队职责见接入指南。

新增测试覆盖 CPU/CUDA 数值一致性、连续恢复、损坏载荷、丢失日志关联、预算耗尽和写入失败。
API 冒烟使用测试专用 inline 故障适配器生成失败来源，随后使用真实隔离节点进程恢复；
不新增生产故障注入接口，也不将此项称为来源进程硬中断恢复。
本节对应 0.1.16；下方 0.1.15 的证据仅对应历史版本，不替代新版验证。

2026-09-14 工作区验证：Python 3.8 下训练/恢复定向回归 154 项通过（103.97 秒），
文档目录与中文说明 5 项通过；修改文件 Ruff 与 `git diff --check` 通过。
定向日志：`.codex-tmp/hpo-partial-regression.log`（本地证据，不入库）。
2026-09-15 已完成 0.1.16 全量回归：2042 通过、2 跳过、161 警告（812.40 秒）。
同一最终 wheel 在 Windows/Linux Python 3.8 下独立安装验证通过，均匹配 172 个包内文件；
包括三类 FMU、阶段复用、候选评估、完整候选及候选批次恢复。CPU/CUDA 真实 HTTP 搜索也通过。
最终包、SHA-256、完整证据和跳过原因见 [交付基线](项目当前状态与交付基线.md)。
没有生产部署或自动上线。下一步先处理硬中断预算可信性与恢复准入，再扩展其它模型/联合组合；
硬中断不能直接将非终态搜索日志视为可恢复，也不能用重置预算绕过约束。

## 0.1.15：受控直接来源恢复

已接入直接来源 Run 的完整候选恢复与累计预算；本节记录 0.1.15 历史发布状态。
仅接受内部 Schema 1.1 的完整停止记录；`search_resume_supported=true`，恢复粒度为完整候选。
具体 API 字段、前后端分工与拒绝条件见 [CNN 自动调参接入指南](CNN自动调参接入指南.md)。

恢复步骤：校验来源和搜索身份 → 继承预算 → 按顺序复制完整候选并重新校验载荷/指标 →
训练剩余候选 → 全部检查点与数据身份复核 → 验证集选优 → 仅交付所选模型。
新的尝试始终使用独立目录；不覆盖来源，不从全局搜索索引或任意路径导入。
每个 Run 原子占用唯一搜索目录，拒绝同 Run 重入与并发重复执行，不能以 SDK 重入重置预算。
源日志 2 MiB、指针 64 KiB、单候选检查点 512 MiB；导入后在反序列化前限制 ZIP 总展开量
不超过 1 GiB、成员数不超过 4096，载荷仍用 `weights_only=True` 和既有 CNN 完整状态校验。

预算语义：本次观察耗时加来源累计耗时；排队停机等待不计入。候选开训前预扣全部 epochs，
失败不退款，完整候选复用不重复预扣，整条直接来源链累计最多 256 轮。
计时范围截止 HPO 的 CNN/ONNX 交付，不包含搜索返回之后的 FMU 封装或平台最终提交。
日志不完整、硬中断或来源不明确时无法可靠记账，首版拒绝恢复；缺少日志也不能推断从未消耗预算。
来源身份或载荷校验失败同样拒绝，不悄悄退回全新搜索。新生产单是显式重开预算的操作。
这不是防恶意管理员改写的签名账本，也不是多个并发重试分支共享的账户级额度。

尚未完成：硬中断恢复、未完成候选内部 epoch/batch 导入、跨环境迁移、候选并行/TPE/多目标、
真实生产精度/容量验收。禁止将合成恢复测试等同于生产发布批准。

当前已通过 Python 3.8 定向回归 175 项、CPU/CUDA 真实 HTTP 搜索、Windows/Linux wheel 独立安装验证。
全量回归 2023 项通过、2 项跳过（694.53 秒）；没有失败。
独立安装验证包含新进程 HPO 重试复用，以及既有三类 FMU/候选评估/取消回归；
Linux 测试镜像已由本机构建缓存恢复，验证期间禁网且只读挂载源码。证据见交付基线。

## 0.1.14：持久化搜索进度，尚未开放恢复

本轮完成安全恢复的第一步，不将 HPO 搜索恢复整体标记为已完成。
每次搜索在自有 `hpo/<attempt>/search-state.json` 记录以下内部状态：

- Run、节点、执行指纹、设备、参数、输入 ArtifactRef；
- 当前候选、已完成候选的参数和验证损失、所选候选；
- 已完成候选的检查点 JSON 指针快照及其 SHA-256；
- 已观察到的耗时、当前尝试预算范围、失败/取消原因。

阶段依次为 initialized、trial_running、trial_completed、selected_delivery、publishing、completed；
可捕获的异常记录 failed 或 canceled。每次使用临时文件、flush/fsync、原子替换写入，
替换失败时保留之前的完整记录并清理临时文件。取消时若磁盘也不可写，保留原取消异常，
不让写日志异常掩盖它。

这些状态是内部搜索进度，不是 Job 权威状态：节点完成后 Run 最终提交仍可能失败。
进程被硬终止时无法写终态，记录可能停留在 running/publishing；不能据此判断任务仍在运行。
fsync 文件不等于任意文件系统/断电条件下的绝对持久性保证。

## 0.1.14 历史限制（当前完整候选恢复已覆盖其中一部分）

`search_resume_supported=false`、`resume_status=search_restart` 保持不变。
新尝试使用新目录，不读取旧搜索记录，不跳过候选，不跨 Run 导入检查点，也不自动扩大预算。
旧记录中的 `checkpoint_bytes_revalidated=false` 表示只记录了 JSON 指针。
本次增量的新记录使用 `checkpoint_bytes_revalidated=true`，表示记录当时检查点文件大小和
SHA-256 与指针相符；它不是模型载荷有效、环境相容、来源可信或允许跨任务恢复的凭据。
`elapsed_seconds_observed` 是记录时观察值，不是硬中断后精确耗时，也不是跨尝试剩余预算。

现有训练、验证集选优、仅对所选模型测试/导出的规则不变。
新增状态写入会增加少量磁盘开销；写入失败会中止搜索。若最终交付文件已生成但状态写入失败，
任务仍可能失败，不能因存在文件就认定可交付。下载权限仍以 Job 状态为准。

## 0.1.14 历史外部团队说明

本轮不新增 API 或业务数据库字段。后端继续使用既有任务、事件、模型卡接口；
不得读写算法内部搜索目录。前端不能展示“已支持搜索续跑”。
后续正式开放恢复时再补充稳定的恢复状态、来源和预算字段。

## 2026-09-14 增量：候选检查点字节校验

新增内部 `cnn_search_evidence` 模块，接入候选完成记录与选优前的完整复核：

- 候选编号必须连续，参数必须与本次确定性搜索计划一致；验证损失必须有限且非负，最佳轮次必须有效。
- 仅访问本次尝试的固定候选目录；指针名绑定组件和节点，拒绝重定向路径及任意检查点文件名。
- 检查 JSON 结构、组件/节点身份、完成轮次和批次状态；指针最多 64 KiB，单个检查点最多 512 MiB。
- 流式读取检查点并核对大小、SHA-256；读取间响应取消和本次搜索超时。
- 所有候选完成后，再按内存中已记录的指针快照复核全部候选。任何候选损坏均中止搜索，
  不跳过、不重训、不更换选优集合，也不发布新的根模型。

此模块不反序列化模型；所选候选仍由现有 CNN 恢复流程校验载荷、训练身份与指标。
指纹格式检查不等于训练指纹语义验证；非所选候选的模型载荷尚未验证。
校验只代表读取时观察到的字节一致性，不提供针对并发恶意改写的文件锁或真实性签名。
跨 Run 来源授权、数据/环境身份验证、检查点导入和跨重试预算仍未实现。

兼容性：没有新增 API 或业务数据库要求，能力标志仍为 false。新限制可能使超大或
已损坏的内部检查点提前失败；额外磁盘读取计入本次协作式时间预算。

验证：Python 3.8 HPO 定向回归 61 项、CNN epoch/API/batch 恢复回归 77 项通过；
CPU 与 CUDA 的独立节点真实 HTTP 合成冒烟通过，
本机报告位于 `.codex-tmp/hpo-evidence-cpu-20260914/report.json` 与
`.codex-tmp/hpo-evidence-cuda-20260914/report.json`（忽略的本地证据，不随 Git 分发）。

## 原实施顺序（历史计划）

1. 验证搜索计划、数据、环境、候选顺序、全部检查点内容身份；只导入受控重试来源。
2. 明确定义恢复预算：已完成轮次、重跑未提交工作、超时、硬终止时的保守记账。
3. 导入已完成候选并跳过重复训练；所选检查点缺失时失败，不擅自改变选优结果。
4. 补跨 Run 取消/超时/硬退出/篡改/连续重试，以及 CPU/CUDA/安装包验证后开放能力。

## 验证命令

```text
.venv38\Scripts\python.exe -m pytest tests/service/test_cnn_search.py tests/service/test_cnn_search_journal.py tests/service/test_cnn_search_evidence.py -q
.venv38\Scripts\python.exe scripts\verify_cnn_hpo.py --output-dir .codex-tmp\hpo-journal-cpu
.venv38\Scripts\python.exe scripts\verify_cnn_hpo.py --device cuda:0 --output-dir .codex-tmp\hpo-journal-cuda
```

冒烟输出目录必须不存在；重复验证使用新的专属目录。
合成数据只证明执行与记录链路，不代表搜索质量或真实工程精度验收。
