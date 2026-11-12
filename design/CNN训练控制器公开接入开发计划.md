# CNN 训练控制器公开接入开发计划

2026-10-08，归属 OPT-01。首轮受控训练、独立重新训练、公开多代失败恢复及仅交付恢复已接通并完成最小CPU验收；当前接入合同见第7节，历史批次不覆盖最新状态。异常遗留登记处理和完整外部资料仍待完善。

## 1. 已完成和当前限制

当前OPT-01g-22c（2026-10-08）：外部指南、14字段参数快照、离线参考演示及主导航已交付；统一待办主表、组件台账和基线摘要已消除“HTTP未开放/待CPU授权”的过时状态。32项Schema/公开准入回归通过（7.59秒）。浏览器交互/视觉仍未验证；其它g21/g22分批实测见回流记录，不重复累加为全量验收。

JSON解析、JS语法、Ruff/diff检查通过。浏览器初始化报kernel assets路径缺失，页面未打开，点击/视觉验收仍待；原型不是生产前端或算法实现。修改文件详见回流记录，本批无训练/部署/提交。下一步文档状态/导航收敛和工具可用后的浏览器验收。

当前OPT-01g-21n/g22a（2026-10-08）：真实排队取消和入队后资格撤销均未取得预算许可，原预算不变；同键返回终态，从原有效来源新键续训成功并核对ONNX/父检查点。2 passed（47.20秒）。新增[CNN受控训练与恢复接入指南](CNN受控训练与恢复接入指南.md)及主入口，修正retry预检文档旧描述。严格学习率区间Schema前移至公开校验，31项合同检查通过（7.63秒），Ruff通过。

g22外部指南已完成首版，参考原型、完整导航/参数清单与静态检查仍待；未改参考HTML，也未进行浏览器验收。排队取消不等于所有运行中强杀路径已验收，无GPU/压力/部署/提交。

当前OPT-01g-21m（2026-10-08）：恢复登记许可pending与预算预约budget_reserved在现有事务内衔接，关闭只能赢在预算预约前，并复查根账本没有该Run操作；状态写不能重开许可。队列拒绝/执行前异常/取消终结及重启接入关闭，已证明closed_unreserved且终态的旁支保留审计但不再阻止从原有效来源恢复。已预约任务不自动释放/退款。

真实队列拒绝后新键恢复、并发/晚到预算及状态写保护联合27 passed（74.88秒）；重启区分及HTTP三代/仅交付等21 passed（59.38秒），部分重叠，Ruff/diff通过。修改文件详见回流记录。下一步实际取消/排队后资格撤销专项，然后g22完整外部资料/原型。无GPU/压力/部署/提交。

当前OPT-01g-21l（2026-10-08）：公开HTTP三代失败续训（第1轮失败→第2轮失败→第3轮成功）及训练完成仅交付（完整3轮→最终交付失败→禁止Adam.step仍恢复成功）均已实测。2 passed（56.01秒），核验ONNX、3轮历史、原根预算及累计费用、直接父/代次、来源检查点字节不变和幂等。新增test_cnn_control_http_generations.py并同步五份状态文档，无算法变更。

下一步可证明未启动的遗留登记处理及g22完整外部资料/原型；当前不得仅凭failed/超时解除分支占用。此前HTTP多代/仅交付待验收记录已被本批结果取代，无GPU/压力/部署/提交。

当前OPT-01g-21k（2026-10-08）：公开HTTP retry/validate共用prepare，预检不登记/扣预算，已知分支冲突在预检拒绝并在事务重查；启动前继续复验。非空有界幂等键必填，CNN_CONTROL_RECOVERY_NOT_READY/409与既有JOB_RETRY_CONFLICT提供中文引导。retry_supported按可信配置/运行模式开放，第7节是当前接入合同。

真实HTTP预检后撤销拒绝、恢复资格后2+1续训成功、同键重放和缺键/分支/配置回归20 passed（69.46秒），Ruff/diff通过。修改四份源码、两份测试及五份状态文档。仍待可证明未启动的遗留登记处理、HTTP多代及仅交付验收、g22完整外部资料/原型；不能把此前内部第三代交付证明等同HTTP验收。无GPU/压力/部署/提交。

当前OPT-01g-21j（2026-10-08）：新增专用内部Manager恢复生命周期，使用既有证据/登记/stage链路；新任务复验后登记再入队，固定非空有界幂等键，同键及重启仅返回持久Run。真实根2epoch失败+子1epoch达到Manager succeeded，队列拒绝落盘failed且根预算不变；25 passed（35.64秒），Ruff/diff通过。修改cnn_control_lifecycle.py、job_manager.py、test_cnn_control_lifecycle.py及五份状态文档。

尚未接通公开HTTP retry/validate，因此retry_supported仍false；当前不能将内部方法作为外部接入合同。下一步共享HTTP准入/中文错误、实际HTTP恢复/重放/撤销拒绝，随后启动前失败处理、多代失败续训和g22外部交付。未自动解除异常登记，无GPU/压力/部署/提交。

当前OPT-01g-21i（2026-10-08）：内部恢复证据已持久登记，reserve_retry同事务限制为单恢复链，同键重放要求相同证据，普通状态写不能注入/覆盖证据；终态兄弟不自动解除占用。启动前复验实际来源/资格/数值并比对持久证据，stage恢复接线时固定父摘要，在根剩余预算事务中比对全代及当前Run记录后派发。登记不扣预算，公开Manager门禁未移除。

真实2+1训练后第三代仅交付，禁止Adam.step仍完成ONNX/阶段成功/根预算结算，重复stage拒绝；联合60 passed（52.82秒），原子观察/权威回归36 passed（4.67秒，部分重叠），Ruff/diff通过。初轮合同/夹具问题已修正，文件及详情见回流记录。未验证Manager/HTTP成功终态、正式幂等/启动失败及公开多代续训；retry_supported仍false。下一步接通这些后再同步g22外部资料/原型，无GPU/压力/部署/提交。

当前OPT-01g-21h（2026-10-08）：整条失败血缘逐代核验权威请求、已结算预算和监督退出凭据；数值预检沿用原根控制身份。新增prepare_control_retry_admission集中提供全代记录、固定检查点摘要及recheck，不登记、不预约、不授予派发许可。调用方通过既有reserve_retry原子比对全部记录。

实际18 passed（46.64秒），Ruff通过：根2epoch失败+子1epoch恢复，模拟交付失败后识别delivery_only并登记第三代pending；祖先记录过期、检查点/指针字节变化、资格撤销均拒绝。修改四个源码文件、两个测试及五份状态文档，详见回流记录。第三代未执行，不证明仅交付恢复完成。下一步持久恢复证据/排队占用、启动重验、stage/Manager接线及HTTP多代/交付恢复；公开retry_supported仍false，无GPU/压力/部署/提交。

当前OPT-01g-21g（2026-10-08）：内部资格工厂/权威多代请求/显式恢复会话/绑定预算时钟/监督退出结算已接线，固定原控制身份与根预算一致；非法或缺失恢复路由、根身份覆盖在加载策略前拒绝。测试真实2+1 CPU恢复完成ONNX，根剩余毫秒实际预约并结算，父检查点不变，重复派发拒绝。联合36 passed（28.19秒），Ruff通过。

修改cnn_control.py、cnn_control_budget_clock.py、cnn_control_dispatch.py、test_cnn_control_retry_dispatch.py、test_cnn_control_assembly.py及五份状态文档。重要边界：测试手工编排来源预检/登记running子Run，未调用公开retry；子Run仍running，不证明Manager终态。stage/Manager恢复准入的原子观察、正式登记、后续代际及仅交付恢复仍待，retry_supported保持false。无GPU/压力/部署/提交。

当前OPT-01g-21f（2026-10-08）：权威多代请求只读重建已实现，最多32代、同订单/CPU/交付，当前running、祖先failed，代次和根身份/各代磁盘快照匹配；原根入口未放宽。内部请求保留原控制身份及原执行指纹，固定直接父指针摘要，recheck检查来源变化。严格来源加载前后复查该摘要，不能换成另一个自洽检查点。指针观察不替代字节/数值/停止证据。

实际初测两项夹具缺目录，修正后29 passed（5.94秒），含只读三代/异常血缘/加载前后变化、原根及最小CPU跨Run适配器回归。修改cnn_control_authority.py、cnn_execution.py、test_cnn_control_attempt_authority.py及五份状态文档。尚未将新重建接入生产资格工厂/调度；下一步组合已验证来源、数值、剩余预算和受监督执行，公开retry仍false。

当前OPT-01g-21e（2026-10-08）：内部受控CNN可通过不可变显式路由分离原控制身份与当前Run，并读取指定直接父检查点。指纹/决策身份不变，缺失检查点不随机重启；普通计划及资格工厂无该路由时继续拒绝跨Run。55项适配器/计划/同Run回归通过（5.01秒），真实3epoch对照与1+1+1三Run的权重、Adam、历史和ONNX字节一致，父检查点不变。

此项使用测试固定预算回调及直接内部执行，不算生产跨Run预算或监督验收。修改cnn_control.py、cnn_control_plan.py、test_cnn_control_cross_run.py及五份状态文档。下一步将权威多代来源/请求、资格工厂、根账本剩余预约与上述适配器连接，完成真实retry/交付恢复后才开放公开能力；当前retry_supported仍false，无GPU/部署/提交。

当前OPT-01g-21d（2026-10-08）：跨Run剩余预算预约原语已支持精确毫秒，沿用原事务、身份和幂等校验；没有调用方时长输入，不初始化缺失根账本。剩余749ms及后续8ms按实预约，耗尽/超支拒绝，重放保持原额度和后续active。状态对齐真实succeeded（原代码/夹具误用completed）。联合45 passed（7.98秒），仅临时账本/时钟，无训练或OS停止证明。

修改cnn_control_budget.py、test_cnn_control_remaining_budget.py、test_cnn_control_budget.py及五份状态文档。资格/停止/检查点仍由各自准入核验，本原语不发放训练许可。下一步将稳定控制身份、父检查点和此剩余预算接入跨Run实际执行，再验多代与仅交付恢复；公开retry仍关闭。

当前OPT-01g-21c（2026-10-08）：失败根检查点数值观察已实现。复用执行器校验与控制历史，验证实际数据摘要/归一化、固定指纹、CPU模型/最佳权重、Adam/RNG/决策状态；子进程使用只读数据库、weights_only加载、45秒持久所有权监督，父方不反序列化。检查点512MiB/展开1GiB/4096条目及报告读限，不代表硬内存沙箱。来源/指针/数据在前后复验，输出training_ready=false，不能直接授权恢复。

实际：数值/来源8 passed（43.22秒），2epoch真实CPU检查点后注入失败，正常校验及错误Adam步数、控制历史、NaN权重拒绝；共享指纹重构后原连续3epoch与2+1同Run等价性/重建18 passed（3.92秒）。未改训练行为、未增加恢复Run或改账本；监督目录会保留检查自身停止凭据。修改cnn_control_numerical.py、cnn_control_recovery.py、cnn_execution.py、test_cnn_control_numerical.py及五份状态文档。下一步固定原控制身份与当前执行身份分离、父检查点导入/剩余预算预约、多代续训和完成训练只交付；公开retry仍false。

当前OPT-01g-21b（2026-10-08）：失败根来源只读检查已接通权威快照、原执行请求、当前资格、实际监督停止凭据及已结算根预算；剩余时间使用整数毫秒，不向上取整、不退款、不按失败状态释放未知占用。共享重建未放宽运行入口，failed源只能观察，不能直接派发。来源观察可recheck，明确checkpoint_verified=false/training_ready=false，尚不检查权重/优化器或授权重试。

实际：新增来源专项与原重建/调度联合27 passed（29.07秒），Ruff通过；真实Windows短进程探针，无训练，缺失/篡改凭据、资格撤销、请求/磁盘快照变化和active预算均拒绝。修改cnn_control_authority.py、新增cnn_control_recovery.py及test_cnn_control_recovery.py，更新五份状态文档。下一步稳定原控制身份与检查点数值证明、跨Run预算与派发、恢复等价性及仅交付恢复；当前仅覆盖第一代失败根来源，不宣称后续代际完成，公开retry仍false。

当前OPT-01g-21a（2026-10-08）：受控fresh重训已接通，复用build_retraining_request与原提交准入，不复制父权重/优化器/控制动作/预算。training_control省略继承、对象完整替换、null拒绝；新订单生成不同预算身份，仍校验当前策略/资格/运行模式，配方变化不能复用不匹配的策略引用。能力查询retraining_supported与服务可用性一致，retry_supported仍false。

真实HTTP重训通过：新订单/根Run、fresh初始化、完整3epoch控制历史、新预算、ONNX检查；父预算不变，资格撤销后拒绝新重训且不登记订单。初测19通过/2失败，失败为单元夹具直接model_dump带入initialization_source:null，与HTTP订单转换不符；修正夹具省略None后联合27 passed（49.55秒），Ruff通过。每轮训练3epoch，各split 2样本；无GPU/压力/部署。修改retraining.py、job_manager.py、schemas.py、app.py、两个控制测试及五份状态文档。

下一步失败/交付恢复必须分别处理：原始控制身份与当前执行Run分离；固定策略、原控制计划和完整优化器/决策历史一致性；直接父检查点及停止凭据；同一根预算已消费费用和剩余额度；已完成训练只恢复交付。现有validate_control_scope拒绝resume_source_run_id，控制fingerprint绑定Run身份，不可直接删掉限制后宣布跨Run恢复。本批未改这些训练恢复规则，也未验硬中断或真实策略收益。

当前OPT-01g-20g（2026-10-08）：用户已长期授权本机最小CPU验收，不再逐项询问；不包含GPU、压力测试或部署。ProductionOrderSubmit新增严格中文training_control合同，省略保持普通训练、null/额外字段拒绝；HTTP冻结控制字段，Manager在登记前验证当前资格及Windows/thread/隔离DefaultJobRunner，执行时再次复验。仅服务端显式配置可信来源时开放独立CNN CPU/ONNX根Run；外层process、自定义Runner、控制来源重试/重训仍拒绝。新增GET /capabilities/cnn-training-control，不以配置可用代替策略资格。

实际：Runner/Manager首次联合13 passed（20.97秒）；加入HTTP/负向/Schema/普通路径后联合52 passed（39.89秒），各轮重叠不相加。三种入口各一轮3epoch真实CPU训练；HTTP验证202提交、GET终态succeeded、ONNX checker、重复提交原Run/预算不变。其余检查不训练；真实清单审批、GPU、压力、生产部署、硬中断恢复均未验证。下一步g21失败/交付恢复及受控重训，g22完整外部资料/参考原型；不宣称全部生命周期完成。

当前OPT-01g-20e真实验收（2026-10-08）：已收到本轮最小CPU验收授权，执行test_cnn_control_delivery_opt_in.py，1 passed（10.30秒）。3epoch、train/validation/test各2合成样本；实际策略隔离预检、临时维护者清单、真实DefaultJobRunner与Windows节点进程、控制动作及ONNX导出检查、阶段成功、预算停止结算与重放均通过。历史“待授权/仅skip”不再代表当前状态；未把临时常量策略批准为真实业务策略。

本轮只更新五份状态/计划文档，未修改算法或测试。测试刻意保留仓库Run为running，因为直接调用Runner不负责Manager终态；不能据此声称公开HTTP全链路完成。下一步接通正式中文Schema/能力门禁与Manager终态验收；g21失败恢复、交付恢复及受控重训、g22外部资料/HTTP仍待，公开受理继续关闭。无GPU、压力、依赖升级、部署或commit/push。

OPT-01g-20f（2026-10-08）：build_retraining_request现对来源training_control键明确拒绝，避免固定配置复制遗漏控制字段后静默普通训练。包括null/畸形字段及替换模型图请求；HTTP沿用422 RETRAIN_CONFIGURATION_INVALID。新增8项专项及2项普通重训回归共10 passed（9.73秒），Ruff通过；临时数据与替身Runner，不训练。修改retraining.py、test_cnn_control_retraining.py及五份状态/计划文档。

后续受控重训验收必须覆盖：固定策略引用的明确继承/替换语义、当前维护者资格复验、独立根Run、新预算与新训练进度；不得继承旧Run已消费预算或悄然移除控制配置。此门禁仅防误执行，不代表受控重训已实现。g20e真实训练/ONNX验收仍待授权，g21恢复及g22公开HTTP/外部资料保留。

资格责任确认复核（2026-10-08）：用户明确选择“采用服务端维护者资格清单”。沿用第6节现有合同及MaintainerControlQualifications实现，不另建外部审批接口；前后端只引用固定策略身份，不能通过qualified等字段自授资格。本次确认不代表批准任何具体策略、部署真实清单或授权受控CNN训练验收。

本轮实测tests/service/test_cnn_control_qualification.py：沙箱内15项在临时目录解析阶段因WinError 5报错，未进入用例；经受限范围执行权限审批后复验15 passed（2.43秒）。只使用临时清单和策略登记预检替身，无训练。修改仅为本计划与CODEX_RECONCILIATION.md记录；真实训练/交付、正式HTTP受理、跨Run恢复仍待后续验收，g20e训练授权尚未收到。

OPT-01g-20e准备（2026-10-08）：新增test_cnn_control_delivery_opt_in.py，默认跳过；仅DSNNML_ALLOW_CONTROLLED_CNN_DELIVERY=1且得到本轮明确授权后运行。目标是一轮3epoch CPU：train/validation/test各2个合成样本、每epoch单batch，真实策略隔离预检/临时维护者清单、DefaultJobRunner/节点子进程/控制决策、ONNX导出检查、阶段成功和预算停止结算；不再用训练或交付替身。该用例只调用Runner，不能证明JobManager终态或HTTP链路。

本轮实际仅默认关闭运行：1 skipped（5.43秒）、退出码0，Ruff通过。退出时隔离环境pyreadline3 Console析构出现Windows句柄清理警告；未运行训练、未验证ONNX交付，不把skip当pass。已通过异步问题请求本轮最小受控CNN CPU验收授权，当前尚未收到回复；不得自行设置授权开关。无GPU、压力测试、部署、依赖升级或commit/push。

修改：tests/service/test_cnn_control_delivery_opt_in.py及五份状态/计划文档。下一步：收到授权后先运行该专项并处理真实差异；同时正式受理Schema/能力门禁、g21恢复和g22HTTP/外部交付仍未完成。公开受理保持关闭，目标未完成。

OPT-01g-20d（2026-10-08）：DefaultJobRunner接收服务端可信控制配置，在独立CNN节点分支调用execute_controlled_cnn_stage，复核JobContext与权威订单/图/目录/交付选项，按订单预算预留一次根Run操作，再走既有资格/子进程/结算链。JobManager将配置传给默认Runner，但正式提交门禁继续保留。无配置仍拒绝控制字段，注入inline runner/payload不能绕过隔离执行。

控制调度新增阶段observer记录started/succeeded/failed，不调用restore；只有预算退出结算成功后才写成功阶段。已预约操作重放在写阶段记录前拒绝，保留原成功记录/账本，不自动重新训练或消费第二份预算。节点结果继续经现有GraphArtifactFlow及_run_stateless_onnx_node返回summary，再进入原finalize_run_delivery；没有复制训练循环或另建交付状态。

实际：首轮Runner/配置/调度17通过（17.36秒）；补阶段重放保护与预扣前取消后联合41 passed（27.79秒），Ruff通过。真实Windows子进程只执行资格组装探针/故障探针，成功/失败阶段和预算settled实测；最终交付函数使用替身，只验证调用衔接，不冒充ONNX产物或真实交付/训练验收。JobManager正式受理仍未开放，未启动实际训练，各轮重叠不相加。

修改：dsnnml/service/cnn_control_dispatch.py、runner.py、job_manager.py、tests/service/test_cnn_control_runner.py及五份状态/计划文档。下一步受理Schema/能力门禁与最小真实受控训练/交付验证；g21恢复和g22HTTP/外部交付继续保留。无依赖升级、真实数据库迁移或commit/push。

OPT-01g-20c（2026-10-08）：新增不可变CNNControlServiceConfig，只接受服务端显式绝对路径：已有、不重定向的策略登记目录和资格文件。构造/每次使用复验路径，不创建目录、不部署ACL、不加载ONNX；inspect_configured_order_control复用订单计划、登记字节和当前资格，只返回只读计划而非训练许可。create_app→JobManager接收该可信对象，不进入订单JSON/OpenAPI；普通订单无需配置。

同时封住内部绕过：JobManager正式提交和Run快照构造共同调用控制准入检查，配置缺失拒绝，有效配置仍明确拒绝尚未启用的生产控制调度；DefaultJobRunner直接调用也不能忽略training_control转成普通训练。后续完整生产链及验收完成才解除这些门禁，不能仅依据配置存在开放。

实际检查：首测2失败/31通过，定位到新增检查放在_build_submission_info时误用了不在作用域的order变量，改为共用方法并覆盖两个调用点。复验配置/订单/仓库45 passed（6.79秒），其中普通订单能到达原排队入口（enqueue替身，无worker）。检查临时清单撤销、相对/缺失/错误类型路径、配置不可变、OpenAPI不含配置及内部控制订单零排队；没有训练或真实部署。配置文件存在不代表其中任何策略合格，资格内容仍按每次订单检查复验。

修改：dsnnml/service/cnn_control_config.py、app.py、job_manager.py、runner.py、tests/service/test_cnn_control_config.py及五份状态/计划文档。下一步接通正式生产Runner/阶段结果/交付状态，再受理Schema与能力门禁、g21恢复、g22最小CPU训练HTTP验收及外部资料。无依赖升级、真实数据库迁移或commit/push。

OPT-01g-20b（2026-10-08）：新增闭合中文草案Schema CNNTrainingControl（node_id、control、policy_reference、budget_seconds），严格整数/有限学习率类型，拒绝路径/qualified等额外字段及epochs/lr重复配置。plan_order_control复用图编译和既有只读控制计划：无training_control键才是普通训练，显式null/错误配置不降级；预算ID由冻结生产单ID生成，预算沿用1～3600整数秒。返回不可变订单计划，不注册策略、不创建Run/预扣或训练。

有training_control的权威订单，cnn_control_authority会重建订单控制计划并精确匹配执行计划；不再容许另外传一份不同控制计划。旧内部无该字段的测试入口保留，不作为公开准入。草案尚未加入ProductionOrderSubmit/OpenAPI，公开提交仍拒绝training_control，避免接受后走普通训练。服务配置路径/正式受理/生产调度接线仍待。

实际：合同/纯计划首测59通过（2.88秒）；接入权威校验后订单/计划/重建/调度联合80 passed（6.50秒），Ruff通过。覆盖中文说明、额外字段、数值类型/上下界、无配置与null区别、互斥作用域、不同订单预算ID、冻结计划不符及公开提交继续拒绝。内部调度仍以组装探针替代训练；无真实训练或策略批准，各轮重叠不相加。

修改：dsnnml/service/cnn_control_schemas.py、cnn_control_order.py、cnn_control_authority.py、tests/service/test_cnn_control_order.py及五份状态/计划文档。下一步服务端可信配置与正式受理/生产调度、公开门禁；随后g21恢复和g22最小训练HTTP/外部交付。无升级、真实数据库迁移或commit/push。

OPT-01g-20a（2026-10-08）：新增cnn_control_authority.reconstruct_control_request，从服务端Run/订单及有界读取的order.json/status.json双重快照重建独立CNN首个running CPU/ONNX Run。复用ModelGraph、ExecutionPlanner、GraphExecutionProfile、execution_config_digest和stage_fingerprint；限定checksum数据引用、无跨Run来源、非导入初始化，复验控制计划和实际参数。阶段指纹加入__cnn_control_plan__，与普通CNN或不同控制计划隔离。返回只读观察/recheck，training_ready=false；不创建Run、预算或加载训练数据。

内部cnn_control_dispatch已强制使用该重建，逐字比对实际请求，启动前及每次父方预算检查复验；改变图/阶段/指纹/工作目录/metadata不能凭自报摘要放行。预取消在读取authority前拒绝。动态预算账本不属于磁盘Run关键字段投影，仍由既有时钟事务校验；本入口不替代g21跨Run恢复，首个Run之外继续拒绝。

实际检查：只读重建首测16通过/2.59秒；加入普通/控制计划指纹隔离并联合调度/请求绑定/组装/停止结算52 passed/25.98秒；补预取消顺序后重建/调度20 passed/5.77秒，各轮重叠不相加。真实Windows子进程仍以策略组装探针替代最终训练，未训练；其余使用注入仓库或临时SQLite/JSON，不读取数据集字节。测试夹具升级为完整图和磁盘Run快照，没有放宽验证。

修改：dsnnml/service/cnn_control_authority.py、dsnnml/service/cnn_control_dispatch.py、tests/service/test_cnn_control_authority.py、tests/service/test_cnn_control_request_binding.py、tests/service/test_cnn_control_dispatch.py及五份状态/计划文档。下一步g20正式订单控制字段/服务配置/生产调度接线与公开准入，再g21恢复及g22实际最小训练HTTP验收/外部交付；公开入口仍关闭。无依赖升级、真实DB迁移或commit/push。

OPT-01g-19d第五批（2026-10-08）：NodeProcessExecutor新增内部on_process_stopped回调，自动要求Windows父退出保护；仅在持有Job Object且观察到空进程树后至多触发一次。成功结果先通过剩余额度检查再记录停止；错误/超时/取消沿既有终止路径获取证明。缺证明或回调写入失败不能返回成功；失败路径保留原错误并附退出证据错误，不重试可能已发布的回调。未启动不伪造空树，缓存命中不产生新停止事件。

新增cnn_control_dispatch.execute_controlled_cnn_request集中串联服务端资格读取、冻结请求/预约、绑定时钟、私有spawn预算、资格组装后的既有CNN执行入口及停止凭据/结算。结算耗时取本次绑定时钟，持久退出凭据仍必须来自父监督空树观察；重复派发不能重启或重复结算。它是内部可信调度，不是公开订单准入；没有自动接入生产HTTP/worker。启动门禁消费后spawn异常继续保留预扣与占用，须凭进一步维护证据处置，不自动退款。

实际检查：退出结算首测24通过/16.74秒；补取消和spawn失败并回归原节点监督60通过/70.17秒（原组含小型POD拟合，无神经网络训练）。内部调度首测1失败/8通过，失败为重复派发异常已包装成NodeExecutionError而测试预期ValueError，修正测试后调度/停止结算/组装/退出凭据联合41 passed/24.84秒；Ruff通过。真实Windows成功/失败/超时/取消进程均绑定凭据结算，缺证明/写入失败不释放；内部调度只将最终训练替换为策略组装探针，实际训练行为未验，各轮重叠不相加。

修改：dsnnml/service/node_worker.py、dsnnml/service/cnn_control_dispatch.py、tests/service/test_cnn_control_supervised_settlement.py、tests/service/test_cnn_control_dispatch.py及五份状态/计划文档。下一步g20权威图/阶段/指纹、正式生产调度与公开准入，再g21恢复与g22验收/外部交付；当前g19内部通道仅探针验收，未宣称真实训练全链路完成。无依赖升级、真实DB迁移或commit/push。

OPT-01g-19d第四批（2026-10-08）：cnn_control.py增加create_qualified_cnn_control，集中复验计划/上下文、私有预算、登记不可变bytes和维护者当前资格，加载FixedLearningRatePolicy后复查资格、取消/预算及参数变化，再返回已有CNNControlSession。客户端qualified/training_ready声明不参与许可；缺失/撤销资格、无预算、加载期间耗尽或请求变更拒绝。新增内部execute_qualified_cnn_control将会话传入原execute_cnn_field；它不是HTTP准入，调用者仍须可信请求绑定/进程监督，服务配置路径不能来自用户metadata。

实际检查：首轮37通过/7.62秒；新增真实Windows子进程组装及内部runner替身检查后54通过/12.92秒；补取消/加载中参数变化并回归原Adapter后70 passed、1训练项明确排除（14.17秒），Ruff通过。使用临时资格清单和登记文件、固定小ONNX实际加载，登记预检报告在组装测试中注入；真实子进程读取绑定父时钟派生的预算并组装会话，不训练。execute_cnn_field调用用替身验证，不冒充本轮训练验收；没有批准真实策略或改动生产资格清单。各轮重叠不相加。

修改文件：dsnnml/service/cnn_control.py、tests/service/test_cnn_control_assembly.py及五份状态/计划文档。未验证/下一步：监督退出凭据与幂等结算接线、未启动异常处理，g20权威图/阶段/指纹和生产调度准入，g21跨Run恢复及g22最小HTTP/外部交付。资格复验是检查时点观察，未承诺运行中即时撤销；公开入口继续关闭，无依赖升级、真实DB迁移或commit/push。

OPT-01g-19d第三批（2026-10-08）：既有start_control_budget_clock增加成对request/plan绑定。消费pending门禁前，冻结并解析实际NodeExecutionRequest JSON，核对预约请求摘要、计划/预算ID、Run、CNN作用域、订单节点与原始参数、归一化计划参数、带checksum的数据引用及jobs_dir/<run>工作目录；任一不符不消费启动门禁。返回时钟每次调用还检查原请求JSON未改变；后续变更拒绝但不自行退费。省略request/plan仅保留低层原语测试用法，后续执行接线必须同时提供二者。

实测：首轮12失败/15通过，原因是新测试夹具漏声明training_data输入端口；补齐夹具后27通过（5.66秒），未放宽算法校验。补真实Windows子进程探针后，请求绑定/时钟/节点预算/累计预扣联合70 passed（26.27秒），Ruff通过。探针注册CNN组件名但只读取预算，不调用CNN执行器、不训练；使用临时SQLite和带虚构checksum的引用，不读取数据文件。覆盖不同Run/目录/节点/参数/数据/GPU/temporal/跨Run来源、请求摘要不符、部分绑定及启动后变更。账本到父时钟/子倒计时通道已验，但不是策略资格或CNN训练验收。

修改：dsnnml/service/cnn_control_budget_clock.py、tests/service/test_cnn_control_request_binding.py及五份状态/计划文档。仍待资格复验后的真实CNNControlSession组装、监督退出凭据/幂等结算与未启动异常衔接；公开准入还须权威重建图/阶段/执行指纹，不以本次局部订单字段校验替代。数据字节完整性仍交既有数据加载链核验。g20～g22/公开HTTP未完成，无升级、真实数据库迁移或commit/push。

OPT-01g-19d第二批（2026-10-08）：私有Windows spawn预算通道已接通。父进程在authority回调前采样monotonic_ns，将保守固定deadline与请求JSON摘要放入私有启动参数；不传父进程闭包、不向请求Schema/metadata增加截止时间。子进程执行前验证请求摘要绑定，在NodeExecutionContext.remaining_budget提供本地固定倒计时，并在执行前/返回后检查；创建者PID/父PID或单调时钟异常拒绝，对象不允许复制序列化。预算路径自动强制parent-death containment，无法建立则保持启动门禁关闭。父方仍轮询权威账本；子方倒计时不是单独资格、持久租约或重启授权，不能代替父方撤销检查。只支持已验Windows spawn，不外推Python3.8 macOS或跨主机时钟。

实际检查：首测预算通道/时钟33 passed（22.82秒）；补保护失败不放行后，与节点Registry/执行后端/原进程执行器/时钟联合62 passed（58.46秒），Ruff及diff --check通过。含真实子进程预算递减、父闭包未跨进程、请求JSON未新增预算字段、错误摘要/到期/倒退/复制拒绝；原执行器回归含小型POD拟合、取消/超时树检查，无神经网络训练。两组重叠，不相加。

修改：dsnnml/service/node_worker.py、dsnnml/service/node_runner.py、tests/service/test_node_worker_budget.py及五份状态/计划文档。仍待：将预算预约摘要与真实CNN请求绑定、策略/资格复验后组装CNNControlSession，父监督退出凭据/结算接线及未启动异常处理；g20～g22与公开HTTP仍未完成。无依赖升级、真实数据库迁移或commit/push。

当前OPT-01g-19d第一批（2026-10-08）：NodeProcessExecutor增加仅父进程调用的remaining_budget，启动hook后/子进程放行前/监督循环/成功结果接收前复验；非有限值、到期或authority异常拒绝，运行中异常沿既有路径终止进程树。移除启动异常和finally中的无条件放行，避免验证失败仍唤醒子进程。未传回调保持既有调用，缓存命中不启动新预算。尚未接通子进程CNNControlSession、自动退出结算或公开训练。

实际检查：首轮节点预算/原节点执行器/时钟40 passed（52.10秒），包含原有小型POD拟合及短进程/取消/超时回归，无神经网络训练；补运行到期与结果接收前到期测试后，预算专项/时钟/预扣/退出结算联合69 passed（22.02秒），Ruff通过。两组重叠，不相加。测试覆盖真实父进程局部闭包和账本时钟启动hook，但通用探针不等于CNN请求身份端到端绑定。监督轮询及阻塞启动/读库不是硬实时保证；不声明跨平台、生产或CNN训练验收。

修改文件：dsnnml/service/node_worker.py、tests/service/test_node_worker_budget.py及本次五份状态/计划文档；需求OPT-01g-19d。下一批完成受信任父子预算通道、CNN请求绑定及退出证据/启动故障衔接，g20～g22继续保留待办；无依赖升级、真实数据库迁移、commit/push。

g19c已完成本机一次启动预算时钟：`start_control_budget_clock`在读取账本和启动事务前取monotonic_ns，成功消费pending门禁后固定截止时间；每次回调只读复验冻结账本、活动操作/请求和Run状态，读库耗时也计入倒计时。余额归零不代表子进程已停，不释放预算；重开工厂不能重获已started额度。对象绑定创建进程、拒绝复制/序列化，向后时钟或失效状态拒绝；并发读通过对象锁串行，不创建第二份计时起点。

本轮时钟/预算/退出结算联合57通过（10.07秒）、Ruff通过，无训练。含真实单调时钟不sleep检查、注入时钟的到期/无重置矩阵、既有CNNControlSession读取实际预算所有者回调（加载固定小策略，无fit），以及此前短监督子进程结算回归。此本机对象不是跨进程租约，不能直接发给节点；g19d需利用NodeProcessExecutor已有before_process_start回调绑定父监督计时、受信任子进程截止时间和退出证据。若消费门禁后、进程启动前异常，当前保守保留预扣/占用，后续须依据监督阶段处理，不自行伪造空树或重新计时。

g19b已完成监督退出凭据与幂等耗时结算：`cnn_control_budget_exit.py`仅供算法可信父监督方保存空进程树观察，核对真实请求bytes摘要和已started预约，绑定根/尝试/计划/订单/额度；文件在`jobs_root/control-budget-exits/<root>/<operation>/exit.json`，私有暂存写入/fsync后原子发布，不覆盖旧凭据。`settle_control_budget`不接受耗时、结果标记或客户端路径，只从固定位置严格读取并二次核对凭据，在预算事务中替换本次预扣为向上取整毫秒的实测耗时。缺失/部分/改绑/改动凭据不释放占用；相同凭据结算重放不再扣费，也不清除后续新预约。

实测超额照实记录，不截断到预留或总额；余额不足后拒绝新预留。成功/失败/超时/取消观察遵循同一耗时规则，但预算settled不等于Run成功、模型交付或资格许可。未启动关闭仍保留预扣；pending/closed_without_start不能使用退出结算接口。父监督方写入权限依赖服务账号/文件权限，结构校验本身不独立证明OS归属，不能把该内部写入函数暴露给外部请求。

本轮首测64通过（10.99秒）；补fsync失败不发布及未启动结算拒绝，联合原预算门禁/仓库96通过（15.40秒），Ruff通过。实际短子进程成功、失败和超时凭据均结算；其它坏凭据/并发/跨重开/旧结算重放采用合成故障测试。无CNN训练或真实DB修改。g19仍待剩余预算时钟与实际CNN执行监督接线；不存在仅凭调用结算即可开始训练的公开入口。

g19a已完成累计预算预扣及一次性状态门禁：`cnn_control_budget.py`在既有根Run JSON字段`cnn_control_budget`中用BEGIN IMMEDIATE事务绑定根Run、预算ID、控制计划摘要、完整不可变生产单摘要和总额度，不新增表或迁移真实数据库。内部总额度/单次预留采用整数秒（1～3600，总额内），账本以整数毫秒保存；作用域是同一根Run及其真实失败重试链，不是外部业务计费或跨独立订单额度池。首轮链长/每Run一次操作与现有32层重试检查一致。

相同操作ID/请求摘要/额度重放不重复扣费、不发启动权；不同请求复用ID拒绝。pending到started或closed_without_start只有一个事务能获胜。未启动关闭保留全额预扣；已启动操作不能用该接口关闭/退款，未知退出后重开依然阻挡。普通Run状态写回不能注入或覆盖该账本，失败重试不能更改总额/计划重新获取额度。启动门禁在事务内复查当前Run状态、完整失败父链和订单绑定；该门禁不是资格或训练许可证。

本轮新预算/原Transformer预算首测63通过（11.44秒）；补终态重放并联合通用Run存储后77通过（12.30秒），Ruff通过，均仅临时数据库事务，无训练。g19仍未完整：下一步真实监督退出凭据绑定、幂等实际耗时结算、剩余预算时钟及执行接线；现在没有可以释放started操作的结算入口，不拿常量回调冒充累计预算验收。

g18e已为登记路径接入持久预检所有权：`cnn_control_preview_owner.run_persistent_control_preview`复用OS文件锁，在注册目录`.preview-owner`中独占写入/fsync活动标记后才调用监督器；其返回的空树停止观察经严格校验后，独占持久化停止凭据，再清除活动指针。锁文件本身一直保留。未知退出、半写入或无匹配凭据不自动放行，不依据PID、时间戳或锁已释放推断停止。新实例只有持有OS锁且读取到完整、绑定相同操作/请求摘要的停止凭据，才可收敛遗留指针。所有实例必须使用同一可信服务注册根目录。

登记默认使用此路径；低层`preview_cnn_control_policy`未提供ownership_root时仍仅适用于内部单进程测试，不得作为公开/多实例入口。占用竞争不把当前进程误判为未知退出。持久标记写入后若取消恰好发生在启动前复查、又没有停止凭据，保守保留占用待调查，不靠“看起来尚未启动”清除。

本轮首测54通过（20.44秒）；补充新进程读取未知退出记录及占用竞争后，所有权/登记/资格/计划/预检/取消/退出凭据联合140通过（25.63秒），Ruff通过，无训练。真实两个进程文件锁互斥与新进程封锁已验；断点使用异常注入，未做主机断电、磁盘故障或分布式文件系统验收。停止凭据只证明预检退出，不是预算结算或训练资格。下一步g19累计预算与执行身份绑定，g20公开接线/执行前资格复验仍待。

g18c/d已完成不可变策略登记与服务端维护者资格清单读取（用户2026-10-08明确选择）。`CNNControlRegistry`以策略ID/版本的摘要作为目录名，成功隔离预检后写入私有暂存目录、fsync文件、原子rename发布；同版本不同字节/架构/初始控制摘要拒绝覆盖，重复登记只复验，不重写。读取返回已复验的不可变bytes快照而非任意路径，检查两次文件观察。普通失败/取消清理本次暂存目录，崩溃遗留暂存目录不构成可读取登记；没有自动清理历史数据。

资格与存储独立：`MaintainerControlQualifications`每次读取服务端维护者清单，严格校验摘要/目标/初始控制/资格版本，缺失、重复、格式损坏、读取中变化或revoked均拒绝。`inspect_qualified_control_policy`共同复验登记字节及当前资格，qualified可为true但training_ready始终false。资格版本与预算ID不属于策略字节身份，资格版本更新不覆盖原文件。旧预检报告只作历史兼容证据，不代替当前资格或执行前复验。

本轮登记15通过（6.04秒，含一次真实固定策略子进程预检）；加入资格清单、计划、预检/取消及原退出凭据联合129通过（20.29秒），Ruff通过；均无训练。并发测试为两个注册实例/两个线程竞争真实目录原子发布，预检使用注入报告，不等于跨进程预检所有权实测。g18还缺预检封锁/所有权的重启、多实例持久化；g19累计预算及g20公开接线仍待，不能宣布整个控制链路完成。取消以原子发布前最后检查为界，发布之后的取消不删除已提交的非授权登记。

g18b已完成预检取消：`run_owned_preview`新增可选CancellationToken，启动前取消不创建子进程；启动后的取消终止所属Job Object并观察空进程树，CNN丢弃报告，不返回成功结果。预检退出后与报告返回前再次检查取消。未传令牌时保留原退出凭据字段，Transformer调用/凭据解析无需迁移。

同时将stdin通信移到受监督线程，修正Windows `communicate(timeout=...)`在写管道时可能未进入超时等待的问题；主线程覆盖输入传输、运行等待的截止时间和取消。退出/通信无法证明时继续报未知并封锁CNN当前进程后续尝试；普通已证明退出的取消不触发该封锁。截止时间后允许有界终止/清理等待，不声明硬实时响应或OS内存配额。

本轮取消首测41通过（26.76秒）；补齐实际CNN子进程取消、终止失败拒绝后，联合原退出凭据、CNN计划/预检共99通过（20.83秒），Ruff通过；无训练。真实8MiB输入/不读stdin子进程验证超时和取消，不是容量压力测试；仅特意超过管道缓冲容量。g18剩余不可变登记、并发冲突、可信资格签发/撤销复验与重启/多实例封锁所有权，未开放HTTP。下文g18a的“取消待完成”为历史状态。

g18a已完成Windows有界子进程兼容预检：`cnn_control_preview.preview_cnn_control_policy`仅接收固定bytes和内部计划，复用既有Job Object监督，先归属后发送输入，限制策略1MiB、请求2MiB、报告4KiB、超时1～30秒及进程内单槽。不确定退出后封锁本进程后续预检，不返回可用凭据；不把关闭句柄当退出证据。计划序列化后重新解析、重建并逐字比较规范内容，不仅比较自报摘要。

子进程复用固定策略加载器与9维观测，用首个合法决策边界的一组固定合成观测做一次CPU ORT推理，动作须有限且在配置范围内。返回`qualified=false`、`training_ready=false`，报告绑定请求随机标记摘要、计划和策略字节。父进程不加载策略；这不是资格认证、收益评估、所有输入安全证明、OS安全沙箱或硬内存配额。

g18a本轮首测63通过（20.85秒）；与已有无训练Adapter和真实Windows子进程退出/超时专项联合85通过、1训练项排除（21.27秒）；补加父进程禁止加载断言后单项1通过（6.15秒）。这些检查重叠，不相加。g18仍未完成：取消、不可变登记/并发冲突、可信资格及撤销复验、跨进程/重启后的封锁所有权仍待；没有登记或公开HTTP路径，因此任何当前失败都不产生可用登记。

g17已完成内部只读计划：`dsnnml/service/cnn_control_plan.py` 的 `plan_cnn_control` 复用CNN执行器参数解析，校验闭合控制配置、策略声明/目标摘要与预算身份，返回不可变规范JSON及摘要。`training_ready`恒为false，明确四个待验门禁；不加载策略、不创建Run、不预留预算。执行器复用同一范围校验，保留原有错误信息与架构摘要合同。

2026-10-08本轮37项新计划测试及14项已有无训练Adapter测试共51通过（6.12秒），1项真实训练测试明确排除，Ruff通过。首次沙箱运行37通过、7项临时目录权限错误，限定范围提权重跑后通过；不是训练或HTTP验收。下一步g18，不将客户端资格版本声明视为可信资格证据。

内部固定策略学习率控制已实现：9维观测、固定CPU ONNX策略、有界动作仲裁、与优化器共同保存的控制状态、恢复校验和CNN epoch安全点。
OPT-01g-16实际验证了3epoch连续训练与2+1恢复一致，包含末轮Adam、权重、历史及ONNX字节。
测试用常量策略，证明接线与恢复，不证明策略学习效果；预算回调固定返回30秒，不是持久预算验收。

源码依据：

| 职责 | 当前源码 | 公开接入仍缺什么 |
|---|---|---|
| 控制权、预热、周期、越界策略 | `dsnnml/training/parameter_control.py` | 将可信冻结计划从订单传入，不能允许任意运行时改参 |
| 固定策略加载与适用范围 | `dsnnml/training/control_policy.py` | 服务拥有的策略登记、可信资格来源、隔离预检 |
| CNN控制执行与预算检查 | `dsnnml/service/cnn_control.py` | 真实累计预算所有者、节点进程传输与实例重建 |
| 保存与恢复 | `dsnnml/training/control_commit.py`、`cnn_control_history.py` | 公开Run重试身份映射、监督退出与交付故障窗口 |
| 训练调用 | `dsnnml/service/cnn_execution.py` 的内部 `_controller` | 公开生产单准入、Schema、错误、能力发现；当前未开放 |

现有 `CNNControlSession.validate_context` 只允许独立CNN、CPU、完整epoch、同Run；拒绝候选微调、HPO、batch检查点、CNN→LSTM、导入初始化及跨Run恢复来源。
纯仲裁类能表示HPO交接，不代表CNN执行器已允许该组合。
固定策略限制为≤1MiB、≤32算子节点、小型静态float32图，输入 `[1,9]`、输出 `[1,1]`；不能接入任意业务SAC模型。

## 2. 设计方式

g20b订单字段草案（尚不可向生产单HTTP提交；不代表接口已开放）：

| 字段 | 值类型/范围 | 中文含义 |
|---|---|---|
| training_control.node_id | 字符串，1～128字符 | 精确匹配独立CNN节点 |
| control.warmup | 整数≥1 | 预热epoch数 |
| control.interval | 整数≥1 | 决策间隔，warmup+interval必须小于配方epochs |
| control.minimum / maximum | 有限正数，minimum≤maximum | 学习率下界/上界，必须包含配方初始lr |
| control.fallback | stop（默认）/hold_last | 异常动作时停止或保持上一学习率，不自动裁剪 |
| policy_reference | 闭合固定引用对象 | 字段见第6节资格记录身份，不包含status/qualified；提交引用不授予资格 |
| budget_seconds | 整数1～3600，必填 | 根Run累计训练预算；重试不得重置 |

上表control、policy_reference和budget_seconds均位于training_control内。epochs和初始lr只从配方读取；不得在控制对象中重复指定。省略整个training_control表示普通训练；null或非法对象必须报错，不能静默忽略。预算ID由服务端根据不可变生产单ID生成，不由客户端指定。当前只有Schema/纯计划与内部复验，正式提交仍拒绝该字段；推荐预算需要真实任务耗时依据，本批不虚构通用推荐值。

采用单一准入 Module，由它验证策略引用、目标配方、初始控制计划与预算身份，输出不可变执行计划。
它的 Interface 同时供预检、生产单受理和执行期复验使用；这些调用点不能各自复制准入规则。
`CNNControlSession` 保持训练循环的 Adapter，不负责读取HTTP请求、创建策略登记或重置预算。
策略解析与受控推理放在隔离执行的 Seam 后，不能在API主进程直接执行用户提交的ONNX。

外部提交只提供已登记策略引用和控制配置，不传Python回调、控制对象、文件任意路径或可执行代码。
客户端传来的 `qualified=true`、预检通过标记和原型状态不构成资格。
策略身份至少绑定id/version/原始字节摘要、目标组件、解析后的架构摘要、初始控制计划摘要和资格记录版本。
策略登记属于算法自己的可验证执行来源，不是外部平台业务资产库或审批数据库。

## 3. 按依赖顺序实施

| 批次 | 算法侧交付 | 验收条件 |
|---|---|---|
| g17 | 纯只读准入计划与稳定原因码，不加载模型/不训练/不创建Run | 参数严格类型、身份绑定、互斥项、计划不变；所有未完成执行条件明确列出，不返回训练许可证 |
| g18 | 服务内不可变策略登记、来源字节/资格证据复验、有界隔离预检 | 无外部权重/自定义算子/不受控路径；篡改、超时、取消、并发登记失败不留下可用登记 |
| g19 | 算法累计预算账本与执行身份合同 | 同请求幂等、尝试不重置余额、持久化先于执行；异常退出不凭心跳释放占用；不能把常量回调当剩余时间 |
| g20 | 正式订单→进程→CNN接线，完整中文Schema及能力说明 | 受理和执行双重复验；普通训练不受影响；来源变化不回退随机/无控制训练；控制未验不开放生产提交 |
| g21 | 公开失败重试与交付恢复 | 新Run身份与固定控制来源分开，预算和已消费决策不重放；坏来源拒绝；完成训练只恢复交付 |
| g22 | 前后端接入说明、参考原型、最小CPU HTTP正负向专项 | 页面依能力发现启用；真实API证据与演示明确区分；父状态/终态/审计信息一致 |

g17可以独立开发，不需要扩大训练或依赖安装授权。后续每批先读测试副作用再执行。
g20/g21公开范围不可绕过现有同Run限制：必须先设计根执行身份、直接来源Run与策略作用域映射，而不是删除现有校验。
公开端点和请求字段在g17/g18合同确定后再加入Schema；本文不提供可直接提交的伪请求。

## 4. 状态和恢复约束

- 结构兼容、策略资格、允许提交、运行成功和业务收益是五件不同的事，分别报告。
- 学习率只在预热后、计划内且非最后epoch的安全点决策；HPO、scheduler、人工改参不能同时写。
- 动作越界或非有限时按已冻结 `stop`/`hold_last` 处理，不自动裁剪，不在同边界重复推理当新动作。
- 决策与Adam/权重/进度一并持久化；保存结果不确定时停止继续更新，重新读取权威记录。
- 控制 `stop` 不是成功交付，取消不自动重开；具体公开终态沿既有Job模型定义，不擅自新增业务审批状态。
- 测试中为比较末轮Adam启用延后清理；生产保留策略必须按实际Run来源引用决定，不将测试开关变成客户端参数。

## 5. 外部团队与待确认事项

后端负责传递版本固定的策略/数据/组件引用，展示结构化拒绝原因和Run状态，不直接改算法优化器。
前端待能力开放后提供学习率上下界、预热、间隔、异常动作策略及累计预算配置，中文解释由算法Schema提供；
在开放之前应展示“内部验收通过，公开提交未开放”，不能依据原型可点选认定可执行。
外部业务审批、用户权限与正式策略资产管理仍由外部团队实现。

已确认首版资格由算法服务维护者通过受信任服务端清单发布/撤销，外部前后端只能引用固定身份，不能提交合格标记。算法不能从模型元数据自行推断资格。此次仅实现内部读取与复验，没有部署真实清单或批准真实策略，也未提供外部资格写入API。
累计预算的持久所有权、超时计费/重放规则须与既有搜索/Run语义对齐，不直接套用常量测试回调。
通用TPE、GPU、策略学习/收益、其它架构和组合不在上述首轮验收结论内，仍保留原计划。

## 6. 维护者资格清单（内部配置，非公开请求）

g20c服务构造参数：`create_app(cnn_control_config=CNNControlServiceConfig(registry_root, qualifications_path))`，默认None；两个路径须为已存在、无重定向的绝对路径，分别为登记目录与资格文件。配置对象传给JobManager，不从订单/metadata/HTTP读取，也不写进公开Schema。配置检查不会创建或批准任何策略；资格文件内容在具体计划检查时复验。g20d配置已传默认Runner，其内部受控节点分支可执行完整监督接线；无配置不能降级普通训练。JobManager正式提交仍有未开放门禁，配置存在不能解除门禁，也不代表真实训练验收完成。文件权限/原子替换由维护者配置，代码的路径检查不能证明ACL安全。

清单路径由算法服务可信配置提供，禁止外部请求指定。所在目录及文件须限制为维护者/服务账号可写，通过原子替换更新；本轮不实现ACL部署、密码学签名或外部审批系统。无有效清单时默认拒绝，不自动使用样例。

顶层仅含`contract="cnn-control-maintainer-qualifications-v1"`、非空字符串`revision`和`policies`数组；总文件≤256KiB，记录≤256。空数组表示无策略获得资格。每条记录：

| 字段 | 类型 | 含义 |
|---|---|---|
| policy_id / policy_version | 字符串 | 精确匹配登记的策略ID及不可变版本 |
| policy_sha256 | 64位小写十六进制字符串 | 原始ONNX字节摘要 |
| target_component | 字符串 | 首版仅与CNNFieldEncoder准入计划匹配 |
| architecture_sha256 | 64位小写十六进制字符串 | 解析后的CNN架构、变量及网格摘要 |
| initial_sha256 | 64位小写十六进制字符串 | 初始控制配置摘要 |
| qualification_version | 字符串 | 本次引用的资格版本，可独立于策略版本演进 |
| status | approved / revoked | 维护者发布或撤销；其它值拒绝 |

同一策略ID/版本/资格版本不得重复，即使两条内容相同也拒绝整份清单。撤销或删除记录在下一次复验生效；不宣称自动终止已运行任务。当前报告是时间点观察，不是可跨排队/重启复用的训练许可证；g20必须在执行前重新读取，持久预算等门禁仍需全部满足。

## 7. 当前受控训练与失败恢复接入合同

1. 维护者在服务构造时提供第6节配置，策略必须先登记并列入资格清单。前后端不提交路径、清单文件或批准标记。
2. 前端读取`GET /capabilities/cnn-training-control`。`submission_supported`、`retraining_supported`、`retry_supported`均按当前可信配置路径及运行模式可用性返回，不表示任何策略已批准、具体来源可恢复或已有GPU支持。接口不返回本地可信路径。
3. 后端向既有`POST /production-orders`提交完整订单，增加`training_control`对象，字段/类型/中文说明以OpenAPI的`CNNTrainingControl`为准。对象包含`node_id`、`control`、`policy_reference`、`budget_seconds`；`epochs`、初始`lr`继续放在CNN节点参数中，不重复配置。策略引用的七个身份字段见第6节，不包括status。
4. 首版要求独立CNN、显式CPU、ONNX交付及已有控制计划允许的完整epoch配置；不与HPO、导入ONNX初始化或增量候选混用。服务端为Windows thread管理器，但CNN节点仍在受监督独立子进程执行，不是线程内直接训练。
5. 返回202后按既有`GET /jobs/{id}`轮询pending/running及终态；保留同一幂等键与同一快照重放查询，不以新订单绕过恢复限制。提交拒绝返回422；结构错误走既有请求校验，资格/运行条件错误走PRODUCTION_ORDER_INVALID及errors详情。数据文件不存在仍沿用既有400合同。前端不要仅按HTTP状态码推断具体原因。
6. 受控失败来源使用`POST /jobs/{id}/retry/validate`预检，再使用`POST /jobs/{id}/retry`恢复；两者传相同的`{"idempotency_key":"来源内唯一且稳定的键","reason":"可选原因"}`。键必填、非空且≤128字符，reason≤500字符；不得改参数或预算。预检200需继续检查`eligible`和`issues`；通过时`checkpoint_eligibility=not_fully_evaluated`，已检查项见`checked`，登记与执行前仍会重验。预检可能运行限时隔离CPU数值检查，但不训练、不新增Run、不扣训练预算。只读检查会保留自身监督凭据，不代表完全零文件写入。
7. 恢复沿用原订单、固定控制身份、权重/优化器/RNG/控制历史和原根剩余预算；新Run只延续尚未完成的epoch，已完成训练则仅交付。单恢复链不允许多个可执行后继。同键同请求返回原Run（包括失败或pending），不重新派发；不能换键绕过未知占用。未知停止、未结算预算、缺失/变化检查点、资格撤销或无剩余预算均拒绝。缺键或未满足恢复条件返回409/CNN_CONTROL_RECOVERY_NOT_READY，身份/分支冲突返回409/JOB_RETRY_CONFLICT。202后轮询`GET /jobs/{id}`；此前预检通过不保证最终成功。对于队列拒绝等尚未预约预算的登记，服务会事务性关闭未使用许可，保留旧Run；只有该证明有效且旧Run已终态，才允许向原有效来源（不是无检查点的失败登记Run）使用新键预检/提交恢复。已预约或缺失证明的未知运行仍需维护者核查，不能仅依据failed/超时自动释放或退款。
8. 明确选择`POST /jobs/{id}/retrain`则创建全新训练。training_control省略继承来源（普通来源仍无控制），对象完整替换且不深层合并，null拒绝。重新训练会复验当前资格及参数/架构匹配，不继承旧权重、进度、动作或旧预算。修改epochs/lr/架构等时原策略引用可能不再匹配，需维护者提供相应合格策略，不能自动降级普通训练。结构错误沿用RETRAIN_CONFIGURATION_INVALID；重新提交资格错误沿用PRODUCTION_ORDER_INVALID。同幂等键重放只返回既有Run，不重新执行或扣费。界面不得自动把失败续训替换成重新训练。

最小实测使用常量测试策略，只证明工程链路，不证明策略改善收敛或业务效果。外部团队负责业务权限、资产管理和界面；本仓库维护算法合同、资格复验、运行状态与交付证据。
