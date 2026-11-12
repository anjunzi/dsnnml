# DSNNML 模型生产算法服务

P1首批进展（2026-11-12）：CNN时序组合与普通FieldSurrogate的主服务退出／严格恢复，Windows、Linux各20项最小CPU/HTTP验收通过，覆盖thread/process及完整epoch／完成训练后的窗口。保留来源、只续剩余轮次；未修改算法、API或依赖。样例已补恢复调用说明。详见[计划及剩余范围](design/算法服务演进计划.md)和[回执](design/P1组合恢复验收记录.json)；P1整体未完成，不生成Docker交付包，WIN01待审、FMU暂缓。

交付 P0-1（2026-11-12）已完成本机限定验收：正式[离线交付流水线](deployment/docker/OFFLINE_DELIVERY.md)贯通准备、校验、断网构建、回执绑定、导出与导入；不依赖已清理的旧 DSNNML 标签。新候选源码提交337959b，六组镜像专项54通过／0跳过，导入后gRPC两镜像各7项复验通过；合同检查Windows59通过／42项Linux专属跳过、Linux101通过。历史联合包约3.31GB，包含21个既有样例模型及来源说明；本轮已按授权删除两份Docker归档及重复副本，保留最新P0-1 CPU/GPU镜像、来源资料和失败记录。身份与回执见[本批台账](deployment/docker/offline-delivery-p01-20261112.json)，P0-1不更改全版本冻结资格，当时未改算法、HTTP接口、依赖锁或恢复规则。交付 P0-2 的[限定方案](design/容器生命周期与恢复方案讨论.md)已完成本机限定验收：CPU/CUDA各2条实际停机恢复链路通过，含三代仅交付及拒绝路径；不代表目标环境或全部模型资格。P1完成且用户再次确认前，不构建或导出Docker交付包。目标Ubuntu／完整矩阵仍待验，WIN01待审、FMU暂缓；本节P0编号指交付收敛，不是历史评估指标P0。

存储清理更新（2026-11-12第二批）：删除两份Docker归档及重复上下文／验收工具副本，逻辑文件量约6.75GB；保留最新P0-1 CPU/GPU镜像、源码、Python3.8环境、样例和恢复证据。当前没有可直接交付的联合镜像tar；P1完成并再次确认后才重新生成。详见[清理台账](deployment/docker/workspace-cleanup-p02-20261112.json)及[Docker交付说明](deployment/docker/README.md)，历史“包保留”不代表当前可用性。

当前交付主线（2026-11-12用户确认）：保留Python3.8、FMU继续暂缓，优先离线导入运行；先做进度收敛、文档/样例完善及本机最小真实GPU验收。允许必要的隔离安装更新和审核后的Git提交推送，不自动全量升级依赖、不上传运行数据或镜像到Git。目标Ubuntu/GPU配置待提供，本机结果不等于目标机资格。以下历史“不安装/GPU/推送”约束仅描述当时批次，不覆盖本次授权；不补造旧凭据、不静默重训，WIN01仍待审。

当前 DELIV-07（2026-11-12）：已复用 CPU 机制接通普通 GPU 训练的持久启动、停止观察及恢复准入；停止证明不足拒绝，不补造旧凭据、不静默重训。Windows CPU/CUDA 监督22项通过；Linux新镜像监督CPU/CUDA各11项、GPU恢复12项、重启围栏6项通过。仅两处服务实现改变，依赖、训练算法及API字段不变；旧镜像/归档不会自动获得新能力。新候选身份与验收见 deployment/docker/gpu-stop-image-candidates.json；接口示例及限制见 design/GPU持久监督与恢复接入说明.md。同一可信OS/容器作用域内的服务退出已验，不代表跨容器/宿主、驱动挂起或未知目标Ubuntu资格。Python3.8保留，FMU暂缓，WIN01待审。

历史 DELIV-04/06 离线交付增量（2026-11-12；以下仅描述旧候选）：CPU/GPU两个linux/amd64镜像已完成本机导出、重新导入及断网运行验收，Python3.8.20，FMU未安装。CPU通过2个真实HTTP订单及21模型重生成；GPU通过10个CUDA订单及3个CPU-only拒绝场景。镜像身份不变，新增gRPC两镜像各7项、GPU限定恢复12项、CPU监督/恢复6项全部通过，0跳过；算法代码未改。gRPC限容器回环TCP；GPU数值/HTTP恢复不等于GPU服务退出后的持久停止证明资格（该机制仍限CPU）。非全新Docker或目标Ubuntu认证，ONNX推理仍为CPU，Linux TPE不扩大。本批只读挂载测试工具，不将开发依赖安装进镜像；旧包和失败证据保留。镜像、验收边界与重跑入口见deployment/docker/README.md、offline-image-candidates.json及offline-image-runtime-acceptance.json。Git历史已按冻结候选与敏感/运行文件清单核对，提交推送进度以Git交付核对记录为准。

NEXT-05D1已修复CNN→LSTM可信启动凭据传递；独立新候选0.1.16 / 1next05d1的Windows、Linux各85项限定CPU/HTTP验收通过，旧无凭据/未知停止仍拒绝、完成点不重复优化。仅两处算法文件变更；NEXT-04原包、失败证据及413/488项历史台账保留，不转计新包。NEXT-05D其余精确需求及新候选全版本验收仍未完成，WIN01待审、FMU暂缓。

<details>
<summary>历史冻结基线与当时执行约束（非当前授权）</summary>

当前进入已确认第二阶段：SAFE-01 Linux监督已完成本地限定收尾，SAFE-02A完整载荷语义及SAFE-02B已确认只读引用/保留计划均完成本地限定验收；完整引用围栏和隔离执行仍未实现。当前工作区已有增量，以下数值仅属于冻结候选基线，不授新代码资格。CLOSE192候选已冻结（0.1.16，2292源码文件/664包文件，Python3.8）。31能力域当前30个限定CPU域通过、0待执行、1待审。当前候选累计Windows5554通过、Linux5412通过/164跳过；Windows另有22平台跳过。资料域为当前外置文档检查，不增加冻结算法矩阵通过数；本地候选不是正式发布，未安装部署。


已登记：CLOSE192原31域/58批要求保留，补3批，共61批（61通过、0待执行）：60批冻结候选限定执行，1批当前外置资料。CLOSE239双平台各新增341通过、复用12项，旧98份同候选回执完整保留。CLOSE239资料复验保留在原handoff；CLOSE240归档资料核验另见原归档回执；旧冻结资料失败不改写，跳过不授资格。

已完成与未完成：SAFE-01已完成已确认范围的本地限定收尾：只读预检监督、普通CPU持久准入、Linux串行搜索所属后代/持久结算/五代恢复、Windows新终态硬退出及未知停止拒绝均有专项；SAFE-02A已补固定CNN→LSTM模型/优化器及最佳权重交付绑定的只读校验；SAFE-02B已补状态/有界间接引用、不可执行保留计划及隔离设计；剩余为完整引用协调/持久围栏、隔离实现（另需批准）、新候选剩余全版本回归（NEXT-04已冻结），不把任意后代、整机故障、取消Run恢复或Linux TPE视为已开放。CLOSE02-WIN01历史10秒延迟未归因，继续待审，不重复正常路径复测；P0不能写成全部通过。原限定P1与补充选择完成不等于1149文件全量回归；独立批准、目标环境及真实业务验收仍待确认，GPU、生产SLA及FMU未放行。

执行边界：保留来源、祖先、累计预算及部分产物，不放宽120秒、不静默重训。FMU暂缓；不安装部署、升级、GPU/压力测试、删除真实资产或commit/push。

冻结包与工作区状态（CLOSE192，2026-11-10）：CLOSE169深层恢复、CLOSE172导出/评估、CLOSE173有效性门禁、旧overrides拒绝及样例更新均已纳入。原工作区各158项、Windows253项、Windows234项仅作历史，不相加；本候选实际结果已独立登记。P0-1已完成，P0-2只统一资料，不代表14个P0域全通过。冻结后当前状态资料外置维护，原包/失败证据不回写，不重构未变算法wheel。

下一步：保留WIN01待审，SAFE-01/02A及SAFE-02B已确认只读范围已完成本地限定验收（本轮取演进计划首节及safe02b-final-closure回执）；NEXT-01已核对新候选范围与31域回归矩阵（同输入复用各115项、当前新增各17项，不授新候选资格）；NEXT-02/03选定监督、搜索及订单/跨模型恢复衔接已验（回执next23-final-closure）；NEXT-04新包身份已核验；NEXT-05D新增231项/平台；CNN时序传递修复已在独立新候选限定验收；继续剩余精确需求；完整使用围栏/隔离执行单独规划批准；真实清理另需授权。旧无凭据、未知停止和取消Run继续拒绝恢复，Linux并行/异常/TPE不自动开放。CLOSE192/CLOSE240原件保留，新代码不得继承旧候选通过数。最小CPU授权继续有效；已清除持续目标，无新目标或小时任务，不安装部署或自动删除。

交付核对与归档入口：[最终交付清单与外部确认项](design/最终交付清单与外部确认项.md)（CLOSE240，资料包非安装包）。

</details>


当前进度、未验证项和下一步以[算法服务演进计划](design/算法服务演进计划.md)首节为准；下方历史记录不代表当前候选资格。

## 接入与分工入口

P0-1已完成并纳入CLOSE192（2026-11-10）：新回归报告增加`evaluation.metric_validity`，常量/单观测R²及含零真值MAPE不能作为必需验收项放行；缺失或矛盾证据也拒绝。历史报告、权重和训练恢复状态不改。前后端请按[指标有效性与验收门禁](design/API接入总规范.md)区分训练成功、指标不可用和质量未达标。原234项Windows工作区专项只作历史；当前候选公共修复、CNN共享恢复及批准ONNX等选定影响面已双平台复验，完整P1模型域仍单列。

2026-11-10修复：LSTM单步ONNX状态batch轴改为1，回归R²去除固定分母epsilon并使用双精度；新模型卡将原量纲汇总移到诊断区。后端/前端请按[API总规范的回归指标修正](design/API接入总规范.md)读取`regression-evaluation-v2`，历史模型卡和权重不覆盖。修复已包含于当前CLOSE192；原始ONNX的batch=1/2/4、非零初始状态和五步y/h/c比对已验，可选onnxsim简化路径未验。

- 训练操作速查：[模型生成与训练五种形式接入规范](design/模型生成与训练五种形式接入规范.md)，含前后端调用顺序、请求示例和职责边界。
- 后端：先读 [API接入总规范](design/API接入总规范.md)，再查逐接口示例和错误处理。
- 前端：查 [模型架构设计能力对照](design/模型架构设计能力对照.md) 与 [外部团队任务清单](design/外部团队任务与验收清单.md)，区分定义、规划、训练和恢复。
- 数据团队：按 [数据集与数据库对接规范](design/数据集与数据库对接规范.md) 提供带版本和校验信息的数据；业务数据库由外部团队维护。
- 维护者：以 [当前基线](design/项目当前状态与交付基线.md)、[开发计划](design/算法服务演进计划.md) 和 [交付身份](design/BASE-03b_安装交付一致性.md) 为准，不将历史通过数当作当前完整版本资格。

## 当前文档与开发口径（2026-11-10）

对外统一从 [API接入总规范](design/API接入总规范.md)、[团队任务清单](design/外部团队任务与验收清单.md) 和 [文档索引](design/文档清单与维护规则.md) 查阅。接口字段快照、逐接口调用模板已覆盖当前注册HTTP应用，不代表当前工作区全部能力已冻结或部署。

多目标TPE队列祖先绑定已有实现：首次启动/取消及中断重放须匹配准备时的全祖先、订单和原pending Run，不能静默采用新祖先快照。公开根提交 `POST /cnn/tpe/multi/orders` 与失败恢复 `POST /cnn/tpe/multi/jobs/{job_id}/retry` 已接通，维护者分别启用、默认关闭。固定CNN→保存自定义LSTM复用也已有源码实现；这些是代码支持范围，不代表当前候选的相应能力域已经验收通过。

SAFE-01工作区增量另行验收。冻结验收基线使用页首标明的CLOSE192候选，按[固定能力清单](design/当前版本验收范围.json)逐项记录。14个P0域中13个取得限定CPU验收结论，核心域因CLOSE02-WIN01历史启动超时未归因仍待审；P1的架构/Shape、CNN、LSTM、FieldSurrogate、GNN及三类时序组合、异常检测、SAC、降维、POD及模态已完成原范围逐需求核对，合同、分析、耦合及当前外置资料亦已完成限定核对；不据共享专项自动推广资格。Windows5554通过/22跳过、Linux5412通过/164跳过是本候选去重结果，Linux跳过不授予数值TPE执行资格。历史专项与旧候选记录保留，不迁移通过数。完整证据和下一步见[计划首节](design/算法服务演进计划.md)，包与源码身份见[交付说明](design/BASE-03b_安装交付一致性.md)。真实候选依赖已获取并核验来源，不等于独立批准、干净安装或目标宿主验收；仅交付不重训，祖先证据、累计预算及部分产物保留。

此前阶段记录已移至文末历史区，持续目标状态以实时工具为准，开发顺序以演进计划首节为准。

CNN TPE 专用 HTTP 路径默认关闭。单种子使用 `/cnn/tpe/orders` 和 `/cnn/tpe/jobs/{id}/retry`；多种子根订单使用 `/cnn/tpe/seeded/orders`，多代恢复使用 `POST /cnn/tpe/seeded/jobs/{id}/retry`。多种子恢复代码支持已闭合训练失败根Run及具有已提交failed结算、实际停止、受保护闭合和历史终态重验的明确导出/发布失败根Run，以及训练失败/受监督异常退出/准备失败或明确导出/发布失败并闭合为failed的子Run。准备失败从可信训练祖先重新导入；交付失败在新Run继承完成检查点，仅导出/发布，不重新训练。保留祖先和部分产物，不返还耗时及epoch预留，冻结配置和累计预算不重置。不支持取消、未闭合、异常退出根Run、提交不确定或未知交付停止。维护者分别设置 `tpe_seeded_submission_enabled`、`tpe_seeded_retry_enabled` 及非空 `tpe_data_roots`，CLI对应 `--enable-tpe-seeded-submission`、`--enable-tpe-seeded-retry`；根订单/单种子开关不会开启多种子恢复。通过 `/capabilities/cnn-tpe-seeded` 区分代码支持、独立启用状态和来源限制，查询本身不检查运行环境。本批根交付专项进度以页首及演进计划为准。此前已验收最小CPU训练多代、准备失败续接，以及两种交付失败的新Run HTTP恢复和幂等重放；已接操作内祖先证明安全复用，不代表任意深度性能验收。仅当前Windows默认线程管理器/受监督节点进程、CPU/ONNX。重放和重启均不自动重新派发，通用生产单/retry不接受此合同。接入、错误处理及前后端分工见[CNN 自动调参接入指南](design/CNN自动调参接入指南.md)，完整范围见[演进计划](design/算法服务演进计划.md)。

受控CNN学习率训练已支持公开CPU首轮训练、fresh重训、完整epoch多代恢复及训练完成后的仅交付恢复；参数、三方分工、幂等/取消/资格撤销处理见[CNN受控训练与恢复接入指南](design/CNN受控训练与恢复接入指南.md)。预检不是执行许可，维护者资格不能由前后端自行声明。

Transformer 有限搜索已接通 `POST /production-orders` 新训练和 `POST /jobs/{id}/retry` 受控失败恢复：仅 Windows 默认线程管理器、受控节点进程、CPU/ONNX；要求五数组合同、摘要及显式幂等键。恢复须有受监督来源和完整数值证据，隔离预检耗时计入根预算；只读 retry/validate 不授予续训许可。详见 [Transformer 接入指南](design/Transformer自定义组件接入指南.md)。

在线观测只读评估：`POST /online-observations/evaluate`核对外供预测/标签的固定来源并返回误差建议；不推理、不训练、不创建Run或发布模型。缺标签返回证据不足，字节一致不等于标签/预测真实。与POD共享受控CPU槽，接入字段和边界见[评审回流手册](design/评审回流开发与验收手册.md)。

POD源算子投影支持`POST /pod-projections`构建登记、查询/下载及轨迹评估；另有独立PODProjection CPU订单、bundle、逐坐标验收及失败重试/阶段复用。采样动力学辨识支持`POST /pod-identifications`及登记查询/下载，另已接独立PODIdentification CPU订单、默认节点进程、多轨迹验收和bundle。两类独立构建API共享单槽30秒、不创建Run且创建非幂等；生产订单使用既有Job接口。辨识重试从固定来源重建，完整生命周期待专项。详见[数据合同与接入边界](design/评审回流开发与验收手册.md)。

受控外部ONNX已支持[登记、CPU训练与失败续训](design/ONNX批准架构训练适配规划.md)：仅能严格映射到批准自定义CNN的单文件，先显式最小探针，再由生产单绑定初始化来源。不是任意ONNX训练，也不继承外来优化器或训练进度。

当前能力与实际验证统一见[交付基线](design/项目当前状态与交付基线.md)，逐组件边界见[组件台账](组件开发台账.md)。
开发顺序见[演进计划](design/算法服务演进计划.md)，未完成项见[统一待办](design/未完成开发与待确认清单.md)。
历史批次记录见 [CODEX_RECONCILIATION.md](CODEX_RECONCILIATION.md)，不再在本页重复维护流水。
当前源码版本号为0.1.16，尚未完成完整版本验收；已冻结本地候选不等于正式发布或目标机安装验收。
模型设计尚未全部完成：已接通五类受控神经网络架构生产路径和五类派生配置；SAC预置和自定义架构支持独立CPU模拟训练、fresh、完整回合续训、评估、ONNX及[受控候选HTTP](design/SAC自定义组件接入指南.md)。候选仅默认thread+默认节点spawn、CPU/ONNX，支持普通/fresh成功父及服务受理的成功候选继续作为直接父；自身失败可完整回合重试，并提供父子固定测试集配对评估，不自动发布或证明全谱系数据独立。分批验收范围以[当前基线](design/项目当前状态与交付基线.md)为准。[SAC版本往返参考原型](design/prototype/sac-component-roundtrip.html)已补齐，浏览器人工验收及更多组合仍待完成，见[架构设计能力对照与外部分工](design/模型架构设计能力对照.md)。
派生POD＋自定义GNN固定组合已接通[CPU执行与设计预检](design/POD-GNN派生组合接入指南.md)；预检通过不等于当前数据或生产单资格。
派生POD＋自定义LSTM同网格组合已接通[CPU训练、重训、候选与恢复](design/POD-LSTM派生同网格组合接入指南.md)；普通CPU训练在受控预算内支持epoch续训，候选沿用既有恢复合同。
同网格预置配方也支持 `POST /jobs/{id}/retrain`：仅复制配置并创建fresh新单；不继承来源权重/进度，新单自身失败仍可重试。
JointTemporalField已支持[配置重训、CPU完整epoch恢复及受控候选HTTP](design/JointTemporalField重训与恢复接入规划.md)：普通成功父或服务受理的成功候选父均可创建CPU/ONNX候选，继承直接父双网络并新建共享Adam，保留最初POD/尺度来源；候选自身失败须有直接完整epoch才可重试，不支持GPU/batch恢复。
Joint候选准备已补实际训练证据、严格数值/新观测检查、指定父Run制品读取及冻结配方核对；独立CPU双网络继承训练/完整epoch内核和候选最终制品已通过最小专项，制品分别记录本次数据与父POD/尺度拟合来源。
Joint候选HTTP复用内部JobManager的限时数值预检、权威父/订单交叉核对、原子预留、派发与失败终态；执行前后复核权威记录，复用既有节点Worker。只接受同单直接失败Run的完整epoch恢复，禁用完成阶段缓存，最终epoch不重复更新。可选直接父子ONNX固定测试窗配对评估进入模型卡，不参与训练/选优、不自动批准发布。候选仅CPU/ONNX、thread/process模式任务管理器+DefaultJobRunner（整Run隔离与节点spawn可嵌套），不继承普通Joint的FMU能力；不能直接提交含incremental的通用生产单，详见专项规划6.14～6.17节。连续代际只读取指定直接父，不递归搜索祖先；新观测相对直接父判定，不保证全谱系数据无重复。
Joint父前提和限时候选预检在受支持服务模式且检查通过时返回`submission_status=conditional`，`eligible=true`仍仅指本次检查范围通过，创建时重新预检。不支持模式仍为`not_available`，禁止提交；预检不训练、运行ONNX或创建订单。重试预检只验直接完整epoch文件，不证明数值恢复成功。
Joint候选的初始Run失败且没有检查点残留/完成阶段/交付制品时，可显式调用`POST /jobs/{id}/restart`（先`/restart/validate`）；必填`mode=from_parent`、原因和幂等键，创建新订单/Run，从原固定父权重重新开始，原参数/数据不变。不是`retry`的静默回退，不重拟合POD，也不覆盖失败记录，详见专项6.16。
时序各路径的新训练、fresh、retry、候选与交付边界统一见[训练模式对照](design/训练模式能力接口说明.md)；前后端以具体图声明控制入口，不从交付格式或同名组件推断恢复资格。

## 1. 给用户怎么讲

DSNNML 可以理解为一座“模型工厂”：

1. 在数据管理中登记试验数据、高维快照或 LTI 状态空间对象；
2. 选择场景模板，或由专业用户设计模型组件图；
3. 提交一张生产单，平台依次完成预检、训练/拟合、重构、评估和导出；
4. 在任务详情查看每个阶段，达标后发布为模型资产版本；
5. 当前通过 ONNX、离线模型包或 gRPC 服务交付；部分无状态模型支持真实 FMU 打包，目标宿主仍需 Python/ONNX Runtime。

用户购买和使用的是一个完整模型，而不是若干需要自行拼装的算法零件。

## 2. 产品边界

### 算法服务负责

- 模型配方、组件图、数据端口和生产就绪检查；
- 单组件或多组件模型的训练、拟合、评估和导出；
- 算法生产单、运行状态、阶段、事件、取消、重试和恢复；
- 模型卡、ONNX/bundle 交付物和 gRPC 推理；
- 通过同步 HTTP 提供界面守恒校正、抽气残差重分配和多速率时间对齐；不承担联合仿真调度；
- 稳定 API、文件 Schema、错误码和前后端接入说明。

### 算法服务不负责

- 业务数据、用户、权限、资产版本和发布审批的持久化；
- 平台页面、业务流程编排、部署控制台和用户交互；
- 多个已发布模型在虚拟试验中的连线、调度和联合仿真；
- 替用户决定验收阈值或自动发布不合格模型；
- 把“算法库中存在”宣传成“已经接通生产”。

## 3. 当前架构

```text
外部前端
  │ 调用外部平台业务 API
  ▼
外部平台后端
  ├─ 数据对象、配方、生产单、任务、资产和权限持久化
  ├─ 预检、发布、部署和审计编排
  └─ 调用并适配 DSNNML HTTP / gRPC / 文件契约
          │
          ▼
DSNNML 独立算法服务（本仓库）
  ├─ domain/       ModelGraph、ExecutionPlan、生产形状
  ├─ service/      FastAPI 训练控制面
  ├─ training/     数据、训练、PINN 约束、日志、报告
  ├─ models/       神经网络、PINN、降维/降阶、重构
  ├─ export/ fmu/  ONNX、签名、FMU 兼容和实时性检查
  └─ inference/    gRPC 在线推理
          │
          ▼
模型资产：ONNX / bundle / card.json / events.jsonl（部分无状态模型可选 FMI 2.0 `.fmu`）
```

当前仓库已经构成完整的独立算法服务，并不承担平台业务后端职责。`service/` 使用内部 SQLite
持久化算法生产单与运行状态，并保留 JSON 恢复副本；该数据库属于算法服务内部实现，外部后端
不得直接读写，而应保存自己的业务对象以及 `order_id/job_id` 映射。平台数据库、对象存储、
用户权限、资产发布和部署编排由外部后端负责，不作为本项目缺口。排队原子取消、运行中协作式取消、
可选隔离进程强制终止/硬超时、失败任务原样重试、POD/DMD/Krylov/BT/GNN 来源阶段恢复及
LSTM/GNN/FieldSurrogate/Transformer epoch 续训已经实现。当前服务部署模式以单实例任务存储为基线；
如外部平台需要多个算法服务实例，应由部署架构先完成任务路由和实例归属设计。

### 当前能力结论

| 范围 | 当前结论 | 后续演进或外部责任 |
|---|---|---|
| 算法生产 | LSTM/PINN、POD→GNN→Decoder、固定 POD+LSTM+RBF、POD/DMD、Krylov/BT、独立 RBF、Transformer 异常检测和 CNN 网格回归已形成生产链路 | 固定 JointTemporalField 和 SAC 模拟训练已接通；冻结 CNN→LSTM CPU 组合已接通；任意 DAG、其它 CNN 组合和真实数据验收仍待演进 |
| 服务控制面 | 图校验、生产单、内部持久化、状态/SSE、取消、重试、检查点、交付门禁已实现 | 多实例部署路由和更细粒度恢复属于算法服务演进 |
| 交付与推理 | ONNX、降维/ROM bundle、模型卡/事件/阶段 Schema、gRPC 推理已实现 | 部分无状态模型可选真实 FMU；目标平台验收仍待完成；资产发布、密钥托管和部署属于外部平台 |
| 平台集成 | 已提供 API、错误码、文件契约、原型和对接说明 | 业务数据库、对象存储、鉴权、资产、发布、正式前端由外部团队实现 |

当前 17 个预置注册项均为 `production`，包含受控 SACAgent、POD 投影/辨识和模态截断补偿；注册项不等于产品基础节点面板。CNNFieldEncoder 的生产能力
包括独立规则网格回归和受控冻结 CNN→LSTM CPU 特征组合；不等于任意组合或稠密场重建。
组件级边界见 [组件与生产能力台账](组件开发台账.md)，负责人和验收条件见
[V4 实施 WBS](design/DSNNML_V4实施WBS.md)。不能把“算法库中已有类”直接解释为“产品已经
可生产”。

测试、容器、发布候选和目标机待验收口径统一见
[当前状态与交付基线](design/项目当前状态与交付基线.md)。此前缺陷检查和修复背景见
[历史检查报告](design/项目整体检查报告_20260909.md)，当前能力以交付基线为准。

### 技术基线

- 生产环境使用经验证并以镜像 digest 固定的 CPython 3.8；Windows 回归基线为 3.8.10，当前 Linux 容器基线为 3.8.20；
- 训练设备默认 `cpu`；服务接受 `gpu`、`cuda`、`cuda:N`，入队前检查 PyTorch CUDA 运行时和显卡索引，并把别名归一化为 `cuda:N`；
- LSTM/PINN、固定 FieldSurrogate、显式 GNN/PINN/Decoder、Transformer 异常检测和 CNN 网格回归训练可使用 CUDA；POD/DMD/Krylov/BT 独立降维和独立 RBF 拟合使用 CPU 路径；
- Transformer 使用完整窗口的双向注意力，交付离线检测 ONNX；最终测试指标由 CPU ONNX Runtime 计算，不承诺因果实时预测或 FMU；
- LSTM 保持单向因果结构，归一化统计量随模型保存，推理状态显式输入输出；
- GNN 生产路径使用固定拓扑和原生 ONNX 算子，不依赖自定义算子；
- 合成数据和本机延迟只验证链路，真实精度和目标硬件性能必须重新验收；
- CNN、JointTemporalField、SAC 可显式请求真实无状态 FMI 2.0 FMU；其它路径的生命周期模拟检查仍不等于打包。

### 最小全链路测试数据

当前提供13组生产样例、16张生产请求，另有4份仅数据预检请求，覆盖现行13类数据合同。
包含预置Conv2d、保存结构定义的Conv1d/Conv3d、模态补偿、独立模型与固定组合；完整目录与能力边界统一见
[sample_data说明](sample_data/README.md)，本批结果见[样例更新记录](sample_data/更新记录_20261024.md)。

推荐先执行 `python -m scripts.prepare_sample_data --check`，再使用
`python -m scripts.prepare_sample_data --output-dir <不存在的新目录>` 创建本机请求包。
准备器保留数据字节、验证原摘要、重建URI及幂等键、输出图/数据预检请求；不训练或覆盖原文件。
仓库旧绝对路径不是跨机器可直接提交的地址，`verify_minimal_*` 脚本会真实训练/拟合，不能当只读检查。

## 4. 一单一模型与内部组合

同网格POD→LSTM→PODDecoder已支持受控CPU完整epoch与显式完整batch恢复，必须通过真实来源/检查点校验；
不等于任意图联合训练，也不以ONNX替代训练状态。当前样例与接口能力为准，不沿用早期“仅阶段复用”的口径。

`ModelGraph` 是模型配方快照。它由节点、边、输出节点和训练模式组成：

- 网络节点：LSTM、GNN 等可训练模型；
- 约束节点：PINN/守恒约束，只在训练期作用于目标网络；
- 降维节点：POD、DMD、Krylov、平衡截断；
- 重构节点：POD Decoder、RBF；
- 最终输出节点：定义模型对外接口。

当前生产 Runner 已接通：

| 生产形状 | 组件图 | 状态 |
|---|---|---|
| 时序黑匣 | `LSTMBlackbox` | 可生产 |
| PINN 黑匣 | `LSTMBlackbox + PINNConstraint` | 可生产 |
| 畸变场代理 | `PODReducer → GNNTopologyModel → PODDecoder`，可附加 PINN | 可生产 |
| 时序场代理 | 复合组件 `FieldSurrogate`（内部 POD+LSTM+RBF） | 可生产；NPZ 时序场输入，交付 ONNX |
| 同网格时序场 | `PODReducer → LSTMBlackbox → PODDecoder` | 0.1.8 源码接通；观测历史到下一时刻物理场，ONNX；仅已完成阶段复用 |
| 独立降维分析 | 单节点 `PODReducer` 或 `DMDReducer` | 可生产；交付 bundle，不交付 ONNX/FMU |
| 状态空间降阶 | 单节点 `KrylovReducer` 或 `BalancedTruncationReducer` | 可生产；稳定 LTI `.npz` 输入，交付 ROM bundle |
| 空间升维 | 单节点 `RBFLifter` | 可生产；NPZ 坐标/拟合/验证输入，交付无状态 ONNX |
| 模态截断补偿 | 单节点 `ModalTruncationCompensator` | 独立CPU、固定POD及显式分区NPZ；高阶系数ONNX，支持完整epoch失败续训；非全场重建，见[接入说明](design/模态截断补偿接入说明.md) |
| 离线窗口异常检测 | 单节点 `TransformerAnomalyDetector` | 可生产；正常训练/正常校准/带标签测试 NPZ，交付整窗检测 ONNX |
| 规则网格监督回归 | 单节点 `CNNFieldEncoder` | 可生产；三集合网格/目标 NPZ，交付目标向量 ONNX；支持兼容完整 epoch 续训 |

已接通的生产 Runner 组件通过 `NodeRunnerRegistry` 按执行计划定位节点和阶段（PINN 为附加约束）。GNN 场代理已拆为
`PODReducer`、`GNNTopologyModel`、`PODDecoder` 三个显式执行步骤；节点异常会携带
`stage_id/node_id/component`。生产单支持 `node_id.port → ArtifactRef` 命名绑定，本地
Parquet 可直接驱动黑匣训练或纯 POD/DMD 快照拟合；显式 GNN 场代理由同一个本地 NPZ 中
逐行对齐的 `conditions/fields` 驱动，并分别绑定到 `pod.snapshots` 和
`network.conditions`；仅接受含 `artifact_id` 的对象，不接受字符串引用或 `id` 别名。独立降维单要求
`reducer.snapshots` 输入端口，按时间留出集计算 R²、RMSE、MAPE、最大误差和相对 L2，并生成
含 `manifest.json/reducer.pt/report.json` 的 ZIP bundle。独立 RBF 使用
`lifter.interpolation_data` NPZ 输入端口，严格区分形状参数拟合样本与独立验证样本，报告
插值矩阵条件数、LOOCV 和验证指标，并交付 `(batch,S)→(batch,G)` ONNX 算子。显式 GNN 的
POD/GNN 节点现在把
具名输出端口发布为带 SHA-256 的 `output_artifacts`，下游节点按图边解析为输入
`ArtifactRef`，执行指纹和阶段清单均记录该引用；跨 Run 导入会重写物化路径而保持内容身份。
显式图中的 GNN 会从 POD 检查点重建 reducer、拟合报告和系数，Decoder 会从自包含的 GNN
v2 检查点重建 GNN 与 POD，不再继承上游阶段的活动模型对象。远程对象存储物化仍由平台后端
负责。节点身份、阶段、端口、参数、输入引用和指纹现可封装为版本化
`NodeExecutionEnvelope`；注册表可以脱离完整 `GraphExecutionProfile` 执行该信封，阶段清单会
保存同一快照。信封也能从任意合法 `ModelGraph + ExecutionPlan + node_id` 构造，但这不等于该图
已经通过生产就绪校验。所有生产节点现先构造 `NodeExecutionRequest`，其中
`NodeRuntimeResources` 描述 Run、已物化工作目录和设备；独立 POD/DMD/Krylov/BT/RBF、固定
`FieldSurrogate`，以及显式场代理的 POD/GNN/Decoder 节点已移除本地 `payload`，默认由
`NodeProcessExecutor` 在 Windows
`spawn` 子进程中消费同一 JSON 请求，并复用父进程的阶段缓存与协作取消。节点强制取消和硬
超时会回收节点进程树：Windows 使用 Job Object，POSIX 使用独立进程组，失败时降级并在阶段
清单的 `process_termination` 留下实际后端、整树回收结果和错误。FieldSurrogate 的
运行覆写、模型相对路径和直接来源 Run 仅通过受控运行时元数据传递；工作目录路径和恢复来源
目录均执行边界校验。显式 POD→GNN→Decoder 链的 POD 节点从 NPZ ArtifactRef 在工作进程中
确定性重建训练切分并生成自包含检查点；GNN 节点从 POD 制品、条件 NPZ 与运行时训练元数据
重建模型、约束和 epoch 恢复状态；Decoder 从 GNN v2 制品和再次校验的源 NPZ ArtifactRef
完成留出评估、模型卡、ONNX 与 FMU 自检。参数完整的图原生 LSTM/PINN 也从 JSON 训练快照
与 Parquet ArtifactRef 在工作进程重建。所有正式生产形状只接受完整模型图、ArtifactRef 和节点参数，
不再提供 YAML 回退或旧双模型打包路径。

Krylov/BT 独立 ROM 单要求 `reducer.lti_system` 绑定含 `A/B/C/D` 的 `.npz`；当前 H2 生产
口径要求连续时间稳定且 `D=0`，Krylov 基线仅承诺单输入，交付包增加
`rom_matrices.npz`。POD+LSTM+RBF 已通过固定复合组件 `FieldSurrogate` 接入生产：
`surrogate.training_data` 绑定含 `conditions/coarse_fields/dense_fields/coarse_coords/dense_coords`
的本地 NPZ，先按时间切分再生成窗口，交付有状态 ONNX step 模型。Transformer 通过独立
`transformer-anomaly-v1` 配方接入生产，数据契约为 `window-anomaly-v1`；传感器归一化仅拟合
训练集，阈值仅拟合正常校准集，带标签测试集只评估。SAC 仍为算法库能力。
异常分数是标准化空间的重构 MSE，不是异常概率；分位数参数不承诺真实误报率。
0.1.3 为异常检测补齐完整 epoch 续训、跨 Run 检查点索引、NPZ 内存映射和分批归一化；
数据方无需改变文件契约，部署方需为预检与训练预留临时磁盘。旧合同的 float32 数值溢出
在预检阶段拒绝，LTI 仍保持 float64。FieldSurrogate 增加 batch 取消和分批验证。
完整接口、数据和前后端分工见 [Transformer 异常检测接入指南](design/Transformer异常检测接入指南.md)。

Transformer 已接通受控自定义组件独立 CPU 首版：可设计宽度、头数、层数、前馈宽度、位置编码长度及 Dropout，
固定身份后支持训练、同定义候选、恢复与 ONNX 评估；参见[自定义组件接入指南](design/Transformer自定义组件接入指南.md)。
上文预置模型的 CUDA 声明不适用于此自定义首版；自定义 GPU/HPO/组合及跨结构迁移未开放。

GNN 受控 SAGE/GAT 内部架构也已接入既有 POD→GNN→Decoder CPU 配方，包含固定组件身份、规模规划、同定义候选与恢复；
见[GNN 自定义组件接入指南](design/GNN自定义组件接入指南.md)。这不是任意拓扑编辑器；自定义首版不包含 PINN/GPU/HPO 或跨结构迁移。

POD/DMD/Krylov/平衡截断/RBF 已接通[派生配置定义与独立CPU拟合](design/非神经网络派生组件接入指南.md)。
支持只读规划、固定定义、独立拟合/重训/阶段重试及既有交付；派生POD另支持固定GNN及同网格LSTM组合，五类独立路径不支持HPO/父权重候选。配置摘要不等于拟合制品摘要。
0.1.4 新增 `grid-supervised-v1` 六数组监督网格合同和 CNN 生产链路：训练集拟合输入/输出归一化，
验证集选最优 epoch，测试集仅评估；交付接收物理值 `(B,C*H*W)`、输出物理值 `(B,K)` 的 ONNX。
读取器限制六个未压缩 NPY 成员合计 256 MiB。0.1.6 将预检/训练切换到分块解压、内存映射和
分块归一化统计；临时磁盘需同时容纳原始 NPY 与必要的 float32 转换副本，不承诺 RSS/显存上限。
CNN 执行契约升为 3.0，隔离旧阶段缓存和断点，升级后旧 CNN 任务可能重训。0.1.5 补齐的完整 epoch
续训，保存当前/最优权重、Adam、归一化与随机状态，并保留断点直到 Run 成功持久化。
同数据/参数/设备才恢复；最终推理快照自身不能故障续训，但可通过候选 API 继承权重启动新训练。
不承诺特征组合、PINN 或稠密场重建；FMU 为可选无状态交付，宿主依赖与验证见四条主线指南。
0.1.7 将 CNN 最终 ONNX 指标改为分批累计，不再汇总完整预测/目标矩阵；每个输出只保留累计量。
指标字段和定义不变，训练契约仍为 0.1.6 的版本。完整训练容量探针见
`scripts/probe_cnn_training_capacity.py`，本机观测不代替目标机或并发验收。
规模/并发提交矩阵使用 `scripts/probe_cnn_capacity_matrix.py`，逐组保留各 Worker 的指标与失败证据；
不会自动修改生产配额，各 Worker 峰值不能相加当作整机同时峰值。
实际 HTTP 调度验证使用 `scripts/verify_cnn_api_scheduling.py --max-workers 1` 或 `2`，
只配置其自有测试实例；生产仍默认单槽位。Run 区间重叠不是 GPU 内核并行或容量验收。
异常排查可加 `--diagnostic-dir` 指定不存在的新目录，保留 Run 文件及报告；默认仍自动清理。
排障可再加 `--sample-resources`：Windows 记录自有隔离组的提交内存峰值/累计 CPU；
Linux 记录已观察到的子进程 RSS 采样/最后观察到的 CPU 时间。两者口径不同，均非整机或显存统计。
整卡显存可另行运行 `python scripts/probe_gpu_memory.py --samples 60 --interval 0.5`，
只读查询 NVIDIA 驱动并输出 JSON，包含其它应用占用，不能归因到本服务或当作严格峰值。
详见 [CNN 接入指南](design/CNN规则网格回归接入指南.md)。
后续优先级、容量实测口径及外部依赖见 [算法服务演进计划](design/算法服务演进计划.md)。
四类训练入口、微调扩展顺序及前后端分工见 [训练模式与模型微调开发计划](design/训练模式与模型微调开发计划.md)。
独立 CNN、无 PINN LSTM 和 Transformer 已接受控候选入口；父快照、新数据、固定评估与恢复边界见
[LSTM 候选接入说明](design/LSTM候选模型接入说明.md)及[Transformer 候选规则](design/Transformer候选模型开发分解.md)。固定 POD/GNN（可附冻结场 PINN）及同网格 POD/LSTM 候选已接通；其它组合须逐项开放，不能由组件能力推断。
黑匣 LSTM 已保存版本化原生快照和实际窗口数据指纹，并用于恢复前的数据一致性检查；
原生文件与训练进度分开，边界见 [LSTM 原生快照说明](design/LSTM原生训练快照说明.md)。
统一 HTTP 容量矩阵、显存生命周期采样与显式阈值比较见 [容量验证操作指南](design/CNN容量验证操作指南.md)；
业务选择与外部输入集中记录在 [未完成开发与待确认清单](design/未完成开发与待确认清单.md)。
集中确认后的开发顺序与首条新组合范围见 [执行方案](design/集中确认后的开发执行方案.md)；
同网格 POD→LSTM→PODDecoder 已接入生产单 API、三个独立节点、数据预检和 ONNX 交付；
[接入说明](design/同网格时序场开发与验证说明.md)给出模拟验证入口、恢复边界及精度限制。
epoch/batch 恢复、joint 等未完成能力不因新配方接通而标记完成。
前端必须以能力目录中的 `status` 和图校验结果为准。

## 5. 用户主流程

```text
登记数据对象
  → 选择模板/配方
  → 绑定命名数据端口
  → 查看模型图与执行阶段
  → 确认验收标准
  → 提交生产单
  → 自动预检
  → 分阶段执行
  → 端到端评估
  → 用户确认发布
  → 资产版本
  → 导出或部署
```

失败必须定位到 `stage_id + node_id + component`。调参重训应从任务详情发起，完整复制上次
生产快照，只修改允许调整的参数，并记录来源运行。

## 6. 前端、后端与算法分工

| 角色 | 主要职责 | 不应承担 |
|---|---|---|
| 前端 | 五个主流程页面、配方图编辑器、阶段详情、资产与部署界面 | 直接读取算法目录、直接调用算法 Python |
| 平台后端 | 业务 API、数据库、对象存储、鉴权、任务编排、发布与部署、算法接口适配 | 重写训练算法、硬编码组件目录 |
| DSNNML 算法服务 | API、图校验、执行计划、训练/拟合、状态、评估、模型卡、交付和推理 | 用户/角色管理、业务资产库、平台页面、运行时联合仿真 |
| 外部试验平台 | 多模型连接、仿真时序和联合调度 | 修改模型内部训练配方 |

详细工作包和验收条件见：

- [V4 实施 WBS](design/DSNNML_V4实施WBS.md)
- [前后端任务分解表](design/神经网络_WBS分解.xlsx)
- [外部后端对接实施指南](design/外部后端对接实施指南.md)
- [外部前端对接实施指南](design/外部前端对接实施指南.md)
- [V4 统一模型生产设计](design/DSNNML_V4统一模型生产设计.md)
- [V4 错误码与验收标准规范](design/DSNNML_V4错误码与验收标准规范.md)
- [数据集与数据库对接规范](design/数据集与数据库对接规范.md)

## 7. 接口入口

### HTTP 训练控制面

新开发优先使用：

- `GET /capabilities/components`：获取真实组件能力；
- `GET /capabilities/dataset-contracts`：获取十类数据集格式、成员、形状和端口规则；
- `GET /capabilities/devices`：获取当前服务实例实际可用的 CPU/CUDA 设备、显存和支持的生产形状；
- `GET /capabilities/acceptance-metrics`：获取验收指标、比较方向、单位策略和支持的作用域；
- `POST /sensitivity/plan`、`/sensitivity/sources/{job_id}/evaluate`：有界敏感性规划与成功Run交付模型的同步分析；另有异步tasks、取消及报告下载，见[敏感性接入规划](design/敏感性分析服务接入规划.md)。当前无状态向量模型合同，不自动支持所有组件形状；
- `POST /benchmark/evaluate`：声明预测/真值的指标阈值评估；`POST /benchmark/reports`保存，`GET /benchmark/reports/{report_id}`下载。未认证模型执行或数据来源；见[Benchmark评估接入说明](design/Benchmark评估接入说明.md)；
- `POST /benchmark/sources/{job_id}/tasks`：固定Parquet/成功Run来源的异步评估；`GET /benchmark/sources/tasks/{task_id}`查询，`POST /benchmark/sources/tasks/{task_id}/cancel`取消。独立分析任务，不创建训练Run，成功后按回执下载来源报告；
- `POST /transitions/evaluate`：两个成功Run的无状态模型平滑输出评估；`POST /transitions/reports`保存，`GET /transitions/reports/{report_id}`下载。不切换在线会话；见[双模型平滑评估接入说明](design/双模型平滑评估接入说明.md)；
- `POST /coverage/evaluate`：内联小样本工况覆盖分析；`POST /coverage/sources/evaluate`：固定摘要的条件场NPZ或SAC初始状态成员选择行列后分析；`POST /coverage/sources/reports`保存报告，`GET /coverage/reports/{report_id}`校验下载。均不训练、不创建任务；见[样本覆盖性接入说明](design/样本覆盖性分析接入说明.md)；
- `POST /coverage/sac-runs/{job_id}/evaluate`、`/reports`：核对成功CPU SAC Run的订单、完成阶段与数值快照后分析初始状态池；报告可保存下载，但不等于实际训练访问轨迹覆盖；
- `POST /coverage/parquet/evaluate`、`/reports`：固定时序Parquet按物理列名/行区间分析及保存；不排序、不映射、不造窗，不代表真实训练切分已绑定；
- `POST /coverage/lstm-runs/{job_id}/evaluate`、`/reports`：核对成功CPU LSTM的权威订单、完成阶段及快照窗口指纹后分析窗口行覆盖；不等于优化步访问轨迹；
- `POST /coupling/conservation`、`/coupling/redistribute`、`/coupling/time-align`：同步 CPU 耦合基础运算，不创建 Job、不需要轮询；
- `POST /model-graphs/validate`：结构校验与生产就绪检查；
- `POST /datasets/validate`：对已物化本地单文件执行只读预检，返回带校验器版本、时间和实际 SHA-256 的可审计报告；
- `POST /production-orders/validate`：使用正式生产单同构正文聚合模型图、数据文件、训练适配参数、设备、交付、验收和运行时准入；固定无副作用，须同时判断 `valid` 与 `submission_ready`；
- `POST /production-orders`：提交统一生产单；
- `GET /production-orders`：列出生产单及其关联运行；
- `GET /production-orders/{order_id}`：查询不可变订单快照；
- `POST /jobs/{job_id}/cancel`：取消排队运行，或请求运行中任务在安全点停止；
- `POST /jobs/{job_id}/retry`：按原执行快照重试失败运行，并保留来源血缘；
- `GET /jobs/{job_id}`、`/events`、`/logs`、`/card`：跟踪运行和读取模型卡；
- `GET /jobs/{job_id}/model`：下载黑匣、场代理、RBF、离线异常检测或 CNN 回归 ONNX；
- `GET /jobs/{job_id}/bundle`：下载 POD/DMD 降维包或 Krylov/BT ROM 包。

全部核心 HTTP 请求/响应模型已为公开字段提供 OpenAPI `description`，覆盖字段用途、状态取值、
可空条件、审计语义和禁止展示的内部兼容信息。后端联调应直接查看服务运行时的
`GET /openapi.json` 或 Swagger，而不是维护另一份手写字段表；字段类型与必填性仍以 Schema 为准。

新生产单应使用 v2 `acceptance_criteria` 数组，显式提交 `criterion_id/metric/operator/threshold/`
`scope/unit/required`。至少一个 `required=true` 的 `end_to_end` 指标作为发布门禁；可选指标失败只
形成告警。物理量指标必须使用 `output.<variable>` 作用域，单位与输入 ArtifactRef 的
`metadata.variable_units` 一致。仅接受 v2 规则数组；旧指标到阈值对象已删除。省略或 `[]` 表示未申请验收且不可发布。
异常检测使用 `roc_auc/f1/precision/recall`（`gte`）和 `false_positive_rate`（`lte`），均为
`scope=end_to_end, unit=1`。这些是独立测试窗口指标，不用回归 R² 代替。

耦合 API 返回 `direct/corrected/scaled/recompute` 动作。HTTP 200 不等于物理结果可用：
`recompute` 必须阻止自动推进下游，重算/回滚由外部试验平台决定。接口使用明确的面积、流量和比焓
单位，检查最终实际残差。接入步骤与团队分工见 [耦合运算 API 对接指南](design/耦合运算API对接指南.md)，
四个可执行样例见 [耦合 API 样例](sample_data/coupling_api/README.md)。

组件能力目录当前为 `schema_version=2.0`，已删除旧 `parameters` 类型映射。参数定义只读取
`parameter_schema`；保留 `default_parameters` 和按用法区分的 `node_contracts`。组件是可复用类型，
配方中的节点是该类型的一次实例；同一组件可能在不同配方中采用不同端口。例如
`PODReducer` 的独立降维契约是 `snapshots → bundle`，在 `field-surrogate-staged-v1` 中则是
`snapshots → coefficients`。调用方必须按配方的 `graph_id`/选定的 `contract_id` 取端口，不能把
`export_formats` 当作 `output_ports`，也不能把对象和数组二次序列化为 JSON 字符串。

图校验响应中的 `delivery_capability` 明确区分：

- `downloadable_formats`：当前 Runner 确实会生成并允许下载的格式；
- `deployable_formats`：可被对应推理运行时加载的格式；因果性和实时适用范围另看 `delivery_type/notes`；
- `readiness_checks`：兼容性/时延自检，不代表生成了对应文件；
- `planned_formats`：规划能力，前端必须禁用下载和发布操作。

生产单可选填 `requested_delivery_format=onnx|bundle|fmu`。算法端会在提交前拒绝当前图不支持
的格式，以及 `requested_delivery_format=onnx` 与 `export_onnx=false` 之类的冲突。运行结束后
`summary.model_contract.delivery_capability` 记录 `available_formats` 和
`primary_artifact_ready`；发布后端必须同时检查成功状态和实际产物，不能只看组件目录。当前
CNN、JointTemporalField、SAC 在可选依赖可用时支持真实 FMU 打包；其它 ONNX 路径的
FMI 生命周期模拟/时延自检不产生 `.fmu`，两者不可混淆。
`offline_anomaly_detector` 可加载 ONNX 执行整窗批量检测，不能因此进入实时/FMU流程；未新增
HTTP 预测端点，外部后端可复用现有推理 SDK/gRPC，按时间优先、传感器次序展平输入。
`grid_regression_model` 使用同一无状态推理入口，按 NCHW 的 C-order 展平网格（W 最快）；
归一化已内嵌，不得由后端重复执行，也不能误用 NHWC 的展平顺序。

普通新训练通过 `POST /production-orders` 提交完整配方；重训、候选和受控TPE使用已声明的专用入口，详见[API总规范](design/API接入总规范.md)。`config_path`、`shared_defaults_path`、
`overrides` 已删除，携带这些字段（即使为空）会返回 422；`POST /jobs` 不再提供提交操作。
训练参数放在节点 `parameters`，交付优化与检查使用 `delivery_options`。

生产单提交支持 `idempotency_key`：相同键和相同请求返回原订单与任务，不重复执行；同一键
携带不同请求返回 HTTP 409。显式 `order_id` 不可覆盖已有记录；`job_id` 由服务生成。

任务重试永不覆盖原运行，只接受 `failed` 状态并创建新的 `job_id`。新运行保存
`source_job_id/root_job_id/attempt/retry_reason`；同一来源和同一重试幂等键在服务重启后仍返回
同一个 Run。成功运行的参数调整属于“调参重训”，不复用该故障重试接口。

`pending` Run 在 `Future.cancel()` 成功后直接进入 `canceled`；`running` Run 先进入
`canceling`，再由 Runner 在阶段、epoch 或 batch 安全点确认停止后进入 `canceled`。
`run_canceled` 事件和 `cancel_safe_point` 提供停止证据。POD/SVD、ONNX 导出等不可拆分的
单次调用只能在调用返回后响应取消；终态任务返回 `JOB_NOT_CANCELABLE`。取消收尾会把
`card.json`、ONNX 和组合轨最终交付物移入 `_incomplete/final-artifacts/`，保留 checkpoints、
事件和阶段清单；隔离清单写入失败时任务仍进入终态，并在 `artifact_quarantine` 中以
`complete=false/manifest_error` 留痕；`/card`、`/model` 与 `/bundle` 只允许 succeeded Run。
生产部署可用 `--execution-mode process` 隔离 Runner；取消超过
`--cancel-grace-seconds` 后终止 Runner 进程树，`--run-timeout-seconds` 控制整体硬超时。
Windows 使用 Job Object，POSIX 使用独立进程组；任务详情的 `process_termination` 记录实际
终止后端、请求范围、是否完成整树回收和回退错误。线程模式保持默认兼容行为，不承诺强杀。
LSTM、GNN 与 FieldSurrogate 在每个完整 epoch 后原子保存运行中断点；失败 Run 重试时仅在来源目录、组件/
节点身份、执行指纹、大小和 SHA-256 全部通过后恢复模型、优化器、调度器、历史与早停状态。
FieldSurrogate 还恢复 DataLoader 与 Torch 随机状态，以保证续训轨迹等价；恢复粒度为 epoch，
显式失败重试不允许变更原数据、配方或超参；来源身份或训练状态不满足恢复条件时拒绝，不得静默从头训练。需要改变方案或从头训练时，由调用方明确选择新订单（fresh）或retrain。

完整说明：[训练控制面对接文档](dsnnml/service/README.md)。

### gRPC 推理

- 有状态模型：`CreateSession → Step × N → CloseSession`；
- 无状态模型：`Predict`；
- 运维探针：`ListModels`；
- 会话延迟：`GetStats`。

完整说明：[gRPC 推理对接文档](dsnnml/inference/README.md)。

### 文件契约

| 文件 | 用途 |
|---|---|
| 配方 YAML/JSON | `ModelGraph` 与参数快照 |
| Parquet/快照/LTI | 输入对象 |
| `events.jsonl` | 运行与阶段事件 |
| `card.json` | 模型信息、端到端指标、阶段结果和交付能力 |
| `stages/*.json` | 节点状态、输入、指标、产物完整性和缓存诊断 |
| ONNX/bundle/FMU | 按图能力和实际运行产物下载；FMU 仅支持部分无状态模型，需宿主运行依赖 |
| `.sig` | 模型签名 |

公开文件的最小字段、事件分支和兼容规则见
[文件契约目录](contracts/README.md)。算法层负责稳定地产生符合 Schema 的文件；平台后端负责
持久化、迁移和向业务 API 适配；前端只通过平台后端读取，不直接依赖任务目录。

## 8. 本地启动与生产入口

生产运行时基线是 **Ubuntu 容器内、以镜像 digest 固定的 CPython 3.8**；当前已验证容器为 3.8.20，部署方式见
[Ubuntu 物理机 + Docker 手册](deployment/docker/README.md)。Windows 10 + Docker Desktop 的
独立功能测试部署见 [Windows 10 部署测试说明](deployment/windows/README.md)；该环境复用 Linux
CPU 容器，只用于联调和回归，不替代 Ubuntu 生产验收。当前 Windows 基线机的
`C:\Users\anjun\Desktop\python_3.8\python.exe` 和由它创建的 `.venv38` 只用于本地开发、回归和
兼容性验证，不是生产部署路径。Python 3.8 环境必须使用已验证的 `requirements-py38.txt`，不能
直接解析无上限的开发依赖。Windows 本地启动方式如下：

```powershell
& "C:\Users\anjun\Desktop\python_3.8\python.exe" -m venv .venv38
.\.venv38\Scripts\activate
python -m pip install -U "pip==25.0.1"
python -m pip install -r requirements-py38.txt
python -m pip install -e . --no-deps

python scripts/serve.py
```

Windows 解释器目录属于本地环境配置，不写入业务代码。`requirements-py38.txt` 是 Windows
开发与全量测试基线；`deployment/docker/requirements-service-py38.lock` 是 Linux API/CPU Worker
最小生产运行时，两者用途不同，不能相互覆盖。若解释器目录被移动或重命名，需要用新路径
重新创建 `.venv38`，不能仅复制或修改已有虚拟环境。生产镜像必须使用组织内部审查并以 digest
固定的 Python 3.8 基础镜像，不复用 Windows 虚拟环境。

需要在本地 NVIDIA GPU 上训练时，先确保驱动满足 CUDA 12.1 PyTorch wheel 的要求，再用审核过的
CUDA wheel 源替换当前虚拟环境中的 CPU 版 Torch：

```powershell
.\.venv38\Scripts\python.exe -m pip install --force-reinstall --no-deps `
  --index-url https://download.pytorch.org/whl/cu121 `
  -r requirements-cuda-py38.txt
.\.venv38\Scripts\python.exe scripts/check_cuda_runtime.py
.\.venv38\Scripts\python.exe scripts/verify_minimal_lstm_dataset.py --device cuda
```

`pyproject.toml` 不提供名为 `gpu` 的 extra：CUDA Torch 的选择依赖专用 wheel 源，不能由普通
PEP 621 依赖可靠表达。`onnxruntime-gpu` 只影响 ONNX 推理，不会让 PyTorch 训练自动使用 GPU。

`pyproject.toml` 声明支持 Python 3.8，并只对 3.8 使用 NumPy、SciPy、Torch、ONNX 等依赖的
兼容上限；`onnxsim`、MLflow 和签名能力已从核心安装拆到 `export`/`tracking` 可选依赖。
Python 3.9+ 可以用于开发，但合入前必须通过 3.8 生产环境回归。

示例配方：

- [LSTM 黑匣](configs/recipes/blackbox_lstm.yaml)
- [POD→GNN→POD Decoder 场代理](configs/recipes/field_surrogate_staged.yaml)
- [POD+LSTM+RBF 时序场代理](configs/recipes/field_surrogate_pod_lstm_rbf.yaml)
- [POD 独立降维](configs/recipes/reduction_pod.yaml)
- [DMD 独立动态模态分析](configs/recipes/reduction_dmd.yaml)
- [Krylov 状态空间降阶](configs/recipes/reduction_krylov.yaml)
- [平衡截断状态空间降阶](configs/recipes/reduction_balanced_truncation.yaml)

运行测试：

```bash
python -m pytest -q
python -m ruff check dsnnml tests
```

当前生产单 v2 验收标准会在运行成功后逐项判定，并把 `acceptance_status`、`publishable`、
实际值和 `ACCEPTANCE_FAILED` 写入任务状态与模型卡；运行成功不等于验收通过。空标准保持
`not_requested`，未知指标在提交阶段拒绝。

当前 Python 3.8 回归结果以 [交付基线](design/项目当前状态与交付基线.md) 为准；Windows `spawn`
测试窗口已覆盖 Torch 导入成本。Linux CPU 生产依赖已完成
47-wheel 哈希清单、断网安装及 `Dockerfile.offline` BuildKit 命名上下文构建验证。真实数据精度、目标硬件时延和工程适用边界仍需在客户
数据与部署环境到位后重新验收，不能用合成数据测试替代。

### 原生依赖导入门禁（REL-02）

在拟交付的环境中，用目标 Python 解释器运行 `python -m scripts.verify_native_imports`。
脚本逐个启动隔离子进程检查 ONNX、NumPy、pandas、PyArrow 的固定导入顺序，输出 JSON，全部通过退出 0，否则退出 1；每项默认超时 20 秒，可用 `--timeout-seconds 10` 调整（1～60）。不训练、不安装依赖、不替换 DLL，也不修改服务启动。

当前本机 Windows Python 3.8 存在已复现的旧版 `MSVCP140.dll` 优先加载问题：pandas/PyArrow 先导入时 ONNX 可能初始化失败。先导入 ONNX 只是已有临时规避，不等于修复。门禁失败应保留环境并调查，不要直接删除或覆盖第三方/系统 DLL；通过也只证明这几种导入顺序，不代表训练、导出或生产部署验收完成。

针对已审查的两份 DLL，可在停止使用的**新验收虚拟环境**显式执行可恢复准备；默认仅预览，不修改原环境或系统。适用摘要、风险、恢复命令和后续验收见[Windows Python3.8原生运行库准备指南](design/WindowsPython38原生运行库准备指南.md)。这不是 Linux 生产部署步骤，也不会在算法导入时自动运行。

## 9. 文档导航

| 读者 | 首选文档 |
|---|---|
| 项目状态、发布评审 | [当前状态与交付基线](design/项目当前状态与交付基线.md) |
| 产品、项目经理 | [V4 统一模型生产设计](design/DSNNML_V4统一模型生产设计.md) |
| 后端、前端负责人 | [V4 实施 WBS](design/DSNNML_V4实施WBS.md) 与 [任务分解表](design/神经网络_WBS分解.xlsx) |
| 前端、用户代表 | [产品原型](design/产品原型_DSNNML平台.html) |
| 培训、售前、用户 | [用户手册](design/用户手册_DSNNML平台.html) |
| 架构评审 | [产品设计导图](design/思维导图_DSNNML产品设计.html) 与 [远程传输/认证 ADR](design/ADR-R3_远程节点传输与服务认证.md) |
| 算法与维护 | [组件与生产能力台账](组件开发台账.md) |
| 后端集成 | [训练控制面 README](dsnnml/service/README.md) |
| 后端、测试集成 | [公开文件契约](contracts/README.md) |
| Runtime/部署 | [推理服务 README](dsnnml/inference/README.md) |

## 10. 后续工作

### 算法服务自身演进

执行顺序：当前版本验收与 Git 基线并行推进；LSTM/Transformer/GNN 自定义架构受控 CPU 首版已接通 → 非神经网络派生组件 → 更多受控组合复用。
详细范围和未完成门禁统一见[待办清单](design/未完成开发与待确认清单.md)，不在 README 维护另一套排期。
GPU/真实数据/目标环境并行验收；清理执行暂缓，默认保留制品。

### 对外指导

1. 指导后端保存业务对象和算法 `order_id/job_id` 映射，通过 API/SSE 集成，不直接访问内部 SQLite
   或任务目录；
2. 指导前端通过平台后端展示生产向导、任务状态、阶段、评估和产物，不直接调用算法 Python；
3. 评审外部团队的接口映射、状态机、错误处理和验收结果，但不进入其代码仓库实施。

生产部署采用 Ubuntu 物理机 + Docker：DSNNML、外部后端和前端分别维护独立 Compose 项目，只共享
受控集成网络。当前模板和宿主机 Worker 隔离流程见
[`deployment/docker/README.md`](deployment/docker/README.md)，首次目标机部署按
[Ubuntu 生产测试清单](deployment/docker/UBUNTU_PRODUCTION_TEST_CHECKLIST.md) 执行。共享网络中的稳定服务别名为
`dsnnml-api`，外部后端不得依赖可能与其它 Compose 项目冲突的通用别名 `api`。


## 历史阶段快讯（非当前待办）

<details>
<summary>2026-11-03整理：原11月1日候选说明（保留原文，不作为当前资格）</summary>

多目标TPE队列祖先绑定缺口已修复：首次启动/取消及中断重放必须匹配准备时的全祖先、订单和原pending Run，不允许静默采用新的祖先快照。2026-10-24批次的141项合同及七类实际CPU/HTTP证据保留在[当批验收记录](design/OPT-01j_队列祖先绑定与HTTP验收_20261024.md)，不覆盖其后的当前状态。多目标根提交 `POST /cnn/tpe/multi/orders` 与失败恢复 `POST /cnn/tpe/multi/jobs/{job_id}/retry` 已受控接通，维护者分别启用、默认关闭；固定CNN→保存自定义LSTM复用也已完成本期验收。156已独立构建新候选，纳入153的LSTM目录中文校准；相对136算法包仅app.py变化。157资料修正版已校准待办正文与维护能力矩阵，并独立完成两平台资料/打包检查；旧136及124算法包原样保留，不重绑资格。新算法包包含限定语义接口、权威记录修复及来源/图预检Windows监督修复；选定包内验收逐批记录，旧113/103/93/74矩阵只作历史范围参考，真实候选依赖已获取并核验来源，但不等于独立批准、干净安装或目标宿主验收。完整运行范围、同候选证据矩阵和下一步以[演进计划首节](design/算法服务演进计划.md)及[交付身份](design/BASE-03b_安装交付一致性.md)为准；[早期安全矩阵](design/最终安全回归矩阵.json)仅作历史范围参考，不混入当前通过数。仅交付恢复不重新训练，祖先证据、累计预算和部分产物保留，不据专项通过宣称生产发布。

</details>

<details>
<summary>2026-11-02整理：原页首阶段记录（不作为当前队列）</summary>

2026-11-02用户确认三阶段计划：先完成现有版本收尾，再补Linux监督与制品维护，最后按具体合同扩展组合/训练继承/搜索/ONNX/在线能力。当前持续目标仅执行第一阶段，不夹带新功能。233批既有回执已核对：Windows/Linux各160通过、0跳过，各9组exit0无超时；未重新运行训练，尚待总矩阵合并，不先报累计数。当前662算法文件与229冻结wheel逐字节一致；不是全版本、安装或生产批准。下一项汇总证据并固定风险分层验收清单。FMU暂缓，不安装部署，不升级、不自动删除或commit/push。[候选身份](design/BASE-03b_安装交付一致性.md)、[证据及接续计划](design/算法服务演进计划.md)。以下为历史记录。

历史109补验：新增异常数组分配头的公开HTTP检查，当时来源预检管道超时仍未修复。该缺口随后已在122批修复，123—124批完成两个既有接口的Windows管道期限、后代回收和未知停止拒绝验收；不再等待范围确认，也不据此宣称Linux所属树已验。[分批证据与当前计划](design/算法服务演进计划.md)。以下108结果仅为历史证据。

当前批次108：已补强独立只读语义检查的Windows进程树收容，真实成功/45秒超时后代退出及未知停止拒绝已验。当前专项Windows88通过，Linux67通过/21项Windows专属跳过；不外推跨平台监督或完整版本。接口、中文字段和限定语义范围不变，不重算特征、不训练或修改Run；[计划与证据](design/算法服务演进计划.md)、[调用示例与限制](design/CNN-LSTM制品保留与安全清理规范.md)。103候选不含新接口及本次补强；未安装部署，FMU暂缓。

</details>

<details>
<summary>展开历史批次（保留原记录，不作为当前执行队列）</summary>

以下为原首页阶段快讯，按原文保留；其中“当前／最新／下一步”只指当时状态。现在的执行顺序以本文首页和演进计划首节为准。

当前批次102：特征文件在存在检查/实际打开时消失的HTTP用例，两平台各4项通过；真实93旧实现恢复点的正向恢复和当前实现身份拒绝也已两端通过，原文件不改、不静默重训。101修复仍只在工作区，93候选不含此修复；下一步构建新候选并独立验包，不继承旧矩阵。新增只读语义API仍待确认。[证据与计划](design/算法服务演进计划.md)。不安装部署，FMU暂缓。

当前批次101：修复固定CNN→LSTM已绑定特征在检查后消失时可能被重新提取的问题；现在缺失即失败，不重建、不继续LSTM训练。工作区Windows/Linux各74项CPU/HTTP专项通过。93冻结候选不含此修复、原矩阵保留；下一步先核对旧身份拒绝及更多消失窗口，再构建新候选验包。独立只读语义新接口仍待确认，未开放。[修复证据与计划](design/算法服务演进计划.md)。不安装部署，FMU暂缓。

当前批次100：固定93候选现有文件预检/保留/引用盘点/清理阻断两平台各85通过，无训练。独立只读语义检查已形成提案，新增接口和验收范围待确认，尚未实现；旧接口及cleanup_allowed=false不变。累计Windows451（含3项独立补充）、Linux448通过。[当前计划与证据](design/算法服务演进计划.md)。不是完整版本批准；FMU暂缓，不安装部署。

当前批次74：包含证明读取优化及Windows系统身份v2的独立候选已完成选定包内CPU/HTTP/gRPC、三代/四代恢复与归档合同验收，去重Windows269/Linux279项通过，平台跳过单列。版本仍0.1.16，按[包摘要](design/BASE-03b_安装交付一致性.md)区分；当前矩阵不是完整版本覆盖，下一步补CNN/TPE及共享预检影响面，见[计划](design/算法服务演进计划.md)。旧Run不重绑，FMU继续暂缓，不安装部署。下方为历史批次。

当前批次73：Windows搜索身份已改为稳定原生字段，消除控制台/编码差异；内部合同v2仍严格拒绝旧身份，不迁移历史任务。Windows46/Linux43项选择通过，另有平台专属跳过；同一新来源在普通/隐藏进程均通过完整证明且文件不变。下一步生成独立新候选并验包，未安装部署，FMU暂缓。[证据与边界](design/算法服务演进计划.md)。以下为历史批次。

当前批次72：准备失败来源的只读证明已增加期望身份绑定复用，保持完整祖先、预算和最终重验。真实CPU及三代准备失败HTTP验收通过，两端各141项既有安全检查通过；旧68包尚未包含优化。新发现的Windows系统身份探测差异将先于候选冻结处理，不改旧Run身份。[当前证据与计划](design/算法服务演进计划.md)。下方为历史批次。

最新补验（2026-10-30）：Linux gRPC启动约束已确认，当前实现22项入口策略及8项恢复验收全部通过。SDK导入不改宿主环境，冲突配置明确拒绝；[启动与恢复边界](dsnnml/inference/README.md)。保留71批第四代恢复通过和准备读取诊断，下一步为安全性能优化及独立候选验收，不表示全项目发布完成。[当前计划](design/算法服务演进计划.md)。以下为历史批次。

当前批次70：成功结果完整读取已复用现有全祖先入口/出口守卫，减少同次核验的重复读取，不删数值验证或最终重验。工作区Windows145项、Linux141项安全回归通过；Windows含四条真实三代CPU/HTTP链及新增篡改拒绝。一次同夹具观察读取7324→3642，非SLA。旧身份严格拒绝；冻结68包尚不含本优化，下一步更深代观察和新候选验收。FMU暂缓，不安装部署。[当前证据与计划](design/算法服务演进计划.md)。以下为历史批次。

当前批次69：固定68候选的多目标根接入、公开三代恢复、拒绝与队列失败共20项通过，含中断/校验/准备失败续接及导入失败仅交付；祖先与累计预算保持，仅交付不重训。成功第三代另通过重启后HTTP读取/下载/原键重放。三代流程外层240秒观察与算法120秒累计预算分开，旧超时仍保留。下一步为完整成功读取的证明性能优化，尚未改生产实现。新结果不等于全版本放行，FMU仍暂缓，不安装部署。[当前证据与下一步](design/算法服务演进计划.md)。下方为历史批次。

当前批次68：补齐Transformer数据解压临时目录、ONNX导出及报告的长路径适配，工作区Windows124/Linux123项CPU/HTTP回归通过。包含67/68修复的新候选已完成独立解包检查：Windows130通过/16项Linux专属跳过，Linux145通过。模型、数据合同、祖先和预算规则不变；旧47包不含修复，本批不是完整版本或安装放行。FMU暂缓，不部署。[当前证据与计划](design/算法服务演进计划.md)、[接入边界](design/API接入总规范.md)。以下为历史记录。

当前批次48：固定47候选上的已训练预置／自定义LSTM恢复已在Windows/Linux完成，未重训；父进程及两个重启CLI的算法模块与wheel一致。专项不等于全版本发布，剩余资格按固定候选矩阵推进；FMU暂缓，不安装部署。[候选与使用边界](design/BASE-03b_安装交付一致性.md)、[实际证据与计划](design/算法服务演进计划.md)。以下均为历史批次，旧“下一步”不替代当前计划。

当前批次47：新源码/wheel候选已构建并完成选定解包CPU/HTTP/gRPC验收，Linux54通过，Windows38通过/16项Linux专属跳过；归档合同两端各36通过。算法加载来源与前后身份已核对，不是安装或全版本发布。新包摘要、源码支撑文件要求和回执见[交付说明](design/BASE-03b_安装交付一致性.md)；继续已训练制品的候选恢复验证和剩余矩阵收敛。FMU暂缓，不安装部署。[证据与计划](design/算法服务演进计划.md)。以下为历史批次。

当前批次46：已复用预置/自定义LSTM历史制品，在Windows/Linux重新验证停服恢复、原响应重放、冲突拒绝、继续推进和关闭后不可复活；没有重训，来源与执行身份前后一致。旧wheel只差TPE的9条说明，但仍不能标成当前包；下一步构建并验证全新本地交付候选，不安装、不部署，FMU继续暂缓。[本批证据与计划](design/算法服务演进计划.md)。以下为历史记录。

当前批次45（2026-10-30）：两个演示CLI已对齐Linux初始化前gRPC策略，SDK导入/嵌入调用不修改宿主配置。入口与演示Linux27通过，Windows11通过/16项Linux专属跳过；固定恢复入口两端各8项重验通过，更广无训练gRPC检查各14通过。未训练、安装部署或更新旧交付包；已训练LSTM链与候选身份继续核对，不宣称全部REL-01关闭。[命令与边界](design/双模型平滑评估接入说明.md)、[当前计划和证据](design/算法服务演进计划.md)。以下为历史批次。

2026-10-30批次44：按用户确认接入Linux独立gRPC启动策略，避免fork停启与异步关闭交叠；SDK导入不改宿主，冲突/晚初始化明确拒绝。新固定入口`python -m scripts.run_grpc_acceptance --output-dir NEW_DIRECTORY`两端各8项通过，Linux策略9项通过；另修复测试就绪地址误识别。不改训练/API、不升级安装部署，FMU暂缓。继续演示CLI与更广影响面，不关闭全部历史REL-01。[调用边界](design/双模型平滑评估接入说明.md)、[当前计划](design/算法服务演进计划.md)。以下为历史记录。

2026-10-30批次41：已按确认补齐双轨推理“事务写入后未提交时退出”的真实gRPC恢复验收，Windows/Linux均通过该窗口，来源和模型登记保持不变。Windows关联回归6项通过，Linux独立5项通过；Linux另一既有提交后退出用例两次原生中止，REL-01仍未定位，不能称整批全过。未改生产算法、未训练/安装/部署，FMU暂缓。[结果与下一步诊断](design/算法服务演进计划.md)。

2026-10-30批次39：已校准三个TPE能力接口的中文说明，明确“代码支持/维护者开关”不等于“当前环境可执行”，Linux TPE仍未开放。两平台只读HTTP与拒绝合同各16项通过；文档合同10项通过。没有改变训练、停止凭据或恢复准入规则，未启动训练。旧37归档/wheel不包含本批说明增量；[本批范围和下一步](design/算法服务演进计划.md)。新只读Linux检查命令仍待确认，FMU暂缓，不安装、不部署。以下保留前批记录。

2026-10-30批次38：已核对Linux TPE监督条件，并通过9项既有拒绝/预算专项；未开放Linux执行或恢复。当前WSL虽有cgroup2子挂载，但尚未提供并验证服务专用委派目录，不能移除Windows门禁。[条件、真实检查与下一步](design/算法服务演进计划.md)。新增维护者只读检查命令及其JSON验收边界待确认，尚无该命令可调用。37资料候选保留原身份；不安装部署，含FMU包继续暂缓。下文为前批记录。

ONNX-02c-4已完成选定包内验收：新候选源码2247文件/wheel660项目文件，归档合同两端各23项通过；独立wheel解包CPU/HTTP两端各22组23项通过，零失败/跳过，每组未超120秒，模块来源和前后身份一致。另共享训练模式/参数声明各35项通过（只读，不计训练覆盖）。原失败记录保留，未改生产代码；未知/缺停止凭据仍拒绝，祖先与部分产物保持，恢复不重训。[证据/候选摘要与下一步](design/算法服务演进计划.md)、[目标环境接入边界](design/ONNX批准架构训练适配规划.md#交付候选与目标环境02c-4)。下一步按当前测试、旧矩阵和新分批证据逐项核对完整版本差距；本批不是全库、安装或生产批准。版本仍0.1.16但新摘要独立，FMU暂缓，不安装、不部署。以下为历史批次记录。

ONNX-02b-10交付一致性已验：新源码候选2234文件、wheel660项目文件；Windows/Linux各23项归档身份检查及7组独立wheel解包CPU/HTTP专项通过，无跳过、单组未超120秒，模块来源和上下文前后身份一致。本批不改变训练算法，不等于安装/全版本发布。持续目标已恢复，下一步继续更深有界失败组合；含FMU暂缓、无安装部署不变。[候选身份与实际结果](design/算法服务演进计划.md)。

2026-10-29 ONNX-02b-9：已按确认方案修复独立批准CNN/import_onnx的退出联动和服务端可信停止资格。双平台单次/连续服务退出、四代交付恢复与严格拒绝专项已通过；预检、提交及执行前复查共用全祖先停止检查，未知/存活/缺失/损坏拒绝，不补造旧凭据，不静默重训。部分产物和来源保留；原02b-8失败记录作为历史复现保留。[逐批结果、未验边界与下一步](design/算法服务演进计划.md)。含FMU离线包继续暂缓，不安装、不部署，尚非全版本发布。

2026-10-29恢复验收续接：批准CNN导入的三种空间维度已分批通过Windows/Linux五种真实节点退出窗口及两项来源篡改拒绝。算法已完成但回执未发出的窗口也可保留检查点恢复；未修改训练规则。接口使用、严格拒绝与未验边界见[ONNX接入说明](design/ONNX批准架构训练适配规划.md)，实际分批证据见[计划](design/算法服务演进计划.md)。不等于服务主进程/宿主断电或全版本验收；含FMU离线包继续暂缓，不安装、不部署。

2026-10-29依赖来源补齐：65个固定文件已取得并匹配官方摘要，64个通过单包完整性；基础47包、gRPC49包、Optuna57包及gRPC+Optuna59包四种完整候选已复核。用户已确认暂缓所有含FMU离线包放行，保留FMPy0.3.20及严格校验，不再等待该项确认。未安装、部署或升级锁；不影响既有算法能力说明。候选路径、清单摘要与批准边界见[交付表](deployment/docker/README.md#进入真实依赖验收前需要维护者运维提供什么)和[计划](design/算法服务演进计划.md)。以下为此前批次，原“未下载”不代表本轮。

2026-10-29交付增量：gRPC/FMU/Optuna已接准备、两层校验、CLI及离线shell/Docker选择链。基础47包v1.0不变，扩展v1.1绑定功能和候选锁；未知选择/篡改/依赖冲突失败关闭。新候选源码包2229文件、wheel659文件已核对，从wheel解包代码执行的专项Linux129通过、Windows86通过/43平台跳过，未混入工作区源码。此为工具/命令流程和包内容验收，不是真实依赖安装、建镜像或生产发布；未下载、升级环境或部署。受审依赖与目标机验收仍待。[用法与边界](deployment/docker/README.md)、[候选摘要及实际验收](design/算法服务演进计划.md)。下方为此前阶段记录。

当前共享运行链跨组件回归已收齐：POD03c7通用/数值选择Windows105通过、Linux101通过/4专属跳过；03c8的CNN/Transformer/SAC及通用重试两端各54通过；03c9特殊恢复/多目标祖先绑定Windows82通过、Linux79通过/3专属跳过。各阶段及启动器exit0，源码/夹具前后身份一致；不把Linux跳过项记为数值已验。REL-01原Linux用例本轮1通过但未复现，根因仍未定位。下一主线补gRPC/FMU/Optuna等可选功能的交付依赖合同，基础47包不能代表全部功能部署齐备；POD03c6安装回执、原失败和旧包保留，不等同全项目发布。[部署范围](deployment/docker/README.md)、[证据与下一步](design/算法服务演进计划.md)。以下为历史已验批次。

当前POD03c5已验：新增已进入节点的合作/强制取消，以及连续两次节点硬退出后的第三代成功恢复。Windows250通过、Linux246通过/4项Windows专属跳过，均exit0、前后身份一致；算法运行代码相对03c4未变。取消仍不可retry，祖先失败Run和部分产物保留。[实际证据与限制](design/算法服务演进计划.md)、[调用说明](design/API接入总规范.md#pod失败重试停止准入pod03c3)。下一步安装夹具隔离、新包及双平台安装；旧包不覆盖新恢复能力，尚非全项目完成。下方为历史批次。

当前POD03c4已验：未进入算法的队列拒绝、执行前失败及重启可凭同库事务闭合继续重试检查；旧回调不能重新启动，未调用取消保持canceled，祖先来源和部分产物保留。Windows238通过、Linux234通过/4项Windows专属跳过，均exit0、前后身份一致。API仍133操作/247Schema，客户端不增加字段；[调用说明](design/API接入总规范.md#pod失败重试停止准入pod03c3)、[实际证据与后续](design/算法服务演进计划.md)。下一步已调用取消/连续硬中断及增量包安装，旧包未更新。以下为历史批次，不表示整个项目完成。

当前POD03c3已验：POD重试已接逐代启动/停止核验、来源事务预留及执行前复验，Windows210通过、Linux206通过/4项Windows专属跳过，均exit0、前后身份一致。记录缺失、篡改、未闭合意图、未知宿主或仍存活来源拒绝新重试；同键重放不重新派发。[调用示例与边界](design/API接入总规范.md#pod失败重试停止准入pod03c3)和[实际进度/下一步](design/算法服务演进计划.md)。未启动队列的专用闭合及新包安装仍待，旧包未更新，以下为前批记录。

当前POD03c2已验：真实POD启动链已接入Run权威记录。服务/隔离Run/节点在算法门打开前绑定身份、原订单及请求摘要，普通状态写入不能覆盖记录；写入失败不放行，残留记录保留。Windows168通过，Linux重验164通过/4项Windows专属跳过，均exit0、前后身份一致，见[计划首节](design/算法服务演进计划.md)。公共retry停止门禁尚未接通，不声明恢复资格已开放；旧包不覆盖本增量。以下为前批记录。

当前POD03c1：内部进程身份观察和持久记录基础已通过Windows/Linux各52项检查、exit0、前后身份一致。支持Run/请求/进程身份与独立可信摘要绑定，读取失败/范围改变保持未知；这不是整进程树证明。尚未接入实际启动记录、Run权威状态或公共重试门禁，下一步继续贯通，见[计划首节](design/算法服务演进计划.md)。外部接口不新增字段，旧安装包不包含本增量。以下为前批记录。

当前POD03b：已修复Linux服务退出后POD节点/隔离Run仍可存活的两层约束缺口；Windows约束建立失败时拒绝执行。仅强化进程生命周期，不改算法、训练参数或API。实际双平台验收及原失败记录见[计划首节](design/算法服务演进计划.md)。旧BASE-03f包不包含本修复；下一项为持久停止证明和未知所有权来源的恢复门禁，不宣称历史任务均可安全重试。以下为前批记录。

当前POD03a已验：投影/辨识节点硬退出的三类窗口、重启服务后失败重试及固定基底篡改拒绝，连同原生命周期回归，Windows/Linux各39通过、exit0、前后身份一致。仅补测试与接入说明，算法及API不变；不将节点退出等同服务崩溃或机器断电。下一步核对服务异常退出后的旧节点停止/重试边界，见[当前计划](design/算法服务演进计划.md)。下方BASE-03f为上一批包证据，未包含本批新增测试/资料。

当前BASE-03f已验：652个模块/资源与源码、候选wheel及两平台独立安装副本一致；Windows/Linux安装态POD各152项通过、exit0，前后身份一致，另各完成36个Shape和16个统一预检样例。修复的是验收工具的路径/快照问题，未改算法。下一步优先核对POD硬中断与恢复边界；旧包、失败证据及外部发布条件保留，不宣称正式发布。完整范围、归档与实际结果见[计划首节](design/算法服务演进计划.md)，以下为前批记录。

当前批POD02j已验：POD提交前资格汇总两平台各171项通过、exit0，前后身份一致。全部本次文件/整单/数值前提成功时可尝试提交，原单文件告警和运行后误差/验收/交付待办保留；已验先预检后真实提交，以及文件随后被替换时重新预检/执行拒绝。初次分组Schema遗漏已修复，失败报告保留。下一步增量源码/wheel/安装验收，见[计划首节](design/算法服务演进计划.md)。以下POD02i为前批记录，不代表当前待办。

POD02i收尾：最终两平台报告各119项通过，无失败/跳过；Linux已确认正常退出，Windows退出码记录缺失。源码/环境前后身份一致，首批108与最终119不累计。当前接口、下一步与证据限制以[演进计划首节](design/算法服务演进计划.md)为准。

当前进度（POD02i）：实际投影包身份已接统一生产预检，输入通过后复用原受限检查并核对同次观察；两平台首批各108项通过、exit0。API133操作/247Schema，不拟合/推进/登记，提供[完整订单样例](examples/pod_projection_preflight/README.md#完整生产单只预检)。数值身份与输入/Shape分层，错误摘要阻断，忙/超时未核验；下一步收敛可提交前提与运行后验收，不提前放宽submission_ready。实际证据及计划见[当前计划](design/算法服务演进计划.md)。下段保留前批记录。

最新进展（2026-10-28）：PODIdentification统一订单预检已接同一限时CPU数值前提检查，新增`pod_numerical_validation`和`pod_numerics`分组；最终两平台XML各135项通过，Linux已确认exit0，Windows退出码证据缺口保留。数值不合格或证据不一致会阻断，忙/超时明确未核验；不拟合/登记/创建Run，Shape说明独立保留。API132操作/243Schema，完整执行资格及投影包身份仍待，不放宽`submission_ready`。[完整可运行样例](examples/pod_identification_preflight/README.md)与[当前计划/证据](design/算法服务演进计划.md)。

前批输入阶段记录（2026-10-28，POD-01 / GRAPH-03）：五类POD单文件API/目录已接通，通用目录18类；整单跨文件声明、坐标/时间对齐、分组/重复轨迹及适用预算已接入统一预检的`pod_inputs`分组，Windows/Linux各70项CPU/HTTP专项通过。当时数值前提与投影包身份仍待；辨识数值前提现已完成上述接入，完整资格仍不放行。新源码不包含在下方BASE-03e的wheel/源码快照中。完整请求见[生成样例](examples/pod_dataset_preflight/README.md)，字段/错误示例见[API规范](design/API接入总规范.md#422-pod专用输入观察graph-03e2-pod)，实际证据与下一步见[计划](design/算法服务演进计划.md)。

当前交付核对（BASE-03e，2026-10-28）：GRAPH-03、双目标TPE公开受理/恢复、固定CNN→保存LSTM本期主线及原15批安全回归已完成各自验收，不是全项目或生产发布完成。216组432报告保留原身份，Windows14056通过/17跳过、Linux13100通过/973跳过；2历史after缺口、第210组退出码缺口及37历史部分选择不删除。当前新包两平台646文件字节一致，恢复Windows24通过、Linux21通过3平台跳过，Field两平台各15通过。本轮只读Shape/预检/API/开关85项两平台均通过；API总规范清理过期当前口径后，16项文档合同两平台均通过。仅修改资料和一项文档守卫，不重训、不改变算法或默认开关。源码资料包与原始报告分别保留，归档状态见工作区`.artifact-work/base03e-final-package-verification.json`；受审Linux依赖来源、目标宿主、真实业务验收、短预算/gRPC根因及未授权GPU/容量/部署仍待。详见[逐项交付核对](CODEX_RECONCILIATION.md)。

当前GRAPH-02本期已完成（2026-10-25）：固定冻结CNN→已保存自定义LSTM定义，覆盖预置Conv2d和自定义Conv1d/2d/3d来源；统一预检、普通生产、完整epoch/batch恢复、完成检查点仅交付、定义变化拒绝、fresh重训和完整请求样例已验。固定组合41份影响面测试Windows/Linux各838通过，无失败/跳过，验收前后指纹一致。定义身份/版本/摘要保留，组合限1～4层、每层≤512；不代表任意DAG、联合训练或全项目发布。当前转交付冻结：当前源码/包/安装一致性、完整版本回归及资料收敛；Linux受审依赖字节来源仍单列。[接入说明](design/CNN-LSTM网格时序数据与接入说明.md)与[实际证据/计划](design/算法服务演进计划.md)。

当前OPT-01j-H4f2b（2026-10-25）公开接入本期验收完成：真实POST训练中断、验证/导入准备失败后的第三代续接，以及最终化失败后的第四代仅交付均通过；联合原根提交、授权/篡改/缺证明/零余额拒绝和队列重放，Windows42通过，Linux29通过/13平台专属跳过，前后指纹一致。保留全祖先、累计预算和部分产物，仅交付不重新训练；实际报告不作为性能SLA或全仓冻结。API仍131操作/239 Schema，根提交/恢复独立默认关闭。GRAPH-02固定CNN→已保存自定义LSTM复用随后已完成；目前推进最终安全回归与交付冻结；Linux依赖字节批准来源缺口单列，不宣称全项目完成。实际报告与计划见[计划首节](design/算法服务演进计划.md)。

当前GRAPH-03本期已完成（2026-10-25，现有模型/固定执行器范围）：17项组件的单模型／模板／约束分层、11类执行方式的Shape映射及完整调用入口见[覆盖矩阵](design/模型架构设计能力对照.md#0-当前shape覆盖矩阵graph-03收尾2026-10-25)。本期最终Windows/Linux各1660项通过，无失败/跳过；证据与限制见[计划首节](design/算法服务演进计划.md)。Shape不是数值验证或生产许可，不代表任意图可训练。TPE多目标受控公开接入和GRAPH-02固定CNN→保存LSTM复用随后均已完成；当前推进最终安全回归与交付冻结。持续目标仍运行。

以下快讯保留当时的接口计数、未完成项和验收记录；其中“当前／最新／下一步”仅指记录时点，不用于现在分配工作。当前顺序以本文顶部与演进计划首节为准，后续能力表和需求主表仍按各行状态阅读。

当前GRAPH-03e2-POD（2026-10-25）：统一预检已接PODProjection/PODIdentification真实源、基底及独立轨迹尺寸观察，复用原读取规则，不执行投影、辨识或训练；API128操作/237Schema。新增`shape_validation.specialized_observation`，数值准入与投影制品身份标志明确为false，原`submission_ready`条件不变。[中文字段、调用示例与边界](design/API接入总规范.md#422-pod专用输入观察graph-03e2-pod)。下一步为GRAPH-03覆盖收敛和最终验收，之后TPE公开多目标、GRAPH-02组件复用、交付冻结；实际结果见[计划首节](design/算法服务演进计划.md)。以下旧“POD观察仍待”仅作历史。

最新GRAPH-03e2-CNN（2026-10-25）：统一预检已取得固定CNN真实来源观察，沿用原限时、单并发CPU核验，支持预置2D及保存自定义1D/2D/3D来源；最终组合输出[B,K]。新增source_evidence，来源权重核验与内层纯Shape声明分开，不改变训练/准入。API128操作/236Schema，[调用/字段/时延边界](design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。POD投影/辨识专项观察仍待，实际验收见[计划](design/算法服务演进计划.md)；下方旧“冻结CNN来源待完成”仅为历史。

最新GRAPH-03e1（2026-10-25）：统一生产预检已增加`shape_validation`，复用模型/组合设计内核与响应Schema，消费本次成功数据检查而不重复读取、训练或创建Run；修正同网格/Joint数据参数映射和独立降维组件标识。API128操作/235Schema。[字段与可运行调用](design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。e2的冻结CNN来源及PODProjection/PODIdentification专用观察仍未接通，不代表GRAPH-03全部完成。实际验收终态/未验项以[最新计划](design/算法服务演进计划.md)为准；下方旧“预检同内核未接通”属历史。

最新GRAPH-03c3（2026-10-25）：LSTM黑匣及固定场约束Shape均已接通；LSTM区分普通/候选训练、输入诊断、真实变量列及批量条件分支，输出完整[B,T,K]。LSTM扩大Windows/Linux各1252项通过，另各1项CPU拒绝守卫通过，真实CUDA未执行；证据及边界见[最新计划](design/算法服务演进计划.md)，训练公式不变。下一项同一内核接入已有统一预检。[字段与完整请求](design/模型架构设计能力对照.md#lstm黑匣约束序列预测训练惩罚与诊断)。下方早期“约束未展开”及旧API计数属于历史；当前128操作/233Schema。

> 2026-10-24分支回流：统一生产预检已完成，现优先GRAPH-03逐层Shape推导。`POST /model-architectures/infer-shapes`已支持CNN预置2D/自定义1D、2D、3D，以及LSTM预置/自定义forward序列和step状态、Transformer预置/自定义整窗重构、GNN的SAGE/GAT系数预测及未知POD秩说明，以及SAC的policy/networks视图、POD的encode/decode/forward、DMD复数模态/实数预测、RBF空间升维及ROM降阶/频率响应、模态截断补偿五层网络、固定基底POD投影/推进/轨迹，以及采样POD辨识与离散轨迹；新增`POST /model-graphs/infer-shapes`覆盖显式POD→GNN→Decoder及FieldSurrogate固定模板的系数/稠密场/分通道/step模式；同网格POD→LSTM→Decoder及JointTemporalField也已接通，最终均为下一场[B,D]；冻结CNN→LSTM也已接通，区分来源结构声明、冻结参数及最终[B,K]；剩余约束解释和预检集成仍待。[真实结构、字段和调用样例](design/模型架构设计能力对照.md)。TPE、组件复用及冻结任务继续保留，顺序与实际验收见[演进计划首节](design/算法服务演进计划.md)。用户清除旧目标后已创建Shape优先持续目标，创建时为active，下一项固定训练约束残差解释和统一预检集成；不使用每小时任务替代。

以下日期段落保留历史过程。旧“active/blocked/运行中/管理器未接入”等字样只说明当时状态，不作为当前任务运行状态；持续目标以实时工具状态为准，开发顺序以演进计划首节为准。


> **当前持续开发（2026-10-23）**：按 BASE-03c 交付冻结 → OPT-01j CNN TPE 多目标 → GRAPH-02 固定组合组件复用推进。下方 BASE-03b/v5 是历史基线，不代表当前新增源码已冻结。多目标仅内部验收，未开放正式管理器/HTTP；多代恢复、准备失败续接、一次性调度及交付阶段间取消已有分批 CPU 证据。只读取消入口已修复重验，未启动关闭已补齐；内部统一生命周期的根/训练恢复/仅交付成功、导出/发布失败、取消、未知停止共7项CPU通过，Linux控制115项通过。恢复取消绑定全祖先，未知停止保留未决；阶段间预算耗尽已通过12项CPU故障注入及12项正余额/取消回归；更完整故障覆盖、管理器/HTTP及最终身份回归仍待。保留祖先、累计预算和部分产物，仅交付不训练，不合并跨身份报告宣称全版本通过。真实 Linux CPU 47包依赖字节冻结与固定组合自定义组件复用未完成。逐批实际结果与下一步见[演进计划](design/算法服务演进计划.md)、[未完成清单](design/未完成开发与待确认清单.md)。

> 最新交付校准（2026-10-20，BASE-03b）：当前wheel与源码/双平台安装目录612个模块资源一致；Windows/WSL各25项工具检查、只读HTTP及14项最小CPU安装态测试通过，带执行前后源码/依赖快照。未改变算法或开放新权限，不是生产发布。详情与后续排序见[安装交付一致性报告](design/BASE-03b_安装交付一致性.md)。

> 本阶段验收已收敛（2026-10-20，v5）：原超长根8 Run、六代恢复、失败闭合/HTTP及最终化影响面重验通过。两个独立原120秒样本累计104.141/104.219秒，恢复不训练、祖先证据和预算保留。安全范围分批回归最新汇总：Windows 11,801通过，Linux 11,066通过；跳过和CUDA/容量排除项单独披露，不是单次全量运行或生产SLA。详见[验收收敛报告](design/OPT-01i-6b34m_验收收敛报告.md)。下方较早进度为历史记录，不替代本摘要；本阶段完成不等于整个项目后续规划完成。

> 当前候选v5（2026-10-20）：闭合历史状态修复已通过Windows/Linux各78项守卫、真实CPU失败/取消2项；HTTP专项Windows17项通过，Linux13项通过/4项平台跳过。另有根异常退出2项、多种子根执行9项、计划/导入3项通过。关键源码摘要已保存；长根多代、根最终化和最终版本完整回归仍未完成。以下较早状态仅用于追溯，最新终态见演进计划，不累计重叠测试或跨身份报告为全版本通过。

> 最新发现（2026-10-20）：实际最终化失败CPU测试暴露闭合后的历史状态视图与磁盘终态不匹配。已建立快速红灯并修复，正在重验；下述v4通过结果为修复前证据，不能代表新候选完成。恢复不训练、预算及祖先校验不变，详见演进计划。

> 2026-10-20 最新验收状态（6b34m，候选 v4，进行中）：最终化失败闭合、提交回滚、副本幂等重放和部分文件摘要保护已接通。Windows 完整最终化专项77项通过，Linux同组及生命周期控制89项通过、7项Windows专属跳过；新身份最小CPU成功根链1项通过。真实恢复/HTTP、长根多代及最终身份全版本审计仍待完成，不承诺严格120秒SLA。以下旧数量及待办为历史记录，最新结果以演进计划为准。

> 最新修复进展（OPT-01i-6b34m，仍未完成）：单种子最终化已接入入口预算时钟、事务单次占用、独立耗时结算及保护字段；模拟时钟、真实临时事务/故障退出和只读重验两平台各55项通过。完成记录使用`tpe-completion-v2`，原发布账目不改、失败不返还额度。仍须补齐最终化失败的生命周期闭合、实际CPU/HTTP链路及新源码身份回归；此前v3实际报告仅是旧身份证据，不能据专项绿灯宣称全版本通过。具体证据见演进计划。

> 2026-10-19 回归进展补充（OPT-01i-6b34m，未完成）：新增Windows实际验收已通过ND恢复HTTP6项、恢复HTTP5项、种子恢复生命周期31项、监督退出/恢复21项及根交付阶段控制11项。部分发布原报告9通过1失败；失败确认为测试故障注入未匹配Windows扩展路径，仅修正测试并新增普通/扩展路径检查，原CPU场景复验全文件3项通过，生产逻辑未改。Linux补齐交付证据复用104项、参数/历史读取32项、终态事务35项、统一完成时钟10项、日志继承23项；平台限定跳过不算支持。交付预留原64项59通过/5失败的修正和复验记录均保留；其中原300秒场景虽成功，发布业务计费298.611秒、监督结算302.127秒，不能宣称严格端到端300秒保证，单种子最终证明计时仍待收敛。其余实际CPU/HTTP链路及双平台全版本覆盖继续推进，未完成最终实现身份全量审计。保留全祖先证据、累计成本和最终重验，仅交付恢复不训练、不重置预算。逐批命令、报告及待办以演进计划为准，以下较早进展为历史记录。

当前推进（2026-10-19，OPT-01i-6b34m，进行中）：超长根NumPy临时文件修复已在最终v3原72x长根八代CPU/HTTP链chain-10通过（1228.50秒）；两个原120秒串行样本通过（累计107.595/106.875秒），保持祖先证据、epoch预留8、累计预算与最终重验，恢复不训练，不代表生产SLA。Windows CNN全组原报告1935通过/10旧测试失败/12跳过，随后40项纠正重验通过，原失败报告保留；SAC两平台各366通过。候选预检/评估/登记两平台各126通过，数据覆盖各68通过，受控ONNX导入服务各64通过；fresh/重训各46通过/3 CUDA跳过。TPE事务及导入前取消Windows251通过/10不适用跳过、Linux249通过/12跳过（另2项Windows监督专属）。部署工具模拟测试各50通过，不代表真实部署。Linux专用Python3.8 CPU环境已获授权建立，不改系统Python或现有环境；各专项有覆盖重叠，不能合并宣称全版本通过。派生组合/自定义Transformer实际CPU链路两平台各44通过，TPE历史预算/登记保护各87通过，失败闭合与来源权限各84通过；其余TPE和Linux完整覆盖仍未完成，运行中批次不能计为通过。八个冻结生产摘要保持一致；本阶段最新修正只涉及旧测试预期、故障注入、测试平台URI及模拟故障测试的运行前置条件；另固定模态样例生成器ZIP平台标识，确保跨平台生成字节与原样例一致，不改样例数值或训练逻辑，不放宽算法安全门禁。最新补验：Linux CNN原全组1809通过/23失败/7夹具错误/120跳过，控制测试平台修正后专项69通过/45 Windows专属跳过，不能据此声称Linux支持受信任Windows进程监督；两新增修正模块Windows实际CPU四项通过。TPE架构Windows33通过，候选循环/预算/只读选优双平台各58通过，检查点导入/比较各24通过。Linux联合/时序/在线全组826通过/2 GPU跳过；Modal/POD/Sensitivity原报告230通过/1样例ZIP平台标识失败，修正后双平台各2项专项通过，原失败保留。Windows管理器/生命周期33通过。交付预留长批次已观察三项失败、尚待终态与修复，整体仍未完成。逐批命令、报告、失败/跳过和下一步见演进计划6b34m，以下为历史基线。

当前阶段（2026-10-19，OPT-01i-6b34l，专项验收完成）：历史读取器逐层核对与单次只读受理观察复用已接入，保留全祖先证据、累计预算和最终重验；事务登记在观察范围之外，不跨请求缓存许可。最终实现6/8 Run完整CPU/HTTP链、深链预算耗尽/取消均通过，包含长路径、篡改拒绝和幂等；第八Run受理未提高45秒上限。两个独立120秒样本成功，累计108.797/106.220秒，epoch预留均8，恢复不训练。同一6 Run成功产物完整重验156.688→94.437秒（减少39.7%），底层读取47154→13554（减少71.3%），296次数值验证及证明读取量不变；身份一致。148项最终安全守卫、31项受理控制及11项诊断CLI通过（存在覆盖重叠，不合并统计）。API字段、默认开关、协调权限不变。有限深度及本机样本不是任意深度、完整版本或生产SLA；超长根目录的NumPy训练临时文件限制仍未解决。完整报告、修改文件和后续见演进计划6b34l，以下为历史阶段。

上一阶段（2026-10-18，OPT-01i-6b34k，验收完成）：只读导入证明安全复用已接入，保留全祖先字节、权威记录、数据/实现身份、阶段参数及最终重验，不跨请求缓存许可。两个从创建固定120秒的新订单HTTP恢复均成功，累计110.581/108.736秒，epoch预留均为8，恢复未训练、祖先不变。多代同产物对照137.172→77.797秒（减少43.3%），数值检查480→224次；同一search_identity，完整验证不变。真实红绿回归、25项防护、138项守卫及核心11项/子Run4项/多代1项CPU/HTTP验收通过（测试集有重叠，不合并统计）。API字段、默认开关、预算及协调权限不变。小样本结果不是生产SLA、任意深度或全项目验收；报告、修改范围及后续见演进计划6b34k，以下6b34j及更早条目为历史记录。

本批验收（2026-10-18，OPT-01i-6b34j）：根交付只读证明复用、固定场景成本测量、最终基线专项回归及资料收敛已完成。核心11项、子Run4项、根多代1项及专项守卫通过。根同产物数值检查24→12次；多代504→480次，但同产物耗时未证明整体改善。120秒新订单仍在最终重验超时，未标成功，凭据和预算完整保留；该性能问题未关闭，不保证短预算或任意深度。API字段、默认开关及训练行为不变，未开放新的协调权限。实际报告、修改范围、未验项和后续计划统一见[演进计划](design/算法服务演进计划.md)；本批完成不等于全项目或生产验收完成。

2026-10-18 / OPT-01i-6b34i 已完成：根Run明确导出/发布失败的受保护闭合、历史证据重验及新Run仅交付恢复已接通。5项真实CPU/HTTP验收全部通过（1453.62秒），覆盖导出/发布恢复、五类篡改拒绝及原字节恢复后同键成功、导入失败→发布失败→成功的多代恢复、导入预算耗尽；4项根生命周期验收通过（183.92秒），覆盖直接根预算耗尽、停止证明缺失和导出/发布失败自动闭合；能力Schema及description_zh的5项检查通过（12.57秒）。全部保留祖先证据、累计预算和部分产物，不重新训练、不增加epoch或返还耗时；默认开关不变，未知终态、提交不确定及取消来源仍不开放。报告、修改文件、未验证项及下一步见演进计划6b34i完成记录；以下日期更早的条目仅为历史阶段，不是当前待办。

历史6b34h阶段：长路径祖先快照控制检查115项通过（11.77秒），真实CPU/HTTP篡改及仅交付恢复1项通过（367.76秒，`opt01i6b34h-longpath-http.xml`）。仅作为该阶段证据，不替代6b34i报告。短预算性能仍待优化：初轮120秒恢复超时记录保留；本批成功场景从独立新订单创建时固定3600秒，未修改失败订单或重置预算，不保证任意深度或生产性能。

2026-10-16 增量（OPT-01i-6b34g，专项验收完成）：多种子仅交付恢复已通过连续两次导入失败、导出/导入/发布交错多代、导入预算耗尽、祖先/检查点/结算篡改及SQLite事务回滚共5项真实CPU/HTTP场景，另29项控制检查通过。保留完整祖先、直接父谱系、累计预算及部分产物，不复用失败导入半成品、不重新训练、不增加epoch预留。交付预算耗尽登记前422拒绝；凭据已落盘但提交不确定保持协调状态，原请求重放不派发，该Run再恢复409拒绝。根Run交付失败、未知终态和取消来源仍不开放，默认开关不变；不是全项目、任意深度或生产验收。详见[CNN接入指南](design/CNN自动调参接入指南.md)和[验收矩阵及后续计划](design/算法服务演进计划.md)。

</details>
