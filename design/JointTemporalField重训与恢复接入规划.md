# JointTemporalField 重训与恢复接入规划

2026-12-06 D172：本页此前明确待办的评估额外阶段定位/父ONNX读取已补独立检查，原两个受保护文件仍打开的红灯保留；2新HTTP＋89原回归通过。两例候选已完成1epoch，失败后进度保留，父和原数据字节不变。见[API边界](API接入总规范.md#joint候选评估的额外父读取保护2026-12-06-d172)。不改训练、评估或strict retry，不声称连续维护资格。

2026-12-06 D171边界：本批分阶段候选运行进度读取补保护，4新HTTP＋32原回归通过；不是Joint额外评估读者的完成证据。Joint额外阶段定位与父ONNX读取仍为下一独立缺口，已完成的Joint进度守卫无需重做。

2026-12-06 D170边界：3新增HTTP针对分阶段时序上游和解码器；13原回归包含Joint跨角色保护既有用例，不算Joint额外父模型读取已修复。Joint额外阶段定位/ONNX仍待独立验收，见[当前队列](当前推进计划-20261124.md)。

2026-12-06 D169边界补充：本批4新HTTP＋53回归针对分阶段同网格时序的父读取与准备最终核对，不是Joint新增验收；Joint评估的额外阶段/ONNX读取仍是下一独立缺口。不要把两类组合共用部分数据工具理解为所有模型读者已统一完成；当前顺序见[唯一执行队列](当前推进计划-20261124.md)。

2026-12-06 D168当前增量：共享配对评估补跨数据角色最终保护检查，修复先读数据被保护而候选仍成功的问题；Joint与分阶段时序各1个真实HTTP通过、26原回归通过。Joint候选完成1epoch后在评估拒绝，进度和来源保留，不是从头训练。见[跨数据保护](API接入总规范.md#时序候选配对评估的跨数据保护2026-12-06-d168)。Joint额外父阶段/ONNX读取尚待专项，不称完整评估读者已完成。

2026-12-06 D167当前增量：prepare_joint_candidate_runtime的直接来源order/status已接独立维护保护，覆盖读前、文件关闭后与返回前。3新真实HTTP＋50原回归通过（53不同Linux），未改训练计算、完整epoch/batch恢复或显式重启含义；来源保留。见[恢复准备来源保护](API接入总规范.md#joint恢复准备的来源副本保护2026-12-06-d167)。下一评估额外阶段/ONNX和时序配对跨角色重验，不能把D165～D167合并称为全部连续维护完成。

2026-12-06 D166当前增量：实际retry节点的_load进度读取补独立维护守卫，清单/摘要/payload与孤立文件枚举前检查、返回前重验。3新真实HTTP＋39原回归通过；来源根1epoch、失败候选1epoch，修复后拒绝恢复0新增epoch，来源字节不变。见[实际恢复节点读取](API接入总规范.md#joint实际恢复节点读取保护2026-12-06-d166)。下一准备阶段直接来源order/status、额外评估读取与跨角色重验；D165列出的worker payload缺口已补，其余未自动获得资格。

2026-12-06 D165当前增量：read_joint_parent与共享temporal_candidate_data已接独立读取保护，实际worker启动后检查父根/原生/阶段/ONNX及新数据，文件关闭后复核；没有维护身份的子进程仍默认保守拒绝。7新真实HTTP＋126原回归共133不同Linux用例通过，原来源字节保留，不改共享Adam/训练数学。见[执行期间读取保护](API接入总规范.md#joint执行期间父模型与数据读取保护2026-12-06-d165)。下一是恢复payload、直接运行来源、额外评估读取和跨角色最终重验；下方D164所列父/数据缺口已部分完成，不继承为完整维护资格。

2026-12-06 D164当前增量：retry检查点目录/manifest/payload检查已接守卫，父与来源重验后再核对已读进度；restart的无进度路径、阶段枚举和读取也受保护。新增7真实CPU/HTTP和63原回归共70不同用例通过；保持原epoch/batch状态、显式from_parent含义及来源保留。详见[恢复文件保护](API接入总规范.md#joint嵌套恢复文件与阶段保护2026-12-06-d164)。下一read_joint_parent、temporal_candidate_data、Joint执行器进度及运行来源实际读取，尚未获得完整维护资格。D163下文是上一批范围，已补的准入检查点/阶段不再算未实现。

2026-12-06 D163当前增量：共享权威order/status副本读取已接维护守卫，沿预检、专用提交/retry/restart及执行前后调用；主服务核验实时会话，隔离子进程只做独立目录检查，没有可信身份传递时不继承豁免。5新真实CPU/HTTP与98原回归通过；修复隔离适配器缺方法导致的6个回归失败，保留全部结果。实际失败测试只影响自身合成目录：process沿既有逻辑保留到`_incomplete`，不改变用户任务保留规则。接口说明见[Joint读取保护](API接入总规范.md#joint权威副本读取保护2026-12-06-d163)，当前身份见[唯一执行队列](当前推进计划-20261124.md)。

本批仅核对权威副本，不代表检查点、restart阶段、Joint父原生模型/数据等专用读者都已维护安全；这些是下一批任务，完整受管子进程身份和连续协调仍待。以下CLOSE编号是历史冻结候选证据，不是D163修改后的重新冻结或安装资格。训练数学、共享Adam、恢复/重训合同及HTTP字段不变。

当前候选核对（CLOSE236，2026-11-11）：**当前冻结候选为CLOSE192**。原9文件79项CPU用例双平台通过，覆盖双网络共享Adam、候选父链/配对评估/显式restart及普通/候选fresh边界。普通与候选、内部准入与公开接口分别核验；不因内部用例通过扩展公共资格。冻结POD的恢复不等于fresh重新拟合，完整训练只交付不再更新两个网络。 本轮不新增或放宽API，不安装部署；真实效果/GPU/跨环境及完整发布另验。WIN01仍待审。来源摘要、逐项需求和实际回执见[当前计划](算法服务演进计划.md)与[交付基线](项目当前状态与交付基线.md)。下方旧候选编号与通过数均为历史，不继承为当前资格。

更新2026-11-02：已接受控HTTP候选创建/retry、连续代际、无进度初始失败Run的显式restart及整Run process隔离；普通/候选CPU完整epoch和显式完整batch恢复均已接通。候选为CPU/ONNX、thread/process+DefaultJobRunner（节点可spawn）；预检通过仍须提交时重验，通用incremental生产单仍拒绝。restart创建新单/Run、不改参数，非retry回退；GPU恢复未开放。本页不是发布批准，当前接入以第1～5节为准，第6节保留历史演进；当前候选实际验收与待办见[演进计划](算法服务演进计划.md)。

## 1. 当前实际模型

源码：`models/joint_temporal.py`、`training/joint_temporal.py`、`service/joint_execution.py`。

| 环节 | 当前实现 | 所有权及限制 |
|---|---|---|
| 数据 | same-grid-temporal-v1；先按时间分段，各段独立构窗 | 轴顺序、采样间隔、窗口和切分共同定义训练任务 |
| POD | 仅训练段拟合，训练时冻结 | 每次完整新训练重新拟合，不是可训练投影层 |
| 归一化 | 训练段POD系数均值/标准差及物理场field_scale | 标准差下限clamp_min(1e-6)，不同于普通同网格小尺度置1的规则，不可混用 |
| LSTM | 既有LSTMBlackbox构造，预测下一时刻系数 | 与残差解码器联合优化 |
| 残差解码器 | Linear(rank,decoder_hidden)→Tanh→Linear(decoder_hidden,field_dim) | 最后一层权重/偏置初始化为0，不是额外可自由编排的组件 |
| 输出 | POD解码值 + 残差解码值×field_scale | 根据真实历史观测的一步场预测，不承诺递归多步稳定性 |
| 损失/优化器 | 训练尺度归一化的物理场MSE；一个Adam覆盖模型全部参数 | POD仅有buffer；LSTM与残差解码器共享优化器，不能仅恢复network参数状态 |
| 制品 | 普通joint-temporal-final-v1及候选joint-temporal-candidate-final-v1最终模型；joint-observed-training-v1区分新拟合/冻结来源；普通joint-temporal-epoch-v1/batch-v1与候选joint-candidate-epoch-v1/batch-v1分别记录内部进度 | 最终推理文件不含完整进度；HTTP候选提交已接通，内部文件本身不证明Run资格或发布批准；已有无证据文件不自动获得候选资格、不补造证据 |

公开执行形状为joint_temporal_v1、单个JointTemporalField节点、training_mode=joint。
产品上归为固定组合模板，不因此拆除执行器，也不等于任意DAG联合训练。

## 2. 当前模式与计划

| 模式 | 当前状态 | 运行边界与验收说明 |
|---|---|---|
| 新训练 | 已有固定执行器，213固定203最小CPU/HTTP复核通过 | 实际默认节点spawn、快照往返与训练/测试切分已验；不是GPU/完整版本批准 |
| fresh配置重训 | 普通来源及候选来源已接通，214补齐候选默认转换；最小CPU/HTTP范围见演进计划 | 复用retrain产生新单，候选默认复制时移除incremental；重新拟合POD/尺度并初始化两个网络，不读取配置来源权重/进度，见5.7 |
| 普通训练失败重试 | CPU有合法完整epoch或已启用的完整batch时续训 | 同单保留配置/指纹，只读本Run及直接来源；普通默认epoch模式无进度时可重执行网络，显式batch缺失拒绝；损坏/身份错误拒绝，候选不适用从头回退 |
| epoch恢复 | CPU已接通 | 当前/最佳权重、全部Adam参数及moment/step、历史/最佳epoch、Torch/采样器随机状态一并恢复；不重拟合POD |
| 完整batch恢复 | 普通与候选CPU已接通 | 额外核对双网络完整更新边界、窗口排列、游标、累计损失和保存间隔；不是任意算子中点 |
| 候选微调/继承权重 | 受控HTTP创建/重试、连续代际及无进度初始失败Run的显式restart；复用数值预检/原子登记/Worker/配对评估 | CPU/ONNX、thread/process+DefaultJobRunner；冻结根POD/尺度、继承直接父双网络。restart必填模式/原因/幂等键、新单不改参数；整Run process已接通，不自动发布 |

现有参数预算不扩展：epochs 1～256、batch_size 1～1024、decoder_hidden 1～256，LSTM层数1～4且每层1～256；其它限制继续由现有图校验检查。恢复首版仅CPU，不暗中开放GPU或大规模能力。

## 3. 恢复必须绑定的内容

- 不可变生产单、图/节点/执行指纹、实际数据摘要、轴/时间/窗口/切分、设备与训练预算。
- POD基底和均值、系数均值/尺度、物理场尺度、完整LSTM配置及残差解码器结构。已有进度不能因重试重新拟合为不同POD/尺度。
- LSTM和residual_decoder的当前/最佳权重；共享Adam的全部参数组及每个参数状态，不沿用普通同网格仅network.parameters的检查逻辑。
- 普通训练报告parameter_update_l2以最初初始化参数为参照，候选以本候选起始的直接父权重为参照；恢复后不能误改为“相对恢复点的变化”。应保留或可靠重建对应参照并做一致性检查。
- 使用独立检查点schema；不接受普通同网格、候选训练或最终推理快照充当联合训练进度。
- 只读本Run及显式直接重试来源；已验证来源进度先转存到当前Run，保证retry-of-retry可继续。损坏/身份不符不静默回退。
- 完成全部epoch但导出失败时恢复最佳模型直接交付，不重复batch；ONNX/FMU交付失败与训练状态分开。首批仅ONNX验收，FMU宿主另验。

## 4. 执行顺序及外部分工

1. 只读合同检查保持：fresh、受控候选和CPU epoch/batch均已接通，参数预算不变；查询不创建任务，能力声明不授予来源资格。
2. TRAIN-01d已实现fresh：成功/失败来源、新单独立、两个网络重新初始化、POD重新拟合及来源不变；幂等重发不创建新训练。01e使fresh失败retry恢复本新单epoch，不读取配置来源。
3. TRAIN-01e已实现并最小CPU验收完整epoch：连续训练对照、Dropout/尾batch、状态损坏、最后epoch、retry-of-retry和交付故障；核对两个网络及初始更新量报告。具体实测见当前基线。
4. 同步实际能力、文档和安装包检查；未完成前不能把表单可操作写成算法已支持。

外部前端展示“配置重训”与“失败续训”的差别，读取真实能力及结果，不增加checkpoint路径上传、optimizer state编辑或父权重强制开关。外部后端复用生产单/retrain/retry接口，负责业务版本持久化与数据物化；算法负责内部状态和制品。不在本仓库实现正式页面或业务数据库。

## 5. 当前后端调用

成功或失败的普通/候选JointTemporalField任务可调用 `POST /jobs/{id}/retrain`，最小请求`{}`，正式请求建议指定独立idempotency_key。候选默认配置复制会移除incremental，显式完整配方不自动改写，详见5.7。返回新order_id/job_id，initialization_policy固定fresh，configuration_source.kind为configuration_only。同一幂等键/配置重发返回原任务。
新单仍走既有图、数据、设备和交付校验；重复使用相同数据与种子可能得到相同数值，并不代表读取旧权重。失败后调用新单`/retry`，CPU模型卡training.resume_supported=true，实际恢复须同时读resumed_from_epoch、resumed_from_batch和resume_source_job_id；epoch=0/batch=1表示首轮已完成一次更新后恢复。受控Joint候选及CPU完整batch已实现；GPU恢复或跨结构迁移不由本轮验收开放，FMU继续暂缓。
`GET /jobs/{id}/checkpoint-validation`只检查文件摘要/归属，不载入模型或优化器；files_verified仍是not_fully_evaluated，执行器还要检查数据/POD/参数/Adam/随机状态。最终epoch已保存但导出失败时只恢复最佳权重交付，不重复batch；不会扫描全局索引或回溯祖先。

### 5.1 完整batch参数和恢复响应

普通订单在Joint节点 `parameters.checkpoint_interval_batches` 设置非负整数，默认0为完整epoch；候选预检/提交使用 `joint_checkpoint_interval_batches`，省略/null继承父设置、父无设置时为0，显式0关闭batch模式。正值每N次双网络共享Adam完整更新及尾批保存，必须显式CPU；推荐默认0、最小恢复联调1。保存越频繁写盘越多，不改变batch_size、POD/尺度或物理场损失。配置冻结到订单，不能在retry时编辑。

| 请求/状态 | 当前响应及边界 | 外部团队处理 |
|---|---|---|
| 候选 `POST /jobs/{parent_id}/candidates/validate` | 200报告eligible/issues；只读、不登记训练 | 同时检查eligible，不能仅凭200启用执行 |
| 候选 `POST /jobs/{parent_id}/candidates` | 受理202返回新Run；再次检查父/数据/订单资格 | 保存order_id/job_id与业务版本映射，轮询终态 |
| 候选 `POST /jobs/{failed_id}/retry/validate` | 200报告eligible，但checkpoint_eligibility仍可为not_fully_evaluated | 不能当作全部模型/Adam状态已验 |
| 候选缺失/损坏来源后 `POST /jobs/{failed_id}/retry` | 409 JOINT_CANDIDATE_RETRY_INVALID，不创建新Run | 保留来源与错误，不能换成新候选或restart来掩盖损坏 |
| 普通缺失/损坏完整batch来源后retry | 可能202创建新Run，随后执行器校验失败，模型下载409 | 必须追踪终态，不把202当恢复成功 |
| 有效来源retry | 202及新job_id；执行时重验并恢复 | 请求可为 `{}`，不提交检查点路径、优化器状态或替换参数 |
| canceled来源retry | 409拒绝 | 展示取消，不自动继续训练 |

候选源Run必须经过原受理链，历史文件或自写状态不能补造资格。原生交付失败时保留完整进度；最终epoch恢复只交付，不重复更新两个网络。成功持久化后仅清理当前Run暂存进度，来源失败Run及父模型保持。先前failed来源仍保持failed，不回写成成功。

### 5.2 来源资格、文件预检与执行资格分开处理

候选父模型ID与失败重试来源ID不是同一个概念：`parent_id`指成功父模型；`failed_id`指本候选订单下显式指定的直接失败Run。retry不搜索祖先、不用父模型的最终推理文件替代进度，也不使用完成阶段缓存跳过校验。新增候选通过专用`/jobs/{parent_id}/candidates`受理；不能把含incremental的内部图改投通用`/production-orders`。

| 检查层 | 结果含义 | 外部后端/前端职责 |
|---|---|---|
| 父文件前提 `GET /jobs/{parent_id}/candidate-parent-validation` | `eligible=true`只说明该预检通过；支持的服务配置可返回`submission_status=conditional`，不支持的自定义runner仍为`not_available` | 同时查看eligible、submission_status、issues及pending_checks；不能只看摘要相同就启用提交 |
| 服务端权威记录 | Run与不可变订单、磁盘副本、父状态及固定摘要须一致；前后两次观察发现变化即拒绝 | `JOINT_PARENT_AUTHORITY_INVALID`时交算法维护者排查，不改数据库/状态文件或重签摘要来“修复” |
| retry只读准入 | 文件通过仍为`checkpoint_eligibility=not_fully_evaluated`；内部文件报告不载入双网络/Adam/RNG | 未受理的自写Run不能凭文件获得恢复资格；`JOINT_CANDIDATE_NOT_AVAILABLE`表示服务运行器不支持，不代表算法未实现 |
| 实际受理与执行 | 提交时重新检查、原子登记；执行器再次核对父/数据/直接来源、数值进度，最终epoch不再更新网络 | 202仅为受理；轮询新job_id至终态，再读取模型卡和恢复字段；来源失败Run不改成成功 |

例如对已有服务内候选失败Run，先发送 `POST /jobs/{failed_id}/retry/validate`，再向 `POST /jobs/{failed_id}/retry` 发送同一请求体：

```json
{
  "idempotency_key": "joint-delivery-retry-001",
  "reason": "保留原配置，从直接失败来源继续完成交付"
}
```

`failed_id`须替换为本服务实际ID；示例不携带检查点路径、权重、优化器或训练参数，不证明该来源已有恢复资格。预检200仍须检查eligible；提交202后用 `GET /jobs/{job_id}` 跟踪返回的新Run。网络重发沿用相同键和原因；409保留错误并排查，不自动更换键或调用restart重训。`JOINT_CANDIDATE_RETRY_INVALID`须区分于文件检查尚未完成数值验证，不能强制放行。

验收范围另见当前演进计划：父读取专项采用真实微型训练张量但占位ONNX，权威准入专项采用非数值进度文件；这些检查不能冒称ONNX推理或真实成功父生产闭环。真实节点spawn交付与整Run process监督也分别记录，不混算。

### 5.3 无进度失败：显式restart不是retry回退

只有经服务受理的初始候选Run（CPU、failed、attempt=1、无直接retry来源）且没有进度或交付残留，才可申请从原订单固定的成功父模型重新开始。检查到检查点指针、孤立pt、完成阶段、模型卡或ONNX时，返回 `JOINT_RESTART_PROGRESS_PRESENT`；不能删除这些文件来制造“无进度”。这是保守的当前文件观察，不证明文件从未被人为删除。

由用户明确选择后，后端先调用 `POST /jobs/{failed_id}/restart/validate`，确认eligible，再使用相同请求体调用 `POST /jobs/{failed_id}/restart`：

```json
{
  "mode": "from_parent",
  "idempotency_key": "joint-explicit-restart-001",
  "reason": "用户确认：初始候选在保存进度前失败，按原订单从固定父模型重新开始"
}
```

三个字段均必填；mode只接受from_parent，原因/键不能空白。不得附带epochs、device、runtime或其它参数；需要改配置属于另一个创建请求，不是restart。

| 比较项 | 原样retry | 显式restart |
|---|---|---|
| 订单/Run | 同一订单、新Run，attempt递增 | 新订单及初始Run，attempt=1、root_job_id为自身 |
| 起点 | 自有或显式直接失败来源的合法进度 | 原固定成功父的双网络权重；重新开始本候选训练，不恢复原失败进度 |
| 配置 | 原订单全部冻结 | 除order_id外原订单全部保持，不重拟合POD/尺度 |
| 来源字段 | 新Run.source_job_id是直接失败Run | 新Run.source_job_id为空；restart.source_job_id记录原无进度失败Run，不是模型父 |
| 重放 | 同请求返回原retry Run，不重新派发 | 同请求始终返回最初restart Run，即使其后已有成功retry，也不改指向后代 |

202只是受理。restart新Run失败但已保存合法进度时，应对这个新Run调用retry；其restart来源记录继续保留。`JOINT_RESTART_REQUEST_FAILED`可能发生在已登记之后，后端沿用相同请求核对，不能自动换键；`JOB_RESTART_CONFLICT`须检查原请求。前端分别显示“失败续训”和“从固定父模型重新开始”，后者必须由用户明确选择，不能自动确认。失败来源和父模型不改写、不删除。

### 5.4 整Run隔离的边界

thread/process是算法维护者配置，不是候选请求可传入的runtime开关。process模式在独立Run进程内执行，节点仍可继续spawn；控制面在所有者进程，子进程只读权威记录，不初始化或写业务状态库。父或来源在跨进程前后变化时不能标记成功。

取消须继续查询终态：协作取消与强制终止分开记录；运行超时为failed，取消终态为canceled，不能都视作可续训。被隔离的模型卡/最终制品不允许按成功模型下载。运行器的取消/超时和测试后代停止观察，不代表服务主进程突然退出后全部后代均已停止，也不授予其它TPE/GPU/任意Linux进程树恢复资格；实际平台结果以最新计划为准。

### 5.5 连续候选代际：直接父权重与最初拟合来源

成功的服务内Joint候选（包括成功retry产物）可作为下一候选的直接父，仍走 `POST /jobs/{parent_id}/candidates/validate` 和 `POST /jobs/{parent_id}/candidates`；不是新增代际接口，也不是把父的Adam、epoch或随机状态搬入新候选。新候选创建自己的共享Adam，后续自身retry才恢复自身进度。

| 证据 | 含义 | 不应解释为 |
|---|---|---|
| parent_identity | 直接父双网络、冻结buffer和证据的身份 | 最初根模型的权重；每一代应绑定自己的直接父 |
| pod_source_identity / normalization_source_identity | 原生快照training_evidence.frozen_parent中保留的最初POD/尺度拟合来源 | 本代重新拟合的来源 |
| pod_fit_samples | 最初POD拟合样本数，随冻结来源保留 | 本代训练样本数；后代数据长度可不同 |
| source_identity / dataset_fingerprint | 本代实际数据/训练观测身份 | 数据真实、独立或全历史未重复的证明 |

完整直接父制品自包含必要的冻结来源证据，不递归装入祖先模型，也不靠全局搜索祖先权重恢复。算法只要求候选实际训练观测与直接父不同；只换文件名/版本号、只改时间起点或验证/测试段不足以构成新观测。更早祖先的数据可能再次通过此直接父比较，不能把它说成“全链数据去重”。外部数据/业务团队负责跨版本重复、来源真实性、授权及统计独立性审阅。

### 5.6 候选加配对评估：完整请求模板

以下请求用于 `POST /jobs/{parent_id}/candidates/validate`，通过后原样提交 `POST /jobs/{parent_id}/candidates`。这是占位模板，不可原样提交：替换为服务内真实成功父ID，以及算法服务可读的NPZ路径、实际SHA-256、版本和与父一致的轴信息。前端不上传检查点路径或手写父状态；外部后端/数据团队负责物化数据，算法服务再核对文件、结构与来源。

```json
{
  "artifact": {
    "artifact_id": "joint-new-data-v2",
    "kind": "dataset", "format": "npz",
    "uri": "file:///srv/dsnnml/input/joint-new-v2.npz",
    "checksum": "sha256:<NEW_NPZ_SHA256_64_HEX>",
    "metadata": {
      "contract_id": "same-grid-temporal-v1", "dataset_version": "v2",
      "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]
    }
  },
  "reason": "基于直接父的新观测候选，提交保留与适应诊断",
  "epochs": 2, "batch_size": 7, "lr": 0.001, "seed": 42,
  "device": "cpu", "joint_checkpoint_interval_batches": 0,
  "idempotency_key": "joint-candidate-assessed-v2",
  "assessment": {
    "retention_data": {
      "artifact_id": "joint-retention-v1",
      "kind": "dataset", "format": "npz",
      "uri": "file:///srv/dsnnml/input/joint-retention-v1.npz",
      "checksum": "sha256:<RETENTION_NPZ_SHA256_64_HEX>",
      "metadata": {
        "contract_id": "same-grid-temporal-v1", "dataset_version": "retention-v1",
        "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]
      }
    },
    "adaptation_data": {
      "artifact_id": "joint-new-data-v2",
      "kind": "dataset", "format": "npz",
      "uri": "file:///srv/dsnnml/input/joint-new-v2.npz",
      "checksum": "sha256:<NEW_NPZ_SHA256_64_HEX>",
      "metadata": {
        "contract_id": "same-grid-temporal-v1", "dataset_version": "v2",
        "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]
      }
    }
  }
}
```

retention_data表示需保留能力的数据，adaptation_data表示新场景数据；两角色必须同时提供。示例适应数据与训练输入是同一制品，评估仅用其test窗口；这不证明训练/评估的业务来源独立。保留集的代表性和跨版本泄漏由外部团队评审，算法不自动挑选或补造数据。

预检返回assessment_status=files_validated只表示文件/合同检查通过。成功后读 `GET /jobs/{job_id}` 的 `summary.candidate_assessment` 或 `GET /jobs/{job_id}/card` 的 `evaluation.candidate_assessment`：

- status=review_required：仍需审阅；auto_publish、production_approved、source_independence_verified均为false。
- evaluation_mode=observed_history_one_step：使用真实观测历史预测下一场，不是递归滚动预测；recursive_rollout_assessed=false。
- datasets按两角色给出parent_metrics、candidate_metrics、comparison；每个next_field_target只计一次，overlapping_histories不表示样本统计独立。
- 每变量rmse_increase=候选RMSE−父RMSE，正值表示本次观测退化；rmse_gain符号相反，父RMSE为0时relative_rmse_increase为null。statistical_significance_assessed=false，不把小幅变化当作统计显著提升。

配对评估不拟合POD、不训练、不参与权重选优。评估文件版本和摘要冻结在订单，retry不能修改；若训练已完成而评估/交付失败，合法最终进度可继续交付，不重新执行Adam更新。缺失/损坏来源仍拒绝，不能删除来源来重训。

### 5.7 fresh配置重训与本新单失败续训

对普通或候选Joint来源调用 `POST /jobs/{source_id}/retrain` 的最小正式请求例子（成功/失败来源均可）：

```json
{
  "idempotency_key": "joint-fresh-configuration-001"
}
```

省略配方、数据等配置字段表示继承配置，不表示继承权重。返回202后跟踪新job_id；成功或失败的配置来源保持不变。新训练重新拟合POD/尺度，两个网络按种子重新初始化；残差解码器末层初始为0。相同数据/种子可能得到相同数值，不能据此认定继承了旧权重。

如果这个fresh新Run在导出阶段失败，应向这个新Run的 `/retry` 提交请求，而不是再向旧配置来源调用retrain。恢复完成时initialization_policy仍为fresh、configuration_source仍指旧配置来源，但resume_source_job_id指本新单直接失败Run；三者不矛盾。合法最终epoch恢复不重拟合POD、不再更新网络。

214已补齐TRAIN-01d-JC：候选默认配置复制自动移除整个incremental（包括父快照身份、继承策略及候选assessment），configuration_source.removed_parent_settings记录`["joint.incremental"]`（joint为示例节点ID，实际按原节点ID生成）。epochs/lr/seed/batch_size/checkpoint_interval_batches等普通训练参数保留；POD/尺度从所选数据重新拟合，不沿用候选冻结的祖先拟合结果。数据绑定默认仍是候选所用数据；要换数据需提供完整data_bindings。

显式提交完整recipe_snapshot时不自动删除或深层合并任何字段；仍带incremental的Joint配方会被普通生产准入拒绝（422），不创建新单。改结构/参数应提交有效的完整普通Joint配方。相同幂等键但不同有效配置返回409；不要通过更换幂等键自动绕过冲突。

前端将“配置重训（不继承权重）”与候选retry、无进度显式restart分别展示；后端直接代理retrain并保存新order_id/job_id及configuration_source，不自行清理旧Run文件。成功受理后轮询新任务；候选配对评估不自动沿用，也不代表新模型获准发布。最小验收包含真实普通父→成功/失败候选→fresh导出失败→新单自身retry；受控内联故障不是进程硬退出，GPU、完整版本和交付冻结资格另列。

215独立候选另补两平台默认节点进程链路：成功候选+默认epoch保存、失败候选+batch保存间隔1，两者均在fresh工作节点交付后注入所有者验收失败，再从本新单最终epoch恢复。父/候选文件、fresh直接来源进度保持，恢复模型/历史/POD报告逐值一致，阶段确认为node_process。这不是首batch中断、所有者硬退出或跨环境检查点搬迁；本候选身份和分组实际结果见当前演进计划，不沿用203旧包资格。

216工作区新增首batch验收：对成功/失败候选分别配置重训，在新单首个完整batch已保存后注入失败；正常关闭并重开服务，`POST /jobs/{fresh_failed_id}/retry`由默认节点进程恢复。实际summary和模型卡为resumed_from_epoch=0、resumed_from_batch=1、resume_source_job_id指fresh失败Run，configuration_source仍指旧候选；epoch为0不能展示成“未恢复”。两网络/历史/POD报告与独立连续fresh逐值一致，候选incremental内的assessment已随配置转换移除，不沿用旧配对结论。该测试仍非进程强杀或跨环境搬迁；两平台实跑结果单列于计划，不回填215冻结ZIP。

## 6. Joint 父权重候选历史分批合同（TRAIN-01g 起）

以下各小节的“本批/当前/下一步/未开放”属于当时的演进记录，不作为现行能力开关。其后候选、process及CPU完整batch已逐步接通，当前接口与字段以第1～5节、运行时能力和最新演进计划为准；历史通过记录不转移为当前候选资格。

### 6.1 本批已实现：证据和只读数值检查

- 新普通训练/fresh/retry导出的Joint快照必须从本次实际数据生成`training_evidence`，不能用文件名、版本号或历史配置猜测。内部保存函数须传入真实数据；缺失或数据身份不符时拒绝发布。
- 证据schema为`joint-observed-training-v1`；输入仍是same-grid-temporal-v1，因此复用`same-grid-observed-windows-v1`数据指纹算法。这是数据语义复用，不是把Joint模型当普通POD/LSTM。
- 记录完整数据摘要、实际训练观测摘要、三段窗口与切分摘要、source_identity和一步观测预测模式。只改时间起点、验证/测试数据、未使用的训练尾部/间隙不能证明训练观测是新的。
- 归一化策略明确为`training_rows_pod_and_physical_population_std_clamp_1e-6`：同时包括系数和物理场尺度，不接受普通同网格“小尺度置1”的证据。
- `service/joint_snapshot.py`严格校验双网络张量、受控结构、POD正交性/能量/样本数、尺度下限、共享Adam训练报告及最佳epoch；返回独立CPU推理模型，不拟合POD、不创建优化器、不改变随机状态。
- `training/joint_candidate_identity.py`校验新观测、测点/变量顺序、采样间隔、窗口/步长、父POD身份、系数/物理尺度及批量规模估计。未来候选父/新数据每段最多100000窗口；这不是硬RSS或吞吐保证。
- 普通Joint训练证据记录受现有64MiB输入字节预算约束，不额外套用候选的100000窗口限制。共享哈希函数的默认候选限额保持不变。

上述01g数值函数不是公开提交接口，单独不能证明父Run归属/冻结配方、运行资格或业务验收；01h增加指定Run读取见6.3，仍不能替代公开提交准入。
历史无证据Joint文件仍可推理，但严格候选数值检查拒绝；没有自动回填、扫描旧数据或数据库迁移。
01g批次未开放任何候选入口；01m已开放只读父前提和文件/配置预检（见6.8），当前`fine_tune=unsupported`、incremental图参数及候选提交拒绝仍不变。

### 6.2 后续实现合同：双网络继承，不是失败续训

| 对象 | 候选规划 | 与普通新训练/失败恢复的区别 |
|---|---|---|
| 来源资格 | 成功的服务内Joint父Run；原配方、单一完成阶段、原生快照/ONNX及摘要共同固定 | 外部ONNX或一份松散pt文件不算父模型；训练证据不是归属证明 |
| 网络权重 | LSTM与residual_decoder同时继承；新单隔离父文件 | 不能只继承LSTM，也不能把残差末层重新置零 |
| POD与尺度 | 冻结父POD/均值、系数均值/尺度、field_scale | 不在新数据上重新拟合；报告区分直接父与最初拟合来源 |
| 数据合同 | 冻结轴顺序、窗口、采样间隔、步长及切分比例；新实际训练观测须不同 | 换文件名/版本号或只改test不构成新训练数据；切分比例还须在服务配方层校验 |
| 优化器与目标 | 新共享Adam覆盖两个网络；物理场MSE按冻结父field_scale缩放 | 不继承父Adam/epoch/RNG；不同于普通同网格的系数损失 |
| 预算编辑 | 沿用候选入口的epochs/batch_size/lr/seed，限于Joint当前受控范围；首版仅CPU | 结构/轴/POD等不开放编辑；不能通过retry改预算 |
| 最优与更新量 | validation选最佳；parameter_update_l2相对本候选起始父权重 | 不是相对随机初始化或重试时读到的中间权重 |
| 候选自身失败恢复 | 独立schema绑定候选订单、直接父数值身份、新数据及预算；完整epoch保存两个网络、Adam和随机状态 | 只读本Run或直接重试来源；不得把普通Joint检查点当候选进度 |
| 评估与交付 | 同一固定旧/新数据比较父与子，test不参与选优；ONNX交付独立候选，不覆盖/自动发布父模型 | assessment沿既有双数据角色合同；未提供或未通过时不得宣称已通过遗忘/适应验收 |

01h已接指定父Run读取与冻结配方；01i～01p补内核/制品/Run/Worker、共用预检、订单隔离/权威核对及原子预留；01q接内部JobManager闭环，01r接配对评估，01s接专用HTTP创建/重试，01t接连续代际，01u接无进度显式重启，01v接整Run process，见6.15～6.17。下一主线SAC受控架构；Joint不静默回退训练。
不复制JavaScript或教学模型，不新增正式页面工程、业务库或另一个候选任务系统；外部团队继续等待图级能力放开后启用按钮。

### 6.3 TRAIN-01h：指定父Run读取与冻结配方（已实现）

`service/joint_parent.py::read_joint_parent(workspace, candidate_recipe)`为内部只读准备入口，返回独立CPU模型、证据、预算、父身份和原配方；不是可向用户暴露的路径上传接口。

1. workspace必须由服务提供；父ID沿用受控候选身份格式，仅选择同一jobs目录下的另一Run，不接受自身、路径穿越、链接重定向或全局搜索。
2. 读取有界status.json/order.json，要求保存的父Run为succeeded且ID与目录一致；原配方必须是固定单节点Joint。01m只读HTTP先取JobManager权威状态；未来提交仍须再次检查权威状态及订单，不能只依赖文件或既有预检。
3. 原生checkpoint和ONNX model须来自同一个、唯一成功Joint阶段；核对阶段ID/节点/运行ID/指纹、路径、大小、两个固定SHA-256和predictions端口元数据。允许服务已导入到父Run内部的恢复目录；不回退到散落pt文件或原始祖先Run路径。
4. 复用01g严格数值检查，并将轴、窗口、步长、切分比例、LSTM层/Dropout、残差层宽、显式POD阶数和完成epoch对照父原配方。预测端口还须匹配相同基底、数据来源与阶段指纹。
5. 候选只允许epochs/batch_size/lr/seed变化，保持Joint现有限额；完整图、节点、结构、数据轴/切分和metadata冻结。内部incremental目前仅四个父身份字段；assessment/候选父代际将在对应批次接通，不提前放开。
6. 读完再次核对状态、配方、阶段和文件摘要；更改、缺失、损坏、模糊多阶段立即拒绝。只核对制品引用的规范URI，不探测错误路径或远程地址；ONNX摘要一致不是重新执行其推理验收。

该检查不创建Run/优化器，不拟合或训练，不改父文件或全局RNG；数据读取/设备/候选运行资格另检。重复读取是变更检测，不是跨进程文件锁、事务或任意文件安全认证；公开预检接入时仍需既有限时子进程与提交重验。

### 6.4 TRAIN-01i：候选训练/完整epoch内核（最小CPU专项通过）

内部`training/joint_candidate.py::fit_joint_candidate`要求调用方先通过父制品/严格数值/冻结配方检查，不是外部SDK准入承诺，更不是HTTP提交接口。

- 深拷贝父LSTM及residual_decoder；POD、系数均值/尺度、物理field_scale保持父值，不重新拟合、不重新初始化残差末层。新共享Adam覆盖两网络，不继承父Adam/随机状态/epoch。
- 仅CPU；预算保持epochs≤256、batch_size≤1024、0<lr≤1、0≤seed<2**32，拒绝布尔冒充数值。沿用新实际观测、轴/窗口/采样间隔及激活量检查。
- 按冻结父field_scale计算物理场MSE；train按样本数汇总尾batch，validation选择首次最优epoch；test不参与选优。两个网络的parameter_update_l2均相对本候选起始父权重。
- `joint-candidate-epoch-v1`独立格式，绑定稳定candidate_id、完整父数值身份、候选数据摘要、预算及损失/归一化策略；保存当前/最佳双网络、共享Adam全部参数状态、历史和CPU/采样器随机状态。拒绝普通Joint/普通同网格进度以及冻结buffer变化。
- on_epoch/on_resume提供独立CPU副本，由调用方负责持久化、路径、摘要与Run归属。最终epoch恢复不再训练batch；回调实现不代表服务已能retry。新结果类型`JointCandidateFit`不伪装普通新训练制品，不能用普通保存函数把父尺度改写成新数据拟合所得。

新增测试包括最小双网络继承、精确恢复/尾batch/Dropout、序列化和再次恢复、取消/RNG隔离、父模型不变、检查点反例和参数拒绝；另补实际父双网络/数据/预算/候选ID变化及保存/转存回调中断后的恢复。获准后首轮54项通过，扩大回归271通过、1跳过、4排除；完整61项安装态结果见交付基线，不把历史普通Joint结果代替候选专项。安装验证使用独立`--joint-candidate-kernel`开关，不将新训练测试默默加入原有ordinary/fresh范围。

### 6.5 TRAIN-01j：候选最终制品与冻结来源（最小CPU专项通过）

内部`training/joint_candidate_artifact.py::save_joint_candidate`在写入前重新核对候选数据指纹、直接父数值身份、两个网络结构、全部冻结buffer及父权重相对更新量，然后严格数值校验并原子替换调用方拥有的目标文件。校验或替换失败保留原目标；服务仍须提供独立候选Run路径，不能用此函数绕过父文件所有权。

- 独立格式`joint-temporal-candidate-final-v1`仅含最终最佳模型、历史、训练证据及报告，不含Adam/未完成进度；不能用于失败续训。
- `training_evidence.source_identity`与窗口指纹表示本次候选数据，`normalization_policy=frozen_parent_pod_coefficient_and_physical_normalization`表示POD和系数/物理尺度继承。
- `frozen_parent.parent_identity`标识直接父数值状态；`pod_source_identity`、`normalization_source_identity`及`pod_fit_samples`保留最初拟合来源和样本数。后代仍使用平坦记录，不递归塞入祖先模型/证据。
- POD报告的n_snapshots核对最初拟合样本数，不再错误要求等于当前候选训练段长度；候选joint.parameter_update_l2核对相对直接父的两网络变化，不沿用父训练更新量。
- 通用`load_temporal_field_model`先检查文件大小/SHA-256，再使用受限反序列化和严格Joint候选数值校验。原生加载与CPU ONNX推理专项一致；这是受控自产文件合同，不是任意用户pt上传认证。
- 普通/候选schema和尺度证据必须匹配。没有训练证据的旧普通推理文件保留既有推理行为，不能晋升为候选；原始Joint保存/训练行为不变。

内部两代候选保存/加载已验证根拟合来源不变，但服务`read_joint_parent`仍明确只接受普通完成父制品；完整候选父配方/阶段/权威状态尚未接入，不宣称HTTP连续代际已开放。01k已补内部Run恢复和制品交付，公开准入和配对评估另接。

### 6.6 TRAIN-01k：内部候选Run持久化、直接恢复及交付

新增`service/joint_candidate_execution.py::execute_joint_candidate(context)`，供受信任服务构造的节点上下文使用。01k批次仅通过内联NodeRunnerRegistry/StageManifest验收，当时未注册生产Worker；01l的节点接入见6.7，公开候选提交仍关闭。不能由外部调用方自行构造runtime metadata越过资格检查。

1. 核对CPU、Run目录/ID、candidate_id、完整候选配方与节点信封（图/阶段/端口/参数/指纹）；复用已完成普通父Run读取及版本/摘要固定的数据加载。准备后再核对实际新训练观测。
2. 复用RunCheckpointStore原子代际保存，外层额外记录owner_run_id及binding。binding绑定稳定候选ID、完整配方和完整数据引用；文件移位、版本、原因或预算变化都不能当作同一候选重试。
3. 仅本Run进度优先，否则读取runtime明确指定的直接重试Run；禁止自身/父模型Run作为重试来源，不查全局索引、不搜索祖先。核对有界字节、摘要、外层归属/epoch以及内核的双网络、Adam、随机状态和父/数据身份。
4. 只有新的、没有既有进度的候选可从父权重开始训练。显式重试若无合法完整epoch、目录/指针缺失或存在孤立进度文件，当前内部合同拒绝，不静默重启；公开“首次epoch前失败后的显式重启”仍待独立合同，不将该产品目标删除。
5. 经内核验证后的来源进度立即转存为当前Run所有，再继续训练或交付；即使已经完成全部epoch、随后原生/导出失败，也能通过当前Run再次恢复，不重复batch。损坏的本地进度不回退到完好的来源。
6. 保存前使用保守的张量序列化估算，加载以既有128MiB限额保护；不承诺硬RSS或容量验收。检查点读取取消保持CancellationRequested语义，不改写成一般损坏错误。
7. 训练后先复查固定数据字节及父制品，随后写入并严格重载候选原生文件，再做CPU ONNX实际test窗口评估/原生一致性、模型卡和predictions端口交付。候选卡记录父训练归一化来源、Joint尺度策略、恢复epoch/来源；auto_publish=false，不自动发布业务资产。

实际验收覆盖完整连续训练对照、epoch/原生/导出受控失败、连续两次重试、最终epoch不重复更新、归属/配方/数据版本/Adam篡改、缺失/孤立文件、取消、数据/父文件变化、序列化预算及无全局/祖先查询。父原生权重来自真实最小普通训练，部分父ONNX归属夹具只验证文件摘要，不冒充父ONNX推理；新候选ONNX使用真实导出及CPU推理。具体本轮数量见交付基线。

01k结束时计划接生产Worker、候选权威预检/提交/重试，再补配对评估和服务代际；01l已推进节点Worker，余项见下，不能宣称候选HTTP全链路已完成。

### 6.7 TRAIN-01l：生产节点Worker分流与跨进程直接恢复

既有`build_production_node_runner_registry("JointTemporalField")`现在通过`execute_joint_temporal`分流候选；沿用原NodeProcessExecutionBackend、JSON请求/响应和阶段观察器，没有新增公开端点或另一套Worker。

- 配方含incremental或运行时含joint_candidate时进入候选严格检查；两者缺一或内容不一致都拒绝，不能回落为普通新训练。
- 候选节点只接受CPU/ONNX；出现普通joint_training_id、FMU/bundle请求或CUDA设备时，在父文件读取、优化和交付之前拒绝。普通Joint仍走原训练/恢复及可选FMU逻辑。
- 最小真实spawn验收：两轮候选训练后以测试目录冲突制造ONNX发布失败；第二个子进程从直接来源完整epoch恢复，再遇同类交付失败；第三个子进程只从第二Run恢复并成功交付。最终双网络、历史、更新量报告与连续内联对照一致，父文件不变。
- 缺失的直接来源、其它候选订单、损坏进度在真实子进程中失败，不重新训练或搜索已有祖先；另验启动前取消及公开图/订单仍拒绝。未验证硬崩溃、训练中跨进程取消时序、GPU、压力或生产环境。
- 测试继续使用最小自产父原生快照；父ONNX夹具仅用于归属/摘要，新候选使用真实ONNX导出与CPU推理，不将占位文件当成父模型推理验收。

这只是生产**节点执行入口**接通，不等于DefaultJobRunner已能从候选生产单构造上下文。下一批必须一起完成订单ID/配方/数据绑定的运行时构造、阶段指纹与复用隔离、JobManager权威父状态及直接retry准入、限时预检与提交重验，再更新图级能力与开放HTTP。特别不能让普通joint_training_id和候选身份同时注入，也不能复用普通阶段绕过候选验证。

### 6.8 TRAIN-01m：只读预检与前后端接入

现有两个只读接口已支持Joint，不新增任务系统；本节只表示预检已接入，不表示候选生产单已开放。

| 接口 | 检查范围 | Joint 当前结果与限制 |
|---|---|---|
| `GET /jobs/{id}/candidate-parent-validation` | 前后核对SQLite权威Run/订单与磁盘副本；检查普通/受控候选Joint配方、同一成功阶段、原生/ONNX归属、大小与摘要；候选父另核对订单执行指纹；不加载权重 | 支持模式且前提通过时conditional；不支持模式not_available；parent_eligibility仍not_fully_evaluated |
| `POST /jobs/{id}/candidates/validate` | 复用单并发槽、45秒上限的数值预检子进程；严格父双网络/POD/系数与物理尺度、冻结配方及新数据检查 | eligible仅表示本次范围通过；支持模式为conditional，创建还须重验；不创建订单/Run、不训练、不执行ONNX、不探测GPU |
| `POST /jobs/{id}/candidates` | 01s/01t专用HTTP及连续代际，详情6.14～6.15 | 普通/受理成功候选父且CPU/ONNX/模式满足时受理，不凭历史预检摘要跳过校验 |
| 含incremental的`POST /production-orders` | 不接受手工拼装Joint候选 | 仍拒绝；图级fine_tune conditional指上述专用候选入口，不是原始图生产放行 |

请求复用`IncrementalCandidateSubmit`（OpenAPI中文字段已同步）：

- `artifact`：same-grid-temporal-v1本地NPZ，含`times`与`snapshots`。ArtifactRef须有artifact_id、kind=dataset、format=npz、物化URI及`sha256:`摘要；metadata须提供非空dataset_version、contract_id及与父一致的有序point_ids/field_variables。不是把原数据库路径直接当可访问文件，也不由算法接管外部数据库。
- `epochs`：整数1～256，接口默认2；`batch_size`：整数1～1024，默认16；`lr`：0<数值≤1，默认0.0001；`seed`：整数0～2**32-1，默认42。仅检查拟用预算，不实际训练。
- `reason`：必填非空原因，最多1000字符；`device`建议显式`cpu`。省略会沿用父设备，父为CUDA时必须改为cpu；不会自动降级或启动GPU探测。
- 不允许改变父架构、POD、轴、窗口、采样间隔、步长/切分或其它配方内容；普通成功父及服务受理的成功候选父均须通过权威/文件/数值重验。
- `assessment`自01r起可选：同时提供`retention_data`和`adaptation_data`两份固定同网格ArtifactRef，合同见6.13；预检只验文件，不执行父子ONNX。此前01m的`JOINT_CANDIDATE_ASSESSMENT_UNSUPPORTED`不再使用；CNN更新策略或跨结构迁移字段仍不适用。
- `idempotency_key`可按共用请求声明提供，但预检不占用幂等键、不预留订单ID，也不产生提交许可。

典型通过响应的核心字段：

```json
{
  "eligible": true,
  "submission_status": "conditional",
  "resolved_device": "cpu",
  "assessment_status": "not_requested",
  "assessment_files": {},
  "issues": []
}
```

完整响应另含checked/pending_checks/observed_hashes。新数据记录文件摘要与实际训练观测摘要；仅换版本/文件名或只改测试段不能通过新增训练检查。数据退出时重新核对字节，结束前重读父状态/配方/固定制品；变更则拒绝。01o额外在共用预检前后核对SQLite权威Run/订单与磁盘副本。这里的重复读取是变更检测，不是事务或文件锁；未来提交仍须重新读取权威状态与订单并校验，不能缓存本结果当授权令牌。

外部后端负责物化版本固定的数据，转发请求、报告中文问题并保存参数；01s起可按6.14开放“创建Joint候选”。须同时满足eligible=true与submission_status=conditional，遇not_available/未知状态禁用；创建重新检查，不把预检当许可。真实旧/新场景阈值、来源独立性及发布审批由外部提供；配对报告见6.13，本仓库不新建正式页面/业务数据库。

实际检查覆盖真实普通CPU父Run→HTTP限时预检→仍拒绝提交、父文件/Run/订单数量不变，CPU状态/文件反例、读中变更、忙碌与超时路径。对子进程设限不是OS安全沙箱或硬RSS额度；不据此声称容量、生产安全、模型精度或完整发布通过。

### 6.9 TRAIN-01n：内部订单运行时与阶段缓存隔离

在既有Worker之上增加内部 `DefaultJobRunner._run_joint_candidate_order(ctx)`，复用 `joint_candidate_runtime` 准备及通用节点/Run交付。不增加公开端点或用户可传的放行标志。公开 `DefaultJobRunner.__call__`、图编译和HTTP仍拒绝Joint候选；本入口只供后续权威准入完成后接线，不能作为外部SDK直接调用。

- 纯订单身份准备校验固定Joint候选图、受控订单ID、CPU/ONNX、runtime_policy、唯一training_data和版本/摘要固定的same-grid数据引用；拒绝fresh、configuration_source和其它绑定。内部首版不做ONNX简化/FMU检查，delivery_options的两个开关只允许false。外部入口默认值的规范化仍须在提交批次处理，不静默忽略用户请求。
- 阶段指纹同时包含候选合同版本、稳定订单ID和完整订单摘要（含配方、父身份、原因、数据URI/版本/metadata及交付选项）。重试Run ID不参与稳定订单指纹；其它订单即使网络同形状也不能复用进度。运行时不注入普通joint_training_id。
- Run目录/输出路径必须属于当前工作区，模型父不能等于自身。显式恢复来源只能有一个，必须是同级目录的直接失败Run，保存的完整order.json须一致；任何来源缺失/歧义/跨订单/模型父冒充重试均拒绝，不搜索祖先。stage_restore_sources如提供必须与直接来源一致，但不用于完成阶段导入。
- Joint候选完成阶段标记cache_reusable=false，跳过本地、来源与全局阶段缓存；每次都进入节点检查父状态/制品、新数据与自身或直接来源的完整epoch。最终epoch恢复只交付，不重复Adam更新。代价是重新校验、重导出；这是有意的保守策略，不承诺零IO的阶段复用。
- 交付收尾沿用既有model_contract，候选仅声明ONNX，不继承普通Joint可选FMU。文件齐全或内部运行成功不是业务发布批准；内部适配不写JobManager权威终态。

最小CPU检查包括订单字段指纹隔离、真实spawn传输、交付失败后两次直接恢复、最终epoch不再更新、同Run再入从自身恢复、已有成功阶段时父状态变化仍拒绝；普通Joint及通用阶段回归另验。父原生文件由最小普通训练生成，部分父ONNX夹具仅验证归属/摘要；新候选实际ONNX导出/CPU推理，不能用占位父文件宣称配对评估已完成。

保存的失败状态/order.json检查只是文件层补充，不替代JobManager权威事务或HTTP提交重验。下一步仍为权威父/订单/直接retry准入、候选HTTP提交、无epoch失败后的显式重启合同，再补配对评估/连续代际。前后端继续仅开放6.8的“校验配置”，`not_available`时不得开放提交；本批不要求外部新增数据库表或页面工程。

### 6.10 TRAIN-01o：权威父/订单观察与重试文件门禁

01n的文件层检查现增加服务层权威观察，复用既有SQLite内部订单/Run存储，不新建业务数据库、不迁移数据、不开放候选提交。

- `ProductionOrderRepository.get_run_with_order`用一条SQL读取Run及其不可变订单，核对JSON身份与数据库主键；缺失订单不从磁盘重建。它是一次一致观察，不是跨文件事务或任务预留。
- 6.8两个Joint只读接口在检查前后复核：权威父必须成功，普通Joint配方合法，完整order.json与数据库一致；status.json的身份、状态、设备和交付选项一致。返回前若观察变化、记录缺失或文件被替换则拒绝，不保留eligible=true或可用摘要。其它模型仍走既有检查。
- 内部`JobManager._inspect_joint_candidate_retry`只观察明确的直接失败Run；检查其权威订单/磁盘副本、CPU/交付选项、父权威状态、冻结配方与固定制品摘要，绑定候选完整订单生成阶段指纹。只检查该Run的完整epoch指针/文件，不搜索祖先或全局缓存；拒绝损坏、跨身份、batch进度及超预算epoch。
- 检查结束再次读取父制品摘要和父/来源权威观察。文件结果为`checkpoint_status=files_verified`，但`checkpoint_eligibility=not_fully_evaluated`及`submission_status=not_available`；没有加载pt，不能证明张量、owner_run_id、Adam或RNG可恢复。Worker的数值/数据重验继续保留。本内部方法不是外部SDK/API承诺。
- 公开`POST /jobs/{id}/retry/validate`与`POST /jobs/{id}/retry`明确阻止内部Joint候选失败记录绕过关闭的准入；在幂等重放/预留及入队之前拒绝。普通Joint失败重试与其它模型行为不变。没有完整epoch的候选仍不静默从头训练，显式重启合同待开发。

| 错误码 | 当前出口 | 外部团队处理 |
|---|---|---|
| `JOINT_PARENT_AUTHORITY_INVALID` | 两个预检HTTP 200报告内：eligible=false、submission_status=not_available、issues中文说明 | 显示“父任务记录不一致或已变化”，检查服务记录后重新预检；不自行修改算法SQLite/文件来修复 |
| `JOINT_CANDIDATE_NOT_AVAILABLE` | retry/validate返回未通过；retry返回HTTP 409且无新Run | 保持Joint候选提交/重试入口禁用；不得改调普通生产单绕过 |
| `JOINT_CANDIDATE_RETRY_INVALID` | 内部文件检查异常，不是新增公开端点 | 用于后续服务准入接线；前端当前不调用内部方法 |

本批验收：只读临时夹具验证不加载权重/构造优化器/入队，不改父与来源文件/订单/Run；缺失订单、状态分歧、伪装配方、检查期间变更及损坏进度均拒绝。最小CPU回归与安装态结果另见交付基线；文件专项使用非数值断点夹具，不冒充恢复训练证明。

下一步：在既有订单/重试预留事务中绑定权威观察，接HTTP提交时的数值/数据重验、受理与执行入口，再补配对评估和服务代际。公开开放前须连同图能力、幂等、取消、状态及交付一起验收；前后复核不保证检查结束后的文件永不改变，也不提供授权令牌。

### 6.11 TRAIN-01p：带权威观察比对的原子预留基础

复用`ProductionOrderRepository`与现有两张表，无Schema迁移、无另建数据库。以下方法属于算法内部持久化，不是外部SDK或新增HTTP端点；01p结束时尚未接Joint JobManager，01q已完成的内部接线见6.12。

1. `reserve(..., authority_observations=...)`在`BEGIN IMMEDIATE`事务内比对父等Run及完整订单，再登记新订单和pending Run。显式使用保护时必须传非空观察与初始Run；观察缺失、重复、发生变化即拒绝。比对和写入之间不能由另一SQLite写者修改记录。
2. 幂等重放仍先核对权威观察；保护模式拒绝首次Run缺失或被改绑的订单，不从JSON恢复、不自动修复。未传保护参数的既有订单调用保持原行为。
3. `reserve_retry`在同一事务内核对失败直接来源、其不可变订单及附加父观察，登记新pending Run。要求同单、同设备/交付选项、明确直接source、保留root、attempt递增；不会新建另一订单或更新来源任务。
4. 重试ID沿用现有“来源Run + 幂等键”的确定性算法；请求摘要仍绑定来源与reason。同键不同请求拒绝；同请求返回已有Run的**当前状态**，不覆盖为pending，不覆盖结果，也不派发第二次。无键的ID冲突拒绝，不猜测为重放。连续重试每次绑定直接失败Run，不跳回祖先。
5. 比对失败或Run插入后发生异常，事务全部回滚，不留下半登记记录或消耗新订单的幂等键。对比失败使用内部`AuthorityChangedError`（`OrderConflictError`子类）；尚不新增对外错误码映射。

测试使用小型临时SQLite和两个独立仓储连接，覆盖并发只登记一次、比对后写锁、失败回滚/重发、来源/父变更、缺失订单、身份/设备/谱系冲突、重试终态重放及直接连续重试。不执行模型训练、GPU或容量压力；通过不代表候选CPU/HTTP全链路已验收。

下一步接线须遵守：读取权威记录→文件/数值预检→核对同一观察→事务预留→复用现有派发及失败落状态→执行时再次验证父/数据/检查点。文件IO和数值加载不在数据库写锁内；SQLite事务不能锁住制品文件，也不是外部提交许可。派发中断/进程重启处理及公开候选HTTP需专项验证后才能开放。外部前后端当前请求和页面门禁不变，无需迁移业务数据库。

### 6.12 TRAIN-01q：内部 JobManager 受理、派发与直接重试

`JobManager._submit_joint_candidate_order`与`_retry_joint_candidate_order`为内部接线入口，由`joint_candidate_lifecycle`集中处理，复用既有仓储、线程池、取消、Run终态、Runner和节点Worker。它们不是对外SDK合同，不接受前端传入“已预检通过”报告，也不是公开接口放行开关。

| 阶段 | 已实现行为 | 边界 |
|---|---|---|
| 准备 | 固定CPU/ONNX订单，权威普通成功父、冻结配方/双制品摘要；按本订单预算与固定数据引用重新调用共用45秒单并发数值预检 | 不能复用外部缓存报告；公开预检仍返回not_available |
| 预留 | 数值预检后复核同一权威观察，在数据库写事务中比对并登记订单/Run；重试绑定直接失败来源与父观察 | 文件/权重加载不在数据库写锁内；不把文件快照当数据库权威 |
| 派发 | Run内部记录joint-candidate-lifecycle-v1标记，使用原_enqueue_run(reserved=True) | 标记不从生产单请求复制；只支持thread模式JobManager和DefaultJobRunner，默认节点仍spawn，不支持整Run process模式或任意自定义JobRunner |
| 执行 | 核对当前running Run/不可变订单/父状态，重试再查直接来源及完整epoch文件；原Worker重验实际数据、父数值及断点owner/Adam/RNG | 完成阶段不跳过；执行结束还复核权威父/来源/当前记录，变化不得记成功；不是文件系统事务 |
| 幂等 | 重复请求重新检查前提后返回已登记Run当前状态，不重复派发，不覆盖终态 | 父/数据前提已失效时可拒绝重放；同键不同retry原因冲突；不提供自动修复 |
| 失败/重启 | 派发或建目录失败持久化failed；提交事务后、写目录前中断，重启沿用原孤儿恢复标failed，不自动训练 | 本次已测受控SystemExit，不是操作系统硬崩溃实验；无epoch时不回退、不搜祖先，显式重启仍待 |
| 取消/恢复 | 已登记队列任务可取消；失败且有完整epoch可同单直接retry、retry-of-retry；最终epoch只重新交付 | 不通过retry改预算；本批新取消测试仅覆盖队列阶段，训练中硬终止时序另验 |

新内部预检失败使用`JOINT_CANDIDATE_PREFLIGHT_FAILED`，无订单或Run写入；目前不新增公开HTTP错误码映射。原候选/生产单公开入口仍拒绝，公开retry仍为`JOINT_CANDIDATE_NOT_AVAILABLE`，图能力和submission_status不变。

本批最小CPU验收覆盖真实数值预检子进程、JobManager→节点spawn→候选ONNX、受控交付失败后的两次直接恢复（最终epoch禁止Adam.step）、单次派发、队列取消、派发/目录失败、提交后中断重启、预留前后与执行期间权威变化、新数据登记后被改写。父原生文件来自最小训练，部分父ONNX仅为归属/摘要夹具；新候选ONNX真实导出/推理，不作为父子配对评估证据。

下一步：补公开HTTP候选请求构造、交付选项规范化与错误映射，以及父子配对评估合同/报告，联合验收后再开放候选能力；之后候选父代际、无epoch显式重启及整Run process模式另批。前后端当前仍只能校验Joint候选，不得调用内部方法或编辑内部标记，不要求外部迁移数据库/新增页面工程。

### 6.13 TRAIN-01r：固定同网格父子配对评估

候选新增可选`assessment`，其两项必须同时提供；省略保留原训练行为，也不声称检查过旧场景退化。

| 字段 | 中文含义与算法侧要求 | 外部团队责任 |
|---|---|---|
| retention_data | 旧场景保留能力评估集；same-grid-temporal-v1 NPZ引用 | 固定旧场景版本，不拿训练成绩代替 |
| adaptation_data | 新场景适应能力评估集；同一NPZ合同 | 固定新场景版本与独立测试来源 |
| 两份引用的metadata | contract_id、非空dataset_version、有序point_ids/field_variables，轴与父完全一致 | 物化算法可读文件并传真实SHA-256；单位/来源/业务含义由数据方负责 |
| 数据内容 | times/snapshots按父窗口、步长、切分解释；采样间隔与父相符，仅test目标计分 | 避免训练/验证/测试来源泄漏；算法不证明来源独立 |

`POST /jobs/{id}/candidates/validate`接受这两份引用。文件/版本/摘要/有序轴/时间窗口通过后返回`assessment_status=files_validated`及各角色`artifact_id/checksum/test_samples/sample_unit=next_field_target`；`submission_status`仍为`not_available`。只有文件检查，不执行ONNX、不创建Run，不把本报告当提交令牌。缺失角色/轴/版本等配置错误返回`CANDIDATE_CONFIGURATION_INVALID`；文件摘要/内容/采样间隔问题按角色返回`CANDIDATE_RETENTION_DATA_INVALID`或`CANDIDATE_ADAPTATION_DATA_INVALID`，超窗口元素预算返回`CANDIDATE_ASSESSMENT_INVALID`。

内部执行复用`compare_temporal_models`：从父已完成且归属匹配的同一阶段读取原生快照和ONNX（支持restored阶段位置，不回退散落文件），评估前后复核固定父；CPU执行父子真实ONNX。每次输入真实观测历史，比较下一时刻物理场，不是递归滚动预测。保留父POD/系数及物理场尺度，不重拟合；重叠历史仍按唯一目标计数。每批最多64个目标且输入元素不超过262144，ONNX读取上限128MiB；这不是硬RSS或生产容量保证。

结果写入`summary.candidate_assessment`及模型卡`evaluation.candidate_assessment`，包含双方模型SHA-256、父数值身份/基底/归一化策略、每个数据集版本与实际内容指纹、test目标数、各变量MSE/RMSE/MAE、POD投影与持久预测基线，以及RMSE增量/增益/相对变化和observed_regression。父RMSE为0时相对变化为null；退化观察不等于统计显著性结论。

报告始终`status=review_required`；`used_for_training_or_selection=false`、`recursive_rollout_assessed=false`、`source_independence_verified=false`、`production_approved=false`、`auto_publish=false`。算法不设置业务批准阈值，不改变最佳epoch，不覆盖父模型。旧/新场景数据不能因名称不同就视为独立。

评估是必需交付的一部分（仅当请求提供assessment）：失败不返回成功模型卡，Run落failed，已有完整epoch保留。重试仍是同单直接来源，assessment引用/版本也绑定订单及断点身份；已到最终epoch只重做交付/评估，不执行Adam.step。不能通过改评估数据后沿用原订单/进度绕过身份绑定。

本批最小CPU测试使用真实Joint父ONNX与候选ONNX，覆盖相同模型零差、原生指标对照、恢复阶段路径、只读预检、读中篡改、评估失败→直接epoch重试、默认节点spawn和报告落盘。实际计数见交付基线；mock仅用于失败注入，不冒充真实评估。

下一步为公开HTTP创建/重试请求构造、交付选项规范化与错误映射，结合现有内部闭环验收后再开放图/能力门禁。候选父代际、无epoch显式重启和整Run process模式另批。前后端当前只需支持两类数据引用与中文预检问题展示；仍禁用Joint候选提交，不调用私有方法，不要求外部数据库迁移。

### 6.14 TRAIN-01s：受控候选HTTP创建与直接重试

01s以本节替代01q/01r的公开提交待办；没有放开任意图，也没有改变训练损失、预算或优化器。`joint_candidate_api`仅负责HTTP请求到现有lifecycle的适配；权威观察、限时数值预检、事务预留、Worker与最终epoch恢复复用原实现。

| 操作 | 请求与返回 | 必须满足的条件 |
|---|---|---|
| 父前提检查 | GET /jobs/{parent}/candidate-parent-validation | 普通成功父或01t受理成功候选父、权威记录与文件一致；不加载张量 |
| 候选配置预检 | POST /jobs/{parent}/candidates/validate | IncrementalCandidateSubmit，检查父权重/实际新观测/可选评估文件，不训练 |
| 创建候选 | POST /jobs/{parent}/candidates → 202 ProductionOrderRef | CPU、thread任务管理器+DefaultJobRunner；节点可spawn；内部重新执行数值预检，不能提交预检报告当令牌 |
| 重试前提检查 | POST /jobs/{failed}/retry/validate → 200 RetryValidation | 同单直接失败来源、受理标记、权威父/订单及完整epoch文件；无写入、无pt张量反序列化，checkpoint_eligibility=not_fully_evaluated仍待数值恢复 |
| 原样重试 | POST /jobs/{failed}/retry → 202 JobRetryRef | body仅reason/idempotency_key，受理时重新数值预检/事务登记；Worker校验Adam/RNG；完成epoch恢复后只交付不重复优化 |

父/候选预检只有在受支持服务模式且检查通过时返回`submission_status=conditional`；不支持模式仍not_available。图级fine_tune conditional只是路径声明，不知道真实父或当前服务模式，不能单靠它启用提交。独立预检报告/内部SDK检查仍可保持not_available，只有HTTP适配结合当前服务判定条件能力。

创建请求示例（ArtifactRef替换为真实物化文件；不能照抄占位摘要）：

```json
{
  "artifact": {
    "artifact_id": "joint-new-observations-v2",
    "kind": "dataset",
    "format": "npz",
    "uri": "file:///D:/algorithm-data/joint-v2.npz",
    "checksum": "sha256:<文件实际64位摘要>",
    "metadata": {
      "contract_id": "same-grid-temporal-v1",
      "dataset_version": "v2",
      "point_ids": ["a", "b", "c"],
      "field_variables": ["pressure"]
    }
  },
  "reason": "新增工况观测，冻结父架构与POD",
  "device": "cpu",
  "epochs": 2,
  "batch_size": 7,
  "lr": 0.0001,
  "seed": 42,
  "idempotency_key": "joint-candidate-request-001"
}
```

可另传6.13定义的assessment两角色。device省略沿用父设备；父为CUDA时必须显式cpu，不探测GPU、不自动降级。服务从权威父生成冻结配方、原生/ONNX摘要、一个新生产单和Run，自动固定`requested_delivery_format=onnx`、`initialization_policy=runtime_policy`及两个交付选项`onnx_simplify=false/fmu_readiness_check=false`；不继承普通Joint的FMU能力。请求不支持delivery_options、运行时标记、任意父文件路径、CNN更新/迁移字段；也不能手写incremental生产单绕过该入口。

使用同一幂等键和相同请求重放返回原订单当前Run，不重复训练；改变原因/参数/数据等则ORDER_CONFLICT。即使重放，仍校验父/数据和当前受理条件；父或文件变化后不能把旧幂等键当豁免。队列取消后重放返回canceled，不自动重新训练；失败/取消制品继续遵守原下载门禁。

| HTTP/错误码 | 含义与外部处理 |
|---|---|
| 404 JOB_NOT_FOUND | 任务不存在；刷新真实任务ID |
| 422 COMPUTE_DEVICE_UNSUPPORTED | Joint候选仅CPU，显式cpu或保留任务不提交 |
| 422 请求字段校验 / CANDIDATE_CONFIGURATION_INVALID | 拒绝额外运行时/交付字段、非法预算或CNN专属策略 |
| 422 CANDIDATE_PARENT_UNSUPPORTED | 不支持的Joint配方或缺受理身份的候选父；不自动回退祖先 |
| 409 JOINT_CANDIDATE_NOT_AVAILABLE | 当前任务管理模式或runner不受支持；不可绕过 |
| 409 JOINT_CANDIDATE_ADMISSION_INVALID / JOINT_PARENT_AUTHORITY_INVALID | 权威订单/状态/父制品不一致、不可读或受理期间变化；先检查服务记录 |
| 409 JOINT_CANDIDATE_PREFLIGHT_FAILED | 本次实际数值/数据预检失败；可重做只读validate查看具体中文问题，不登记新训练 |
| 409 ORDER_CONFLICT / JOB_RETRY_CONFLICT | 创建或重试幂等冲突，不能悄悄换键绕过 |
| 409 JOB_NOT_RETRYABLE / JOINT_CANDIDATE_RETRY_INVALID | 来源非failed、未受理或缺失/损坏/身份不符的直接epoch；不搜索祖先，不从头执行 |
| 409 JOINT_CANDIDATE_REQUEST_FAILED | 派发运行异常；可能已有持久化failed Run，用原幂等请求查询，不能自动换键重训；文件/数据库IO异常也可能返回ADMISSION_INVALID/RETRY_INVALID |

预检端点的问题通常在200响应的eligible/issues中，提交端点用上述HTTP错误；都不回显原生张量、文件路径或数据库异常。不能把HTTP 202当训练成功；继续查GET /jobs/{id}、事件和模型卡，成功后才下载。若登记后派发失败，失败记录保留，同键重放可返回202/failed；没完整epoch时不能重试训练，须由用户明确选择后续方案。

验证边界：本批最小CPU真实普通父HTTP→候选默认节点spawn→评估/ONNX；默认spawn终态失败→HTTP直接epoch恢复；内联节点交付故障注入并禁止最终epoch Adam.step；并发相同请求仅一次派发、队列取消/重放、错误/模式/字段反例。实际计数及安装态结果见基线。没有生产部署、GPU/压力或真实业务阈值验收。

下一步：候选父代际的数值/谱系证据和权威资格，以及连续两代CPU验证；无epoch显式重启、整Run process模式单列后续。外部后端维护物化数据与业务库存储，前端展示条件能力/评估待审/失败恢复范围；本仓库不实现正式页面、业务权限、数据库迁移或资产自动发布。

### 6.15 TRAIN-01t：成功候选父的连续代际

本节完成6.14的候选父代际待办，不改变请求字段、训练损失或默认预算。

`普通父 P0 → 候选 C1 → 候选 C2`：创建C2仍调用`POST /jobs/{C1成功Run的id}/candidates`，传新数据及新幂等键。路径不是P0，也不是C1的订单ID。C1若经重试成功，指定成功重试Run的id；失败或取消Run不能当模型父。

| 层次/字段 | 含义与来源 | 外部展示/处理 |
|---|---|---|
| 双网络权重 | LSTM和residual_decoder来自直接父C1的最终快照 | “继承直接父模型”；不从P0重新初始化 |
| POD和系数/物理尺度 | 沿代际冻结，不重新拟合；training_evidence.frozen_parent保留最初拟合来源和POD样本数 | 与本次数据来源分列，不标成“用新增数据拟合POD” |
| parent_job_id / parent_identity | 指定直接父Run及其完整数值身份；包含两个网络和所有冻结buffer | 保存成功Run引用；不是祖先检索规则 |
| candidate_dataset_fingerprint | 本次候选实际观测/切分摘要 | 必须与直接父实际训练观测不同；改名/版本/仅测试段变化不够 |
| parent_dataset_fingerprint | 直接父自身训练数据摘要 | 不拿最初POD来源代替直接父数据来判断“新增” |
| assessment.parent_job_id / parent_model_sha256 | 本次评估实际比较的直接父Run及ONNX SHA-256 | 展示配对对象；不是与全部祖先或最初P0比较 |
| 新优化器 / 自身retry | 每代新建共享Adam；仅自身失败Run的完整epoch可恢复其Adam/RNG | 不把继承权重标成“续训父优化器” |

服务检查集中在`joint_parent_contract`和`read_joint_parent`：权威Run/订单与磁盘副本一致；候选父必须具有服务写入的内部受理标记、成功状态及CPU/ONNX受控订单；同一完成阶段的执行指纹必须匹配该订单和数据绑定；最终快照Schema须与普通/候选配方类型匹配；阶段candidate_id、incremental身份/摘要/评估引用与订单、原生数值证据一致。预检子进程收到的是服务端父身份，不允许外部传递内部标记。

只读取指定直接父，不递归打开P0或其它祖先目录。根拟合来源保存在直接父严格快照的扁平证据中；这是服务自身产物的来源记录，不是上传模型认证、全谱系防篡改证明或自动删除祖先的许可。真实来源独立性、跨多代遗忘/精度阈值、业务谱系展示和制品保留仍由相应外部流程审核。算法只保证本次数据不同于直接父，不承诺与所有祖先无重复。

验收包括：真实最小CPU第一代及第二代默认节点spawn；第二代终态故障后专用HTTP完整epoch重试；最终状态与同预算直接父继承内核逐张量/历史一致；根拟合来源保持、当前数据来源变化；直接父ONNX配对评估；测试祖先目录临时隔离后链路仍成功；父文件不变。反例覆盖缺受理标记、磁盘/权威差异、失败/取消父、阶段指纹及谱系篡改；实际计数和包外验证以当前基线为准。

下一步：无epoch失败的显式重启合同和实现，保留原样retry的严格语义；整Run process另批。CPU/ONNX、thread+DefaultJobRunner、冻结架构、限时预检及提交重验、原子幂等登记、不自动发布等限制保持。没有开放GPU/FMU候选、任意图或跨结构继承。

### 6.16 TRAIN-01u：无进度初始失败Run的显式重启

本节完成6.15的无epoch显式重启待办。`retry`行为不变；只有用户明确选择，才调用新的restart入口。

| 操作 | 订单/Run | 初始化与数据 | 适用范围 |
|---|---|---|---|
| POST /jobs/{failed}/retry | 同一订单，新Run，attempt递增 | 恢复自身直接失败Run完整epoch的双网络/Adam/RNG | 有合法完整epoch；缺失/损坏不能静默重开 |
| POST /jobs/{failed}/restart | 新订单、新初始Run，attempt=1，source_job_id为空 | 原订单固定模型父权重、新共享Adam，从第1轮开始；POD/尺度仍冻结 | 服务受理的初始候选Run失败，且观察不到进度残留/完成阶段/交付制品；不是任意失败都可用 |
| POST /jobs/{successful}/retrain | 原有fresh配置重训合同 | 按普通训练规则重新初始化/拟合 | 不借restart调整结构、数据或预算 |

请求（预检与提交使用相同请求体）：

```json
{
  "mode": "from_parent",
  "reason": "已排除派发故障，明确从原固定父权重重新开始",
  "idempotency_key": "joint-restart-001"
}
```

1. `POST /jobs/{failed}/restart/validate` → 200：只读观察权威源Run/订单、无进度文件、父制品前提和幂等；不加载张量、不运行ONNX、不预留订单。`eligible=true`不保证数值/新训练成功；`pending_checks`明确父数值、数据、容量、质量尚待检查。
2. `POST /jobs/{failed}/restart` → 202：重新限时校验固定父和数据，原子核对源失败Run与父权威记录，登记新订单/Run。仅更换order_id，原recipe、数据绑定/版本/摘要、模型父、seed/预算、assessment和交付选项全部保留。mode/reason/idempotency_key必填且拒绝空白/额外参数。
3. 返回`JobRestartRef`：job_id、order_id、status、restart、idempotent_replay。继续查询任务/SSE；202不是成功。新Run的`restart.source_job_id`为审计来源，顶层`source_job_id`为空，不被传成检查点恢复来源。
4. `GET /jobs/{id}`的restart，以及完成summary.restart和card.model_contract.restart记录mode、source_job_id、source_order_id、reason；已知Run引用扫描能识别`/restart/source_job_id`，但不授予删除权限。新Run自身若在完整epoch后失败，用`/retry`恢复；该retry保留restart审计来源，但恢复来源是新订单自己的直接失败Run。

无进度观察采用保守范围：`checkpoints/in_progress`必须不存在或为空；任何指针、`.pt`、临时/未知条目均阻断；不能有根card、最终ONNX或成功阶段；无法读取、重定向/链接、畸形或超单节点范围的阶段记录也阻断。仅服务受理的初始失败Run（attempt=1、root为自身、无retry来源）适用，不接受成功、取消、运行中、普通非候选模型或retry Run。之前显式restart产生的新初始Run若再次无进度失败，可由用户另作一次明确选择。

此检查仅观察当前文件，不证明历史上从未生成或被人为删除过进度；禁止为通过检查而清理检查点。原始失败记录和目录保留，不复制来源检查点/阶段、不寻找祖先。存在损坏进度时应诊断修复，不能改用restart来掩盖。残留孤立checkpoint也保守阻断，不自动删除。

幂等键按“来源Run＋restart操作”隔离，与候选创建/retry的键不混用；同键同请求只登记/派发一次，改reason则409 `JOB_RESTART_CONFLICT`。重放始终返回最初restart Run，而不是该订单的后续retry；它可能仍显示failed/canceled，外部不能因此自动再次重启。队列取消后同键重放只返回canceled。派发失败可能已登记failed，返回409 `JOINT_RESTART_REQUEST_FAILED`，用相同请求查询。预检不消耗键。不同键属于新的显式操作，不可自动换键。

| 错误码 | 处理 |
|---|---|
| JOINT_RESTART_INVALID | 源状态/身份/文件/订单不满足范围，保留原记录后检查 |
| JOINT_RESTART_PROGRESS_PRESENT | 观察到残留进度、完成阶段或交付；检查retry资格，不删除文件绕过 |
| JOINT_CANDIDATE_NOT_AVAILABLE | 当前模式不支持；保持CPU/ONNX及thread+DefaultJobRunner限制 |
| JOINT_CANDIDATE_PREFLIGHT_FAILED | 固定父数值或原数据复核失败；不登记新Run |
| JOINT_PARENT_AUTHORITY_INVALID | 预检到事务间源/父权威变化；重新检查 |
| JOB_RESTART_CONFLICT | 同键不同请求，核对原请求 |
| JOINT_RESTART_REQUEST_FAILED | 派发异常，可能已留failed Run；同键查询 |

创建错误以上述409返回；请求字段错误422，不存在任务404。预检的业务阻断在200响应issues内。内部Run/订单错误不回显路径；训练日志和最终业务精度仍按原合同审核。源记录与无进度文件在执行前后复核，数据库事务不能锁住所有文件；不是针对拥有服务目录写权限者的防篡改沙箱。

本批最小CPU验收包括默认节点spawn重启、自己的最终epoch失败→HTTP恢复、同键冲突/并发单次派发/取消/派发失败重放、源/父事务变化无半张订单，以及登记后出现进度阻止执行；准确计数见基线。下一步整Run process隔离的权威复核/取消/超时/终态合同与受控验收；GPU/压力/生产部署及真实业务阈值不在本批范围。

### 6.17 TRAIN-01v：候选整 Run 进程隔离

本节更新6.12～6.16历史批次的thread限制，其余训练/父子/恢复/重启约束保持不变。服务配置`execution_mode=process`且已创建spawn上下文时，DefaultJobRunner可执行候选创建、同单直接epoch retry以及无进度显式restart；仍仅CPU/ONNX。外部请求不增加execution_mode、内部受理标记或进程调度字段，不能自行指定子进程执行入口。

| 阶段 | 主进程职责 | 隔离子进程职责 |
|---|---|---|
| 受理 | 限时数值预检、源/父权威观察、SQLite原子预留、幂等和排队 | 不登记订单或Run |
| 执行前 | 复核当前运行Run、不可变订单、直接父、retry/restart来源 | 通过`mode=ro`连接读取现有SQLite/WAL，重新核对同一合同及磁盘副本；不初始化Schema、不写控制面 |
| 算法运行 | 既有进程监督器传递取消，执行配置的超时/取消宽限和进程树清理 | 既有候选算法及节点Worker；保留节点spawn，检查点和制品写入本Run目录 |
| 返回与终态 | 复核来源及权威记录，验收并持久化终态；成功后清理本Run暂存进度 | 返回既有有界JSON结果；不将Run直接改成成功，不批准发布 |

取消保留子进程返回的具体安全点；取消与普通错误竞争时主进程取消信号优先，不把canceling权威误报成训练失败。超过取消宽限时复用进程树终止；硬超时为failed并记录`process_run_timeout`。失败/取消制品不得下载；隔离运行失败、超时或取消按原规则隔离最终制品，完整epoch检查点仍按既有恢复规则核对，绝不自动从头训练。

只读SQLite是职责隔离，不是对恶意代码的安全沙箱，也不锁住模型文件。默认进程树清理支持既有Windows Job Object/回退和POSIX路径；本批实际验证仅Windows/Python3.8，小CPU真实链路与测试自有进程树故障，不宣称Linux、GPU、压力、生产硬崩溃或业务精度通过。`run_timeout_seconds`覆盖整Run子进程启动及执行，不覆盖此前的受理预检；配置应保留冷启动/导出耗时。

外部团队继续使用现有候选/重试/重启、状态、事件及下载接口；具体可提交性以预检`submission_status`及提交重验为准。未配置的process上下文和非DefaultJobRunner仍返回`JOINT_CANDIDATE_NOT_AVAILABLE`，不通过修改请求绕过。下一主线ARCH-05受控SAC结构定义与只读规划；GPU/FMU候选、batch及真实数据验收继续保留在TRAIN-01/ENV-01/DATA-01。
