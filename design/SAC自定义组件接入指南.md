# SAC 自定义组件接入指南

2026-12-06 D157：原持久监督范围仍限已登记的直接进程。预置SAC候选真实诊断已发现两层后代存活但retry预检合格，自定义候选共用此执行路径，不能据旧通过数宣称整树停止。新增版本化树监督及旧失败来源拒绝合同待确认，未修改运行实现；见[当前风险和方案](SAC候选训练接入规划.md#当前开放缺口linux后代停止证明d1572026-12-06)。

2026-12-06 D155：新预置/自定义SAC候选登记持久启动/停止并绑定恢复事务；直接来源和全恢复祖先必须有可验证的原记录。旧无记录、损坏或旧进程未停止均409拒绝，不补造、不静默重训。合法完整进度恢复保持2回合与7次更新；本批Linux93个不同用例通过（新增真实HTTP16）。节点已结束后的服务退出与训练中父退出是不同窗口，后者及受管会话仍待；详见[恢复边界](SAC候选训练接入规划.md)。

2026-12-06 D154：预置与自定义SAC候选的重试不再绕过服务重启拒绝规则；直接来源或恢复祖先停止不可证实时，预检不合格、实际retry返回409/`RECOVERY_STOP_UNVERIFIED`。排队后变化在执行前拒绝，新HTTP8项通过；原受影响回归70项通过（本批Linux共78不同用例）。此批只补负向拒绝，完整持久启动/停止凭据及恢复事务仍待；前端禁止自动降级fresh或更换幂等键重训。见[恢复示例](SAC候选训练接入规划.md)。

2026-12-06 D153：预置/自定义SAC候选实际提交与重试已补维护读取检查，排队后变化在训练前拒绝，检查点清单/载荷读前读后复核；Linux22新HTTP＋95原回归共117不同用例通过。训练行为/结构不改，不代表子进程连续保护、完整维护资格或服务退出恢复验收。后续优先核实特殊重试停止凭据；详见[当前候选边界](SAC候选训练接入规划.md)。D151 Windows11项补验通过，旧待定记录原样保留。

2026-12-06 D152：自定义与预置SAC的父/候选预检已检查维护来源及原/新环境，数值观察和运行环境探测后重验。200响应仍须看`eligible`、`issues`和`submission_status`；受保护目录不可借预检获得提交资格。Linux选定34项通过；实际提交/重试维护协调仍待，预检不训练、不改架构或权重，详见[候选接入边界](SAC候选训练接入规划.md)。D151 Windows新增原进程仍待终态，不属于已通过资格。

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

**2026-11-24 S3范围更新：**仅预置SAC的模拟环境NPZ已接入S3，新训练/fresh重训/完整episode严格恢复有Windows/Linux、真实MinIO及HTTP证据；见[S3指南](S3生产输入接入指南.md)。本指南的自定义SAC结构能力仍适用于既有本地数据路径，不能由预置S3验收推断自定义S3已开放；本批另用合法自定义结构验证S3准入明确拒绝。真实控制策略安全和生产批准由外部团队负责。

当前候选核对（CLOSE238，2026-11-11）：**冻结候选仍为CLOSE192**。SAC原12文件105项CPU用例双平台通过，覆盖预置/自定义、fresh、候选父链、完整回合/步、warmup/稀疏尾步/安全终止及交付恢复；每次最多2回合×4步微型模拟，不是真实设备探索或安全认证。实际FMU用例未运行。 本轮不扩大接口或执行准入，不安装部署。下方旧候选与通过数均为历史，不授当前完整版本资格；WIN01待审，当前证据和未完成项见[演进计划首节](算法服务演进计划.md)。

若SAC被用作CNN训练控制策略，还必须满足算法服务端维护者的可信资格清单及固定策略版本/摘要约束；前后端只能引用，不能自行声明合格。该约束不是通用SAC或真实设备安全认证，外部业务批准也不能代替服务端资格校验。

## 逐层Shape接入（2026-10-24）

`POST /model-architectures/infer-shapes`已接入预置及保存自定义SAC。必须显式选`mode=policy`（真实确定性策略调用）或`networks`（Actor、双Critic、双目标网络和温度的独立调用清单）；SAC没有通用forward。parameters传hidden或完整component_definition，互斥；task_dimensions显式传state_dim/action_dim各1～16，可选batch=B。不读环境或训练，不改变已有恢复与资格规则。

前端按call_group分区，不能把networks全部串联；policy持有并执行双头，但只有均值头影响最终动作。parameter_summary区分优化器/目标网络/策略模块/确定性路径，分项重叠不得相加。字段范围、逐层映射、curl及前后端/数据职责见[Shape说明](模型架构设计能力对照.md#sac策略调用与完整网络清单)，完整请求见[策略样例](../examples/api_integration/sac_policy_shape_request.json)和[网络清单样例](../examples/api_integration/sac_networks_shape_request.json)。以下为既有训练/恢复能力，不能由Shape成功推断生产资格。

历史预置CPU/FMU恢复说明（BASE-03ae；当前FMU暂缓）：服务管理的预置SAC禁用通用完成阶段缓存，须校验直接失败来源的完整训练状态。当时最终回合已完成后从该回合恢复并重新导出/构建FMU、不继续优化，原3回合×8步两项本机通过。保留这份历史依据，不授予当前FMU运行、自定义/候选FMU或外部宿主资格。

## TRAIN-01ag：完整交互步恢复（2026-10-03）

01ag-5追加：预置/自定义正间隔候选继续作为直接父、第二代null继承及显式0改完整回合、相应故障retry四项通过；普通公开预热/稀疏尾步/模拟安全终止六项恢复同连续默认回合基线。首回合无验证历史和best的合法预热进度可恢复，不能据此判定损坏；候选仍须另行核对完整父权重和身份。185项联合实际通过（472.94秒），受控CPU完整步首版阶段收敛，未宣称整体发布通过。

普通SAC节点新增`parameters.checkpoint_interval_steps`（中文名：检查点交互步间隔，非负整数，省略默认0，推荐0、最小联调1）。0保存完整回合；正值每N个完整交互步及回合尾/安全终止处保存，仅显式CPU。完整步指模拟转移、回放写入和本步所需全部优化已完成，包含尚未开始优化的预热步，不是任意算子中点。保存频率不改变batch_size或训练/选优语义，但增加磁盘写入。

候选专用请求增加同名可选`parameters.checkpoint_interval_steps`；省略/null沿父，父未设置按0；显式0切回完整回合，正数改变保存频率。其它五项训练参数仍全部必填。解析后的频率绑定候选订单和父/数据身份，失败retry不可修改。启用完整步的成功普通或候选模型仍须通过权威文件、数值与运行环境检查才能作为下一代父，不因参数可选而降低准入要求。

报告`recovery_granularity=completed_step`，`resumed_from_episode`表示已完成回合，`resumed_from_step`表示当前未完成回合的完整步数；首回合恢复可为0回合+1步，不是从头训练。`resume_source_job_id`记录直接来源。最终回合全部完成后恢复步数为0，仅重做必要交付，不重复优化。内部通用检查点封装的epoch/batch计数由SAC适配层映射为episode/step，前端使用报告字段，不把交互步显示为训练batch。Actor推理快照、ONNX及selected_weights均不能代替完整恢复点。

01ag-3真实HTTP预置/自定义普通与候选首步恢复4项通过，候选retry使用默认隔离节点；步训练父及完成候选父数值资格已验。01ag-4另验四条同机服务重开，策略/历史与连续训练一致；取消、坏字节/缺清单及两次交付失败后终态恢复最终联合16项通过。候选retry必须提供非空idempotency_key；坏来源候选在登记前拒绝，普通路径由worker拒绝，不静默从头训练。正间隔后续代际和公开预热/安全终止链仍待专项；不是跨环境、机器硬退出、真实设备或完整发布验收。下文ARCH批次中的“逐步恢复未开放”为历史范围，本节是当前增量；HPO/GPU/自定义FMU仍未开放。

ARCH-05h-9验收补充：首回合回放不足batch_size时，验证历史可从后续回合开始；最佳回合按真实episode编号返回。预置/自定义batch6、horizon4、2回合父的公开候选链已验，不应要求history长度必等于episodes。历史必须连续到最终回合，更新预算与完整权重证据仍须通过服务校验。受控CPU/ONNX首版阶段收敛；逐步恢复、真实业务/跨平台/完整发布与原型人工验收不在本次完成声明中。

## 最新增量：预置候选（2026-10-03，ARCH-05h-6）

ARCH-05h-7追加验收：预置/自定义连续两代、第二代失败retry、来源篡改拒绝与成功/失败/取消生命周期联合24项通过（505.63秒）。第二代只绑定直接父，不宣称全谱系来源独立；warmup父历史边界仍在核对，不将这组结果视为完整发布验收。

预置hidden结构也可通过`POST /jobs/{job_id}/sac-candidates/validate`预检、`POST /jobs/{job_id}/sac-candidates`提交独立CPU/ONNX候选。请求沿用本指南五项显式训练参数及新环境引用，提交另需idempotency_key。hidden或component_definition、架构类别、gamma/tau、动力学和控制语义冻结，不允许预置/自定义相互转换。父Run须成功且具备服务验证的完整选优权重；仅有Actor策略文件的旧父不满足条件。

候选继承同一最佳回合五网络/温度，新建优化器和回放；自身失败可从完整回合retry，取消不可retry。候选只交付ONNX，不继承普通预置训练的可选FMU能力，不自动发布。实际验收已覆盖预置成功/最终交付失败恢复/取消三场景，每次最多2回合×4步CPU；连续代际预置HTTP仍待专项。预置恢复格式现为sac-completed-episode-v2，旧v1缺少完整选优证据明确拒绝；下文历史v1说明已被本段替代。

ARCH-05a～05f已接通受控定义、中文Schema、摘要校验、只读规划及**独立CPU模拟训练、fresh配置重训、完整回合续训、验证选优、测试评估和确定性Actor ONNX交付**，受控自定义候选见后文。2026-10-01 TRAIN-01x-1另接通预置SAC CPU同单完整回合恢复，不伪造自定义定义，保留预置网络和v1恢复格式。TRAIN-01x-2已接通预置显式CPU fresh/retrain；后续01ag已扩展显式CPU完整交互步恢复，默认仍为完整回合，字段及边界见页首。HPO、自定义GPU/FMU及任意算子中点恢复未开放。本仓库不保存业务组件库、不新建正式页面或数据库。

## 1. 真实模型与可设计范围

源码：`dsnnml/models/drl/sac.py`、`dsnnml/training/sac_offline.py`。固定生产模型的Actor、Critic各有两层等宽隐藏层，服务默认hidden=32；底层SACConfig库默认256，不能混用。训练环境为`offline-control-v1`离散时间线性模拟器、连续动作，不是历史轨迹离线强化学习或真实设备试错。

| 模块 | 结构/作用 | 设计状态 |
|---|---|---|
| Actor | state→逐层Linear+ReLU→mean和log_std两个Linear头；log_std截断[-20,2] | 可分别规划1～4层隐藏宽度，双头和截断固定 |
| q1、q2 | concat(state, action)→逐层Linear+ReLU→单Linear标量Q | 两个独立网络，使用相同critic_hidden_dims，不共享权重 |
| q1_t、q2_t | 与对应Critic同结构，初始化复制、后续软更新 | 不加入梯度优化器；当前实现并未把requires_grad全部设为false，不能据其计算优化器参数数 |
| log_alpha | 单个可优化温度标量 | 不是用户新增网络层；目标熵默认为-action_dim |
| 确定性策略 | state→Actor均值头→tanh(mean)，动作[-1,1] | 当前Python策略模块仍持有完整Actor双头；依赖路径不含log_std，不交付Critic或目标网络 |

这是内部网络设计，不是组件组合图。固定输出头、激活、目标网络机制、温度和动作语义由`sac-mlp-v1`规定；不接受任意算子、激活、共享Critic、RNN或额外环境代码。05b支持非等宽结构；仅单节点、staged、environment→policy，不开放任意组合。

内部绑定合同：`sac_parameters`接受完整带摘要定义，与显式hidden互斥，定义路径不补入默认hidden；构造SACConfig时自定义路径显式hidden=None，CPU、[-1,1]动作边界及自动目标熵固定。预置hidden路径和初始化顺序不变。自定义策略快照使用`sac-designed-policy-v1`，记录完整定义与状态/动作维数，并在report、summary及模型卡保留身份；它只含策略权重和报告，不是完整续训快照。

## 2. 参数表

| 字段 | 类型/范围 | 推荐值 | 中文名 | 中文解释 |
|---|---|---|---|---|
| architecture.contract | 固定字符串 | sac-mlp-v1 | 结构合同 | 高斯Actor、双Critic与双目标网络的受控MLP |
| architecture.actor_hidden_dims | 整数数组；1～4项，每项1～256 | [32,32] | 策略隐藏层宽度 | 顺序对应Actor隐藏Linear，随后固定ReLU；不包含双输出头 |
| architecture.critic_hidden_dims | 整数数组；1～4项，每项1～256 | [32,32] | 价值隐藏层宽度 | 同时规定两个Critic及两个目标网络的结构；权重仍独立 |
| architecture.activation | 固定字符串 | relu | 隐藏激活 | 不作用于mean/log_std/Q输出头 |
| state_dim（规划请求） | 严格整数1～16 | 按环境A实际行数；样例2 | 状态维数 | 不固化在组件定义；规划不读取或验证环境文件 |
| action_dim（规划请求） | 严格整数1～16 | 按环境B实际列数；样例1 | 动作维数 | 连续动作向量维度，不是离散动作类别数 |

身份字段`schema_version=1.0`、`component_id=custom:*`、`component_version`、`display_name`和`base_component=SACAgent`沿用组件设计合同。外部负责版本不可变性、唯一性和权限；摘要是内容一致性检查，不是签名。episodes/horizon/batch_size/lr/gamma/tau/seed属于训练预算，不进入architecture；环境数据和组合连线也不放入定义。

## 3. 后端调用与前端门禁

1. `GET /capabilities/component-designs`读取SAC条目和definition_schema。当前`production_training_supported=true`、`execution_parameter=recipe_snapshot.nodes[].parameters.component_definition`、`execution_shapes=["sac_simulation_v1"]`、`hpo_supported=false`。显示“受控CPU模拟训练”，不是全部训练模式可用。
2. 将[示例定义](../contracts/examples/sac-component-definition.json)放入`{"definition": ...}`，调用`POST /component-definitions/validate`。首次可省略摘要；如携带则必须正确。成功返回`valid=true`、带definition_sha256的完整定义、`persisted=false`。外部保存为不可变组件版本；不能将保存成功显示为已经训练。
3. 将上一步返回的完整定义作为definition，调用`POST /component-definitions/sac/plan`，另传`state_dim:2, action_dim:1`。摘要不省略，不读取任何文件、不构造模型、不创建Run。
4. 展示逐层actor_layers、四个critics及参数统计；使用module字段对应网络结构图，不把目标网络画成额外外部组件节点。
5. 节点`component`仍填`SACAgent`，将完整定义置于`parameters.component_definition`；**移除默认hidden**，只保留episodes/horizon/batch_size/lr/gamma/tau/seed训练字段。训练参数范围沿用固定路径：episodes/horizon/batch_size为1～256整数，episodes×horizon≤10000且batch_size≤该预算，seed为0～2**32-1整数，lr/gamma/tau为(0,1)有限数。推荐初始预算8/16/16，lr=.0003、gamma=.99、tau=.005、seed=42；这不是收敛保证。
6. 将带SHA-256的`offline-control-v1` NPZ绑定到`agent.environment`，调用`POST /datasets/validate`和`POST /model-graphs/validate`；必须同时检查valid与production_ready。规划声明的维数不是数据证据，训练会从实际A/B再次核对。
7. 调用`POST /production-orders`，显式`device="cpu"`、`requested_delivery_format="onnx"`，使用runtime_policy初始化。按原任务接口读取状态、模型卡和模型文件。图就绪或训练成功都不等于真实控制安全认证或自动发布。

最小请求的参数组装示意（validated是校验响应；definition是完整JSON对象，不是ID字符串）：

```javascript
const parameters = {
  episodes: 2, horizon: 4, batch_size: 2, seed: 42,
  component_definition: validated.definition
};
```

完整可执行构造和验收见[HTTP专项](../tests/service/test_sac_designed_training.py)。预置数据仍可复用[最小模拟数据](../sample_data/minimal_sac_simulation/README.md)；不得保留其中固定hidden后再追加定义。GPU/auto、FMU、hidden混用、坏摘要、HPO和incremental请求在准入阶段拒绝，不自动退回预置架构。自定义SAC的fresh按第7节执行，预置hidden路径也支持显式CPU fresh/retrain；预置及自定义候选均走专用`sac-candidates/validate`及`sac-candidates`接口，不能把候选字段塞进普通订单。

定义内容或摘要错误按原定义接口返回HTTP 200、valid=false和COMPONENT_DEFINITION_INVALID；规划请求维度类型/范围、未知顶层字段错误为422。未知结构字段、布尔/浮点/字符串层宽、NaN、层数越界均拒绝，不做隐式转换。

## 4. 参数量如何解释

每个Linear参数量为`(输入维数+1)×输出维数`。上述默认定义，state_dim=2、action_dim=1时：

| 返回字段 | 数值 | 含义 |
|---|---:|---|
| actor_parameter_count | 1218 | 隐藏层1152＋两个33参数输出头 |
| critic_parameter_count | 1217 | 单个Critic；共两个在线、两个目标 |
| temperature_parameter_count | 1 | log_alpha |
| optimizer_parameter_count | 3653 | Actor＋两个在线Critic＋温度；受100万上限约束 |
| target_parameter_count | 2434 | 两个软更新目标网络 |
| total_network_parameter_count | 6087 | 上述网络和温度总参数，不含优化器状态、回放或激活 |
| policy_module_parameter_count | 1218 | 当前Python确定性策略持有的Actor双头 |
| deterministic_path_parameter_count | 1185 | 确定性输出依赖的隐藏层＋mean头 |

这些数值不是内存峰值、实际ONNX参数统计、训练效果或资源就绪证明。环境稳定性、数据切分、动作/奖励、安全停止与部署宿主仍须独立校验。

## 5. 失败后完整回合续训

仅服务管理的自定义CPU/ONNX生产单支持；预置hidden路径保持原行为，不推广到GPU、FMU或任意环境。

1. 图级`training_capabilities.recovery.nodes`返回`internal_progress_status=conditional`、`granularities=["completed_episode"]`。这是能力声明，不是某个失败Run的检查点资格。
2. Run必须failed；先调用`GET /jobs/{id}/checkpoint-validation`。`files_verified`只说明文件/摘要/原阶段身份检查通过，`checkpoint_eligibility=not_fully_evaluated`表示还没有加载数值状态。
3. 调用既有`POST /jobs/{id}/retry`，请求体`{}`。同单新Run固定原定义、环境和预算；只读本Run或直接失败来源，不搜索祖先或全局索引。缺失（包括第一回合前失败）、损坏、身份或运行环境不符会拒绝恢复，不悄悄从头训练；需要从头开始时由用户显式创建新生产单。
4. 检查结果`summary`/模型卡`training`中的`resume_supported`、`recovery_granularity`、`resumed_from_episode`和`resume_source_job_id`。回合中途失败会重做尚未完成的回合；已经完成最终回合则只重做测试/交付，不再更新模型。

恢复文件位于服务自管的`checkpoints/in_progress`，自定义Schema已升为`sac-designed-completed-episode-v2`，增加同一最佳回合完整网络权重。包括Actor、双Critic及双目标、log_alpha、三个Adam的矩和step、有效回放数据/指针、Torch/NumPy随机状态、已完成回合长度、更新数、验证历史及最优策略。绑定原订单、完整参数/定义、实际环境全部数组摘要、CPU及Torch/NumPy版本与线程数。回放还核对模拟器转移、奖励、终止与轨迹连续性；不接受策略快照代替训练状态。旧v1自定义状态明确拒绝，需显式fresh重训，不自动补齐或迁移；预置库恢复格式仍为v1。

复用通用检查点存储的`completed_epoch`字段作为存储代数，值等于SAC的`completed_episode`，两者必须一致；对外恢复粒度始终叫完整回合。通用事件保留epoch类型，同时显式携带episode/recovery_granularity；前端应显示“回合”。文件先完整写入再原子切换指针，读取使用weights_only及64MiB文件上限。最终Run成功落盘之后才清理本Run训练检查点，不清理直接失败来源；交付或终态失败仍保留。禁用自定义SAC完成阶段缓存，避免绕过完整状态校验。

这不是跨版本/跨平台逐位一致承诺；Windows/Python3.8最小CPU专项包含连续失败、回合中途失败、末回合无重复更新、预热、安全终止、故障状态拒绝和真实节点spawn后的交付失败重试。

## 6. 参考原型与外部组件库任务（ARCH-05d）

双击打开[SAC组件版本往返原型](prototype/sac-component-roundtrip.html)，或从平台原型的组件库入口进入。独立单文件、无网络和依赖，所有保存仅在页面内存；刷新丢失，显式下载仅包含定义，不含权重。原通用SAC参数草图不替代本版本化流程。

1. 编辑完整草稿；Actor/Critic各1～4层、每层整数1～256，固定ReLU。生成请求为`{"definition": {...}}`，不是裸定义。
2. 外部后端调用`POST /component-definitions/validate`，将真实响应返回前端。原型用粘贴响应模拟此边界，并核对内容和摘要，不认证来源。正式系统不可信任用户粘贴的“valid=true”。
3. 外部后端保存算法返回的完整定义及摘要，业务键为`component_id + component_version`。相同内容幂等；同版本不同内容必须冲突，不能覆盖。算法接口`persisted=false`，没有隐含组件库存储。
4. 回读展示原定义；编辑立即取消当前校验状态，保存新结构前改版本并重新校验。已经保存的版本和旧订单引用保持不变；异步响应必须与当前草稿版本对应。
5. 订单节点保持`component=SACAgent`、`kind=neural_network`、`trainable=true`，端口environment→policy，完整定义放在`parameters.component_definition`；不得混用hidden。原型仅显示节点片段，不是可提交订单，不跳过环境、规模规划、图/数据和生产准入。

验收场景：正常保存/回读、修改后旧响应拒绝、同版本不同结构拒绝、下载定义无权重。当前已做脚本语法、真实只读HTTP响应摘要互通及已有合同回归；真实浏览器点击/下载/布局尚未验收。2026-10-30重新检查时，浏览器工具已能完成初始化和浏览器发现，但在打开本页前被URL安全策略拒绝：file协议不在允许范围，且明确禁止通过其它浏览器、间接入口或命令绕过。此次没有打开或执行页面、没有点击/下载，不应再将当前障碍笼统写为“工具初始化失败”，也不能将脚本检查当成浏览器验收。须在允许该本地页面的合法验收环境中完成上述操作并保留结果，或由人工核验；不为消除待办而更改安全配置。外部前端完成正式控件、可信接口调用、错误展示和回读；外部后端完成业务库存储/权限/版本唯一性，算法侧不新建业务数据库。

## 7. 显式重新训练（ARCH-05e）

复用`POST /jobs/{job_id}/retrain`，例如请求`{"idempotency_key":"sac-retrain-001"}`。仅新配方为受控自定义SAC、独立staged、CPU/ONNX时可准入；图级`retrain.status=conditional`、新训练`initialization_policies`包含fresh，不是免检资格。

| 项目 | 合同 |
|---|---|
| 来源 | 服务数据库中的订单配置；来源可成功或失败，不要求模型文件。仅记configuration_source，不设权重父模型或resume来源 |
| 新身份 | 新生产单、新初始Run；初始化固定fresh。显式创建production-orders时也可选择fresh，不自动建立配置来源 |
| 默认复制 | 完整定义/摘要、环境绑定、episodes/horizon/batch_size/seed等原配置；显式对象完整替换，不做深层合并，重新执行所有生产准入 |
| 从零开始 | Actor、Critic/目标、优化器、温度、回放、随机流与选优历史重新创建；不读取配置来源的policy.pt、恢复文件或完成阶段缓存 |
| seed | 沿用指定seed，fresh不等于随机更换seed；相同配置/数据/运行环境可产生相同结果，不以权重必须不同证明从零训练 |
| 预算 | episodes/horizon是新订单总预算，不是追加预算；修改配方须完整提交，仍受既有边界限制 |
| 新单失败 | 使用新失败Run的retry，同订单及直接失败来源完整回合恢复；不从configuration_source找检查点，不改变预算，不自动退回fresh |
| 幂等与来源保护 | 相同幂等键/同请求返回同Run，冲突返回409；不覆盖来源配置、状态、文件或发布记录 |

前端将“重新训练”与“失败续训”分开：前者新订单、从零初始化，后者同单恢复；本节fresh/retrain不是微调/继承权重。受控候选继承走后文专用接口，不能因fresh接口不继承而隐藏已有候选功能。后端透传完整替换对象与幂等键，不注入检查点路径。结果summary和模型卡model_contract保留initialization_policy=fresh、configuration_source；training报告继续使用resumed_from_episode。训练/候选成功均不授予真实控制或生产批准。

专项见[test_sac_retraining.py](../tests/service/test_sac_retraining.py)：每次至多2回合×4步，成功/失败来源fresh均无resume输入，新单故障只续自己的状态，来源检查点保持，幂等/冲突、定义保留、交付及非法配置拒绝。不是GPU、整Run process fresh、容量或业务精度验收。

## 8. 剩余开发

### 8.1 HTTP接入准备：有序控制语义（05f-3a）

2026-09-30已接`artifact.metadata.control_semantics`的可选严格校验。普通训练可省略；显式null/未知字段/非法类型拒绝。`POST /datasets/validate`返回observed.control_semantics的规范化definition与sha256；执行器训练前重验，结果summary、模型卡training、policy.pt的report及sac/report.json保留同一声明。不新增训练参数，不改变NPZ五数组，也不改变模型计算或ONNX端口名称。

```json
{
  "schema_version": "1.0",
  "state_variables": [{"id": "position", "unit": "1"}],
  "action_variables": [{"id": "command", "unit": "1"}],
  "time_step_seconds": 0.1
}
```

| 字段 | 类型与约束 | 中文说明 |
|---|---|---|
| schema_version | 固定字符串1.0 | 控制语义声明版本 |
| state_variables | 数组，长度=S、1～16 | 严格对应A行/列、B行和初态列的顺序 |
| action_variables | 数组，长度=U、1～16 | 严格对应B列及策略动作向量的顺序 |
| id | 字符串，字母开头，后续字母/数字/下划线/点/短横，总长1～64 | 稳定变量标识，各列表内不得重复 |
| unit | 非空字符串1～64字符，无首尾空白/控制字符，UTF-8有效 | 数值本身使用的单位；无量纲写1，不自动换算 |
| time_step_seconds | 正有限number，bool/string拒绝 | A/B描述的单次离散转移的秒数；声明不触发重新离散化 |

当前模型始终按原数值奖励、动作[-1,1]及状态终止界限计算；填写单位不会转换数组或调整奖励权重。调用方必须确认单位/缩放适用于这些固定计算，算法无法仅从数组证明物理含义。元数据原文纳入既有ArtifactRef阶段指纹；规范化摘要包含顺序/单位/步长，JSON对象键顺序不影响摘要。

未来候选父/子须具有可核验且一致的声明，不能给缺声明的旧父临时补名就授予资格。父订单/阶段权威复核、隔离数值预检、候选新数据/提交/幂等及固定测试集配对评估已接通。无效声明在数据校验与执行前拒绝，不承诺通用生产单受理阶段已完成文件内容预检。

### 8.2 父模型数值预检 HTTP（2026-09-30）

调用既有 `GET /jobs/{id}/candidate-parent-validation`。服务按权威订单识别SAC，不由前端指定算法。预置及自定义SAC的合格成功CPU父需保留原环境、控制语义及完整选优阶段制品；缺声明、仅有Actor推理文件或损坏记录拒绝，不自动补造/迁移。不同架构类别不能通过候选互相转换。

| 字段 | SAC含义 |
|---|---|
| check_scope | sac_parent_numerical；其它模型submission_prerequisites仍是文件层 |
| eligible | 仅此次父文件、环境与选优权重检查是否通过 |
| submission_status | 此父模型只读检查固定not_available；不代表专用候选提交接口关闭，仍须完整候选请求预检 |
| parent_eligibility | not_fully_evaluated，不是完整资格 |
| observed_hashes | 制品/环境/选优内容/语义摘要，不是授权令牌 |
| pending_checks | 运行兼容、新数据、受理、ONNX运行、质量与来源审批 |
| issues | 稳定原因码和中文解释，无内部路径 |

不训练、不运行ONNX、不创建订单。数值子进程45秒超时、单并发；不要高频轮询，繁忙/超时后显式重试。任务不存在为404；存在但未通过返回200和eligible=false/原因。前端不能仅按eligible=true开放按钮。

候选执行兼容沿用现有内核：PyTorch/NumPy版本及torch_threads须与父上下文相符。1线程只读预检能检查多线程父权重，不代表执行兼容；不自动修改父元数据或训练/恢复规则。正式准入仍需真实Worker重验；新数据须同定义/gamma/tau/A/B、语义一致，三组初态与父数据不重叠。

### 8.3 候选参数与组合预检（预检不训练，提交另走专用接口）

后端准备schema_version=1.0、environment（本地不可变ArtifactRef，含摘要及control_semantics）、parameters。parameters必须显式给全下表五项，省略不自动继承父预算；不可包含gamma/tau/component_definition/hidden/epochs/overrides。

| 字段 | 类型/范围 | 中文含义 |
|---|---|---|
| episodes | integer，1～256，拒绝bool | 本次新训练回合数，不追加父进度 |
| horizon | integer，1～256，拒绝bool | 每回合最大交互步数 |
| batch_size | integer，1～256，且不超过总交互预算 | 每次更新采样数量 |
| lr | number，有限且0＜lr＜1 | 新优化器学习率，不继承父优化器状态 |
| seed | integer，0～2^32-1，拒绝bool | 本次新随机种子 |
| checkpoint_interval_steps | 可选integer≥0或null，拒绝bool | 完整交互步检查点间隔；省略/null沿父，0完整回合；推荐0，联调1 |

总预算episodes×horizon≤10000。架构、gamma、tau只取权威父配置；新环境A/B冻结，变量顺序/单位/步长一致，三组初态内部和与直接父三组初态均不得重复。该检查不证明真实物理含义或全谱系数据独立。

调用 `POST /jobs/{id}/sac-candidates/validate`，请求包含schema_version、environment和parameters。与其他模型的`/candidates/validate`分开，禁止将SAC回合参数改成epochs。OpenAPI提供SACCandidateValidationRequest及SACCandidateParameters，字段均含中文解释；未知顶层/参数字段、缺参数、错误类型/单项范围返回422，跨字段预算及实际文件不合规返回200预检报告且eligible=false，任务不存在返回404。

父权威文件、选优权重及新数据在同一45秒单并发预检流程内核对，前后复查父记录。成功报告check_scope=candidate_files_and_configuration；默认thread管理器与默认节点spawn完成运行环境探测后，eligible=true、submission_status=conditional。checked说明已检查范围，pending_checks仍含Worker重验、容量、受理、ONNX运行及质量/来源。预检不训练、不新建Run、不预留资源，不是授权令牌；前端须同时检查eligible和submission_status后开放候选提交。

默认thread任务管理器、未定制DefaultJobRunner及默认节点spawn策略还会执行独立启动环境探测：继承服务环境，不套用数值预检的OMP/MKL=1。探测单并发、最多等待30秒（另有有界进程收尾），只导入运行库，比较CPU、PyTorch/NumPy版本和torch_threads。失败返回SAC_CANDIDATE_RUNTIME_MISMATCH且eligible=false；成功增加checked=sac_spawn_startup_runtime，并将兼容待检改为sac_execution_runtime_recheck。这是当前启动观察，不是未来训练节点已执行或容量已预留。

自定义运行器、inline策略或整Run process模式目前不支持SAC候选提交，保留sac_candidate_runtime_compatibility待检及not_available。总请求耗时可能包含数值45秒及启动探测30秒，不应按单一45秒设置网关总超时或高频轮询。超时不要自动更换幂等键；检查任务记录并沿用原键重放。

内部不可变候选订单不是公开请求格式。前后端不得上传内部incremental标记、父权重路径、权威观察或预检报告来获得训练授权。公开提交由算法服务重新校验并自行生成新订单，不接受任意含incremental的通用生产单。

执行核心完成子Run/订单认证、完整回合恢复、真实节点spawn和ONNX交付，主进程记录阶段/制品摘要且禁止完成缓存。JobManager负责原子登记/队列/终态及失败产物隔离；版本/线程或冻结配置不一致、检查点损坏或指定来源缺失拒绝，不自动从头训练。公开HTTP用法见下节；内部方法不是外部SDK。

ARCH-05f采用[完整网络权重微调方案A](SAC候选训练接入规划.md)：同一最佳回合Actor、双Q、双目标Q及log_alpha；重建优化器、回放、RNG。交付Actor与恢复文件的当前Critic不能直接拼接。`sac/selected_weights.pt`不含优化器/回放，不能当失败续训文件。物理语义声明不等于真实业务验证；父子固定测试集配对评估已接，报告不自动批准发布。

05d参考实现已补齐，浏览器人工验收仍开放。05e自定义CPU fresh及05f受控候选HTTP已接通，不代表生产安全批准。预置SAC恢复/fresh、逐步恢复、自定义GPU/HPO/任意环境、跨结构迁移及完整版本/真实业务验收未包含在本批完成范围。

## SAC候选公开提交与失败重试（ARCH-05f-3k）

接受本服务预置或自定义SAC的合格普通/fresh成功CPU父，以及服务受理并成功交付的候选CPU父。连续代际仍使用同一接口：把上一代成功Run的job_id作为直接父，重新提供环境、预算及幂等键；无需传入incremental、祖先树或权重路径。新初态必须与直接父全部集合隔离，不代表已证明全谱系无重复。提交 `POST /jobs/{parent_job_id}/sac-candidates`，请求为预检请求加必填 `idempotency_key`（1～128字符，无首尾空白及控制字符）：

```json
{
  "schema_version": "1.0",
  "environment": {"artifact_id": "new-environment", "uri": "file:///D:/datasets/new.npz", "kind": "dataset", "format": "npz", "checksum": "sha256:<实际摘要>", "metadata": {"contract_id": "offline-control-v1", "control_semantics": {"schema_version": "1.0", "state_variables": [{"id": "position", "unit": "1"}], "action_variables": [{"id": "command", "unit": "1"}], "time_step_seconds": 0.1}}},
  "parameters": {"episodes": 2, "horizon": 4, "batch_size": 2, "lr": 0.0001, "seed": 19},
  "idempotency_key": "sac-candidate-001"
}
```

以上environment为字段示意，必须换为真实ArtifactRef和完整control_semantics对象；不可原样执行。五项参数均必填，不能追加device、gamma/tau、定义、父制品路径或assessment。预算和数据约束同前文。

返回202及order_id、job_id、status、idempotent_replay、delivery_capability。轮询 `GET /jobs/{job_id}`；成功后取模型卡及ONNX，不自动发布。同父同键同请求不重复创建订单；同键不同请求409。结构/类型错误422，父不存在404，不合格父/数据/环境或冲突409，稳定错误码和中文说明不回显内部路径。

候选失败后先 `POST /jobs/{id}/retry/validate`，再 `POST /jobs/{id}/retry`，请求均为 `{"idempotency_key":"retry-001","reason":"恢复候选"}`。SAC候选要求显式键；预检不占用键、不训练，文件通过仍为checkpoint_eligibility=not_fully_evaluated，张量/优化器/RNG由Worker恢复时校验。只读取同单直接failed来源的完整回合，不修改参数、不覆盖来源；缺失拒绝，取消或成功不可按失败重试。取消沿用 `/jobs/{id}/cancel`；失败/取消制品隔离，不能当成功模型下载。

算法服务负责上述接口、状态与制品；外部后端保存业务映射并处理幂等重放，前端显示预检/进度/错误和取消入口。业务权限、资产发布审批仍由外部团队实现。父子固定测试集配对评估见下节，不得用候选自身test结果冒充。

## 固定测试集父子配对评估（ARCH-05f-3l）

候选完成选优并导出ONNX后，自动执行`sac-fixed-test-pair-v1`，无需新请求字段。从固定父完成阶段读取摘要匹配的ONNX，与本次待交付ONNX比较；仅使用固定父数据和本次候选数据的test_initial_states，分别生成parent_test、candidate_test两组报告。双方使用相同A/B、奖励、安全停止规则及**本次候选horizon**；不直接相减两次训练各自的历史test报告（其horizon可能不同）。

模型卡`evaluation.paired_assessment`及任务`summary.paired_assessment`包含：

| 字段 | 中文含义 |
|---|---|
| contract / horizon | 评估合同版本及双方共同交互步数上限 |
| cohorts.parent_test / candidate_test | 固定父测试初态／新候选测试初态上的双模型结果 |
| parent / candidate | 各自mean_return（平均累计奖励）、safety_stops（安全停止回合数）、episodes（初态数量） |
| delta_candidate_minus_parent | 候选减父；回报越高越好，安全停止越少越好；不计算除零风险的百分比 |
| initial_states_sha256 | 对应测试初态float32规范字节摘要 |
| parent_model_sha256 / candidate_model_sha256 | 实际参与比较的ONNX字节摘要 |
| parent_environment_sha256 / candidate_environment_sha256 | 固定数据文件摘要，另保留父Run/订单及物理语义摘要 |
| decision / production_approved | 固定not_evaluated / false；没有业务通过阈值或自动发布决定 |

仅CPU ONNX Runtime推理，复用既有模拟transition；每组1～256初态、horizon 1～256，两模型两组最多262144步，逐步响应取消，仍受节点总超时监督。报告不使用train/validation，不回传训练选优，不改变网络或检查点。评估失败不交付成功模型，完整回合进度保留供显式retry，恢复后重新评估。父制品评估前后复验；测试文件按已固定摘要读取成内存快照。

前端可展示两组父/候选/差值表及指标方向；外部团队制定业务安全阈值和发布审批。有限离散模拟、有限初态和horizon不能证明真实设备安全或长期稳定性，报告不含统计显著性或置信区间。本版不支持用户自选额外评估数据或阈值。
