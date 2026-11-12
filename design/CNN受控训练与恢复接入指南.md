# CNN 受控训练与恢复接入指南

本指南是外部团队接入合同，不是正式页面实现或策略资格证明。当前支持独立 CNNFieldEncoder 的 CPU/ONNX 学习率控制、fresh 重新训练、完整 epoch 失败续训及训练完成后的仅交付恢复。适用运行模式为 Windows 默认 thread 管理器及受监督节点子进程。具体参数以运行中服务 OpenAPI 为准，工程验证见[当前基线](项目当前状态与交付基线.md)。

不支持在本路径混用 HPO、增量候选、外部 ONNX 初始化、batch 中间检查点或 CNN-LSTM 组合。GPU、任意控制动作、自动审批策略、自动发布模型不在此能力内。测试常量策略只验证工程链路，不证明业务效果。

## 1. 三方分工

| 负责方 | 必须交付 | 不应做的事 |
|---|---|---|
| 算法服务维护者 | 登记不可变策略，维护可信资格清单和文件权限，配置服务，核查未知进程/预算占用 | 用示例策略直接宣称生产合格；仅凭失败状态退款 |
| 外部后端 | 保存订单/策略固定引用与幂等键，调用算法接口，转发中文错误和真实 Run 状态 | 给调用方增加 qualified 标记；改写算法 Run、账本或检查点；自行重置预算 |
| 外部前端 | 能力查询、配置展示、明确区分续训与重训、展示预检与终态 | 将预检或202标成训练成功；出错后自动换键、换来源或从头训练 |

本仓库不提供策略审批业务系统或正式前端。当前没有面向外部用户的策略登记/资格编辑 HTTP API；完整固定引用由维护者通过可信交付提供。外部团队维护自己的业务存储，算法服务维护内部 Run、预算、检查点和监督凭据。

## 2. 首次训练配置

先查询 `GET /capabilities/cnn-training-control`。`submission_supported`、`retraining_supported`、`retry_supported`仅表示服务配置及运行模式可用，不代表某策略已获批准，也不代表某来源可以恢复。

`GET /capabilities/training-modes`和图校验结果中的`editable_fields`是对应请求的字段清单，不是逐图、逐单的准入许可；其中列出`training_control`也不表示非CNN图支持控制训练。前端须结合本专用能力接口、图类型及`requirements_zh`展示入口，实际资格以提交/执行校验为准。失败重试中该字段为冻结字段，不能通过retry修改控制方案。

向既有 `POST /production-orders` 的订单增加 `training_control`，不是放在 CNN 节点 parameters 内。省略该对象保持普通训练；显式 null、未知字段、字符串伪装数值均不作为有效配置。`epochs`和初始`lr`仍位于配方中 CNN 节点的 parameters，不在控制对象重复提交。

| 参数 | 类型与范围 | 中文名/解释 | 推荐值来源 |
|---|---|---|---|
| node_id | 非空字符串，≤128字符 | 受控节点，必须匹配该独立 CNN 节点 | 配方节点ID，不让用户自由填写 |
| control.warmup | 整数≥1 | 完整 epoch 预热数 | 已批准策略对应计划 |
| control.interval | 整数≥1 | 预热后的决策间隔 | 已批准策略对应计划 |
| control.minimum | 有限正数 | 学习率下界 | 已批准策略对应计划 |
| control.maximum | 有限正数，严格大于minimum | 学习率上界；初始lr必须在闭区间内 | 已批准策略对应计划 |
| control.fallback | stop / hold_last；默认stop | 异常动作停止并留检查点，或保持上一学习率；不自动裁剪 | 默认stop，但必须与批准计划一致 |
| budget_seconds | 整数1～3600 | 原根Run累计执行预算；恢复不重置 | 维护者核准的本次任务预算，不把演示值当生产建议 |
| policy_reference | 下表七字段完整对象 | 不可变策略及资格引用 | 维护者可信交付；前端只读展示 |

联合约束：`warmup + interval < epochs`，且`0 < minimum < maximum`、`minimum ≤ lr ≤ maximum`。改变 epochs、lr、架构或控制参数可能使固定策略引用不匹配；必须获得相应的有效引用，不能绕过校验。初始配置不等于策略后续实际选定的学习率。

| 固定引用字段 | 类型 | 中文解释 |
|---|---|---|
| policy_id / policy_version | 各非空字符串≤128字符 | 策略ID和不可变版本 |
| policy_sha256 | 64位小写十六进制字符串 | 原始策略 ONNX 字节摘要 |
| target_component | 固定CNNFieldEncoder | 当前受控目标组件 |
| architecture_sha256 | 同上摘要格式 | 解析后的CNN结构、变量和网格摘要 |
| initial_sha256 | 同上摘要格式 | 初始训练控制计划摘要 |
| qualification_version | 非空字符串≤128字符 | 维护者资格记录版本，不是客户端批准标志 |

这些摘要应整体使用维护者提供的引用，不按前端显示文本重新计算；摘要一致本身不证明来源可信。清单路径、文件路径和资格批准标记不得进入用户请求。

## 3. 新训练、重新训练、失败续训

| 意图 | 接口 | 权重/进度 | 预算 |
|---|---|---|---|
| 新训练 | POST /production-orders | 全新训练 | 新根Run预算 |
| 重新训练 | POST /jobs/{id}/retrain | fresh，不继承旧权重/优化器/动作 | 新订单、新根预算 |
| 失败续训 | POST /jobs/{id}/retry | 严格继承已验证的直接来源完整epoch状态 | 继承同根剩余毫秒，不取整重置 |
| 训练完成但交付失败 | 同一retry接口 | 由服务识别完整进度，仅交付、不再次更新权重 | 仍受同根剩余预算约束 |

重新训练省略 training_control 时继承其固定配置；提供对象时整体替换，不深层合并，null拒绝。受控候选微调不属于本路径。控制器已停止、无有效进度或证据不足时，不承诺可续训，不自动转为fresh。

## 4. 后端恢复调用顺序

1. 确认来源状态为failed；保留该来源ID和本次幂等键。
2. `POST /jobs/{source_id}/retry/validate`，请求为 `{"idempotency_key":"recover-001","reason":"用户确认续训"}`。键非空且≤128字符，原因≤500字符，不增加参数/设备/预算覆盖字段。
3. HTTP 200之后检查 `eligible`、`issues`、`idempotent_replay`，不能只检查状态码。预检可运行限时隔离CPU数值检查，不训练、不登记新Run、不扣训练预算；会留检查自身的监督凭据。
4. 合格且用户意图不变时，以完全相同请求调用 `POST /jobs/{source_id}/retry`。预检和提交之间资格或文件可能变化，提交及执行前都会再检查。
5. 收到202后保存返回的新 job_id、source_job_id、root_job_id、attempt，轮询 `GET /jobs/{job_id}` 到 succeeded/failed/canceled。pending/running不是成功。
6. 网络重试必须沿用同键同请求。返回 `idempotent_replay=true`只表示查询已有Run，即使该Run失败/取消/仍在排队也不会重新派发。

预检中 `checkpoint_eligibility=not_fully_evaluated`不是“不检查张量”：受控CNN专项已查来源、检查点数值、维护者资格与剩余预算，具体见checked；原子登记和执行重验仍列pending_checks。普通文件检查 `GET /jobs/{id}/checkpoint-validation`不能代替此专项预检。

## 5. 失败、取消与资格变化

| 情况 | 外部处理 |
|---|---|
| 409 / CNN_CONTROL_RECOVERY_NOT_READY | 展示中文原因；检查非空键、来源、资格、检查点、预算，不自动新建订单 |
| 409 / JOB_RETRY_CONFLICT | 原键原请求查询已有任务；不得通过换键绕过活动/未知占用 |
| 已排队后取消 | 查询原Run终态；同键仍返回原Run，不重新启动 |
| 入队后资格撤销 | 执行前拒绝并记录失败；恢复资格不是自动启动命令 |
| 许可被证明尚未使用并已关闭 | 原失败/取消记录保留；可对原有效检查点来源使用新键先预检，再提交新恢复任务 |
| 许可已预约预算、无完整停止证据 | 保持占用；维护者核查，不能依据failed或超时自动退款/释放 |

“原有效来源”不是那个从未训练、没有检查点的失败登记Run。服务会核对关闭证明，不允许前后端自称“未启动”。取消已运行任务与取消排队任务不是同一证明；此处已验收排队取消，不宣称所有OS硬终止路径均获验证。停止/异常处理不自动发布模型。

## 6. 联调验收清单

交互讲解可用[单文件离线参考演示](prototype/cnn-control-recovery.html)，包含正常恢复、预检后撤销、入队后撤销、排队取消和仅交付场景。它不联网、不训练、不持久化，不能用模拟状态证明接口或预算实现。参数快照见[前端参数配置规范](前端参数配置规范.md)及其JSON清单。

- 普通训练不带training_control仍可工作；无可信配置不能降级执行受控训练。
- 完整固定引用通过首轮提交；资格撤销、新旧计划不匹配、非法区间会拒绝。
- 预检不登记Run；预检后撤销使提交拒绝，入队后撤销使执行前失败。
- 两次失败后的三代恢复保留直接父、原根、完整历史及累计预算；检查点来源字节不变。
- 训练完成后交付失败的恢复不再次更新权重。
- 同键同请求只返回既有Run；同键不同原因冲突；关闭未使用许可后可从原有效来源重新预检。

工程最小CPU证据：`test_cnn_control_lifecycle.py`、`test_cnn_control_http_generations.py`、`test_cnn_control_queued_changes.py`、`test_cnn_control_dispatch_gate.py`。这不是全量发布、真实业务数据、GPU或容量压力验收。维护者配置和内部阶段记录见[开发计划](CNN训练控制器公开接入开发计划.md)。
