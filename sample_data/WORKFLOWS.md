# 最小样例操作流程

本说明随样例准备目录一起交付。`sample_catalog.json`列出真实数据与生产请求；
`operation_workflows.json`列出操作顺序，但不是可自动执行的任务计划。所有模型能力均以
目标服务的能力目录和实际预检为准，不把样例存在、Shape通过或历史模型ID当作执行许可。

## 先准备数据与服务

使用已有命令 `python -m scripts.prepare_sample_data --output-dir <新目录>`。
搬迁旧包则加 `--source <解压后的data目录>`，重新计算本机URI，不能直接提交旧绝对路径。
准备器不训练、不访问网络、不生成Docker镜像；原始数据不修改。新目录包含18份基础生产单、
5份数据预检请求以及匹配的CNN来源链；自定义输入子集按目录实际内容生成，不补造缺失父数据。
服务必须能读取数据；物化目录、变量顺序、版本与SHA-256在运行期间必须保持不变。

## TPE搜索的平台与恢复边界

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

未完成训练从已保存且有效的完整epoch／batch继续；完成训练的来源继续评估和交付，不再新增训练轮次。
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

Python3.8保留；FMU暂缓。P1完成且用户再次确认前，不生成Docker交付包。
