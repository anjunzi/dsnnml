# Benchmark 评估接入说明

2026-12-06 D151：异步任务状态/调度锁已接维护准入，运行中目录不可核验时提交、查询、取消统一503/`ANALYSIS_DISPATCHER_UNAVAILABLE`；不泄漏路径或误报任务不存在。503不能证明提交未落库；保留原幂等键，安全访问恢复后查询/回放，不自动重算。已提交状态和部分报告不自动回滚或清理，详见[共用状态合同](敏感性分析服务接入规划.md)。Linux已验、Windows新增项待终态，非完整维护租约。

## 报告访问边界（D149，2026-12-06）

声明评估及来源评估的报告保存/下载均经共享维护检查；异步适配器也传入实时服务检查。根或目标目录不可核验时沿原409报告错误返回。最终文件读取、发布操作之后再次核验，不能向前后端返回未经确认的成功报告。请求和报告字段不变。

特别注意：文件替换已完成而后验失败时，接口仍返回失败，磁盘文件保留；这不是事务回滚保证。后端应展示“报告保存未获确认”，不能自行删除文件或绕过维护标记。该晚期窗口和下载中途变更已用合成文件HTTP验收；异步共享回归通过，实际发布失败/重开链在敏感性入口验收，不外推全部Benchmark故障。持续租约、分析状态/锁等剩余项见[当前计划](当前推进计划-20261124.md)。

## 当前最终来源检查（D148，2026-12-06）

已补D147记录的额外订单重读：共享模型来源检查之后的权威订单读取也在前后检查维护边界。新增预置/自定义CNN真实来源的HTTP故障验收，最终重读时出现不可核验标记会返回409/`BENCHMARK_SOURCE_INVALID`，不会返回成功报告标识；正常分析仍可用，来源模型字节不变。该代码也供双模型过渡复用，原过渡回归通过。公开请求/响应字段与指标规则不变。

本批Benchmark/过渡共12项通过，不是全部异步、报告下载或真实维护容器资格。数据/模型读取前后检查不等于持续文件锁；报告存储/下载和其它未接入口继续按[当前计划](当前推进计划-20261124.md)推进。下方D147及更早条目是当批状态，额外订单读取缺口以本节为准。

## 当前读取边界（D147，2026-12-06）

原接口及请求字段不变。Parquet选择器新增初读前/最终重读前后维护校验；模型来源共享敏感性订单/ONNX读取检查，双模型过渡也复用。未登记服务不能直接使用新维护任务卷中的数据/模型，外部后端应提供获授权的独立数据副本。该变化不改误差公式、推理或训练行为。

现有Benchmark数据/模型、保存/重开及过渡选择回归已通过；本批新增HTTP拒绝与实际CNN正向对照主要在覆盖/敏感性入口验收，不是全部Benchmark异步故障覆盖。`read_benchmark_source`仍有共享读取之后的额外订单读取需补校验；报告存储/下载、完整维护租约和受管容器正向链未闭合，不授权隔离删除。当前计划只见[执行队列](当前推进计划-20261124.md)，下方均保留原批次证据。

## 真实来源异步验收（LIB-01j-2，2026-10-03）

扩展原SAC真实来源测试，预置/自定义各2回合×4步CPU训练（7更新）后，同一模型与Parquet经同步、异步评估，报告对象和摘要完全一致；模型摘要/summary不变，不新增训练Run。错误artifact.checksum通过入队后执行失败，无报告引用；服务重开成功和失败任务同键均重放，失败重放不重算。

首次新增负测误用不存在的artifact.sha256，Schema正确422拒绝；修正为checksum后，真实来源两项、异步生命周期四项、状态仓库七项联合13 passed/34.28秒，Ruff通过。重跑未扩大单次训练预算。该证据仍只覆盖无状态策略输出参考误差，不是闭环奖励、OS强杀或高容量认证。

## 当前异步接入（LIB-01j-1，2026-10-03）

下文各批次记录是历史证据，当前以本节与h-9真实来源说明为准。

- `POST /benchmark/sources/{job_id}/tasks`：同步来源请求加`idempotency_key`，202返回分析任务。
- `GET /benchmark/sources/tasks/{task_id}`：查询pending/running/canceling/canceled/succeeded/failed。
- `POST /benchmark/sources/tasks/{task_id}/cancel`：取消排队或运行中的分析；已成功/失败返回409。
- 成功后读取`download_url`，仍由`GET /benchmark/sources/reports/{report_id}`下载原合同报告。

这是独立分析任务，不创建训练Run；单调度worker、最多16个在途任务，实际推理仍共享CPU隔离槽及原30秒/文件/行列预算。202只表示入队，不保证文件与数值合同最终有效：提交先校验请求Schema和模型来源，执行时重新核验固定模型、数据及指标。异步失败通过任务error_code反馈，响应不暴露路径或异常。

同键同完整请求返回原任务，来源后来被移除也不重算；同键不同请求409。重做失败任务须换键，且重新核验来源。服务正常关闭会中止运行/排队工作；重开对遗留非终态不自动重跑。取消与成功报告发布共用事务规则。独立benchmark_tasks状态库及owner锁，不迁移业务数据库。

本批真实微型ONNX（未训练）＋固定Parquet隔离执行、报告重开/来源删除幂等重放，以及注入取消/关闭/写失败/双owner，连原同步接口和覆盖生命周期9 passed/20.11秒。不是实际训练来源异步、OS强杀、GPU或容量验收；下一步真实训练来源异步及错误窗口补齐。

## 真实训练来源验收（LIB-01h-9）

预置/自定义SAC各实际CPU训练2回合×4步，确认各7次参数更新，默认服务执行器交付ONNX。使用3行固定状态/参考动作Parquet，经公开来源接口隔离推理、保存报告、服务重开下载；返回RMSE与独立CPU ONNX Runtime逐行复算一致。分析前后模型字节摘要及训练summary不变，不新增训练Run。专项2 passed/21.70秒，非训练九文件联合74 passed/28.53秒，新测试Ruff通过。

这是策略输出对声明参考动作的误差，不是闭环控制性能、奖励提升或真实业务阈值认证。测试阈值仅验证流程，不能作为产品推荐值。无状态向量以外的有状态/图/场模型、异步Benchmark、高容量、跨平台仍不由该验收覆盖；独立留出集标志保持false。

## 嵌套证据字段（LIB-01h-8）

evaluation现已是BenchmarkServiceEvidence类型，不再是无结构对象。OpenAPI可继续展开source→BenchmarkRunEvidence（订单/Run/模型摘要）、report→BenchmarkNumericalEvidence（指标结果/模型/选择/执行参数）。所有字段有中文description；子报告和外层分别保留自身摘要。

实际无训练ONNX夹具HTTP链验证三层摘要及全部Benchmark字段说明通过；注入404来源缺失、409来源无效、503槽忙、504超时分别验证两种POST，均不创建任务或报告。该结果更新下文h-7“嵌套Schema待补”历史说明。实际训练来源仍待，不以fixture当作训练证明。

## 固定来源公开接口（LIB-01h-7）

- `POST /benchmark/sources/{job_id}/evaluate`：来源Run的ONNX SHA256、固定Parquet artifact、input_columns、target_column、row_start/row_stop和case规则，返回来源绑定报告。
- `POST /benchmark/sources/{job_id}/reports`：同请求，201保存回执。
- `GET /benchmark/sources/reports/{report_id}`：校验下载；已保存报告不依赖当前来源文件仍存在。

case包含name、metrics、pass_rule（默认all）、min_pass（默认1）、output_index、output_name/output_unit、input_names/input_units。不提交predictions或targets数组；实际输入/真值由指定文件列读取。请求Schema非法422，来源/数据/数值合同不符409，忙槽503，隔离超时504。无训练或异步任务。来源报告独立存储于benchmark_source_reports。

响应外层dataset绑定实际文件证据、dataset_binding_verified=true；evaluation为service-benchmark-evaluation-v1，含source（job/order/模型/权威摘要）、report（registered-onnx-benchmark-v1）、input_request_sha256及独立摘要。内层report含逐指标结果、用例语义、模型身份、选择和执行配置。内层来源标志保持原快照，不改写摘要；独立留出集标志始终false。当前evaluation在OpenAPI为保留证据对象，后续补齐嵌套字段Schema。

真实服务订单配无训练微型ONNX+Parquet的公开隔离推理、保存、来源删除后重开下载、错误摘要及损坏报告连数据/声明API16项通过。不是实际训练来源验收；真实训练来源及更多错误窗口仍待。

## 固定Parquet数据适配（LIB-01h-6，内部）

benchmark_data复用timeseries-supervised-v1的Parquet物理行，不使用时序造窗语义。单文件artifact须固定SHA256，明确input_columns（1–32个不重复原列名）、不同于输入的target_column、row_start/row_stop半开区间（最多2048行）。模型仍须无状态向量；列顺序就是输入顺序，不排序、重命名、插值或标准化。输入及真值均沿既有读取口径转float32，选中列即使区间外也须有限。

共用bounded_parquet保留8MiB文件/声明展开、128KiB footer、Thrift/形状预算与本地安全读取。执行完成重新读取固定文件，变化则拒绝报告。外层service-parquet-benchmark-v1含数据摘要/版本/列行选择，dataset_binding_verified=true只证明本次实际数值来自指定文件字节；dataset_contract_verified=false、independent_holdout_verified=false。内部报告维持原未认证数据来源标志及摘要，不改写子报告。

数据映射专项使用注入评估，连原覆盖19项通过；不是完整实际推理证据。公开接口、隔离执行联合和真实训练来源仍待。外部维护方需保证标签正确和独立测试集管理，不能仅以文件摘要宣称无数据泄漏。

## 服务来源绑定（LIB-01h-5，内部）

benchmark_execution以job_id和期望模型SHA256定位服务自身ONNX交付，不接受调用方模型路径。要求权威订单/Run对应、成功ONNX交付、无内部执行合同，磁盘订单与数据库订单一致；读取固定模型后隔离推理，结束再次核对来源。报告scope为权威成功Run的当前交付字节，不宣称任意阶段模型历史追溯或业务资产批准。

服务报告service-benchmark-evaluation-v1包含来源证据、保留摘要的内部推理报告、内联输入摘要。model_execution_verified=true、dataset_binding_verified=false；后者不会因请求有摘要变成true。服务来源测试使用真实订单仓库配微型ONNX交付夹具，不是实际训练来源；连隔离检查9项通过。固定数据文件合同、可信执行HTTP及真实训练验收仍待。

## 隔离执行（LIB-01h-4，内部）

benchmark_worker接收调用方已固定的模型bytes/SHA256与用例，使用当前Python子进程，只启用CPU，复用受控单槽、30秒墙钟和2MiB请求/报告预算，模型上限沿用InferenceRegistry。超时/取消会kill并wait、清理临时目录、释放槽。父进程检查返回摘要、输入请求身份、模型维度、选择列、样本数、指标范围，并重新计算阈值及用例/整体通过结论。

真实微型ONNX及推理适配17项通过，包含重算摘要后伪造通过结论拒绝、坏模型、忙槽、超时和取消回收。无训练、无压力测试。单槽和字节预算不是OS硬内存沙箱；本接口仍内部，未认证服务Run与数据来源，公开声明预测入口不受影响。

## 已登记ONNX实际推理适配（LIB-01h-3，内部）

内部benchmark_registered_model接收已登记模型ID/SHA256和用例。每用例不再接收predictions，而是inputs二维行、targets、明确output_index、input_names/input_units以及既有指标/输出语义/规则。只支持无状态向量输入1–32维、输出1–4096维；逐行batch=1推理，各用例明确选择一个输出。仍受16用例/每例2048/总8192限制；输入转float32后必须有限，不自动展平时序、图或场。

返回registered-onnx-benchmark-v1，model_execution_verified=true仅说明已登记固定字节模型实际执行；dataset_binding_verified=false，尚未绑定生产Run和可信数据文件。input_request_sha256绑定完整原始用例声明（执行输入仍转float32），输出选择/模型摘要/执行设备同时记录。超时为协作检查，不能抢占原生推理，必须先接外层隔离再提供服务入口。

真实微型线性ONNX、多用例目标偏移、前置错误/摘要/取消/协作超时及报告内核32项通过，无训练。内部适配尚未开放HTTP；公开/benchmark/evaluate仍是声明预测模式，标志保持false。下一步隔离进程、服务来源核对与数据固定。

## 公开接口（LIB-01h-2）

- `POST /benchmark/evaluate`：提交cases，返回指标/通过规则报告，不保存。
- `POST /benchmark/reports`：同请求，计算并原子保存，201返回report_id、persisted=true、created_jobs=0、download_url。
- `GET /benchmark/reports/{report_id}`：校验内容摘要后附件下载，服务重开仍可读取。

请求示例：

```json
{"cases":[{"name":"温度测试","predictions":[301,310,320],"targets":[300,310,320],"metrics":[{"name":"rmse","threshold":1}],"pass_rule":"all","min_pass":1,"output_name":"temperature","output_unit":"K"}]}
```

pass_rule省略默认为all，min_pass省略默认为1。所有嵌套输入拒绝额外字段，数字不接受字符串/布尔，参数/预算/无定义指标返回422。报告保存失败409；下载不存在404、非法标识/损坏内容409。模型路径、函数表达式、训练配置均不接受。

request_sha256绑定包含默认值的完整声明请求；report_sha256为除自身外规范JSON摘要。保存目录benchmark_reports，内容相同的报告返回相同标识。保存不代表创建分析任务；当前无异步任务状态。模型执行、数据绑定标志均false，不能将用户声明阈值达标展示为生产批准。

本批HTTP9项连内核/原库共42 passed/7.82秒，Ruff通过。验证摘要不被响应序列化改变、重复保存、重开下载、损坏拒绝、写失败和中文Schema，无训练/推理/压测。可信模型执行及固定数据来源尚待接入；下文“未开放HTTP”为h-1历史阶段。

## 当前范围（LIB-01h-1）

现有eval/benchmark.py是预测/真值的指标阈值评估库，不是吞吐量或容量压测。本批新增benchmark_report.evaluate_benchmark内部入口，复用原指标和通过规则，未开放HTTP，也不读取模型或数据文件。不能把调用方上传的预测值当作算法服务执行证据。

每次1–16个用例，每例1–2048对单标量，合计最多8192对；不自动展平多输出、时序窗口或场数据。用例名称唯一；明确output_name/output_unit。predictions与targets等长且有限、拒绝布尔值。所有指标结果必须有限。

| 指标名 | 达标方向 | 数值口径/限制 |
| --- | --- | --- |
| r2 | ≥threshold，threshold≤1 | 真值至少2个且非恒定；R²分母不加固定常数，不按量纲拒绝小方差 |
| rmse | ≤threshold，threshold≥0 | 与声明输出同单位 |
| mape | ≤threshold，threshold≥0 | 百分数，例如10表示10%；每个真值非零 |
| max_rel_error | ≤threshold，threshold≥0 | 比例，例如0.1表示10%；每个真值非零 |
| f1 | ≥threshold，threshold∈[0,1] | 标签0/1、分数[0,1]，score>0.5为正；无正预测/正标签时为0 |
| auc | ≥threshold，threshold∈[0,1] | 标签必须包含0和1，分数[0,1]；同分贡献0.5 |

2026-11-10工作区修正：相对指标分母为abs(target)，不对非零真值加epsilon；零真值明确拒绝。已保存报告及摘要不改写。每用例1–6个不重复指标；pass_rule为all/any/atleast；atleast要求1≤min_pass≤指标数，其它规则min_pass固定1，避免无效配置被静默忽略。阈值由调用方明确指定，不内置“业务合格”阈值。

返回合同declared-prediction-benchmark-v1，含逐指标数值/阈值/方向/达标、逐用例与整体达标、样本数量和输出语义。model_execution_verified=false、dataset_binding_verified=false、training_performed=false。通过不是四级认证、置信区间或生产批准。

## 实际检查与下一步

新内核20项、既有评估库13项合计33 passed/1.67秒，Ruff通过，无训练/压测。覆盖三种通过规则、二分类同分、百分数口径、无效指标、预算与重复用例。不据此声明真实业务数据或模型链路验收。

下一步：中文请求/响应Schema、公开只读评估和不可变报告；随后将可信模型执行/固定数据摘要与评估报告绑定。外部团队负责选择业务阈值和展示结果，本仓库负责计算、来源核对和算法报告，不实现审批系统。
