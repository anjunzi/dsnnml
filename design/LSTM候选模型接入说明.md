# 独立 LSTM 候选模型接入说明

2026-12-06 D162：固定PINN候选的父/当前配方已接读前读后检查，父快照验证后、权重安装前再次检查；预置/自定义各覆盖父保护、当前保护、后续读取时当前配方被保护，共6新真实HTTP通过。18项原物理候选/恢复回归通过，不改变规则、损失或恢复合同。原失败但先读受保护配方的问题已留红灯及修复证据；全程租约及其它组合仍待。[前置配方边界](API接入总规范.md#pinn候选前置配方读取2026-12-06-d162)。

2026-12-06 D161：配对评估最终返回前重验两个实际读取路径，后读角色期间保护先读角色也会失败。已用真实CPU/HTTP复现原错误成功并修复；读取顺序由实际运行观察，不要求前端排列字段。指标、训练和检查点保留策略不变；PINN前置配方及完整连续保护仍待。[跨角色边界](API接入总规范.md#配对评估跨数据角色复核2026-12-06-d161)。

2026-12-06 D160：实际worker补父快照、评估Parquet及最终父/候选ONNX读取检查，训练开始后新增维护标记也不得形成成功候选。发现并修复训练返回时提前清理进度的问题：候选进度现先保留，不借此改epoch完成合同或默认从头训练；成功epoch候选暂同样保留，受保护清理待接。正常候选及原精确/批次/自有来源恢复回归通过，普通非候选新训练不变；PINN前置配方读取和连续保护仍待。[运行失败响应与职责](API接入总规范.md#候选运行期间的读取拒绝与进度保留2026-12-06-d160)。

2026-12-06 D159：保留/适应评估数据现在也在真实候选提交、排队执行前和普通retry核对维护边界；不可核验则提交422、排队任务训练前失败或retry409。已验正常训练/评估对照、队列状态重开及可恢复候选拒绝，父文件保留。尚不代表训练全程连续保护，详见[接入响应与职责](API接入总规范.md#候选提交与排队输入维护检查2026-12-06-d159)。

2026-12-06 D158：预置/自定义LSTM的普通父预检及提交已补维护目录拒绝；配置预检在数值子进程前检查父文件、新数据和评估引用，返回后重验。预检200仍须检查`eligible`；父制品提交拒绝为409，不新增Run、不更换幂等键自动重训。实际CPU候选继承、评估及显式retrain回归通过，父文件保留。此检查不是持续租约，实际训练读者仍在后续范围；详见[API边界与响应示例](API接入总规范.md#普通候选维护读取边界2026-12-06-d158)。

更新：2026-11-02；0.1.16 源码增量。已对齐受控自定义LSTM＋固定PINN和batch恢复合同；当前资料包的实际验收范围以[演进计划](算法服务演进计划.md)为准，历史通过不转移资格。仅算法服务接口，不要求外部团队读写算法数据库或检查点。

## 范围

支持成功的、单个可训练 LSTMBlackbox 节点、staged 编排的黑匣配方。
父 Run 必须有服务生成的版本化原生快照及 ONNX。继承父权重和实际归一化 buffer，
新建 AdamW；网络结构、变量顺序、窗口长度/步长、切分比例、变量映射及单位不变。
可修改新增数据、epochs、batch_size、lr、seed、device、reason 及可选 assessment。

预置或受控自定义LSTM可附单个固定PINN节点，候选仅显式CPU，冻结父图/组件定义/方程/正权重/变量及单位；质量规则当前仅输入诊断，必须伴随输出相关规则。预检与训练不跳过未知或缺变量规则。规则范围及验收见[LSTM-PINN规划](LSTM-PINN候选训练接入规划.md)。attention候选、动态物理权重、任意PDE、HPO、任意外部ONNX或缺少原生快照的历史模型仍不支持；同网格组合另按[POD-LSTM指南](POD-LSTM派生同网格组合接入指南.md)，不由本单网络合同推导。
不做历史快照迁移，不部分匹配加载，不修改父模型，不自动上线。完整边界见[原生快照](LSTM原生训练快照说明.md)。

## 调用顺序

物理结果展示：`card.physics.constraint_details`与`summary.constraint_details`说明实际公式形式、是否纳入训练惩罚、是否依赖预测值及中文局限。与`constraint_residuals`一起呈现，不能只看energy_conservation等名称推断为严格守恒。字段表见[LSTM-PINN规划](LSTM-PINN候选训练接入规划.md)。

2026-11-10更新：所有独立LSTM候选的显式失败retry均要求直接来源有有效进度；无PINN候选不在缺失、损坏、身份/数据不符时重新从父权重开始。工作区另补安装前的张量有限值/类型、优化器、调度及选优一致性检查，拒绝摘要正确但内容含NaN等坏状态；普通epoch不要求随机数快照。物理候选另核对exact_cpu_state；沿父启用checkpoint_interval_batches时支持完整持久batch边界。无有效进度时，需从原成功父任务显式重新创建候选，不能宣称续训。只有无显式来源的新建普通订单保留既有可选恢复策略；fresh另以生产单身份隔离其它订单，见[原生快照说明](LSTM原生训练快照说明.md)。CLOSE163含前期来源修复且已有129项/平台记录，但不含本次深层校验；本次工作区双平台各158项通过，待进入新候选验收，不能混用通过数。历史精确epoch结果不承诺跨版本/GPU/并发确定性，旧检查点不自动迁移。

例如`POST /jobs/{failed_candidate_id}/retry`请求`{"reason":"继续有效的直接来源进度"}`，返回202仅表示受理。后端继续轮询`GET /jobs/{new_job_id}`；若`status=failed`且错误含`required resume rejected`，前端显示恢复被拒绝及具体原因，不显示“已续训”，不自动改发新训练。成功时以`summary.resumed_from_epoch`、`summary.resumed_from_batch`和`summary.resume_source_job_id`展示实际进度与来源；`POST /model-graphs/validate`的恢复声明不授具体检查点资格。

1. `POST /model-graphs/validate` 读取图级 fine_tune 能力，不能用组件名代替。
2. `GET /jobs/{parent_id}/candidate-parent-validation` 只检查成功状态和文件前提；eligible 不是完整资格。
3. `POST /jobs/{parent_id}/candidates/validate` 提交下面的候选请求，检查配置、设备可用性、父快照与数据。
4. `POST /jobs/{parent_id}/candidates` 使用同一请求创建独立新生产单/Run；202 只是受理。
5. 轮询 `GET /jobs/{child_id}`，成功后读取 `/card`、`/model`、summary；交由平台审核发布。

预检采用现有单并发、45 秒子进程，不训练、不执行 ONNX、不创建任务、不预留设备。
检查通过不能证明设备容量、真实精度、数据独立性或发布批准，正式运行仍会校验文件和快照。

后端/前端不要把以下三层结果合并成一个“模型合格”标记：

| 返回位置 | 可展示含义 | 不能据此展示 |
|---|---|---|
| `candidate-parent-validation`：`eligible=true`、`parent_eligibility=not_fully_evaluated` | 父状态与文件前提通过 | 完整候选资格已通过 |
| `candidates/validate`：`assessment_status=files_validated` | 所提供评估文件通过预检，尚未计算配对指标 | 评估完成、候选未退化 |
| 新Run的`status=succeeded`及`candidate_assessment` | 候选运行成功，按报告展示实际固定测试窗口指标 | 已批准上线、真实业务全面达标 |

151批两平台CPU/HTTP实测包含：同一数据重新压缩导致文件摘要改变，但窗口内容未变，预检仍以`CANDIDATE_SNAPSHOT_INVALID`拒绝；旧场景评估引用摘要错误返回`CANDIDATE_RETENTION_DATA_INVALID`。这些为预检返回的`issues[].code`，不是HTTP状态码；前端同时保留说明文字，后端不能自动换数据或删除assessment绕过拒绝。实际验收与设备限制见[演进计划](算法服务演进计划.md)。

## 请求参数

与 CNN 共用 IncrementalCandidateSubmit，顶层字段和范围见[前端参数规范第 6 节](前端参数配置规范.md)。
epochs 默认 2（1..256）、batch_size 默认 16（1..1024）、lr 默认 0.0001（大于 0 且不超过 1）、
seed 默认 42（整数 0..2^32−1）；这些是候选入口默认，不覆盖普通黑匣新训练 seed 默认 0。
不提供自由编辑 incremental 的 UI，也不开放冻结结构的字段。

每份 LSTM 新训练/评估 ArtifactRef 都必须具备：

| 字段 | 要求 |
|---|---|
| kind / format | dataset / parquet（也接受 application/parquet） |
| uri | 平台物化的本地单轨迹 .parquet/.pq 文件，不接受目录或远端 URL |
| checksum | sha256: 加 64 位摘要；读取前后验证 |
| metadata.contract_id | timeseries-supervised-v1 |
| metadata.dataset_version | 非空的不可变数据版本 |
| metadata.input_variables / output_variables | 与父模型完全一致的变量顺序 |

文件、声明的 Parquet 解压内容、展开窗口各不超过 256 MiB，footer 不超过 8 MiB；
这些是读取/规模门禁，不是进程内存硬上限。每个时间切分至少能形成一个完整窗口；
全部所选输入/输出行必须在转为 float32 后仍有限，包括未进入完整窗口的尾部行。
重命名或重新压缩相同数据不能绕过“新数据”检查：LSTM 比较实际三切分窗口的内容摘要，不只比较文件字节。

请求轮廓（ArtifactRef 须按上表填写真实值，以下占位符不能直接提交）：

```json
{
  "artifact": "<新增训练 ArtifactRef 对象>",
  "reason": "新增工况适配",
  "epochs": 2,
  "batch_size": 16,
  "lr": 0.0001,
  "seed": 42,
  "assessment": {
    "retention_data": "<固定旧场景 ArtifactRef 对象>",
    "adaptation_data": "<固定新场景 ArtifactRef 对象>"
  },
  "idempotency_key": "<后端生成的本次提交键>"
}
```

## 评估与页面解释

assessment 可省略；提供时必须同时提供两份固定评估引用。只使用各自 test 时间段生成的窗口，
父子 ONNX 在相同窗口上逐步运行；每个窗口各自重置隐状态，不串接相邻窗口。
训练段和验证段不参与报告指标，评估也不参与训练、选优或阈值调整。

summary.candidate_assessment 和 card.evaluation.candidate_assessment 中：

- scope=fixed_test_windows_empirical_comparison，state_reset=each_window。
- window_count 是窗口数；sample_count 是窗口步观测数。stride<seq_len 时包含重复时间点，不能当作独立去重样本。
- comparison 给出各输出父/子 RMSE、增量/收益和 observed_regression；不作统计显著性或总体遗忘认证。
- source_independence_verified、production_approved、auto_publish 均为 false；数据来源和发布仍由平台审核。

预检 assessment_files 的 sample_unit=window_step、test_windows 为窗口数，test_samples 为窗口步观测数。
files_validated 只代表文件通过，不能在页面上显示“评估已完成”或“无退化”。

### 指标方向与展示示例

下面只是`summary.candidate_assessment.datasets.retention_data.comparison.thrust`的解释性片段，不是某次真实Run的返回值；`thrust`替换为实际输出变量名，另一份adaptation_data使用相同字段：

```json
{
  "parent_rmse": 2.0,
  "candidate_rmse": 2.5,
  "rmse_increase": 0.5,
  "rmse_gain": -0.5,
  "relative_rmse_increase": 0.25,
  "observed_regression": true,
  "statistical_significance_assessed": false
}
```

`rmse_increase=候选RMSE−父RMSE`，正值表示误差增加；`rmse_gain`为其相反数，正值表示改善，不能把两个字段用同一种颜色方向展示。示例相对增幅0.25可显示为25%，不是0.25%；父RMSE为0或计算结果不有限时，该字段为`null`，显示“无法计算相对增幅”，不替换成0。`observed_regression`仅依据本次固定测试窗口的误差差值是否大于0，不使用业务容差或显著性检验；结果相等时为false，也不表示已证明不存在总体退化。误差保留各输出原单位，相对增幅无量纲，不将不同单位输出直接相加。

150批在Windows/Linux Python3.8分别通过25项配对评估与数据检查：选定形状下ONNX逐窗运行的父/子RMSE与独立Torch窗口计算一致，刻意增加候选输出偏置能报告退化；相同模型与只修改非测试段不改变对应指标。读取期间变更、超限、错误合同/变量/窗口及取消均按既有检查拒绝。不是完整状态逐张量一致性、来源独立性或真实业务精度认证；实际回执见[演进计划](算法服务演进计划.md)。

## 失败、重训与团队分工

新候选不读取其他订单的训练进度。失败后使用原retry接口，按该路径的epoch或batch合同核对原配置、父快照摘要及当前窗口身份；实际进度以resumed_from_epoch、resumed_from_batch、resume_status和resume_source_job_id为准。

启用batch恢复时，在父训练配方的网络节点parameters设置`checkpoint_interval_batches`（例如1），明确`device=cpu`；候选继承该固定设置，不能在候选请求中新增该字段或借用同网格组合字段覆盖。完整持久batch是恢复边界，失败发生在未保存区间时可重放该区间，不承诺任意算子恢复或跨设备逐位一致。有效完成/早停检查点可跳过优化器更新，继续评估/导出/交付；不能由“最后一个epoch日志存在”推断完整交付恢复资格。未启用batch的普通可选恢复不据此获得相同保证。

### retry受理与执行结果示例

以下是请求流程，`FAILED_RUN_ID`和`RETRY_RUN_ID`分别替换为真实失败来源及本次202返回的job_id，不是可复制的任务身份：

```bash
curl -i -X POST "${BASE_URL}/jobs/${FAILED_RUN_ID}/retry" \
  -H "Content-Type: application/json" \
  -d '{"reason":"恢复原失败任务"}'
curl -i "${BASE_URL}/jobs/${RETRY_RUN_ID}"
```

`202`仅表示受理，不等于恢复成功。物理候选的检查点损坏、丢失、指纹/数值状态/数据或父配方不符，可能在202之后由执行校验使新Run进入`failed`，没有优化器更新；此时`GET /jobs/{id}/model`返回409。前端保留失败原因，不能自动改为fresh或显示“续训成功”。只有`status=succeeded`后再读取模型卡、实际恢复起点和模型；状态轮询不能替代检查点证明。参数/设备/物理配方准入失败还可能直接422而不创建Run，不能把全部拒绝都处理成异步失败。

取消任务不直接 retry；改变配置/数据要新候选。候选的 `/retrain` 会移除 incremental，建立不继承权重的 fresh 新单。

算法服务提供校验、训练、评估、报告和 ONNX；外部后端提供权限、不可变数据物化、业务版本映射、幂等键及审批；
前端按能力禁用不支持路径，展示冻结项、新旧场景对比和真实恢复结果；用户确认数据来源、单位和业务阈值。
当前合成数据测试只能证明实现链路，不证明真实业务精度。

本地节点内部使用独立临时文件传递 JSON 结果，避免大报告堵塞进程队列；
结果正文上限 16 MiB，超限明确失败而非截断。大型数据必须保存为制品并返回引用，
这不是对外训练数据或模型大小的新上限。正常退出后读取并清理临时响应；
截断响应、异常退出以及身份不符不能被当作成功。
