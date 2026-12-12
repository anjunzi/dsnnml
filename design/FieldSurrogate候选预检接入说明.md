# FieldSurrogate 候选训练与预检接入说明

2026-12-06 D182：候选训练保存已接入共享维护保护，发布/裁剪受阻时失败保留已有字节与父模型，不静默重训。候选epoch事件在保存成功后才写入，缺事件不等于未计算；详见[保存与事件说明](API接入总规范.md#field候选保存保护与训练事件2026-12-06-d182)。仍不授实际清理资格，完整覆盖及连续使用协调尚未完成。

2026-12-06 D179：Field候选已持久成功后，恢复进度因维护保护不能清理时继续保留，任务与模型交付仍有效。四个晚期保护窗口的真实HTTP验收通过，来源数据和父模型不变；详见[成功后清理边界](API接入总规范.md#成功后的恢复进度清理与维护保护2026-12-06-d179)。前端不得因进度目录仍存在判断任务失败，也不得自行删除。不是连续租约或维护执行批准。

2026-12-06 D178：Field候选检查点完整载入、实际文件关闭后的保护变化已通过真实retry验收；正常对照沿第1epoch成功，保护时失败，均0新增epoch。与分阶段时序合计4新HTTP、19原检查点回归通过，复用未改算法，见[实际载入边界](API接入总规范.md#候选检查点实际加载后的保护复核2026-12-06-d178)。不是仅摘要关闭测试，不静默重训，不授清理资格。

2026-12-06 D176：评估额外父阶段/ONNX及候选ONNX读取保护已补，单模型/配对评估后再次核对候选路径，见[评估模型保护](API接入总规范.md#fieldsurrogate评估阶段的模型保护2026-12-06-d176)。6新HTTP＋41原回归通过；完成1epoch或生成ONNX不等于成功交付，保护变化时失败保留进度/部分文件，不从头训练。指标与原API不变，可信身份、连续协调和安全清理仍待。

2026-12-06 D175：retry运行节点加载本Run/显式来源检查点时新增维护检查；受理通过不保证执行期间仍可访问。3保护拒绝和1正常恢复真实HTTP通过，另45原回归通过；均0新增epoch，正常对照沿已完成第1epoch交付。来源/父模型保留，不自动重训，见[恢复进度边界](API接入总规范.md#fieldsurrogate候选的恢复进度读取保护2026-12-06-d175)。额外评估模型读取及连续协调仍待。

2026-12-06 D174：训练数据及retention/adaptation实际读取加入维护保护，准备检查和配对评估报告返回前重验所有已读角色。8新HTTP＋81原回归通过；准备拒绝0新增epoch，评估晚期拒绝保留1epoch及部分模型，不自动从头训练。见[数据与评估边界](API接入总规范.md#fieldsurrogate候选的数据与配对评估保护2026-12-06-d174)。原API和指标不变，进度/额外模型读者及连续维护资格仍待。

2026-12-06 D173当前增量：父配方、status、阶段、ONNX和原生快照读取已补维护保护，并在准备交出及节点正常返回后再次核对父路径。6新真实HTTP与58原回归通过；受保护来源均在候选训练前拒绝，父/原数据保留。API字段、冻结POD/RBF/归一化和恢复含义不变；202仅受理，前端仍须查询终态。见[父来源保护](API接入总规范.md#fieldsurrogate候选的父来源读取保护2026-12-06-d173)。数据/进度/评估其它读者及持续租约仍待，下方旧包身份不代表当前交付。

P1范围更新（2026-11-12）：A1普通固定Field的四项/平台回执保留；A2新增普通及候选的epoch→完成点→第三代交付，各thread/process，合计四个场景/平台通过。实际服务退出、可信停止预检和原retry链通过，候选父模型保留。准备器新增可搬迁合成候选数据和请求；真实父Run须在当前服务先创建。当前算法仍为39d6e571；[本批记录](P1需求对照与验收记录.json)与[操作指南](../sample_data/WORKFLOWS.md)说明边界，普通恢复不称零拟合。下述CLOSE236仍为历史证据，不转计成本批结果。

历史候选核对（CLOSE236，2026-11-11）：**当时冻结候选为CLOSE192**。FieldSurrogate原163项CPU范围双平台核对完成；当批各补150项、13项同候选证据复用。父/直接来源、重签损坏拒绝、多代恢复及物理尺度配对评估已验；不是实际场景收益、独立数据或自动发布批准。当批未新增或放宽API，未安装部署；真实效果/GPU/跨环境及完整发布另验。WIN01仍待审。来源摘要、逐项需求和实际回执见[当前计划](算法服务演进计划.md)与[交付基线](项目当前状态与交付基线.md)。下方旧候选编号与通过数均为历史，不继承为当前资格。

历史更新：2026-11-02，205证据校准。面向外部后端、前端和用户讲解；**已开放 CPU 候选训练闭环**，原请求/响应不变。当时交付为203固定候选，204重验公开生产/候选生命周期，205重验CPU状态/数据/评估与预检；实际范围见[开发计划](算法服务演进计划.md)，不以早期B3f安装记录代替当前包资格。文件名保留，便于既有引用。
这是条件序列→POD系数LSTM→粗场解码→RBF密场的固定模板，不是同网格历史场→下一步场。
普通生产、已有固定执行器及组合模板引用保持不变。

## 1. 当前接口边界

| 接口 | 当前 FieldSurrogate 行为 | 前端应如何处理 |
|---|---|---|
| `POST /jobs/{id}/candidates/validate` | 已开放只读文件/配置预检；普通成功父、符合独立候选制品合同的成功父均可检查 | 可提供“检查候选数据”；不创建生产单或Run |
| `GET /jobs/{id}/candidate-parent-validation` | 检查成功父任务、订单、同阶段快照和 ONNX 摘要 | 仅提交前提；不代替张量和新数据联检 |
| `POST /jobs/{id}/candidates` | HTTP 202，新生产单与 Run；真实节点进程执行，支持候选作为下一代父模型 | 按图级 fine_tune 能力及联检开放 CPU 训练；保存 order_id/job_id 后轮询 |

预检 `eligible=true` 只表示本次检查范围通过。新增的 `submission_status`：

- `conditional`：FieldSurrogate 已接通 CPU 提交；仍需 `eligible=true`，不保证后续任务成功或达标。
- `not_available`：保留的不可提交枚举，本路径当前不返回；遇到时必须禁用提交。
- `not_evaluated`：此报告没有判断提交支持性，不能据此自动打开按钮；其它算法仍按原能力合同判断。

请求本身、父制品或配置早期失败时，报告可能停留在`not_evaluated`，此时`eligible=false`同样不可提交。
接口使用现有每服务进程单并发、45秒超时的子进程；忙碌、超时或进程失败均不判通过。
子进程不是OS内存沙箱，不证明生产容量满足。

## 2. 请求字段与数据要求

请求复用 `IncrementalCandidateSubmit`，字段以当前服务OpenAPI为准，不新增另一个参数对象。
父任务通过URL指定；父快照及ONNX的路径和摘要由算法服务从同一成功阶段读取，外部不得指定原生快照路径。

| 字段 | 类型 / 约束 | 中文解释 |
|---|---|---|
| `artifact` | ArtifactRef；`kind=dataset`、`format=npz` | 本次新增训练数据；必须为服务可读取的本地/文件URI，不自动下载 |
| `reason` | 非空字符串，至多1000字符 | 提出候选训练的业务原因；不是发布批准 |
| `epochs` | 整数1..256，接口默认2 | 候选自身计划训练轮数；预检不执行这些轮次 |
| `batch_size` | 整数1..1024，接口默认16 | 候选批量；仍需通过激活量估计，不保证内存充足 |
| `lr` | 数值，0 < 值 ≤ 1，接口默认0.0001 | 候选新AdamW学习率；不是沿用父优化器状态 |
| `seed` | 整数0..2^32-1，默认42 | 候选随机种子；预检不会训练或消耗调用方训练随机状态 |
| `device` | 本路径仅`cpu` | 建议明确传`cpu`；省略沿用父设备，父为CUDA时会拒绝，不自动降级、不探测GPU |
| `assessment` | 可省略；提供时必须恰有`retention_data`、`adaptation_data` | 预检只检文件；候选训练后用真实父/子 ONNX 分别评估固定旧/新场景 test 窗口 |
| `idempotency_key` | 可选字符串，最多128字符 | 预检不占键；提交复用现有生产单幂等规则，网络重发使用同键同请求 |

以上默认值不是对实际业务的推荐训练预算。结构、POD模态、RBF算子、归一化、时间窗、步长、粗/密坐标和变量顺序来自父模型，不可在此编辑。

训练数据和两份评估数据均遵守 `temporal-field-surrogate-v1`，包含五个二维浮点数组：
`conditions`、`coarse_fields`、`dense_fields`、`coarse_coords`、`dense_coords`。
按时间顺序固定70%训练、15%验证、余量测试，分段后按父模型窗口/步长造窗；每段都须至少有一个完整窗口。
密场列按“节点×场变量”展平；变量/节点顺序不得交换，不能先随机打散时间行。

每个引用必须包含：

- `artifact_id`、可读`uri`、`kind=dataset`、`format=npz`。
- `checksum=sha256:<64位实际摘要>`，允许摘要十六进制大写，不能省略或只填版本号。
- `metadata.contract_id=temporal-field-surrogate-v1`。
- 非空且首尾无空格的`metadata.dataset_version`。
- 有序`metadata.condition_variables`、`metadata.field_variables`，必须与父模型完全一致。普通生产器当前按列生成`condition_i`、`field_i`，不能自行改成业务显示名称。

当前读取限制：文件、解压/规范数组受64MiB预算约束，每段最多100000窗；候选新数据的必做 test 评估和配对评估每个角色最多100000个窗口步。
这些是保护性上限，不是建议数据规模或容量承诺。CPU冒烟建议沿用仓库最小合成数据和小模型。
新增训练内容须区别于**直接父模型**实际使用的条件/粗场训练行；仅改文件名、版本、密场标签或测试段不算新增训练。
评估允许与训练引用相同，但这不证明独立性，也不应成为生产验收的数据组织方式。
真实用途、连续采样语义、来源隔离与业务单位须由数据维护方确认，本合同没有显式时间戳，不猜测采样间隔。

## 3. 请求与结果示例

下面的请求对象同时用于候选预检和候选提交；父任务ID、URI、摘要、变量顺序须替换为真实值。
零摘要仅为占位，直接提交会被拒绝。

```json
{
  "artifact": {
    "artifact_id": "field-observations-v2",
    "uri": "C:/materialized/field-observations-v2.npz",
    "kind": "dataset",
    "format": "npz",
    "checksum": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "metadata": {
      "contract_id": "temporal-field-surrogate-v1",
      "dataset_version": "v2",
      "condition_variables": ["condition_0", "condition_1"],
      "field_variables": ["field_0"]
    }
  },
  "reason": "补充工况后的候选数据检查",
  "epochs": 2,
  "batch_size": 8,
  "lr": 0.0001,
  "seed": 42,
  "device": "cpu"
}
```

需要配对评估时再加`assessment`对象，其两项均为完整ArtifactRef，不能填字符串路径。
40行、父`seq_len=2`、`stride=1`的示例评估文件：测试段6行，5个窗口，共10窗口步。
报告片段示例（不是完整返回对象）：

```json
{
  "eligible": true,
  "submission_status": "conditional",
  "resolved_device": "cpu",
  "assessment_status": "files_validated",
  "assessment_files": {
    "retention_data": {
      "artifact_id": "old-scenes",
      "checksum": "sha256:<真实摘要>",
      "test_samples": 10,
      "sample_unit": "window_step",
      "test_windows": 5
    }
  }
}
```

完整成功报告会同时列出两份评估文件。`test_samples`不等于去重时间点，也未乘密场节点数。
实际配对指标按“窗口×时间步×节点”累计，每个测试窗口从零h/c开始；不能把文件计数当精度指标。
`files_validated`不等于已评估、独立性已验证或批准发布。预检仍列出设备容量、实际ONNX执行、训练质量、评估执行和发布审批等待检查项。

## 4. 错误与外部团队工作

| 原因码 | 外部处理 |
|---|---|
| `PARENT_NOT_SUCCEEDED` / `PARENT_ARTIFACT_*` | 核对父任务完成状态及制品完整性；不要自行补写算法内部文件 |
| `CANDIDATE_CONFIGURATION_INVALID` | 核对请求类型、预算、冻结配置和评估元数据 |
| `CANDIDATE_SNAPSHOT_INVALID` | 父张量、根拟合、配方/阶段/预算身份不符；交由算法侧检查，不回退到随机初始化 |
| `CANDIDATE_DATASET_INVALID` | 检查新增数据、固定摘要、有序坐标、真实新增训练内容与窗口/批量预算 |
| `CANDIDATE_RETENTION_DATA_INVALID` / `CANDIDATE_ADAPTATION_DATA_INVALID` | 分别定位旧/新场景评估文件；修正后重新预检 |
| `COMPUTE_DEVICE_UNSUPPORTED` / `INVALID_COMPUTE_DEVICE` | 本路径显式选择CPU；不静默切换设备 |
| `CANDIDATE_VALIDATION_BUSY`、`CANDIDATE_VALIDATION_TIMEOUT`、`CANDIDATE_VALIDATION_FAILED` | 展示“未完成检查”，按需稍后重试；不能当通过 |

外部后端负责版本化物化文件、摘要/用途记录、业务订单关联与用户权限，不维护算法内部快照。
前端显示检查范围、角色错误、窗口计数、CPU 限制及异步任务状态；用户修改数据/预算/父模型后应重新检查。
用户讲解：先检查新数据是否适合原空间基底和结构，再用父 LSTM 权重训练独立候选；空间变换不重拟合，原模型不覆盖，评估后由业务流程决定是否发布。

## 5. 执行、交付与重试

1. 用候选联检检查普通成功父或候选成功父；修改父模型、预算或数据后重新检查。
2. POST candidates 返回新单/Run 后轮询 `GET /jobs/{id}`；HTTP 202 仅受理，运行时会重新核对父制品和数据。
3. `GET /jobs/{id}/events` 查看 epoch；`GET /jobs/{id}/card` 读取 training/evaluation/assessment；成功后从 `GET /jobs/{id}/model` 下载 ONNX。
4. 每个候选均对自身新数据 test 窗口做真实 CPU ONNX 评估，报告逐变量与汇总物理误差。可选 assessment 再比较固定旧/新场景；报告 `review_required`，不参与训练选优，不自动发布。
5. `failed` 才可 POST `/jobs/{id}/retry`，只允许 reason/idempotency_key；保留同一订单、父数值身份、新数据、CPU 和总预算，只从本 Run 或直接重试来源读取完整 epoch。不能修改参数追加训练。
6. 已到最终 epoch 而导出/评估/任务收尾失败时，重试重新交付和评估，不再训练。成功落盘后仅清理本 Run 临时进度，原生模型、父 Run 和失败来源保留。

缺少完整 epoch 或检查点损坏/错绑时严格拒绝续训，不随机重启、不沿祖先链/全局索引找其它候选替代。
训练尚未保存任何 epoch 就失败时，应修正原因后新建候选；不要承诺所有失败均能续训。
`GET /jobs/{id}/checkpoint-validation` 的 `files_verified` 仅检查直接节点文件，不证明优化器/RNG/数据能恢复。
`run_end` 是训练日志事件，最终状态仍以 GET jobs 的持久化终态为准。

配对评估省略时 `assessment=null` / `assessment_status=not_requested`，候选自身 test 评估仍会执行。
候选汇总r2/rmse/mae/mape为逐变量宏平均，max_error为最大值，relative_l2为整体相对L2；
不能直接拿普通父的旧模型卡指标作配对比较，应读取同一固定窗口上的assessment结果。
`training.resumed_from_epoch` 和 `resume_source_job_id` 用于展示真实恢复结果；候选 ID 是稳定 order_id，而不是 Run ID。
每一代保留同一根 POD/RBF 拟合证据，分别记录当前数据和直接父身份，不把当前数据宣称成重新拟合基底。

“重新训练”使用 `/jobs/{id}/retrain`：复制配置时移除 incremental 和候选专用 seed，走 fresh 新拟合，不继承父权重；与候选、retry 分开。
当前 CPU 限定不影响普通 FieldSurrogate 原有设备策略；候选 GPU、跨环境逐位一致、真实业务数据验收未完成。
早期B3f的独立目标目录验收仅为历史证据。当前203候选在Windows/Linux Python3.8分别解包并实际检查算法来源，复用现有依赖；未安装、未部署，非干净环境或正式发布。
同版本号不能代替候选摘要，不能继承旧包通过数；当前身份和分批范围见[交付一致性](BASE-03b_安装交付一致性.md)。205的同模型ONNX配对/独立窗口参考证明计算口径，不证明候选收益或真实数据独立性；预检超时只覆盖直接子进程回收，不外推任意后代树停止资格。
