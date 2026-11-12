# CNN→LSTM 只读清理预演说明

当前独立[语义检查](CNN-LSTM制品保留与安全清理规范.md)已由SAFE-02A扩展为特征、来源、完整模型/优化器载荷及最佳权重交付绑定；但本清理预演仍只汇总文件预检与引用声明，不调用语义接口，也不合并客户端上一次语义结果。即使另行检查得到semantics_verified，本接口仍blocked、cleanup_allowed=false；实际恢复、完整引用/协调及执行能力仍有缺口。当前候选及本轮实际验收见[交付基线](BASE-03b_安装交付一致性.md)和[计划首节](算法服务演进计划.md)；下方旧批次只作历史范围，不移用为当前资格。

## 当前能力（SAFE-02B）

SAFE-02B（2026-11-11）已实现引用方状态、有界间接链和不可执行保留计划；本轮实际回执见演进计划首节。下方可恢复隔离仍仅为设计，未提供执行能力，不得把未来隔离状态当成当前能力。

`POST /jobs/{job_id}/cnn-temporal-cleanup/preview`无请求体，目标Run不存在返回404。
从只读持久记录读取目标和来源，调用现有文件制品预检和引用盘点，复核前后观察并汇总阻断条件；不用缓存补造缺失权威记录。不调用cnn-temporal-semantics/validate，不重复构造文件扫描器，不修改数据库或制品，不生成删除/移动命令。
这是“为什么现在不能清理”的诊断报告，不是可执行清理方案。当前status始终blocked。

| 字段 | 含义 |
|---|---|
| cleanup_allowed / execution_supported | 固定false，无清理授权或执行能力 |
| observations_atomic | 固定false；文件读取和数据库盘点不构成跨资源原子快照 |
| estimated_reclaimable_bytes | 固定null，尚未计算可释放空间，不表示0字节 |
| checks | 两项检查的状态、错误码和引用声明数量；不重复返回原始记录、权重或路径清单 |
| blockers | code机器码、description_zh中文解释及scopes相关未验证范围 |
| retention_plan | 可空，固定CNN→LSTM的角色保留说明；其它合同、权威读取异常或观察变化时为null。不是文件清单或可执行计划 |

`retention_plan.kind=read_only_retention`，`isolation_supported=false`。`groups`取既有保留策略并补unknown_files，均为`decision=retain`；不表示对应文件一定存在。`reference_status_counts`按引用方Run去重（排除目标自引用），不会把同一订单/Run多次声明当多人使用；`indirect_reference_count`为间接Run数。`reference_scan_complete`只表示该次已知范围扫描完成，不代表全依赖已覆盖。`unverified_scopes`与`required_before_isolation`分别列未验范围和未来隔离前置条件。

没有actions、plan_id或删除目标列表。调用成功HTTP 200仅说明返回了报告，不说明可以清理。

## 阻断代码

| code | 原因 |
|---|---|
| CLEANUP_EXECUTION_UNAVAILABLE | 尚未提供清理执行和隔离恢复 |
| OBSERVATIONS_NOT_ATOMIC | 没有锁定后续生产提交、重试及文件变化 |
| RUN_NOT_SUCCEEDED | 目标不是成功Run |
| INSPECTION_CONTEXT_MISMATCH | 检查结果缺失或目标不一致 |
| ARTIFACT_INSPECTION_NOT_VERIFIED | 制品检查无效、未进行或未完成 |
| REFERENCE_SCAN_NOT_COMPLETE | 引用扫描未完整完成 |
| REFERENCE_DECLARATIONS_FOUND | 发现引用或谱系声明，需进一步判断保留义务 |
| INDIRECT_REFERENCE_DECLARATIONS_FOUND | 已知字段图含间接声明/祖先关系 |
| ACTIVE_OR_UNRESOLVED_USERS | 运行中、排队、取消中、仅预留或状态不明的引用方尚需保留 |
| AUTHORITY_UNAVAILABLE | 目标/来源权威记录或检查内容无法安全读取，不用缓存/文件补造 |
| RETENTION_NOT_APPLICABLE | 目标不是固定CNN→LSTM保留合同 |
| OBSERVATION_CHANGED | 前后目标、来源、引用或有效文件观察变化；retention_plan=null，须重新观察 |
| ARTIFACT_SEMANTICS_UNVERIFIED | 来源身份、模型/特征语义、数据或恢复等仍未验证 |
| REFERENCE_COVERAGE_INCOMPLETE | 未覆盖外部、文件内、在途及其它引用 |

零引用和files_verified不能抵消未验证范围。对非CNN组合等不适用目标，制品检查not_checked也作为阻断原因，不套用其它算法的清理规则。

## 预算与使用方式

每次制品预检沿用单槽、768MiB读取量和10秒软预算；每次引用扫描沿用单槽、8MiB JSON与5秒软预算。有效文件会复查一次，引用最多扫描三次，按顺序执行，故总成本可能高于旧的一次检查；不是整个请求10秒或5秒的硬截止，也不保证中断底层I/O。持久记录只读连接忙等待沿用5秒。未新增容量/SLA承诺。
复核仍无法排除检查后变化、值变化后恢复原值或其它读者活动。`observations_atomic=false`始终保留；本轮没有实现维护锁、持久围栏、缓存批准或隔离租约。
外部前端展示检查状态及阻断原因，必要时跳转原制品预检/引用盘点取得详细信息；不要因blocked显示“需要提权即可删除”，当前没有这种执行能力。
独立语义接口1.1已提供特征/来源与完整模型/优化器载荷校验，但没有在本次清理预演中执行这些检查；仍待全依赖/引用覆盖、执行前重验/协调、可恢复隔离和实际恢复验收。本预演不会因另一个接口已实现而自动缩减blockers，ARTIFACT_SEMANTICS_UNVERIFIED在本接口中仍适用；不得将不同时间的报告拼成删除授权。

## 调用示例与外部职责

以下为HTTP请求行示例；将`run-example`替换为已知Run编号，无请求体。只需要阻断汇总时直接调用本接口即可，不必先分别调用文件预检和引用盘点；需要明细时按需查看对应接口。若要检查特征、来源和模型/优化器载荷，须独立调用语义接口，并将其schema_version/check_scope/checks/pending_checks单独展示，不能把多个不同时刻的结果拼成原子清理授权。

```http
POST /jobs/run-example/cnn-temporal-cleanup/preview HTTP/1.1
```

可直接调用（按接入环境设置BASE_URL；沿用外部网关认证，不发送正文或删除参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-cleanup/preview"
```

HTTP 200时按`blockers`展示阻断原因；404时核对算法Run编号。遇到`REFERENCE_SCAN_NOT_COMPLETE`或`ARTIFACT_INSPECTION_NOT_VERIFIED`，查看相应原接口的错误码，排查后重新观察。不得把多次部分扫描拼成完整结果，或将`blocked`转换成可执行清理任务。

以下为响应字段节选，不是完整响应或真实任务证据；`blockers`另有模型语义、引用覆盖及其它未通过检查的动态说明：

```json
{
  "job_id": "run-example",
  "status": "blocked",
  "cleanup_allowed": false,
  "execution_supported": false,
  "observations_atomic": false,
  "estimated_reclaimable_bytes": null,
  "retention_plan": {
    "kind": "read_only_retention",
    "schema_version": "1.0",
    "isolation_supported": false,
    "reference_status_counts": {},
    "target_status": "succeeded",
    "reference_scan_complete": true,
    "indirect_reference_count": 0,
    "groups": [{"role": "training_recovery", "decision": "retain", "description_zh": "恢复检查点须保留。"}]
  },
  "checks": {
    "artifacts_status": "files_verified",
    "references_status": "scanned",
    "reference_declaration_count": 0,
    "artifact_issue_codes": [],
    "reference_issue_codes": []
  }
}
```

- 前端显示“暂不能清理”和具体`blockers[].description_zh`，不要提供执行、提权或定时删除按钮；空间估算显示“未计算”，不要将null改为0。
- 外部后端调用公开接口并转发状态，不生成算法目录删除任务，不把HTTP 200解释为清理批准。外部数据库/对象存储的业务保留策略由外部团队维护，不能覆盖算法恢复所需文件的保留义务。
- 数据团队保持原数据版本、摘要及物化位置可访问；预演没有重新读取外部数据，也不证明原数据可以移除。

2026-11-01固定74候选已在Windows/Linux各通过85项选择性检查：文件与关联预检51、保留11、引用盘点15、只读预演8，含上述公开HTTP路径及未知Run的404。使用微型不透明文件和测试数据库，无模型训练或模型内容反序列化；不冒充数值恢复、完整引用图、跨资源原子性或删除执行验收。实际回执与限制见[演进计划](算法服务演进计划.md)。

## SAFE-02B实施设计：只读计划与可恢复隔离

本轮已确认并沿用GET references和POST cnn-temporal-cleanup/preview两个现有接口，补齐只读观察及非执行性保留计划。不允许实际隔离、删除、迁移或修改训练恢复行为。不新增隔离/删除执行接口，不要求外部团队直接读取SQLite。

### 已核实的复用点与缺口

| 事项 | 复用源码证据 | 本轮补齐内容与限制 |
|---|---|---|
| 已提交运行中及排队记录 | run_references扫描production_orders/training_runs且不按终态过滤；job_manager._enqueue_run先持久化再向执行池提交 | 在同一读事务关联订单预留Run及Run状态。pending表示已提交待执行，不声称已经实际占用线程；订单有预留但无Run须单列，不作为无引用 |
| 恢复祖先 | 原FIELDS三字段；严格恢复及linux_search_lineage已有逐代证明 | 扩展7个已知字段，在有界已提交记录图追溯中间祖先。结果仅为声明可达性，不调用恢复校验、不读/补停止证明、不授予续训资格 |
| 交付依赖 | cnn_temporal_artifacts/links校验内部生成目录、公开产物、来源、阶段和检查点；publication固定映射公开路径 | 复用已有交付文件报告形成保留组；不因公开ONNX自包含而允许删除原生权重/检查点/内部提交目录，不把看似重复的文件当可释放空间 |
| 使用者与并发 | 当前引用事务只覆盖两张已提交表；FileResponse下载和SDK/外部进程不持有统一维护租约 | 明列在途提交、正在下载/加载、外部服务和未识别文件引用的覆盖缺口。读事务或前后观察不等于跨资源锁 |
| 非执行性计划 | cleanup_preview始终blocked且无actions/plan_id | 已增加分类保留原因、检查状态、证据范围及后续缺口；不返回移动/删除目标、路径命令、可执行令牌或可释放字节 |

只读盘点的限额保持：每表1000条、JSON合计8MiB、单条1MiB、值数50000、深度32、引用命中256、5秒软预算。新增链遍历也必须受共同预算约束；超限、记录损坏、身份冲突或缺失无法解释时标记未完成，不能以截断结果作零引用结论。不要逐祖先反复扫描整个库，也不要为扫描调用会初始化/迁移数据库的构造器。

### 非执行性计划应回答的问题

1. 哪些已提交Run/预留订单正在或可能使用目标；状态来自哪个本次数据库观察，而非缓存或客户端声明。
2. 哪些使用者通过中间恢复Run间接关联目标；保留能解释链路的有限编号，不把谱系声明等同于已证明文件依赖。
3. 哪些当前交付、训练恢复、来源与数据记录必须保留；未知文件及未覆盖引用统一保留。
4. 哪些检查未完成、哪些并发使用未覆盖；“无命中”“语义通过”和“成功交付”均不是隔离许可。

前端按“保留组—原因—检查状态—未验证范围”展示，外部后端仅转发观察，不创建清理任务。单次计划不是持久批准、租约或维护事务；后续变化会使其过期，不能拿旧结果直接执行。

### 可恢复隔离的后续执行设计（本轮不实现）

未来只有明确批准目标范围且完成以下条件后才可能开放；“设计完成”不等于这些机制已存在：

| 阶段 | 必须满足的条件 | 中断/冲突策略 |
|---|---|---|
| 拟定 | 服务端确定规范化所属路径、固定文件清单/摘要和受影响Run；禁止外部任意路径、宽泛目录或通配符 | 不修改文件；不完整即拒绝 |
| 预留 | 用持久维护代次/排他围栏与生产提交、retry、队列派发、来源读取、下载及SDK加载协调；外部存储需另有协议 | 未覆盖任一写入者/读者或停止证明不足，保持原位，不靠PID消失猜测 |
| 最终重验 | 围栏内重验引用、来源、累计预算所需证据及交付合同；不能继承旧只读报告 | 新引用/文件变化则撤销本次计划，不补造证据 |
| 隔离准备 | 服务私有、同卷、不可被下载路由当正常产物的区域；逐项写入原位置、目标位置、摘要、维护代次的持久意图 | 禁止覆盖既有文件。跨卷不当作原子移动，须另定复制/提交合同 |
| 隔离与登记 | 文件系统变更与SQLite不是同一原子事务；需可重入的逐项日志和明确提交点，未知结果保守保留 | 部分移动不得标记全部完成或释放空间；重启先核对实际两端字节，再协调恢复 |
| 回滚恢复 | 将同一批原字节恢复到原绑定位置，核对摘要和引用，登记完成后再解除围栏 | 原位已有不同文件、重复或缺失不能覆盖/删除，保持阻断并交维护者处理 |
| 最终删除 | 与隔离分离，另有保留期限、独立批准和新的最终重验 | 本轮不定义自动到期删除，不提供执行路径 |

仅测试新建临时目录和测试库的故障模型，不能迁移或删除用户Run；未来实际隔离授权也不自动包含删除。整机故障、跨服务租约、多主机共享存储和Windows重解析点/Linux符号链接均须独立验收，不能从SQLite单事务外推。

### 验收清单与剩余边界

本轮新增22项只读HTTP及2项最小真实CPU交付链；另复用既有只读文件、引用、保留和模态预演回归。状态与祖先声明为临时数据库夹具，不能冒充真实调度或恢复链。实际平台数与回执见计划首节；下一列表中的未来隔离执行仍未验收。

- 同一HTTP观察涵盖running、pending、取消请求中、终态以及有订单预留但无Run；不以失败/取消自动释放引用。
- 至少三代恢复声明，中间祖先、重复路径和环路均有界；缺失记录/超限不能报告完整无引用。
- 来源与交付保留组正确，公开下载产物与内部交付看似重复仍保留；不扫描任意外部路径或加载模型。
- 扫描中途新提交只在下一快照出现；报告明确非删除锁。后续隔离围栏只记录设计，不伪造执行验收。
- 缓存与持久状态不一致、只读数据库不可用、损坏JSON、大小/深度/结果限额、未知Run和不适用组合均按既有安全原则拒绝或标记未完成。
- HTTP前后数据库与制品字节不变；无新增训练、隔离目录、移动或删除操作，原SAFE-02A语义接口和严格恢复规则不变。
