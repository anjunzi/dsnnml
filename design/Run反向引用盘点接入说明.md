# Run反向引用盘点接入说明

## 当前已实现范围（SAFE-02B，报告1.1）

`GET /jobs/{job_id}/references`无请求体，目标Run不存在返回404；支持当前服务中的各类Run，不仅CNN。
使用只读SQLite连接及一个读事务，扫描当前算法服务已持久化的生产单和Run记录，不访问模型文件、不启动训练、不迁移数据库。
包括已预留但尚未产生Run的生产单；不按Run成功/失败/取消过滤引用。

扫描7个已知字段：`source_job_id`、`parent_job_id`、`root_job_id`、`resume_source_job_id`、`source_run_id`、`root_run_id`、`resume_source_run_id`；不是全文字符串搜索。
它们用于来源、失败重试及谱系声明。相同字段可能出现在扩展元数据中，所以结果是保守的“声明命中”，不是已证明的文件依赖。自引用、谱系引用也会列出，不能按命中数决定可释放空间。订单声明归属其`reserved_job_id`，不推断同一订单其它Run继承这些声明；显式Run引用按自身记录解释。

在同一已提交快照中关联引用方状态，反向遍历已知字段图，间接引用每Run保留一条确定的最短链。去重/环路仅防止无限展开，不证明业务谱系合法，也不读取停止凭据或批准恢复。任何已知目标未登记为Run或预留Run时，保守返回`incomplete/REFERENCE_TARGET_UNRESOLVED`（即使缺失引用属于其它记录）。

## 返回字段

| 字段 | 含义 |
|---|---|
| status | scanned完成本次限定范围；incomplete未完整扫描；not_checked忙碌未开始 |
| schema_version / check_scope | 1.1 / persisted_known_run_reference_graph；原1.0客户端须更新scope判断 |
| references | 直接声明；owner_kind为production_order或run，owner_id为对应编号，owner_job_id为关联Run，owner_status为已提交状态，field/json_pointer为原记录位置，target_job_id为目标 |
| indirect_references | 已知字段图中距离≥2的声明可达Run，每Run一条最短chain（引用方→中间Run→目标），distance为边数；含owner_job_id/owner_status/target_job_id |
| target_status | 目标的持久状态；not_registered、unknown、not_observed均不是已停止 |
| scanned_records | 完整处理的记录数，部分记录中的已发现引用可能仍出现在结果中 |
| issues | 机器码及description_zh中文说明 |
| cleanup_allowed | 始终false；零命中不等于可删 |
| excluded_scopes | 未提交在途记录、文件内容、外部平台、其它引用字段、实时读者/下载及已知字段图之外依赖 |

状态为pending/running/canceling/succeeded/failed/canceled；缺少或不识别的状态显示unknown。`reserved_without_run`表示生产单已预留编号但无Run记录。pending不等于已经派发，failed/canceled也不证明进程已停止。直接列表按声明计数，间接列表按Run去重，两者不能直接相加当使用者总数。

订单和Run使用同一数据库快照，扫描过程中新增的引用只会出现在下一次扫描中。本结果不是后续删除锁，也不能用于跳过执行前重验。
返回内容不含原始订单/数据/权重或本地路径；JSON Pointer对`/`、`~`做标准转义。

## 预算与限制

每进程一个扫描槽，每表最多1000条记录、单记录最多1MiB、合计JSON最多8MiB、最多50000个值、JSON深度32、直接声明与间接结果合计最多256条、Pointer长度2048字符。已知引用边最多4096，链最多64条边，遍历复用同一次扫描结果并受共同时间预算约束。
5秒软时间预算包含SQL进度检查，SQLite忙等待0.1秒；不保证中断操作系统阻塞。超限/损坏/读取异常返回incomplete，禁止把部分结果显示成完整无引用结论。
不分页截断成“完整结果”；超限扫描的分批/分页方案尚未实现。不检查算法文件中的URI、外部业务数据库或跨服务依赖。

## 外部团队与下一步

前端可以展示引用来源列表、范围和未完成原因，不据此开放删除按钮。外部业务后端仍负责自己的资产引用与保留要求。
制品摘要预检与引用盘点是两个互补的只读观察；前者references_checked=false保持不变，后者也不证明文件完整。
已提供[CNN→LSTM只读清理预演](CNN-LSTM只读清理预演说明.md)，汇总文件验证、引用及不可执行保留组；它不是清理执行计划。[独立语义检查](CNN-LSTM制品保留与安全清理规范.md)已由SAFE-02A补固定合同的完整模型/优化器载荷及交付绑定，但不由本接口自动调用。全依赖、完整引用及并发提交协调仍未闭合；scanned且零命中仍不提供删除许可。

## 调用示例与页面处理

以下为HTTP请求行示例；把`run-example`替换为当前服务已知Run编号，不发送请求体。服务地址、认证与网关要求沿用[API接入总规范](API接入总规范.md)。

```http
GET /jobs/run-example/references HTTP/1.1
```

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/references"
```

服务地址与认证沿用接入配置；这里只传算法Run编号，不传业务数据库表名、路径或额外扫描字段。

| HTTP / status / issues.code | 页面与后端处理 |
|---|---|
| 200 / `scanned` / 无 | 展示本次已持久化已知字段的声明；零条仅表示限定范围未命中，不显示“无依赖” |
| 200 / `not_checked` / `REFERENCE_SCAN_BUSY` | 显示暂未扫描，可稍后重试；不要无间隔轮询 |
| 200 / `incomplete` / `REFERENCE_SCAN_LIMIT` | 标注已有结果为部分结果及限额原因；当前没有分页补全接口 |
| 200 / `incomplete` / `REFERENCE_SCAN_UNAVAILABLE` | 保留报告并排查数据库或记录读取问题；不新建缺失数据库或补造记录 |
| 200 / `incomplete` / `REFERENCE_TARGET_UNRESOLVED` | 已知字段有未登记目标；已有链仅为部分观察，须核对来源记录，不补造历史 |
| 404 / 通用错误响应 | 核对算法Run编号和服务地址 |

订单与Run在本次数据库读事务内一致，不代表盘点返回后仍无新引用，也不锁定后续训练/重试。任何状态下`cleanup_allowed`均为false。当前候选专项的实际范围见[演进计划](算法服务演进计划.md)，不能由演示JSON推定实际业务依赖已检查。

以下是响应字段节选（编号仅为示意，不是本轮真实任务）；其余字段以实际响应和OpenAPI为准：

```json
{
  "schema_version": "1.1",
  "check_scope": "persisted_known_run_reference_graph",
  "job_id": "run-example",
  "status": "scanned",
  "target_status": "succeeded",
  "references": [
    {
      "owner_kind": "run",
      "owner_id": "retry-example",
      "owner_job_id": "retry-example",
      "owner_status": "failed",
      "field": "source_job_id",
      "json_pointer": "/source_job_id",
      "target_job_id": "run-example"
    }
  ],
  "indirect_references": [
    {
      "owner_job_id": "queued-example",
      "owner_status": "pending",
      "target_job_id": "run-example",
      "distance": 2,
      "chain": ["queued-example", "retry-example", "run-example"]
    }
  ],
  "cleanup_allowed": false
}
```

前端按`status`和`issues`显示完整/部分/未检查，`references`为空时显示“本次限定范围未命中”，不能显示“无依赖，可删除”。业务后端按`owner_kind`与`owner_id`关联自己的业务展示，不直接读取算法SQLite或修改其中记录；外部资产引用仍需自行维护。`incomplete`或`not_checked`可以提示排查限额/稍后重查，但不能将重查间的结果拼成原子、完整依赖图。
