# ADR-R3：远程节点传输与服务认证

状态：已接受；R4.1-R4.3 与 R4.4 TLS/容量第一阶段已实现（不代表 production remote 已启用）  
日期：2026-08-06  
当前执行状态以 [项目当前状态与交付基线](项目当前状态与交付基线.md) 为准。  
决策范围：DSNNML 独立算法服务内部的调度器与远程 Worker 之间

## 1. 决策摘要

首个生产远程执行版本采用 **Worker 主动拉取的 HTTPS 长轮询**：

- Worker 只向 DSNNML 内部控制面发起出站 HTTPS 请求，不由控制面直接连接 Worker；
- 任务、状态和取消继续使用现有 `RemoteNodeTask`、`RemoteNodeStatus`、
  `RemoteNodeCancelRequest` JSON v1，不在消息中传输训练数据或模型文件；
- 控制面连接必须使用 TLS 1.2 以上和双向 TLS（mTLS），证书身份经服务端映射到允许的
  Worker 池；普通请求头中的 `worker_id` 不能单独作为身份凭据；
- 输入、输出和检查点继续通过 `RemoteArtifactStore` 访问，凭据由 Worker 运行环境注入，
  不写入任务消息；
- 首个生产版本只支持 **单个 DSNNML 调度器实例 + 本地 SQLite 持久化控制面 + 多个 Worker**；
  SQLite 文件不得放在网络共享目录，也不得被多个调度器实例共同写入；
- R3 只冻结传输、认证、持久化和容量边界，不注册 `remote` 执行器。R4.1-R4.3 已完成账本、HTTP
  适配器和单槽生产 Worker；R4.4 已完成 mTLS/证书/监控/安全恢复、Ubuntu/Docker 宿主机隔离工具、
  独立 Compose 模板、区分原生 Linux 生产与 WSL 非生产 scope 的 11 项只读预检、严格目标证据记录生成器、统一证据验收和
  单调度器容量门禁；WSL2 + Docker 11 项非生产预验证已通过，目标物理机生产预检/隔离、告警与
  整合故障演练仍待实际执行，按组件开放属于 R5。

该选择优先复用项目现有 Python 3.8、FastAPI、httpx、JSON Schema 和 SQLite 能力，避免在尚未
验证 Worker 规模前引入消息代理。协议对象保持传输无关，达到升级条件后可更换共享数据库或
消息队列，而不修改 DAG、Runner 或外部业务 API。

## 2. 已知约束

1. 节点训练通常持续数分钟到数小时，HTTP 请求不能一直等待训练完成。
2. 控制消息较小；数据集、检查点和模型必须使用 URI 与 SHA-256 在带外传输。
3. GPU Worker 可能位于只允许出站连接的受限网络，控制面不应依赖 Worker 入站端口。
4. Worker 必须按自身空闲槽位取任务，不能把无界任务推到显存或本地队列。
5. 重放是正常情况；同一 `execution_id + idempotency_key + attempt` 不能重复训练。
6. 生产环境使用以镜像 digest 固定的 CPython 3.8 系列（当前 Linux 容器验证基线为 3.8.20；Windows 3.8.10 仅用于兼容回归）。现有 service 依赖已经包含 FastAPI/httpx；gRPC 位于独立推理
   可选依赖中；仓库没有 Redis、RabbitMQ、Kafka 或 Celery 运行基线。
7. 外部平台业务后端管理用户、业务订单和业务数据库；远程 attempt、租约和 Worker 状态属于
   DSNNML 算法服务内部数据，外部后端不建表、不轮询 Worker。

## 3. 方案比较

| 方案 | 长任务与断线恢复 | 背压 | 网络与运维 | Python 3.8/现有依赖 | 结论 |
|---|---|---|---|---|---|
| 控制面直接 HTTP 推送 Worker | 需要控制面发现并连接每个 Worker；断线后自行重放 | 需另做槽位和熔断 | Worker 必须开放入站端口，跨网段复杂 | 可复用现有依赖 | 不选 |
| Worker 拉取 HTTPS 长轮询 | 请求短生命周期；attempt 与租约由控制面持久化 | Worker 按空闲槽位领取，天然限流 | 只需 Worker 出站 HTTPS，无新增代理 | 完全复用 FastAPI/httpx/JSON | **选用** |
| gRPC 双向流 | 流式状态效率高，但重连后仍需持久化补偿和重放 | 流控较好 | 证书、代理、连接保活和 proto 演进更复杂 | 需把推理依赖引入训练服务 | 暂不选 |
| RabbitMQ/Redis/Kafka 等队列 | 可提供持久化投递；exactly-once 仍需 attempt 账本 | 队列和消费者并发可控 | 新增高可用代理、监控、升级和灾备 | 当前无依赖和运维基线 | 达到升级条件后再评估 |

消息队列不会自动解决训练幂等、旧 Worker 隔离、状态序号或产物一致性，因此当前阶段引入代理
不会替代 R0-R2 已定义的账本和校验逻辑。

## 4. 内部 HTTPS 操作

路径属于 DSNNML 内部接口，不进入面向外部平台的 OpenAPI，不允许前端或外部业务后端调用。
R4 可用独立端口或仅内部可见的路由组实现，但语义必须保持如下：

| 操作 | 建议路径 | 请求 | 成功响应 | 幂等语义 |
|---|---|---|---|---|
| Worker 登记/刷新能力 | `PUT /internal/remote/v1/workers/{worker_id}` | 实例 ID、运行时版本、组件能力、设备和可用槽位 | 服务端确认的 Worker 池与心跳参数 | 相同证书身份和实例 ID 可重复刷新 |
| 拉取任务 | `POST /internal/remote/v1/claims:poll` | Worker ID、能力摘要、空闲槽位、最长等待秒数 | `200 + RemoteNodeTask`；无任务返回 `204` | claim 在数据库事务内完成；同一 attempt 只归属一个有效租约 |
| 报告状态/续租 | `PUT /internal/remote/v1/attempts/{execution_id}/{attempt}/status` | `RemoteNodeStatus` | 已接受的最大 sequence 和待处理取消命令 | 相同 sequence 与相同正文可重放；相同 sequence 不同正文返回冲突 |
| 查询 attempt | `GET /internal/remote/v1/attempts/{execution_id}/{attempt}` | Worker 当前身份 | 权威 task、最新状态和待处理取消命令 | 用于 Worker 重启或响应丢失后的对账 |
| 确认取消 | `PUT /internal/remote/v1/cancellations/{cancel_id}:ack` | Worker ID | 已确认的 `RemoteNodeCancelRequest` | 同一 Worker 可重复确认；不能跨 attempt 或跨 Worker 确认 |

约束：

- 长轮询默认 20 秒，服务端必须允许 `1..30` 秒；客户端连接超时建议 5 秒，读取超时应大于
  长轮询时间至少 5 秒。
- 一个领取请求最多按 Worker 声明的空闲槽位返回任务；R4 首版可以固定每次最多 1 个。
- task/status/cancel JSON 单条上限 1 MiB，建议目标不超过 256 KiB；任何二进制内容必须走
  `ArtifactRef`。
- Worker 在 `lease_seconds / 3` 以内报告一次递增状态；网络抖动重试使用带抖动指数退避，
  起始 0.5 秒、上限 30 秒，并优先重放未确认状态。
- 状态响应可携带与当前 attempt 严格绑定的取消命令；取消延迟上限因此不超过一次心跳周期。
- 服务端时间是租约判定权威时间。Worker 本地时间仅用于日志，不能自行延长租约。
- 所有响应都要携带可关联的 `request_id`，日志不得记录证书私钥、Authorization、签名 URI
  查询串或对象存储凭据。

## 5. 持久化与一致性

R4 首版在现有 `control_plane.sqlite3` 内新增远程执行表，而不是让外部业务后端增加数据库：

| 记录 | 最少内容 | 一致性约束 |
|---|---|---|
| `remote_attempts` | attempt 身份、规范化任务摘要、状态、最大 sequence、Worker、租约、终态 | `(execution_id, attempt)` 唯一；`idempotency_key` 与任务摘要不可变 |
| `remote_status_events` | attempt、sequence、状态正文摘要、接收时间 | `(execution_id, attempt, sequence)` 唯一；相同序号不同正文冲突 |
| `remote_cancellations` | `cancel_id`、attempt 身份、原因、确认状态 | `cancel_id` 唯一；终态 attempt 不重新进入取消流程 |
| `remote_workers` | 证书身份、实例 ID、能力、槽位、最后活动时间 | 证书身份必须获准使用声明的 Worker 池和能力 |
| `remote_outbox` | 待汇总到 DAG/Job 的内部事件及投递状态 | attempt 状态与 outbox 在同一事务提交 |

claim、状态推进和 outbox 写入使用短事务，不在数据库事务中下载产物、调用 Runner 或等待网络。
进程重启后由账本恢复 queued/running/canceling attempt；租约过期的 attempt 必须先完成旧 Worker
隔离或确认其无法继续发布，再产生 `REMOTE_WORKER_LOST`，不能把同一个 attempt 直接分配给另一
Worker。需要重试时创建新的 attempt 和幂等键。

SQLite 只作为单调度器生产基线。出现以下任一条件时，必须先迁移到受支持的共享事务数据库，
再启用多个控制面实例：

- 需要控制面高可用或滚动升级期间同时运行两个调度器；
- 持续写入超过 20 次/秒，或 SQLite 写锁等待 p95 超过 100 毫秒；
- 活跃 Worker 超过 64、排队 attempt 超过 10,000，或单机恢复时间超过 30 秒；
- 运维要求跨主机自动故障转移或异地灾备。

消息代理仅在需要跨区域缓冲、远大于上述规模或已有成熟平台运维能力时重新评估；即使使用代理，
权威 attempt 账本仍需保留。

## 6. 服务认证与授权

### 6.1 控制面身份

- 生产环境必须使用 mTLS；服务端只信任专用内部 CA，拒绝过期、吊销、用途不符或未知 CA 的证书。
- 证书 SAN 中的服务身份映射到 Worker 池；请求正文的 `worker_id` 是实例标识，必须与该身份允许的
  池匹配，不能替代证书认证。
- 若 TLS 在受控反向代理终止，代理到应用的链路必须继续使用 mTLS，或使用仅本机/私网可达的受保护
  通道；应用只接受代理清除外部同名头后写入的已验证身份。
- 证书建议不超过 90 天，轮换时至少允许新旧证书重叠一个最长任务周期；撤销 Worker 时同时停止
  新 claim，并隔离其有效租约。
- R4 不使用用户 JWT、平台登录令牌或静态共享 API Key 代替 Worker 身份。

### 6.2 产物权限

- `RemoteNodeTask` 不携带长期密钥、数据库连接串或用户令牌。
- `RemoteArtifactStore` 的凭据由 Worker 进程通过工作负载身份、主机密钥库或运行时凭据提供器注入。
- Worker 只允许读取当前 attempt 声明的输入摘要，只允许向该 attempt 的受控输出前缀执行不可变
  发布；成功或终态后按保留策略撤销临时权限。
- 如果部署环境只能使用签名 URI，签名有效期必须覆盖预期下载/上传窗口且尽量短；日志和状态消息
  必须删除查询参数。签名过期映射为可审计的物化错误，不能自动扩大权限。

## 7. 背压、容量和可观测性

首个 R4 验收基线不是业务承诺，而是启用 production remote 前必须通过的最低门槛：

- 64 个注册 Worker、32 个并发运行 attempt、1,000 个排队 attempt；
- 20 次/秒 claim/status 混合短时突发持续 5 分钟；
- claim 与状态写入 p95 小于 500 毫秒、p99 小于 1 秒，无重复 claim、状态回退或账本冲突丢失；
- 控制面重启后 30 秒内恢复账本，并正确处理重放、未确认状态和到期租约；
- Worker 断网、宕机、证书撤销、取消超宽限期、对象存储失败和控制面重启均有自动化演练；
- 队列深度、claim 等待时间、活跃租约、续租延迟、过期租约、重放次数、状态冲突、取消延迟、
  物化字节数和错误码都可观测。

控制面按 capability、加速器类型和空闲槽位匹配任务；没有能力匹配时任务保持 queued，并在达到
策略阈值后报告 `REMOTE_CAPABILITY_UNAVAILABLE`。Worker 不得本地缓存尚未获得租约的任务。

## 8. 故障恢复规则

| 故障 | 恢复规则 |
|---|---|
| claim 响应丢失 | Worker 用 attempt 查询对账；服务端重复 claim 不创建第二个 attempt |
| 状态响应丢失 | Worker 重放相同 sequence 和正文；服务端返回已接受序号 |
| 状态乱序 | 低于最大 sequence 的已知重放可确认；未知或正文冲突必须拒绝并审计 |
| Worker 断网/宕机 | 租约过期后先隔离旧 Worker，再终结当前 attempt；重试创建新 attempt |
| 控制面重启 | 从 SQLite 恢复 task、状态、取消和 outbox，不从内存猜测状态 |
| 对象存储暂时失败 | 按错误码和退避策略重试当前 I/O；不得绕过摘要或扩大权限 |
| 证书过期/撤销 | 停止领取和续租，隔离有效运行；不能降级为匿名或静态共享密钥 |
| 取消命令重放 | 以 `cancel_id` 幂等处理；终态不回退，返回既有终态 |

## 9. 对外团队影响

- 外部平台后端：现有生产单、`GET /jobs/{id}`、SSE、取消、重试和产物接口不变；不新增 Worker
  数据库、Worker 轮询或节点级接口。部署团队只需提供 DSNNML 内部网络、证书和存储身份配置。
- 前端：不新增主机、队列、Worker、证书或远程执行参数。仍展示 Job/阶段的汇总状态和稳定错误。
- 算法团队：R4.1-R4.3 及 R4.4 mTLS、证书、监控、安全恢复、通用隔离适配器、Ubuntu/Docker
  宿主机隔离工具、独立 Compose 模板、分 scope 的 11 项只读预检、严格目标证据记录生成器、13 类记录自动组装器、写入前完整校验的一体化封存入口、首版告警规则和单调度器容量门禁已完成；
  WSL2 + Docker 非生产预验证已通过，目标物理机实证及 D5/D6
  整合故障演练由算法团队与部署运维共同补齐，并在通过 R4 门禁前保持 `remote` 未注册。

## 10. 后续实施顺序

1. R4.1：已完成独立 `remote_control_plane.sqlite3` 的 attempt/status/cancel/worker/outbox 事务仓库、
   原子 claim、租约到期识别、重放冲突和跨重启恢复；未修改生产单数据库，也未注册 remote。
2. R4.2：已完成独立内部 ASGI 应用、可信 mTLS scope 身份边界、静态 Worker 授权、长轮询、状态/
   attempt/取消传输和强制 HTTPS/mTLS 配置的 httpx Worker 客户端；普通请求头不能伪造身份，路由
   不进入业务 OpenAPI，claim 响应重放不重复占槽。
3. R4.3：已完成独立单槽 Worker、本地 SQLite 接收/回执与跨重启对账、服务端时钟校准心跳、
   Runner spawn/父死亡隔离、超宽限期强制取消和 HTTPS 对象网关适配器；断网、重启、取消、
   停止、时钟偏差、物化失败和真实子进程测试通过。
4. R4.4：mTLS 监听、证书链/轮换/撤销预检、监控、安全恢复、通用隔离适配器、Ubuntu/Docker 宿主机隔离工具、独立 Compose 模板、分 scope 的 11 项只读预检、严格目标证据记录生成器、13 类记录自动组装/结论推导/摘要计算工具、写入前完整校验的一体化封存入口、首版告警规则和 64 Worker/32 活跃/1,000 排队/20 次每秒持续 5 分钟容量门禁已完成；生产门禁逐份校验环境、版本、场景、kind、时间窗、结论和附件哈希。WSL2 + Docker 非生产预验证已于 2026-08-11 重跑通过，封存入口在最终写入前拒绝 WSL，继续目标物理机原生 Ubuntu/Docker 生产预检/实机隔离及 D5/D6 整合演练，仍不注册 remote。
5. R5：仅按服务端组件白名单灰度启用，并与 `inline/node_process` 做结果和产物一致性验收。
