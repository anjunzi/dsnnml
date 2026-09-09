# DSNNML V4 统一模型生产设计

状态：当前产品与研发共同基线  
版本：4.5  
适用对象：产品、算法、后端、前端、测试、交付与用户培训

## 1. 产品结论

DSNNML 是独立部署的模型生产算法服务。外部平台通过 API 提交一张生产单，DSNNML 完成数据
适配检查、训练或拟合、端到端评估和模型导出，并返回运行状态、模型卡和交付物。

核心口径：

> 一张生产单生成一个模型版本。模型内部可以由神经网络、物理约束、降维和重构组件组成；
> 多个已发布模型之间的联合仿真由外部试验平台负责。

旧版“神经网络生产线/降维生产线”“主模型/辅助模型”“按科目打包”的说法不再用于新产品。

实现边界：本仓库是完整、可独立部署的算法服务，已经提供算法控制面、生产形状、
ONNX/bundle 交付和 gRPC 推理。内部 SQLite、任务目录和本地 Artifact 由算法服务自行维护；
业务数据库、对象存储、权限、资产发布、部署、业务调度和正式 UI 属于外部平台，不计入本项目
完成度。WBS 中保留这些事项只是为了给外部团队分配和验收集成工作。
组件级实现状态见 `../组件开发台账.md`，负责人、依赖和验收状态以
`DSNNML_V4实施WBS.md`/`神经网络_WBS分解.xlsx` 为准。
可直接交付团队执行的步骤分别见
[外部后端对接实施指南](外部后端对接实施指南.md) 和
[外部前端对接实施指南](外部前端对接实施指南.md)。

## 2. 用户与价值

| 用户 | 目标 | 平台提供 |
|---|---|---|
| 建模工程师 | 快速生产可信代理模型 | 场景模板、生产向导、训练和端到端评估 |
| 算法工程师 | 设计可复用组合配方 | 组件目录、图编辑器、参数和约束配置 |
| 试验/仿真工程师 | 获取接口稳定的模型 | 模型卡、当前 ONNX/bundle/gRPC；FMU 规划状态 |
| 平台管理员 | 管理算力、版本和部署 | 队列、权限、审计、发布、部署和监控 |

### 用户价值话术

“把历史试验或仿真数据交给平台，选择一个模型方案并确认质量要求，平台会像工厂一样完成
预检、训练、质检和打包。无论内部使用了几个算法组件，最终得到的都是一个可追溯、可部署的模型。”

## 3. 产品边界

### 负责

- 输入对象登记、质量和版本；
- 模型组件图、配方版本和数据端口绑定；
- 单组件与多组件模型生产；
- 训练期 PINN/守恒约束；
- 阶段执行、端到端评估、模型卡和导出；
- 生产单、运行、资产版本和部署记录。

### 不负责

- 多模型运行时连接与联合仿真；
- 外部试验系统的时序总线和工况编排；
- 在用户未确认时自动发布；
- 将尚未接入 Runner 的算法当作可生产能力。

## 4. 产品不变量

1. 一张 `ProductionOrder` 只声明一个最终模型资产。
2. 生产单保存不可变配方快照、数据版本绑定和验收标准。
3. 一张订单可产生多次 `TrainingRun`，每次重训必须记录来源。
4. PINN 默认是附着于可训练网络节点的训练约束，不是独立推理模型。
5. 模型图必须无环，且只有一个最终输出节点。
6. 多组件模型必须通过端到端验收，子组件通过不能替代整体通过。
7. 能力状态分为 `production/library/planned`，前端不得自行推断。
8. 模型资产按接口和能力标签分类，不按“神经网络/降维”互斥分类。

## 5. 领域模型

```text
ComponentDefinition ──构成──▶ ModelGraph / RecipeVersion
                                  │
DataObjectVersion ──端口绑定───────┤
AcceptanceProfile ──阈值快照───────┤
                                  ▼
                          ProductionOrder
                                  │ 1:N
                                  ▼
                            TrainingRun
                                  │ 选择一次成功运行发布
                                  ▼
                     ModelAsset ──1:N── ModelVersion
                                               │
                                               ▼
                                       Deployment / Delivery
```

### ComponentDefinition

组件的名称、种类、参数 Schema、默认值、节点使用契约、是否可训练、训练模式、交付格式和生产
状态。组件定义是可复用类型，不等于配方中的节点实例；端口属于带 `contract_id` 的使用契约，
而不是组件全局唯一属性。同一 `PODReducer` 可在独立降维中输出 `bundle`，也可在显式场代理中
输出 `coefficients`。交付格式描述最终资产能力，不能代替节点输出端口。

### ModelGraph / RecipeVersion

用户确认的模型内部组件图。`staged` 按拓扑分阶段执行；`joint` 表示可微组件联合反向传播，
当前只对明确支持的组件开放。

### DataObjectVersion

不可变输入版本。类型可为时序/表格数据、高维快照、LTI 状态空间或后续扩展类型。

### ProductionOrder

用户的生产意图，包含配方快照、命名数据端口绑定、验收标准、创建人和一个最终资产声明。

### TrainingRun

订单的一次执行尝试，包含状态、阶段、日志、指标、产物和错误。失败后可基于原快照重试。

### ModelAsset / ModelVersion

模型系列与发布版本。版本保存接口契约、能力标签、血缘、模型卡、交付物和当前部署状态。

## 6. 状态机

### 生产运行

```text
pending → validating → running → evaluating → succeeded
   │           │          │           │
   └───────────┴──────────┴───────────┴→ failed
               running → canceling → canceled
```

当前算法控制面实现 `pending/running/canceling/succeeded/failed/canceled`：排队任务可原子
取消，运行任务由阶段、epoch 和 batch 安全点协作停止。可选 spawn 隔离进程支持取消宽限期
后的进程树终止、整体运行硬超时和服务关闭回收：Windows 使用 Job Object，POSIX 使用独立
进程组，失败时回退为直接进程终止并在 `process_termination` 留痕。`validating/evaluating`、
目标环境 GPU 驱动资源验收仍是平台后端与算法 Runner 的后续目标。LSTM 与 GNN 已在完整
epoch 后写入原子代际断点，失败重试可恢复模型、优化器、调度器、训练历史和早停状态；
FieldSurrogate 同时恢复 DataLoader 与 Torch 随机状态。

### 模型版本

```text
workspace → ready_to_publish → published → deployed
    │               │              │
    └───────────────┴──────────────┴→ archived
```

`succeeded` 只表示生产运行成功，不等于已发布。

## 7. 模型图和执行语义

### 节点类型

| kind | 示例 | 执行语义 |
|---|---|---|
| `neural_network` | LSTM、GNN | 训练或加载网络 |
| `physics_constraint` | 质量、动量、单调约束 | 绑定目标网络，仅训练期作用 |
| `reduction` | POD、DMD、Krylov、BT | 拟合低维表示或降阶模型 |
| `reconstruction` | POD Decoder、RBF | 将网络输出映射到最终物理场 |
| 后续扩展 | 变换、融合、输出封装 | 显式端口和版本契约 |

### 训练模式

- `staged`：按拓扑阶段拟合、冻结、训练、重构和评估；V4 当前主路径。
- `joint`：支持反向传播的组件联合训练；必须逐组件声明支持，不做任意图承诺。

### 阶段可观测

每个事件和结果至少能定位：

- `stage_id`
- `node_id`
- `component`
- 状态、起止时间、指标、产物和错误

前端不能假设每个阶段都有 epoch，也不能把多阶段任务压成一条训练曲线。

## 8. 能力矩阵

| 配方 | 组件图 | 当前状态 | 说明 |
|---|---|---|---|
| 时序黑匣 | LSTM | production | ONNX；FMU 仅模拟自检且尚未打包 |
| PINN 时序黑匣 | LSTM + 训练约束 | production | 约束绑定 LSTM |
| 畸变场代理 | POD→GNN→POD Decoder | production | 可附加质量/动量约束 |
| POD+LSTM+RBF | 单复合节点 FieldSurrogate | production | 固定内部组件；时序 NPZ；有状态 ONNX |
| 纯 POD/DMD | 单节点 Reducer→留出评估→bundle | production | 本地 Parquet 快照；离线包，不承诺 ONNX/FMU |
| Krylov/BT | 单节点 Reducer→频响/H2 评估→ROM bundle | production | 稳定 LTI `.npz`；Krylov 当前限单输入 |
| RBF 空间重构 | 单节点 RBFLifter→独立验证→ONNX | production | 固定源/目标坐标；生产拟合当前限 CPU |
| 旧主辅组合 | LSTM + 场代理 | compatibility | 只保留旧配置运行 |
| TransformerAnomalyDetector | 单节点离线窗口检测 | production | 正常训练、独立正常校准、带标签测试及 ONNX；支持完整 epoch 续训，无因果/FMU 承诺 |
| CNNFieldEncoder | 单节点监督网格回归 | production | 六数组 NPZ、CPU/CUDA、验证选优、完整 epoch 续训与目标向量 ONNX；无特征组合 |
| SACAgent | 单模型或组合 | library | 待环境、状态/动作/奖励、安全边界、Runner 和验收 |
| 任意联合训练图 | 任意 DAG | planned | 不在当前版本承诺 |

结构合法不等于可生产。`POST /model-graphs/validate` 同时返回 `valid` 和
`production_ready`，并返回 `delivery_capability`。`downloadable_formats` 表示真实产物，
`readiness_checks` 表示兼容性自检，`planned_formats` 不得用于开放下载或发布按钮。当前
实时模型只生成 ONNX；FMU 模拟器不会生成 `.fmu`。

## 9. 信息架构

### 9.1 数据管理

所有输入对象的唯一入口：

- 登记对象并生成不可变版本；
- 展示 `data_quality`；
- 维护变量、单位、范围和字段映射；
- 生产提交时执行绑定配方后的 `training_fit`。

### 9.2 模型生产

统一生产向导：

1. 选择场景模板或已有配方；
2. 绑定命名数据端口；
3. 查看只读组件图和执行阶段；
4. 调整本单允许的参数；
5. 确认验收标准；
6. 汇总并提交。

普通用户不必进入图编辑器。提交页不允许临时上传未登记数据。

### 9.3 任务中心

- 统一队列与筛选；
- 预检、阶段进度、训练曲线、资源和错误；
- 端到端评估；
- 调参重训、重试和取消；
- 成功后显式发布。

### 9.4 模型资产库

- 系列→版本；
- 组件摘要和能力标签；
- Order→Run→Data→Recipe 血缘；
- 指标、模型卡、交付物、部署和交付记录；
- 版本对比、归档和回滚。

### 9.5 服务与接口

只允许部署已发布且交付检查通过的模型版本。展示模型接口，不暴露内部算法图给普通调用方。

### 9.6 模型配方

专业工具：

- 组件面板来自后端能力目录；
- 图画布、节点属性、端口和约束绑定；
- 保存草稿前做结构校验；
- 提交前必须生产就绪；
- `library` 组件可浏览，但明确标注“尚未接通生产”。

## 10. 独立服务与外部团队职责

### 外部平台后端

- 业务领域对象数据库与对象存储；
- 面向前端的配方/订单/运行/资产 API；
- 幂等、鉴权、审计和错误码；
- 调用 DSNNML 的提交、状态、SSE、取消、重试、产物和推理接口；
- 发布、签名校验、部署和监控；
- 保存业务对象与 `order_id/job_id` 映射，不直接访问算法服务内部 SQLite 或任务目录。

### 外部前端

- 按领域对象而非算法目录组织页面；
- 统一生产向导和图编辑器；
- 数据端口、阶段、错误和血缘可视化；
- 任务详情中的短路重训；
- 资产版本和服务部署操作；
- 明确展示“可生产/仅算法库/规划中”。

### DSNNML 算法服务

- 独立 HTTP/gRPC 服务、内部任务持久化和运行生命周期；
- 组件能力与参数契约；
- 图校验、执行计划和节点 Runner；
- 约束装配、训练/拟合、端到端评估；
- 模型卡、事件、阶段、导出、兼容性和性能检查；
- 为外部团队提供接口、状态机、错误码和联调验收指导，不实现其业务代码。

## 11. API 和文件契约

新主接口：

- `GET /capabilities/components`
- `POST /model-graphs/validate`
- `POST /production-orders`
- `GET /production-orders`
- `GET /production-orders/{order_id}`
- `POST /jobs/{job_id}/cancel`
- `POST /jobs/{job_id}/retry`
- `GET /jobs/{job_id}` 及事件、卡片、ONNX 模型和降维 bundle 端点

兼容接口：`POST /jobs`。

关键文件：

- `production_order.json`
- `events.jsonl`
- `card.json`
- `stages/*.json`
- ONNX/bundle 实际产物、FMU 自检或规划状态
- `.sig`

HTTP、proto 与公开文件契约分别以 OpenAPI、`.proto` 和 `contracts/*.schema.json` 为机器可校验
基线。文件 Schema 只冻结后端和前端真正依赖的最小字段并允许扩展；破坏性变更需要升级业务
`schema_version` 并同步消费者。详细线缆说明见 `dsnnml/service/README.md`、
`dsnnml/inference/README.md` 和 `contracts/README.md`。

核心 HTTP 请求/响应字段由 Pydantic `Field(description=...)` 直接写入运行时 OpenAPI，说明用途、
状态取值、可空条件、血缘/审计语义和内部字段限制。后端应从 `/openapi.json` 生成类型或查看
Swagger，不另建手写字段表；description 是讲解文本，不能替代 Schema 类型、必填性和错误码判断。

## 12. 非功能要求

| 维度 | 要求 |
|---|---|
| 可追溯 | 订单、配方、数据、运行、资产和部署可双向追踪 |
| 幂等 | 提交、发布、部署支持安全重试 |
| 可恢复 | 服务重启不丢业务状态，阶段结果可按指纹复用 |
| 安全 | 最小权限、审计、签名、TLS/mTLS、对象访问隔离 |
| 可观测 | 队列、阶段、资源、错误、推理延迟与漂移 |
| 可扩展 | 前端从能力目录与 Schema 生成，不硬编码算法清单 |
| 真实性 | 合成测试、目标硬件测试和真实数据验收明确区分 |

## 13. 用户讲解脚本

### 30 秒版本

“DSNNML 是模型生产平台。您选数据和模型方案，确认质量标准后提交生产单。平台自动完成
预检、训练、评估和打包，达标后由您发布成一个模型版本。模型内部可以组合神经网络、物理
约束和降维，但交付给仿真系统时仍是一个接口清楚、可以追溯的模型。”

### 演示顺序

1. 数据管理：解释“原料有版本”；
2. 模型生产：解释“一单一模型、内部可组合”；
3. 任务详情：解释“每一步可观察、失败可定位”；
4. 资产库：解释“成功运行不等于已发布”；
5. 服务接口：解释“内联 FMU 与远程 gRPC 的边界”。

## 14. 已决策与待决策

### 已决策

- 一单一模型；
- 模型内部允许组合；
- 多模型联合仿真在外部平台；
- 新前端采用统一生产向导；
- PINN 作为网络训练约束；
- 能力状态由后端目录提供；
- 发布是显式动作。

### 待产品/架构会议确认

1. 单用户部署是否仍需保留发布权限角色，为未来多人模式预留；
2. 一个资产系列的命名唯一性、分支版本和“当前生效”规则；
3. 隔离 worker 的默认取消宽限期/整体超时，以及 GPU 驱动资源回收验收口径；
4. 发布签名算法、密钥托管、轮换和验签失败处置规则；
5. gRPC 服务是平台集中托管，还是随项目私有部署；
6. Python 3.8 已确认为生产基线；未来停止支持必须作为独立架构决策，不得随依赖升级隐式发生。

验收模板归属已经确定：算法负责人维护数学定义，产品负责人维护用户口径，双方共同版本化；
项目可直接收紧阈值，放宽阈值必须审批并审计。错误码、验收 v1/v2 结构和前后端处理规则见
`design/DSNNML_V4错误码与验收标准规范.md`。

算法服务当前已实现 v1/v2 验收执行器和 `GET /capabilities/acceptance-metrics`：提交时校验已知
指标、固定方向、有限阈值、作用域和单位；物理量单位与 ArtifactRef
`metadata.variable_units` 交叉验证。运行成功后在 Job 与模型卡中写入逐项实际值、
`acceptance_status` 和 `publishable`；必选项失败使用 `ACCEPTANCE_FAILED`，可选项只告警，均不
把成功训练改写为失败 Run。外部平台仍负责模板版本、阈值放宽审批和审计。

Python 兼容决策已落实：`pyproject.toml` 声明 Python ≥3.8，Ruff 按 `py38` 检查；
基线机器使用 `C:\Users\anjun\Desktop\python_3.8\python.exe`，现有 `.venv38` 的
`home` 已确认指向该 CPython 3.8.10 win64 解释器。它只用于 Windows 兼容回归；生产 Linux
容器当前验证基线为 CPython 3.8.20。解释器绝对路径只属于部署配置，不进入
业务代码和跨环境契约。`requirements-py38.txt` 锁定其已验证依赖，核心安装移除了未直接使用的
MLflow 和可选 `onnxsim`。FastAPI 路由使用 3.8 可运行时求值的 `typing` 注解，Torch 2.4
通过兼容层保持 ONNX 导出语义。CPython 3.8.10 全量回归与 Ruff 检查通过；2026-09-08
组合回归基线为 1004 passed、1 skipped；Windows `spawn` 测试窗口已覆盖 Torch
导入成本，8 项隔离进程测试和全量高负载回归均通过。后续以
[项目当前状态与交付基线](项目当前状态与交付基线.md) 为准。

## 15. 当前实现入口

- 领域契约：`dsnnml/domain/model_graph.py`
- 产物与端口绑定：`dsnnml/domain/artifacts.py`
- 生产形状：`dsnnml/domain/execution.py`
- 组件目录：`dsnnml/domain/component_registry.py`
- 约束注册表：`dsnnml/training/constraint_registry.py`
- HTTP 控制面：`dsnnml/service/app.py`
- 节点执行接口与注册表：`dsnnml/service/node_runner.py`
- 每节点执行适配器协议与注册表：`dsnnml/service/node_adapter.py`
- 显式场代理节点适配器：`dsnnml/service/graph_field_adapters.py`
- 节点执行器选择策略：`dsnnml/service/node_executor_policy.py`
- 节点执行后端协议与注册表：`dsnnml/service/node_execution_backend.py`
- 内部远程节点执行协议：`dsnnml/service/remote_execution_protocol.py`
- 内部远程产物物化器：`dsnnml/service/remote_artifact_materializer.py`
- 内部远程执行本机闭环：`dsnnml/service/remote_loopback.py`
- 内部远程执行持久化账本：`dsnnml/service/remote_execution_repository.py`
- 内部远程 Worker 本地回执：`dsnnml/service/remote_worker_repository.py`
- 内部远程生产 Worker：`dsnnml/service/remote_worker.py`
- HTTPS 对象网关适配器：`dsnnml/service/remote_artifact_store.py`
- 独立 Worker 命令行：`dsnnml/service/remote_worker_cli.py`
- 远程传输与服务认证决策：`design/ADR-R3_远程节点传输与服务认证.md`
- 独立节点工作进程执行器：`dsnnml/service/node_worker.py`
- 当前 Runner：`dsnnml/service/runner.py`
- LSTM 图原生训练快照：`dsnnml/service/blackbox_execution.py`
- 独立降维执行：`dsnnml/service/reduction_execution.py`
- 示例配方：`configs/recipes/`

当前生产路径已建立统一节点执行上下文、结果、注册表和错误边界。`LSTMBlackbox` 作为单节点
执行；场代理按 `PODReducer → GNNTopologyModel → PODDecoder` 三节点执行；POD/DMD 与
Krylov/BT 按 `reduction` 单节点形状执行；旧组合配置复用相同节点实现。生产单已支持
`node_id.port → ArtifactRef`，提交时校验外部输入端口、内部边冲突和 SHA-256 格式；本地
Parquet 可直接绑定黑匣数据加载器或 `snapshots` 降维输入，远程 URI 不由算法服务下载。纯
POD/DMD 使用前 80% 时间快照拟合、后 20% 留出评估，交付包含清单、Torch 检查点和报告的
`reduction_bundle.zip`，并通过独立 `/bundle` 端点下载，避免前端误认为 ONNX/FMU。独立
POD/DMD/Krylov/BT/RBF、固定 FieldSurrogate，以及声明 `training_data`、输入变量和输出变量的
完整 LSTM/PINN 和显式 POD→GNN→Decoder 图已不再依赖 `config_path`。图原生 LSTM 由节点
参数和 ArtifactRef 构造内部类型化训练快照；图原生 GNN 从同一 NPZ 的 `conditions/fields`
构造带固定随机种子的训练/验证/留出切分，POD 只拟合训练集。两者继续复用原训练器、检查点、
模型卡和 ONNX 导出链；不完整的存量图和旧组合仍通过该字段兼容未迁移配置。图校验以
`requires_legacy_config` 明确该要求，缺失必需配置会在入队前拒绝。显式 GNN 的 POD/GNN
节点现已把具名输出端口发布为带 SHA-256 的 `ArtifactRef`，下游节点按图边解析输入；阶段清单
记录 `output_artifacts`，下游执行指纹使用稳定的内容身份，跨 Run 导入时可重写本地 URI。
显式图的 GNN 从 POD 输出重建 reducer、拟合报告和系数；Decoder 从自包含的 GNN v2 输出
重建 GNN 与 POD，不再继承上游阶段的活动模型对象。制品契约版本进入执行指纹，旧缓存会
安全重建。节点执行边界现已抽象为 `NodeExecutionEnvelope` v1，包含图/节点/阶段身份、声明
端口、节点参数、输入引用和执行指纹；它可以从任意已规划节点构造，并由注册表在不持有完整
`GraphExecutionProfile` 时执行。阶段清单保存同一信封快照，公开 Schema 位于
`contracts/node-execution-envelope.schema.json`。本地 `JobContext`、设备句柄和活动模型对象不
进入信封。所有生产节点现构造并内联消费 `NodeExecutionRequest` v1；其
`NodeRuntimeResources` 只描述 Run、已物化工作目录、设备和 JSON 元数据。独立
`NodeProcessExecutor` 使用 Windows `spawn` 重建同一请求，结果也必须 JSON 化，并由父进程处理
阶段缓存、协作取消和超时。节点工作进程在执行训练逻辑前先加入 Windows Job Object 或 POSIX
独立进程组；强制取消、节点硬超时和异常清理均请求整树回收，失败时降级为直接进程终止。
对应阶段清单以可选 `process_termination` 记录请求范围、实际后端、回收结果、退出码和错误；
Windows 下的强制取消与硬超时均有真实孙进程心跳停止测试。公开请求 Schema 位于
`contracts/node-execution-request.schema.json`。独立 POD/DMD/Krylov/BT/RBF、固定 `FieldSurrogate` 与
显式场代理全部三个节点和完整图原生 LSTM/PINN 已不再读取本地 `payload`，默认通过该节点进程执行；阶段清单以 `execution_runtime`
记录 Run、设备和执行方式，明确不保存 `workspace_uri`。FieldSurrogate 的运行覆写、模型相对路径
和直接来源 Run 由受控运行时元数据提供，路径解析会拒绝工作目录越界、伪造 Run 名和非同级来源。
显式 POD 节点在工作进程中从 NPZ ArtifactRef 二次校验输入、按确定性切分元数据选择训练行，
并生成带摘要的自包含 POD 检查点；GNN 节点在工作进程中从条件 NPZ、POD 制品和受控训练元数据
重建模型、PINN 约束及 epoch 恢复状态；Decoder 从 GNN v2 制品与再次校验的源 NPZ ArtifactRef
重建留出评估、模型卡、ONNX 和 FMU 自检状态；完整 LSTM/PINN 从 JSON 训练快照、Parquet
ArtifactRef 与受控恢复来源重建训练及交付状态。旧 YAML/旧组合兼容路径仍由进程内请求执行。
失败 Run 的任务级原样重试入口
已落地：创建新 Run、复制原执行
快照并记录 `source_job_id/root_job_id/attempt`，同一来源的幂等请求在重启后不会重复创建。
重试 Run 现在可沿直接 `source_job_id` 导入已验证的 POD/DMD/Krylov/BT/GNN 阶段产物；每个文件先在来源目录
完成身份、指纹和 SHA-256 校验，再原子复制到新 Run，避免跨任务目录直接加载。全部图原生
生产形状现已完成节点进程化，整 Job 与节点两层均有进程树回收证据。通用
`StagedDagExecutor` 已按计划阶段和 `node_id` 调度节点、传递直接上游结果并校验图边制品；
显式 POD→GNN→Decoder 已迁入该内核，同阶段独立节点当前保持确定性串行，为并行或远程执行
保留边界。`NodeExecutionAdapterRegistry` 现已提供 `node_id` 优先、组件回退的适配器解析，
并把节点执行前的 JSON 运行元数据/上游摘要构造与执行后的检查点摘要登记从主 Runner 分离；
显式三节点链已经迁移，Windows `spawn` 可序列化性也有回归测试。当前生产准入仍只接受已验收
形状；重复同类组件、无类型端口的边和未注册组合继续拒绝，不能把调度内核或适配器注册表存在
误解为任意 DAG 已可生产。`NodeExecutorPolicy` 已完成本地 `inline/node_process` 选择：进程隔离关闭
或存在本地 payload 时强制内联，再应用服务端节点覆写和组件默认值；无工作进程处理器的覆写及
尚未实现的 `remote` 会直接拒绝，用户图元数据不能控制执行位置。`NodeExecutionBackendRegistry`
现已承接选择后的派发，注册 inline 与 node_process 两个后端并统一消费节点请求、阶段观察器和
取消令牌；进程后端二次拒绝本地 payload，现有缓存、超时和进程树回收语义未变。12 行最小显式
场数据已通过真实 HTTP 三节点及 ONNX checker。传输无关的 remote v1 协议现已定义任务、资源
需求、递增状态、租约、成功结果、稳定错误和幂等取消，并强制校验 attempt 关联、节点身份、输出
端口、非本地 URI 与 SHA-256；对应文件 Schema 和 Python 3.8 回归已落地。R1 物化器现已通过
`RemoteArtifactStore` 抽象完成输入流式下载、总量限制、摘要校验、隔离工作区、输出越界防护、
内容寻址远程 URI、幂等原子发布约束及安全错误映射；它不包含任何厂商 SDK、凭据或 Worker
服务。R2 本机 Loopback 已进一步把任务、物化、现有 Runner、发布和递增终态串成同步闭环，并以
内存 attempt 账本保证重复投递不重复训练；取消消息、协作安全点、租约丢失、硬超时、下载/上传
失败和 Runner 异常均有确定终态。Loopback 存储按完整 URI 摘要定位本地文件，不拼接不可信路径，
且拒绝不可变对象碰撞。R3 已选择 Worker 主动拉取的 HTTPS 长轮询和 mTLS，任务/状态继续使用
JSON v1，产物继续带外传输；首版明确限定为单调度器实例，并由算法服务内部 SQLite 持久化
attempt、状态、取消和 outbox，外部业务后端不新增节点级数据库。R4.1 已进一步实现独立
`remote_control_plane.sqlite3`：task/queued/outbox 同事务入账，claim 原子匹配 Worker 能力与槽位，
状态验证任务、sequence、服务身份、assigned Worker 和租约窗口，并与 outbox 同事务推进；取消、
未确认 outbox、Worker 和状态历史可跨重启恢复。过期 queued claim 可以释放，running/canceling
租约到期只列为待隔离，绝不自动双跑。R4.2 已新增与公开控制面完全分离且关闭 OpenAPI/docs 的
内部 ASGI 应用，提供 Worker 登记、1..30 秒 claim 长轮询、状态/续租、attempt 对账和取消确认；
身份只接受受信 TLS 终止层写入 ASGI scope 的 `VerifiedMTLSPeer`，普通证书头无效，静态授权限制
Worker 池、能力、资源和槽位。httpx 客户端强制 HTTPS、TLS 1.2+、CA 和客户端证书，网络失败不
自动执行有歧义的重试；同一 Worker 重放未过期 claim 返回原 attempt。R4.3 已新增单槽生产 Worker、
绑定 `worker_id` 的本地 SQLite 接收/状态/取消回执、跨重启 attempt 对账、服务端时钟校准租约、
spawn 子进程与父死亡隔离、超宽限期强制取消、守护进程停止回收，以及限定源站和不可变条件写入的
HTTPS 对象网关。断网终态响应丢失后可按原 sequence/正文重放，运行中重启报告可重试失败而不双跑。
R0-R4.3 都不会注册 remote 后端。R4.4 已完成服务端 mTLS、证书/CRL、受限指标、安全恢复、通用隔离适配器、Ubuntu 物理机 Docker 隔离工具、独立 Compose 模板、分 scope 的 11 项只读预检、严格目标证据记录生成器、13 类记录自动组装/结论推导/摘要计算工具、写入前完整校验的一体化封存入口、首版告警规则与单调度器容量门禁；生产门禁逐份校验证据环境、代码版本、场景、kind、时间窗、结论和附件哈希。WSL2 + Docker 非生产预验证已于 2026-08-11 重跑通过且封存入口在最终写入前拒绝 WSL 报告。下一关键增量是目标 Ubuntu/Docker 物理服务器原生 Linux 生产预检和实机隔离、D5/D6 整合故障演练，再把适配器逐步扩展到
更多生产组件并结合全局产物索引推广到通用跨执行器 DAG。请求可执行不代表对应图已生产就绪，
生产入口仍必须经过 `GraphExecutionProfile.compile()`。

节点执行现已原子保存阶段清单，包含输入、执行指纹、指标、检查点、状态和错误，并通过
`GET /jobs/{job_id}/stages` 提供给任务详情页。POD、DMD、GNN 与黑匣训练已保存节点检查点。
阶段产物同时保存文件大小与 SHA-256，恢复前必须验证任务目录边界、阶段/节点/组件身份、执行
指纹和全部产物摘要；Torch 检查点限制为 `weights_only=True` 加载。只有产物完整且输出可无损
JSON 恢复的节点才标记 `cache_reusable=true`，命中时保留计数和验证证据，任何错配都回退为正常
执行。当前黑匣终端节点以及 POD/DMD/Krylov/BT/GNN 已支持同任务安全命中。降维/ROM/GNN 通过版本化 `stage_state`
描述和 `weights_only=True` 检查点恢复 reducer、GNN、拟合报告及训练摘要；下游指纹携带上游
检查点摘要，因此上游产物篡改或重算会使 GNN/Decoder 自动失效。失败任务创建新 Run 后，
POD/DMD/Krylov/BT/GNN 可从直接来源导入，来源证据写入 `cache_origin`；直接来源无可用产物时，
全局 SQLite 检查点索引按组件、节点和执行指纹寻找历史候选。索引在服务启动时从既有阶段及
epoch 清单重建，运行中增量登记；阶段候选仍须通过任务目录边界、文件大小和 SHA-256 校验后
才会原子复制到当前 Run，陈旧、篡改、越界或指纹变化均剔除候选并正常重跑。
LSTM、GNN 与 FieldSurrogate 在 `checkpoints/in_progress` 保存 epoch 代际文件和原子 JSON 指针；
直接来源优先，无有效直接来源时从全局索引选择完成 epoch 最高的兼容候选。只有来源目录边界、
组件/节点身份、执行指纹、文件大小及 SHA-256 全部通过，才以 `weights_only=True` 恢复当前/最佳
权重、优化器、调度器、历史和早停状态；实际来源写入 `resume_source_job_id`。成功完成节点后
临时断点及其索引记录自动清理。历史失败 Run 的 epoch 保留清理默认关闭；显式启用后只在服务启动时删除同时超期且超额的候选，保护活动 Run，且异常清单只从索引剔除而不追随路径删文件。
恢复粒度仍为完整 epoch；全局索引不覆盖终端 Decoder，更多
组件和 batch 内恢复仍是 ALG-05 的剩余工作。

取消收尾现已隔离最终交付物：顶层及组合轨模型卡、ONNX、bundle/FMU 被原子移动到任务内
`_incomplete/final-artifacts/`，隔离清单记录来源、目标、原因、安全点和失败项；events、
stages 与 checkpoints 保持原位供审计和后续恢复。HTTP `/card`、`/model`、`/bundle` 只允许 succeeded
Run，避免 canceled/failed/canceling Run 暴露半成品。进程死于 canceling 时，重启恢复会先
隔离可见交付物再将孤儿 Run 标记 failed。隔离清单写入发生磁盘或权限错误时不会把状态机
永久留在 canceling：任务状态记录 `artifact_quarantine.complete=false` 和
`manifest_error`，前端/运维据此告警，成功态下载门禁继续阻止半成品配信。

`card.json`、`events.jsonl` 每行事件和阶段清单已有 Draft 2020-12 JSON Schema，并由真实
`ModelReportGenerator`、`TrainingLogger`、`StageManifestStore` 生产路径执行契约测试。
算法服务维护内部任务状态、检查点和产物语义；外部平台后端维护自己的业务持久化、版本迁移和
业务 API 适配，前端不直接读取算法服务任务目录。

算法控制面当前已增加 SQLite 控制面 Repository，事务化保存独立订单与训练运行，并保留
`status.json/order.json` 兼容副本。启动时会幂等导入旧 `_orders/*.json` 与任务状态；相同
`idempotency_key` 的相同请求安全重放，不同请求返回 409。失败任务可通过
`POST /jobs/{job_id}/retry` 生成同订单的新 Run，并保留直接来源、根运行、尝试次数与审计原因。
该实现是算法服务的单实例任务持久化基线。外部平台应使用自己的业务数据库、对象存储、分页、
权限和调度能力，并通过 `order_id/job_id` 关联算法运行；这些不是算法服务数据库的替代或迁移。
算法团队仍需在目标环境完成 GPU 驱动级资源释放、真实数据和并发性能验收。
