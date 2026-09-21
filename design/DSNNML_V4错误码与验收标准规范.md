# DSNNML V4 错误码与验收标准规范

> 当前实现、测试和目标机待验收边界见
> [项目当前状态与交付基线](项目当前状态与交付基线.md)。

> 用途：作为产品、前端、平台后端和算法服务之间的共同契约。  
> 状态：错误响应 v1、OpenAPI 响应模型和验收标准 v2 已落地，现有
> `Dict[str, float]` 请求继续作为 v1 兼容。

## 1. 基本原则

1. 前端只根据稳定的 `error.code` 分支，不解析 `message` 或旧 `detail`。
2. 错误位置使用独立字段表达，不能把字段、节点或阶段埋在自由文本中。
3. HTTP 状态码表达传输和请求结果，业务错误码表达具体原因；两者不能互相替代。
4. 验收必须作用于一张生产单的最终模型；节点指标只能用于诊断，不能代替端到端验收。
5. 验收规则必须明确指标、比较方向、阈值、作用域和单位。
6. 生产失败、验收未通过、运行成功但未发布是三个不同状态。

## 2. HTTP 错误响应 v1（已实现）

```json
{
  "detail": "旧客户端继续读取的文本或列表",
  "error": {
    "code": "REQUEST_VALIDATION_FAILED",
    "message": "请求包含已移除的 overrides 字段",
    "location": {
      "field": "overrides",
      "node_id": null,
      "stage_id": null,
      "component": null
    },
    "suggestion": "请将训练参数填写到配方节点 parameters，并删除 overrides。",
    "retryable": false,
    "details": {
      "unknown": ["bogus"],
      "removed": ["overrides", "config_path", "shared_defaults_path"]
    }
  }
}
```

字段约束：

| 字段 | 稳定性 | 说明 |
|---|---|---|
| `detail` | 兼容字段 | 保留现有字符串或列表；新前端不得解析 |
| `error.code` | 稳定 | 大写下划线标识；同一语义不得改名 |
| `error.message` | 不稳定 | 面向用户的当前语言文本，可优化或国际化 |
| `error.location.field` | 稳定 | 请求字段路径，如 `recipe_snapshot.nodes.0` |
| `error.location.node_id` | 稳定 | 模型图节点定位 |
| `error.location.stage_id` | 稳定 | 执行阶段定位 |
| `error.location.component` | 稳定 | 算法组件定位 |
| `error.suggestion` | 不稳定 | 用户可执行的下一步 |
| `error.retryable` | 稳定语义 | 原请求不修改是否值得重试 |
| `error.details` | 扩展字段 | 机器可读上下文；前端使用前应判空 |

模型图校验仍返回 HTTP 200，因为“图不合法”是校验业务结果。原 `errors` 文本列表继续保留，
同时增加 `error_items`；生产就绪检查对应 `readiness_errors` 和
`readiness_error_items`。

## 3. 首批错误码

| 错误码 | HTTP | 当前状态 | 前端默认行为 |
|---|---:|---|---|
| `REQUEST_VALIDATION_FAILED` | 422 | 已实现 | 定位首个字段并展示全部字段错误 |
| `COUPLING_INPUT_INVALID` | 422 | 已实现 | 定位耦合字段，修正尺寸、单位约定、数值或时间窗口；不创建 Job |
| `COUPLING_NUMERICAL_FAILURE` | 422 | 已实现 | 数值退化，停止下游推进并检查时间/数据尺度；不直接重试相同输入 |
| `INVALID_COMPUTE_DEVICE` | 422 | 已实现 | 定位 `device`；刷新设备目录并只提交合法设备 `id` |
| `COMPUTE_DEVICE_UNAVAILABLE` | 422 | 已实现 | 当前实例无可用 CUDA 或索引不存在；允许用户改选 CPU，运维检查驱动/镜像/路由 |
| `COMPUTE_DEVICE_UNSUPPORTED` | 422 | 已实现 | 当前生产形状只支持 CPU；禁用 GPU 并解释算法路径限制 |
| `INVALID_OVERRIDE` | 400/422 | 已实现 | 定位参数覆写区；Transformer 首版不接受任何覆写，必须修改配方快照参数 |
| `CONFIG_NOT_FOUND` | 400 | 已实现 | 定位旧配置路径；新生产向导不应暴露本地路径 |
| `EXECUTION_CONFIG_REQUIRED` | 422 | 已实现 | 当前图仍依赖旧执行配置；补齐 LSTM 数据端口及输入/输出变量，或由平台后端提供存量配置快照 |
| `JOB_CONFLICT` | 409 | 已实现 | 提示查询原任务或更换任务标识 |
| `JOB_NOT_RETRYABLE` | 409 | 已实现 | 隐藏原样重试；成功运行引导至调参重训 |
| `JOB_NOT_CANCELABLE` | 409 | 已实现 | 刷新状态；pending/running 可请求取消，canceling 禁用操作，终态隐藏入口 |
| `JOB_ARTIFACTS_UNAVAILABLE` | 409 | 已实现 | 禁用查看/下载；等待成功，或查看失败/取消原因，不扫描任务目录 |
| `JOB_RETRY_CONFLICT` | 409 | 已实现 | 保留原请求，提示沿用请求或更换幂等键 |
| `RETRY_SNAPSHOT_UNAVAILABLE` | 400 | 已实现 | 提示后端恢复原配置快照，不自动重复提交 |
| `ORDER_CONFLICT` | 409 | 已实现 | 保留表单，提示幂等键/不可变订单冲突 |
| `JOB_NOT_FOUND` | 404 | 已实现 | 返回列表并刷新 |
| `ORDER_NOT_FOUND` | 404 | 已实现 | 返回生产单列表并刷新 |
| `MODEL_CARD_NOT_READY` | 404 | 已实现 | 保持当前页并允许自动重试 |
| `MODEL_ARTIFACT_NOT_READY` | 404 | 已实现 | 禁用下载，提示等待导出 |
| `BUNDLE_ARTIFACT_NOT_READY` | 404 | 已实现 | 当前成功 Run 没有离线降维/ROM 包；按模型卡能力隐藏该入口 |
| `GRAPH_INVALID` | 200/422 | 已实现基线 | 高亮模型图或生产单配方 |
| `GRAPH_NOT_PRODUCTION_READY` | 200/422 | 已实现基线 | 展示不可生产组件和替代建议 |
| `DELIVERY_FORMAT_UNSUPPORTED` | 422 | 已实现 | 定位交付方式；只展示 `downloadable_formats`，FMU 规划状态不可提交 |
| `PRODUCTION_ORDER_INVALID` | 422 | 已实现 | 定位生产向导对应步骤 |
| `DATA_BINDING_INVALID` | 422 | 待细分 | 定位数据端口 |
| `STAGE_EXECUTION_FAILED` | 运行事件 | 待实现 | 定位阶段和节点，展示重试入口 |
| `ACCEPTANCE_FAILED` | 运行结果 | 已实现 v1/v2 | 展示未通过/缺失指标，禁止发布；不改变成功 Run 终态 |
| `PERMISSION_DENIED` | 403 | 待后端鉴权 | 隐藏无权限动作并说明所需角色 |
| `RESOURCE_EXHAUSTED` | 429/503 | 待调度器 | 展示排队/配额，按建议时间重试 |

新增错误码必须先更新本规范和契约测试。不得使用同一个错误码承载多个用户处理动作。

耦合 API 的 `action=recompute` 是 HTTP 200 下的计算门禁结果，不是任务失败或 HTTP 错误。
即使 HTTP 成功也必须阻止自动推进下游，具体动作和原因见 [耦合运算 API 对接指南](耦合运算API对接指南.md)。

### 3.1 异常检测数据预检 findings

以下是 `POST /datasets/validate` 的报告条目代码，不是 HTTP 请求错误。合法请求的预检报告返回
200；有 issue 时 `valid=false`，warning 不等于相关业务语义已验证。

| 代码 | 级别 | 处理要求 |
|---|---|---|
| `DATASET_ANOMALY_WINDOW_SHAPE_INVALID` | issue | 三个窗口数组必须为非空 `(N,T,C)`，`T>=2`，训练/校准至少各 2 窗 |
| `DATASET_ANOMALY_WINDOW_ALIGNMENT_INVALID` | issue | 三个集合的时间步和传感器轴必须一致 |
| `DATASET_ANOMALY_LABEL_INVALID` | issue | 测试标签长度对齐，仅 0/1 且两类都存在 |
| `DATASET_VALUE_OUT_OF_RANGE` | issue | float32 生产数据必须能安全转换；0.1.3 同时覆盖时序、快照、GNN、固定场代理及 RBF。LTI 保持 float64，不受此限制 |
| `TRAINING_WINDOW_LENGTH_MISMATCH` | issue | 配方 `seq_len` 必须与窗口时间轴一致 |
| `TRAINING_SENSOR_COUNT_MISMATCH` | issue | 配方传感器名称数量必须匹配最后一轴 |
| `DATASET_ANOMALY_SEMANTICS_UNVERIFIED` | warning | 平台/数据方审核训练与校准正常性、切分独立性和来源血缘；结构检查无法证明这些条件 |

通用缺成员、非法 dtype、非有限值和缺参告警沿用数据预检规范。完整解释见
[Transformer 接入指南](Transformer异常检测接入指南.md)。

### CNN 规则网格预检补充

`grid-supervised-v1` 沿用同一 `findings[].code/category/field/severity`，HTTP 200 后仍需检查
`valid`。以下是新增的稳定分支，不按可变错误文本决定流程：

| code | 级别 | 处理 |
|---|---|---|
| `DATASET_MEMBER_UNEXPECTED` | issue | 仅保留合同要求的六个 NPY 成员，不允许额外文件或路径成员 |
| `DATASET_ARTIFACT_TOO_LARGE` | issue | 六成员未压缩合计或头部声明超出 256 MiB 读取预算；检查原文件与声明，不按压缩大小判断 |
| `DATASET_GRID_SHAPE_INVALID` / `DATASET_TARGET_SHAPE_INVALID` | issue | 检查 NCHW/NK、最小样本数和非空轴 |
| `DATASET_GRID_ALIGNMENT_INVALID` / `DATASET_TARGET_ALIGNMENT_INVALID` | issue | 三集合的 C/H/W/K 必须一致 |
| `TRAINING_INPUT_COUNT_MISMATCH` / `TRAINING_OUTPUT_COUNT_MISMATCH` | issue | 通道/目标名称数量必须分别匹配 C/K |
| `TRAINING_GRID_HEIGHT_MISMATCH` / `TRAINING_GRID_WIDTH_MISMATCH` | issue | 配方固定 H/W 与数组一致，禁止静默插值 |
| `DATASET_GRID_SEMANTICS_UNVERIFIED` | warning | 数据方审核网格朝向、单位、目标含义和集合独立性，结构预检无法证明 |

缺成员、不可读文件、非法实数类型、非有限值、float32 溢出、样本行不配对和缺参等沿用通用代码。
图可生产不等于所有训练参数已预检；运行失败时仍用节点/阶段错误定位。
CNN 0.1.5 起按兼容的完整 epoch 续训，实际命中由
`resumed_from_epoch/resume_status/resume_source_job_id` 表示；不兼容则重新训练。
这些是恢复审计字段，不是 HTTP 错误码。不把最终 `inference_snapshot` 解释为可恢复的 epoch 状态。

## 4. 前端处理规则

前端通用错误组件接收一个 `error` 对象，并按以下顺序处理：

1. 根据 `code` 选择页面动作和本地化标题；
2. 根据 `location.field` 定位表单字段；
3. 根据 `node_id/stage_id/component` 定位模型图或任务阶段；
4. 展示 `message` 与 `suggestion`；
5. 只有 `retryable=true` 才提供“原样重试”；
6. 未识别的错误码进入通用兜底，同时记录 `code`，不得显示原始堆栈。

错误对象只控制展示和定位，不能绕过后端权限、状态机或发布校验。

## 5. 后端适配规则

- 路由层负责把领域异常映射为 HTTP 状态和错误码。
- 领域层和算法层不能依赖 FastAPI 异常类型。
- 算法节点错误必须携带 `stage_id/node_id/component`，由后端适配为统一对象。
- 内部异常、文件系统路径、SQL、令牌和堆栈不得直接返回用户。
- `409` 用于资源状态/幂等冲突；`422` 用于请求形状正确但业务字段或图不合法。
- 未找到“尚未生成的产物”时应设置 `retryable=true`；不存在的订单或任务不可原样重试。
- OpenAPI、契约测试和本文档中的错误码清单必须同步。

## 6. 验收标准 v1（当前兼容格式）

当前生产单接受：

```json
{
  "acceptance_criteria": {
    "r2": 0.98,
    "rmse": 0.05
  }
}
```

该格式无法自描述比较方向、作用域和单位，只能作为存量兼容输入保存。新建模板和新前后端接入
必须直接提交 v2；未知指标不能静默猜测比较方向。

首批兼容映射：

| 指标 | 默认比较 | 默认单位 |
|---|---|---|
| `r2`、`holdout_field_r2` | `gte` | `1` |
| `roc_auc`、`f1`、`precision`、`recall` | `gte` | `1` |
| `false_positive_rate` | `lte` | `1` |
| `rmse`、`mae`、`mse`、`relative_l2` | `lte` | 由数据字段 Schema 决定 |
| `max_abs_error` | `lte` | 由数据字段 Schema 决定 |

异常检测五项指标仅支持 `end_to_end` 作用域，按测试窗口统计。`anomaly_score` 不是概率，
校准阈值不作为精度指标。其余指标如需物理单位且不能从数据字段 Schema 唯一确定，v2 提交预检必须失败。

### 6.1 当前 v1 执行边界

算法服务已经实现 v1 指标目录、有限阈值校验、`_min/_max` 方向一致性检查和逐项结果。未知指标、
方向冲突或同一指标重复声明在提交阶段以 `PRODUCTION_ORDER_INVALID` 拒绝；运行完成后从摘要和
模型卡的确定路径取值，输出 `not_requested/passed/failed/error`、`publishable`、实际值、阈值、
方向、单位占位和失败原因。必选项未通过、缺失或非有限时使用稳定代码 `ACCEPTANCE_FAILED`，
但 Run 仍保持 `succeeded`，供用户读取模型卡和诊断；外部平台必须阻止资产发布。

v1 的 `metric_native` 只表示阈值与模型卡原生指标使用同一单位，不等同于完成单位治理；因此
不能把 v1 作为新项目自动发布的严格单位依据。

## 7. 验收标准 v2（当前推荐契约）

```json
{
  "acceptance_criteria": [
    {
      "criterion_id": "overall-r2",
      "metric": "r2",
      "operator": "gte",
      "threshold": 0.98,
      "scope": "end_to_end",
      "unit": "1",
      "required": true
    },
    {
      "criterion_id": "outlet-rmse",
      "metric": "rmse",
      "operator": "lte",
      "threshold": 2.0,
      "scope": "output.outlet_temperature",
      "unit": "K",
      "required": true
    }
  ]
}
```

字段约束：

| 字段 | 规则 |
|---|---|
| `criterion_id` | 单张生产单内唯一，发布后不可变 |
| `metric` | 必须来自版本化指标目录 |
| `operator` | 首批仅允许 `gte/lte` |
| `threshold` | 必须是有限数值 |
| `scope` | 至少包含一个 `end_to_end` 必选指标；节点级仅作诊断 |
| `unit` | 必须与数据字段或指标目录一致 |
| `required` | `true` 未通过即禁止发布；可选指标只告警 |

算法服务已经提供 `GET /capabilities/acceptance-metrics` v1.0 目录，并在
`POST /production-orders` 受理前完成上述规则校验。物理量指标只允许
`output.<variable>` 作用域；数据绑定必须在 ArtifactRef 的
`metadata.variable_units` 提供对应变量单位，算法服务会校验阈值单位一致性。R²、MAPE、相对
L2 等固定无量纲指标使用 `1`，延迟指标使用 `us`。新客户端不得缓存硬编码副本或自行推断。

评估结果必须逐条返回：

```json
{
  "criterion_id": "overall-r2",
  "actual": 0.975,
  "threshold": 0.98,
  "operator": "gte",
  "passed": false,
  "sample_count": 1200,
  "dataset_version": "holdout-v3"
}
```

最终状态规则：

- 所有 `required=true` 指标通过：`acceptance_status=passed`；
- 任一必选指标未通过：`acceptance_status=failed`，运行可以成功，但禁止发布；
- 指标缺失、单位不一致或评估异常：`acceptance_status=error`，禁止发布；
- 没有端到端必选指标：预检失败，不允许提交生产。

可选指标缺失、异常或未达阈值只进入
`optional_warning_count/optional_warning_criteria`，不改变由必选指标决定的整体状态。v2 逐项结果
同时返回 `sample_count/dataset_version`；当当前 Runner 尚未提供这些溯源字段时为 `null`，平台
不得伪造数值。

## 8. 模板归属与覆盖决策

- 指标目录和场景默认模板由算法负责人维护数学定义，产品负责人维护用户口径，双方共同版本化发布。
- 项目可以收紧阈值；放宽阈值必须填写原因并经过发布权限审批，产生审计记录。
- 生产单保存模板版本和完整规则快照，后续模板升级不能改变历史订单。
- 前端不能为未知指标自行生成比较方向或单位。

## 9. 工作分配与验收

| 角色 | 工作 | 完成条件 |
|---|---|---|
| 平台后端 | 全部控制面异常映射、OpenAPI 响应模型、鉴权/调度错误 | 不再新增裸字符串错误 |
| 算法后端 | 节点异常定位、指标目录、v1→v2 转换、逐条评估 | 失败能定位节点；验收结果可复算 |
| 前端 | 通用错误组件、字段/节点/阶段定位、未知码兜底 | 不解析 `message/detail` 做分支 |
| 产品 | 错误用户文案、场景模板、阈值覆盖审批流程 | 用户知道原因、位置和下一步 |
| 测试 | 错误码契约、状态码、定位字段和验收门禁测试 | OpenAPI 与运行结果不漂移 |
