# CNN 指定模块微调接入指南

B4-CNN-3增补：同时提供cnn_transfer时，可把本更新策略用于新目标架构；未映射新模块必须选中、新BN必须更新。
完整规则见[结构适配与部分继承](CNN结构适配与部分权重继承指南.md)。下文描述不带transfer的同结构用法。

2026-09-23，B4-CNN-2 / TRAIN-02：预置与受控自定义 CNN 的**同结构候选**支持更新范围与 BN 统计策略。
仍是独立 `grid_regression`，不改变父架构、变量顺序、网格和数据归一化，不支持任意 ONNX 或结构适配。
本批仅最小 Python 3.8 CPU 验收；GPU、跨平台、真实数据、容量和发布包未验收。

## 1. 请求字段与推荐值

读取 `GET /capabilities/training-parameters` 中独立的 `request_schemas.fine_tune`；
`cnn_update_policy` 引用该文档 `$defs.CnnUpdatePolicy`，不要相对整个聚合响应解析 `$ref`。
以下路径均相对于 **candidates 请求根对象**，不是 `component_definition.architecture`。

| 字段 | 类型 / 取值 | 中文名 | 推荐值 | 中文解释 |
|---|---|---|---|---|
| `cnn_update_policy` | 可选对象；省略或 null 不启用新策略 | CNN 微调策略 | 初次沿用现有行为可省略；需要冻结时显式配置 | 只适用于独立 CNN 候选；不是新建训练的开关 |
| `.mode` | 必填字符串：`all` / `head_only` / `selected_modules` | 参数更新范围 | 小规模适应性试验可从 head_only 起步 | 全部参数／整个回归头／指定模块；不保证冻结后精度更优 |
| `.modules` | 字符串数组；默认 `[]` | 指定模块 | head_only/all 留空；进阶示例 `["blocks.1", "head"]` | 仅 selected_modules 必须非空、无重复，且所有模块存在；其它模式必须空 |
| `.batch_norm_statistics` | 必填字符串：`freeze` / `update_selected` | BN 运行统计策略 | 小批量候选可先显式 freeze | freeze 保留所有父统计；update_selected 只更新选中卷积块的统计；未选中块总是冻结 |

推荐值仅是验证起点，不是数据适配结论，也不会被服务自动填入。未知字段、无效组合和不存在的模块拒绝。
只要提供策略，mode 与 batch_norm_statistics 都必须显式给出；不接受自由的 freeze_layers 字段。

## 2. 模块与真实层对应

| 模块 ID | 覆盖的层 | 更新参数 | BN 缓冲规则 |
|---|---|---|---|
| `blocks.0` | 第一个 Conv → 可选 BN → 激活块 | Conv weight/bias、若有 BN 则包括其 weight/bias | 由统计策略决定；不是由 requires_grad 自动决定 |
| `blocks.N` | 从0起的第 N 个卷积块 | 同上；N 必须小于实际块数 | 没有 BN 的块没有统计缓冲 |
| `head` | 整个回归头：所有隐藏 Linear/激活/Dropout 与最终 Linear | 全部 Linear weight/bias | 本合同回归头没有 BN |

`blocks.N` 是架构语义 ID，**不是** PyTorch 的 `conv.N`。例如预置第2块是 conv.3/4/5；
自定义组件关闭前块 BN 后，真实下标会改变。前端不要硬编码张量路径，使用预检返回的映射。
目前不支持只选块内单个卷积/BN、单独选择头中某个隐藏层、参数正则表达式或任意 Python 路径。

规则分别执行：

- 所有父权重先严格继承；未选中参数不进入新 Adam，且保持逐项不变。
- freeze：running_mean、running_var、num_batches_tracked 全部保留父值，不更新。
- update_selected：选中块保留父均值/方差起点，计数清零后按候选 batch 累加；未选中块三项均保留。
- 即使 BN 统计 freeze，选中块的 BN 仿射 weight/bias 仍可学习；这不是矛盾。
- 未选中 head 时，整个头为评估模式，Dropout 不再随机丢弃；梯度仍能穿过该头回传到选中的卷积块。
- 省略整个策略保持原行为：全量参数更新、所有 BN 统计更新且计数清零。新候选不会自动继承父候选的策略。
- 数据 input/output mean/scale 始终冻结父训练统计，与上述 BN 策略无关。

## 3. 外部后端调用流程

1. 用户选择成功父任务与新数据；按图级 fine_tune 能力及父预检决定是否开放。父任务不能是 HPO。
2. 在原候选请求（artifact、reason、epochs 等）增加以下字段：

```json
{
  "cnn_update_policy": {
    "mode": "head_only",
    "modules": [],
    "batch_norm_statistics": "freeze"
  }
}
```

这是**请求增量示例，不是完整请求**。指定第2块与整个头则为：

```json
{
  "cnn_update_policy": {
    "mode": "selected_modules",
    "modules": ["blocks.1", "head"],
    "batch_norm_statistics": "update_selected"
  }
}
```

3. `POST /jobs/{parent_id}/candidates/validate`，传完整候选请求。只预检，不训练或创建订单。
   `eligible=true` 时读取 `cnn_update_plan`，展示：
   `available_modules`（语义 ID → 真实层路径）、`selected_modules`、
   `trainable_parameter_names` / `frozen_parameter_names`、
   `updated_buffer_names` / `frozen_buffer_names`、`trainable_parameter_count`。
   未请求策略返回 null；失败可能只完成部分检查，不能把非空清单当全部通过。
4. 同一请求发往 `POST /jobs/{parent_id}/candidates`；返回异步 order_id/job_id。
   HTTP 422 + `CANDIDATE_CONFIGURATION_INVALID` 表示模块或跨字段策略不合法；请求 Schema 错误同为422，
   预检中的逻辑失败则 HTTP200 + eligible=false + issues。提交和运行仍会复核，预检不预留资源。
5. 用原 jobs/events 查询运行。最终模型卡 `training.incremental.update_plan`、
   report 同路径、summary.incremental.update_plan 保存实际清单；候选仍需独立评估和发布批准。

算法自动将策略写入 `recipe_snapshot.nodes[].parameters.incremental.update_policy`；
它随父摘要、数据、训练配置一起冻结。外部平台应使用 candidates 入口，不修改算法内部订单或检查点。
直接生产图也校验同一策略，不能绕过范围校验；其它算法拒绝这个 CNN 专用字段。

## 4. 重试、重训与边界

显式策略的预置/自定义 CNN 支持候选自身完整 epoch 和已启用的完整 batch 恢复；
只读当前 Run 或直接重试来源，不搜索其它订单。优化器只恢复选中参数；冻结权重/缓冲必须与父值一致。
策略、架构、父身份、数据、设备或状态不一致，以及来源缺失/损坏均拒绝，不静默从头回退。
retry 不允许改策略；要改变范围，基于成功父模型另建候选。只宣称本机最小 CPU 一致性，不保证跨设备逐位相同。

`POST /jobs/{id}/retrain` 默认复制配置时移除整个 incremental，包含 update_policy，
并 fresh 从头训练全部参数；不是继承被冻结的父权重。显式提交配方仍按原完整替换规则处理。
无策略的预置候选保持原恢复声明，不因本批测试而笼统改为全路径已验收。

尚未实现：结构变更后部分权重映射（TRAIN-03）、旧/新训练数据混合采样、层级独立学习率、
BN 重新估计/校准策略、其它算法推广、任意单层选择或 CNN 特征组合。
自定义有限HPO已作为独立非候选路径实现，见[CNN自定义架构HPO接入指南](CNN自定义架构HPO接入指南.md)，不与本更新策略共用。
固定旧/新 test 配对评估仍可选，它不是混合训练数据。

## 5. 外部工作与源码

前端：更新范围、模块多选、BN策略分组；显示预检清单、未知/不支持状态与风险，不展示虚假的已训练结果。
后端：转发并持久化冻结请求及业务父子关系、固定数据身份；不实现优化器、权重筛选或恢复逻辑。
参考原型仍离线，未新增正式页面或业务DB；本指南和实时 Schema 为对接依据。

源码：`domain/cnn_update.py` 纯校验/层映射；`training/cnn_update.py` 共用清单与冻结执行；
`service/cnn_incremental.py` 父状态加载；`service/cnn_execution.py` 优化器/训练/严格恢复；
专项见 `tests/domain/test_cnn_update.py` 和 `tests/service/test_cnn_update.py`。
实际本批统计与未验证项见 [当前基线](项目当前状态与交付基线.md) 和 [回流记录](../CODEX_RECONCILIATION.md)。
