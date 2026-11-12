# POD → LSTM → Decoder 派生同网格组合

更新2026-11-02，GRAPH-01f / TRAIN-01a：只读设计预检、固定派生组合CPU执行、普通/候选epoch与显式完整batch续训均已接通；本轮实际验收范围见[演进计划](算法服务演进计划.md)，不继承旧版本通过数。
既有预置同网格组合保持原有能力；本页不替代其执行合同。

## 1. 定义与数据分层

沿用 `same-grid-temporal-staged-v1` 的三节点、端口和两条边。POD与LSTM节点的parameters.component_definition分别放已校验、带摘要的派生POD定义和lstm-stacked-v1定义。
POD不重复提交n_modes/energy_threshold；LSTM不重复提交hidden_dims/dropout，不接受物理input_variables/output_variables、attention_heads或HPO。普通配方不手填incremental，候选入口负责生成。
LSTM节点保留epochs、batch_size、lr、seed、checkpoint_interval_batches。最后一项为非负整数、默认0，正值每N次完整更新及尾批保存；不同于batch_size，须显式CPU且epochs≤256、batch_size≤1024。Decoder参数为空。

物理轴与时序参数仍在graph.metadata.temporal_data：field_variables、point_ids、sequence_length、stride、train_fraction、validation_fraction。
LSTM在此学习POD系数，输入/输出维度都等于实际POD阶数，不是场变量数，也不向前端开放系数均值/标准差编辑。

## 2. 只读预检

`POST /composition-designs/pod-lstm/plan`

| 字段 | 类型/范围 | 中文说明 |
|---|---|---|
| recipe_snapshot | object | 完整派生同网格配方 |
| total_rows | integer，3～1000000 | 数据集总时间行数声明，不是窗口数，也不是训练行数 |

返回valid、plan、persisted=false、production_training_supported=true和error_items。
production_training_supported表示本固定CPU执行路径存在，不表示本次数据或生产单已经通过准入。
valid仅表示定义、图、尺寸预算和声明行数可以形成各段窗口，不代表真实时间轴/数据/业务精度或生产资格。
请求封装类型错误返回422；定义/规划错误返回200且valid=false，沿用设计接口约定。
可执行请求构造见 `tests/service/test_temporal_design_plan.py::recipe`。

### 2.1 设计规划与逐层Shape：字段位置和展示不能混用

两个接口都只读，但回答不同问题。设计规划用于已保存定义的组合尺寸预算；`POST /model-graphs/infer-shapes`解释实际forward逐层尺寸与组件间传播。后者不保存新组件，不创建Run，不读取数据文件，不授予执行资格。

后端已有带摘要的完整三节点`recipeSnapshot`时，可以分别构造以下请求（变量不是JSON字符串占位，不要把省略的配方当成可提交请求）：

```javascript
const designRequest = {recipe_snapshot: recipeSnapshot, total_rows: 40};
const shapeRequest = {
  graph: recipeSnapshot,
  task_dimensions: {batch: 2},
  input_shapes: {"pod.snapshots.times": [40]}
};
// POST /composition-designs/pod-lstm/plan，body为designRequest
// POST /model-graphs/infer-shapes，body为shapeRequest
// pod是本示例节点ID；实际请求须使用配方中的POD节点ID。
```

仅声明times行数时，Shape按同一配方补足snapshots的点数/变量轴；这不是读取NPZ证明真实形状。使用同一`recipeSnapshot`，不要在调用之间重新编辑定义或丢失摘要。

| 要展示的内容 | 设计接口响应字段 | Shape接口响应字段 |
|---|---|---|
| 是否通过该只读检查 | valid | valid |
| 训练/验证/测试段行数 | plan.splits.*.rows | split_sizes.* |
| 各段窗口数 | plan.splits.*.windows | window_counts.* |
| 系数阶数 | plan.pod_modes及plan.pod_modes_is_upper_bound | nodes中POD输出与LSTM输入中的实际声明值或符号R |
| 网络可训练参数量 | plan.network.parameter_count | parameter_count及LSTM节点call.parameter_count |
| 未产生生产授权 | persisted=false | dispatch_authorized=false |

注意设计结果在`response.plan`，不是`response.splits`；Shape尺寸则直接位于响应顶层。`valid=false`时先展示error_items，不读取成功结果字段。请求格式错误与业务规划错误按原接口区分，不能只检查HTTP 200。

具体数值例：40行、3点×1变量、历史长度3、stride=1、默认0.7/0.15切分，派生LSTM层宽[8,4]。两接口的段行数为28/6/6，窗口数为25/3/3。输入为[2,9]，预测下一物理场[2,3]，不是输出整段序列。

| POD配置 | 设计plan.pod_modes | plan.pod_modes_is_upper_bound | plan.network.parameter_count | Shape.parameter_count | Shape.shape_status |
|---|---|---|---|---|---|
| n_modes=2 | 2 | false | 618 | 618 | exact |
| n_modes=null（自动选阶） | 3 | true | 655 | null | data_dependent |

自动阶数的655是按尺寸上界3计算的规划参数量，不是已经拟合模型的参数量；前端须标“规划上界”，Shape未知参数量显示“待拟合”，不要显示0，也不要把3自动填回n_modes。最终实际秩受训练数据/能量阈值影响，拟合后再次校验结构与预算。此例没有选择候选父，不证明候选冻结基底或恢复检查点合格。

## 3. 时间、阶数和所有权

先按总行数向下取整划分训练/验证/测试时间段，每段内独立构窗；至少保留一个历史窗口及其下一行目标，禁止跨段拼窗。
只读预检复用现有TemporalWindowPlan计数，不生成窗口数组；真实数据仍须严格递增且等间隔，轴顺序和单位另验。
POD仅拟合训练段。显式阶数不能超过min(训练行数-1，点数×场变量数)，自动阶数返回该尺寸上界，实际数值秩/能量拟合后另验。
LSTM参数预算按系数输入/输出和固定架构计算。归一化只从训练段系数拟合；候选须冻结父基底和归一化，不能因新增数据重新拟合它们。
测试集使用本段真实观测历史做一步预测，不等于递归多步稳定性验收。

## 4. 后端调用顺序

1. 保存已校验的POD和LSTM组件定义版本；以两份component_definition构造三节点配方，调用上述只读规划接口。
2. 按same-grid-temporal-v1物化数据，调用数据预检。提交 `POST /production-orders`，使用 `device=cpu`、`requested_delivery_format=onnx`，将文件绑定到 `pod.snapshots`（节点ID按实际配方）。按既有生产单流程执行，查询 `GET /jobs/{id}`。
3. 重新训练使用 `POST /jobs/{id}/retrain`：预置和派生同网格配方均支持，只继承配置，fresh生成独立生产单，不加载父权重；不同订单的阶段指纹不同，同单重试保留指纹。重新拟合POD/系数归一化；从候选复制时自动移除incremental，显式配方中的incremental则与fresh冲突并拒绝。
4. 已成功模型通过既有候选预检与 `POST /jobs/{id}/candidates` 训练：冻结组件定义、父POD基底、系数均值/尺度及时间采样合同；新优化器，不与fresh混用。需要对比时提供固定旧/新评估数据，不自动替换父模型。
5. 失败使用 `POST /jobs/{id}/retry`：普通CPU训练在epochs≤256且batch_size≤1024时保存完整epoch；成功POD阶段复用，网络恢复Adam、采样器/Dropout随机状态、历史和最佳权重。只读本Run或直接重试来源，损坏拒绝；默认epoch模式尚无完整进度时可重新执行网络阶段，不等同续训。显式完整batch模式缺失/损坏来源拒绝，不静默回退。候选新提交的间隔使用temporal_checkpoint_interval_batches，省略继承父设置；retry不能改间隔、预算或数据。
6. 实际恢复结果读模型卡training及任务summary中的resumed_from_epoch、resumed_from_batch、resume_source_job_id，能力声明resume_supported以模型卡training为准；不能把能力声明当成已经续训。最终epoch完成但发布失败时，重试只恢复最佳权重并交付，不重复训练batch。重试再次失败时将已验证进度保留到当前Run，以支持直接来源链，不搜索全局/祖先检查点。

projection快照记录POD定义；最终原生快照和模型卡记录两份定义。恢复时校验摘要、实际POD阶数、LSTM层宽与dropout；候选恢复身份还绑定定义。ONNX仍为既有同网格一步预测合同，不更改输入输出含义。
可运行的最小HTTP用例见 `tests/service/test_derived_temporal_cpu_chain.py`；安装包专项入口为 `scripts/verify_installed_gnn_design.py --derived-temporal`。

## 5. 边界与待办

只开放派生POD和派生LSTM同时存在的固定三节点配方；缺少任一定义、重复结构参数、错误摘要、Decoder自定义参数、HPO与GPU请求在创建任务前拒绝。
受控CPU完整batch恢复已实现，不再列待开发。超出恢复预算的epoch恢复、任意DAG、PINN联合训练、跨结构继承、GPU/FMU及真实规模/业务精度未在本批验收；派生路径GPU请求仍按既有门禁拒绝，不能借预置路径能力绕过。自动阶数以实际训练数据拟合结果为准，规划只给上界。更多硬退出窗口、跨环境逐位复现及完整版本资格仍待，当前结果不得外推。
最小CPU验收已获用户授权；实际检查与安装结果见交付基线和CODEX_RECONCILIATION.md。未执行压力/部署、依赖升级或commit/push。
外部团队保存不可变组件/组合版本及数据身份，并展示上界/未验证提示；不在本仓库实现正式页面或业务数据库。
