# POD → GNN → Decoder 派生组合接入指南

当前候选核对（CLOSE236，2026-11-11）：**当前冻结候选为CLOSE192**。GNN原167项CPU范围双平台通过，包含派生POD＋自定义SAGE/GAT及固定单标量场物理规则。保留固定执行器/图合同，不开放任意DAG、PDE或GPU/HPO。 本轮不新增或放宽API，不安装部署；真实效果/GPU/跨环境及完整发布另验。WIN01仍待审。来源摘要、逐项需求和实际回执见[当前计划](算法服务演进计划.md)与[交付基线](项目当前状态与交付基线.md)。下方旧候选编号与通过数均为历史，不继承为当前资格。

状态：GRAPH-01d固定三节点CPU首版已接通：派生POD＋自定义SAGE/GAT＋Decoder，支持新训练、重训、冻结父基底候选和失败重试。GRAPH-01g增加单固定单变量场PINNConstraint：规划/图校验及SAGE/GAT父→候选/配对评估/ONNX/重训最小链已验；01g-2补普通/候选epoch恢复、自动阶数、坏物理证据及候选batch重开/生命周期。不支持HPO/GPU/任意DAG或PDE。普通GNN每epoch一次全训练集更新，候选才支持小批次保存；实际分批与联合证据见回流记录，不代表完整发布。
这不影响已有预置 POD＋预置/自定义 GNN 的固定组合执行。

能力目录校准（90批工作区修订）：`GET /capabilities/component-designs`中GNN和派生POD的旧“无PINN”说明已纠正为可附单固定单变量场PINNConstraint；同网格LSTM组合仍无PINN，不支持任意PDE、动态权重或GPU/HPO。这只是说明与已有实现对齐，不放宽准入。冻结74候选仍保留旧说明，不能把其验收结果当作已包含这次文字修订的新包；包身份差异及后续收敛见[当前计划](算法服务演进计划.md)。

## 1. 接口与输入

`POST /composition-designs/pod-gnn/plan`

| 字段 | 类型 | 含义 |
|---|---|---|
| recipe_snapshot | object | 固定三节点配方，可附单固定PINNConstraint；使用下表节点参数，数据边和端口保持不变 |
| train_samples | integer，2～1000000 | **训练切分行数**，不是总样本数；由调用方声明，本接口不读取文件 |

| 节点 | 参数与职责 |
|---|---|
| PODReducer | parameters 仅含 component_definition；使用已校验、带摘要的 POD 派生定义，不重复提交 n_modes/energy_threshold |
| GNNTopologyModel | parameters.component_definition 为已校验的 GNN 定义；保留 condition_variables、field_variables、n_rings、n_sectors、n_vars 等数据/训练参数；不重复结构参数 |
| PODDecoder | parameters 为空；消费组合中的基底，不另传基底文件或派生定义 |
| PINNConstraint（可选） | 无端口、不训练；target_node指向GNN，固定正lambda_pde和weight_strategy=fixed；单变量场，仅mass_conservation及momentum_conservation/momentum_smoothness，后二者为同一规则别名不可重复 |

沿用 `field-surrogate-staged-v1` 的 POD→GNN→Decoder 两条数据边；可选PINN节点通过target_node挂载，不新增数据边，不是神经网络内部层。
设计预检仅staged、固定三节点或附单PINN的四节点、无HPO、无候选incremental；候选通过已有候选API由服务构建并冻结父配方，不能把候选生产单当作设计预检请求。字段定义分别见[非神经网络指南](非神经网络派生组件接入指南.md)和[GNN指南](GNN自定义组件接入指南.md)。
先分别调用 `POST /component-definitions/validate` 得到固定摘要，再将定义嵌入节点。

请求封装为 `{"recipe_snapshot": <完整三节点配方>, "train_samples": 8}`；尖括号是说明占位，不能直接提交。
可执行配方构造和请求样例见 `tests/service/test_field_design_plan.py::recipe` 及 HTTP 测试。

## 2. 返回值与展示

`valid=true` 仅代表连线、配置定义、变量与联合尺寸规划通过。`persisted=false`，
`production_training_supported=true` 表示固定CPU执行路径存在；仍需生产图、数据、设备和提交校验，不得只凭此值判断订单合格。
完整训练参数、数据质量、切分、设备、数值可拟合性与业务精度不由本接口验证。

- plan.field_features = n_rings × n_sectors × n_vars。
- 指定 n_modes 时检查其不超过训练矩阵尺寸，并用于 GNN 输出尺寸规划。
- 自动阶数时返回 min(train_samples, field_features) 上界，pod_modes_is_upper_bound=true；
  参数量/基底元素也按此上界计算，不能当实际拟合阶数。若保守上界超出受控预算，本次预检拒绝，不能推断实际自动拟合必然超额。
- 自动阶数的组件定义中n_modes仍为null，实际训练后快照pod.config.n_modes为拟合阶数，两者同时保存且职责不同。前端分别显示“自动策略/规划上界/实际阶数”，不要用实际阶数覆盖原定义或重算其摘要；候选沿用父实际基底，不重新自动选阶。
- plan.ownership 标明基底拟合节点、可训练节点、基底消费节点及 frozen_parent 候选原则。
- 启用固定物理节点时另返回plan.physics（enabled、equations、lambda_pde）；这是解析后的配方配置，不是实际算子或物理效果通过证明。无物理节点时省略此项。
- valid=false 时查看 error_items；请求封装类型错误返回422。内部定义或连线错误返回200且valid=false，沿用设计接口约定。

## 3. 身份和基底所有权

新训练/重新训练由 POD 阶段仅在训练切分拟合基底；GNN 学习其系数，Decoder 使用同一基底。
定义摘要固定算法配置，但不能证明基底张量相同。失败重试必须复核同次执行的制品摘要与阶段身份。
候选训练只能冻结父基底，禁止重新拟合后套用父网络权重；变更 POD 定义/数据轴/变量顺序不能视为同配方微调。

当前源码证据：`gnn_execution.py` 保存阶段POD配置/张量/报告；`gnn_snapshot.py` 已支持在POD载荷中保留可选的完整component_definition，并检查类型、摘要和显式阶数；未提供定义的预置快照不自动补造身份。
`pod_identity.py` 集中校验身份，候选准备阶段将父快照与冻结配方定义比较；候选GNN/Decoder阶段将上游载荷与父定义比较。
定义缺失、被注入、同形状异版本或配置不一致均拒绝；`gnn_incremental.py::validate_frozen_field_recipe` 仍比较完整配方。
这些身份规则也用于派生组合候选API。自动阶数下仍须实际拟合验证能量与数值质量，配置摘要不证明拟合过程真实性。
GRAPH-01c已接通内部普通阶段参数解析与定义传递：数据准备复制定义，POD核对节点/运行时身份和参数，按训练切分尺寸规划并在制品中保存定义；GNN和Decoder读取制品时核对运行时预期身份。
派生路径三个阶段的执行参数增加 `__derived_pod_identity_contract__=1.0`，隔离旧身份合同的恢复缓存；预置路径不加该标记。配方版本仍参与全局执行配置摘要。
GRAPH-01c历史验证只覆盖内部阶段/替身；GRAPH-01d已追加真实最小CPU训练、候选、重训、epoch重试和ONNX对照。各轮实际结果及安装验收以交付基线为准，不代表真实数据精度、容量或目标环境验收。

## 4. 生产调用

1. 将设计配方放入 `POST /production-orders` 的recipe_snapshot，device设cpu，交付格式用onnx；保留已有生产单字段和数据绑定合同。
2. pod.snapshots与network.conditions绑定同一annulus-field-pairs-v1 NPZ制品，字段为conditions(N,C)、fields(N,R×S×V)，变量顺序/环面拓扑及不可变身份须匹配。
3. 通过GET /jobs/{id}或事件查看状态；获取原生快照、模型卡及ONNX。定义保存于快照pod.component_definition，实际阶数在pod.config.n_modes。
4. 重新训练使用POST /jobs/{id}/retrain；失败任务使用已有retry预检和POST /jobs/{id}/retry，不把推理快照当epoch检查点。
5. 候选使用POST /jobs/{id}/candidates/validate及POST /jobs/{id}/candidates，继承父配方和基底；提交新增训练数据及既有评估参数，不能修改POD定义后当作同父基底微调。

父前提GET只检查读取前提，不能证明物理规则兼容；后续候选联检还核对`frozen_parent_physics_contract`。即使文件摘要匹配，缺少规则或算子摘要不一致仍拒绝，不能由业务后端补签文件“修复”。完整retry/fresh请求及只读恢复观察边界见[GNN候选说明](GNN候选模型开发分解.md)。

测试样例：`tests/service/test_derived_field_cpu_chain.py::request`。正式样例仍需调用方固定数据URI/摘要，不能复用本机测试临时路径。

## 5. 后续实施和外部任务

算法侧后续：完整版本冻结与目标环境/真实数据验收；其它固定组合的派生定义复用另按计划实现，不默认外推能力。
外部后端：保存不可变组件定义及组合版本、数据身份和训练切分信息；不维护或自行拼接基底张量。
前端：区分单模型结构编辑与组合连线，显示上界/未验证提示；已有生产路径与本预检能力分别判断。
不增加正式页面工程、业务数据库或自动发布流程。
