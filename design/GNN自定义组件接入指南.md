# GNN 自定义组件接入指南（ARCH-03）

当前候选核对（CLOSE236，2026-11-11）：**当前冻结候选为CLOSE192**。原167项CPU范围双平台通过，覆盖自定义SAGE/GAT结构、派生POD、固定单变量物理组合和来源恢复。已有目录中文说明随CLOSE192冻结；下方74/90批差异只作历史，不表示当前包仍缺该说明。 本轮不新增或放宽API，不安装部署；真实效果/GPU/跨环境及完整发布另验。WIN01仍待审。来源摘要、逐项需求和实际回执见[当前计划](算法服务演进计划.md)与[交付基线](项目当前状态与交付基线.md)。下方旧候选编号与通过数均为历史，不继承为当前资格。

90批工作区校准：公开组件设计目录的GNN/POD及GNN规划OpenAPI中文说明已去除过时的笼统“无PINN”，明确固定单变量物理组合及限制；不是新增任意物理能力。冻结74候选与当前工作区三处说明代码存在差异，各自测试与包资格分开，详见[当前计划](算法服务演进计划.md)。候选父前提可读不等于物理兼容，仍需联检和运行重验；不能给旧制品补造physics_contract。

## 逐层Shape解释（GRAPH-03，2026-10-24）

`POST /model-architectures/infer-shapes`已支持GNNTopologyModel的预置/保存自定义SAGE/GAT forward。完整JSON、字段/范围、实际分支和计数见[架构能力对照](模型架构设计能力对照.md)及[GNN请求样例](../examples/api_integration/gnn_shape_request.json)。必须区分输入工况[B,C]、节点特征[B,N,H]和输出POD系数[B,R]；这里不是全场重建或任意图运行。

未知POD秩使用R和data_dependent，末层/总参数量为null；给定task_dimensions.pod_modes也只是声明，不证明已拟合或挂载。前端按input_source/side_input_sources展示SAGE/GAT分支，并展示实际去重边数/K；后端只代理/保存，数据方负责网格/变量顺序与可信POD来源。函数式GAT打分行拥有注意力向量参数，勿再对容器重复求和。接口不读数据、不构造模型、不探测设备、不创建Run。静态推导不更改下述训练/组合/恢复职责和准入。

本功能设计的是 `GNNTopologyModel` 内部架构，不是把 POD、GNN 和 Decoder 三个组件合成一个新的基础网络。
执行仍采用既有固定 POD→GNN→Decoder 配方：POD拟合训练场，GNN根据工况预测POD系数，Decoder还原完整场。
外部团队实现编辑器、组件库保存/版本/权限；算法服务提供校验、规模规划和执行，不创建业务数据库。

## 1. 调用流程

1. `GET /capabilities/component-designs` 读取 GNN 的中文Schema和受限执行说明。
2. `POST /component-definitions/validate` 提交 `{"definition": <草案>}`，检查 `valid`；保存返回的含 `definition_sha256` 的完整定义。该接口不保存、不训练。
3. `POST /component-definitions/gnn/plan` 提交下文维度，检查 `valid`、参数量、邻接和POD基底规模。该接口不构造模型，不代表数据或订单已通过。
4. 将固定定义写入原配方 GNN 节点的 `parameters.component_definition`。节点 `component` 仍为 `GNNTopologyModel`，不替换成 `custom:*`。其它POD/Decoder节点与边不变。
5. 调用既有数据校验、生产单、状态/事件、模型下载、候选预检/提交及重试/重训接口。CPU首版不自动发布。

```json
{
  "schema_version": "1.0",
  "component_id": "custom:gnn-small",
  "component_version": "1",
  "display_name": "小型环面GNN",
  "base_component": "GNNTopologyModel",
  "architecture": {
    "contract": "gnn-annulus-v1",
    "hidden_dim": 8, "n_layers": 1, "dropout": 0,
    "aggregator": "sage", "n_heads": 1, "attn_leaky_slope": 0.2
  }
}
```

规划请求：`{"definition": <已校验定义>, "cond_dim": 2, "n_rings": 3, "n_sectors": 4, "n_vars": 1, "pod_modes": 3}`。
模态数可以是拟合前预期值；实际POD拟合后会再次按真实维度检查，不能以规划值替代真实基底。

## 2. 结构字段与实际模型

工况与固定节点位置拼接 → Linear → N层聚合/ReLU/Dropout → 节点均值读出 → Linear/ReLU/Linear → POD系数。

| 字段 | 中文名 | 类型与范围 | 最小验收推荐值 | 对应结构 |
|---|---|---|---|---|
| hidden_dim | 隐藏宽度 | int 1..512；GAT须被头数整除 | 8 | 输入投影、消息层、读出隐藏层 |
| n_layers | 消息传递层数 | int 1..8 | 1 | SAGE或GAT堆叠层数 |
| dropout | 丢弃率 | number 有限0..0.8 | 0 | 每层ReLU之后 |
| aggregator | 聚合方式 | string sage/gat | sage | 邻域均值/稀疏邻域多头注意力 |
| n_heads | 注意力头数 | int 1..16；SAGE固定1 | GAT为2 | 仅GAT生效 |
| attn_leaky_slope | 注意力负斜率 | number 有限(0,1]；SAGE固定0.2 | 0.2 | 仅GAT注意力打分生效 |

SAGE不使用头数或负斜率，固定无效字段以避免创建外观不同但执行相同的架构。上述值仅适合最小合成验收，不承诺业务精度。
固定激活ReLU、均值图读出和环面图构建方式；不支持任意算子或任意上传邻接矩阵。
参数上限500万；条件数1..256，圈/扇区正整数且总节点≤1024，每节点场变量1..32，实际POD模态1..512且不超过场维度。
邻接矩阵节点数平方、POD基底场维度×模态数单独返回；限制不是完整批量内存或实时延迟保证。

## 3. 数据、训练和权重身份

沿用 `annulus-field-pairs-v1` 数据合同，工况与完整场行对齐。拓扑圈数/扇区数/场变量数、变量顺序和切分仍由原配方及数据决定。
自定义模式不提交节点级结构字段或HPO，即使与定义值相同也拒绝；训练轮数、学习率、早停/切分等既有参数保留。
普通GNN仍为既有训练方式；batch_size/seed是候选专用，不因架构设计变成普通训练参数。

候选固定相同组件定义、配方、变量/拓扑、父POD基底与均值；新建优化器，在独立旧/新数据上评估，不覆盖父模型。
组件身份和摘要进入原生配置、阶段/恢复身份；相同形状不同版本不能混用。重训为新任务重新拟合，失败重试恢复可信的自身epoch。
首版CPU、固定POD/GNN/Decoder及ONNX交付。GRAPH-01g增加单固定单变量场PINNConstraint，预置/派生POD×SAGE/GAT父/候选/重训四链已验，物理合同进入原快照及配对评估；01g-2补epoch恢复、自动阶数、坏物理证据拒绝及候选batch重开/生命周期。只复用已有固定质量/动量规则，不支持任意PDE、动态权重；GPU/HPO/跨结构权重迁移/任意图/FMU仍不开放。

恢复粒度：普通GNN每epoch对完整训练集只做一次Adam更新，完成验证/选优后保存epoch检查点；物理损失的分段计算不是额外优化批次，不提供普通batch参数。候选训练才采用小批次，`gnn_checkpoint_interval_batches`正值可保存完整更新边界；默认0仍为epoch。候选显式重训会移除候选间隔/batch/seed并回到普通全批训练，不能宣称保留候选batch策略。
预置GNN既有行为和能力不变。

## 4. 验证依据

源码：`domain/gnn_architecture.py`、`models/gnn_designed.py`、`service/gnn_execution.py`、`service/gnn_candidate_runtime.py`。
专项：`tests/domain/test_gnn_architecture.py`、`tests/service/test_gnn_designed_chain.py`。本批实际结果见 `CODEX_RECONCILIATION.md`，未以历史结果或原型交互代替测试。
