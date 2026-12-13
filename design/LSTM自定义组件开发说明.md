# LSTM 自定义组件：独立 CPU 接入指南

状态：ARCH-01d 已接通独立、无 PINN 的自定义 LSTM CPU 首版：新训练、fresh 重训、同定义候选、完整 epoch 重试、评估及有状态 ONNX。
GRAPH-01f另接通派生POD→自定义LSTM→Decoder同网格CPU组合，见[专用指南](POD-LSTM派生同网格组合接入指南.md)，不得沿用独立黑匣的数据/状态ONNX合同。
TRAIN-01ah另接通单个固定PINNConstraint挂载自定义LSTM的CPU链：定义、目标、变量/单位、规则及正权重冻结，父/候选/重训/epoch与batch续训、同机重开及固定规则专项联合162项通过，见[LSTM＋PINN规划](LSTM-PINN候选训练接入规划.md)。内部网络定义与图上的物理约束节点仍分层，不能在网络层设计器中插入任意PDE。
本节独立黑匣与派生同网格路径尚不支持 GPU、任意组件组合/物理方程、动态物理权重、注意力、双向、HPO 或跨结构部分继承；不代表真实业务精度/容量/完整发布验收。

## 结构与字段

实际源码 `dsnnml/models/lstm_blackbox.py` 的 Phase 1：
输入归一化 → LSTM 层 0 → Dropout → … → LSTM 层 N → Dropout → Linear → 输出反归一化。
每个 LSTM 单向、内部 num_layers=1、batch_first=True、有两组偏置；所有层采用同一 Dropout 概率。
注意力虽然存在库级方法，默认不挂载，首版设计合同不开放。双向、任意代码与任意输出头也不开放。

| 字段 | 类型/约束 | 中文含义 |
|---|---|---|
| schema_version | 固定字符串 1.0 | 定义版本 |
| component_id | custom: 前缀受控标识 | 外部组件库分配的新组件身份 |
| component_version | 1～64 位受控标识 | 不可变组件版本 |
| display_name | 1～128 字符、非全空白 | 显示名称 |
| base_component | 固定 LSTMBlackbox | 执行器类型，不是新组件身份 |
| architecture.contract | 固定 lstm-stacked-v1 | 单向堆叠结构合同 |
| architecture.hidden_dims | 1～8 个整数，每项 1～1024 | 按实际顺序指定层宽；建议先使用小结构如 [32,16] |
| architecture.dropout | 有限数值 0～0.8 | 每层后丢弃率，包括最后一层；建议 0.1 |
| definition_sha256 | 64 位小写摘要 | 整个规范化定义（不含摘要字段）的 SHA-256 |

输入/输出维度由任务变量绑定确定，不保存训练数据、权重或归一化统计到组件定义中。
窗口长度、优化器、学习率仍是训练合同，不混入内部架构。新定义限制不改变旧预置模型的参数范围或默认值。
身份摘要覆盖名称和版本；规范化 Dropout 为浮点数。摘要不是签名、授权、持久化成功或执行资格。

## 当前算法侧接口（内部 Python，不是外部 SDK 承诺）

`dsnnml.domain.lstm_architecture` 提供：

- `lstm_definition_schema()`：返回独立的中文 Schema 对象。
- `validate_lstm_definition(draft, require_digest=False)`：规范化草稿并计算摘要；已带错误摘要则拒绝。
- `validate_lstm_definition(pinned)`：校验固定定义，不改调用者对象。
- `lstm_architecture_plan(pinned, input_dim, output_dim)`：纯算术生成逐层模块映射和参数数量，不加载 Torch。

输入/输出维度限定 1～4096；结构参数总数最多 500 万。计数包含 LSTM 双偏置和输出 Linear 偏置，不含归一化 buffer；不是显存或容量承诺。
计划结果 production_training_supported=true 表示受控 CPU 执行能力存在，不代表当前订单资格；保存新组件的业务持久化仍由外部团队负责。

## 当前验收与后续边界

152批使用136冻结资料和原算法wheel，在Windows/Linux Python3.8分别完整运行自定义设计全链11项、预置固定物理候选9项及四类规则4项，共24通过。自定义定义绑定、三步ONNX输出、普通/候选epoch恢复、结构双重来源及坏身份拒绝均有本次证据；只测CPU，负向gpu/cuda:0/auto字符串检查不执行GPU。此前162项等为历史专项，不能叠加成本次通过数。完整回执、数值/进程边界见[演进计划](算法服务演进计划.md)。

153批已同步工作区`GET /capabilities/component-designs`的LSTM中文描述：独立黑匣支持无物理节点或单个固定PINNConstraint；同网格POD/LSTM组合不支持物理节点。固定物理必须有有效输出相关规则、固定正权重和匹配目标/变量/单位；候选冻结父定义、物理配置及归一化。既有字段、开关、执行资格和训练行为不变，目录仍不是订单/父模型许可。两平台设计/固定物理合同各41项通过，本批不训练。136冻结包保留旧描述，未重建或重绑证据；详见[演进计划](算法服务演进计划.md)及[LSTM＋PINN范围](LSTM-PINN候选训练接入规划.md)。

最小合成数据 CPU 已验证独立训练、快照/最佳权重、连续三步 ONNX 与原生一致、候选预检/配对评估/新 AdamW、重训、普通与候选完整 epoch 重试。
公开 TestClient 使用默认节点子进程训练；故障注入恢复使用既有受控进程内 Runner，非操作系统硬退出验证。
Transformer/GNN及五类非神经网络定义也已接通限定首版，见[架构设计能力对照](模型架构设计能力对照.md)，不再作为尚未开始的开发项。同网格派生组合验收独立记录；完整版本、其它组合、GPU、跨结构迁移仍另行验收。

### ARCH-01c 内部构造与快照身份

`models/lstm_designed.py:build_designed_lstm` 从固定定义构造现有 LSTMBlackbox，不另写网络。
显式有序输入/输出变量及窗口长度与结构分离；构造器已删除 structural_overrides 形参，传入即按未知关键字拒绝（包括空对象或None），不允许双重结构来源。
可选归一化只能包含完整四字段，校验维度、有限值和正标准差；不能借 statistics 覆盖结构。
构造器本身不读取数据或训练；公共执行器经内部 TrainingConfig 绑定它，再复用既有 Trainer、AdamW、数据与导出链。
自定义模型的推理快照 model_config 增加完整 component_definition，身份/版本不一致即使张量同形状也拒绝。
预置模型不新增该字段。完整定义进入图/内部配置摘要与阶段执行指纹，组件版本变更即改变恢复身份；推理快照仍不是训练进度检查点。
完整 epoch 检查点通过现有 Trainer 保存优化器、随机状态与进度，显式 retry 保留原不可变订单；不支持靠改结构续训或任意时刻恢复。
不迁移历史检查点、不创建业务组件数据库，不改变预置 LSTM 默认结构。

## 后端接入顺序

1. `GET /capabilities/component-designs`：按 base_component 找到 LSTMBlackbox，读取中文 definition_schema。
   LSTM 返回 production_training_supported=true、execution_shapes=[blackbox,same_grid_temporal_v1,cnn_temporal_v1]、execution_parameter=recipe_snapshot.nodes[].parameters.component_definition、hpo_supported=false。第三种形状限定冻结CNN→LSTM的下游定义，支持CPU或单卡CUDA整轮训练，批次检查点仅CPU。
   新增的 production_training_supported 是自定义架构能力，不否定预置 LSTM 的已有训练能力。
2. `POST /component-definitions/validate` 提交下面的草稿；首次可省略摘要。返回 valid=true 时取完整 definition 保存到外部组件库。
   persisted 始终 false；算法不检查外部库 ID 是否重复，版本不可变性和保存事务由外部后端负责。
3. `POST /component-definitions/lstm/plan` 提交返回的固定 definition、input_dim=3、output_dim=2。
   本例返回 parameter_count=650；valid=true 仅代表结构和给定维度在预算内，不代表数据或训练资格。
4. 创建单节点 staged 配方，节点 component=LSTMBlackbox、kind=neural_network、trainable=true，端口 training_data→predictions。
   parameters 中放完整固定 component_definition、input_variables/output_variables、seq_len/stride/epochs/batch_size/lr/seed。
   **删除 hidden_dims、dropout、attention_heads，不允许 hpo**；不能把预置默认字段合并进自定义节点。
5. 通过 POST /production-orders 提交完整订单，device=cpu、requested_delivery_format=onnx，数据绑定为同一 timeseries-supervised-v1 Parquet 合同。
   后续状态、事件、模型卡、下载、失败 retry、retrain、candidates/validate 与 candidates 沿用原 API；候选复制同一结构，更新数据并使用新 AdamW，不自动发布。

```json
{
  "definition": {
    "schema_version": "1.0",
    "component_id": "custom:lstm-small",
    "component_version": "1",
    "display_name": "小型时序组件",
    "base_component": "LSTMBlackbox",
    "architecture": {
      "contract": "lstm-stacked-v1",
      "hidden_dims": [8, 4],
      "dropout": 0
    }
  }
}
```

草稿校验要求明确base_component。本页使用LSTMBlackbox；通用`POST /component-definitions/validate`同时接受能力目录中的CNNFieldEncoder、TransformerAnomalyDetector、GNNTopologyModel、SACAgent，以及PODReducer、DMDReducer、KrylovReducer、BalancedTruncationReducer、RBFLifter受控派生定义。前端按`GET /capabilities/component-designs`返回的Schema生成各类表单，不把本页LSTM字段套给其它组件，也不将类型写死为CNN/LSTM两种。未知类型明确拒绝，不回退到CNN。定义校验不代表各类组件具有相同训练、组合或候选资格。
计划请求仅允许 definition/input_dim/output_dim；维度必须是真正的整数，不转换字符串、布尔或小数。
请求结构/维度错误返回 HTTP 422；定义、摘要或预算不满足返回 HTTP 200 + valid=false + error_items，plan=null。
校验错误复用 COMPONENT_DEFINITION_INVALID；修改固定定义后需重新校验，接口不会静默修复错误摘要。
前端展示错误及建议，不把失败结果保存为可用训练组件。上述三个设计/规划操作不读取数据文件、不训练、不创建订单/Run；production-orders/candidates/retrain 才创建训练任务。
