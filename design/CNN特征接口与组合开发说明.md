# CNN 特征接口与组合开发说明

当前口径（2026-10-25）：固定冻结CNN→LSTM生产组合已完成，不能再以下方早期“尚未实现”判断现状。GRAPH-03解释真实特征/窗口/最终输出Shape；GRAPH-02已完成保存LSTM定义的1D/2D/3D来源、统一预检、CPU生产/恢复/fresh、完整请求样例及双平台各838项固定组合影响面验收。以[当前接入说明](CNN-LSTM网格时序数据与接入说明.md)和[计划首节](算法服务演进计划.md)为准；仍不支持任意features连线或联合训练。以下保留CNN-4b.1～3的历史前置设计。

2026-09-23，CNN-4b.1：**组合前置能力已实现，组合生产训练尚未实现**。
后续CNN-4b.2已按用户确认推进CNN→LSTM：新增[时序数据预检与库计算路径](CNN-LSTM网格时序数据与接入说明.md)，阶段生产执行仍未接通。
CNN-4b.3已完成成功非HPO CNN来源绑定/数据联检，见该指南第6节；原结构预检仍不读文件或验证权重。
预置/自定义CNN都有真实encode路径，但当前生产图仍只有training_data→predictions用法。
本批没有新增可连线的features生产端口，不改变普通训练、HPO、候选、恢复或现有ONNX交付。

## 1. 特征与预测值分开

物理网格 → 固定输入均值/尺度归一化 → 卷积块 → 全局池化 → 展平 → **池化特征**。
回归任务会再经过回归头及输出反归一化；特征路径不经过这两步。

| 内容 | 形状 | 含义 |
|---|---|---|
| 输入网格 | (B,C,H,W)，库包装器接收NCHW C-order展平的(B,C*H*W) | C为有序物理变量，H/W固定，B为批量 |
| 池化特征 | (B,F) | F=最后卷积块out_channels，没有直接物理单位 |
| 回归预测 | (B,K) | K=output_variables长度，输出为物理目标 |

例如2通道、3×4网格、channels=[16,32]、1个回归目标：展平输入24维、特征32维、预测1维。
自定义隐藏头为[5]、最后卷积块为6通道时，特征仍为6维，不是5维或K维。
预置池化为avg；自定义可为avg/max，依已校验定义确定。
特征不是POD系数、GNN节点或LSTM时间窗口；同宽度不证明同一表征空间。
不同权重、归一化或架构的特征不能直接混用；形状校验也不能识别错误展平的NHWC数据。

## 2. 只读API

发现入口：`GET /capabilities/component-designs` 的CNN项新增 `feature_validation_endpoint`。
实际调用：`POST /component-features/cnn/validate`。

```json
{
  "parameters": {
    "input_variables": ["temperature", "pressure"],
    "output_variables": ["power"],
    "grid_height": 3,
    "grid_width": 4,
    "channels": [16, 32],
    "kernel_size": 3
  }
}
```

自定义用已校验完整component_definition替代channels/kernel_size，不接受裸architecture。
只提交结构字段；从订单/trial复制时去掉epochs/batch_size/lr/seed/hpo/incremental等。
HPO应使用**选中trial**的实际结构，不用搜索节点默认架构。不接收文件路径、权重、数组或目录操作。

| 请求字段 | 类型/范围 | 中文名 | 推荐来源/值 | 中文解释 |
|---|---|---|---|---|
| input_variables | 非空且去空白后唯一的string[] | 输入变量顺序 | 与数据C维及来源模型一致 | 通道数相同不表示语义一致 |
| output_variables | 同上 | 原回归目标顺序 | 来源模型目标列表 | 用于完整结构参数量校验，不是特征维名 |
| grid_height/grid_width | integer≥2，不接受bool | 网格高/宽 | 从数据合同读取 | 无通用默认 |
| channels | 非空正整数数组 | 预置卷积通道 | 省略使用生产默认[16,32] | 仅预置路径，不新增原有层数上限 |
| kernel_size | 正奇整数 | 预置卷积核 | 3 | 同预置构造器，不套用HPO枚举 |
| component_definition | 完整对象，摘要有效 | 自定义组件定义 | 原样回传定义校验结果 | 与channels/kernel_size互斥；沿用自定义范围/500万参数限制 |

成功HTTP200、valid=true，返回feature_contract：

| 返回字段 | 示例 | 中文解释 |
|---|---|---|
| contract/validation_scope | cnn-pooled-features-v1 / structure_only | 特征合同，不是生产配方；没有读数据或加载权重 |
| input_shape/flat_input_shape/output_shape | [null,2,3,4]/[null,24]/[null,32] | null表示动态B |
| input_layout | NCHW_C_order | 展平顺序 |
| extraction_point/global_pool | pool(conv(normalized_grids)).flatten(1) / avg | 真实截取位置和池化 |
| component_identity | 自定义ID/版本/摘要，预置为null | 架构身份，不是权重身份 |
| normalization | pinned_source_input_mean_and_scale | 固定来源模型输入统计，不重新拟合 |
| output_semantics | latent_features_without_physical_units | 潜在表征无直接物理单位 |
| regression_head_included/output_denormalization | false/false | 不经过回归头或输出反归一化 |
| weights_verified | false | 不校验已训练权重 |
| production_port_available/composition_training_supported | false/false | 不授予features连线或组合训练资格 |

语义错误HTTP200、valid=false、feature_contract=null，error_items码为CNN_FEATURE_CONTRACT_INVALID。
封装非法（如未知顶层字段）返回422。不能仅看HTTP200判断通过。
接口无论成功失败均不创建任务、保存组件、分配实际网络或启动训练。

## 3. 冻结编码器（算法库）

`dsnnml.models.cnn_features.FrozenCNNFeatures`接收已构造的受控CNN对象、input_mean/input_scale和H/W。
不读取外部pickle，不导入任意ONNX，不自动验证来源；未来阶段适配器必须先验证来源与摘要。

- 当前仅CPU float32；核验声明架构/实际骨干、状态键/形状/类型、有限值及BN非负统计。
- 拷贝骨干和输入统计，不共享来源状态；不把回归头复制进特征路径。
- 固定eval/无梯度；下游容器train()不会切换其BN，不对输入或骨干反向传播。下游头可获得梯度，但不是联合训练。
- 输入须非空、有限且按物理NCHW展平；尺度有限且正，非有限特征拒绝。
- 预置/自定义avg/max及动态B的ONNX数值对照已验证；这是库测试导出，不是新增公开模型下载端点。
- 已验证普通预置、自定义和HPO选中模型的最小训练快照，来源文件保持不变。

外部业务后端调用合同API即可，不应绕过算法服务读取/反序列化原生快照或改写权重。

## 4. 后续开发与团队分工

| 方向 | 数据要求 | 未实现的关键环节 |
|---|---|---|
| CNN→LSTM（已确认优先） | 网格帧序列、时间轴/轨迹边界、预测目标、固定切分；开发数据预检/安全取窗已实现 | 成功非HPO来源绑定已实现；阶段制品/生产训练及完整恢复未实现，库冻结计算路径已验证 |
| CNN→GNN | 每个空间节点对应的网格块、节点顺序、边/拓扑、监督目标 | 逐节点编码对应拓扑；全局向量不能直接当整图；语义/坐标/阶段训练及恢复 |

建议先冻结CNN做分阶段组合；端到端联合训练另设合同，不能把冻结编码器改名为联合训练。
阶段制品须绑定来源权重摘要、架构、输入统计、有序变量、网格、数据摘要/切分与特征位置。
缓存不可混用编码器；新订单、重试、来源缺失/损坏、取消、选优、端到端评估和交付须真实验收。
上述来源及生产阶段要求尚未完成；用户已确认先CNN→LSTM，开发态数据Schema见新指南，不要求外部DB迁移。

前端可展示形状/语义与未接通状态，不能生成features生产边；后端转发预检、维护业务身份，不处理内部权重。
本轮40专项及相关回归共187通过、1跳过；仅Python3.8最小CPU，未验GPU、正式页面、Linux、FMU、容量或部署。
详见[当前基线](项目当前状态与交付基线.md)与[回流记录](../CODEX_RECONCILIATION.md)。
