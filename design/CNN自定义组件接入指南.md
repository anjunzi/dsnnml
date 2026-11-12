# CNN 自定义组件接入指南

受控CNN学习率训练已支持公开CPU首轮训练、fresh重训、完整epoch多代恢复及训练完成后的仅交付恢复；参数、三方分工、幂等/取消/资格撤销处理见[CNN受控训练与恢复接入指南](CNN受控训练与恢复接入指南.md)。预检不是执行许可，维护者资格不能由前后端自行声明。

CNN-ND补充：architecture.spatial_dimension支持1/2/3，省略保持2；kernel_size可为奇数或逐轴数组。
BN/池化、数据轴、训练恢复和ONNX同步适配；参数、调用及限制以[多维接入指南](CNN多维卷积接入指南.md)为准。
下文二维请求示例继续有效，不代表当前仅支持Conv2d。

特征形状可通过[只读特征合同API](CNN特征接口与组合开发说明.md)查询；取最后卷积块池化后的向量，不是隐藏头或回归输出。
冻结特征编码器已实现为算法库前置能力，尚未接通组合生产端口。

B4-CNN-4a：已支持固定自定义架构调参与[完整定义列表HPO](CNN自定义架构HPO接入指南.md)，每个试验从头训练，选优仅看validation。

B4-CNN-3已支持[CNN显式结构继承](CNN结构适配与部分权重继承指南.md)：新目标定义、完整模块映射、逐键报告、初始化及严格恢复。
下文同结构规则适用于省略cnn_transfer的候选；显式适配仍冻结物理轴/网格/归一化。

2026-09-23，B4-CNN-1：受控内部架构 → 新组件定义 → 独立生产。
这是算法服务能力，不新建正式前端或业务组件数据库。当前 Python 3.8，最小 CPU 验收；
不能据此宣称任意 CNN、任意组件组合、外部 ONNX 训练、GPU或真实业务精度已验收。

## 1. 三种身份分开

| 字段 | 含义 | 谁维护 |
|---|---|---|
| `node_id` | 当前组合/配方中的节点实例 | 外部配方编辑器 |
| `component` / `base_component` | 算法执行器类型，当前为 `CNNFieldEncoder` | 算法服务 |
| `component_definition.component_id` + `component_version` | 保存后的新组件独立身份，如 `custom:thermal-cnn` + `1` | 外部组件库 |
| `definition_sha256` | 整个定义的规范内容摘要，含身份、显示名及架构 | 算法校验接口生成并在执行时复核 |

新组件不是给预置 CNN 改名：`cnn_designed.py` 按定义构造不同的内部层。
节点仍用稳定执行器类型路由，**不要把业务组件 ID 填进 `node.component`**。
新组件定义完整快照进入生产单、节点指纹、训练检查点、推理快照、报告和模型卡 `extra.component_definition`。
不会替换预置组件、改变已提交订单，或通过同形状的权重推断结构等价。

## 2. 前后端实施顺序

1. `GET /capabilities/component-designs` 取得受控合同、中文字段 Schema、支持执行形状和参数总量上限。
   `GET /capabilities/components` 的 CNN `parameter_schema.properties.component_definition` 使用同源 Schema。
2. 前端编辑 `architecture`；外部后端分配新 `custom:` ID、版本、显示名，调用
   `POST /component-definitions/validate`，请求为 `{"definition": {...}}`。
3. 首次可省略 `definition_sha256`；成功返回 `valid=true`、规范化完整 `definition`、`persisted=false`。
   失败返回 HTTP 200 + `valid=false` + `error_items`（稳定码 `COMPONENT_DEFINITION_INVALID`）；请求对象字段不合法返回 422。
   接口不读数据、不初始化网络、不训练、不创建订单，也不保存业务目录。
4. 外部后端原子保存返回的完整定义，保证 ID/版本不可变、权限和并发控制。
   算法服务不查外部数据库，也不证明目录全局唯一或操作者有修改权限。摘要不是签名。
5. 保存后可选择该新组件创建独立配方：`node.component=CNNFieldEncoder`，
   `node.parameters.component_definition=完整定义`；删除顶层 `channels`、`kernel_size`，
   **不要从预置默认参数里重新补入这两个字段**。普通训练省略hpo；搜索按HPO专门合同显式配置。
6. 调用数据/图预检，再通过原 `POST /production-orders` 提交。新建从头建议显式 `initialization_policy=fresh`。
   定义通过不等于数据、设备、训练或精度通过；状态/事件/模型下载沿用原接口。

修改定义时创建新的组件 ID或版本；若原样带旧摘要而改了架构、名字或版本，算法拒绝。
新草稿重新调用校验接口生成摘要；不要在 JavaScript 自行拼接字符串计算摘要（数字规范化可能不同）。
客户端只需原样保存/回传返回值；服务将 dropout 规范为浮点数后进行 UTF-8、排序键、紧凑 JSON 摘要。

## 3. 受控结构字段

内部输入按维度为`(B,C,L)`、`(B,C,H,W)`或`(B,C,D,H,W)`，C和K来自本单input_variables/output_variables。
各空间轴≥2，stride=1、padding逐轴k//2、dilation=1、groups=1、bias=true；不改变空间尺寸。
顺序是各块 Conv → 可选 BN → 激活，再全局池化 → flatten → 隐藏头 → 无激活输出 Linear。

| 路径（`architecture.`之后） | 类型 / 范围 | 中文名 | 推荐值 | 中文解释 |
|---|---|---|---|---|
| `contract` | 固定字符串 `cnn-sequential-v1` | 架构合同 | 固定值 | 不接受 Python 源码、任意算子或任意网络图 |
| `spatial_dimension` | 可选整数1/2/3，省略2 | 卷积维度 | 按数据选择 | 所有块统一Conv1d/2d/3d，预置CNN保持二维 |
| `blocks` | 数组，1..8项 | 卷积块列表 | 2块 | 可增删、调整顺序；列表顺序就是计算顺序 |
| `blocks[].out_channels` | 整数1..512 | 输出通道数 | 16、32 | 每个块可分别设置，输入通道由前块推导 |
| `blocks[].kernel_size` | 整数1/3/5/7或长度等于维度的此类整数数组 | 卷积核尺寸 | 3 | 标量为每轴相同尺寸；数组按L/HW/DHW，保持空间尺寸 |
| `blocks[].batch_norm` | boolean | 批归一化开关 | true | 开关只决定结构，不是训练时冻结策略；eps/momentum等固定默认 |
| `blocks[].activation` | `relu` / `tanh` | 块激活函数 | relu | 即使张量尺寸相同，改变激活也属于结构变化 |
| `global_pool` | `avg` / `max` | 全局池化 | avg | 各空间轴压缩至1；池化类型匹配维度，不是局部MaxPool |
| `head.hidden_dims` | 整数数组0..3项，宽度1..1024 | 隐藏全连接层 | `[]` | 空列表直接输出，最终K维层自动创建 |
| `head.activation` | `relu` / `tanh` | 隐藏头激活 | relu | 每个隐藏层后使用；最终输出不激活 |
| `head.dropout` | 有限数0..0.8 | 隐藏头丢弃概率 | 0 | 隐藏层激活后生效；没有隐藏层必须为0；不作用于卷积块 |

除spatial_dimension可省略保持二维外，结构字段明确必填；推荐值不是数据验证结果。
当前上限为5,000,000个可训练参数，定义预检用最小C=K=1先检查内部预算，图及运行按实际C/K再检查。
该上限不是内存/RSS或训练时长保证；优化器、激活和数据仍消耗额外资源。
不接受布尔冒充整数、NaN/Infinity、未知字段、未知算子。没有残差分支、局部池化、任意stride、
卷积Dropout、分类头、稠密场输出或任意特征组合；固定CNN→LSTM内部路径已适配，公开组合生产另列演进项。

## 4. 训练、恢复与微调边界

- 预置 CNN：省略 `component_definition`，原构造器、默认参数、HPO和恢复策略不变。
- 自定义 CNN：复用原数据归一化、Adam、验证选优、最终test和物理量 ONNX 交付流程；支持复制配置fresh重训。
- 同结构候选：原 candidates/validate 与 candidates 接口可用，完整定义及变量/网格冻结；
  继承全部参数，新 Adam；冻结父数据归一化。省略更新策略时BN统计继续更新、计数重新开始；
  B4-CNN-2已支持[仅头/指定模块及BN策略](CNN指定模块微调接入指南.md)。可做固定旧/新数据配对评估，不自动发布。
- 普通自定义训练恢复：完整epoch或显式batch点；同时恢复 Dropout RNG、数据顺序、优化器、当前及最佳权重。
  仅读当前Run或直接重试来源，不读全局其它订单；有来源却无有效恢复点、损坏、结构或设备不符均拒绝，不能悄悄从头训练。
  需要从头时通过新订单/重新训练入口明确表达。
- 自定义候选已完成最小CPU的epoch/batch保存失败→服务重启→真实节点进程重试验收；恢复时还冻结父身份。
  不据此更改预置CNN候选原 `not_evaluated` 声明，也不承诺跨设备/跨平台逐位一致。
- 自定义结构支持受控HPO；不与incremental共用。仅头/模块冻结使用 cnn_update_policy，继承权重的结构变更使用正式 cnn_transfer，不能添加自由字段或静默跳过不匹配项。

ONNX输入仍为物理量NCHW C-order展平 `(B,C*H*W)`，输出物理量 `(B,K)`，仅B动态；
内嵌归一化，不二次处理。FMU走原外层交付门禁，本轮未验收自定义结构FMU或GPU。
原生快照是算法内部学习状态，不是外部任意pickle导入合同；重建自定义结构应使用
`build_cnn_model(payload["parameters"])`，不能把新快照的config强行传给旧 `CNNFieldConfig`。
一般外部推理继续使用交付ONNX，无需自行读取原生权重。

## 5. 文件与复现

- [可提交定义 Schema](../contracts/cnn-component-definition.schema.json) 与
  [最小新组件定义](../contracts/examples/cnn-component-definition.json)，由运行合同生成。
- 数据直接复用 `sample_data/minimal_cnn_field/cnn_grids_minimal.npz` 与既有本地生产单：
  只把CNN节点的channels/kernel_size删除、填入示例定义；其余数据绑定/网格/变量保持原值。
  示例仅验证链路，不推荐把示例宽度当真实工程最优结构。
- `python -B -m scripts.build_cnn_design_contract --check`：无Torch/训练/文件写入的同源检查。
- 真实数值和HTTP验收命令、数量及未验证项见[回流记录B4-CNN-1](../CODEX_RECONCILIATION.md)。

原 `cnn-actual-structure.json` 仍是预置模型只读描述，不是本定义的另一种提交形式。
离线参考原型仍演示保存/返回交互，不连接这些API；正式内部结构画布由外部团队按本表开发。
