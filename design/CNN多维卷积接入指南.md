# CNN 一维／二维／三维卷积接入指南

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

本批CNN-ND扩展原有算法服务，不新增业务数据库或正式前端。预置CNNFieldEncoder保持Conv2d；
通过设计自定义组件选择Conv1d/Conv2d/Conv3d，保存后有独立组件ID/版本/摘要，生产节点仍使用component=CNNFieldEncoder。
省略spatial_dimension的现有定义仍是二维，不自动修改定义摘要或重写已有模型。
测试与未验收范围以[当前基线](项目当前状态与交付基线.md)和[回流记录](../CODEX_RECONCILIATION.md)为准。

## 1. 模型层与字段对应

| 模型层／规则 | 配置字段 | 类型／范围 | 默认／推荐 | 中文解释 |
|---|---|---|---|---|
| 整个卷积主干维度 | component_definition.architecture.spatial_dimension | integer，1/2/3；不能为bool | 省略2；按数据选，不替用户猜 | 1为Conv1d，2为Conv2d，3为Conv3d；同模型所有块统一维度 |
| Conv输出通道 | architecture.blocks[i].out_channels | integer，1..512 | 必填；最小验证4、6 | 下一层输入通道自动沿用上层输出 |
| Conv卷积核 | architecture.blocks[i].kernel_size | 1/3/5/7，或长度等于维度的此类整数数组 | 必填；推荐3 | 标量表示每轴同尺寸；如3D的[3,1,3]，顺序D/H/W |
| BatchNorm | architecture.blocks[i].batch_norm | boolean | 必填；推荐true | 自动使用BatchNorm1d/2d/3d；统计冻结仍由候选update_policy控制 |
| 激活 | architecture.blocks[i].activation | relu/tanh | 必填；推荐relu | 每个卷积块独立配置 |
| 全局池化 | architecture.global_pool | avg/max | 必填；推荐avg | AdaptiveAvgPool或AdaptiveMaxPool与维度匹配，所有空间轴归并为1 |
| 展平 | 固定flatten(1) | 不开放配置 | 固定 | 输出[N,F]；F为最后卷积块通道数 |
| 回归头 | architecture.head | 既有hidden_dims/activation/dropout | 保持原合同 | 最后自动添加K维Linear；不是逐点稠密场解码 |

块数1..8，隐藏全连接层0..3，维持stride=1、padding逐轴kernel//2、dilation=1、groups=1。
空间形状保持不变。不同维度卷积混接、任意stride/padding、转置卷积和稠密输出不在本批范围。
显式二维与省略二维数学上相同，但完整定义内容不同会产生不同摘要；不要在已固定定义上擅自补字段。

## 2. 选择数据后如何绑定

| 维度 | grids形状 | 节点parameters必填空间字段 | 内部归一化广播形状 | ONNX输入布局 |
|---|---|---|---|---|
| 1D | [N,C,L] | grid_length=L | [1,C,1] | [N,C×L]，NCL_C_order |
| 2D | [N,C,H,W] | grid_height=H、grid_width=W | [1,C,1,1] | [N,C×H×W]，NCHW_C_order |
| 3D | [N,C,D,H,W] | grid_depth=D、grid_height=H、grid_width=W | [1,C,1,1,1] | [N,C×D×H×W]，NCDHW_C_order |

空间字段均为整数≥2，由数据读取后确认，没有业务推荐默认值。只允许对应维度的空间字段，不提交其它维度轴。
input_variables对应C轴，output_variables对应K轴；所有切分共享相同顺序与空间形状，输出始终[N,K]。
沿用grid-supervised-v1的六数组NPZ：train/validation/test各自的*_grids与*_targets。
不通过伪造H=1将1D伪装为2D，不将D并入通道，也不自动猜测、插值、换轴或切分。
仅数据质量预检省略参数时仍按原二维规则；ND预检请传匹配的component_definition及空间字段。

训练集拟合统计量，validation选最佳轮，test只评估。Conv1d目前采用对称same padding，不是因果卷积；
若L表示时间，数据方负责窗口目标对齐、预测时可见性和跨切分原始来源隔离。3D的D是明确登记的空间轴，
不是自动添加的时间窗口。形式校验不能证明物理单位、朝向或数据独立。

## 3. 后端调用顺序

推理补充（ONLINE-02h）：正式导出的`grids`输入是二维物理量展平值，不是直接ND张量。
ONNX内部完成reshape、训练集统计量归一化和输出反归一化；调用方不要重复标准化。
例如3D原数据`[B,C,D,H,W]`，`flat = grids.astype(np.float32).reshape(B, -1, order="C")`；
SDK `engine.predict(model_id, flat)`，gRPC `PredictRequest(model_id=..., inputs=flat.reshape(-1).tolist(), batch=B)`。
输出展平值恢复为`[B,K]`，K和目标顺序取模型卡output_variables；单样本会话Step传`flat[0]`。
不要交换轴、将通道放到末尾或只凭总元素数相等判定语义一致。

同语义不同训练版本使用不同model_id注册；GetSession/SwitchSession/RollbackSession和Step版本前置条件
见[服务说明](../dsnnml/service/README.md)。CNN为stateless，回退恢复模型绑定，不会撤销外部结果；
多个ID可能宽度相同却物理通道不同，引擎不会自动认证这种语义兼容性。后端应先核对模型卡的
input_variables/output_variables、单位、input_shape、flatten_order，再发起显式切换。
本轮3项正式产物专项覆盖预置2D/自定义1D和3D，每维2版本、每版本1轮CPU；不是全部架构枚举或业务精度验收。

1. GET /capabilities/component-designs读取真实定义Schema；新增spatial_dimension不是节点顶层训练参数。
2. 构建定义草稿，POST /component-definitions/validate取得规范定义和definition_sha256。
3. 外部组件库保存独立component_id/component_version及完整定义，保持不可变；算法不写业务库。
4. 物化六数组数据，固定版本/SHA-256和变量顺序；调用现有数据预检，参数含相同定义和空间轴。
5. 节点携带component_definition、空间字段、变量名及训练参数；不要再混传channels/kernel_size。
6. 图预检后，将同一完整订单交给`POST /production-orders/validate`，确认`valid=true`且`submission_ready=true`并处理告警；按用户执行意图调用`POST /production-orders`提交独立CNN，再轮询`GET /jobs/{id}`。图就绪不等于整单准入。
7. 成功后通过既有model/card接口交付；按模型卡flatten_order展平原始物理数据，归一化已嵌入ONNX。

capabilities/components.parameter_schema顶层required只有输入/输出变量；空间轴由allOf条件约束，
前端不能因顶层required未列H/W就当成可选。JSON Schema与算法校验均保留条件要求。
二维预置请求不变。当前新维度在自定义组件路径开放，不增加CNN1D/CNN3D两个平行执行器。

## 4. 微调、恢复和搜索

- 同结构候选沿用父完整定义、维度、网格和归一化，支持all/head_only/selected_modules及BN统计策略。
- 显式cnn_transfer可在同维度、相同物理轴/网格下继承兼容完整模块，未映射模块初始化；禁止跨维度继承，包含看似兼容的head。
- 普通训练支持完整epoch与完整batch恢复；固定定义/轴/数据/种子/执行身份，损坏来源不静默从头。
- 同维度完整定义列表HPO或固定定义lr/batch_size搜索沿用原预算、validation选优和严格恢复；不搜索维度，不与incremental共用。
- 换维度须创建新组件定义并从头训练，不能将Conv2d权重reshape成Conv1d/3d权重。

## 5. CNN→LSTM组合

已有内部双节点执行、来源固定、特征制品、训练恢复、评估/交付适配到1D/2D/3D。
逐帧grids为[T,C,L]、[T,C,H,W]或[T,C,D,H,W]；时间历史另由sequence_length控制。
temporal参数显式spatial_dimension=1/3并携带对应空间轴，来源CNN必须同维度、同物理轴/形状。
CNN池化后始终得到[T,F]，LSTM消费历史特征，交付ONNX包含物理输入到预测的完整路径。
来源/完整配方公开只读预检可用；4b.11已接CPU生产两节点订单、Run终态/验收/ONNX下载及epoch重试，
production_training_supported为true。1D/3D内部链路已验，公开HTTP组合ND专项仍需单列，见CNN-LSTM接入说明。
不宣称CNN→GNN、任意组合、GPU/FMU或真实业务验收已完成。

## 6. 资源与验收边界

受控定义≤500万参数；ND训练在模型分配前增加激活估算≤64MiB：batch×空间体积×(输入通道+各块输出通道和)×4×8。
超限拒绝，提示减小批量/网格/架构；不是实际峰值RSS保证，也不证明GPU容量。二维原资源策略不变。
NPZ未压缩成员≤256MiB，时序NPZ与缓存沿用更严格预算，特征提取和完整物理评估按所有空间轴体积估算。
本批只验最小CPU；GPU、FMU、跨平台、压力、业务精度和生产部署未验，不升级依赖或自动发布。

## 7. 最小样例

仓库提供examples/cnn_nd/conv1d及conv3d，各含独立训练订单、定义、六数组数据、时序五数组及预检请求。
本机样例URI是生成时的绝对路径；跨机器移动后重新生成，不能只改文件不更新摘要。
生成器不训练、不覆盖已有目录：

```powershell
$env:PYTHONPATH='.'
& .venv38/Scripts/python.exe -B scripts/generate_cnn_nd_samples.py --dimension 1 --output-dir 新的1D样例目录
& .venv38/Scripts/python.exe -B scripts/generate_cnn_nd_samples.py --dimension 3 --output-dir 新的3D样例目录
```

训练9/验证5/测试5，C=2、K=2；1D长度7，3D形状2×3×4。时序18帧，窗口2，对应6/3/3个合法窗口。
模拟目标仅用于验证通路，不代表真实物理拟合或工程精度。生成数据不会自动提交训练。
