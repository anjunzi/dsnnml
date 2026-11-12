# CNN 真实结构与参数映射

CNN-ND：自定义构造器已支持Conv1d/2d/3d及对应BN/池化，见[多维接入指南](CNN多维卷积接入指南.md)。
本文件模块树专门说明未改变的预置Conv2d，不代表全部自定义CNN结构。

B4-CNN-1补充：下文专门描述**预置 CNN**；其默认结构保持不变。
新自定义组件已通过独立构造器 `dsnnml/models/cnn_designed.py` 接入，支持受控卷积块/池化/隐藏头/Dropout。
提交合同、参数和验收见[CNN自定义组件接入指南](CNN自定义组件接入指南.md)，不能拿下方只读JSON代替新定义。
下文“本轮未训练”为最初B1静态批次的记录，不代表后续B4验收状态。

2026-09-23 源码静态核对；需求 CNN-01/CNN-02/PAR-01/DES-01..03/TRAIN-02..03。
机器可读版本：[cnn-actual-structure.json](../contracts/cnn-actual-structure.json)；
Schema：[cnn-actual-structure.schema.json](../contracts/cnn-actual-structure.schema.json)。
这是已实现结构的**只读说明**，不是新增 API，不接受作为订单或自定义层图提交。
本轮没有模型实例化、trace、训练或推理；形状和键由构造器及前向源码推导。

## 1. 单模型内的实际路径

来源：`dsnnml/models/cnn_field.py::CNNFieldConfig/CNNFieldEncoder`，
`dsnnml/service/cnn_execution.py::_parameters/_execute_dataset`。

```text
内部输入 (B,C,H,W)
  → [Conv2d → BatchNorm2d → ReLU(inplace=True)] × len(channels)
  → AdaptiveAvgPool2d(1) → (B,channels[-1],1,1)
  → Tensor.flatten(1)    → (B,channels[-1])
  → head: Linear(channels[-1],K) → (B,K)
```

`B` 是当前批次样本数；`C=len(input_variables)`；`K=len(output_variables)`。
生产要求 `C,K>=1`、`H,W>=2`；`kernel_size` 为正奇数，padding=k//2、stride=1，保持 H/W。
库默认 channels=[64,128,256]，**生产默认 [16,32]**，不能互换。
库允许 n_outputs=0 返回特征；生产合同只开放 K>=1 的监督回归。

| 模块 / 作用 | 真实位置和形状 | 权重与缓冲 / 是否可编辑 |
|---|---|---|
| 卷积：局部共享权重提取特征 | 第 i 块 `conv.{3*i}`，(B,C_prev,H,W)→(B,C_i,H,W)，i 从0开始 | weight=(C_i,C_prev,k,k)，bias=(C_i)；channels/k 可在新配方调，候选冻结 |
| BN：标准化中间通道 | `conv.{3*i+1}`，形状不变 | weight/bias=(C_i)；running_mean/running_var=(C_i)，num_batches_tracked=标量；不开放 BN 参数 |
| ReLU：非线性 | `conv.{3*i+2}`，形状不变 | 无权重/缓冲；类型和位置固定，不能从页面切换 |
| 卷积块：上述三层的显示分组 | 不是额外 nn.Module，模型实际是平坦 Sequential | 不增加 state_dict 前缀；折叠/展开不改变计算 |
| 池化：每通道空间平均 | `pool`，AdaptiveAvgPool2d(1) | 无权重/缓冲；不是 MaxPool，不开放切换 |
| Flatten：合并末三轴 | `encode()` 的 `.flatten(1)` | 函数操作，不是注册的 `nn.Flatten`，没有 state_dict 键 |
| 全连接 / 回归头 | `head`，单 Linear(C_last,K)，无末尾激活 | head.weight=(K,C_last)，head.bias=(K)；没有隐藏全连接层，不加 softmax |
| Dropout | **当前不存在** | 教学概念或未来目标，不开放 dropout 字段 |

BN 构造器只传 num_features；本机已安装 PyTorch 源码的默认值为 eps=1e-5、momentum=0.1、
affine=true、track_running_stats=true。Conv2d 未覆盖的默认 stride=1、dilation=1、groups=1、bias=true。
这些是实现依赖，不是新增公开参数；依赖变化需复核。生产 float32 权重与浮点缓冲，BN 计数为 int64。

可学习参数数由源码推导：Σ_i(C_i×C_prev×k²+3×C_i)+K×C_last+K。
BN 缓冲元素数是 2×Σ_i C_i+块数，不计为可学习参数。
例如 C=2、channels=[16,32]、k=3、K=1：5073 个可学习参数、98 个 BN 缓冲元素。
这是指定结构的算式，不是性能或精度结果，也不是适合所有数据的推荐配置。

## 2. 请求字段映射和四条路径

普通路径字段在 `recipe_snapshot.nodes[].parameters`；节点 ID 不是固定只能叫 cnn。
API 最新字段以 `/capabilities/training-parameters`、`/capabilities/components` 的实际响应为准。

| 字段 / 中文含义 | 普通新训练类型、默认和范围 | 构造/执行映射 | HPO / 父候选 / 重试 |
|---|---|---|---|
| input_variables / 输入通道 | 必填，非空唯一字符串列表 | len→in_channels；顺序对应 NCHW 的 C | HPO不搜；候选/重试冻结 |
| output_variables / 输出目标 | 必填，非空唯一字符串列表 | len→n_outputs=K；对应目标列 | 同上，不支持换头或换目标 |
| grid_height / 网格高度 | 必填整数≥2 | 数据 H、导出 reshape | HPO不搜；候选/重试冻结 |
| grid_width / 网格宽度 | 必填整数≥2 | 数据 W、导出 reshape | 同上 |
| channels / 卷积通道宽度 | 非空正整数列表，默认[16,32] | 每项生成一组 Conv-BN-ReLU | HPO每候选1..4层、每层1..128；候选/重试冻结 |
| kernel_size / 卷积核尺寸 | 正奇数整数，默认3 | 所有卷积共享 k，padding=k//2 | HPO仅1/3/5/7；候选/重试冻结 |
| epochs / 总训练轮次 | 正整数，默认20；非追加轮次 | 训练循环总数 | HPO不搜、计入累计预算；候选请求1..256默认2；retry不改 |
| batch_size / 批量大小 | 正整数，默认16 | 训练/验证/测试分批 | HPO候选1..1024；父候选1..1024默认16；retry不改 |
| lr / 学习率 | 有限正数，默认0.001 | Adam 新优化器 | HPO候选(0,1]；父候选(0,1]默认0.0001；retry不改 |
| seed / 随机种子 | 整数[0,2**32)，默认42 | 模型/批序随机性 | hpo.seed用于搜索排序；父候选默认42；retry恢复随机状态 |
| checkpoint_interval_batches / 保存间隔 | 非负整数；省略或0为epoch策略 | 正数每N次完整更新及末batch保存 | 不在父候选请求可编辑字段；retry不改策略 |
| hpo / 受控搜索 | 可选对象；最多16 trial/256组合/256预扣轮，时间1..3600秒 | 先搜索，再以选中候选导出评估 | 不是 TPE；不与 incremental 共用 |
| incremental / 原生父身份 | 服务生成并固定摘要/原因，可含assessment | 完整加载父结构和权重，继承父数据统计，新Adam | 推荐 candidates入口；不开放模块冻结或部分加载 |

普通参数范围不等于 HPO 的安全搜索范围。默认值不等于数据相关推荐值。null/省略/0不同：
例如 interval 省略/0选epoch策略，null不合法；未知字段拒绝。不要新增 activation/dropout/
head_layers/freeze_modules 等当前未支持字段，也不要通过 overrides 传递。

四条路径分别是普通 CNN、受控 HPO、原生父候选、失败 retry。候选请求顶层
`epochs/batch_size/lr/seed` 由服务转入新的配方，不直接提交完整结构替换父模型。
新建默认 `initialization_policy=runtime_policy` 可能复用兼容状态；要求真正从头时，在支持路径
显式设 fresh。重新训练复用专用 retrain 入口；不是对已提交订单就地修改。

## 3. 数据归一化、BN、权重继承和恢复分别说明

普通训练只从 train_grids/train_targets 拟合四个数据统计量（ddof=0；标准差<1e-6时scale=1），
validation选最优epoch，test只最终评估。父候选使用父数据统计，不能在新数据上重新拟合替换。
BN 位于神经网络内部，与数据统计量是两套状态。

候选省略更新策略时仍全量训练：卷积/BN仿射/头权重均可更新，继承父BN均值/方差、计数清零后继续更新统计。
B4-CNN-2新增可选 `cnn_update_policy`，支持仅头/指定块与BN统计 freeze/update_selected；
新Adam只接收选中参数，未选中参数与BN缓冲冻结。详见[指定模块微调](CNN指定模块微调接入指南.md)。
单独update_policy不改变网络结构；另已接通[cnn_transfer显式结构继承](CNN结构适配与部分权重继承指南.md)。省略更新策略不能解释成父骨干或BN冻结。

原生 snapshot 的 `state_dict` 键为 conv.* 和 head.*；input_mean/input_scale/output_mean/output_scale
是 snapshot 独立字段。进度 checkpoint 则另含当前/最佳权重、Adam、随机状态、历史和batch游标。
两类文件用途不同：完成模型微调不是恢复旧优化器，inference_snapshot不是训练恢复点。
候选完整严格继承结构与物理轴，不会随机补缺权重。HPO 可信终态账本可恢复已完成候选和已验证
内部进度；无可信累计预算的硬中断不能借 retry 获得新预算。epoch0+batch>0可能是真实恢复。

## 4. 内部张量接口不是交付接口

导出包装 `PhysicalGridRegressor`：

```text
物理量 float32 (B,C*H*W)，按 NCHW 的 C-order 展平
  → reshape(B,C,H,W) → 减 input_mean / 除 input_scale
  → regressor（上图 CNN，预测标准化目标）
  → 乘 output_scale + output_mean → 物理量 (B,K)
```

包装模型中权重加 `regressor.` 前缀；四个包装 buffer 分别是 (1,C,1,1)、(1,C,1,1)、(K)、(K)。
ONNX 优化可能融合 BN，不能要求 ONNX 节点名等于 PyTorch 状态键。只有 batch 动态，C/H/W/K固定。
NHWC 必须先按语义转轴，不能仅 reshape；调用方不能重复归一化。

基础执行器交付 ONNX；外层可显式申请受控无状态 FMU，见
[四条主线接入说明](算法演进四条主线接入说明.md)。需可选依赖和单输入/输出float32二维固定宽度
≤4096等实际条件，不是所有 CNN 都可打包，不改变基础组件的 ONNX 端口。
本轮不生成 FMU 或证明目标宿主可运行。

## 5. 产品设计与执行绑定

CNN内部层属于单模型架构。POD/GNN/Decoder等节点之间的连接属于组件组合。
FieldSurrogate、JointTemporalField 在产品上归组合模板；服务注册名、原配方和固定执行器保留。
不得把固定模板放进“基础节点”面板，也不得假定显式展开图已等价支持执行。
原型展开图必须标注目标状态，说明时间窗、工况输入、POD坐标、重构/RBF拟合、有状态step与产物映射。
等价性未证明时不可提交新适配图；仍可通过原固定方案合同调用。
