# CNN 结构适配与部分权重继承指南

2026-09-23，B4-CNN-3 / TRAIN-03。受控首版已接现有候选 API：
**成功父 CNN → 已校验的目标组件定义 → 显式完整模块映射 → 逐键预检 → 独立候选训练/恢复/评估/交付**。
不是任意 ONNX 训练，不修改父模型，不自动发布；本批验证范围为最小 Python 3.8 CPU。

## 1. 继承范围与更新范围分开

- `cnn_transfer` 决定目标架构、从父模型复制哪些模块、其它部分如何初始化。
- `cnn_update_policy` 决定初始化完成后，哪些目标参数参与学习，以及 BN 统计是否更新。
- 仅修改更新范围时不需要 `cnn_transfer`，仍走[CNN指定模块微调](CNN指定模块微调接入指南.md)。
- 传 `cnn_transfer` 时必须显式提供 `cnn_update_policy`，模块 ID 均按**目标架构**解析。

父模型须是本服务成功的独立非 HPO CNN，预置/受控自定义/已完成候选均可。
目标必须是经 `POST /component-definitions/validate` 返回的带摘要自定义 CNN 定义；
自定义父的目标必须采用新的 component_id 或 component_version，不能同一身份原地换内容。
组件库身份唯一性、权限、版本事务仍由外部后端负责；算法只校验本次与父身份的关系。

## 2. 字段、类型、范围与推荐值

读取 `GET /capabilities/training-parameters` 的 `request_schemas.fine_tune`，
`$defs.CnnTransferRequest`、`CnnModuleMapping`、`CnnUpdatePolicy` 在该独立 Schema 文档内解析。
以下字段位于候选请求根对象，不在 component_definition.architecture 中。

| 字段 | 类型 / 范围 | 中文名 | 推荐值 | 中文解释 |
|---|---|---|---|---|
| `cnn_transfer` | 可选对象 | CNN 结构继承方案 | 同结构微调省略；改结构需显式填写 | 省略/null保持原同结构严格继承，不自动猜映射 |
| `.target_definition` | 必填完整对象，受 cnn-sequential-v1 和500万总参数限制 | 目标组件定义 | 先仅调整回归头验证流程 | 原样使用定义校验接口返回值；不能传业务ID代替完整定义 |
| `.module_mapping` | 必填数组，1..9项 | 模块继承映射 | 优先继承未改变的卷积块 | 至少继承一个完整模块；来源与目标各自不得重复，不自动复制未列出的模块 |
| `.module_mapping[].source` | `blocks.N` 或 `head`，N从0起且在父架构内 | 父模块 | 如 blocks.0 | 卷积块包括Conv/可选BN/激活；head表示整个回归头 |
| `.module_mapping[].target` | `blocks.N` 或 `head`，必须在目标架构内 | 目标模块 | 如 blocks.0 | 可显式映射到不同下标，但仍必须满足局部结构兼容 |
| `.initialization` | 必填固定字符串 `pytorch_default_seeded` | 未继承部分初始化 | 固定值 | 使用目标构造器的PyTorch默认初始化和候选seed；没有隐式全零/插值/随机裁剪 |
| `cnn_update_policy` | 必填对象，字段见前一指南 | 目标训练策略 | 换头且完整继承骨干时：head_only + freeze；新增块时：all + update_selected | 所有未映射模块必须可训练；新BN统计不得freeze |
| `seed` | 候选请求已有整数0..2^32−1，默认42 | 初始化与训练种子 | 42用于复现检查 | 决定整个目标模型初始构造，再覆盖映射项；不保证跨PyTorch版本/设备一致 |

推荐值不是工程收敛或精度保证。所有新模块必须训练，避免将随机初始化模块长期冻结。
新增BN要求update_selected；继承BN仍可按更新策略冻结，或保留父均值/方差、清零计数后更新。
没有映射到任何学习状态的需求应使用fresh新训练，而不是创建空继承方案。

## 3. 精确兼容规则

| 对象 | 必须一致的内容 | 不支持的处理 |
|---|---|---|
| 物理输入输出 | input_variables/output_variables名称与顺序、C/K、grid_height/grid_width | 换变量语义、增删目标、跨网格、不同通道单位假装兼容 |
| 卷积块映射 | 输入/输出通道数、kernel_size、BN开关、激活函数；固定stride/padding规则相同 | 只因张量形状相同就复制；切片、补零、广播、插值、conv→head |
| 整个回归头映射 | 输入宽度、输出宽度、隐藏层列表、实际隐藏激活/Dropout、全局池化方式 | 头内单层选取、只加载匹配键、改变全局池化却宣称头输入语义相同 |
| 实际状态 | 每个算子类型、参数/缓冲角色、张量shape/dtype严格相符；全部父张量有限且BN方差/计数合法 | 静默忽略不匹配、只检查拟使用的父状态、strict=False加载 |

改变激活但形状不变也会拒绝该模块映射；不映射它、明确重新初始化才可继续。
旧预置的 `head.weight` 可显式对应自定义无隐藏头的 `head.0.weight`，按真实算子角色匹配，不靠字符串相等。
插入模块后可将父 blocks.1 映射到目标 blocks.2；同名路径并不代表同一个模块。
局部兼容不证明前面网络变化后的特征含义等价，报告固定 `function_equivalence_verified=false`。
父数据归一化四个统计量仍全部冻结；新数据文件摘要须不同，来源独立性由外部审核。

## 4. 后端完整调用顺序：继承骨干、更换回归头

假设成功父模型实际是 C=2、channels=[16,32]、kernel_size=3、BN+relu、全局avg、直接K维输出。
目标保留两块，将原单Linear头改成“Linear(32,16) → ReLU → Dropout(0.2) → Linear(16,K)”。

1. 从业务后端保存的**父任务冻结配方**确认真实结构；不要用当前组件目录默认值推测已训练父模型。
2. 调用 `POST /component-definitions/validate`：

```json
{
  "definition": {
    "schema_version": "1.0",
    "component_id": "custom:cnn-new-head",
    "component_version": "1",
    "display_name": "继承CNN骨干的新回归头",
    "base_component": "CNNFieldEncoder",
    "architecture": {
      "contract": "cnn-sequential-v1",
      "blocks": [
        {"out_channels": 16, "kernel_size": 3, "batch_norm": true, "activation": "relu"},
        {"out_channels": 32, "kernel_size": 3, "batch_norm": true, "activation": "relu"}
      ],
      "global_pool": "avg",
      "head": {"hidden_dims": [16], "activation": "relu", "dropout": 0.2}
    }
  }
}
```

3. 外部保存返回的完整definition（含definition_sha256）。在原候选请求中增加以下部分：

```json
{
  "cnn_transfer": {
    "target_definition": "此处必须替换成上一步返回的完整definition对象，不是字符串",
    "module_mapping": [
      {"source": "blocks.0", "target": "blocks.0"},
      {"source": "blocks.1", "target": "blocks.1"}
    ],
    "initialization": "pytorch_default_seeded"
  },
  "cnn_update_policy": {"mode": "head_only", "modules": [], "batch_norm_statistics": "freeze"},
  "seed": 42
}
```

上段是**带明确占位的请求增量，不可原样提交**；还须提供artifact、reason等原候选必填字段。
目标定义必须为对象；不要伪造digest。新头未映射，初始化后可训练；骨干权重和BN缓冲保持父值。

4. `POST /jobs/{parent_id}/candidates/validate`，传完整请求。只有 `eligible=true` 才显示“文件与配置通过”。
   读取 `cnn_transfer_plan` 和 `cnn_update_plan`，让用户确认继承/重新初始化范围；预检不创建任务、不训练、不分配真实模型权重。
5. 原样请求 `POST /jobs/{parent_id}/candidates`；服务复核后返回202及order_id/job_id，运行时再次核对父订单/快照/映射。
6. 沿原jobs/events查询，成功后读取card/report/ONNX；需要旧能力评估时同时提供原assessment旧/新test引用。
   结果仍需外部业务审核，不自动部署或替换父版本。

内部保存位置：目标定义在节点 `parameters.component_definition`；映射、初始化和合同
`cnn-module-transfer-v1` 在 `parameters.incremental.transfer`；更新策略在incremental.update_policy。
外部使用候选入口，不自己改算法数据库或检查点；无独立训练HTTP端点或业务注册表。

## 5. 逐键报告与错误

预检的 `cnn_transfer_plan` 与实际交付的 `training.incremental.transfer_plan`（模型卡/report）、
`summary.incremental.transfer_plan` 共用生成规则。预检清单不是运行成功或“已经复制”的证明。

| 报告字段 | 含义 |
|---|---|
| source_architecture / source_definition_sha256 | 实际父结构；预置父definition摘要为null，不代表没有父快照身份 |
| target_definition_sha256 / parent_checkpoint_sha256 | 固定目标定义和父快照身份 |
| module_mapping | 显式父→目标模块关系 |
| initialization / initialization_seed | 未继承部分的初始化合同与种子 |
| target_state[].target_key / source_key | 目标状态键与来源键；无来源时null |
| target_state[].shape / dtype / state_kind | 逐键形状、类型，以及parameter或buffer |
| target_state[].action | inherit：复制；initialize：使用目标构造初值；reset_batch_counter：继承BN但按更新策略将计数清零 |
| unused_source_keys | 父模型中明确未使用的全部状态键；仍须通过完整性/数值合法性校验 |
| function_equivalence_verified | 固定false，兼容性检查不是函数等价或泛化保证 |

映射不兼容、目标身份复用、新模块冻结等返回 `CNN_TRANSFER_INVALID`；提交时为422，
预检逻辑失败为HTTP200+eligible=false+issues。更新策略自身错误仍可为CANDIDATE_CONFIGURATION_INVALID，
Schema错误为422；父资格/缺失/摘要错误保留已有PARENT类错误。不要只判断HTTP200就提交。
文件预检沿用45秒、单并发、请求8MiB和报告64KiB上限；失败/超限不等于通过。

## 6. 恢复、代际与重训

- 新候选使用新Adam，父优化器不继承；完整epoch和已启用的完整batch检查点支持本机CPU恢复。
- `cnn-transfer-epoch-v1` / `cnn-transfer-batch-v1`绑定父摘要、目标定义、映射、初始化种子、更新策略、数据、设备和优化器/RNG。
- 只读本Run或直接重试来源；缺失/损坏/身份不符拒绝，不搜索其它订单，不从头降级。retry不改任何方案。
- 已成功适配的候选可作为下一代父。新候选省略cnn_transfer时继承**当前父的新架构**，不会重复原来的结构变更；映射策略不跨代自动沿用。
- 默认复制配置的retrain保留目标组件定义、移除整个incremental并fresh从头训练，不继承父权重或局部冻结策略。
- 父和已完成子制品不修改；来源文件保留与发布审批仍按既有管理职责处理。

## 7. 完成范围、外部分工与下一主线

本主线受控首版覆盖：合同/映射兼容/逐键清单/确定种子初始化/真实加载、训练、epoch/batch恢复、
公开预检/提交/存储故障重启retry、可选父子配对评估、连续代际、fresh重训、物理量ONNX交付及父不变。
本批未验证GPU、Linux/干净依赖、FMU、发布包、真实数据、容量或生产部署。
不支持改变物理轴/网格、张量切片/重排、部分隐藏层、跨算法或任意ONNX；这些不是本合同隐式支持项。

前端：两组控件（继承方案、目标更新策略），编辑目标架构后重新校验，展示全部继承/初始化/未使用项与风险。
后端：固定父任务与目标组件版本，物化新数据，转发完整请求、保留业务父子关系/审计；不自行复制PyTorch权重。
正式页面/业务数据库由外部团队开发；本仓库原型仅作离线指导。
后续CNN-4a已接通[自定义有限HPO](CNN自定义架构HPO接入指南.md)，不与权重继承共用；CNN特征组合仍独立待办。
源码主要在domain/cnn_transfer.py和service/cnn_transfer.py；实际检查见[当前基线](项目当前状态与交付基线.md)。
