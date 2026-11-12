# HTTP 接入最小请求包

当前36份`*shape_request.json`已统一纳入HTTP与无数值库纯推导检查；按[组件/mode/固定图覆盖矩阵](../../design/模型架构设计能力对照.md#0-当前shape覆盖矩阵graph-03收尾2026-10-25)选择入口。含`component`的请求走单模型接口，含`graph`的请求走固定图接口；两者都不提交训练，也不把声明的来源ID当真实权重核验。生产单仍需单独真实预检，固定CNN来源和专用POD数据限制见API总规范；样例通过不是任意图支持。

GRAPH-03e2-POD：原PODProjection/PODIdentification完整`production_order.json`可直接投`POST /production-orders/validate`取得真实文件尺寸，不需要也不允许添加specialized_observation请求字段。[完整命令、字段和示例响应](../../design/API接入总规范.md#422-pod专用输入观察graph-03e2-pod)。此预检不投影/辨识/训练；两个原POD example脚本会实际执行最小CPU计算，不能把运行脚本说成只生成数据。Shape通过不改变原submission_ready；下方旧“POD观察仍待”仅为历史。

GRAPH-03e2-CNN：完整固定CNN→LSTM生产请求仍调用`POST /production-orders/validate`，现已读取本服务固定来源并返回source_evidence；请使用真实成功来源Run/摘要，不把静态Shape样例中的source_models作为生产请求字段。来源检查限时CPU、不训练，内层纯Shape的权重标志仍false；[完整字段/命令/时延](../../design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。POD投影/辨识观察仍待，以下旧CNN来源待办仅为历史。

GRAPH-03e1：现有物化`production-order.json`直接调用`POST /production-orders/validate`即可读取`shape_validation`，不需要新增Shape参数或重复提供数据。完整[预检命令/返回字段/未解析路径](../../design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。示例只预检，不自动提交训练；静态设计样例的声明尺寸不能作为真实文件观察。e2冻结CNN来源、投影/辨识专项观察仍未完成，下方旧“预检集成待开发”为历史。

LSTM黑匣与约束Shape：[blackbox_constraint_shape_request.json](blackbox_constraint_shape_request.json)，调用`POST /model-graphs/infer-shapes`。完整序列输出[3,2,3]、159个网络参数；五类规则的训练/诊断、实际列索引及固定权重分别解释。B未知时保留推力排序条件分支，B<2不计算空均值；普通多个节点合并一次，严格候选的mass只诊断。数据尺寸是Parquet有序列投影，不是新增数组格式。[字段、公式与分工](../../design/模型架构设计能力对照.md#lstm黑匣约束序列预测训练惩罚与诊断)。下方固定场不是任意PDE；旧“LSTM约束尚待”由本条更新，统一预检Shape集成仍待。

固定场约束Shape：[field_constraint_shape_request.json](field_constraint_shape_request.json)，调用`POST /model-graphs/infer-shapes`。`constraints[].calculation`列实际面积净偏差、图拉普拉斯、空间规约/批均值、规则求和和固定权重；双规则17条运算、可学习参数0，原模型最终输出仍[3,6]。固定常量尺寸不是已构造/已核验算子，operators_verified=false。[中文字段、范围及分工](../../design/模型架构设计能力对照.md#固定场训练约束残差规约与固定权重)。这不是任意PDE或LSTM约束已接通。

冻结CNN→LSTM Shape：[预置二维](cnn_temporal_shape_request.json)、[自定义Conv1d](cnn_temporal_1d_shape_request.json)、[自定义Conv3d](cnn_temporal_3d_shape_request.json)，调用`POST /model-graphs/infer-shapes`。必须单独提供source_models来源结构声明，不更改原图参数；样例来源ID/摘要仅演示，不代表真实合格任务。最终next_targets[3,2]，训练参数308，冻结参数分别318/66/258；旧CNN head不参与。内部[B,T,K]不能当最终输出，window_counts因未读取split/trajectory_ids保持空。完整[类型、范围、推荐值和外部分工](../../design/模型架构设计能力对照.md#冻结cnn到lstm来源声明逐帧特征与最终目标)。

同网格/Joint时序Shape：[temporal_graph_shape_request.json](temporal_graph_shape_request.json)、[temporal_graph_unknown_shape_request.json](temporal_graph_unknown_shape_request.json)、[joint_temporal_shape_request.json](joint_temporal_shape_request.json)，调用`POST /model-graphs/infer-shapes`。默认inference等于无状态forward，输入history[B,T×D]、最终next_field[B,D]，不是LSTM内部[B,T,R]；不支持step。固定样例输出[2,6]，普通138参数、Joint189参数（含残差头）；未知R/N保留null及空分区窗口。数据尺寸键分别为pod.snapshots.times/snapshots、joint.training_data.times/snapshots，数组为[N]/[N,P,V]，节点ID跟随原图。[字段、实际适配与外部分工](../../design/模型架构设计能力对照.md#同网格时序与joint完整历史到下一时刻物理场)。冻结CNN组合及预检Shape集成仍待。

FieldSurrogate固定模板Shape：[field_template_shape_request.json](field_template_shape_request.json)、[field_template_unknown_shape_request.json](field_template_unknown_shape_request.json)，同样调用`POST /model-graphs/infer-shapes`。原配方仍为单节点，内部调用在internal_calls、真实reshape在adapters；forward为系数，默认reconstruct为稠密场，reconstruct_channels保留变量轴。固定示例[2,2,18]/244参数；未知R参数null。切换step须batch=1，状态输入/输出另列。详见[五数组尺寸与模式说明](../../design/模型架构设计能力对照.md#fieldsurrogate模板内部调用与空间适配)。

固定组合Shape：[field_graph_shape_request.json](field_graph_shape_request.json)、[field_graph_unknown_shape_request.json](field_graph_unknown_shape_request.json)，调用`POST /model-graphs/infer-shapes`，不要误投单模型接口。当前覆盖显式POD→GNN→Decoder；图边传阶段制品，报告另列训练目标及推理张量尺寸。固定示例最终[2,6]、参数274；未知R保留data_dependent/null参数。不会读取数据、拟合或创建订单，FieldSurrogate模板见上段，同网格/Joint见上段，冻结CNN组合与生产预检Shape集成仍待。

固定基底采样辨识Shape：[pod_identify_shape_request.json](pod_identify_shape_request.json)、[pod_identification_rollout_shape_request.json](pod_identification_rollout_shape_request.json)。调用`POST /model-architectures/infer-shapes`，不执行辨识登记或训练。identify按training_trajectory_steps逐条建立转移再拼接；rollout仅单条离散开环轨迹，无独立step方法，不复制PODProjection的初态残差返回。精确尺寸不证明数值可辨识，训练RMSE不是独立预测误差。

固定基底投影静态样例：[pod_project_shape_request.json](pod_project_shape_request.json)、[pod_step_shape_request.json](pod_step_shape_request.json)、[pod_rollout_shape_request.json](pod_rollout_shape_request.json)。同一Shape接口只解释构建/推进/轨迹，不执行`/pod-projections`构建或仿真。投影使用已知固定秩；rollout有T控制、T+1状态、T起点输出。单次方法省略batch为一维向量，不默认加批轴。

模态补偿静态样例：[modal_shape_request.json](modal_shape_request.json)、[modal_unknown_shape_request.json](modal_unknown_shape_request.json)。同一Shape接口解释基础五层MLP；输入低阶系数，输出仅高阶系数Q=R−n_low。未知R时末层和总参数数为null，不等于0；不接受单独编辑n_high或派生架构定义，不会触发训练。

ROM静态样例：[krylov_reduce_shape_request.json](krylov_reduce_shape_request.json)、[bt_reduce_shape_request.json](bt_reduce_shape_request.json)、[rom_frequency_shape_request.json](rom_frequency_shape_request.json)。仍调用`POST /model-architectures/infer-shapes`；reduce解释复合降阶阶段，transfer_function解释降阶后模型的频率循环，不是神经网络forward，也不会实际降阶或读矩阵文件。

本目录还包含独立的`*_shape_request.json`静态结构请求，可直接用于`POST /model-architectures/infer-shapes`，不经过下述生产请求生成器，不读取数据或启动训练。DMD示例为[dmd_predict_shape_request.json](dmd_predict_shape_request.json)及[dmd_reconstruct_shape_request.json](dmd_reconstruct_shape_request.json)；RBF示例为[rbf_lift_shape_request.json](rbf_lift_shape_request.json)及[rbf_channels_shape_request.json](rbf_channels_shape_request.json)。完整字段、中文说明、其他模型样例及真实逐层对应见[架构能力对照](../../design/模型架构设计能力对照.md#6-graph-03逐层shape推导2026-10-24优先主线)。DMD不使用forward；RBF通道轴不被展平；Shape通过不批准生产提交。

先读 [API 接入总规范](../../design/API接入总规范.md)，再运行：

```powershell
python -m examples.api_integration.prepare_requests --output-dir .artifact-work/api-example-NEW
```

输出目录必须不存在；仅生成 JSON，不发 HTTP、不启动训练。默认复用仓库最小 CNN 合成数据，计算真实摘要并替换原样例中本机路径；数据形状和变量仍使用该 CNN 配方。

| 输出 | 调用 |
|---|---|
| component-definition-validation.json | POST /component-definitions/validate（仅校验，不保存业务组件） |
| graph-validation.json | POST /model-graphs/validate |
| dataset-validation.json | POST /datasets/validate |
| production-order.json | POST /production-orders（显式执行才会训练） |
| tpe-multi-order.json | POST /cnn/tpe/multi/orders（专用双目标TPE，默认关闭；先查询 /capabilities/cnn-tpe-multi） |
| retry.json | POST /jobs/{job_id}/retry/validate，满足条件后 /retry |
| cancel.json | POST /jobs/{job_id}/cancel |
| retrain.json | POST /jobs/{job_id}/retrain |
| coupling-redistribute.json | POST /coupling/redistribute |

异机调用指定 `--service-data-uri file:///srv/dsnnml-data/cnn_grids_minimal.npz`，只改服务路径、不上传文件。`--data` 可选择符合相同配方的文件；换了变量/网格布局必须同时设计新的配方，不要以这份样例套任意数据。

生产请求含固定的样例幂等键：同一内容重放复用；新的用户任务应另分配稳定的新键。`acceptance_criteria=[]` 明确不申请发布验收，合成样例不能证明业务精度。取消、恢复、重训是独立分支，不要按文件列表逐个自动提交。

双目标示例复用同一CNN数据但使用独立订单身份；最多2候选、每候选1 epoch、累计120秒/4轮预留，不是精度或时延保证。固定最小化验证标准化MSE/可训练参数数，先MSE后参数数选交付模型。仅生成/编译示例不训练；双目标恢复须使用`POST /cnn/tpe/multi/jobs/{job_id}/retry`，可复用`retry.json`体，不使用通用重试。完整配置、响应、错误和外部分工见[多目标接入合同](../../design/CNN_TPE多目标合同.md)。
