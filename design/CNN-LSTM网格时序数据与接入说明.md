# CNN→LSTM 网格时序数据与接入说明

**当前工作区增量（2026-12-13，未打包）**：本地固定组合的预置或已保存 LSTM 可在 CPU 或一张可见 CUDA 卡训练。查询 `GET /capabilities/cnn-temporal` 的 `supported_devices`（能力范围）和 `GET /capabilities/devices` 的 `devices[].id`（实例可见设备），再做整单预检。新状态为 `production_cpu_cuda`；旧包仍为 `production_cpu`，不要仅凭状态文本启用选项。

- [示例与改单方法](../examples/cnn_temporal_preflight/README.md)：GPU 订单显式设 `device: "cuda:0"`、LSTM 节点 `checkpoint_interval_batches: 0`；正数明确拒绝。独立自定义 LSTM、对象存储发布范围不随之扩大。
- 模型卡 `training.feature_device=cpu`，`training.device` 记录 LSTM 训练/验证设备；端到端评估与 ONNX 校验仍用 CPU。GPU 有效不表示 CNN 也参与反向传播。
- 完整轮检查点绑定原配方、设备编号、实现摘要、数据、特征及来源。失败后仅沿同单直接来源重验，CUDA 还要恢复对应随机状态。只读语义预检在隐藏 GPU 的进程内检查已固定的随机状态布局，不实际载入 CUDA 生成器，不代表运行时恢复已获准。旧检查点不改签，不承诺跨卡、跨版本或服务硬退出恢复。

2026-12-06 D146读取边界：通用`/datasets/validate`、专用时序数据、来源及组合预检都会检查本地路径，未登记服务不能从新维护任务卷读取数据。来源/组合预检在启动受监督子进程前检查来源根和数据路径；失败返回原`valid=false`、无报告和既有错误结构，不训练或自动重试。普通独立数据、预置/自定义CNN来源正向检查保持。检查不是持续文件锁，来源内部所有制品/读取期间变化及分析入口尚待覆盖；不能据此允许清理或宣称来源完全受保护。

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

## 当前输出边界（2026-11-28）

原始推理说明、四角色发布与准备/多代仅交付恢复已完成限定CPU/HTTP验收，真实隔离MinIO元数据提交后撤权/丢回执、独立HTTP仅交付恢复也已通过。**维护者显式v4配置才启用，默认关闭，非生产批准**。首批限定预置冻结CNN/预置LSTM、CPU/fresh/ONNX；由本次新导出绑定原订单、原CNN和数据身份，原工作节点返回说明回执。自定义来源、保存的LSTM定义、runtime_policy或无版本来源保留原本地路径，不因此取得新的输出资格。复用交付不生成新回执，旧Run不回填说明。

内容合同见[CNN时序原始推理说明v1](../contracts/cnn-temporal-inference-metadata-v1.schema.json)，它与v4存储配置/清单不是同一版本体系。原生`model.pt`仍不是恢复检查点；公开接口没有新增训练状态字段。

| 说明字段 | 含义与使用要求 |
|---|---|
| `model.checksum/size_bytes` | 当前完整组合ONNX的字节身份；`model_identity`为原所选模型/训练上下文身份，不是文件SHA的别名 |
| `cnn_source` | 原冻结CNN的任务、来源身份及订单/模型/检查点/源数据/阶段摘要；摘要不表示这些源文件也会上传 |
| `source_data`、`dataset_identity` | 当前组合训练数据的版本/摘要与原验证身份，不暴露URI、私有路径或凭据 |
| `geometry.spatial_shape`、`variables` | 固定网格尺寸、通道和目标名称顺序；位置索引不是物理坐标，未声明单位为null |
| `temporal` | 观测历史长度、显式秒采样间隔、预测跨度1与训练取窗stride；不是长期自由递推保证 |
| `inference` | float32的`grid_history`→`next_targets`，batch轴0，无h/c；时间后NCHW的C序，冻结编码和输入/目标尺度变换已内嵌，客户端不重复归一化 |

只读重验根据独立原回执、权威订单和实际ONNX进行，不需要重新读取原CNN或训练数据，不执行训练或特征重算。说明自身摘要不等于服务端授权；真正发布还须原Run事务、完整祖先、停止凭据和固定预算校验。最终29项专项通过，含12类重算摘要后的语义篡改、6类ONNX损坏拒绝及batch=1/2/4数值核对；另181项未变产品的既有恢复/HTTP回归通过。首次测试断言修正及精确证据以[当前队列](当前推进计划-20261124.md)为准。

本地完整ONNX及严格训练/交付恢复已实现，S3发布由独立服务事务接入。内部`publish_cnn_temporal_delivery`仍仅把原提交产物登记到本地固定路径，本身不向MinIO写入；内部清单也不是远端对象版本清单。完整ONNX可独立推理，`cnn_temporal/model.pt`则为非续训推理快照（重建需原CNN来源），不要依据根卡`artifacts.checkpoint`字段名当作恢复点。维护者配置、后端调用/轮询/重试和前端职责见[四角色接入示例](对象存储接入方案与开发计划.md#cnnlstm维护者与外部团队如何接入)。不因已画出组合图、配置可加载或可下载模型就宣称发布成功，须检查四角色固定版本回执。

P1-A2补验（2026-11-12）：保存的LSTM定义也已补服务主进程退出窗口；二维预置/自定义CNN、一维/三维来源，thread/process，完整epoch和batch→完成点→第三代交付，16个场景/平台通过。来源CNN、已有特征和旧检查点保留，后端继续用原retry接口；不新增客户端“跳过训练”开关。详见[本批范围与原始结果](P1需求对照与验收记录.json)和[操作指南](../sample_data/WORKFLOWS.md)。以下A1限制仅指当时批次；本批不授GPU、任意Docker重启或目标机资格。

P1-A1补验（2026-11-12）：当前源码的默认服务链路已通过Windows／Linux各16项CNN时序主进程退出恢复，覆盖二维预置／自定义CNN及一维／三维CNN、内置LSTM、thread/process和完整第1轮／最终第2轮。真实停止预检、HTTP retry、剩余轮次、幂等、模型下载和制品核验通过，来源与特征保留。算法源码未改变；保存LSTM定义／partial-batch／连续多代的同类退出窗口不在本批范围。详见[回执](P1组合恢复验收记录.json)，不能据此认证任意Docker重启、GPU或目标Ubuntu。

当前恢复修复（NEXT-05D1，2026-11-12）：独立新候选 **0.1.16 / 1next05d1** 已贯通服务可信启动凭据到两个实际节点，Windows、Linux各85项限定CPU/HTTP验收通过（恢复14、受影响边界71）。原NEXT-04中真实进程来源记录为空、恢复409的缺口和失败证据保留，旧包不覆盖；旧413/488项及更早CLOSE192的结论不转授新包。其余精确需求、ND/全部运行模式和完整发布仍另验，WIN01待审、FMU暂缓。当前身份、摘要和未验证项以[当前计划](算法服务演进计划.md)和[交付基线](项目当前状态与交付基线.md)为准。

### 失败恢复：后端与前端如何调用

1. 对失败的**组合Run**调用 `POST /jobs/{job_id}/retry/validate`，请求体 `{}`；展示 `eligible` 和 `issues`。该接口只读，预检通过不锁定来源、不保证稍后提交仍符合资格。
2. 满足资格后调用 `POST /jobs/{job_id}/retry`，例如请求体 `{"idempotency_key":"cnn-temporal-retry-001"}`。HTTP 202 返回新 `job_id`，相同键的重复提交返回同一目标任务。
3. 轮询 `GET /jobs/{new_job_id}`，成功后获取 `/jobs/{new_job_id}/card` 和 `/jobs/{new_job_id}/model`。未完成训练只续接剩余更新，完成检查点恢复不再执行优化更新，保留来源、祖先和部分产物。

启动/停止凭据由算法服务内部维护，**前后端不提交token、PID、停止状态或摘要来证明旧任务合格**。缺失、损坏、祖先身份不符或停止无法证明时仍返回 HTTP 409，`error.code=RECOVERY_STOP_UNVERIFIED`；不得自动改为新训练或替换来源。排队后也会再次核对。旧无凭据任务不会因升级、重开服务或重新调用预检而补齐凭据；有意从头训练须走明确的新建/重新训练流程。已登记服务改走inline不会获得积极停止证明；直接SDK默认也不登记恢复资格。

NEXT-05D1历史批次未修改请求/响应Schema；验收包括预置/自定义CNN来源配保存LSTM组件的epoch/batch/completed六例，以及凭据篡改、队列变化、第三代真实工作进程零更新交付、幂等和旧来源拒绝。该历史批次不能单独证明专用独立Run模式或主服务退出；P1-A1新增范围见本页首节，仍不是全部退出窗口。

历史候选核对（CLOSE236，2026-11-11，当时冻结候选CLOSE192）：原9文件64项CPU用例双平台通过，覆盖1D/2D/3D来源、保存组件身份、新单fresh及epoch/batch/完成训练恢复。CNN保持冻结；仅交付恢复不重训LSTM，也不自动重新提取缺失特征。结构Shape绑定与已核实权重来源须分别展示。该历史范围不代表当前新候选全量资格。

## 当前来源/图预检的失败处理

162补齐固定157候选的完整source57/graph50，两平台各107项通过：身份/快照内容和摘要、参数/图结构、来源变化与坏报告均按现有合同拒绝，真实HTTP和仓库示例通过；每端新建4个1epoch微型CNN来源，未执行组合LSTM训练。与161重复的7项在累计矩阵中去重。不能据此声称任意DAG、完整恢复语义或所有算法版本已验。

161固定157候选复验：Windows27项通过，含两个接口×预置/自定义来源的真实45秒管道、所属后代及未知停止拒绝20项；Linux7项通过/20项Windows专属跳过。预检前后来源文件、目标数据、任务列表和宿主环境不变。Windows建立来源时新训练两个1epoch微型CNN，预检不训练来源或组合LSTM。全过程没有补造旧任务凭据；实际摘要与各阶段计时见[演进计划](算法服务演进计划.md)，不是全版本放行。

`POST /jobs/{CNN来源RunID}/cnn-temporal-source/validate`及`cnn-temporal-graph/validate`共用来源检查监督。Windows管道期限、所属后代回收及停止证明不足拒绝已在122—124批实现和验收，不再列为待开发；当前冻结候选的实际复验记录见[演进计划](算法服务演进计划.md)。CLOSE192冻结包中的Linux仍仅直接子进程限时回收。

SAFE-01工作区增量已加入独立Linux监督：宿主不设置subreaper、不全局扫描或杀进程；只收拢本次可信预检子孙，确认全部结束后才接受结果。45秒包含启动及管道投递，回收观察限时2秒；启动前耗尽且已确认无子进程时仍返回TIMEOUT，监督或停止证明不足返回FAILED。请求/响应不变，来源、图及限定语义预检共用此实现；语义检查期间主服务退出及三层后代的专项另记SAFE-01b。训练/搜索监督、监督器自身被SIGKILL、任意深度及宿主断电不在本批资格内，不开放Linux TPE。实际工作区专项见[计划](算法服务演进计划.md)，不能借用Windows或旧冻结包资格。

先按[完整请求示例](../examples/cnn_temporal_preflight/README.md)准备来源请求和固定图请求，再调用：

```bash
curl -i -X POST "${BASE_URL}/jobs/${SOURCE_JOB_ID}/cnn-temporal-source/validate" \
  -H "Content-Type: application/json" --data-binary @source-request.json
curl -i -X POST "${BASE_URL}/jobs/${SOURCE_JOB_ID}/cnn-temporal-graph/validate" \
  -H "Content-Type: application/json" --data-binary @graph-request.json
```

文件名是调用示意，内容须按来源/图各自Schema准备；不能把来源请求直接当作图请求，也不能把组合Run ID当作CNN来源ID。请求/响应字段不变，没有新增取消、停止凭据或恢复接口。

| 结果 | 外部后端与前端处理 |
|---|---|
| HTTP 200、valid=true | 展示本次只读检查通过；后续统一预检和提交仍会复核，不保存为长期执行许可 |
| HTTP 200、valid=false、SOURCE_BUSY或SOURCE_TIMEOUT | 展示本次未通过；依据error_items[].retryable和后端重试策略稍后重试，不降低检查强度 |
| HTTP 200、valid=false、SOURCE_FAILED | 进程/报告异常或无法证明收容/停止；report=null，不显示通过、不自动提交训练 |
| SOURCE_INVALID或GRAPH_INVALID | 核对来源、数据及固定图，不能改摘要或换来源来掩盖错误 |
| HTTP 404 / 422 | 来源任务不存在 / 请求封装或字段错误；修正调用后重试 |

表中SOURCE_*和GRAPH_INVALID均带完整前缀CNN_TEMPORAL_。`production_training_supported=true`表示这一类配方已有训练实现，即使valid=false也可能为true；前端不能只看该字段启用提交。失败时不得把空report解释成“无需校验”，也不自动fresh/retrain。

Windows先建立自有Job Object再发送请求，IO线程将不读stdin的阻塞写入纳入45秒监督；正常完成但遗留后代时仍回收，只有实际观察所属树活动进程为0才处理报告。不能建立/观察所属关系时返回FAILED，而不是凭PID推测停止或补造旧任务凭据。该保证只针对本次预检创建的进程树，不证明历史训练Run已停止，不授予恢复或删除资格。Linux直接子进程限制属于CLOSE192冻结包；当前工作区使用独立监督进程，资格以SAFE-01a/b实际回执为准。

45秒是数值预检监督期限，不是端到端HTTP硬SLA；启动、有限退出清理和宿主调度仍有额外开销。200KB阻塞管道测试采用小于49秒的专项断言，也不等于正式接口49秒保证。前后端分别配置请求超时和重试策略，不杀算法服务主进程、不自行清理来源文件；数据方保证检查期间物化字节及版本稳定。两个接口不签发可持久复用的恢复停止证明。

## 历史交付与验收记录

126批沿固定124候选验收限定语义、文件保留及1D/2D/3D公开生产/恢复。保存LSTM定义的2D epoch/batch/完成恢复，与Conv1d/Conv3d首batch及交付失败恢复分别核对；实际终态见[计划首节](算法服务演进计划.md)。预检不改历史Run，完成恢复不更新已完成模型；只读语义的actual_recovery仍是未执行项，不因项目有恢复测试就删除该提示。当前范围不等于任意组合/断点、完整引用或安全清理；[边界说明](CNN-LSTM制品保留与安全清理规范.md)。下方保留历史批次。

122批监督修复首切片：来源/图预检接口与45秒期限保持，Windows检查进程在所属Job Object建立后才接收请求，管道写入也由监督计时；超时返回valid=false/CNN_TEMPORAL_SOURCE_TIMEOUT，未知收容/退出返回CNN_TEMPORAL_SOURCE_FAILED，不生成恢复凭据。来源HTTP真实阻塞写入已验，原来源/图两平台各107项回归通过；后代回收、停止不足和图接口故障专项仍待，不据实现接入提前宣称全面完成。Linux直接子进程范围不扩展，旧113候选不包含此修复；[当前证据及下一步](算法服务演进计划.md)。

107批只读维护入口：成功组合可调用无请求体`POST /jobs/{job_id}/cnn-temporal-semantics/validate`，检查内部特征数组结构/有限值、描述及实际数据/CNN来源身份，不重新提取特征或训练。semantics_verified不表示完整可恢复或可删除；原文件接口仍只报告files_verified，不能扩大解释。完整[调用示例、字段和状态](CNN-LSTM制品保留与安全清理规范.md#独立只读语义检查maint-01107批实现限定范围)，[实际验收及未验项](算法服务演进计划.md)。仅当前工作区包含新接口，旧103候选未更新。

2026-11-01请求示例补验（105批）：固定103候选的请求生成器合同17项及Conv1d/Conv3d真实来源HTTP示例2项，两平台均通过；现已补齐上一批所列该示例待验。示例依次验证保存定义、来源、固定图和统一预检，再显式提交、查询成功、下载有限[2,1]输出和原键重放；请求准备器本身不训练、不读数值文件，也不认证调用方提供的来源响应真伪。同候选全部专项累计各253项，不是全量或发布放行。[实际证据](算法服务演进计划.md)。以下为历史验收记录。

2026-11-01新候选验收（103批）：101的绑定特征消失修复已进入新源码/wheel，两平台包内各99项通过，覆盖阶段64、两个HTTP消失窗口×两类来源4、正常生产2、epoch/batch/完成恢复6、文档23。不继承旧93结果；原候选不含修复，版本号相同也须按[包摘要](BASE-03b_安装交付一致性.md)区分。此次新包主要实际来源为预置/自定义2D，多维完整链及其它共享影响面接续验收，不以本轮替代完整版本或发布批准。后端继续处理202后failed，旧来源不重绑、不静默fresh；[实际证据](算法服务演进计划.md)。

2026-11-01边界补验（102批）：两平台覆盖文件在存在检查与实际打开时消失；均失败、无LSTM epoch、不重建文件。旧93实现真实产生且可恢复的epoch检查点，在101修复后的代码中会因`execution_fingerprint_mismatch`拒绝继续。实测`POST /jobs/{失败RunID}/retry`先202受理，随后`GET /jobs/{新RunID}`为`failed`，model/card均409；同一幂等键仍返回这个失败Run，不会自动派发。后端保存原键、请求和实现/包身份，前端展示“执行身份不兼容，未续训”，不要自行补摘要或改为fresh/retrain。来源与部分产物保留；本次不是旧任务迁移功能，新旧包同时记录摘要，版本号0.1.16不足以判断兼容。[实际证据与下一步](算法服务演进计划.md)。

2026-11-01工作区修复（101批）：已绑定的特征文件在首次检查后消失时，现在直接失败，不再重新提取并继续LSTM训练；两平台各74项CPU/HTTP专项通过。外部后端继续轮询`GET /jobs/{id}`，202仅表示受理；失败后保留来源/剩余文件，不改摘要、不补造特征、不自动改为retrain。前端展示实际失败而非“自动修复成功”，数据团队保证运行期间版本及物化文件稳定。API字段不变，新语义检查仍未开放。此实现尚未进入93冻结包，旧检查点不承诺跨实现恢复；[证据及后续验包](算法服务演进计划.md)。

2026-11-01当前候选补验（100批）：固定93算法及原包测试，文件预检51、保留11、引用15、清理阻断8，两端各85通过，无训练；98/99组合生产恢复与请求示例证据保留。新语义检查仍是待确认提案，当前files_verified只表示原有限检查，不证明完整恢复或安全可删。[提案](CNN-LSTM制品保留与安全清理规范.md)、[当前证据](算法服务演进计划.md)。旧74/838项不转移计数，不开放清理。

历史74候选观察：固定74候选84批两平台各85项通过，含文件预检51、保留11、引用盘点15、只读预演8，无训练；83批阶段/导出/登记129项及此前结果保留。详见[阶段与交付凭据保留边界](CNN-LSTM制品保留与安全清理规范.md)和[只读预演调用示例](CNN-LSTM只读清理预演说明.md)。当前证据及未验范围见[开发计划](算法服务演进计划.md)。下面838项为历史专项，不冒充当前候选全量通过。本批不改API或算法；文件完整、数值可恢复与安全可删仍分开。

## 已保存LSTM组件复用（GRAPH-02，2026-10-25，本期完成）

固定冻结CNN→LSTM现可在LSTM节点的`parameters.component_definition`提交完整已保存定义；仍使用`component: "LSTMBlackbox"`作为执行器名称，不能改成业务组件ID。定义包含`component_id`、`component_version`、`definition_sha256`及受控架构，不含训练权重；这里只复用结构，不继承其它LSTM模型的学习结果。外部后端负责保存不可变组件版本并提交快照，算法服务不新增业务组件库。

| 环节 | API及取值 | 外部团队处理 |
|---|---|---|
| 查询组合参数 | `GET /capabilities/cnn-temporal` → `graph_contract.nodes.LSTMBlackbox.parameters_schema` | 显示组合适用上限：1～4层、每层1～512；独立LSTM的1～8层/≤1024不直接适用 |
| 校验设计，随后外部保存 | `POST /component-definitions/validate`，请求`{"definition": 完整草稿对象}` | 检查valid并取得规范化definition；由外部后端保存不可变版本，算法接口本身不入业务组件库、不创建Run |
| 设计Shape | `POST /model-graphs/infer-shapes` | 提交完整固定图及原CNN来源结构声明；只说明尺寸，不读取来源权重、不创建Run |
| 来源与图预检 | `POST /jobs/{CNN来源RunID}/cnn-temporal-graph/validate` | 仍需实际CNN来源身份及网格时序数据；不是对新LSTM组件ID发请求 |
| 整单预检 | `POST /production-orders/validate` | 提交完整订单，检查valid、submission_ready及未验证项；已保存定义有效不代表具体组合可执行 |
| 训练 | `POST /production-orders` | 完整订单中只替换LSTM节点参数；CNN节点、连线、数据和交付字段按原规范保留 |
| 交付追溯 | `GET /jobs/{新RunID}/card` → `extra.training_parameters.component_definition` | 读取实际训练使用的定义快照，不以当前组件库最新版本替代 |

选择自定义定义时，节点参数示意为`{"component_definition": 完整已保存定义对象, "epochs": 1, "batch_size": 2, "lr": 0.001, "seed": 31}`。此为字段替换示意，不是可直接提交的完整JSON订单；完整订单及数据绑定沿用下文。**不能同时传顶层`hidden_dims`或`dropout`，即使数值相同也拒绝**；它们只在未选择自定义定义时使用。前端不能将两种模式的默认字段混合提交。定义缺摘要、摘要不匹配、非法结构或超组合上限均拒绝，不能裁剪或自动重算已提交摘要。

定义校验返回的`definition_sha256`只是规范化定义摘要，不是权重摘要、来源签名或业务保存凭据。选择已有版本时提交其完整快照，不只发component_id；修改设计时由外部后端分配新版本并重新校验，不覆盖正在训练或用于恢复的版本。即使只改版本字符串，或把Dropout从0.2改为0.3而权重尺寸不变，也不再是原恢复身份；不允许同步修补文件摘要后继续使用旧检查点。

可执行的[完整请求生成与逐接口调用示例](../examples/cnn_temporal_preflight/README.md#已保存lstm生成完整请求graph-02c)提供定义草稿、真实来源预检、5份请求文件、统一预检及显式提交边界。支持匹配的1D/2D/3D输入；不虚构成功CNN来源、不从原型复制算法实现，也不让生成器自动发起训练。

最终物理输出仍为`[B,K]`，不是LSTM内部的`[B,T,K]`。训练上下文和交付模型卡保留完整定义；解析代码绑定执行身份，不承诺旧检查点跨源码版本恢复。预置Conv2d和自定义Conv1d/2d/3d来源的生产/ONNX下载、统一预检、完整epoch/batch恢复、服务重启、完成检查点恢复、定义变更拒绝及fresh重训已有实现及历史验收，本页顶部记录当前候选重验范围。2026-10-25历史固定组合专项涉及41份测试文件、Windows/Linux各838通过，无失败/跳过，前后指纹一致；保留当时源码身份，不将该数字直接计入后续候选。完成后恢复不再更新优化器；实际下载预测与同机不中断基准一致，失败来源和冻结CNN文件保持不变，不据此承诺跨系统逐位一致。完整请求准备器的真实来源HTTP示例已在93候选99批通过；103候选对应请求生成合同17项及真实HTTP示例2项已在105批两平台独立重验，不是转移旧资格；本期GRAPH-02完成，不等同整个项目发布、任意输入动态形状或跨平台恢复。实际报告、既有ONNX警告和后续冻结见[开发计划](算法服务演进计划.md)。

恢复和重新训练仍使用原接口：`POST /jobs/{失败RunID}/retry` 提交 `{"idempotency_key":"saved-lstm-retry-001"}`，新Run绑定原订单及定义；`POST /jobs/{已完成RunID}/retrain` 提交 `{"idempotency_key":"saved-lstm-fresh-001"}`，新订单从头初始化LSTM，冻结CNN不变。不能在这两个请求中更换定义或训练结构。定义身份、版本或同尺寸Dropout语义变化都不能借重试继承旧检查点；文件门检可能先202登记，执行器再以failed拒绝不匹配上下文，不保证所有内容错误都在请求阶段422返回。前端须继续查询Run终态，不能把202当训练成功。

### 恢复与重新训练：接口和进度对应

以下均指固定CNN→已保存LSTM组合；请求中的ID是组合Run，不是CNN来源Run。失败重试的总`epochs`仍是原预算，不是在已完成轮数上追加。

| 操作/已有进度 | 请求 | 返回后应核对 |
|---|---|---|
| 失败且仅保存完整epoch | `POST /jobs/{失败RunID}/retry`，`{"idempotency_key":"retry-epoch-001"}` | 新Run属于原订单；成功卡`training.resumed_from_epoch`为恢复起点，只产生剩余epoch事件 |
| 失败且保存完整batch | 同一retry接口，保留原`checkpoint_interval_batches` | 成功卡同时读`training.resumed_from_epoch`、`training.resumed_from_batch`；同轮已提交batch不重复更新，不以epoch=0判断从头重训 |
| 训练已完成但Run失败 | 同一retry接口；不添加客户端“交付模式”字段 | 完成检查点通过重验后不再更新优化器；仍需等待Run成功、下载及制品检查，不能把检查点完成视为交付成功 |
| 复制配置重新训练 | `POST /jobs/{组合RunID}/retrain`，`{"idempotency_key":"fresh-order-001"}` | 新订单、新Run；LSTM恢复起点为0，冻结CNN来源保持；新订单自身失败再retry时回到新订单已保存进度 |

调用方保存每次响应的`job_id`和`order_id`。同键重放是查找既有执行，不承诺再次运行；retrain原键在新订单后来发生retry时可能返回该订单最新Run。状态读`GET /jobs/{id}`，事件读`GET /jobs/{id}/events`，成功后下载`/model`并读取`/card`。模型卡的`extra.training_parameters.component_definition`必须按实际快照展示，不替换为组件库最新版。相同种子的新训练可能输出相同结果，这不证明继承了旧LSTM权重。

### 来源核验与Shape字段不要混读

`POST /production-orders/validate`在实际CNN来源核验通过时，可以返回以下关键字段（响应节选，节点ID为`cnn`）：

```json
{
  "shape_validation": {
    "status": "passed",
    "source_evidence": [{"weights_verified": true}],
    "report": {
      "source_bindings": {"cnn": {"weights_verified": false}},
      "dispatch_authorized": false
    }
  }
}
```

外层`source_evidence`记录本次实际来源检查，内层`report.source_bindings`属于纯Shape结构声明，故仍为false；这不是互相矛盾，也不能由前后端改成统一的true。展示时分别标注“本次来源权重已核验”和“结构推导不授予执行许可”。整单是否可尝试提交还需检查`valid`、`submission_ready`及所有错误；运行时仍会复验，不把本次预检结果当作长期授权。仅调用`POST /model-graphs/infer-shapes`不会读取或核验权重。

### 结构展示：参数归属与时序维度

以下三个完整请求可直接用于`POST /model-graphs/infer-shapes`，仅演示结构；其中`source-cnn`和重复字母摘要是占位声明，不是已核验的来源，也不能用于生产提交。它们共同采用B=3、历史长度L=2、特征宽度F=6、LSTM=[4,3]、目标数K=2。

| 完整Shape请求 | 展平输入grid_history | 冻结CNN参数 | 可训练LSTM参数 | 组合总参数 |
|---|---|---:|---:|---:|
| [预置Conv2d](../examples/api_integration/cnn_temporal_shape_request.json) | `[3,48]` | 318 | 308 | 626 |
| [自定义Conv1d](../examples/api_integration/cnn_temporal_1d_shape_request.json) | `[3,20]` | 66 | 308 | 374 |
| [自定义Conv3d](../examples/api_integration/cnn_temporal_3d_shape_request.json) | `[3,96]` | 258 | 308 | 566 |

三个示例的CNN结构并不完全相同，不要把参数差异全部归因于空间维度。组合只保留CNN骨干及池化，不保留原CNN预测头；冻结参数不参与优化。`parameter_count`报告可训练量，`parameter_counts.trainable/frozen/total`分别用于展示可训练、冻结及总参数，不能把三项相加。

逐层页面按返回的`nodes[].call.layers`展示真实模块路径/操作/输入输出，组件连线按`edges`展示：CNN输出`[B*L,F]=[6,6]`，固定时序包装后LSTM输入`[B,L,F]=[3,2,6]`，两层分别为`[3,2,4]`、`[3,2,3]`，预测头产生`[3,2,2]`，最后时间步输出`next_targets=[3,2]`。包装和取最后时间步不是额外可编辑组件，不开放任意reshape；不能因为两端连线维数不同而在前端自动改数据轴。

```bash
curl -i -X POST "$BASE_URL/model-graphs/infer-shapes" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/api_integration/cnn_temporal_1d_shape_request.json
```

调用不训练、不读取来源权重、不创建Run；返回`dispatch_authorized=false`。实际业务来源必须走前述来源/图及整单预检，最终以Run和交付状态为准。省略batch时可返回符号B，不表示服务接受任意动态输入或任意历史长度。

## 显式重新训练（TRAIN-01w，2026-10-01）

`POST /production-orders` 可设置 `initialization_policy: "fresh"`；复制已有配置可调用
`POST /jobs/{job_id}/retrain`，请求例如 `{"idempotency_key":"cnn-lstm-retrain-001"}`。
返回新订单及Run；同一幂等键重放返回该订单的最新Run，不一定是首次Run，不重复训练。

fresh只从头初始化可训练的LSTM，不重新训练冻结CNN。配方中的CNN来源ID/摘要继续保留，
必须仍可读取并通过校验；复制配置的来源Run与冻结CNN来源是不同角色。
新订单不加载配置来源的LSTM权重、优化器或epoch；自身失败后可经`POST /jobs/{id}/retry`
恢复本订单完整epoch，或启用`checkpoint_interval_batches`后已持久提交的batch；缺失/损坏指定恢复点拒绝，不自动从零回退。
CPU/ONNX及数据/来源校验限制不变；同种子可能得到同样结果，不代表继承。

下面用符号说明身份关系，`C/O1/O2/R1/R2/R3`只是说明标签，不是可直接提交的真实ID。假设冻结CNN来源是C、初始组合R1已成功，重新训练得到的R2在保存第一批后失败：

| 操作 | 订单与Run归属 | LSTM训练起点 | 外部后端应保存/展示 |
|---|---|---|---|
| `POST /production-orders`，fresh | 新订单O1、Run R1 | 从头初始化；不继承其它LSTM权重 | CNN来源C、O1/R1及完整请求 |
| `POST /jobs/R1/retrain`，新幂等键K | 新订单O2、Run R2 | 再次从头初始化；不是R1续训 | O2不同于O1，CNN来源仍C |
| R2保存首batch后失败 | 仍是O2/R2 | 已有受校验的部分进度，尚未完成首epoch | 展示failed，保留来源和部分产物，不开放下载 |
| `POST /jobs/R2/retry` | 同订单O2、新Run R3 | 恢复R2的已提交进度；不是重新初始化 | `resume_source_job_id=R2`，结合epoch/batch展示 |
| 重发`POST /jobs/R1/retrain`及同一键K | 仍为O2，返回其最新Run（此例R3） | 不创建第三个订单、不重复训练 | 更新该订单当前Run，不要求返回首次R2 |

失败恢复与重新训练各自使用独立幂等键；网络重发则保留原键和原正文。外部平台不应因为响应中的最新job_id变化就判为“幂等失效”，也不能把O2的恢复错误地归回O1。相同种子下两次fresh最终数值相同只说明确定性，不证明继承了旧模型权重。

当前实现摘要绑定检查点，不承诺旧版本检查点跨版本恢复。最小2D预置/自定义来源验收已执行；
2026-10-01 TRAIN-01w-4另完成Conv1d/Conv3d fresh、同单失败续训、节点spawn及只读校验，12项通过。
完整版本、GPU/容量及业务精度仍独立验收，最小合成数据通过不代表生产批准。

## 制品保留（CNN-4b.15）

现有`GET /capabilities/cnn-temporal`新增`retention_policy`，说明各类制品保留原因及外部依赖；不是逐Run完整性/引用预检。
成功后继续保留恢复点和交付重验证据，不开放自动或手动删除接口。独立CNN清理行为不变。详见[保留与安全清理规范](CNN-LSTM制品保留与安全清理规范.md)。

## 实时训练进度（CNN-4b.14）

沿用`GET /jobs/{id}/events`（当前事件列表）和`GET /jobs/{id}/logs`（SSE），不新增接口。轮询events时不要反复追加整个列表；SSE重新连接不承诺断点游标去重。
节点事件带job_id、stage_id、node_id及component；固定组合只有LSTM产生训练epoch，冻结CNN不虚构训练曲线。

| 事件 | 使用字段 | 前后端含义 |
|---|---|---|
| run_start | epochs、resumed_from_epoch、resumed_from_batch、resume_granularity、checkpoint_interval_batches、resume_status、resume_source_job_id、training_complete | 当前训练段的恢复起点；区分完整轮与当前未完成轮内已保存batch，不能只看epoch是否大于0 |
| epoch | epoch、train_loss、val_loss、lr | 当前Run新完成且检查点已保存的轮次；损失为目标标准化空间MSE，不是物理单位RMSE |
| run_end | best_epoch、best_val_loss、completed_epoch、training_complete | 训练段结束，不等于评估/导出/订单成功或发布批准 |
| stream_end | status | SSE收尾，最终状态仍以GET /jobs/{id}为准 |

展示训练轮次进度可用`已完成epoch / epochs`，不可当作整个任务的完成百分比。
`resumed_from_batch`是本次恢复起点，不是持续递增的实时批次计数；接口没有承诺逐batch进度事件。启用batch检查点后，`resumed_from_epoch=0`、`resumed_from_batch=1`表示第一轮已有一个完整优化批次持久化，不是fresh重训。即使已保存本轮最后一个训练batch，验证与完整轮提交仍可能未完成，不能在页面擅自把epoch加1。
例如6个训练窗口、batch_size=4，一轮有两个训练批次（4和2个窗口）；`checkpoint_interval_batches=99`仍会保存轮尾批次。恢复需保持原间隔和预算；部分batch恢复不追加总轮数。当前Run只追加实际新产生的epoch事件，旧Run证据保留，前端不要将来源与当前事件列表重复拼接成额外训练轮。
完整训练检查点的交付重试会报告`resumed_from_epoch=epochs`和`training_complete=true`，不会重放历史epoch或再次更新权重。
部分续训只追加新轮次；先前曲线可从来源Run事件或成功模型卡training.history读取。写事件失败可能留下日志缺口，应按恢复起点/模型卡核对，不伪造补发。
顺序为保存检查点后写epoch并flush；事件不是事务提交凭据，也不保证主机断电时持久化。当前没有自动清理检查点。

## 多维公开验收（CNN-4b.13）

同一组订单/状态/重试/下载API覆盖预置2D、自定义2D及自定义1D/3D来源；不是新增端点。
源CNN与时序数据必须维度一致，不能将1D源权重用于3D数据。公开来源预检会拒绝此类不匹配且不创建任务。
外部前后端共用同一套提交、查询、取消、retry/retrain及下载逻辑，按来源合同生成相应空间字段；不需要为Conv1d/2d/3d维护三套状态机。切换卷积维度属于选择另一个匹配来源和数据，不是修改旧Run的`spatial_dimension`后继续恢复。来源身份、空间轴、有序变量和已保存进度必须一起校验，不能仅凭展平后的输入宽度相同认定可继承。
ONNX输入grid_history为float32二维数组，宽度=sequence_length×通道数×空间点数；按时间优先、每帧通道优先的C顺序展开。
1D/2D/3D模型卡flatten_order分别为time_then_NCL_C_order、time_then_NCHW_C_order、time_then_NCDHW_C_order。
输出next_targets为物理量目标向量，batch可变，窗口长度和网格形状固定；不要在外部重复归一化。

最小多维样例的具体尺寸如下（`sequence_length=2`、通道数`C=2`、目标数`K=1`）。这些是样例固定尺寸，不是允许前端随意reshape的规则；换网格必须重新核对来源与数据合同。

| 来源 | 一个观测窗口（时间、通道、空间） | ONNX `grid_history` | `next_targets` |
|---|---|---|---|
| 自定义Conv1d，`grid_length=7` | `[2,2,7]` | float32 `[B,28]` | `[B,1]` |
| 自定义Conv3d，`grid_depth=2, grid_height=3, grid_width=4` | `[2,2,2,3,4]` | float32 `[B,96]` | `[B,1]` |

样例CNN末块通道数为6，经全局池化形成每帧6维特征，组合内部LSTM看到`[B,2,6]`；外部推理仍提交上表的物理网格历史，不提交潜在特征。已保存LSTM示例为`hidden_dims=[4,3]`、`dropout=0.2`，二者属于`component_definition.architecture`，不再重复放入节点顶层参数。样例生成器见`scripts/generate_cnn_nd_samples.py`，只生成文件，不自动训练；微型验证/测试数据不证明真实业务精度。

本批最小合成CPU验收不证明业务精度或来源数据独立性；实时epoch事件及成功制品保留策略已在后续4b.14/4b.15接通，见本文顶部，不再作为未开发项。

## 数据入口统一（CNN-4b.12）

`GET /capabilities/dataset-contracts`包含`cnn-grid-sequence-v1`；当前目录以服务响应及`contracts/dataset-contracts.json`为准，不在本指南固定总数。`POST /datasets/validate`接受该contract_id。
通用请求为`{contract_id, artifact, parameters}`，parameters必须是完整`graph.metadata.cnn_temporal_data`，不能省略成仅质量校验。
artifact需保留version、sha256及metadata.contract_id/input_variables/target_variables，物化后仍使用本地uri。
通用响应`observed`与专用数据预检`report`一致，实际摘要在`artifact_checksum`，模型来源未检查等限制位于findings告警。
专用数据预检保留，不再要求外部为该合同绕过通用目录；来源和图预检仍需按下节执行。
外部版本记录见[DatasetVersion示例](../contracts/examples/dataset-version.cnn-grid-sequence-v1.json)：variables.inputs/outputs物化时分别映射到input_variables/target_variables。

### 当前数据交付与预检清单

本节是固定组合的本地接入要求；后面的历史开发态记录不能用来关闭当前接口。后端传版本固定、SHA-256固定的本地NPZ引用，算法侧负责有界读取与校验，不接收数据库连接、不下载远程URI、不替外部重切分数据。

| spatial_dimension | grids形状 | 必填空间参数 |
|---|---|---|
| 1 | `[T,C,L]` | `grid_length` |
| 2 | `[T,C,H,W]` | `grid_height`、`grid_width`；省略维度时采用2 |
| 3 | `[T,C,D,H,W]` | `grid_depth`、`grid_height`、`grid_width` |

这里的空间L是`grid_length`，不是历史帧数`sequence_length`；时间T始终独立于卷积空间轴。三种数据还必须包含`targets[T,K]`、`times[T]`、`trajectory_ids[T]`和`split[T]`，NPZ恰好五个C-order数组。grids/targets/times用float32或float64，trajectory_ids用非负int64，split用uint8（0训练、1验证、2测试）；不接受object、重复或额外成员。所有浮点值有限，网格/目标可表示为float32。

当前公开能力上限：`max_file_bytes=67108864`、`max_uncompressed_bytes=67108864`、`max_frames=100000`。文件与解压成员总量各自受限，并在数组分配前校验成员头；这是输入限制，不是进程内存承诺或容量测试结果。运行时以`GET /capabilities/cnn-temporal`为准。

三维请求的参数节选如下，不是完整请求，不能直接提交；将此对象与真实`artifact`合并。完整封装参照[已有请求样例](../examples/cnn_temporal_preflight/validation_request.json)，三维数据生成与样例见[多维接入指南](CNN多维卷积接入指南.md)。不要只改样例维度而继续使用二维NPZ或原摘要。

```json
{
  "parameters": {
    "spatial_dimension": 3,
    "grid_depth": 2,
    "grid_height": 3,
    "grid_width": 4,
    "input_variables": ["temperature", "pressure"],
    "target_variables": ["next_temperature"],
    "sequence_length": 2,
    "stride": 1,
    "sample_period_seconds": 0.5
  }
}
```

通用入口`POST /datasets/validate`传`{contract_id, artifact, parameters}`，contract_id为`cnn-grid-sequence-v1`；专用入口`POST /component-features/cnn/temporal-data/validate`只传`{artifact, parameters}`。两者共享规则，通用`observed`与专用`report`对应。artifact的version、checksum及metadata中的合同ID和输入/目标顺序不可省略，不能只有文件路径。

数据方按轨迹连续排列：同一轨迹ID不能在后面重新出现，时间严格递增、固定采样间隔；split只能向0→1→2方向推进。每个轨迹×切分段至少`sequence_length+1`帧，整个文件的三类切分各有完整窗口。窗口与目标不跨轨迹、不跨切分，验证/测试不借用训练段尾部；算法不补帧或移动标签。18帧样例按8/5/5切分、历史2帧、步长1时，窗口数为6/3/3。`targets[t]`仍是时刻t的标签，不提前移到t+1。目标归一化仅使用实际训练窗口标签，排除热身帧和验证/测试段。

以该18帧样例为例，以下行号从0开始（不是时间戳）：

| 切分 | 原始行 | 可用目标行 | 第一个窗口→目标 | 窗口数 | 用于拟合目标归一化 |
|---|---|---|---|---|---|
| 训练 | 0～7 | 2～7 | 历史0、1→目标2 | 6 | 仅目标2～7 |
| 验证 | 8～12 | 10～12 | 历史8、9→目标10 | 3 | 否 |
| 测试 | 13～17 | 15～17 | 历史13、14→目标15 | 3 | 否 |

即使0、1行属于训练切分，也只是本例热身历史，不进入目标归一化统计。验证/测试使用训练目标统计；冻结CNN仍使用其原来源归一化，不用新时序文件重新拟合CNN统计。

前后端必须区分数据有效、来源有效、执行准入：数据/来源报告中的`encoder_data_independence_verified=false`表示尚未证明CNN训练数据与新验证/测试数据独立；即使新文件摘要不同也不能宣称无数据泄漏。固定图预检的`runtime_resource_admission_verified=false`表示未授予运行资源资格，不应由外部改为true。`valid=true`不等于创建Run或允许发布。

| 接口或字段 | 页面/后端应如何解释 |
|---|---|
| 能力`status=production_cpu_cuda`、`production_training_supported=true` | 固定组合可用CPU或单卡CUDA训练LSTM，不是本次请求已获准执行 |
| 专用数据预检`valid=true`、`report.production_ready=false` | 数据规则通过，尚未完成来源/图/执行准入；二者不矛盾 |
| 通用数据预检`observed`及`CNN_TEMPORAL_SOURCE_NOT_VALIDATED`告警 | 对应专用数据报告，仍需来源预检；不能隐藏告警并显示整单可训练 |
| 专用数据预检HTTP 200、`valid=false`、`report=null` | 读取`error_items`；例如`CNN_TEMPORAL_DATA_INVALID`，不是网络成功就算数据合格 |
| 专用数据请求混入`epochs`等额外字段，HTTP 422 | 请求Schema不符；训练设置不属于此只读入口 |

例如先把已有完整样例的URI改成算法服务实际可读位置（文件内容变化时同时更新固定版本/摘要），保存为`temporal-data-request.json`。通用请求另存为`temporal-dataset-request.json`，保留相同artifact和parameters，顶层增加`"contract_id": "cnn-grid-sequence-v1"`。两者不得交叉混用：

```sh
curl -X POST http://127.0.0.1:8000/component-features/cnn/temporal-data/validate -H "Content-Type: application/json" --data-binary @temporal-data-request.json
curl -X POST http://127.0.0.1:8000/datasets/validate -H "Content-Type: application/json" --data-binary @temporal-dataset-request.json
```

上述是调用示例，不会创建Run。数据方交付原始五数组NPZ及语义/切分声明；后端负责固定版本、物化路径及逐阶段处理报告；前端展示检查范围、失败原因和未验证项，不自行把false改成true。内部特征制品由算法生成与绑定，不是外部数据方需要提供的第六个数组。固定摘要的特征文件缺失/变化必须拒绝，不能由前后端复制、重算或补摘要绕过；已有特征复用也仍要求原数据与CNN来源身份有效。

168—169固定157候选复验：数据/数据HTTP/冻结计算/阶段制品两平台各150项通过，范围与回执见[演进计划](算法服务演进计划.md)。168每平台6条ONNX导出警告保留，实际只比较batch=1/2/3；权重往返与阶段复用不等于优化器/RNG/训练进度完整恢复。此说明不替代具体用户Run的当次检查。

来源预检仅接受服务自有成功、独立且非HPO的CNN Run，绑定来源ID、权重/归一化和变量/网格语义；不能提供任意checkpoint路径。配方预检只接受冻结CNN→可训练LSTM的受限两节点图，额外节点、错误端口、未知参数、joint模式或规模超限均拒绝，不自动删字段“修复”。预检不创建新的生产Run，不训练LSTM、不改源文件；执行时仍重验。

繁忙或超时应显示本次未通过，可按`error_items[].retryable`稍后重试；不能换来源或降低校验强度。`CNN_TEMPORAL_SOURCE_BUSY`、`CNN_TEMPORAL_SOURCE_TIMEOUT`是可重试状态；来源/配方无效需修正输入，子进程或报告异常不能当作通过。算法只结束自己创建的预检子进程，外部无需杀服务进程。

## 当前接入：公开生产订单（CNN-4b.11）

固定冻结CNN→LSTM已接公开API，不开放任意features连线。来源必须是本服务成功的独立、非HPO CNN Run。
CNN使用已训练权重和原输入归一化，冻结主干且不经过原回归头；只有LSTM训练，固定历史预测下一步目标向量。

### 外部后端调用顺序

1. `GET /capabilities/cnn-temporal`读取数据/图/参数合同。准备`cnn-grid-sequence-v1`固定摘要NPZ。
2. `POST /jobs/{source_job_id}/cnn-temporal-source/validate`提交artifact和时序parameters，取得`report.source.source_identity`。
3. 按既有[两节点模板](../examples/cnn_temporal_preflight/graph_validation_request.json)填写来源ID/身份、LSTM训练参数、时序metadata和唯一features边；提交`POST /jobs/{source_job_id}/cnn-temporal-graph/validate`。
4. 使用有效响应的`report.recipe_snapshot`完整对象，按下表封装完整生产订单，先调用`POST /production-orders/validate`。同时检查`valid`与`submission_ready`并展示未验证项；不要把图的production_ready替代整单预检。
5. 决定启动本次训练后，才把同一完整订单提交`POST /production-orders`；保存返回的order_id、job_id及原幂等键。预检与提交之间来源/数据可能变化，提交和执行仍会复核，预检结果不是长期许可。
6. 轮询`GET /jobs/{job_id}`；仅`succeeded`后取`GET /jobs/{job_id}/card`和`GET /jobs/{job_id}/model`。
7. 仅failed可请求`POST /jobs/{job_id}/retry`，带独立idempotency_key；请求不改配方/数据/设备。缺失或损坏检查点返回409，不创建重试Run；有效文件仍须工作进程重验模型、配方和数据。

| 生产单字段 | 取值/说明 |
|---|---|
| name | 当前组合任务的名称 |
| recipe_snapshot | 第3步返回的完整规范化配方对象，不是graph_id或字符串 |
| data_bindings | 唯一键`<CNN节点node_id>.training_data`，值为预检使用的完整artifact对象；不绑定LSTM.features |
| device | `"cpu"` |
| requested_delivery_format | `"onnx"` |
| initialization_policy | `"runtime_policy"`（默认）或`"fresh"`；fresh仅重置LSTM，不支持本组合微调 |
| delivery_options | 必须显式`{"onnx_simplify": false, "fmu_readiness_check": false}`；通用默认值为true，本路径不能省略 |
| idempotency_key | 同一请求重发沿用；新方案用新键 |
| acceptance_criteria | 可使用既有验收合同；算法服务不会把验收与训练成功或自动发布合并 |

完整订单生成及PowerShell调用见[样例的显式提交、查询和下载](../examples/cnn_temporal_preflight/README.md#显式提交查询和下载)。下面的curl也使用该完整`production-order.json`，**不能**替换成只有artifact/parameters的预检文件。`BASE_URL`由外部后端配置为实际算法服务地址；`JOB_ID`必须取响应中的组合Run ID，不是CNN来源ID或订单ID。

```bash
# 只读整单预检：检查JSON中的valid、submission_ready及未验证项。
curl -i -X POST "${BASE_URL}/production-orders/validate" \
  -H "Content-Type: application/json" --data-binary @production-order.json
# 以下是单独的显式训练动作；仅在确认执行该订单后调用。
curl -i -X POST "${BASE_URL}/production-orders" \
  -H "Content-Type: application/json" --data-binary @production-order.json
# 202后查询同一个返回的job_id，不换键反复提交。
curl -i "${BASE_URL}/jobs/${JOB_ID}"
curl -i "${BASE_URL}/jobs/${JOB_ID}/events"
# 可选SSE用于进度展示；断线后仍通过状态查询确认终态。
curl -N "${BASE_URL}/jobs/${JOB_ID}/logs"
```

以上示例不包含自动循环提交或自动retry。网络响应丢失时重发完整原订单与同一幂等键，不生成新键制造重复训练。只有失败恢复才向失败组合Run提交下节的retry请求；已取消或已成功Run不能被界面转换成失败恢复。SSE结束、epoch事件或磁盘文件出现都不能替代Run终态检查。

### 前端展示与状态边界

- `production_training_supported=true`是服务能力，包括只读预检响应中的同名字段；不代表当前请求有效。必须分别检查`valid`、Run.status与acceptance。
- `/model-graphs/validate`的production_ready仅表示结构可以进入执行路径，未核验具体来源权重、数据独立性、容量或业务精度。
- running/failed/canceled的card/model接口均为409，即使磁盘上已有登记副本也不能下载。取消任务不可直接retry。
- retry/validate仍是只读**订单受理预检**，checkpoint_eligibility=not_evaluated；正式retry增加有界文件检查，运行时再验证张量，不能把预检eligible当作已经可以续训。
- 可恢复进度包括完整epoch，以及启用`checkpoint_interval_batches`后已持久提交的batch；不能只按epoch大于零判断可恢复。缺失或损坏的指定恢复点必须拒绝，不能静默从头训练或替换为其它Run；需重新训练时显式创建fresh新单，并保留失败记录。
- 本版可查看Run状态、阶段结果和最终模型卡training.history；4b.14已接通实时epoch事件，前端按本文顶部规则绘制曲线，事件不等于持久化事务或任务完成。
- 本数据合同已并入通用目录及`POST /datasets/validate`，也保留专用时序预检端点；两者共用数据读取和规则。
- 成功检查点与登记副本当前保留；模型卡中的production_ready/release_approved仍不作为自动发布批准。
- 支持固定窗口单步目标预测，不支持递归多步、跨请求隐藏状态、任意DAG、CNN→GNN、HPO来源、多卡并行或FMU。
- 4b.11公开HTTP验收使用最小二维内置/自定义CNN来源；4b.13已补公开1D/3D专项，见本文多维公开验收，不代表真实容量或目标环境验收。

### 失败恢复与下载门禁

以下是固定CNN→LSTM路径的公开行为；以`GET /jobs/{job_id}`的实际状态及接口错误为准，不根据磁盘文件、训练轮数或最后一条事件推测成功。模型卡/模型下载分别使用`GET /jobs/{job_id}/card`和`GET /jobs/{job_id}/model`。

| Run状态或失败窗口 | 后端调用与算法行为 | 前端展示/动作 |
|---|---|---|
| `pending`、`running`、`canceling` | card/model返回409，即使部分产物已写入；继续查询状态 | 显示进度，不开放下载，不自动创建retry |
| `failed`，已有有效但未完成的训练恢复点 | `POST /jobs/{job_id}/retry`校验通过后创建新Run，沿原订单/定义/数据续接；冻结CNN保持不变 | 显示失败Run与新Run关联，从实际恢复进度继续，不重置为新训练 |
| `failed`，训练已完成但根卡、验收卡写入或Run成功提交失败 | 有效完整检查点可用于新Run继续交付，不会重新更新LSTM权重；仍重新校验来源和产物 | 显示“继续交付”，不能仅凭training_complete提前开放下载 |
| `failed`，首个恢复点之前失败，或指定恢复点缺失/损坏 | retry返回409，不自动从零训练；语义错误也可能在202受理后的工作进程中拒绝 | 显示具体错误，保留失败记录；需要新训练时显式创建fresh订单 |
| `canceled` | card/model及直接retry返回409；已保存检查点和部分产物保留 | 展示已取消，不自动改成失败重试，也不因文件存在而提供下载 |
| `succeeded` | 成功状态允许读取已交付card/model；仍可能遇到文件缺失等独立错误，不能忽略HTTP返回码 | 分别展示运行成功、业务验收和发布资格；成功Run不能使用失败retry |

**库级首次运行不等于公开失败续训**：内部训练函数在未指定恢复来源、且本工作目录没有检查点时，可以从epoch 0初始化；这不授权外部对缺失检查点的失败Run调用retry后静默重训。公开retry显式绑定来源，缺失或损坏时按上表拒绝。默认完整epoch模式可能重放未持久化的半轮；启用batch检查点后以完整持久batch为边界，都不是任意算子级续接。

重试请求示例（完整请求体，POST到失败Run的retry地址）：

```json
{
  "idempotency_key": "cnn-temporal-delivery-retry-001"
}
```

同一重试请求重发沿用同一幂等键，不追加新的重复任务。这里不能传新架构、训练参数、来源ID或任意checkpoint路径；若202受理，继续查询返回的新job_id至终态。禁止外部重写来源状态、摘要或手动复制文件来绕过恢复检查。

**事件不是恢复凭据**：检查点先保存，epoch事件后写入；事件写入失败时恢复可以从已完成轮继续，但旧事件列表可能缺少该轮。前端应保留缺口并结合run_start中的`resumed_from_epoch`、`resumed_from_batch`和最终模型卡历史展示，不伪造补发、不要求算法重复已持久化的更新。`run_end`也不是Run成功或模型可下载的证明。

### 恢复、交付与登记分别证明什么

以下文件名用于解释算法内部状态，不是外部上传入口或允许前后端自行修复的文件协议：

| 内部证据 | 能证明的范围 | 不能替代的检查 |
|---|---|---|
| `cnn_temporal_training`下的检查点及清单 | 固定身份、已提交进度；恢复前验证当前/最佳权重、冻结CNN、Adam步数/矩、打乱顺序及CPU/所选CUDA随机状态 | 文件存在不代表语义合格；仍需来源/数据与恢复资格校验 |
| `cnn_temporal_delivery.json`及其固定代目录 | 此代ONNX、推理权重、评估报告和卡片已完成内部交付提交；复用前仍逐文件及模型身份重验 | 不等于Run成功、登记完成或批准发布 |
| `cnn_temporal_publication.json`及登记副本 | 固定目标文件集合已登记；未提交的相同副本可重试复用，已提交集合损坏则拒绝，不静默修复 | 不等于根卡/验收/Run成功事务已完成 |
| 根`card.json`及公开Run终态 | 对外读取仍由服务状态门禁控制，按上表调用card/model接口 | 不能把卡片存在、内部receipt或`succeeded`等同于业务发布批准 |

交付中的`cnn_temporal/model.pt`是最佳模型的**推理快照**，`resume_supported=false`，不是`cnn_temporal_training`中的训练恢复点；外部不能拿它代替优化器/随机状态。ONNX可独立推理，原生权重重建仍依赖原CNN结构和来源，不开放任意原生模型上传恢复。

例如总预算3轮、6个训练窗口、batch_size=2时，每轮3次更新。默认完整epoch检查点在第1轮后中断，恢复只执行余下2轮的6次更新；第3轮已持久完成后，继续交付执行0次更新。半轮中断只保证回到上一个已提交边界，不能把内存中已做但未保存的更新计入可恢复进度。修改总轮数、学习率、结构、数据或来源不是同一次失败续训，应使用另外的显式训练流程。

内部阶段的取消/磁盘异常注入验收与公开HTTP恢复验收分开记录；前者通过不能替代服务终态、下载门禁、幂等和跨Run来源绑定验证，也不证明断电或任意硬退出安全。

训练和业务验收独立：Run可以为`succeeded`，同时`acceptance.status=failed`、`acceptance.publishable=false`、`release_approved=false`。这不是训练故障，不能为了“转绿”自动重试；成功产物的查看/下载也不等于上线批准。外部平台维护自己的审批与资产权限，算法仓库不实现该业务系统。

以下4b.10及更早是历史记录，其“尚未开放”不代表当前能力。

### 历史增量：内部Run适配（CNN-4b.10）

算法内部`run_cnn_temporal_job(JobContext)`读取订单/图/数据绑定，经两节点执行和登记后，生成独立根`card.json`，
复用通用Run交付收尾写入`model_contract`和ONNX交付状态。不会自行写Run成功、验收结论或清理检查点。
冻结CNN不具备本图内训练恢复；LSTM可恢复自身或显式直接来源的完整epoch。来源目录须为同一jobs目录的直接子目录。
指定来源却无有效检查点时必须拒绝，不能静默新训练；根卡写入失败仍可利用完整检查点零更新重试。
当前允许CPU或单卡CUDA训练LSTM、仅ONNX交付，initialization_policy支持runtime_policy/fresh，delivery_options中的可选处理不得开启；不支持本组合微调/FMU。
**以上是内部适配，不是新增HTTP端点**。公开编译和默认runner仍不接受该两节点生产单，外部团队继续使用已有预检。
后续须完成订单准入、JobManager验收终态、事件呈现和下载/恢复/取消HTTP检查，才开放生产能力。

### 历史增量：内部产物登记（CNN-4b.9）

真实两节点执行后，LSTM节点返回的model指向`onnx/blackbox_step.onnx`，checkpoint/report分别位于
`cnn_temporal/model.pt`与`cnn_temporal/report.json`；`base_card`指向`cnn_temporal/base_card.json`。
基础模型卡满足现有标准卡必填字段，参数量/框架/归一化来自实际选中模型，保留source/dataset/model身份和生产限制。
`cnn_temporal_publication.json`是登记完成凭据，最后提交；无凭据的部分副本不是成功交付。
同内容重试不训练、不覆盖；文件冲突、原交付损坏或已登记文件缺失必须报错，不能自动修复后声称成功。
原生成目录、完整训练检查点保留；复制是独立文件，不与原模型共享可写硬链接。
不可变基础卡供后续runner生成根`card.json`并补model_contract/acceptance；本批不创建根卡或修改Run终态。
外部团队仍使用既有公开预检，**不能提交CNN→LSTM生产训练订单**；内部登记不等于HTTP下载已接通。

CNN-ND补充：内部冻结来源、两节点执行、训练恢复及交付支持1D/2D/3D逐帧网格，见[多维接入第5节](CNN多维卷积接入指南.md#5-cnnlstm组合)。
新时序参数spatial_dimension=1/3，对应grid_length或grid_depth/grid_height/grid_width；省略保持二维。
公开两节点生产仍关闭，下面二维样例继续有效。

2026-09-23，CNN-4b.2。用户已确认先推进冻结 CNN→LSTM 分阶段时序预测。
当前完成**开发态数据预检和库级计算路径**，不是生产任务闭环；CNN→GNN另列后续。
CNN-4b.3增量已完成成功非HPO CNN来源与数据联检，见第6节；不等于阶段训练/恢复已接通。
CNN-4b.4已完成内部冻结特征阶段制品及严格复用，见第7节；尚未接入生产两节点执行器。
CNN-4b.5已接内部真实LSTM训练与完整epoch恢复，见第8节；仍未开放生产提交/正式评估交付。
CNN-4b.6已接内部固定test评估及完整ONNX交付提交，见第9节；公开两节点图/Run调度仍待接通。
CNN-4b.7已增加公开完整两节点配方预检及中文字段合同，见第10节；不是生产提交入口。
已有普通CNN、HPO、候选及其它固定组合不变，不开放任意DAG或端到端联合训练。

## 1. 一个窗口究竟预测什么

`历史物理网格 [t-L, …, t-1] → 冻结CNN逐帧池化 → LSTM → 时刻t的物理目标向量`

CNN沿用来源模型输入归一化，不经过原回归头；特征F没有直接物理单位。
LSTM复用项目已有 `LSTMBlackbox`，取最后一步输出，反归一化得到K个目标。
这是固定历史、单采样步预测，不是逐像素场重建、跨请求隐藏状态服务或递归多步预测。
CNN的旧回归目标、池化特征和LSTM新目标必须区分，三者不要求同维。

例如L=2：使用第0、1帧预测第2行目标；**不使用第2帧网格预测第2行目标**。
NPZ中 `targets[t]` 保存时刻t的值，不应提前移动标签。样例名 `next_temperature`
是“相对历史末帧的下一时刻温度”，并非要求把第t+1行标签写进第t行。

## 2. 数据合同 cnn-grid-sequence-v1

格式为单个NPZ，恰好包含以下五个C-order数组；不接受object/pickle、额外成员、重复成员或Fortran布局。
压缩支持stored/deflate；只接受NPY 1.0/2.0。文件和解压后成员总量分别≤64 MiB，T≤100000。
这不是进程总内存上限，也不代表容量/压力验收通过。

| 数组 | 类型 | 形状 | 中文解释 |
|---|---|---|---|
| grids | float32或float64 | [T,C,H,W] | 每个时刻的物理网格；C对应有序input_variables |
| targets | float32或float64 | [T,K] | 当前行时刻的物理目标；K对应有序target_variables |
| times | float32或float64 | [T] | 秒；轨迹内严格递增、等间隔，不可跨缺口拼窗 |
| trajectory_ids | int64 | [T] | 非负轨迹ID，每个ID只能占一个连续块；不同轨迹允许时间重置 |
| split | uint8 | [T] | 0训练、1验证、2测试；每条轨迹内不可逆序 |

所有浮点值须有限；grids/targets还须在float32表示范围内，读取后转成float32。
等间隔检查相对容差1e-6、绝对容差0；推荐times使用float64及从0开始的相对秒，避免大绝对时间丢精度。
三种切分在整个文件中均须有完整窗口；每个轨迹×切分连续段至少L+1帧。
一条轨迹可以只属于一个切分，不要求每条轨迹都包含三种切分。

窗口历史与目标全部属于同一轨迹、同一切分，验证/测试不借用训练段尾部历史。
长度n的段，窗口目标下标为 `段首+L, 段首+L+stride, … < 段尾`。
算法不随机重切分、不补帧、不自动移动边界。数据方负责物理变量单位、通道和网格语义一致。
这些检查不证明来源CNN没有使用过当前验证/测试数据；来源数据独立性仍待专门核验。

## 3. 请求参数与推荐值

开发能力：`GET /capabilities/cnn-temporal`，含中文数组说明、`parameters_schema`及读取上限。
预检：`POST /component-features/cnn/temporal-data/validate`。

| 参数 | 类型/范围 | 中文名 | 推荐值/来源 | 中文解释 |
|---|---|---|---|---|
| input_variables | 非空唯一string[]，不含首尾空白 | 输入变量顺序 | 来源CNN与数据C轴原样一致 | 不能仅按通道数匹配 |
| target_variables | 同上 | 预测目标顺序 | 业务目标与数据K轴一致 | 不是来源CNN回归头名称 |
| grid_height/grid_width | integer≥2，不接受bool | 网格高/宽 | 数据H/W与来源CNN一致 | 预检仅核对数据，尚未加载来源模型 |
| sequence_length | integer 1..1024 | 历史帧数 | 最小联调2；实际按物理记忆长度选择 | 必填，预测目标之前连续L帧 |
| stride | integer 1..1024 | 窗口步长 | 1（省略默认1） | 每个连续段内独立取窗 |
| sample_period_seconds | 有限number>0 | 采样周期（秒） | 数据真实周期；样例0.5 | 必填，预测跨度固定为一个周期 |

请求顶层仅 `artifact`、`parameters`。完整样例见
[validation_request.json](../examples/cnn_temporal_preflight/validation_request.json)。
artifact使用现有ArtifactRef：kind=dataset、format=npz，非空version及SHA-256 checksum；
metadata必须包含contract_id和有序input_variables/target_variables，与parameters一致。
外部后端先将数据物化到算法服务可读路径，传本地URI；接口不下载远程对象、不接收数据库连接。
请求示例的file URI依赖当前机器，换环境必须更新；修改文件内容还须重算checksum。

成功HTTP200、valid=true，report含窗口数、实际形状、文件摘要与绑定数据/参数的dataset_identity。
仍返回 `production_training_supported=false`、`report.production_ready=false`；
能力声明 `status=development_preflight`、`source_weights_verified=false`。
数据错误HTTP200、valid=false、error_items.code=`CNN_TEMPORAL_DATA_INVALID`；封装错误422。
不能仅看HTTP200，也不能把valid=true当成订单准入、已训练或可发布。
接口读取有界数据但不创建job、不实例化网络、不训练、不写回数据。

该开发合同**暂不加入现有十类生产数据合同**，不要向 `/datasets/validate` 或生产订单强行提交它。
目前也没有公开CNN→LSTM训练参数Schema；不要把下面库参数作为订单参数发送。

## 4. 已实现计算路径及验收边界

`GridSequenceData`保留只读数组和窗口下标，按需取窗，不展开复制全部历史。
目标统计只使用实际训练窗口的标签，排除热身帧和验证/测试；总体标准差<1e-6时尺度取1。
CNN输入统计固定取自来源，不针对新时序数据重拟合；不额外拟合潜在特征归一化。

库类 `FrozenCNNLSTM`独立复制冻结编码器，复用已有LSTM；CPU float32。
库参数hidden_dims默认[16]（1..4层、各1..512），dropout默认0（0..0.8），K为1..1024，
LSTM可训练参数上限500万。单个数据合同通过不代表已通过这些模型/资源准入限制。
训练只更新LSTM；CNN及BN不更新，不对输入历史或缓存特征回传梯度。
模型物理输入为时间优先、每帧NCHW C-order展平的 `[B,L*C*H*W]`，输出 `[B,K]`。

本批用预置/自定义小CNN、两轮LSTM优化验证状态隔离及预测一致性；
库级ONNX包含冻结CNN、LSTM和归一化，实际验证B=1/2/3，L/C/H/W固定。
保留PyTorch LSTM追踪警告，不能据此保证任意批量/长度、GPU或其它运行时。
state_dict严格重载数值通过**不等于**包含优化器/RNG/进度的断点恢复验收。
这些都是临时CPU库测试，不是公开服务训练、模型下载或部署验收。

## 5. 外部分工与下一步

外部数据/后端：按上述五数组物化不可变数据版本、摘要、变量顺序，转发预检及错误；
来源CNN的快照读取、权重校验和阶段执行由算法服务负责，外部不要反序列化或拼接原生权重。
外部前端：可配置窗口、展示切分数/错误/开发态标记，生产提交保持关闭，不画成已支持的features生产边。
不要求本轮创建新业务数据库或迁移；正式页面及业务资产权限仍由外部团队实现。

算法侧按以下顺序继续，无需重新确认优先方向：

1. 服务自有成功CNN来源绑定已完成受限首版（第6节）；HPO来源选中trial证据、数据独立性仍待补充。
2. 身份绑定的内部冻结特征制品已完成（第7节）；继续接入受限两节点执行图及阶段调度。
3. 内部真实LSTM训练、验证选优、严格优化器/RNG/epoch恢复已完成（第8节）；公开Run失败重试调度待接通。
4. 内部固定test端到端评估、组合ONNX及交付提交已实现（第9节）；公开图/Run调度和HTTP最小CPU链路验收后再开放生产能力。

CNN→GNN、联合梯度、任意DAG、多步递归与更多算子仍独立待办。详细批次证据见
[当前基线](项目当前状态与交付基线.md)和[回流记录](../CODEX_RECONCILIATION.md)。

## 6. 成功 CNN 来源与数据联检（CNN-4b.3）

`POST /jobs/{job_id}/cnn-temporal-source/validate`，job_id必须是服务已登记的成功CNN任务。
请求复用数据预检的 `artifact`、`parameters`，新增可选 `expected_source_identity`。
后端不传快照路径、pickle、ONNX文件或模型权重；算法从自有任务目录解析来源。

| 字段/信息 | 类型/范围 | 中文名与推荐用法 |
|---|---|---|
| job_id（路径） | 已登记成功任务ID | 来源CNN任务；非组件ID、非订单ID |
| artifact / parameters | 与第3节相同 | 本次时序数据及窗口设置；target_variables是新预测目标，不要求等于CNN旧回归目标 |
| expected_source_identity | 可省略；64位小写十六进制string | 首次省略；后续原样带回上次report.source.source_identity，来源改变则拒绝 |
| report.source.source_identity | 64位摘要string | 冻结来源身份：绑定订单、完成阶段、快照、ONNX摘要、真实结构和固定输入统计 |
| report.binding_identity | 64位摘要string | 联合身份：绑定来源身份与数据身份；数据或窗口变化会改变它 |
| report.source.source_weights_verified | boolean | 成功时true：原生快照全部张量、结构及归一化已校验 |
| report.source.encoder_data_independence_verified | boolean | 当前始终false：文件不同不证明数据独立 |
| production_training_supported | boolean | 当前始终false；不是生产提交许可证 |

支持成功的独立非HPO预置/受控自定义CNN。要求同一个succeeded阶段包含原生checkpoint与model，
运行ID、节点、执行指纹、规定目录、文件大小及摘要一致；仅有孤立模型文件不予通过。
来源订单和快照的完整有效参数须一致；数据input_variables顺序和H/W必须匹配来源。
完整校验全部权重和缓冲（包括不用于特征计算的回归头），再独立复制冻结骨干及输入统计；不重置BN。
来源总参数≤500万；只在CPU加载，不调用训练或模型推理，不改写来源、创建组件或job。

本接口在单并发、45秒限时子进程中读取数据和快照；请求/报告分别≤1 MiB，
订单/状态读取各≤8 MiB，原生快照/ONNX沿用各128 MiB读取上限，NPZ沿用64 MiB。
有界读取与进程隔离不是操作系统安全沙箱或严格RSS配额。主API仍需部署方实施鉴权、请求体限制和全局限流。
预检进程结束后丢弃内存编码器，不建立持久特征缓存；未来执行必须复核固定身份。

成功HTTP200且valid=true，report.source包含来源证据，report.data保留第3节纯数据预检报告。
纯结构子报告feature_contract.weights_verified仍为false（该子报告只描述结构），
来源张量验证结果看report.source.source_weights_verified；能力GET也不代表任何具体来源已通过。
错误HTTP200且valid=false：

- CNN_TEMPORAL_SOURCE_INVALID：来源、数据、物理轴或固定身份不符。
- CNN_TEMPORAL_SOURCE_BUSY / TIMEOUT：并发占用/超时，可稍后重试。
- CNN_TEMPORAL_SOURCE_TOO_LARGE：请求超过上限；缩减请求后重试。
- CNN_TEMPORAL_SOURCE_FAILED：子进程或返回报告异常，不能按通过处理。

未知任务404，封装字段或摘要格式非法422。错误不返回本地路径/快照原文。
旧source_identity只能用于比较，不能跳过检查；摘要不是外部签名，也不能防御对服务目录的任意恶意写入。

**未验收边界**：HPO来源需再绑定选中trial，当前拒绝；没有退回用默认搜索架构。
只记录直接来源的训练数据摘要，未读取来源训练集或逐代核验候选祖先数据；摘要不同不证明没有样本重叠。
ONNX本轮只绑定文件摘要，不在本接口验证其输出与原生快照一致；业务精度、数据独立性、发布审批仍另验。
此批时点未实现的内部阶段制品及训练/恢复已分别推进至第7、8节；生产两节点执行及公开端到端评估交付仍未实现。

## 7. 内部冻结特征阶段制品（CNN-4b.4）

第6节后的增量：已实现内部制品 `cnn-temporal-feature-stage-v1`，供后续受限执行器使用。
本批没有新HTTP计算/提交端点，外部不要提交该内部NPZ替代原始数据，也不要手工构建/修改它。
生产训练支持仍为false；第6节“未实现阶段制品”为该批时点，现已推进至本节。

阶段入口 `service.cnn_temporal_stage.prepare_cnn_temporal_stage` 负责：

1. 在不同于来源的同级Run工作目录中，重新核验固定来源身份和原始数据版本/摘要。
2. 逐批冻结编码，得到 `[T,F]` float32特征；只用原数据的训练窗口标签统计目标均值/尺度。
3. 写一个 `cnn_temporal_features.npz`：包含features和uint8编码的JSON metadata，不含pickle、权重或复制的目标数据。
4. 验证落盘字节后，以同卷硬链接原子、独占发布；已有文件不会被覆盖。不支持硬链接的文件系统明确失败，无覆盖式降级。
5. 若文件已存在，严格验证身份/摘要/数组头/形状/有限值，直接复用；损坏或不匹配时报错，不静默重算。

阶段身份比预检binding_identity更严格：额外绑定数据业务ID/版本、提取批量、相关实现源码摘要、
Torch/NumPy版本与CPU线程/MKLDNN/确定性设置。因此修改实现或提取批量需新阶段，不能冒充原阶段恢复。
实际制品SHA-256与stage_identity不同：前者固定文件字节，后者固定计算合同。
未来Run阶段清单需保存制品SHA-256，并在复用时传expected_artifact_sha256；传了摘要但文件缺失时拒绝重建。
单个文件的内部校验和不是外部可信签名，不防御对服务工作目录任意改写的攻击。

内部提取参数extraction_batch_size默认16，整数1..256；不是前端训练batch_size，当前不提供订单字段。
特征矩阵≤64 MiB，metadata≤1 MiB；单批最大通道特征图估算≤32 MiB，超过时应减小提取批量。
这些限制不是严格RSS/耗时上限或容量验收，实际节点仍须由服务监督执行。
读取先验证两个NPY成员的类型、形状和声明长度，再分配数组；不接受额外/重复成员或任意外部缓存。

复用依然要求原始CNN来源和数据可读取、身份匹配；制品不能脱离来源或原始标签单独训练。
特征窗口直接使用原数据的合法目标下标，历史不跨轨迹/切分；不移动标签、不重新切分、不拟合CNN统计。
可在明确来源的另一个同级Run中复用显式复制且摘要固定的制品；本模块不扫描历史Run或自动寻找替代缓存。

协作取消在读数据后、编码批次间、写入/发布前和复用完成时检查；取消清理本次临时文件，完整制品保持不变。
不承诺硬退出/断电时无临时残留或文件系统持久性；遗留.tmp不被视为完成制品，不自动删除其它Run文件。
测试验证了单次LSTM优化更新及缓存/物理历史预测一致，但**不是**服务训练循环或优化器/RNG恢复验收。
第8节已接内部LSTM训练/严格恢复；下一步受限两节点公开执行、固定test评估与ONNX公开交付。

## 8. 内部训练与完整epoch恢复（CNN-4b.5）

内部服务入口 `service.cnn_temporal_training.run_cnn_temporal_training` 复用第7节阶段，
调用 `training.cnn_temporal_training.fit_cnn_temporal`。只能在受监督的CPU工作进程内使用，
尚未注册生产图/NodeRunner或HTTP提交端点；不是面向外部的独立SDK稳定接口。
当前生产能力仍false，不要直接把以下内部参数发送到生产单或新增前端提交控件。

| 参数 | 类型/范围 | 中文名 | 默认/最小联调推荐 | 中文解释 |
|---|---|---|---|---|
| epochs | integer 1..256 | 总训练轮数 | 20 / 3 | 包含已完成轮数；续训不追加轮数，不允许改变预算 |
| batch_size | integer 1..256 | 窗口批量 | 16 / 2 | 一次更新使用的历史窗口数；不是CNN逐帧提取批量 |
| lr | finite number 0.000001..0.1 | 学习率 | 0.001 | LSTM Adam学习率；恢复必须一致 |
| seed | integer 0..4294967295 | 随机种子 | 42 | 固定初始化及训练窗打乱；恢复还需实际随机状态 |
| hidden_dims | integer[]，1..4项，每项1..512 | LSTM隐藏层宽度 | [16] / [4,3] | 每层宽度；可训练参数仍受500万上限约束 |
| dropout | finite number 0..0.8 | 隐藏层丢弃率 | 0 / 0.2（恢复验收） | 沿用既有LSTM：每个LSTM层输出后应用Dropout，含最后一层；单层也生效，评估时关闭 |

上述推荐仅为最小功能联调，不是业务精度最优值。整数不接受bool，未知字段拒绝，不增加旧overrides路径。
仅训练LSTM；CNN、BN与输入统计冻结。目标均值/尺度固定取合法训练窗口标签，
损失是按目标尺度标准化的MSE；每轮按窗口数加权记录train_loss/val_loss。
仅validation选最佳轮，分数相同保留较早轮；最终返回最佳权重，不使用test窗口做训练或选优。
没有新增早停、调度器、混合采样、联合梯度或跨请求LSTM隐藏状态。

每个完整train+validation epoch后保存 `cnn-temporal-epoch-v1`，包含当前和最佳模型、
Adam、历史/最佳轮、CPU Dropout随机状态及独立shuffle生成器。身份绑定来源/数据/特征制品摘要、
全部训练参数与训练/恢复实现源码；恢复先检查全部状态，再安装权重和优化器。
额外核对当前及最佳快照中的冻结CNN参数与可信来源完全相同，固定缓冲也不能改变。
使用已有RunCheckpointStore版本文件与原子清单，读取受128 MiB限制并校验摘要和受限解码。

- 当前Run已有检查点则严格恢复；不存在检查点且未指定来源才从头开始。
- 显式resume_from_run仅接受不同于当前及CNN来源的同级Run；若当前已有检查点则拒绝歧义。
- 显式来源缺失/损坏、参数/实现变化都报错，不扫描历史Run、不降级为从头训练。
- 一轮中途取消/失败，重试从上一完整轮重放；首个检查点之前中断只能从头，不宣称已恢复进度。
- 最终轮已完成时零优化步骤；显式跨Run完整恢复只在目标Run重新保存检查点，来源不改写。
- 保存失败保留上一个完整检查点；成功后也保留检查点，待后续正式交付提交再决定清理。

安全点检查协作取消；这不是batch级恢复、任意硬退出/断电保证或公开HTTP retry闭环。
CPU随机状态在内部训练前后隔离，但该内核不支持同一进程并发训练，必须由服务工作进程监督。
单批激活估算≤32 MiB、检查点张量估算≤120 MiB（为128 MiB读取预算留余量），
均不是严格RSS配额或压力验收；仍沿用第7节数据/特征上限。

本轮55项新增专项覆盖预置/自定义来源，完整/中途取消恢复与连续训练逐状态一致、
最终轮零更新、冻结权重/统计/Adam/RNG/历史损坏拒绝、保存失败保留上轮及物理/缓存预测一致。
扩大回归317通过、1跳过、3排除，见当前基线；已有库级ONNX测试不代替正式交付验收。
下一步接公开受限图调度及Run状态、固定test逐变量评估、组合ONNX/模型卡/交付提交、HTTP恢复验收。
HPO来源、来源数据独立性、GPU/跨平台/真实精度/容量另验；不提前开放features生产边或任意DAG。

## 9. 内部端到端评估与交付提交（CNN-4b.6）

内部入口 `service.cnn_temporal_delivery.run_cnn_temporal_delivery` 串接第8节训练/严格恢复、
完整物理模型导出、固定test评估、原生权重及JSON资料落盘和独占提交。
因公开图需要先有完整交付合同，本批先完成该依赖，再接两节点公开调度；不是绕过生产图验证的新HTTP入口。
同一Run必须串行监督执行，本模块不负责跨进程训练锁、Run成功状态或业务发布。

输入沿用内部训练入口，仅增加 `evaluation_batch_size`：integer 1..256，默认16，最小联调推荐2。
它是评估时的窗口批量，不参与训练/选优或恢复身份；改变它可能带来微小数值累积差异。
该字段目前不在公开Schema中，外部不要自行加入生产单。物理输入/最大CNN通道图/LSTM激活的单批估算
总量≤32 MiB，在训练完成后、导出前检查；过大时拒绝交付，已完成训练检查点仍保留。
这是粗略计算预算，不是RSS配额、严格内存上限或容量验收。

### 评估对象与指标

使用validation选出的最佳轮权重（不是默认最后一轮），固定目标统计，不再拟合或更新参数。
ONNX包含来源CNN骨干/池化、固定输入归一化、LSTM及输出反归一化，不依赖外部特征缓存。
输入 `grid_history` 为float32 `[B,L*C*H*W]`，依次按时间、每帧NCHW的C-order展平；
输出 `next_targets` 为float32 `[B,K]` 物理目标。仅batch动态，L/C/H/W和物理轴固定。
不是逐步状态接口、递归多步预测或FMU。

评估重新取原始数据的全部合法test历史窗口，用ONNX Runtime CPU预测，再逐批与PyTorch物理路径比较：
rtol=1e-4、atol=1e-5，形状/dtype/有限值也必须正确。报告记录实际验证的batch大小，不承诺所有动态形状。
失败不发布完成清单；test标签只用于计算指标，不选轮、不改训练、不决定业务发布。

复用RegressionAccumulator，以float64分批累积，输出逐目标R²、RMSE、MAE、MAPE、最大绝对误差；
2026-11-10新报告采用`regression-evaluation-v2`：summary仅保留逐目标宏平均R²/MAPE；原RMSE/MAE/全局max_error/展平relative_l2移到diagnostics.raw_aggregate，不作为跨量纲综合分数，逐变量指标保留。
MAPE是比值，不是百分数；非零真值分母为abs(target)，仅精确零真值用1e-8产生有限诊断值，含零MAPE不作标准验收。
R²使用稳定中心矩，不再加入1e-8；常量真值使用显式有限约定（精确预测1，否则0，少于两观测0），不等于数学R²或业务通过。旧报告不覆盖，字段示例及接入分工见[API总规范](API接入总规范.md)。
窗口之间允许同一切分内历史重叠；已验证的切分边界不证明来源CNN和当前test没有数据重叠。

### 产物与提交语义

| 产物 | 内容与用途 |
|---|---|
| model.onnx | 自包含物理历史到下一时刻目标推理模型，opset17；CPU数值一致性已检查 |
| model.pt | 最佳权重原生快照，cnn-temporal-inference-v1；不是训练恢复检查点；重建还依赖原CNN结构/来源，目前无独立加载API |
| report.json | 来源/数据/特征身份、训练参数/实现/历史/最佳轮、test指标、ONNX一致性及交付实现摘要 |
| card.json | 输入输出布局、物理变量、预测步长、训练参数/最佳轮、评估与使用限制 |
| cnn_temporal_delivery.json | 原子提交的完成清单：Run、唯一产物目录、模型身份、上述四文件的长度和SHA-256 |

模型身份绑定训练上下文、最佳轮及全部权重/缓冲；四文件和完成清单使用同一个model_identity。
原生快照写后用现有受限CPU解码器读回并逐状态核对；ONNX/原生各≤128 MiB，报告/卡各≤2 MiB，清单≤64 KiB。
临时唯一目录内全部产物通过后，用同卷硬链接独占发布完成清单。**只有清单存在才算提交**，
孤立目录、ONNX文件或训练完成不能当交付完成；文件系统不支持硬链接时失败，无覆盖式降级。
已有清单（即使损坏）拒绝再次训练/覆盖；内部 `inspect_cnn_temporal_delivery` 需要固定模型身份，
逐个校验文件大小/摘要和本Run路径后返回位置。不加载权重、不授权公开下载，也不代替来源/数据资格复核。

导出失败、不一致、协作取消或提交冲突，只清理本次未提交目录，不删CNN来源、训练检查点或其它交付。
清理失败记录告警并保留原错误，孤立目录仍不算完成；硬退出可能留下孤立目录，尚无自动清理/断电持久性保证。
交付失败后的重试复用完成epoch，零优化步骤；成功后仍保留恢复检查点，交给后续Run终态流程决定清理。
摘要用于内容绑定，不是签名或对服务目录恶意改写的安全防护。

外部团队目前仍只使用既有开发预检，不新增提交字段，不自行访问内部产物目录。
生产支持仍false；模型卡明确production_ready=false、release_approved=false、来源数据独立性未验。
下一步接公开受限CNN→LSTM图/Run状态、正式产物登记/下载和HTTP训练→失败重试→交付闭环。
随后才更新公开能力和前端配置规范，不能把内部成功清单视为业务发布审批。

## 10. 完整两节点配方预检（CNN-4b.7）

新增 `POST /jobs/{job_id}/cnn-temporal-graph/validate`，请求顶层严格只有artifact和recipe_snapshot。
能力发现 `GET /capabilities/cnn-temporal` 新增graph_contract，含节点角色、唯一合法边、中文训练参数Schema及执行选项。
这是公开的**只读设计预检**，不是生产图准入；现有 `/production-orders` 仍拒绝这个两节点图。
不改变 `/model-graphs/validate` 的production_ready结论，不把新增端口普遍登记为生产可用。

后端调用顺序：

1. 用第6节来源预检取得具体成功CNN的source_identity；不使用外部模型路径或组件目录ID。
2. 按下表构建完整图，把来源job_id与身份放进冻结CNN节点；顶层artifact仍引用原始五数组NPZ。
3. 调用本接口，路径job_id必须和图中source_job_id相同。接口在同一45秒、单并发CPU子进程中重新验证来源和数据。
4. 成功时使用返回的规范化recipe_snapshot及recipe_identity存为开发态设计；数据/来源/任何配方变更后重新预检。
5. 前端可展示配置和预检结果，但生产提交按钮保持关闭。正式Run提交/重试/下载接线后再开放。

| 配置位置 | 内容 / 类型 / 约束 | 中文含义 |
|---|---|---|
| graph_id、name | 非空无首尾空白string | 图的业务标识和名称；不等于来源任务或组件ID |
| schema_version、training_mode | 1.0（可省略版本）、staged | 固定分阶段结构，不允许joint |
| CNN节点 | CNNFieldEncoder、neural_network、trainable=false | 复用成功CNN骨干，不能在这里重设channels或component_definition |
| CNN输入/输出 | training_data → features | 外部原始时序数据进入；特征维来自真实来源，不是旧回归目标 |
| CNN parameters.source_job_id | 合法Run ID，与路径job_id相同 | 来源任务，只支持独立非HPO预置/受控自定义CNN |
| CNN parameters.expected_source_identity | 必填64位小写十六进制string | 第6节来源预检返回的固定身份，不允许省略后自动选择来源 |
| LSTM节点 | LSTMBlackbox、neural_network、trainable=true | 新训练LSTM；不允许incremental/HPO/overrides混入 |
| LSTM输入/输出 | features → predictions | 接收冻结特征历史，输出下一时刻物理目标 |
| LSTM parameters | 第8节六个训练参数，同一校验函数/默认值 | epochs、batch_size、lr、seed、hidden_dims、dropout |
| edges | 恰好CNN.features → LSTM.features一条边 | 不接受重复、反向、多余边；output_node必须是LSTM节点ID |
| metadata.cnn_temporal_data | 必填，第3节完整数据/窗口参数 | 有序物理轴、网格、采样周期与合法窗口 |
| metadata.cnn_temporal_execution | 可省略；仅extraction_batch_size/evaluation_batch_size | 两项均integer 1..256、默认16，最小联调推荐2；含义见第7/9节 |

node_id为1..128字符，首字符字母数字，其后可含字母数字、点、下划线或连字符，两个ID必须唯一。
节点不接受未知字段，空metadata可接受并规范化去除；非空节点metadata、未知图/边/执行选项拒绝。
trainable必须为JSON boolean，不将字符串或数字转换成布尔值。节点顺序可交换，返回固定CNN、LSTM顺序。
完整可编辑模板见[graph_validation_request.json](../examples/cnn_temporal_preflight/graph_validation_request.json)，
其中来源ID及全0摘要是占位符，必须替换；不是拿来直接训练的生产订单。

返回HTTP200、valid=true时，report保留source/data/binding_identity，新增：

- contract=cnn-temporal-graph-v1。
- recipe_snapshot：补齐默认值和版本、规范节点顺序的独立副本，不修改请求对象。
- recipe_identity：绑定整个规范化图、来源/数据联合身份及数据业务ID/版本/摘要。改变训练参数、两个执行批量或业务版本都会改变它。
- artifact_identity：artifact_id、dataset_version、dataset_sha256；不回显服务本地路径。
- dimensions：真实feature_dim、target_dim、sequence_length、lstm_trainable_parameters。实际K≤1024、LSTM参数≤500万。
- runtime_resource_admission_verified=false：该预检不执行特征提取、前向、LSTM构造或训练；内存/批量/检查点容量仍需运行时检查。

recipe_identity不同于source_identity、dataset_identity、stage_identity和交付model_identity，不能互相替换。
它包含设计名称/图ID等完整配方信息，不是仅按数学等价比较的权重身份。执行时仍须重新核验原始来源/数据。
成功仍production_training_supported=false，数据独立性也仍未验证；不能仅凭valid或摘要放行生产任务。
配方/来源/数据错误：HTTP200、valid=false、report=null、CNN_TEMPORAL_GRAPH_INVALID；不暴露路径或反序列化细节。
忙碌/超时/报告异常沿用CNN_TEMPORAL_SOURCE_BUSY/TIMEOUT/FAILED/TOO_LARGE；未知job为404，封装错误422。
来源预检与本接口共享单并发槽，不增加后台训练服务、业务数据库或前端工程。

**开发态摘要兼容说明**：为确保预检与训练同一参数合同，本批将参数校验抽到domain/cnn_temporal_training.py，
训练默认值/数值行为不变。但阶段/恢复严格绑定源码，旧开发态阶段或检查点会因实现摘要变化而拒绝复用。
不会删除旧文件、自动迁移、静默重算或放宽检查；新验收使用新Run，不能将旧批次摘要当新实现恢复资格。
新纯参数模块不依赖Torch；根包既有兼容垫片在Torch已安装时仍会加载它，本批没有改这个全局行为。

## 11. 内部两节点进程执行（CNN-4b.8）

内部入口为service/cnn_temporal_execution.py的run_cnn_temporal_graph；调用方提供已有Run工作目录、
规范配方、数据引用及可选resume_source_run_id，负责同Run串行执行。不是外部SDK或新增HTTP训练入口。
默认使用已有NodeProcessExecutionBackend：

| 阶段 | 实际职责 | 输出 |
|---|---|---|
| CNN节点 | 复核成功CNN来源/原始数据，冻结提取或严格复用特征 | 本Run固定路径、摘要和stage_identity绑定的features制品 |
| LSTM节点 | 校验上游绑定，再次复核来源/数据，训练或完整epoch恢复，固定test评估与交付 | ONNX、最佳原生权重、报告、模型卡及完成清单 |

节点请求必须与不可变配方、阶段ID、端口及CPU运行资源一致；不接受外部任意特征路径、GPU或FMU。
cnn_temporal_runtime.json独占写入，固定配方、数据引用、Run身份及显式恢复来源；同Run不能换配方或取消/替换来源。
沿用阶段清单记录，但禁用通用阶段restore：每次都进入处理器复核源文件，随后才按严格身份复用特征/检查点/交付。
阶段成功不等于Run成功、HTTP可下载或批准发布。

显式跨Run恢复要求同配方/数据的兄弟Run，来源文件只读；当前Run首次使用来源检查点，
产生自身检查点后，重复相同请求使用自身严格检查点。损坏时失败，不回退父Run或从头训练。
训练完成但导出失败时保留检查点，重试不执行优化步骤；已有完成清单时必须有完整训练检查点，
重新校验选中权重身份及全部交付文件后复用，缺失/损坏拒绝，不覆盖旧交付。
内部成功暂不清理恢复文件；清理必须与后续正式交付登记及终态恢复策略一起实现。

当前production_training_supported仍false。后续接订单到编排入口、正式Run状态、产物下载登记及HTTP闭环，
验收后再调整能力声明。来源数据独立性、真实精度、GPU/跨平台/容量/FMU/发布环境未由本批验证。
本批训练服务实现摘要变化，旧开发态检查点严格拒绝；保留文件，不提供静默迁移或重新训练。
