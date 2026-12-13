# DSNNML 文件契约

2026-12-04 D118：新增[显式S3 wheelhouse 3.2合同](python-wheelhouse-s3-manifest.schema.json)，仅在维护者显式选择S3时使用；基础3.0、原扩展3.1和47／59包默认配置不变。S3与FMU混用拒绝，Schema有效不等于来源、环境或部署批准；[固定版本与命令说明](../deployment/docker/SPLIT_DELIVERY.md#s3离线配置合同d1182026-12-04未制作交付包)。同时修正图模型原始说明v3的重复`$id`为自身v3地址，数据字段及执行语义不变，旧包不回写。

当前执行基线为Python3.8.20受控兼容环境；下方2026-11-22迁移段为历史，不覆盖现行[开发计划](../design/当前推进计划-20261124.md)。旧两包不回写，不因Schema新增而重打包。

2026-12-04 D116现行状态：精确v5～v8均已接通、默认关闭。v8为派生POD组件定义＋保存GNN组件定义＋原PODDecoder，原始说明v3、意图/清单v8；固定请求阶数或自动选阶与实际拟合阶数分别记录。v7仍只接受预置POD，不给旧合同扩权，公开HTTP字段不变。以下日期化状态保留历史身份，当前见[接入方案](../design/对象存储接入方案与开发计划.md#当前派生pod输出准入d1162026-12-04)。

2026-12-04 D113补充：保存GNN的v7保留候选完成四类配方、四类真实窗口16项；原始说明v2与意图/清单v7身份保持。主源码存在11文件差异，v7/v8仍关闭，不能按配置版本自行放行。当前v5/v6默认关闭的限定准入不变，见[实际矩阵](../design/对象存储接入方案与开发计划.md#保存gnn四配方真实恢复矩阵d1132026-12-04)。

2026-12-04 D114补充：派生POD的保留v8候选完成五类配方×四类真实窗口20项，原始说明v3、意图/清单v8和原预算保持。保存定义中的请求阶数与实际拟合阶数分开；候选成功不自动放行当前服务，v7/v8仍关闭，v5/v6现行资格不变。见[实际矩阵](../design/对象存储接入方案与开发计划.md#派生pod五配方真实恢复矩阵d1142026-12-04)。

## S3输出合同与交付文件速查

2026-12-04 D111补充：保存LSTM的v6独立候选完成四类CNN来源、四类真实失败恢复窗口16项；原始说明v3、意图/清单v6身份保留。主源码受影响回归尚待，v6～v8准入仍关闭，不能按配置版本自行放行。见[实际验收矩阵](../design/对象存储接入方案与开发计划.md#保存lstm四来源真实恢复矩阵d1112026-12-04)。

2026-12-04 D110当前状态：精确v5“自定义Conv1d/2d/3d冻结CNN＋预置LSTM”完成当前候选受影响回归和真实MinIO恢复，主源码已接通，仍默认关闭并要求维护者独立批准配置/摘要/权限；v6～v8尚未开放。公开HTTP不新增字段，原始说明v2不回填旧Run。下方日期化记录为历史，当前验收边界见[存储方案](../design/对象存储接入方案与开发计划.md)。

2026-12-04 D102历史状态：维护者命令已增加独立`--graph-derived-pod`选择v8，五类共享配方/本地CPU验收已补；`sage-automatic`仅限v8，v7预置POD范围不变。配置与选择不符在任务/存储访问前拒绝。真实MinIO四窗口仍待，主v5～v8关闭；完整命令与验收边界见[接入方案](../design/对象存储接入方案与开发计划.md#var-04派生pod真实验收入口与五类样例d1022026-12-04)。下方日期化记录不替代当前资格。

2026-12-04 D101：派生POD独立v8模型候选已完成五类CPU/HTTP发布及无输入仅交付，固定/自动SAGE补准备和连续多代失败恢复；原始说明v3与v8范围绑定。真实MinIO/进程退出窗口尚未完成，主v5～v8仍关闭，不因候选通过就放行。具体范围见[存储方案](../design/对象存储接入方案与开发计划.md#var-04派生pod实际发布候选d1012026-12-04)。

2026-12-04 D100：派生POD固定图新增独立v8维护者配置、意图、Run回执和清单，详见下表。合同/合成事务检查不是模型或真实S3资格；主v5～v8仍关闭。v7预置POD范围不扩展，业务HTTP发布状态仍v1，原始说明v3也不独自授予发布或恢复权限。

2026-12-04 D99：新增[派生POD＋保存GNN原始说明v3](graph-field-inference-metadata-v3.schema.json)，[固定阶数](examples/graph-field-derived-pod-fixed-v3.json)与[自动选阶](examples/graph-field-derived-pod-automatic-v3.json)示例来自本批合成原Run。`pod_definition`是完整保存定义，`pod_configuration`是实际拟合配置，不能把请求`n_modes=null`当作实际阶数；原始基底/均值摘要仍与ONNX、原工作节点回执重验。仅固定CPU/fresh/ONNX组合，不代表远端发布已开放；v7仍排除派生POD，须后续独立输出合同和候选验收。原说明v1/v2不改，不回填旧任务。

2026-12-04 VAR-04：新增[保存GNN原始推理说明v2](graph-field-inference-metadata-v2.schema.json)，示例来自D95合成CPU原执行：[SAGE](examples/graph-field-saved-gnn-sage-v2.json)、[GAT](examples/graph-field-saved-gnn-gat-v2.json)、[双变量SAGE](examples/graph-field-saved-gnn-sage-two-vars-v2.json)。其中Run/订单/摘要是证据示例，不可作为其它模型的回执或直接提交。完整定义/实际结构/ONNX图及实际POD常量共同绑定，Schema不替代原执行回执和语义验证；旧说明v1不变，旧S3 v2不扩大权限。D96独立v7合同及D97模型候选CPU/HTTP已验，D98真实窗口入口及共用四类样例已补并验本地CPU/HTTP；实际S3未完成，派生POD后续处理；不上传检查点、不回填旧Run。见[当前存储方案](../design/对象存储接入方案与开发计划.md)。

0.1.17 [动态存储闭环](../design/MinIO训练与交付闭环.md)：[输入 v2](s3-production-service-v2.schema.json) 按受控前缀动态读取；[输出 v9](s3-publication-service-v9.schema.json) 按预置组件列表选择既有单模型或场组合文件合同。两者均为独立维护者配置，不是请求字段；订单可设 `publication_required=true`。公开 HTTP 发布状态仍为 `s3-service-publication-v1`。

以下为预备模式（输入 v1）的输出配置；版本分别限定目标，不应把所有配置升级成最高版本。

| 输出配置版本 | 选择目标 | 发布文件 | 无密钥样例 |
|---|---|---|---|
| v1 | 预置或受控自定义`LSTMBlackbox`，配置不填component | ONNX、模型卡、清单 | [LSTM](examples/s3-publication-service.json) |
| v2 | `component=FieldSurrogate` | 上述三项＋原始推理说明 | [固定场](examples/s3-publication-field-service.json) |
| v2 | `component=GNNTopologyModel` | 上述三项＋原始推理说明 | [显式场](examples/s3-publication-graph-field-service.json) |
| v3 | `execution_shape=same_grid_temporal_v1` | 上述三项＋原始推理说明 | [同网格时序](examples/s3-publication-temporal-service.json) |
| v4 | `execution_shape=cnn_temporal_v1` | 上述三项＋原始推理说明 | [冻结CNN→LSTM](examples/s3-publication-cnn-temporal-service.json) |
| v5（限定接通，默认关闭） | `execution_shape=cnn_temporal_v1`＋`variant_scope=custom_cnn_preset_lstm` | 四角色；原始说明v2 | [自定义CNN＋预置LSTM](examples/s3-publication-cnn-variant-service.json) |
| v6（限定接通，默认关闭） | `execution_shape=cnn_temporal_v1`＋`variant_scope=cnn_saved_lstm` | 四角色；原始说明v3 | [CNN＋保存LSTM](examples/s3-publication-cnn-saved-lstm-service.json) |
| v7（限定接通，默认关闭） | `component=GNNTopologyModel`＋`variant_scope=graph_saved_gnn` | 四角色；原始场说明v2 | [预置POD＋保存GNN＋原解码器](examples/s3-publication-saved-gnn-service.json) |
| v8（限定接通，默认关闭） | `component=GNNTopologyModel`＋`variant_scope=graph_derived_pod` | 四角色；原始场说明v3，当前五项真实补验，旧完整矩阵另行复用 | [派生POD＋保存GNN＋原解码器](examples/s3-publication-derived-pod-service.json) |

每版配置、意图、Run回执和远端清单各有独立Schema。v1文件名不含`-v1`，v2～v8文件名带版本后缀。版本分别限定目标，不能一律升级到最高版本；固定场沿用原目标标识，不新增虚构组件。配置加载成功不等于运行准入、恢复许可或发布批准；公开HTTP发布状态仍v1。检查点、原生推理快照和凭据不属于发布文件。v7不含派生POD或候选/HPO/GPU，其历史合成事务不是模型/HTTP/真实S3资格。

`contracts/`、本页及样例随源码release资料选择进入交付，不是运行时必须从仓库读取的文件；安装wheel所需的数据合同目录为`dsnnml/domain/dataset-contracts.json`，由`pyproject.toml`声明且须与公开数据目录一致。**wheel不等于完整接入资料包**，资料不得因运行时不用而省略。真实环境需替换样例的`.invalid`地址，由维护者审核配置摘要和独立权限，不能直接作为前端参数。

2026-11-28 B-07只做文件选择/打包声明与合同检查：新增7项覆盖五个样例加载、冻结意图、跨版本拒绝和资源选择；没有构建wheel、压缩包或镜像，也未验证安装后的资源。详细证据见[Git审查记录](../design/阶段收敛与Git审查清单-20261128.md#p0-2补充b-07逐版本合同与交付资源2026-11-28)。

CNN→LSTM限定发布已接通：独立[v4配置](s3-publication-service-v4.schema.json)、[意图](s3-publication-intent-v4.schema.json)、[Run回执](s3-run-publication-v4.schema.json)、[清单](s3-run-manifest-v4.schema.json)和[无密钥样例](examples/s3-publication-cnn-temporal-service.json)。`execution_shape=cnn_temporal_v1`与旧v3同网格组合分开，不新增虚构component。[原始推理说明v1](cnn-temporal-inference-metadata-v1.schema.json)、原工作节点回执及严格准备/多代仅交付恢复已验；CPU/HTTP与真实隔离MinIO/独立HTTP均通过限定验收，非生产批准。仅维护者显式v4配置启用，限定预置冻结CNN/预置LSTM、CPU/fresh/ONNX、默认关闭；原生快照/检查点不是发布角色，旧合同/样例保持，旧Run不补造说明。

2026-11-28：同网格时序四角色发布及严格仅发布恢复已接通，维护者显式v3配置才启用，预置CPU/fresh/ONNX、默认关闭。[配置](s3-publication-service-v3.schema.json)、[意图](s3-publication-intent-v3.schema.json)、[Run回执](s3-run-publication-v3.schema.json)、[远端清单](s3-run-manifest-v3.schema.json)和[无密钥样例](examples/s3-publication-temporal-service.json)以`execution_shape`区分固定组合，不能填`component`伪装单LSTM。[原始推理说明v1](temporal-field-inference-metadata-v1.schema.json)绑定原模型/订单/采样/基底，并须原执行回执；Schema通过不是授权。CPU/HTTP及本机隔离MinIO输出与独立HTTP仅发布恢复已验，不是生产批准；v1/v2文件不改，公开HTTP状态合同仍v1，不与远端清单版本混淆。

STOR-02C新增[维护者S3输入配置Schema](s3-production-service.schema.json)：配合固定配置摘要、显式prepare、只读check和现有serve启动参数；**不是HTTP请求**，不包含密钥，不授恢复许可。命令与范围见[生产输入指南](../design/S3生产输入接入指南.md)。下方对象引用草案仍非正式HTTP格式，不能混用。

历史运行时迁移（2026-11-22，已停用）：当时wheelhouse基础/可选合同为`2.0/2.1`、CPython3.12/cp312；部署预检报告为`2.0`，检查项`python_3_12`。原清单、预检回执与环境ID仅保留作历史证据，不能作为现行3.8准入。现行基础`3.0`/扩展`3.1`及cp38见下方“Python 3.8 wheelhouse 清单”；不改旧清单冒充新合同。详见[历史迁移记录](../design/Python312正式迁移与清理记录.md)。

对象存储新增[引用Schema草案](object-storage-reference.draft.schema.json)与[合成示例](examples/object-storage-reference.draft.json)，仅供合同评审，**不是当前HTTP请求**，不可直接替换ArtifactRef。示例对象未上传；字段、身份、外部职责与接通顺序见[方案](../design/对象存储接入方案与开发计划.md)。

2026-11-24：现有ArtifactRef可在维护者显式配置、提前物化后，通过原生产接口提交固定S3引用；限定预置LSTM/CPU/ONNX。它**不是采用上述草案结构**，请求不能增加size_bytes/storage/endpoint或内部绑定字段。原对象与本地映射随订单/Run事务保存；同宿主严格retry及原配置显式fresh重训已接通，精确验收边界见[正式接入方式](../design/S3生产输入接入指南.md)。存储清单本身仍不构成父模型可信清单或恢复凭据。

## 当前查阅入口（2026-10-28）

2026-11-28核对：通用数据目录当前19类，以 [dataset-contracts.json](dataset-contracts.json)及服务能力发现为准；`cifar100-train-subset-v1` 只读文件预检不授整单资格；唯一消费者 `ResNet18ImageClassifier` 通过独立整单预检支持 Linux CPU fresh 本地基准训练，见 [CIFAR 接入说明](../benchmark/cifar100/README.md)。含五类POD单文件检查，整单和数值准入仍独立核验。在线观测合同只用于各自端点。业务DatasetVersion、生产ArtifactRef、内部节点执行/恢复合同不可混用。五类POD的完整请求/文件及外部版本记录见[生成样例](../examples/pod_dataset_preflight/README.md)。
完整HTTP字段合同见 [OpenAPI快照](../design/api/openapi.json)、[API总规范](../design/API接入总规范.md)，外部数据库与物化要求见 [数据规范](../design/数据集与数据库对接规范.md)。下面目录数量和“尚未并入”的日期段落仅为历史演进记录。

2026-10-08 BASE-02s：通用目录现为13类，DatasetVersion已补window-anomaly-search-v1。它是四组窗口加test_labels的五数组NPZ，validation独立用于候选选优，不与四数组window-anomaly-v1混用。外部版本记录见[示例](examples/dataset-version.window-anomaly-search-v1.json)，实际合成数据、预检告警及重建命令见[五数组样例](../examples/transformer_search/README.md)。Schema通过不代表HPO运行准入、训练成功或业务正常性证明；以下早期数量属于历史时点。

CNN在线候选审查的`cnn_inputs`使用`online-cnn-input-window-v1`：未压缩NPZ仅含grids[N,C,L/HW/DHW]，metadata为contract_id、namespace、window_id、同序sample_ids、input_variables。文件≤16MiB，输入＋观测＋标签数组合计≤100万元素；不能直接作为训练数据提交。实际行值float32等值及固定父模型CPU复算通过才可走审查绑定提交；完整中文字段见OpenAPI与[手册](../design/评审回流开发与验收手册.md)。

CNN可选样本清单：[cnn-sample-provenance.schema.json](cnn-sample-provenance.schema.json)，放在`ArtifactRef.metadata.sample_provenance`而非NPZ额外数组。启用候选评估时，候选训练、retention_data、adaptation_data三份同时提供同一namespace；每份列出三个切分逐行sample_ids/group_ids。Schema仅静态结构，实际行数、总10000行及跨切分/角色交叉由执行/预检校验。清单可伪造，因此通过也不代表来源真实或父训练历史不重叠；详见手册。

父Run绑定观测入口`POST /online-observations/parents/{job_id}/evaluate`复用普通观测请求，不允许请求自报Run状态或权重摘要作为权威。响应合同`online-parent-bound-observation-assessment-v1`：保留原`supplied_assessment_identity_sha256`，新增服务读取的`parent_binding`并重新计算整体`assessment_identity_sha256`。GET合同发现同步列出入口和证据范围；绑定不证明模型执行、物理轴、训练准入或样本全新。

在线观测专用合同见`GET /online-observations/contracts`，与读取器共用online-observation-window-v1和online-label-window-v1数组/预算；绑定模型仅为online-model-reference-v1字节身份。用于`POST /online-observations/evaluate`，不属于通用datasets/validate或生产订单。完整中文metadata见OpenAPI，最小双样本真实HTTP示例见[sample_data说明](../sample_data/README.md)。

采样动力学辨识合同见`GET /pod-identifications/contracts`：`pod-identification-basis-v1`及`pod-identification-trajectory-v1`。两者现支持通用`POST /datasets/validate`的single_file_only检查；不认证训练/验收组隔离、累计预算或可辨识性。原独立辨识API和[固定生产图](examples/pod-identification-recipe.json)保持原整单/数值重验；不得把通用报告当作生产资格。

POD源算子投影合同见`GET /pod-projections/contracts`，共用数组/预算定义。`pod-continuous-source-v1`、`pod-fixed-basis-v1`、`pod-projection-trajectory-v1`现均支持通用单文件检查；不证明源/基底一致、基底正交或投影ZIP身份。原构建/评估API和[固定生产图](examples/pod-projection-recipe.json)仍独立核验。两种轨迹通用请求均必须提供sample_period_seconds；完整使用见[数据规范](../design/数据集与数据库对接规范.md)。

CNN-4b.12当前：`cnn-grid-sequence-v1`已加入通用目录及`POST /datasets/validate`，DatasetVersion Schema和外部版本示例同步，现共十一类合同。
请求parameters使用完整`graph.metadata.cnn_temporal_data`；NPZ制品须带version、SHA-256、有序input_variables/target_variables元数据。
通用报告的observed与专用数据预检report一致；source/graph预检仍负责来源及组合，不被通用数据检查替代。
同时修正运行时`grid-supervised-v1`目录仍写仅二维的历史遗漏，与源码及文档中的1D/2D/3D规则一致。
以下4b.11及更早的目录未统一说明为历史时点。

CNN-4b.11：固定冻结CNN→LSTM已接CPU/ONNX公开生产、Run验收/终态/下载、取消与失败epoch重试。
`cnn-grid-sequence-v1`当前通过`GET /capabilities/cnn-temporal`独立发现，并使用专用时序数据/来源/图预检；
尚未并入通用`/capabilities/dataset-contracts`十类目录及`POST /datasets/validate`枚举，调用方不能把它提交给通用数据预检。
统一目录接入另列后续，不能据旧“十类合同”推断该生产路径未实现。详细字段及调用顺序见[时序接入指南](../design/CNN-LSTM网格时序数据与接入说明.md)。
`production_training_supported=true`只表示服务能力，不代替valid/Run状态/acceptance/发布批准；下方未开放描述为历史记录。

CNN-ND：cnn-component-definition.schema.json新增可选architecture.spatial_dimension与逐轴kernel_size；省略维度保持二维。
grid-supervised-v1六数组按维度绑定NCL/NCHW/NCDHW，条件必填由capabilities/components.parameter_schema.allOf提供。
数据目录、中文参数和样例已同步，详见[多维接入](../design/CNN多维卷积接入指南.md)。下方历史NCHW描述仅对应原二维路径。

CNN-4b.8新增内部cnn_temporal_runtime.json：固定Run身份、规范配方、数据引用和显式恢复来源。
复用现有节点请求/结果与阶段清单，非外部上传合同；公开Schema、生产准入及组件端口不变。
内部两节点执行/重试约束见[时序指南第11节](../design/CNN-LSTM网格时序数据与接入说明.md#11-内部两节点进程执行cnn-4b8)。

CNN-4b.7新增公开只读 `POST /jobs/{job_id}/cnn-temporal-graph/validate`，请求artifact/recipe_snapshot，
响应规范化两节点配方、recipe_identity、真实维度/参数量；不新增生产准入或可执行组件端口。
中文节点/训练参数合同由capabilities/cnn-temporal.graph_contract提供，封装Schema由OpenAPI生成。
见[时序指南第10节](../design/CNN-LSTM网格时序数据与接入说明.md)及[请求模板](../examples/cnn_temporal_preflight/graph_validation_request.json)。

CNN-4b.6新增内部 `cnn-temporal-delivery-v1` 完成清单及 `cnn-temporal-inference-v1` 最佳权重快照。
固定test评估、完整物理ONNX/报告/模型卡全部校验后才提交；它们不是外部上传合同或新增生产API。
清单、推理布局、指标和失败重试语义见[时序指南第9节](../design/CNN-LSTM网格时序数据与接入说明.md)。

CNN-4b.5新增内部训练快照 `cnn-temporal-epoch-v1`：绑定冻结特征身份、训练预算、实现、Adam与CPU随机状态。
它不是外部上传合同，也未增加OpenAPI训练字段；公开组合生产支持仍false。
参数及完整epoch恢复语义见[时序指南第8节](../design/CNN-LSTM网格时序数据与接入说明.md)。

CNN-4b.4新增算法内部 `cnn-temporal-feature-stage-v1`，不是可由外部上传的数据合同或新HTTP入口。
绑定身份/制品摘要、严格复用与取消语义见[时序指南第7节](../design/CNN-LSTM网格时序数据与接入说明.md)。
生产CNN→LSTM仍未开放，外部不得以缓存NPZ替代原始数据。

CNN-4b.3新增 `POST /jobs/{job_id}/cnn-temporal-source/validate`；请求/响应见OpenAPI，
请求沿用artifact/parameters，新增可选expected_source_identity；返回source/data/binding_identity。
45秒单并发子进程核验成功非HPO来源，不接收用户模型路径，不授予生产资格，见[时序指南第6节](../design/CNN-LSTM网格时序数据与接入说明.md)。

CNN-4b.2新增开发态 `GET /capabilities/cnn-temporal`（含中文参数Schema、NPZ数组契约）及
`POST /component-features/cnn/temporal-data/validate`（请求/响应见OpenAPI）。
`cnn-grid-sequence-v1`仅用于开发预检，**不加入现有十类生产合同或生产图准入**。
详见[时序规范](../design/CNN-LSTM网格时序数据与接入说明.md)及[请求样例](../examples/cnn_temporal_preflight/validation_request.json)。

CNN-4b.1新增只读 `POST /component-features/cnn/validate`，请求/响应Schema由OpenAPI提供。
输出 `cnn-pooled-features-v1` 仅表示结构语义，不是特征数据文件或生产端口合同；
见[字段与组合开发界限](../design/CNN特征接口与组合开发说明.md)。

B4-CNN-3：CNN结构继承的请求Schema来自training-parameters中fine_tune的CnnTransferRequest/CnnModuleMapping；
目标定义继续使用现有cnn-component-definition Schema。见[字段/逐键报告](../design/CNN结构适配与部分权重继承指南.md)，不将只读结构JSON作为请求。

B4-CNN-1新增 **可提交** `cnn-component-definition.schema.json` 和 `examples/cnn-component-definition.json`：
与 `/capabilities/component-designs` 和组件目录同源，`POST /component-definitions/validate`返回带摘要定义，
业务组件库存储由外部维护；生产单通过CNN节点的 `parameters.component_definition` 绑定。
见[自定义CNN接入规范](../design/CNN自定义组件接入指南.md)，不同于下方预置结构只读描述。

2026-09-23 新增 `cnn-actual-structure.json` 及对应 Schema：从当前 CNN 构造器/执行器
推导的只读结构、参数和状态映射，**不是运行请求合同，不新增端点或可编辑层字段**。
说明见 [CNN真实结构](../design/CNN真实结构与参数映射.md)；`source_static_only` 不代表实际 trace 或训练验证。

2026-09-21 数据引用合同收紧：运行时 ArtifactRef 只接受对象及 `artifact_id` 正式字段，
不接受字符串、`id` 别名、未知顶层字段；扩展信息放入 `metadata`。生产单绑定键必须为
实际声明的外部输入 `node_id.port`。节点执行信封中 ArtifactRef 的 `additionalProperties`
已同步设为 false。平台 DatasetVersion 的 `object_uri` 合同保持不变，仍须由后端物化为运行时 `uri`。

当前目录新增第十类数据合同 `offline-control-v1`，用于 SAC 的受控离散线性模拟器，
对应 DatasetVersion 示例已提供。联合组件 `JointTemporalField` 复用 `same-grid-temporal-v1`。
真实 FMU 和候选版本不改变平台数据库归属，接入边界见
[四条主线接入说明](../design/算法演进四条主线接入说明.md)。

本目录保存会被后端、前端或外部工具直接读取的文件格式契约。它与
FastAPI 运行时生成的 `/openapi.json` 和
`dsnnml/inference/protos/inference.proto` 一起构成公开接口基线。仓库当前不维护另一份手写
OpenAPI YAML，避免它与实际路由漂移。
当前已验证版本、容器与目标机待办见
[项目当前状态与交付基线](../design/项目当前状态与交付基线.md)。

核心请求/响应字段均由 `dsnnml/service/schemas.py` 的 `Field(description=...)` 写入运行时 OpenAPI。
描述用于后端理解字段用途、状态、可空条件和审计边界；字段类型、必填性与枚举仍以 Schema 为准。
契约测试会检查核心模型不存在缺失描述的字段，并防止 `config_path` 等兼容说明与实际能力漂移。

| 契约 | 生产者 | 主要消费者 | 用途 |
|---|---|---|---|
| `dataset-version.schema.json` | 外部平台数据服务 | 外部后端、数据工程、DSNNML 接入适配 | 约束平台长期保存的不可变数据集版本；不含运行时本地路径 |
| `dataset-contract-catalog.schema.json` / `dataset-contracts.json` | DSNNML 算法团队 | 外部后端、前端、数据工程、测试 | 发布当前19类文件用途的规则；图像基准仅文件预检，五类POD通用校验仅单文件，不证明整单准入 |
| `dataset-validation-report.schema.json` | `POST /datasets/validate` | 外部后端、数据工程、测试 | 固化校验器版本、时间、实际文件摘要、分类 findings、观察形状和汇总；示例位于 `examples/` |
| `model-card.schema.json` | `ModelReportGenerator` | 后端模型登记、前端详情页 | 描述模型身份、结构、训练、评估和产物 |
| `training-event.schema.json` | `TrainingLogger` | 后端日志采集、前端训练进度 | 约束 `events.jsonl` 每一行的公共字段及事件必需字段 |
| `stage-manifest.schema.json` | `StageManifestStore` | 后端任务恢复、阶段详情、运维审计 | 描述节点执行状态、输入、产物和缓存信息 |
| `node-execution-envelope.schema.json` | `NodeRunnerRegistry` | 算法执行器、后端只读审计 | 描述可重新派发的节点身份、端口、参数、输入引用和指纹；不包含本地运行时对象 |
| `node-execution-request.schema.json` | `DefaultJobRunner`/`NodeProcessExecutor` | 算法任务调度器、算法工作进程 | 在执行信封外增加请求 ID、Run、已物化工作目录和设备；不携带可执行代码 |
| `remote-node-task.schema.json` | DSNNML 远程派发器（R4.1 账本、R4.2 传输） | DSNNML R4.3 Worker | 版本化远程 attempt、幂等键、租约、资源需求和远程输出前缀 |
| `remote-node-status.schema.json` | DSNNML Worker/派发器（R2 Loopback、R4.1/R4.2 重放、R4.3 本地回执已验证） | DSNNML 节点调度器 | 递增状态、租约、稳定错误和带摘要的远程结果 |
| `remote-node-cancel.schema.json` | DSNNML 节点调度器 | DSNNML R4.3 Worker/派发器 | attempt 级幂等取消命令与确认 |
| `remote-worker-grants.schema.json` | DSNNML 部署侧 | R4.4 私有 mTLS 控制面 | SPIFFE Worker 池、能力/资源上限、证书双指纹轮换窗口和指标观察者身份 |
| `remote-worker-isolation.schema.json` | DSNNML 部署/编排侧 | R4.4 安全恢复协调器 | 证明旧 Worker 已退出、驱逐、主机隔离或证书撤销；不是用户请求 |
| `remote-isolation-adapter-config.schema.json` | DSNNML 部署侧 | R4.4 安全恢复协调器 | 声明无 shell 的隔离查询命令、Worker 占位符和超时上限 |
| `remote-isolation-adapter-response.schema.json` | 部署隔离查询程序 | R4.4 安全恢复协调器 | 返回严格绑定 Worker 的未隔离结果或可审计隔离证据 |
| `docker-worker-isolation-config.schema.json` | Ubuntu/Docker 宿主机运维 | `dsnnml-docker-isolation` | 限定 Docker 绝对路径、受保护标签、Worker ID 标签和停止/命令超时；不是容器内配置 |
| `deployment-preflight-config.schema.json` | Ubuntu/Docker 部署运维 | `dsnnml-deployment-preflight` | 声明 Docker/Compose、隔离配置、集成网络、运行 UID/GID 和本地数据目录 |
| `deployment-preflight-report.schema.json` | `dsnnml-deployment-preflight` | 算法、运维、测试 | 当前v3.0、Python3.8：固化11项只读检查，区分原生Linux生产预检与WSL非生产预验证；明确remote未注册且D5/D6仍待目标环境。旧1.1/2.0回执仅作历史，不自动获当前资格 |
| `remote-fault-gate-report.schema.json` | `dsnnml-remote-fault-gate` | 算法测试、部署运维 | 固化本地 D1–D4 断网、隔离、错误证据和控制面重启演练结果；明确 D5/D6 仍待目标环境 |
| `remote-production-evidence-record.schema.json` | `dsnnml-remote-evidence-record` | 算法、部署运维、测试 | 固化单份目标机证据的环境、代码版本、场景、种类、时间、工具来源、观察值和附件摘要；禁止 remote 已注册的记录 |
| `remote-production-evidence-plan.schema.json` | 部署运维与算法复核人 | `dsnnml-remote-evidence-manifest` | 记录目标环境、代码版本、职责分离和三个场景的实际时间窗；不允许手填场景结论或哈希 |
| `remote-production-evidence.schema.json` | `dsnnml-remote-evidence-manifest` 或 `dsnnml-remote-production-review` | `dsnnml-remote-production-gate` | v1.1 自动汇总目标隔离、D5/D6 的 13 份严格记录，推导结论并绑定预检、D1–D4 报告与双人复核 |
| `remote-production-gate-report.schema.json` | `dsnnml-remote-production-gate` 或 `dsnnml-remote-production-review` | 算法、部署运维、测试 | 固化原生 Ubuntu 生产预检、D1–D6 和目标隔离的统一失败关闭结论；不会注册 remote |

## 兼容规则

- JSON Schema 采用 Draft 2020-12。
- `dataset-version.schema.json` 描述平台长期业务记录，其中 `artifact.object_uri` 由平台保存；
  生产单仍使用 ArtifactRef 的运行时 `uri`（本地或维护者已批准并物化的固定S3引用）。两者不得混用。当前19个 `contract_id` 及文件
  内容规则以 `dataset-contracts.json` 为准，完整解释和数据库建议见
  [数据集与数据库对接规范](../design/数据集与数据库对接规范.md)。
- 运行时可通过 `GET /capabilities/dataset-contracts` 读取同一目录，并在平台完成本地只读物化后
  调用 `POST /datasets/validate`。后者返回符合 `dataset-validation-report.schema.json` 的报告，
  不改变 DatasetVersion 或任何数据库状态。
- 目录的运行副本位于 `dsnnml/domain/dataset-contracts.json` 并随 wheel 分发，接口不依赖源码
  仓库路径。修改本目录的公开目录时须同步该副本；自动测试逐项校验两者相同。
- 数据预检的 `valid=true` 仅表示已执行检查没有阻塞项。提交生产前须带实际窗口、切分、拓扑或
  阶次参数；`TRAINING_WINDOW_NOT_PROVIDED` / `TRAINING_ORDER_NOT_PROVIDED` 表示相应训练适配
  尚未检查，不能作为该配方适配通过的证明。请求缺少有效制品 ID/URI 时返回 HTTP 422。
- `window-anomaly-v1` 明确分开正常训练、正常校准与带标签测试窗口。
  `DATASET_ANOMALY_SEMANTICS_UNVERIFIED` 告警表示数组校验无法证明正常性、来源独立性和无泄漏；
  平台须保存数据方审查证据，不能把 `valid=true` 当成这些条件已经验证。
- 0.1.4 新增 `grid-supervised-v1`：六个预切分网格/监督目标数组，输入为 NCHW，目标为 N×K。
  NPZ 必须精确包含六个唯一 NPY 成员，支持 1.0/2.0 头部，未压缩合计上限 256 MiB；
  头部/负载一致性在分配前检查，禁止 object、非有限数和 float32 溢出。这不是训练 RSS 上限。
  集合独立性、网格朝向与监督目标含义由数据方审核，不能仅靠文件结构预检证明。
- 0.1.3 不新增数据格式：异常 NPZ 预检/训练使用本地临时磁盘与内存映射，四个必需成员不能重复。
  现有 float32 生产链路预检拒绝有限 float64 转换后溢出的值；`continuous-lti-v1` 保留 float64
  范围。旧校验报告不能代替当前配方、当前校验器的预检，输入文件及外部数据库均不被修改。
- 模型卡、训练事件和阶段清单允许额外字段；新增可选字段属于向后兼容变更。执行信封和执行
  请求是工作进程调度输入，v1 拒绝未知顶层字段；增加字段时必须升级版本并同步生产者和消费者。
- 删除必需字段、修改字段类型或收窄枚举属于破坏性变更，应升级业务
  `schema_version`，同步后端和前端，并更新契约测试。
- `remote-node-*`、`remote-worker-grants`、`remote-worker-isolation`、`remote-isolation-adapter-*` 和
  `docker-worker-isolation-config`、`remote-production-evidence-record`、`remote-production-evidence-plan` 和 `remote-production-evidence`
  都是算法服务内部协议，
  不是平台业务后端或前端接口。R0-R4.3 及 R4.4 mTLS、指标、安全恢复和单调度器容量门禁已完成，
  但没有注册 production remote；平台后端不得构造这些消息、提交隔离证据或直接调用 Worker。
  远程任务的本地路径必须在派发前改写为非 `file:` URI，输入和输出产物必须携带 SHA-256。
- `events.jsonl` 是一行一个 JSON 对象，校验对象本身，不校验整份文件。
- `run_start` 可携带 `resumed_from_epoch/resume_status/resume_source_job_id`；
  `resumed_from_epoch>0` 表示当前 Run 已从来源 Run 的完整性校验断点继续。
  当前 LSTM、GNN 和 FieldSurrogate 生产路径会写入这些字段；FieldSurrogate 还恢复
  DataLoader/Torch 随机状态，但这些内部张量不属于前端文件契约。
- 成功运行以 `run_end` 收尾；协作式取消以 `run_canceled` 收尾，并提供
  `reason/safe_point`。消费者必须把 `canceling` 与终态 `canceled` 区分。
- 阶段清单的指标、产物、完整性和缓存诊断是状态相关扩展；公共最小契约只要求所有写入
  路径都能稳定提供的字段。
- `output_artifacts` 是可选的图输出端口到 `ArtifactRef` 映射；旧清单可缺失。其 `uri` 可在
  跨 Run 物化时变化，消费者应以 `artifact_id/checksum/version` 判断内容身份，不把本地路径
  当成稳定业务主键。显式 GNN 的 `predicted_coefficients` 当前使用版本 `2.0`，表示该检查点
  已包含 Decoder 重建所需的 GNN 与 POD 状态；消费者不得自行解析其 Torch 内部结构。
- `execution_envelope` 是阶段清单中的可选 v1 快照；旧清单和直接调用可为 `null`。算法执行器可
  按 `node-execution-envelope.schema.json` 反序列化并校验，外部后端只保存、传递和审计，不得
  改写算法参数。信封不代表生产就绪，也不承担对象存储下载、工作目录或设备资源分配。
- `execution_request_id` 关联算法服务内部的节点派发请求。执行请求中的 `workspace_uri` 必须由
  算法调度器指向已物化的本地目录；工作进程不会下载远程 URI。外部后端不应执行、修改或自行
  构造该请求，当前协议只调用算法服务自身注册的 Runner。
- `execution_runtime` 是阶段清单的安全审计摘要，仅包含 `run_id/device/executor`；不得把请求中的
  `workspace_uri` 复制到阶段清单或外部接口。`executor=node_process` 当前用于独立
  POD/DMD/Krylov/BT、固定 `FieldSurrogate`、显式 POD→GNN→Decoder 的全部三个节点，以及完整
  图原生 LSTM/PINN、独立 RBF 和 Transformer 离线窗口异常检测；旧 YAML/旧组合兼容路径仍为 `inline`。
- `process_termination` 是节点进程强制取消、硬超时或异常清理时的可选审计证据，结构与任务
  详情同名字段一致；消费者应在 `tree_termination_succeeded=false` 或
  `process_terminated=false` 时告警，并兼容正常完成、协作取消和旧清单没有该字段。
- `cache_origin` 是跨 Run 恢复的可选来源证据；当前包含来源类型、`source_job_id`、来源执行
  指纹和导入时间。消费者必须容忍旧清单没有该字段。
- 阶段清单状态允许 `canceled`；被取消阶段不可作为缓存复用。
- HTTP 模型卡、ONNX 和 bundle 下载只对 succeeded Run 开放。任务目录中的 `_incomplete/` 是内部隔离区，
  不属于公开文件契约，也不得被资产登记或发布流程扫描。
- `artifact_quarantine.complete=false` 表示隔离过程或清单持久化不完整；可选
  `manifest_error` 供任务详情和运维审计展示，但不改变 succeeded-only 下载规则。

## 离线降维/ROM bundle v1

纯 POD/DMD 生产单交付 `reduction_bundle.zip`，ZIP 根目录固定包含：

| 文件 | 说明 |
|---|---|
| `manifest.json` | bundle 类型、组件、框架版本及内部文件 SHA-256 |
| `reducer.pt` | 配置、变量、拟合报告和 reducer `state_dict`；DMD 可包含复数张量 |
| `report.json` | 数据版本引用、时间切分、拟合诊断、留出集汇总和逐变量指标 |

bundle 是离线分析/重构资产，不等同于 ONNX 或 FMU。平台后端登记时应保存整个 ZIP 的对象摘要，
并可校验清单中的内部摘要；前端按模型卡的 `delivery_type` 决定下载入口。

Krylov/BT 使用 `bundle_type=state_space_rom`，ZIP 根目录固定包含
`manifest.json/rom.pt/rom_matrices.npz/report.json`。其中 `rom_matrices.npz` 提供降阶后的
`A/B/C/D`，方便非 Python 工程工具读取；`rom.pt` 用于算法侧受控恢复。平台不得仅凭 ZIP
扩展名推断部署能力。

POD+LSTM+RBF 时序场代理使用一个 NPZ 数据对象，固定数组为
`conditions/coarse_fields/dense_fields/coarse_coords/dense_coords`。算法运行时只接受本地
不可变文件并禁止 pickle；原始时序先切分再造窗，最终通过 `/model` 交付有状态 ONNX step
模型，不使用离线 `/bundle`。

显式 POD→GNN→POD Decoder 场代理也使用一个本地不可变 NPZ，但数组固定为二维有限数值
`conditions/fields`。同一 ArtifactRef 必须分别绑定 `pod.snapshots` 与
`network.conditions`，算法服务要求两者解析到同一路径，以保证逐行监督关系。列数分别匹配
模型图中的条件变量数和 `n_rings × n_sectors × n_vars`；该形状不再读取 `config_path`。

## 交付能力对象

图校验、生产单响应和成功任务的 `model_contract` 使用同一组字段：

| 字段 | 语义 |
|---|---|
| `delivery_type` | `realtime_model`、`spatial_reconstruction_operator`、`offline_anomaly_detector`、`grid_regression_model`、`offline_reduction_bundle` 或 `offline_rom_bundle` |
| `primary_format` | 当前执行形状的主交付格式 |
| `downloadable_formats` | Runner 契约允许生成的格式 |
| `deployable_formats` | 可由对应推理运行时加载的格式；实时适用范围另看交付类型和 notes |
| `readiness_checks` | 兼容性/时延检查；不是文件格式 |
| `planned_formats` | 尚未实现的规划格式 |
| `requested_format` | 当前生产单显式要求的格式；可为空 |
| `available_formats` | 运行结束后实际存在的交付文件 |
| `primary_artifact_ready` | 主交付文件是否实际存在 |

`fmu_emulation` 是以 ONNX 驱动的 FMI 生命周期模拟检查，不产生 `.fmu`。
CNN、JointTemporalField、SAC 的无状态路径另提供真实 FMU 打包：可选依赖可用时由图能力声明，
显式请求且成功生成后出现在 `available_formats`，可通过 `/jobs/{id}/fmu` 下载。
FMU 下载不代表目标宿主或生产发布已获批准；其余路径不能把模拟检查当作真实包。

`offline_anomaly_detector` 的 ONNX 接口为 `windows (B,T*C) → anomaly_results (B,2)`：
完整物理值窗口按时间优先、传感器次序展平，输出两列为标准化重构 MSE 与 0/1 标志。
模型卡通过 `architecture=TransformerAnomalyDetector` 声明检测评估，`evaluation.summary`
保存 ROC-AUC、F1、precision、recall 和实际测试误报率，`per_variable` 为空；不填伪造的回归指标。
归一化只拟合训练集，阈值只拟合正常校准集；支持完整 epoch 恢复，不承诺 FMU 或因果实时。接入步骤见
[Transformer 异常检测接入指南](../design/Transformer异常检测接入指南.md)。

`grid_regression_model` 的 ONNX 为 `grids (B,C*H*W) → predictions (B,K)`，输入按 NCHW
C-order 展平，W 最快；输入归一化和目标反归一化均内嵌。模型卡保存三集合样本数、
`best_epoch`、训练统计来源及独立测试逐目标回归指标。0.1.5 起 CNN 的
`training.resume_supported=true`，并报告 `resumed_from_epoch/resume_status/resume_source_job_id`。
完整 epoch 状态进入内部恢复索引；交付的最终权重仍是 `resume_supported=false` 的推理快照。详见
[CNN 规则网格回归接入指南](../design/CNN规则网格回归接入指南.md)。

## 验收结果

`acceptance-result.schema.json` 仅定义 v2 显式规则的逐项判定结果。
结果固定为 `criteria_version=v2`、`schema_version=2.0`，逐项携带可空的
`sample_count/dataset_version`，顶层增加可选指标告警清单。成功运行的
`GET /jobs/{id}` 同时返回顶层 `acceptance_status`、`acceptance` 和摘要中的同一结果，
`card.json.acceptance` 保存可复算快照。运行成功与验收通过相互独立：`failed/error` 不改变
Job 的 `succeeded` 终态，但 `publishable=false`，外部平台不得登记或发布该模型；省略规则或 `[]` 返回
`not_requested`，同样不能作为自动发布依据。非空 v2 数组至少要求一个必选端到端指标；物理量规则的
单位在订单提交时与 ArtifactRef `metadata.variable_units` 校验，可选项失败只告警。
检测指标 `roc_auc/f1/precision/recall` 的比较方向为 `gte`，`false_positive_rate` 为 `lte`，
全部只支持 `scope=end_to_end, unit=1`。分数不表示概率，`threshold_quantile=0.99` 也不承诺
未来业务数据的误报率为 1%。

## 验证

`tests/contracts/test_file_contracts.py` 通过生产对象生成器及微型夹具检查文件合同，使用已有
`jsonschema` 的 `Draft202012Validator`，不再维护遗漏关键字的简化校验器。引用仅解析本目录
注册的Schema，不从网络获取；缺少格式实现或引用无法解析时明确失败，不能静默算通过。
这不是训练、远端存储或生产资格验收。

日期时间/URI格式另需[测试专用固定依赖](../tests/contracts/requirements-format-py38.txt)。
2026-12-02已获准在独立目录准备两个纯Python wheel，经PyPI发布元数据与SHA-256核对，
仅测试启动时加载；未安装到`.venv38`/Linux环境，未修改生产锁或旧两包。
`rfc3339-validator==0.1.4`复用现有`six==1.17.0`，`rfc3986-validator==0.1.1`无附加依赖；
缺包先准备，不用跳过格式断言。格式合法也不授予URI读取、提交或恢复权限。

维护者可在获准联网后，用已核对的Python3.8.20下载到**新的测试专用目录**（不安装）：

```powershell
.\.venv38\Scripts\python.exe -B -m pip download --only-binary=:all: --no-deps --require-hashes --index-url https://pypi.org/simple -r tests/contracts/requirements-format-py38.txt --dest .artifact-work/schema-format-wheels-new
```

核验固定摘要后，在测试进程内将两份wheel的绝对路径放入`sys.path`，再导入`pytest/jsonschema`；
不要修改全局`PYTHONPATH`、生产依赖锁或将该目录加入服务启动路径。本批可复现的独立启动记录
为`.artifact-work/check-d46-full-20261202.py`，原始wheel和来源记录保存在
`.artifact-work/schema-format-py38-20261202/`；这些本机证据不是已交付的运行依赖包。

## Python 3.8 wheelhouse 清单

**2026-12-04现行合同为基础`3.0`、原扩展`3.1`、显式S3扩展`3.2`，均为CPython3.8/cp38。** 基础47包、grpc＋optuna为59包不变；显式S3新增5项固定依赖，S3与FMU混用拒绝、FMU仍暂缓。准备与校验必须选择相同功能并持有独立批准的清单摘要，Schema有效或合成测试通过不等于批准安装。下方1.0/1.1为历史说明，禁止仅改旧清单版本号绕过门禁。实际范围见[S3离线配置](../deployment/docker/SPLIT_DELIVERY.md#s3离线配置合同d1182026-12-04未制作交付包)。

新增`python-wheelhouse-profiles-manifest.schema.json`对应显式可选功能的v1.1；原v1.0文件和47包约束不变。v1.1增加`inputs.features`（grpc/fmu/optuna的规范化非空集合）与`inputs.feature_locks`（固定逻辑路径和SHA256），完整文件集合按基础与所选锁合并重算，拒绝版本覆盖。调用方必须独立指定同一组功能，工具不信任清单自报选择。Schema只约束结构；锁/文件摘要、依赖版本/marker/extras、RECORD及批准来源由工具与维护流程分别验证。离线shell和Docker已接同一显式选择及固定锁安装，所有安装禁止重新解析依赖；命令编排已验不等于实际安装或生产批准。示例见[部署说明](../deployment/docker/README.md#可选运行包的准备与只读校验工具已接通非安装说明)。

`python-wheelhouse-manifest.schema.json` 是算法服务部署供应链的内部交付契约，不是外部后端或前端 API。生产者为 `dsnnml-prepare-wheelhouse`，消费者为算法项目维护人员和部署运维。v1.0 固定 CPython 3.8/Linux x86_64 CPU 基线的 47 个 wheel，包含锁文件逻辑身份及摘要、构建工具与 CPU PyTorch 身份、逐文件大小/SHA-256 和整包摘要。清单不保存执行机绝对路径、下载源 URL、账号或令牌；`complete=true` 只表示 wheel 集合和哈希已经通过工具校验，不表示镜像已获生产审批，也不改变 remote executor 的未注册状态。

离线镜像构建还需要单独审批 `wheelhouse-manifest.json` 文件自身的 SHA-256。`scripts/verify_wheelhouse_bootstrap.py` 在执行第三方 wheel 代码前仅用 Python 3.8 标准库核验该审批摘要、目标平台、锁文件、固定工具/PyTorch 身份、47 个文件闭包及哈希；随后 `dsnnml-verify-wheelhouse` 再校验 wheel 名称、版本和目标标签。这两层属于算法项目镜像供应链门禁，不要求外部后端或前端消费该清单。

## CNN自定义有限HPO（B4-CNN-4a）

搜索请求的同源Schema由 `GET /capabilities/components` 中CNN的 `parameter_schema.properties.hpo` 提供。
自定义模式可固定定义调参，或提交 `search_space.component_definition` 完整已校验定义列表；
列表元素复用 `cnn-component-definition.schema.json`，身份冲突/实际参数量等跨字段规则以图预检为准。
字段、推荐值、恢复/选优及团队分工见[HPO接入指南](../design/CNN自定义架构HPO接入指南.md)。
