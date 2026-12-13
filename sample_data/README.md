# DSNNML 当前合成样例与接入数据

## 本地 CPU / CUDA 验收（2026-12-13）

先运行 `python -B -m scripts.prepare_sample_data --check`，仅检查仓库的 17 份生产模板与 4 份独立数据预检，不执行训练。用 `--output-dir <全新目录>` 在**算法服务所在主机**准备 19 份订单及 5 份数据预检。旧 JSON 的绝对地址不可直接跨机器提交。下表为本机 Python 3.8 的本地文件订单，**不是 MinIO 准入表**。

| 订单 | Linux CPU | CUDA 训练 |
|---|---|---|
| LSTM、CNN 1D/2D/3D、显式 POD→GNN→PODDecoder、FieldSurrogate、同网格时序、JointTemporalField、Transformer、预置 SAC 普通策略（10 张） | 通过 | RTX 3060 Laptop，cuda:0 通过 |
| ResNet-18（1 张，仅 Linux、本地 fresh/ONNX） | 新建和独立重训通过 | 单卡新建和独立重训通过；不支持失败续训 |
| 模态补偿、RBF、独立 POD/DMD/Krylov/BT、POD 投影及辨识（8 张） | 通过 | 预检和正式提交明确拒绝，不是 GPU 训练成功 |
| 来源依赖的冻结 CNN→LSTM（1D/2D/3D，另计） | 批次恢复模板通过 | CNN 特征在 CPU 提取，LSTM 单卡训练通过；须将批次间隔明确设为 0 |

**可重复的双端回归**：在仓库根目录分别使用 Linux Python 3.8 CPU、CUDA 测试环境（含 pytest、jsonschema），各运行一次。两次均会在 pytest 临时目录内训练并下载制品，不是只读检查。命令中的环境变量只作用于本次进程。请在可运行 CUDA 的环境中把 `cuda:0` 换成所需逻辑编号，不能用 `gpu` 或空字符串代替。

```bash
env -u DSNNML_TEST_CUDA python -B -m pytest -q -p no:cacheprovider \
  tests/deployment/test_sample_data_pack_cpu.py tests/deployment/test_image_sample_cpu.py
DSNNML_TEST_CUDA=cuda:0 python -B -m pytest -q -p no:cacheprovider \
  tests/deployment/test_sample_data_pack_cpu.py tests/deployment/test_image_sample_cpu.py
```

每端 22 项：19 张订单 + 3 种组合。CUDA 端 11 张订单和 3 种组合实际运行，另 8 张验证明确拒绝；可用显卡缺失不能视为通过。组合样例另验正数批次间隔在 CUDA 下被拒绝，不改原文件。服务始终按订单的 `device` 执行，不读取此测试开关。

**另验推理**：在[独立 GPU 推理环境](../dsnnml/inference/README.md)中执行以下命令（小显存主机可逐文件串行执行）。训练卡开关和推理卡开关互不替代。测试将 HTTP 下载的 ONNX 与 CPU 参考结果对照并打印首次真实算子；bundle 仅检查包与清单，不计作 ONNX CUDA 验收。服务交付前回读仍用 CPU。

```bash
DSNNML_TEST_CUDA=cuda:0 DSNNML_TEST_ORT_CUDA=cuda:0 python -B -m pytest -q -s -p no:cacheprovider \
  tests/inference/test_engine.py tests/deployment/test_image_sample_cpu.py tests/deployment/test_sample_data_pack_cpu.py
```

在应用源码目录用同一套验证命令对比两端（会实际运行，需当前源码）。示例使用 Bash；请选择带 CUDA 的 Python 3.8 环境。CPU 环境只执行 cpu；Windows 的项目环境为 CPU 构建，图像分类需 Linux。

```bash
set -e
for d in cpu cuda:0; do
  for kind in lstm field field_surrogate anomaly cnn same_grid_temporal joint_temporal sac_simulation; do
    python -B -m "scripts.verify_minimal_${kind}_dataset" --device "$d"
  done
  for dim in 1 3; do
    python -B -m scripts.verify_minimal_cnn_dataset --device "$d" \
      --request "examples/cnn_nd/conv${dim}d/production_order.json"
  done
done
python -B -m scripts.verify_minimal_reduction_rom_datasets
python -B -m scripts.verify_minimal_rbf_dataset
```

完整 CPU 订单与来源链另见 `tests/deployment/test_sample_data_pack_cpu.py` 和 `test_image_sample_cpu.py`，需要开发测试依赖。验证器识别仓库内的本地模板，按原摘要校验同目录文件后仅在内存重定位；外部订单仍须提供服务可见 URI。ONNX 回读使用 CPU；可运行不等于业务精度达标。

**版本边界**：本批使用 0.1.17 环境和当前工作区源码。已封存的 20261213.2 ZIP 未重打包，包内仍不支持图像分类或冻结 CNN→LSTM 的 GPU 训练，也不含本次预检、路径、同网格指标和 SAC 命令修复。原包先使用准备器输出的新请求，勿将旧验证器报错直接判为训练失败。见[设备选择](../dsnnml/service/README.md#41-计算设备目录-v10)、[基准实测](../benchmark/README.md)。下方带日期记录保留各自版本结论。

**0.1.17 动态 MinIO**：[三份订单与操作说明](../design/MinIO训练与交付闭环.md)。`minio/` 模板复用原始 Parquet/NPZ，无重复数据。必须替换上传返回的 versionId 和本次幂等键，不包含凭据。CPU 默认，GPU 显式设置 cuda:0。

2026-12-03使用顺序：Python3.8.20环境下先只读`prepare_sample_data --check`，再以`--output-dir`准备尚不存在的新目录；不要执行旧生成器默认写回仓库的命令，也不要直接提交含旧绝对URI的模板。完整订单先通过`/production-orders/validate`的`valid`和`submission_ready`，确认执行后再提交。下面带日期的回执与MinIO快照是各自候选的历史证据，不代表本轮训练或目标环境资格；Linux TPE暂停、WIN01待审、FMU暂缓，现行工作以[当前队列](../design/当前推进计划-20261124.md)为准。

2026-12-04路径补充：当前`python -B -m scripts.prepare_sample_data --output-dir <新目录>`已验证Windows/Linux超长目录准备及再次搬迁，输出仍为19生产请求＋5仅预检；URI不包含Windows扩展路径前缀，原数据字节不变，已有目录拒绝覆盖。这是文件准备/只读校验资格，不是Windows长路径训练、恢复或全部旧生成器资格，不会更新旧离线两包或MinIO快照。记录见[本批审查](../design/阶段收敛与Git审查清单-20261128.md)。

2026-12-04 D116现行补充：精确v5～v8当前限定接通，均默认关闭、须维护者批准配置。派生POD五类共享配方复用D114旧20窗口，当前候选补五个代表性真实场景及受影响CPU/HTTP，恢复不训练/拟合POD/导出。自动选阶样例请求null/0.99、本次实际3阶，不能推广为通用阶数。本目录数值/模板未改，不打包；无凭据配置和调用说明见[存储方案](../design/对象存储接入方案与开发计划.md#当前派生pod输出准入d1162026-12-04)。下方旧日期化状态仅代表当时身份。

2026-12-04 D114：派生POD＋保存GNN五类共享配方已在保留D101候选完成四类真实恢复窗口，共20项；含自动选阶，原定义与实际拟合配置分别保留，所有恢复0epoch。原样例数值/模板未改、不打包；主v7/v8仍关闭，下一当前源码差异回归及准入，见[存储方案](../design/对象存储接入方案与开发计划.md#派生pod五配方真实恢复矩阵d1142026-12-04)。

2026-12-04 D113：既有共享配方在保留D97候选完成保存GNN的SAGE单变量、GAT无PINN、GAT固定PINN、SAGE双变量四类×四个真实MinIO窗口，共16项。每项根模型1epoch、恢复0epoch，远端ONNX与原检查点batch1/2/4一致；本目录数值/模板未改，不打包。主v7/v8仍关闭，下一派生POD真实窗口和各自当前资格，见[存储方案](../design/对象存储接入方案与开发计划.md#保存gnn四配方真实恢复矩阵d1132026-12-04)。

2026-12-04 D112现行补充：当前源码精确v6“预置/自定义冻结CNN＋保存LSTM组件定义”已接通，仍默认关闭、须维护者批准配置；保存定义不是继承已训练权重。复用D111完整矩阵，只补当前候选四个代表性真实窗口，恢复不训练。普通HTTP回归同时守住v5/v6、默认本地及v7/v8关闭；不改本目录样例数值/模板，不重新打包。下方D111及更早记录保留当时状态，见[当前接入方案](../design/对象存储接入方案与开发计划.md)。

2026-12-04 D111：共享合成配方已在保留D93候选完成四类CNN来源＋保存LSTM的回复丢失、准备失败、单次服务退出和连续三代真实MinIO验收，共16项。每项来源/组合各1epoch，恢复0epoch；本目录数值/模板未改、未打包。主v6仍关闭，下一当前差异回归与独立候选准入；见[存储方案](../design/对象存储接入方案与开发计划.md)。

2026-12-04真实存储补充（D108～D110）：保留D89候选已完成三维度四窗口12项；D110核对后续源码差异，新候选补1D准备失败、2D连续三代、3D回复丢失及受影响CPU/HTTP检查后，主源码接通精确v5“自定义CNN→预置LSTM”，仍默认关闭、须维护者显式配置，v6～v8保持关闭。每项真实场景来源和组合各1epoch，恢复不训练；只写新测试目录/前缀，不改本目录数值/模板、不重打包。旧两包不包含本次新资格。详细范围见[存储方案](../design/对象存储接入方案与开发计划.md)。

模型效果基准统一放在根目录 [benchmark](../benchmark/README.md)，另见[落地计划与 ETTh1 准备命令](../design/模型效果基准落地.md)。第三方数据及转换副本不并入最小冒烟包，也不覆盖本目录样例。

**图像交付补验（2026-11-29，D-10）**：新增合成样例已完成单轮Linux CPU及HTTP交付；模型下载摘要、batch1/2/4及100行留出指标重算一致。仅证明链路，不是CIFAR效果验收；原样例数据不改，不打包。详见[样例范围](minimal_image_classifier/README.md#当前验收范围2026-11-29)。下面D-09“不训练”仍指准备工具那一批，不代表此补验未执行。

**历史样例增量（2026-11-29）**：新增[ResNet18合成图像](minimal_image_classifier/README.md)，不含CIFAR原图或权重；仅Linux/CPU/fresh/local/ONNX，文件预检与训练参数分离。仓库现在有17份生产模板，准备器生成19份生产请求及5份仅数据预检请求。旧MinIO快照和离线两包仍是原版本，不自动包含新样例；本次不上传、训练或重新打包。下方各历史日期的数量和资格保留原含义，最新开发范围见[当前队列](../design/当前推进计划-20261124.md)。

最新真实场输出补验（2026-11-27）：复用固定FieldSurrogate与显式SAGE＋固定场PINN两套原样例，各生成一个全新测试副本、一轮CPU。真实MinIO元数据提交后撤权/丢失回执，换新权限经独立HTTP仅发布恢复通过，原数据不可用时不重训；共新增8个固定版本39,633字节，原297条历史版本保持。本目录数据/请求未改、不上传训练源、不增加重复数据包或打包。真实场准备失败、GAT/双变量真实存储、GPU及生产仍未验；详细边界与命令见[输出方案](../design/对象存储接入方案与开发计划.md)。以下各片“未真实MinIO”按当时证据范围保留。

显式场图输出（2026-11-27）：复用[minimal_field_chain](minimal_field_chain/README.md)原数值数据和含固定场PINN的配方，独立v2维护者配置选择GNNTopologyModel后可限定CPU/fresh/ONNX四角色交付，默认关闭。SAGE/GAT有无固定场PINN及无PINN多变量微型场、batch=1/2/4与原检查点已核对；准备失败和连续发布失败只交付原文件，原数据不可用时不重训。环/扇区索引不当作物理坐标。当前为模拟SDK/合成HTTPS CPU/HTTP资格，不是场图真实MinIO、GPU或生产批准；没有修改本目录数值文件、增加重复数据包或重打包。

固定FieldSurrogate输出（2026-11-27）：复用[minimal_field_surrogate](minimal_field_surrogate/README.md)原NPZ和请求，CPU/fresh/ONNX、独立v2维护者配置。已验模拟输出、三代仅发布恢复、准备失败、预算拒绝及固定S3输入联用；元数据固定原网格/变量顺序，不在恢复时补生成。显式[minimal_field_chain](minimal_field_chain/README.md)是另一组合，须使用上段独立配置与内容合同；没有新增数值数据副本或打包。详见[输出方案](../design/对象存储接入方案与开发计划.md)。

自定义单LSTM输出（2026-11-27）：已限定完成CPU/fresh/ONNX的模拟存储CPU/HTTP验收。复用[minimal_lstm_blackbox](minimal_lstm_blackbox/README.md)的数据和变量，按[输出方案](../design/对象存储接入方案与开发计划.md)示例取得并绑定规范化组件定义，不能同时保留hidden_dims/dropout。发布失败仅补发布，不改卡/重导出；合法候选/PINN仍本地交付。未新增数据副本或打包，真实MinIO证据仍只属于预置路径，自定义输入S3/GPU/生产不由此开放。

最新真实准备恢复补验（2026-11-27）：沿用测试生成的微型LSTM数据，新前缀独立验收已通过，不上传或改写本目录样例。真实MinIO仅新增模型、卡、清单3个固定版本；检查点仍只在本地。原输入不可访问时仅发布成功、活动拥有者/缺失原模型拒绝均有证据。命令和副作用见[输出方案](../design/对象存储接入方案与开发计划.md)，不需要复制样例或重新打包。以下上一片“未真实MinIO准备恢复”指当时证据范围。

准备恢复收尾（2026-11-27）：沿用现有数据，不新增重复数据包或伪造恢复凭据。已补只读`POST /jobs/{id}/retry/validate`与新Run活动/排队`cancel`示例，见[准备失败合同](../design/STOR04准备失败恢复合同.md)。预检eligible=false不授执行资格；取消保留原产物/部分对象，不能自动fresh/retrain。Windows/Linux真实延后停止和返回凭据提交失败已检查；本片未训练、未上传真实MinIO，也未重新打包。前片最小CPU资格保持原证据范围。

**2026-11-27输出测试说明：**现有[minimal_lstm_blackbox](minimal_lstm_blackbox/README.md)可作为限定输出测试的数据来源，不需要复制另一份训练数据或打包。对象存储输出需维护者独立配置，仅预置独立LSTM/CPU/fresh/ONNX；生产单不携带输出密钥或桶参数。模拟验收之后，已用测试内生成的微型数据完成真实隔离MinIO发布及失败retry；现有样例数据未修改或上传，检查点不上传。retry只发布原模型/卡/清单，不能以新Run缺少本地ONNX为由自动重训或重导出。另已补准备记录、交接门禁及准备失败/取消收尾：准备失败来源已接通限定新Run仅发布恢复，但须有当时固定草稿、未消费门禁、独立失败结算及当前停止/原文件/结果重验；缺失证据仍拒绝。此片新增验收使用合成传输及最小CPU/HTTP，不冒充真实MinIO准备恢复资格；调用示例和拒绝边界见[准备失败合同](../design/STOR04准备失败恢复合同.md)。配置、命令和调用示例见[输出接入说明](../design/对象存储接入方案与开发计划.md)。下方输入、历史上传和旧包证据不自动赋予输出或生产资格。

**执行环境（2026-11-26）：本页所有生成、检查、测试命令均在Python3.8.20下执行。** Windows显式用`.venv38/Scripts/python.exe`；3.12仅保留，不运行本页命令。此次只读核对仓库16份生产请求/4份预检请求，不改样例字节、不上传、不重打包；与下方历史完整准备包18/5是不同范围。

当前准入核对（2026-11-26）：现有CPU/S3路径及本轮来源保持断言已限定收尾，见[15行需求与验收边界](../design/S3严格恢复验收.md)。本次复用原样例字节，没有重新训练、上传或打包；合成TLS/内部检查与真实MinIO证据分别说明。模型发布事务、任意组合、GPU及生产资格不由该结论开放。

> **2026-11-25 运行时变更：**开发入口已回迁至 Python 3.8.20 / PyTorch 2.4.1，限定离线/受控环境与可信输入，不是联网生产安全基线。Windows/Linux本轮CPU兼容范围已验，旧Windows主环境已清理；GPU和更广恢复范围未复验。Windows使用 `.venv38`；S3依赖使用 `deployment/validation/requirements-s3-py38.txt`。本轮实测、待验与清理见[回迁记录](../design/Python38受控回迁与清理记录.md)。本文此前3.12和旧候选通过数均按历史保留，不自动继承到新运行时；旧两包不回写、不重打包。

## 已封存的MinIO快照入口（2026-11-26，非当前样例总数）

本轮已用`.venv38`重新检查并生成完整样例，发布到独立MinIO快照并逐版本回读核验；不训练、不覆盖旧快照。历史模型和来源资格不随样例迁移。

先看[本地/MinIO样例同步与请求说明](MINIO_SYNC.md)和[逐文件版本清单](MINIO_SAMPLE_BASELINE.json)。当前完整本地包位于 `.artifact-work/sample-data-current-20261126`，包含18份生产请求、5份仅预检请求，共107文件/301370字节；与MinIO专用快照逐版本下载核验一致，第二次检查0上传。历史验收桶其它目录不是当前镜像，不覆盖或删除。仓库原模板先经准备器重建本地路径再使用。

同步工具默认只读，显式发布只补缺失对象；不自动训练、不扩大S3模型准入。以下早期记录保留作溯源；其中“仅LSTM支持”“生产HTTP尚未直接接受S3”等旧描述不代表现状，以[S3当前指南](../design/S3生产输入接入指南.md)为准。同网格时序预置CPU组合的限定接线及真实MinIO/HTTP已通过，当前候选双平台验收状态、准备要求和四接口示例见[专题说明](../design/同网格时序S3接入验收-20261126.md)，不能由文件上传成功直接推导准入。

本地/S3完整POST对照在`.artifact-work/sample-post-examples-20261126/`，`index.json`列出18组；已核对只改数据URI和幂等键，不改数据摘要/业务版本/metadata或训练设置。MinIO连接配置位置、无密钥的LSTM服务配置候选及POST步骤均见[同步说明](MINIO_SYNC.md)。远端原JSON为本地包镜像，仍含本地URI，不能直接当S3订单。

18份生产请求＋5份仅预检请求不是23份可直接提交S3的请求。目录声明`training_executed=false`；CNN→LSTM需先有成功来源，JointTemporalField不能仅替换URI就获得S3准入。同网格时序已限定开放预置CPU组合，但仍须固定版本、维护者批准和显式准备，不能仅改URI。按[当前计划的模型分组](../design/当前推进计划-20261124.md)复用样例，精确复验结果见[S3严格恢复验收](../design/S3严格恢复验收.md)。本轮沿用原数据字节和模板，不复制或重打包；API预检、模型训练和GPU资格不由上传成功推导。

P2-C5a（2026-11-25）：[最小模态补偿](minimal_modal_compensation/README.md)原六行单NPZ已接入受控S3，CPU/fresh/ONNX和指定epoch严格恢复。复用现有样例，不复制数据或附送恢复凭据；请求/准备步骤与双平台、隔离MinIO证据见[S3指南](../design/S3生产输入接入指南.md)。原POD辨识/投影等限定资格保持。以下为逐批历史记录。

P2-C4c（2026-11-25）：固定基底PODIdentification已接通受控S3多轨迹输入，CPU/runtime_policy/bundle；保留训练/验收组互斥、重复轨迹、形状及数值前提检查。默认`minimal_pod_identification`仍是三个文件；[准备器](../examples/pod_identification_preflight/README.md)增加`--trajectories-per-role 2`生成五文件样例。真正提交会做最小二乘辨识，不更新基底、不使用epoch优化器；S3严格retry仅在直接完成阶段、数值状态及专用停止/逐代Run凭据有效时复用，失败不静默重新辨识、不借其它祖先。引用和HTTP例子见[S3指南](../design/S3生产输入接入指南.md)。

S3当前支持按模型分别验收，完整清单和HTTP示例见[接入指南](../design/S3生产输入接入指南.md)，不再仅限LSTM。准备器生成的`minimal_pod_projection`包含三份source/basis/trajectory NPZ，分别上传固定对象版本，维护者登记/准备后走生产预检和提交；保持完整metadata、业务版本与轨迹projection_sha256，仅替换三份URI。它使用CPU/runtime_policy/bundle，不训练或fresh；P2-C4b补齐S3严格完成阶段retry，来源损坏或缺少专用停止证明时拒绝，不自动重建。样例不附带恢复凭据，须由实际合成Run产生。其它模型不能照搬此策略；旧`s3_lstm_acceptance`仅代表“先物化再提交本地请求”的历史验收。以下02A及早期“HTTP未直接接受S3”均为前批记录。

2026-11-23对象存储补充：MinIO/S3验收复用现有 `minimal_lstm_blackbox`，不再复制一份相同数据。维护者入口、配置及已验/未验边界见[S3接入验收](../design/S3适配器与算法接入验收.md)。可先物化后走现有本地订单，但生产HTTP尚未直接接受S3引用；例子里的虚拟版本不得当已上传对象。以下离线两包记录保持原封存身份。

STOR-02A：同一维护者入口 `scripts.s3_lstm_acceptance` 已采用持久物化映射，验收报告新增映射文件路径/摘要、重建后复用及HTTP幂等结果；执行仍会新建最小1epoch合成任务。不会改写本目录数据、历史订单或两包，不能把 `materialized` 测试副本当新的数据集版本。

更新：2026-11-14。用于开发联调和最小 CPU 链路冒烟，不是业务精度、性能或发布依据。仓库保留合成输入和参考请求，不提交训练权重、伪造父模型身份或恢复凭据。示例模型可通过下述构建器生成和另包交付，不把模型二进制提交到 Git。

## 离线服务器先看这里

样例数据、操作说明和已审模型附件放在“算法代码资料包”，不重复放入环境镜像包；见[离线部署步骤](../deployment/docker/SPLIT_DELIVERY.md)。2026-11-14仅更release已完成本机限定验收，原环境未重导；[当前版本登记](../deployment/docker/DELIVERY_VERSIONS.json)指向新release。旧包和原模型附件来源保留，后续修改不回写封存包。
容器部署必须在API可见的挂载路径重新准备请求：例如宿主`/srv/dsnnml/data`映射到容器`/data`，则准备器生成`/data/samples-001`内的请求。
宿主curl读取宿主JSON文件路径，JSON里的ArtifactRef使用容器`/data/...`路径；不要把Windows URI或宿主目录直接提交给容器。
API将数据目录只读挂载，准备器用独立、受控的可写过程创建新子目录；不要在只读镜像的`/opt/dsnnml/sample_data`里直接改写数据。
只读检查不训练；生成模型附件会运行最小训练／拟合，必须显式执行。模型卡的历史Run ID不等于当前服务来源资格。

本次按“先交付收尾、再Linux TPE”推进。旧合成模型附件复用其原始来源，不因更新资料重新训练；本批新release已重新物化请求、核对18份生产请求与5份仅预检请求并执行选定HTTP/gRPC验收。现有TPE样例不因放进Linux镜像就获得运行资格：目前仍受Windows监督门禁限制，Linux完整生命周期及CPU/HTTP验收通过后才同步能力声明和对应可执行示例。内部进程探针不是用户可提交的Linux生产单。

Linux开发中的凭据绑定与恢复规则、根Run重启查询示例、暂未开放时的HTTP错误及禁止自动降级重训要求，见[样例操作流程](WORKFLOWS.md#tpe搜索的平台与恢复边界)。内部恢复验收复用最小CNN合成输入；原监督进程现场产生正式凭据，不新增伪造来源或预先签发恢复凭据的数据包。现阶段公开Linux提交/重试仍关闭。

## P1操作工作流

新增[操作指南](WORKFLOWS.md)：设计组件、新训练、继承权重、失败重试、仅交付恢复和维护者计划停机。
已有准备命令会生成`operation_workflows.json`、`WORKFLOWS.md`及两份CNN／FieldSurrogate候选数据和请求，
不自动执行任务。当前准备器为19张生产单、5份预检请求，来源依赖仍须在目标服务真实建立；下方16项验收与旧21模型包仍属于当时18张生产单的候选，不自动包含新增图像路径。
生成的候选数据只对合成标签增加0.01，不能作为业务精度或独立保留集证据。
最新Windows、Linux各16项样例合同／CPU验收通过，包含两条真实父模型→候选HTTP链、搬迁重准备、样例ZIP收录及缺少安装登记时的源码身份说明。原15项分批结果保留，不与最新结果相加。
旧21模型包不包含这批新工作流，不能沿用旧包摘要宣称已更新；这些模型附件仍保留原始摘要。本批按用户后续授权已生成新release并复用原环境，未重建完整模型附件；不再沿用此前“P1后待确认生成包”的历史状态。

## 保留的便携模型交付（历史生成，非本批重建）

本机 Python 3.8 CPU 已通过统一预检和生产 HTTP 处理器生成 **21 个真实交付模型**：18 张基础订单，加 CNN→LSTM 1D/2D/3D 三条来源依赖工作流；覆盖 17 个生产组件条目。所有 ONNX 经过结构检查，bundle 经过归档/清单检查。独立验证 ZIP 的 144 个文件大小和 SHA-256，运行前后源码快照一致。不能据此声称所有训练模式、搜索、恢复、分析和 GPU 变体已覆盖。

生成命令（会运行最小 CPU 训练，不监听公网端口；输出目录必须不存在）：

```powershell
$py = ".\.venv38\Scripts\python.exe"
& $py -m scripts.build_sample_delivery --output-dir .artifact-work\sample-models-01
# 只生成指定基础模型：
& $py -m scripts.build_sample_delivery --output-dir .artifact-work\sample-rbf-01 --sample minimal_rbf_reconstruction/production_order.local.json
```

向用户交付 **sample-delivery.zip**，不要把整个构建目录交付出去。ZIP 内含 `data/`、`models/`、`README.txt` 和 `delivery-manifest.json`；清单记录生成源码摘要、组件、模型卡和文件摘要。`_runs/` 留在生成端用于诊断，ZIP 不含 Run 数据库、检查点或停止凭据。失败保留 `failure-report.json` 和部分结果，不标记完整交付；重新运行须换新目录。

准备环境可以是依赖齐全的源码目录，不要求为了读取版本而安装DSNNML。清单的`implementation.source_version`记录加载源码声明的版本，`files`记录实际源码摘要；找不到安装登记时`distribution_version=null`、`distribution_metadata_available=false`。即使存在安装版本，也不据此证明已安装包与加载源码一致：`installed_distribution_matches_loaded_source_verified=false`。交付身份应核对文件摘要，不能只比较版本字符串。

解压换目录后，必须在算法服务可访问的位置重新准备请求，不能直接提交包含旧绝对 URI 的 JSON：

```powershell
& $py -m scripts.prepare_sample_data --source C:\unpacked\data --output-dir C:\prepared\samples
```

重准备会校验原始摘要并保留三条 CNN 来源工作流。模型卡中的 Run ID 和本机路径仅供溯源，不能作为目标服务中的父 Run/恢复资格；来源工作流要在目标服务先真实创建父 Run。ONNX 走 ONNX 推理，bundle 按各自清单和执行器使用，不能统一当成 ONNX。生成成功不等于所有模型在目标 Linux 上已完成推理验收。

本次回执：`.artifact-work/delivery-samples-eff0e52e/verification.json`；样例 ZIP SHA-256：`d6ff111e27f7b04751c7177cd597d9745f14a955527cd1117219ff4ff51a3cf3`。这是当前工作区生成结果，不计入冻结候选的 CPU/GPU 用例数量。后续 CPU 镜像已在断网 Linux 容器中再次成功生成全部 21 模型，GPU 镜像通过 10 个显式 CUDA 订单和 3 个 CPU-only 拒绝场景；离线导入运行的本机结果与镜像身份见 [Docker 交付说明](../deployment/docker/README.md)。目标 Ubuntu/GPU 和其余操作工作流仍待验，不把 CPU 来源链样例扩为 GPU 支持。

## 1. 先准备本机请求，不要直接复制旧路径

仓库中的 `production_order*.json` 是参考模板，内有历史绝对位置；旧测试和本机脚本仍有引用。**不直接提交模板**，统一由下方准备器校验摘要并重建服务端可读的 URI 与幂等键。原有二进制数据不改写；POD 专用输入和匹配的二维 CNN 时序样本在新包中生成。

使用已安装当前锁定依赖的 Python 3.8.20受控环境，在仓库根目录执行。下文历史产物仍归属原候选，不能仅凭Python版本相同授予当前环境恢复资格：

```powershell
$py = ".\.venv38\Scripts\python.exe"
# 只读：原始摘要、数据合同、请求 Schema、生产图编译；不训练、不监听端口。
& $py -m scripts.prepare_sample_data --check

# 生成新的本机联调包；目标目录必须不存在，不覆盖原样本。
& $py -m scripts.prepare_sample_data --output-dir .artifact-work\sample-current-01
```

输出包含原始数据的逐字节副本、本机生产请求、`graph-validation.*.json`、
`dataset-validation.*.json`、自定义 CNN 的 `component-validation.*.json` 和
`sample_catalog.json`（组件、报告、告警、执行形状、请求位置及 CNN→LSTM 来源配对）。
`--check` 只核对仓库已存文件，不生成数据；`--output-dir` 还生成两类 POD 专用输入和二维时序输入。
POD 投影生成时计算一个两状态投影包的真实身份用于绑定参考轨迹，不训练、不推进、不注册该包。

准备器先校验原摘要，遇到篡改不会通过“重算摘要”掩盖问题；不下载远程文件、不修改来源、不启动训练。
生成目录已经存在时拒绝执行；中途失败保留部分目录供检查，下次换新目录。
幂等键基于完整物化请求生成：相同请求重复提交应复用原任务；更改参数后应由后端生成新的请求键。

`sample_catalog.json.training_executed=false` 表示准备器没执行训练，**不是**训练验收结果。
预检通过仍需业务方确认变量、单位、采样间隔、坐标顺序、数据来源和切分独立性。
历史 `validation_report.json` 只代表生成当时的结果；使用新包或当前 API 重新预检。

## 2. 生产样例目录

统一准备目录生成 **19 份生产请求和 5 份仅数据预检请求**，覆盖全部 18 个生产组件的基础示例及 19 类数据合同；另有 1D/2D/3D 三条来源依赖工作流，不计为静态生产订单。三份 MinIO 模板复用已有数据，不增加组件数量。覆盖组件不等于覆盖其所有架构、恢复、微调、搜索或部署组合；ResNet18仅支持Linux，完整模型构建不能视为Windows可用。

就下表中已保存静态生产模板的目录而言，仓库提供 14 组合成数据和 17 张生产模板；准备器另生成 PODProjection、PODIdentification 两份请求，因此完整准备目录为 19 份。两种统计口径不是同一集合，不能把仅预检请求或来源依赖工作流再加为静态生产单。

| 数据组 | 生产单数 | 数据合同与直接覆盖 | 交付 |
|---|---:|---|---|
| `minimal_lstm_blackbox` | 1 | `timeseries-supervised-v1`；独立 LSTM | 单步 ONNX |
| `minimal_field_chain` | 1 | `annulus-field-pairs-v1`；POD → GNN + PINN → PODDecoder | 完整场 ONNX |
| `minimal_field_surrogate` | 1 | `temporal-field-surrogate-v1`；固定 FieldSurrogate（内部 POD+LSTM+RBF） | ONNX |
| `minimal_reduction_rom` | 4 | `field-snapshots-v1` / `continuous-lti-v1`；POD、DMD、Krylov、平衡截断 | bundle |
| `minimal_pod_projection`（生成） | 1 | 连续 A/B/C/D、固定基底及均值、绑定真实投影包身份的独立参考轨迹 | bundle |
| `minimal_pod_identification`（生成） | 1 | 固定基底及均值、分组互斥的完整训练/验收轨迹 | bundle |
| `minimal_rbf_reconstruction` | 1 | `rbf-interpolation-v1`；独立 RBFLifter | ONNX |
| `minimal_transformer_anomaly` | 1 | `window-anomaly-v1`；离线整窗 Transformer 异常检测 | 整窗 ONNX |
| `minimal_cnn_field` | 1 | `grid-supervised-v1`；预置 Conv2d，24/8/8 个网格 | 目标向量 ONNX |
| `minimal_cnn_1d` | 1 | 同上；保存的自定义 Conv1d，9/5/5 个网格 | 目标向量 ONNX |
| `minimal_cnn_3d` | 1 | 同上；保存的自定义 Conv3d，9/5/5 个网格 | 目标向量 ONNX |
| `minimal_same_grid_temporal` | 1 | `same-grid-temporal-v1`；POD → LSTM → PODDecoder 分阶段组合 | 一步物理场 ONNX |
| `minimal_joint_temporal` | 1 | 同上；固定 JointTemporalField 联合组合 | 一步物理场 ONNX |
| `minimal_sac_simulation` | 1 | `offline-control-v1`；SAC 离线模拟环境 | 确定性策略 ONNX |
| `minimal_modal_compensation` | 1 | `modal-supervision-npz-v1`；固定 POD 基底的高阶系数补偿 | 系数 ONNX |
| `minimal_image_classifier` | 1 | `cifar100-train-subset-v1`格式的纯合成图案，1000行，Linux CPU/fresh；无官方图片来源资格 | 分类 logits ONNX |

不要将 `field-surrogate-staged-v1` 图 ID 当成组件。FieldSurrogate、JointTemporalField 在产品层归为固定组合模板；
保留其执行器名称不表示允许任意 DAG 联合训练。CNN 的内部层设计与组件间组合也是两个层次。

### 仅预检样例：不能直接当生产单提交

生成包中的 5 份数据预检请求如下；合同以[数据目录](../contracts/dataset-contracts.json)为准：

| 位置 | 用途与限制 |
|---|---|
| `minimal_cnn_temporal/validation_request.json` | 历史 3×4 数据预检样例，不可与包内 8×8 父 CNN 配对 |
| `minimal_cnn_temporal_2d/validation_request.json`（生成） | 8×8、18 帧；与 `minimal_cnn_field` 的网格和输入顺序匹配 |
| `minimal_cnn_1d/temporal_validation.json` | 同合同的一维数据预检，不含已训练 CNN 来源身份 |
| `minimal_cnn_3d/temporal_validation.json` | 同合同的三维数据预检，不含已训练 CNN 来源身份 |
| `minimal_anomaly_search/validation_request.json` | `window-anomaly-search-v1`；独立训练/选优验证/阈值校准/带标签测试；未提供搜索计划，须保留告警 |

**冻结 CNN→LSTM（第五条固定组合）**：在 `sample_catalog.json.source_dependent_workflows` 选择 1D/2D/3D，提交对应 `parent_order` 并等待成功。用同服务实际 Run ID 和目录指定的 `source_validation_request` 调用 `POST /jobs/{job_id}/cnn-temporal-source/validate`，用 `cnn-temporal-lstm-definition-request.json` 校验 LSTM 定义。随后用[请求生成器](../examples/cnn_temporal_preflight/README.md#已保存lstm生成完整请求graph-02c)输入原请求、实际来源预检响应及响应中的 `definition`，生成完整生产单。再调用 `POST /production-orders/validate`，通过后才提交并下载 ONNX。不能手写父模型身份。
异常搜索需按当前专用接口的计划与门禁接入；此处不伪造搜索订单。双目标TPE已接独立默认关闭的公开入口，使用[请求包生成器](../examples/api_integration/README.md)生成完整`tpe-multi-order.json`，复用现有CNN合成数据并重新计算实文件摘要。公开提交/恢复本期专项及多代链已验收，见[当前合同](../design/CNN_TPE多目标合同.md)及[实际报告](../design/算法服务演进计划.md)；Linux平台跳过不宣称数值链通过。不能因为样本可以预检就向普通生产接口添加多目标字段，不能把生成请求或示例编译通过当实际训练通过。

## 3. 后端调用示例

以下为已物化的一维 CNN 请求。算法服务必须能读取生成包路径；若服务在容器或另一台机器，需在服务端映射位置重新准备，
不能直接使用浏览器客户端路径。认证、业务授权、对象存储及数据版本数据库由外部后端维护。

```powershell
$base = "http://127.0.0.1:8000"
$group = ".artifact-work\sample-current-01\minimal_cnn_1d"
$definition = Get-Content "$group\component-validation.production_order.cnn.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/component-definitions/validate" -ContentType "application/json" -Body $definition

$graph = Get-Content "$group\graph-validation.production_order.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/model-graphs/validate" -ContentType "application/json" -Body $graph

$data = Get-Content "$group\dataset-validation.production_order.cnn.training_data.json" -Raw
Invoke-RestMethod -Method Post -Uri "$base/datasets/validate" -ContentType "application/json" -Body $data

# 只有检查 valid / production_ready 和告警、确认资源及用户意图后再执行：
$order = Get-Content "$group\production_order.json" -Raw
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType "application/json" -Body $order
if (-not $preview.valid -or -not $preview.submission_ready) { throw '整单未通过预检，查看响应中的原因' }
$run = Invoke-RestMethod -Method Post -Uri "$base/production-orders" -ContentType "application/json" -Body $order
Invoke-RestMethod -Uri "$base/jobs/$($run.job_id)"
```

提交会真正训练。按后端策略轮询（建议2～5秒，错误退避），到终态停止；成功后读取 `/jobs/{id}/card`、
下载 `/model` 或 `/bundle`，失败先读错误，不把错误JSON保存成模型。
完整状态、错误、取消、重训与恢复区别见 [API总规范](../design/API接入总规范.md)。
前端负责选择与展示，不能自行宣布数据可信、模型合格或策略允许控制真实设备。

失败恢复操作样例已补充在 [CNN时序组合](minimal_cnn_temporal/README.md#组合训练失败后的恢复联调)
与 [FieldSurrogate](minimal_field_surrogate/README.md#失败后的恢复联调)。两者均先预检再调用
既有 `retry`，保留来源、数据和检查点；不分发可复制的停止凭据，不把历史模型包当作
目标环境可恢复的 Run。这些说明不改变基础订单数量，也不代表其余组件的全部操作已覆盖。

## 4. 验证与生成的副作用

| 操作 | 是否训练/启动执行 |
|---|---|
| `scripts.prepare_sample_data --check` | 否；读样本、计算摘要、运行本地预检，可能使用系统临时文件 |
| `scripts.prepare_sample_data --output-dir NEW_DIR` | 不创建 Run、不训练；复制/生成输入、计算小型投影身份并生成请求和报告 |
| `generate_*dataset.py` / 本批新样例生成器 | 生成合成数据，不等于提交；旧生成器部分会覆盖同名文件，务必使用新目录 |
| `verify_minimal_*.py` | 是；真实训练/拟合、评估、导出，部分启动专用回环 HTTP 服务 |
| `run_pod_projection_example` / `run_pod_identification_example` | 是；构建/评估及生产 Run，不是纯数据生成 |
| 在线观测/漂移动态示例 | 可能生成模型、CPU推理和子进程；按各脚本说明，不按名称猜副作用 |

下列旧验证入口会实际运行。使用时优先传入新包中的请求/目录（参数见各脚本 `--help`）；当前统一回归见 `tests/deployment/test_sample_data_pack_cpu.py`，它在临时目录运行，不产生可登记的长期制品。

```powershell
& $py scripts\verify_minimal_lstm_dataset.py
& $py scripts\verify_minimal_field_dataset.py
& $py scripts\verify_minimal_field_surrogate_dataset.py
& $py scripts\verify_minimal_reduction_rom_datasets.py
& $py scripts\verify_minimal_rbf_dataset.py
& $py scripts\verify_minimal_anomaly_dataset.py
& $py scripts\verify_minimal_cnn_dataset.py
& $py scripts\verify_minimal_same_grid_temporal_dataset.py
& $py scripts\verify_minimal_joint_temporal_dataset.py
& $py scripts\verify_minimal_sac_simulation_dataset.py
```

一维/三维 CNN 可复用 `verify_minimal_cnn_dataset.py --request <新包中production_order.json> --device cpu`；
模态补偿使用本目录请求和通用 API。新样例与变更请求的实际 CPU 验收见
[历史更新与验收记录（2026-10-24）](更新记录_20261024.md)，不把旧通过记录冒充本轮验证。

## 5. 候选、投影/辨识与非训练示例

- LSTM/GNN/Transformer 候选数据：对应生成器支持 `--include-candidate --output-dir NEW_DIR`；
  新增训练、旧场景评估、新场景评估分别固定摘要。先成功训练父模型，再使用候选专用请求；
  不把候选请求当新训练生产单，旧生成器会覆盖同名文件，需自行选择新目录。
- PODProjection：`python -m scripts.run_pod_projection_example --output-dir NEW_DIR`，
  见[固定配方](../contracts/examples/pod-projection-recipe.json)，实际执行 CPU 构建/评估/Run。
- PODIdentification：`python -m scripts.run_pod_identification_example --output-dir NEW_DIR`，
  见[固定配方](../contracts/examples/pod-identification-recipe.json)，实际执行 CPU 辨识/验收/Run。
- [耦合样例](coupling_api/README.md)：四个同步 API 案例，不是训练订单，不创建 Job。
- 在线观测：`python -m scripts.run_online_observation_example --output-dir NEW_DIR`，
  创建极小 ONNX 并 CPU 推理；不训练，报告的来源认证限制仍保留。

需要重建五数组异常搜索、CNN 1D/3D 或历史 3×4 网格时序时，可分别使用
`scripts.generate_anomaly_search_sample`、`scripts.generate_cnn_nd_samples`、
`scripts.generate_cnn_temporal_sample` 在新目录重建；具体参数见子目录说明。
仅保证指定生成逻辑下的数值可复现，不把不同依赖版本的压缩文件字节一致当作通用承诺。

## 6. 本次实际验证（2026-11-10）

Windows / Python 3.8：18 份生产订单实际完成，成功读取模型卡并检查 ONNX 或 ZIP；
1D、2D、3D 三条冻结 CNN→LSTM 使用真实成功父 Run，通过来源预检、完整订单预检与实际交付。
首轮 CNN 组合因复用了带顶层 `contract_id` 的数据预检请求而被拒绝；
准备器现在单独输出 `cnn-source-validation.json`，修正后三条复验通过。
准备包测试另有 7 项通过，覆盖目录/合同、原始摘要、只读 HTTP 与不覆盖已有目录。
仅在独立联调目录产出制品；未覆盖历史数据、模型或 Run，不据此授予冻结候选、Linux/GPU 或生产资格。

数据契约与外部数据库要求见 [数据对接规范](../design/数据集与数据库对接规范.md)，
任务分工见 [外部团队任务清单](../design/外部团队任务与验收清单.md)。
