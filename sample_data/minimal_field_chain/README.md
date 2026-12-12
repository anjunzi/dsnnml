# 最小显式场代理全链路数据集

2026-12-04 D102当前状态：已补派生POD独立验收选项`--graph-derived-pod`，配合显式GNN/CPU与五类配方；`sage-automatic`仅限这一范围。五类共享样例在保留D101候选通过本地CPU/HTTP、原模型/ONNX对照和无输入仅交付；原始数据、请求及旧两包不变。完整命令、四窗口及身份限制见[维护者入口](../../design/对象存储接入方案与开发计划.md#var-04派生pod真实验收入口与五类样例d1022026-12-04)。**真实MinIO尚待验，主v5～v8仍关闭**；`--graph-saved-gnn`仍只指预置POD，不可混用。以下日期化段落保留当时进度，不覆盖本段。

2026-12-04 D101：派生POD独立候选已验五类实际模型发布/无输入仅交付，SAGE固定/自动阶数另验准备与三代失败恢复；原说明/基底和原预算保留。当前主v8仍关闭，真实窗口命令与MinIO验收待补，不能把已有`--graph-saved-gnn`当成派生POD许可；见[本批边界](../../design/对象存储接入方案与开发计划.md#var-04派生pod实际发布候选d1012026-12-04)。本目录原数据/请求和旧两包不改。

2026-12-04 D100：已补[派生POD独立v8输出配置示例](../../contracts/examples/s3-publication-derived-pod-service.json)，维护者显式选择`graph_derived_pod`，不能沿用预置POD的v7。当前仅合同和合成事务验收，主准入关闭；实际模型发布/仅交付恢复候选及真实S3仍待，不上传检查点，不改变本目录原数据/请求或旧交付包。

2026-12-04 D99：原数据的独立合成副本已验派生POD＋保存GNN的原始说明v3，包含固定阶数、自动阶数、SAGE/GAT、固定PINN和双变量。参阅[固定阶数示例](../../contracts/examples/graph-field-derived-pod-fixed-v3.json)、[自动阶数示例](../../contracts/examples/graph-field-derived-pod-automatic-v3.json)和[边界说明](../../design/对象存储接入方案与开发计划.md#var-04派生pod原始说明d992026-12-04)。这些是原执行说明，不是可提交订单或发布许可；现有`--graph-saved-gnn`仅覆盖预置POD，不能据此远端发布派生POD。原NPZ/请求、环境和旧两包不改，不重新打包。

2026-12-04 D98：保存GNN的维护者入口已补`--component GNNTopologyModel --run-minimal-cpu --graph-saved-gnn --graph-variant sage-no-pinn`；最后一项还可选`gat-no-pinn`、`gat-fixed-pinn`或`sage-two-vars`。须配完整维护者配置/新输出目录/新前缀/已核验镜像身份，不能把这一段当作完整命令或生产订单。四个共用合成配方在保留D97候选完成CPU/HTTP、batch1/2/4及无输入仅交付验收；实际MinIO四窗口仍待，主v7关闭。见[入口与边界](../../design/对象存储接入方案与开发计划.md#var-04真实验收入口与共用样例d982026-12-04)。原NPZ、请求和历史证据保持，不重新打包。

2026-12-04 D97：独立新候选已完成保存GNN四变体CPU/HTTP发布与无输入仅交付恢复，实际ONNX与原检查点batch1/2/4一致；SAGE另验准备、连续元数据/清单失败、预算与停止证明拒绝。主服务仍关闭v7，真实MinIO执行待补，不能直接把旧v2换为v7并当作生产启用。原NPZ/请求、D95说明样例和旧证据保持；见[候选范围](../../design/对象存储接入方案与开发计划.md#var-04保存gnn发布候选d972026-12-04)。

2026-12-04 D96：保存GNN已补独立[v7维护者输出配置示例](../../contracts/examples/s3-publication-saved-gnn-service.json)，固定`component=GNNTopologyModel`＋`variant_scope=graph_saved_gnn`，不是生产订单字段，不能由用户自行启用。**主准入仍关闭**；合成事务合同已验，模型发布候选/HTTP及真实S3待补。旧预置v2保持原范围，派生POD不在v7内。本目录原数据和请求不改，不重新打包。

2026-12-04 VAR-04：本目录数据的独立合成副本已验预置POD→保存GNN→原PODDecoder，涵盖SAGE/GAT、GAT固定单变量PINN和SAGE双变量。新原执行生成完整定义、实际结构、导出POD基底/均值绑定的[推理说明v2](../../contracts/graph-field-inference-metadata-v2.schema.json)，batch1/2/4与原检查点一致。原NPZ/请求保持不变；双变量仍只在新副本构造。**保存GNN远端发布尚未开放**，不使用旧S3 v2冒充权限；派生POD后续，见[当前方案](../../design/对象存储接入方案与开发计划.md)。说明样例不是生产数据或恢复凭据，旧Run不补造说明。

2026-11-28 VAR-01当前范围：GAT有/无固定PINN、SAGE无PINN单/双变量分别完成真实输出、准备失败、单次发布退出和连续三代仅交付恢复，远端ONNX batch=1/2/4数值对照通过。`--graph-variant`支持`gat-no-pinn`、`gat-fixed-pinn`、`sage-no-pinn`、`sage-two-vars`，可配`--preparation-failure`或`--service-exit`（二者互斥）；三代另加`--publication-generations 3`且须`--service-exit`。原进程存活或原产物缺失时拒绝；恢复不重训，第三代复用全部固定版本。双变量仅在新合成副本生成，`pressure/temperature`、`Pa/K`、每节点两个变量、输出`[batch,16]`，不启用固定PINN，也不代表真实工况。本目录原NPZ/请求不变，见[三代证据与命令](../../design/真实存储准备失败验收-20261128.md#var-01四种预置场变体连续三代恢复)。以下各片“待验”为当时范围，不覆盖本段和当前计划；没有自动获得自定义组件或生产资格。

2026-11-28 VAR-01补验：本数据的新副本用于预置GAT（2头、无固定PINN）最小1轮CPU；真实MinIO四角色及原输入不可访问时独立HTTP仅交付成功，远端ONNX与原训练状态batch=1/2/4数值一致。原370版本保持，新4版本25,937字节。选择`--component GNNTopologyModel --graph-variant gat-no-pinn --run-minimal-cpu`，命令与边界见[专项记录](../../design/真实存储准备失败验收-20261128.md#var-01预置gat无pinn真实输出与仅交付恢复)。原NPZ/请求不变；该变体的准备/进程退出/多代窗口，以及GAT固定PINN和双变量真实证据仍待补。下方“GAT未验”是历史片范围，不能覆盖本次限定结论。

当前验收（2026-11-28）：本样例SAGE＋固定场PINN配方的真实准备失败、单次发布服务退出和连续三代恢复均已通过。三代新副本原358版本及14份根文件保持，新4版本24,568字节；两次实际退出后，第三代仅交付复用全部四版本，不重训/上传。命令增加`--service-exit --publication-generations 3 --run-minimal-cpu`，须全新前缀/目录；见[证据与命令](../../design/真实存储准备失败验收-20261128.md)。不外推GAT、多变量、训练中断或生产资格，数据/请求不变；下方历史“未验”不覆盖本段。

2026-11-28单次退出历史：原342版本保持、新4版本24,618字节，原14文件/GNN检查点/reconstruct回执保持；原输入不可访问时独立HTTP仅交付成功，缺原模型/说明仍409。与三代证据分开记录，不合称一次全仓通过。

2026-11-28补验：本样例SAGE＋固定场PINN的新副本已完成真实准备提交失败、准备进程退出、缺原模型/说明拒绝，以及无输入的独立HTTP仅发布恢复；原323个远端版本保持，新增4个版本24,601字节，原14份文件保持。下方“准备失败仅模拟”是前片状态；GAT/多变量真实存储和服务运行中硬退出仍未由本片证明。命令及证据见[准备故障专项](../../design/真实存储准备失败验收-20261128.md)，本目录NPZ和请求不变。

最新真实输出补验：沿本样例SAGE＋固定场PINN配方的新副本，一个CPU epoch后在真实回环MinIO提交元数据再撤权、丢失SDK回执；换新限定权限，通过独立HTTP服务仅发布恢复成功，原输入已移走，模型/卡/元数据/检查点及部分版本保留。只新增4个固定版本；本目录源NPZ和请求未修改或上传。以下GAT、双变量及准备失败仍属于模拟CPU/HTTP证据，不是所有变体、物理断网、GPU或生产资格。见[真实验收边界](../../design/对象存储接入方案与开发计划.md#最新真实验收两类场模型的限定minio输出与恢复)。

2026-11-27输出说明：原执行器生成独立`inference_metadata.json`及原始回执，显式POD/GNN/PODDecoder现可通过独立维护者v2配置`component:"GNNTopologyModel"`进行限定S3输出，**默认关闭，真实样例范围见上段，非生产批准**。配置示例见[显式场输出配置](../../contracts/examples/s3-publication-graph-field-service.json)，内容合同为[graph-field-inference-metadata-v1](../../contracts/graph-field-inference-metadata-v1.schema.json)。预置CPU/fresh/ONNX、SAGE/GAT、可选既有固定场PINN；自定义/候选/HPO/GPU不开放。示例含原PINN节点，CPU已核对batch=1/2/4；输入`cond[batch,4]`、输出`field[batch,8]`，输出按2环×4扇区×1变量读取，无状态，不重复POD解码。此图不内嵌输入归一化或RBF提升，环/扇区位置编码不是物理坐标，坐标与单位缺失不能推测。准备/连续发布失败只交付原文件，数据不可用时不重训；四角色回执完整后才算发布成功。现有数值样例未改、不重复打包。见[对象存储方案](../../design/对象存储接入方案与开发计划.md)。

2026-11-24 S3更新：两个端口`pod.snapshots`和`network.conditions`须绑定同一完整NPZ对象及固定versionId/摘要/metadata，不是两份可独立拼接的数据。请求与生成器已明确`metadata.contract_id:"annulus-field-pairs-v1"`，幂等键更新为`minimal-field-chain-contract-v1-...`，原数值文件不变。维护者提前登记和准备后可调用原生产预检/提交/retry/retrain；CPU新训练、严格恢复及fresh重训的限定证据和示例见[S3接入指南](../../design/S3生产输入接入指南.md)。默认不启用S3，不传endpoint/密钥；派生组件、候选和其它拓扑未开放。

当前原始file URI依赖本机路径，本地测试仍先用统一样例准备入口生成新目录请求。S3测试则将**两个**uri都换成同一获批对象，保持其余完整引用一致、设置`initialization_policy:"fresh"`与独立幂等键。此处配方是POD/GNN/PODDecoder，与`minimal_field_surrogate`固定POD/LSTM/RBF执行器不同，不能混用数据合同。

2026-10-24更新：先按[统一准备入口](../README.md)生成新目录本机请求，重新校验摘要与合同；不要直接提交其它机器的旧file URI。现有数值数据不变，静态请求已与生成器对齐为2轮并关闭可选ONNX简化，幂等键已换代。下面的验证命令会真实训练，重生成命令可能覆盖同名文件，优先指定新目录。

当前发布候选与目标 Ubuntu 使用方式见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本数据仅验证链路，不替代真实数据验收。

这份数据用于快速验证 DSNNML 的完整生产链：

`NPZ → ArtifactRef → PODReducer → GNNTopologyModel + PINN → PODDecoder → 模型卡 → ONNX`

它只用于接口和执行链路冒烟测试，不能用于模型精度或工程验收。生产单包含一组宽松的
`acceptance_criteria`，仅验证评估指标可读取、比较方向正确且合成数据的物理残差没有异常。

## 文件

- `field_training_minimal.npz`：12 行合成数据；`conditions` 为 `(12, 4)`，`fields` 为 `(12, 8)`。
- `dataset_manifest.json`：声明数据契约 `annulus-field-pairs-v1`，并记录变量、拓扑、摘要、切分和限制。
- `production_order.local.json`：参考生产请求；先物化到服务可读取的位置，再提交。

默认拓扑为 2 环 × 4 扇区 × 1 个场变量；切分结果为 8 条训练、1 条验证、3 条留出。

## 训练参数与冒烟验收

训练参数位于 `production_order.local.json` 的节点 `parameters`，不存在顶层 `overrides`：POD
能量阈值为 0.99，GNN 使用 8 维隐藏层、1 层网络、2 个 epoch、学习率 0.005 和固定切分种子
42；PINN 权重为 0.1。

同一生产单的 `acceptance_criteria` 定义以下冒烟门槛：`r2 >= -1e6`、相对 L2 不超过
`1e6`、质量残差不超过 `1e-3`、动量残差不超过 1.0。任务成功后，逐项实际值写入
`GET /jobs/{id}.acceptance` 和 `card.json.acceptance`。这些宽松阈值只用于发现指标缺失、
非有限值或执行链路异常，不代表模型达到业务精度。

## 重新生成

在项目根目录使用已核验依赖的 Python 3.8.20 受控环境；GPU另行验收，不继承历史候选资格：

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_field_dataset.py --output-dir .artifact-work\field-generated-01
```

重新生成后，NPZ 摘要和本地提交请求会一起刷新。

## 一键验证真实全链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py --request .artifact-work\field-generated-01\production_order.local.json
```

CUDA 环境可执行：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py --request .artifact-work\field-generated-01\production_order.local.json --device cuda
```

验证脚本会通过真实 FastAPI 接口提交生产单，等待任务终态，并检查三个节点都以
`node_process` 成功执行、模型卡可读取且 ONNX 通过官方 checker。默认使用临时任务目录，
结束后自动清理；如需保留运行产物，可传入：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --request .artifact-work\field-generated-01\production_order.local.json --jobs-dir outputs\minimal-field-chain-jobs
```

## 固定 POD/GNN 候选样例（可选冻结场 PINN）

保留本目录默认 PINN 示例不变；可另生成一份无 PINN 父订单，以及新增训练、旧场景评估、新场景评估的三份固定 NPZ。
三个种子不同，只验证模拟链路，不代表真实来源独立或工程精度。无 PINN 使用 candidate_parent.local.json；
固定场 PINN 使用新生成的 production_order.local.json 作为父训练，必须由当前服务保存规则证明，不能拿缺少证明的历史父模型直接微调。

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_field_dataset.py --include-candidate --output-dir .artifact-work\gnn-candidate-demo
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --request .artifact-work\gnn-candidate-demo\candidate_parent.local.json `
  --candidate-request .artifact-work\gnn-candidate-demo\candidate_request.local.json `
  --transport http --device cpu
```

`--transport http` 启动本次验证专用的 loopback 服务，通过真实 TCP 执行父训练→候选预检→候选训练→配对评估→模型卡/完整场 ONNX，
结束时关闭本次自建服务；不连接或终止已有业务服务。CUDA 可改 `--device cuda:0`，不可用时拒绝，不自动降级。
省略 transport 保持进程内 HTTP 测试客户端；两者都使用真实训练节点。详细边界见[GNN 候选规则](../../design/GNN候选模型开发分解.md)。

验证带 PINN 的同一链路，仅替换父请求文件（候选请求不允许修改方程或权重）：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_field_dataset.py `
  --request .artifact-work\gnn-candidate-demo\production_order.local.json `
  --candidate-request .artifact-work\gnn-candidate-demo\candidate_request.local.json `
  --transport http --device cpu
```

脚本额外核对父/子模型卡和血缘的 physics_contract 一致、固定配对评估包含物理残差；
物理残差只作诊断，不用作选优或证明完整 PDE/工程精度。CUDA 可改为 `--device cuda:0`。

## 提交普通 PINN 示例到已有服务

启动服务后，外部后端使用统一准备器的新目录请求，先整单预检、再按用户意图提交；不能直接复用仓库模板中的旧路径：

```powershell
$base = 'http://127.0.0.1:8080'
$body = Get-Content .artifact-work\sample-current-01\minimal_field_chain\production_order.local.json -Raw
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -Body $body
if (-not $preview.valid -or -not $preview.submission_ready) { throw '完整订单尚未就绪，请检查预检原因' }
$result = Invoke-RestMethod -Method Post `
  -Uri "$base/production-orders" `
  -ContentType 'application/json' `
  -Body $body
$result
```

使用返回的 `job_id` 轮询 `GET /jobs/{job_id}`；进入 `succeeded`、`failed` 或 `canceled`
终态后停止轮询。
