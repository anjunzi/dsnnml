# CNN→LSTM 最小网格时序预检样例

用途：数据/来源/计算路径预检，以及生成固定CNN→已保存LSTM组件的完整生产请求。原有预检JSON本身**不是生产订单，不能直接提交训练**；下方生成器输出的完整订单需先统一预检，再由调用方显式提交。
完整规范见[接入说明](../../design/CNN-LSTM网格时序数据与接入说明.md)。

- `grid_sequence.npz`：18帧，2通道，3×4网格，1个温度均值目标；单轨迹、0.5秒采样。
- `validation_request.json`：用于 `POST /component-features/cnn/temporal-data/validate`。
- `graph_validation_request.json`：完整两节点配方预检模板，用于 `POST /jobs/{job_id}/cnn-temporal-graph/validate`，不是生产订单。
- L=2、stride=1；三段帧数8/5/5，训练/验证/测试窗口数6/3/3。
- targets[t]是时刻t的温度均值，使用此前两帧预测；不要再对标签移位。

文件2354字节，SHA-256：
`92f638abbb6f942fcaf8924a0491b0094ab2f11985bad3ed93522c3cd3da4595`。
请求中的file URI是生成时本机路径。移动目录/换机器后须更新URI；改动文件后须重算摘要。
也可在仓库根目录用生产Python3.8重新生成到一个新目录：

```powershell
.venv38/Scripts/python.exe -B -m scripts.generate_cnn_temporal_sample --output-dir examples/cnn_temporal_local
```

生成器拒绝覆盖同名数据/请求，不自动训练、不调用GPU、不提交job。
能力入口 `GET /capabilities/cnn-temporal` 当前源码支持固定组合的 CPU 或单卡 CUDA 训练。数据有效不等于来源已核验或具备提交/发布许可；不能只看 `production_training_supported` 判断当前请求可提交。
样例不包含已训练CNN权重，不能证明来源模型或其训练数据独立性，不用于业务精度验收。

使用完整配方模板前：先用同一个artifact及窗口参数调用成功CNN的来源预检，取得source_identity；
将模板CNN节点的source_job_id替换为真实job_id，64个0替换为返回的source_identity，路径job_id保持相同。
来源必须是匹配temperature/pressure顺序及3×4网格的成功独立非HPO CNN；不能用组件目录ID替代。
更换机器须同步artifact.uri；保持实际NPZ摘要。模板中的两批量及3epoch仅为最小联调推荐，预检本身不训练。
接口返回补齐默认值的recipe_snapshot、recipe_identity及真实F/K/L/可训练参数数；valid=true不是提交许可证，提交完整订单时仍重新验证。
本模板为单独维护的接入文件，原数据生成器不自动生成它或替换来源身份。

## 已保存LSTM：生成完整请求（GRAPH-02c）

使用 [请求准备器](../../scripts/prepare_cnn_temporal_requests.py)，输入同一份来源预检请求、实际响应和已验证的组件定义。适用于匹配来源的Conv1d/2d/3d；不构造模型、不读取NPZ/权重、不探测GPU、不发送HTTP，不新建来源训练、订单或Run。它复用项目校验规则，项目初始化仍会加载现有Torch兼容垫片，并非纯标准库工具。它只核对传输资料的一致性，不认证响应文件真伪或当前来源是否仍有效。

以下在仓库根目录执行，服务地址和已成功的CNN Run ID自行提供。示例生成一维数据；三维改为 `--dimension 3`，二维可用上文 `generate_cnn_temporal_sample` 和生成的 `validation_request.json`。所有输出目录必须是新目录；来源CNN必须与空间轴和有序输入匹配，不能使用目录组件ID或手写来源摘要。

```powershell
$py = '.venv38/Scripts/python.exe'
$base = 'http://127.0.0.1:8000'
$sourceId = Read-Host '输入本服务已有成功CNN的Run ID'
& $py -B -m scripts.generate_cnn_nd_samples --dimension 1 --output-dir .artifact-work/cnn-lstm-input-01
if ($LASTEXITCODE -ne 0) { throw '生成失败，请检查并使用新目录' }
$validationPath = '.artifact-work/cnn-lstm-input-01/temporal_validation.json'
$validationJson = Get-Content $validationPath -Raw
# 文件URI须是算法服务可读的位置；远程服务由外部后端先物化数据。
$sourcePreview = Invoke-RestMethod -Method Post -Uri "$base/jobs/$sourceId/cnn-temporal-source/validate" -ContentType 'application/json' -Body $validationJson
if (-not $sourcePreview.valid) { throw '来源/数据预检失败，查看error_items' }
$sourcePreview | ConvertTo-Json -Depth 100 | Set-Content .artifact-work/cnn-lstm-input-01/source-preview.json -Encoding utf8

$draft = Get-Content examples/cnn_temporal_preflight/lstm_component_draft.json -Raw | ConvertFrom-Json
$definitionRequest = @{ definition = $draft } | ConvertTo-Json -Depth 100
$checked = Invoke-RestMethod -Method Post -Uri "$base/component-definitions/validate" -ContentType 'application/json' -Body $definitionRequest
if (-not $checked.valid) { throw '组件定义无效，不能自行补摘要后提交' }
$checked.definition | ConvertTo-Json -Depth 100 | Set-Content .artifact-work/cnn-lstm-input-01/lstm-definition.json -Encoding utf8

& $py -B -m scripts.prepare_cnn_temporal_requests --validation-request $validationPath --source-validation .artifact-work/cnn-lstm-input-01/source-preview.json --component-definition .artifact-work/cnn-lstm-input-01/lstm-definition.json --output-dir .artifact-work/cnn-lstm-requests-01
if ($LASTEXITCODE -ne 0) { throw '请求准备失败，请检查一致性或新输出目录' }
$orderJson = Get-Content .artifact-work/cnn-lstm-requests-01/production-order.json -Raw
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -Body $orderJson
$preview | ConvertTo-Json -Depth 100
if (-not $preview.submission_ready) { throw '统一预检未就绪，不提交' }
# 至此没有新建组合训练；确认训练时才单独调用 POST /production-orders，Body仍用$orderJson。
```

`lstm_component_draft.json` 是不含权重/摘要的设计草稿；验证接口生成规范化定义和摘要，外部后端负责保存该不可变版本。后续可直接使用已有已保存定义，不必重复创建。组合仍限制1～4层、每层≤512；不同时传顶层hidden_dims/dropout。本例采用[4,3]、Dropout=0.2，一轮训练、batch=2、seed=31及每批检查点；不是服务默认值或业务推荐精度保证。生成器不改写已有摘要或读取来源文件。

| 输出 | 调用 | 说明 |
|---|---|---|
| `production-order.json` | 先 `POST /production-orders/validate`；确认后 `POST /production-orders` | 完整固定图、数据绑定、CPU/ONNX和fresh初始化；CNN保持冻结，仅LSTM从头训练 |
| `graph-validation.json` | `POST /model-graphs/validate` | 图结构检查，不核验来源权重 |
| `source-graph-validation.json` | `POST /jobs/{CNN来源RunID}/cnn-temporal-graph/validate` | 绑定真实来源与同一数据；不是训练订单 |
| `retry.json` | `POST /jobs/{失败组合RunID}/retry` | 原订单失败恢复，不改定义/预算；不能把CNN来源ID放这里 |
| `retrain.json` | `POST /jobs/{组合RunID}/retrain` | 新订单，从头初始化LSTM，不重新训练冻结CNN |

**单卡变体（当前源码）**：默认生成的是 CPU 每批检查点订单。对副本做以下修改，不覆盖原文件。然后重新做图、来源图、生产预检，确认 `resolved_device` 后提交。服务不会替用户关闭批次检查点。以下为 PowerShell：

```powershell
$gpuOrder = Get-Content -Raw -Encoding UTF8 ./production-order.json | ConvertFrom-Json
$gpuOrder.device = 'cuda:0'
$gpuOrder.recipe_snapshot.nodes[1].parameters.checkpoint_interval_batches = 0
$gpuOrder.idempotency_key = [guid]::NewGuid().ToString('N')
$gpuJson = $gpuOrder | ConvertTo-Json -Depth 100
```

使用 `$gpuJson` 作为新订单请求体；网络重发须保留本次幂等键。CNN 特征仍在 CPU 提取，模型卡 `training.device` 是 LSTM 训练设备，`training.feature_device` 是特征设备。仅同一设备、兼容实现和原订单可从完整轮继续；不能把修改设备作为失败重试参数。

生成的订单幂等键绑定完整请求；同键重放不再训练。改动参数后须换新键，不能覆盖同一个已保存组件版本。202只表示受理；继续查询 `GET /jobs/{id}`，成功后读 `/card`、下载 `/model`。卡中 `extra.training_parameters.component_definition` 是实际使用的版本。`shape_validation.report.output_shapes.next_targets` 为 `["B",K]`；导出输入 `grid_history` 是按模型卡顺序展开的历史网格，不是裸CNN池化特征。文件若移动，更新URI后须重新做来源/统一预检；摘要变化应先查明原因，不用生成器掩盖损坏。

前端负责选择来源、组件版本及可编辑训练参数、展示预检/Run终态；外部后端负责版本保存、数据物化和请求幂等；数据方负责变量/单位/空间顺序、轨迹时间及独立切分。算法服务负责来源重验、图/数据/运行资源准入、冻结执行、训练恢复与交付。合成样例不证明真实业务精度或来源数据独立性。

### 修改设计与失败恢复不要混用

- 修改LSTM层数、维度或Dropout等架构字段：重新调用`POST /component-definitions/validate`，由外部后端保存新的不可变组件版本，再生成完整新订单、预检并显式提交。不要覆盖已有版本，也不要手写定义摘要。
- 恢复失败组合：使用`POST /jobs/{失败组合RunID}/retry`和原定义。即使张量尺寸仍一致，替换组件ID、版本、架构或冻结运行配置也不是合法续训；修补检查点文件摘要不能使其合法。
- 按原配置重新训练：使用`POST /jobs/{组合RunID}/retrain`创建fresh新订单，从头初始化LSTM，CNN来源仍冻结。这个新订单自身失败后可`retry`，不改回原订单，也不继承原订单LSTM的训练进度。

`retry`可能先返回202，再由新Run的执行检查拒绝不一致来源；外部后端必须跟踪该新Run的终态，前端不能把202显示成恢复成功。失败时保留来源与部分产物，模型下载仍受门禁约束，不自动换键重训、补文件或删除来源。上述检查是固定组合的执行规则，不代表只读语义接口已验证任意Run的完整模型/优化器状态。

### 显式提交、查询和下载

下面是**会启动训练的独立操作**，不是准备器或预检的一部分。仅在决定执行本次CPU训练时运行；沿用上文的`$base`、未修改的`$orderJson`及其`$preview`。若修改订单或数据，必须重新做统一预检，不能使用旧的就绪结果。

```powershell
if (-not $preview.valid -or -not $preview.submission_ready) { throw '本次完整订单未通过预检' }
$submitted = Invoke-RestMethod -Method Post -Uri "$base/production-orders" -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($orderJson))
$jobId = $submitted.job_id
$orderId = $submitted.order_id
$submitted | ConvertTo-Json -Depth 100
# 外部后端持久保存jobId、orderId、原幂等键及完整订单正文。
```

202只表示受理。下面的查询可以重复执行；任务仍在运行时不要再次换键提交，也不要下载或把进度误当成功。正式页面可轮询同一状态接口，或结合事件/SSE展示训练进度。

```powershell
$run = Invoke-RestMethod -Method Get -Uri "$base/jobs/$jobId"
$run | ConvertTo-Json -Depth 100
if ($run.status -eq 'succeeded') {
    $card = Invoke-RestMethod -Method Get -Uri "$base/jobs/$jobId/card"
    $card.extra.training_parameters.component_definition | ConvertTo-Json -Depth 100
    $destination = '.artifact-work/cnn-lstm-requests-01/downloaded-model.onnx'
    if (Test-Path -LiteralPath $destination) { throw '输出已存在，请选择新文件，不覆盖原交付' }
    Invoke-WebRequest -Method Get -Uri "$base/jobs/$jobId/model" -OutFile $destination
} elseif ($run.status -in @('failed', 'canceled')) {
    Write-Output '任务未成功；保留原身份并查看错误，不自动从头训练。'
} else {
    Write-Output '任务尚未完成；稍后查询同一jobId。'
}
```

`GET /jobs/{id}/card`和`/model`仍会校验交付，任务曾成功不保证文件后来未损坏；下载错误应保留响应，不直接改工作目录或补造文件。若提交响应丢失，使用**相同幂等键与完整原正文**重放或查询已有任务，不生成新键制造重复训练。恢复与重新训练的订单/进度区别见[组合接入说明](../../design/CNN-LSTM网格时序数据与接入说明.md#恢复与重新训练接口和进度对应)。此处命令为集成示例，算法服务不代管外部用户权限或业务存储。

## 统一生产预检与真实来源Shape（2026-10-25）

以下示例将模板转换为完整订单**只做预检**。必须已有匹配有序输入、空间轴的成功独立CNN；不会创建来源训练或组合训练。生产服务可达地址自行替换，命令在仓库根目录执行；文件必须位于算法服务能读取的本地位置。

```powershell
$base = 'http://127.0.0.1:8000'
$sourceId = Read-Host '输入本服务已有成功CNN的Run ID'
$template = Get-Content examples/cnn_temporal_preflight/graph_validation_request.json -Raw | ConvertFrom-Json
$datasetPath = (Resolve-Path examples/cnn_temporal_preflight/grid_sequence.npz).Path
$template.artifact.uri = ([System.Uri]::new($datasetPath)).AbsoluteUri
$sourceRequest = @{
    artifact = $template.artifact
    parameters = $template.recipe_snapshot.metadata.cnn_temporal_data
} | ConvertTo-Json -Depth 100
$source = Invoke-RestMethod -Method Post -Uri "$base/jobs/$sourceId/cnn-temporal-source/validate" -ContentType 'application/json' -Body $sourceRequest
if (-not $source.valid) { throw '来源预检未通过，请先检查error_items，不继续生成成功配方' }
$cnn = $template.recipe_snapshot.nodes | Where-Object component -eq 'CNNFieldEncoder'
$cnn.parameters.source_job_id = $sourceId
$cnn.parameters.expected_source_identity = $source.report.source.source_identity
$order = @{
    name = '固定CNN来源Shape预检'
    recipe_snapshot = $template.recipe_snapshot
    data_bindings = @{ 'cnn.training_data' = $template.artifact }
    device = 'cpu'
    requested_delivery_format = 'onnx'
    delivery_options = @{ onnx_simplify = $false; fmu_readiness_check = $false }
} | ConvertTo-Json -Depth 100
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -Body $order
$preview.shape_validation | ConvertTo-Json -Depth 100
# 不自动调用 POST /production-orders。
```

文件若已变化，必须核对原因后重建数据版本/摘要，不能只改URI掩盖损坏。上例复用仓库文件原摘要。成功时`shape_validation.report.output_shapes.next_targets`为`["B",1]`；`source_evidence[0]`列来源核验，`report.source_bindings.cnn.weights_verified`仍false（纯Shape声明语义）。来源检查45秒超时、单并发；会读取并验证权重及复验数据，不训练。失败/忙/错绑时显示告警，不使用默认CNN。数据阶段的`CNN_TEMPORAL_SOURCE_NOT_VALIDATED`只描述该阶段未验证来源，来源阶段结果单独查看，不删掉原阶段证据。完整[字段/状态/外部分工](../../design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。
