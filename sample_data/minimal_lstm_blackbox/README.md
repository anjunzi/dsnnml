# LSTMBlackbox 最小全链路测试数据集

当前补充：受控自定义单LSTM输出的限定CPU/HTTP与排除路径已验，详见[输出方案](../../design/对象存储接入方案与开发计划.md)。合法微调候选和LSTM+PINN组合仍可按原接口本地训练，但不会自动上传；S3输入准入与输出支持分别核对。以下“资格核对中”为前片进度，不覆盖本段；数据文件与旧包均未修改。

2026-11-27自定义结构输出候选：沿用此数据，无需重复生成数据包。先通过`POST /component-definitions/validate`取得规范化完整定义，将其放入`recipe_snapshot.nodes[0].parameters.component_definition`并移除同层hidden_dims/dropout/attention_heads；其余变量、窗口和训练参数保持。设置CPU/fresh/ONNX，维护者独立启用输出配置。请求示例、身份分工及限制见[对象存储方案](../../design/对象存储接入方案与开发计划.md)。目前有最小CPU/模拟S3的发布及准备失败恢复证据，完整资格仍在核对；不等于自定义S3输入、真实MinIO、组合或生产资格，检查点不上传、旧包不重打包。

2026-11-24 S3联调：本数据已用于Windows/Linux协议夹具恢复/重训，以及真实MinIO新训练、网络HTTP恢复/重训、主进程退出、连续多代恢复和排队后会话撤销，不另复制数据集；各项限定范围见[验收记录](../../design/S3严格恢复验收.md)。先上传获得实际版本，维护者按完整ArtifactRef及大小登记配置，再依次执行`scripts.s3_inputs prepare`、`check`和`scripts.serve --s3-config`，所有命令须带受审配置摘要；完整示例见[生产输入指南](../../design/S3生产输入接入指南.md)。新请求设为`fresh`/CPU/ONNX，通过原预检/提交接口执行。默认未启用，不由HTTP或启动自动下载；已有S3订单可严格retry或原配置显式fresh重训，不等于远程检查点恢复。其它模型、目标环境和生产批准仍待。请在自己的目录另存请求，不覆盖本样例或历史任务。

2026-11-10澄清：本样例训练参数统一位于`recipe_snapshot.nodes[].parameters`，默认batch_size=4；不再接受旧`overrides`字段。历史`outputs/minimal-lstm-blackbox-j`包含曾被覆盖为1的运行记录，不应据此判断当前训练配置或推理批大小，也不要覆盖历史文件。当前ONNX状态布局为`[1,batch,hidden_dim]`。新模型卡逐变量展示误差，跨量纲汇总只在`diagnostics.raw_aggregate`供诊断；SFC等小量纲R²不再加入固定epsilon。旧模型卡分数不会自动更新，详见[API接入说明](../../design/API接入总规范.md)。

2026-10-24更新：优先按[统一准备入口](../README.md)复制到新目录并更新本机URI、校验原摘要；不需重新生成数值数据。下述生成器可覆盖同名文件，验证脚本会真实训练。保存的自定义结构、微调和失败恢复需额外对应合同，基础样例不等于这些模式全覆盖。

当前发布候选与目标 Ubuntu 使用方式见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。本数据仅验证链路，不替代真实数据验收。

这份数据用于快速验证 DSNNML 的图原生单节点生产链：

`Parquet → ArtifactRef → LSTMBlackbox → 训练/评估 → 模型卡 → ONNX`

它只用于接口和执行链路冒烟测试，不能用于精度、物理指标或工程验收。默认不附加
`PINNConstraint`，以便单独验证 `LSTMBlackbox`。

## 文件

- `lstm_training_minimal.parquet`：27 行连续时序数据，行顺序即时间顺序。
- `dataset_manifest.json`：声明数据契约 `timeseries-supervised-v1`，并记录变量、字段范围、摘要、切分、滑窗和限制。
- `production_order.local.json`：参考请求；包含生成机器的URI，物化后再提交。

数据包含 7 个输入变量 `N1/N2/Wf/P3/T3/P_inlet/T_inlet` 和 3 个输出变量 `F/SFC/T4`。
使用 `seq_len=4`、`stride=4`，按 70%/15%/15% 先切分再滑窗：

- 训练：18 行，4 个窗口；
- 验证：4 行，1 个窗口；
- 留出：5 行，1 个窗口。

27 行是该参数组合下三段都能产生窗口的最小规模。

## 重新生成

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_lstm_dataset.py --output-dir .artifact-work\lstm-generated-01
```

重新生成后，Parquet 摘要和本地提交请求会一起刷新。

## 一键验证真实全链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_lstm_dataset.py --request .artifact-work\lstm-generated-01\production_order.local.json
```

CUDA 环境可改为 `--device cuda`（或 `cuda:N`）；脚本会通过设备能力校验并在结果中返回规范化设备：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_lstm_dataset.py --request .artifact-work\lstm-generated-01\production_order.local.json --device cuda
```

验证脚本通过真实 FastAPI 接口提交生产单，检查 `LSTMBlackbox` 以 `node_process` 成功执行、
事件流完整、模型卡可读取且 ONNX 通过官方 checker。默认使用临时任务目录并自动清理；如需
保留运行产物：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_lstm_dataset.py `
  --request .artifact-work\lstm-generated-01\production_order.local.json --jobs-dir outputs\minimal-lstm-blackbox-jobs
```

PyTorch 导出可变长度 LSTM 时可能输出 batch-size 通用警告；当前交付使用既有单步推理模型契约，
验证脚本会以 ONNX checker 结果作为文件有效性门禁。

## 对接已有服务

```powershell
$base = 'http://127.0.0.1:8080'
# 先按总入口生成sample-current-01；路径必须在算法服务主机可读。
$body = Get-Content .artifact-work\sample-current-01\minimal_lstm_blackbox\production_order.local.json -Raw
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

## 可选：父模型 → LSTM 微调候选 → 固定窗口评估

不覆盖本目录的原始样例，可生成到独立目录：

```powershell
& .\.venv38\Scripts\python.exe scripts\generate_minimal_lstm_dataset.py `
  --output-dir .artifact-work\lstm-candidate-demo --include-candidate
& .\.venv38\Scripts\python.exe scripts\verify_minimal_lstm_dataset.py `
  --request .artifact-work\lstm-candidate-demo\production_order.local.json `
  --candidate-request .artifact-work\lstm-candidate-demo\candidate_request.local.json
```

CUDA 验证在第二条命令追加 `--device cuda:0`。生成器额外输出三份分别固定摘要的 27 行合成轨迹：
candidate_training.parquet、retention_data.parquet、adaptation_data.parquet，以及候选请求。
新工况仅作小幅合成标签变化，不代表物理真实性或精度收益；不同生成种子不证明真实业务来源独立。

验证器先训练父模型，再调用候选预检/提交接口，检查新 AdamW、逐窗口评估、ONNX 有效性和父 ONNX 未变。
每份评估只用一个 test 窗口、4 个窗口步观测，规模用于跑通链路而非统计结论。
支持范围和团队职责见 [LSTM 候选接入说明](../../design/LSTM候选模型接入说明.md)。
