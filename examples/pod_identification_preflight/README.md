# POD 辨识数值前提校验样例

此样例生成三个最小合成 NPZ、独立数值检查请求 request.json 和完整生产单预检请求 production-order.json。以下命令只校验，不调用会拟合登记的 `POST /pod-identifications` 或会执行订单的 `POST /production-orders`。

使用项目现行 Python 3.8.20 环境，从仓库根运行；Windows显式使用`.venv38/Scripts/python.exe`，Linux使用已核对的3.8解释器。输出目录必须不存在，Python3.12仅留存、不用于当前验收：

```powershell
& .\.venv38\Scripts\python.exe -B -m examples.pod_identification_preflight.prepare_request --output .artifact-work/pod-inspection-example-01
$base = 'http://127.0.0.1:8000'
$request = '.artifact-work/pod-inspection-example-01/request.json'
$report = Invoke-RestMethod -Method Post -Uri "$base/pod-identifications/validate" -ContentType 'application/json' -InFile $request
$report | ConvertTo-Json -Depth 100
```

该命令不启动服务；连接已由维护者提供的算法服务。请求中的路径是文件在**服务所在主机**的已授权绝对本地路径；远程服务需要外部后端先物化文件、保持版本与摘要，再更新 URI。不能发送调用方电脑的路径指望服务自动下载。

### 五文件与受控 S3 输入

默认仍生成固定基底＋一条训练＋一条验收。可显式生成固定基底＋两条训练＋两条验收（每条三步，数值和来源组分别独立）：

```powershell
& .\.venv38\Scripts\python.exe -B -m examples.pod_identification_preflight.prepare_request --output .artifact-work/pod-identification-five-01 --trajectories-per-role 2
```

生成器只写合成数据和请求，不进行辨识。当前S3生产入口已支持专用基底/轨迹NPZ，维护者须逐对象登记、准备固定版本；将生成的`production-order.json`所有引用改为真实S3固定版本URI，完整metadata/业务version/摘要保留，使用CPU/runtime_policy/bundle。实际提交会做最小二乘辨识，但不拟合基底、不使用epoch优化器。独立`/pod-identifications/validate`仍仅接本地物化文件，不直接读S3。S3失败retry已限定接通完整直接阶段复用，需数值状态、专用停止及逐代Run凭据；证据不足或阶段不完整时拒绝，不重新辨识、不借其它祖先；详见[S3接入指南](../../design/S3生产输入接入指南.md)。

请求外壳为 `basis`、`training[]`、`evaluation[]` 和 `sample_period_seconds`，与既有辨识构建请求相同；完整坐标、单位、角色、组和固定摘要已经写入 request.json。本例 n=2、r=1、m=1、p=1，训练及验收各三步，周期 0.25 秒。数据由显式标量算式生成，不使用模型或拟合；不是实际实验或业务资格证据。

成功响应 HTTP200 的关键字段示例：

```json
{
  "contract": "pod-identification-numerical-inspection-v1",
  "design": {
    "scope": "training_design_only",
    "basis_orthonormal": true,
    "numerical_prerequisites_verified": true,
    "design_rank": 3,
    "design_width": 3,
    "transition_count": 3,
    "training_performed": false,
    "full_execution_verified": false
  },
  "estimated_work": 77,
  "cross_file_consistency_verified": true,
  "training_performed": false,
  "full_execution_verified": false,
  "physical_provenance_verified": false
}
```

这是节选，完整响应还包含来源身份、中文说明、实际条件数及阈值。检查不会求解权重、评估预测误差、登记制品或创建 Run；不返回模型文件或下载地址。报告不是可重复用于跳过重验的凭证。

| 结果 | HTTP / 代码 | 处理 |
|---|---|---|
| 数值前提通过 | 200 | 显示范围与未验证事项；不自行放宽统一订单的 submission_ready |
| 结构或数值不合格 | 422 / REQUEST_VALIDATION_FAILED 或 POD_IDENTIFICATION_INSPECTION_INVALID | 核对请求、文件、分组和激励条件，不补默认值伪造通过 |
| 共享槽繁忙 | 503 / POD_IDENTIFICATION_INSPECTION_BUSY | 未执行本次检查，不排队；稍后主动重验 |
| 子进程超时 | 504 / POD_IDENTIFICATION_INSPECTION_TIMEOUT | 已停止本次数值计算，核对规模后显式重验；不是后台仍在运行 |

与原 POD 计算共用每个服务进程一个槽，CPU 子进程最长 30 秒、请求/报告各 2 MiB；父进程读取并复验来源字节，因此不是整个 HTTP 请求 30 秒 SLA。来源授权及物化由外部后端负责；前端区分文件、整单输入、数值前提和最终业务验收。最终拟合会重新核验自身最小二乘谱，阈值附近可能与检查 SVD 有数值差异。

## 完整生产单只预检

生成器同时复用仓库固定辨识配方写入 production-order.json。完整订单预检已自动串接文件、整单输入、数值前提和Shape说明，无需先调用独立检查再上传旧报告：

```powershell
$preview = Invoke-RestMethod -Method Post -Uri "$base/production-orders/validate" -ContentType 'application/json' -InFile '.artifact-work/pod-inspection-example-01/production-order.json'
$preview.pod_numerical_validation | ConvertTo-Json -Depth 100
$preview.checks | Where-Object name -eq 'pod_numerics' | ConvertTo-Json -Depth 100
# 不调用 POST /production-orders；本例不启动正式辨识订单。
```

本例全部提交前输入/数值检查通过后，数值阶段为passed、numerical_prerequisites_verified=true；checks中的pod_submission汇总为passed，顶层valid=true、submission_ready=true，但完整执行仍false。汇总列出已核验绑定与运行后待验的执行、轨迹误差、验收和交付；原单文件告警不删除。数值不合格/来源证据不一致时统一接口返回HTTP200、valid=false；忙/超时为数值warning、report=null、submission_ready=false，前置失败则not_applicable且不派发CPU工作。其它模型或更早拒绝时pod_numerical_validation为null。不能把HTTP200或Shape passed当最终成功；报告不是免检证明。本例仍只预检，不启动正式辨识或拟合。

已有[五类单文件样例](../pod_dataset_preflight/README.md)只证明单文件规则；其中常量辨识轨迹不具有满秩激励，不应拿它替代本例。统一规则见[API规范](../../design/API接入总规范.md)和[数据规范](../../design/数据集与数据库对接规范.md)。
