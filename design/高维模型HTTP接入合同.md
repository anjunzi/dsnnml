# 高维模型 HTTP 接入合同

本合同对应 `dsnnml/coupling/high_fidelity.py`，协议名为 **`dsnnml-steady-model-v1`**。
真实 CFD 或低维发动机程序需要由桥接服务实现这些接口。当前适配器接收同步、有限大小的 JSON 面元数据；求解器内部可以保留高维状态，不要求把整个体网格状态传入耦合组。

`preflight` 成功只表示接口、身份和端口合同可用。`source_kind="real_solver"` 是来源声明；`engineering_validated` 始终为 `false`，不能由连通检查自动取得真实精度、工程验收或 ROM 替换资格。

## 1. 注册模板及四节点连接

模板：`configs/altitude_coupling.registry.template.json`。

| 节点 | 实现 | 输入 → 输出 |
|---|---|---|
| `boundary` | `mass_flow_inlet` | 目标正向质量流量 → 指向域内的负法向质量通量、总焓数组 |
| `cfd` | 外部 `altitude_cfd` | 指定质量通量、总焓 → 截面密度、速度、总焓、绝对静压数组 |
| `summary` | `surface_summary` | 截面场 → 有符号质量流量、质量加权总焓与静压 |
| `engine` | 外部 `altitude_engine` | 截面质量流量、总焓、静压 → 新的目标质量流量 |

模板的端点、模型版本、求解器名称/版本、算例和网格摘要故意留空。两面几何、密度 `1.2 kg/m³`、总焓 `300000 J/kg`、容差和预算仅为接口占位示例，必须替换为真实工况。不能把这份模板当作已标定的高空试验算例。

实际面元数、`face_ids`、面积、法向和顺序需与桥接程序一致，同时修改模型端口、算子端口和状态变量的 `shape`。入口与出口可以是不同截面；入口法向指向高维域外，故正向流入对应负通量。算子输出的 `geometry_sha256` 标识它收到的几何记录，与外部模型注册的 `mesh_sha256` 作用不同，不要求二者相等。

模板仅规定边界重构的 `mass`、`energy` 两项必需守恒指标，容限均为 `1.0`。其指标定义为 `absolute_error / allowed_error`，通过条件为 `<= 1`。它们不覆盖完整发动机、热源、抽气和高维域的总守恒；实际桥端提供相应指标后，在 `conservation_requirements` 中增加对应节点、指标名与明确阈值。

注册为受信任的服务器本地配置；公共求解请求只选择已登记的组、初值和幂等键，不能传入任意 URL 或命令。根对象严格只有 `schema_version`、`models`、`groups`，不加入 `_notes` 字段。

```bash
# 只检查缺项，不联系模型；未填模板预期返回 blocked、退出码 2
python -m dsnnml.coupling.cli check-registration \
  --registry configs/altitude_coupling.registry.template.json

# 填好真实配置和凭据后才进行只读在线检查
python -m dsnnml.coupling.cli preflight \
  --registry /absolute/altitude.registry.json \
  --evidence-dir /absolute/dedicated/coupling-evidence --group altitude_steady
```

`check-registration` 是完整性检查；`load_runtime` 还检查字段、端口、绑定及数值格式。两者均不能证明真实模型已经计算成功。

## 2. 固定身份、请求头和公共 JSON 字段

模板的 `model_id` 必须等于它在 `models` 中的键。如果替换模型 ID，也需同步修改节点的 `model` 引用。

注册字段 `token_env` 指向服务器环境变量。适配器只从该变量读取令牌，不把令牌写进注册 JSON 或运行回执。模板分别使用 `DSNNML_ALTITUDE_CFD_TOKEN` 和 `DSNNML_ALTITUDE_ENGINE_TOKEN`；无令牌鉴权的受控服务可显式设置 `token_env: null`。

每次请求都发送：

```http
Accept: application/json
X-DSNNML-Request-ID: <本次请求唯一ID>
Authorization: Bearer <从注册的环境变量读取的值>
```

最后一行只在配置 `token_env` 时存在。所有成功响应必须为 HTTP `200`、`Content-Type: application/json`。适配器不跟随重定向、不继承环境代理、不自动重试执行或提交请求。

**下面的公共响应对象 `R` 必须出现在每一个成功响应中。** 表中各接口的“响应增加字段”与 `R` 合并成完整 JSON 对象，不能作为嵌套 `result` 返回。

```json
{
  "schema_version": "dsnnml-steady-model-v1",
  "request_id": "<原样回传X-DSNNML-Request-ID>",
  "model_id": "altitude_cfd",
  "model_version": "<固定模型版本>",
  "solver_name": "<固定求解器名称>",
  "solver_version": "<固定求解器版本>",
  "case_sha256": "<64位小写十六进制摘要>",
  "mesh_sha256": "<64位小写十六进制摘要>",
  "source_kind": "real_solver"
}
```

`source_kind` 只能是 `real_solver`、`reference` 或 `simulation`，且与本地注册一致。所有 POST 请求也携带上述公共字段，另增加 `session_id`。因此 **公共 POST 对象 `Q = R + {"session_id": "<适配器会话ID>"}`**；其 `request_id` 是当前请求 ID，而不是复用某个之前响应的 ID。所有 GET 请求无 JSON 请求体，通过请求头传递本次请求 ID。

## 3. 接口请求与响应

路径由注册的 `base_url` 直接追加，例如 `base_url=http://host:9000/altitude` 对应 `/altitude/evaluate`。下列 JSON 中 `<...>` 表示待替换内容；数值和两面形状仅展示字段，不是实测结果。

### GET `/health`

请求无正文。响应为 `R` 加：

```json
{"status": "ready"}
```

任何其他状态都不能通过在线检查。

### GET `/capabilities`

请求无正文。有状态 CFD 模板的响应为 `R` 加：

```json
{
  "state_mode": "checkpoint_restore",
  "operations": ["evaluate", "checkpoint", "restore", "commit"],
  "restore_semantics": "quiescent_checkpoint",
  "inputs": {
    "mass_flux": {"unit": "kg/(m^2*s)", "shape": [2]},
    "total_enthalpy": {"unit": "J/kg", "shape": [2]}
  },
  "outputs": {
    "density": {"unit": "kg/m^3", "shape": [2]},
    "velocity": {"unit": "m/s", "shape": [2, 3]},
    "total_enthalpy": {"unit": "J/kg", "shape": [2]},
    "static_pressure": {"unit": "Pa", "shape": [2]}
  }
}
```

无状态模型改为 `state_mode="stateless"`，正常计算必需 `evaluate`。若要在超时后确认远端任务已停止，还需将 `quiesce` 加入 `operations` 并返回 `quiesce_semantics="cancel_and_fence"`。发动机节点的端口必须与模板中的标量端口一致，标量形状为 `[]`，不是 `[1]`。

### POST `/checkpoint`

请求为 `Q`，没有增加字段。有状态模型响应为 `R` 加：

```json
{
  "checkpoint_id": "<该会话的不可变检查点ID>",
  "state_sha256": "<实际检查点状态的64位小写SHA256>",
  "quiescent": true
}
```

检查点应包括恢复数值状态所需的所有内容，并在本次组计算结束前始终可恢复，包括某个模型已经 `commit`、但组中另一个模型提交失败的情况。不能把文件存在等同于状态可恢复。

无状态适配器的 checkpoint 是本地会话标记，不发这个 HTTP 请求。

### POST `/evaluate`

请求为 `Q` 加：

```json
{
  "evaluation_id": "<run_id:iteration:node_id>",
  "inputs": {
    "mass_flux": [-2.0, -2.0],
    "total_enthalpy": [300000.0, 300000.0]
  },
  "input_units": {"mass_flux": "kg/(m^2*s)", "total_enthalpy": "J/kg"},
  "input_sha256": "<按第4节计算的输入摘要>",
  "issued_at": "<带时区的ISO8601时间>",
  "timeout_seconds": 300.0
}
```

桥端必须将这次调用作为稳态试算，不擅自推进物理时间。请求的 `timeout_seconds` 是剩余预算，可能小于注册值；服务应在期限内结束或提供可核实的停止与恢复路径。

响应为 `R` 加：

```json
{
  "evaluation_id": "<原样回传本次evaluation_id>",
  "input_sha256": "<原样回传已核对的本次输入摘要>",
  "solver_exit_code": 0,
  "converged": true,
  "internal_residuals": {"continuity": 1e-8, "energy": 1e-8},
  "completed_at": "<带时区的ISO8601时间>",
  "outputs": {
    "density": [1.2, 1.2],
    "velocity": [[1.6666666666666667, 0.0, 0.0], [1.6666666666666667, 0.0, 0.0]],
    "total_enthalpy": [300000.0, 300000.0],
    "static_pressure": [102000.0, 102000.0]
  },
  "output_units": {
    "density": "kg/m^3", "velocity": "m/s",
    "total_enthalpy": "J/kg", "static_pressure": "Pa"
  },
  "diagnostics": {}
}
```

要求 `solver_exit_code` 是整数，`converged` 是布尔值，`internal_residuals` 是非空、非负且有限的数字映射。适配器核验这些字段；各方程实际收敛阈值由固定求解器和算例合同决定。`converged=false` 不能提交。时间必须带时区，默认允许两端时钟偏差最多 120 秒；版本、请求或输入摘要不符，以及旧完成时间会拒绝使用。

`diagnostics` 可增加 `conservation_residuals`，例如 `{"mass": 0.05, "energy": 0.02}`。增加前须约定指标定义与单位；若沿用边界算子的归一化定义，通过阈值才是 `1.0`。不能把原始相对残差直接套用这个阈值。

### POST `/restore`

请求为 `Q` 加：

```json
{
  "checkpoint_id": "<原始检查点ID>",
  "state_sha256": "<原始检查点状态摘要>",
  "abort_evaluation_ids": ["<可能仍在执行的试算ID>"]
}
```

`abort_evaluation_ids` 可以为空。响应为 `R` 加：

```json
{
  "checkpoint_id": "<必须与请求相同>",
  "state_sha256": "<必须与请求相同>",
  "restored": true,
  "quiescent": true
}
```

`quiescent=true` 必须表示旧试算已停止，之后不会再次写入刚恢复的状态。仅覆盖一个状态文件、后台求解仍在运行时，不得返回成功。恢复使用独立的 `recovery_timeout_seconds`，即使整个求解预算已经耗尽也会尝试；确认不足则组状态为 `state_unknown`。

### POST `/commit`

请求为 `Q` 加：

```json
{"evaluation_id": "<最后一轮已验证收敛的试算ID>"}
```

响应为 `R` 加：

```json
{"evaluation_id": "<必须与请求相同>", "committed": true}
```

适配器只允许提交本次会话中验证成功的试算。组采用顺序提交和失败补偿恢复，不承诺分布式原子提交。无状态适配器 commit 为本地记账，不发此 HTTP 请求。

### POST `/quiesce`（无状态模型发生不确定请求后）

仅当能力接口声明 `quiesce` 和 `cancel_and_fence` 时调用。请求为 `Q` 加：

```json
{"abort_evaluation_ids": ["<试算ID，按字典顺序排列>"]}
```

响应为 `R` 加：

```json
{
  "session_id": "<原样回传当前session_id>",
  "resolved_evaluation_ids": ["<与请求数组完全一致>"],
  "quiescent": true
}
```

无状态不代表没有在途任务。执行请求超时、响应不确定或身份校验失败后，未取得这个停止确认，适配器保持 `state_unknown`；不会换个试算 ID 继续调用。成功停止确认也不是重新计算的自动授权。

## 4. 摘要与数值规范

- `case_sha256`、`mesh_sha256` 固定为实际不可变算例和网格的 SHA-256，使用 64 位小写十六进制。多文件算例应先建立不可变清单，约定路径顺序和内容摘要，再对该清单的确定字节计算摘要；保留清单以便核对。
- 输出数组严格按注册形状、面元顺序和单位返回，不广播、不自动换单位，不接受字符串数字、布尔数值、NaN 或 Infinity。
- 下述 `input_sha256` 算法与当前 Python 实现完全对应；不是任意 JSON 序列化都等价，也不宣称采用 RFC 8785。跨语言桥接需对齐浮点数和 Unicode 转义，或调用同一 Python 序列化逻辑。

```python
import hashlib
import json
import numpy as np

identity_names = (
    "model_id", "model_version", "solver_name", "solver_version",
    "case_sha256", "mesh_sha256", "source_kind",
)
identity = {name: request[name] for name in identity_names}
normalized_inputs = {
    name: np.asarray(value, dtype=np.float64).tolist()
    for name, value in request["inputs"].items()
}
payload = {
    "inputs": normalized_inputs,
    "input_units": request["input_units"],
    "identity": identity,
}
encoded = json.dumps(
    payload, sort_keys=True, separators=(",", ":"),
    ensure_ascii=True, allow_nan=False,
).encode("utf-8")
expected_sha256 = hashlib.sha256(encoded).hexdigest()
assert expected_sha256 == request["input_sha256"]
```

`request_id`、`evaluation_id`、时间和会话字段不参与此输入摘要，但分别校验。检查点 `state_sha256` 标识实际可恢复的状态，不以 `input_sha256` 代替。

## 5. 当前边界与真实接通所需资料

当前路径为稳态顺序耦合，支持固定松弛/Aitken，按未松弛残差及必需守恒项判断收敛。它不自动生成 CFD 工况、不支持任意求解器裸接口，也不执行瞬态协同仿真或自动 ROM 替换。当前求解组的状态元素总数上限为 65536；大型体场应留在求解器内部，本合同传递已选截面。桥端返回面数组属于接口结果，不据此认定整场精度。

真实接通至少需要：可达的桥接端点及所需凭据；固定求解器和模型版本；可核对的算例、网格、物性与边界资料；真实截面几何和端口顺序；实际停止/恢复能力；已确认的内部收敛、全系统守恒和性能量验收标准。

端口及内部收敛通过后，仍需保存真实调用结果、整体耦合收敛、目标硬件成本和独立工况误差。随后才能评估 ROM 的精度、守恒、使用范围、端到端加速和回退条件。

可执行的软件参考链路位于 `examples/altitude_coupling/reference_bridge_demo.py`。其所有外部模型调用都明确标记 `reference`，报告范围为 `reference_integration_only`，不能转记为真实 CFD 接通证据。
