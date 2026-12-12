# 耦合基础运算 API v1.0

当前候选核对（CLOSE239，2026-11-11）：42项HTTP和22项纯算法边界双平台通过；守恒、重分配、时间对齐及异常输入沿用现有三个接口。同步结果不创建Run，recompute不自动重算。只验证有界合成数组，未进行真实多模型闭环、容量或高频实时验收。 算法与CLOSE192冻结wheel一致，未新增API；WIN01仍待审、FMU暂缓。下方历史通过数不迁移，当前证据与限制见[演进计划首节](算法服务演进计划.md)。

接口语义初版：2026-08-31；当前候选复核：2026-11-11。运行实例 `/openapi.json` 为字段权威；本指南规定单位、动作语义与团队责任。

## 1. 本轮交付与边界

算法服务已开放三个同步 POST 接口：

| 接口 | 用途 | 不包含 |
|---|---|---|
| `/coupling/conservation` | IF-01 界面质量、比焓守恒校正，可选比焓下限和马赫数检查 | 自动温度/焓换算、自动重算 |
| `/coupling/redistribute` | IF-02 各抽气口总流量残差重分配 | 反向流、负流量求解 |
| `/coupling/time-align` | 多通道 Akima 插值和可选时间积分守恒 | 在线因果插值、全阶求解器切换 |

三个接口均使用 CPU float64，同步返回 HTTP 200，不创建生产单或 Job，不需要轮询，不写入算法
任务数据库；重复提交同一输入不会产生新的业务对象。请求不接受 `device`，不要把训练 CUDA
设备目录套用到耦合计算。Python 时间对齐支持 CUDA 张量往返，但 SciPy 插值本身仍在 CPU 执行。

这是无状态的基础计算服务，不是多模型联合仿真调度器。模型连接、时间步推进、反馈迭代、
状态回滚、重算和模型切换由外部试验平台负责；前端不直接访问算法服务。
RBF 既可用于 FieldSurrogate 内部，也支持通过生产单独立拟合/交付，见[派生组件指南](非神经网络派生组件接入指南.md)；这些不是本页三个无状态耦合端点，不自动组成仿真调度器。

## 2. 单位和输入规则

### 界面守恒

- `areas`：每个单元的实际面积，m²，严格正值；不是归一化面积比例。
- `mass_flux`：kg/(m²·s)，非负；实际总流量为 `Σ(areas × mass_flux)`。
- `target_mass_flow`：kg/s，非负；算法内部做单位一致的面积换算。
- `enthalpy/target_enthalpy/lower_enthalpy`：比焓，J/kg。禁止直接传温度或单位不明的数据。
- 可选 `lower_enthalpy` 为逐单元下限；服务在截断后重新计算实际残差。下限冲突时不会宣称校正成功。
- 正的小流量计算平均比焓时保留真实权重分母，不用固定 epsilon 放大分母；最终残差和放行判断
  使用响应中的同一个实际平均比焓。是否未定义仍按实际总流量 <=1e-12 kg/s 判断。
- `mach_pred/mach_reference` 必须同时提供；超出 `mach_tol` 时返回 `recompute`，不自动执行重算。
- 数组均为长度 N 的一维数组；一次处理一个界面快照，N <= 4096，不支持隐式广播或批维。

### 抽气重分配

`flows` 和 `target_total` 均为 kg/s，不做面积加权。`ratios` 非负、总和 >1e-12，内部归一化。
候选值按 `flows + (target_total - Σflows) × normalized_ratios` 计算。
若候选产生负流量，返回原流量和 `recompute`；原流量仅用于诊断，不允许当成满足新目标的结果。

### 时间对齐

- 时间单位为秒。源时间轴严格递增，至少 3 点；目标轴严格递增，至少 2 点；每个轴最多 4096 点。
- `values` 必须为 `[T_source,D]`，单通道也用二维数组；D=1..32，输入和输出各最多 65536 个值。
- 目标范围不得超出源范围。`conservative=true` 时源/目标首尾时间必须完全相同。
- 同一通道必须使用同一单位；每个通道独立计算梯形时间积分，积分单位为“输入单位 × 秒”。
- 时间积分修正按通道触发：已在容限内的通道（包括全零通道）保持插值结果不变。需要修正但
  插值后的积分绝对值 <=1e-12 的通道无法安全缩放，仍返回 `recompute`，不进行除零或伪校正。
- `conservative=false` 只插值，所有积分诊断字段为 null。不是所有物理信号都应启用积分守恒，
  该选项由场景负责人确认。
- Akima 不保证任意数据都无过冲，也不保证因果性；该接口需要完整窗口，不属于硬实时控制循环。

所有数值必须有限且绝对值 <=1e12。阈值在 `(0,1]`；时间阈值满足 `tol_direct <= tol_scale`。
未知字段被拒绝，避免拼错参数后静默使用默认值。JSON 形状错误使用统一请求校验错误；跨字段或
数值语义错误使用耦合错误码。

## 3. 返回动作是下游门禁

| action | 含义 | 外部平台动作 |
|---|---|---|
| `direct` | 输入无需校正，或仅执行了非守恒插值 | 根据场景约束继续 |
| `corrected` | 空间质量/比焓校正后符合本次容限 | 使用返回数据，记录前后残差 |
| `scaled` | 时间积分已比例修正并通过最终检查 | 使用返回数据，记录积分变化 |
| `recompute` | 当前输出不满足约束或定义条件 | 暂停下游推进；由平台决定重算、回滚或人工处理 |

HTTP 200 只表示计算已完成，不等于物理结果可用；禁止只看 HTTP 状态码。
`reasons` 当前取值：`mass_target_not_met`、`zero_flow_energy_undefined`、
`enthalpy_target_not_met`、`mach_mismatch`、`negative_flow_candidate`、`integral_target_not_met`。
未知原因应保守阻止下游，而不是忽略。

相对残差采用 `abs(actual-target)/(abs(target)+1e-12)`。接近零的目标对相对残差敏感，
不要任意放宽容限。总流量 <=1e-12 kg/s 时平均比焓未定义，返回 null 且要求重算。
接口校正仅满足所列约束，不代表完整热力学状态已求解或真实业务精度已验收。

## 4. 错误

| 错误码 | HTTP | 处理 |
|---|---:|---|
| `REQUEST_VALIDATION_FAILED` | 422 | 必填、类型、长度或未知字段错误；读取 `error.location` |
| `COUPLING_INPUT_INVALID` | 422 | 单位相关约定、维度、数值、阈值或时间窗口不合法；修正输入 |
| `COUPLING_NUMERICAL_FAILURE` | 422 | 极端时间间隔/尺度导致数值退化；停止下游，检查源数据 |

错误不创建任务，不产生成功结果。不解析 message 文本做业务分支；使用稳定 code 与 location。
请求错误中的 `detail` 保留 loc/msg/type，不回显原始大数组、非有限数或异常对象。

## 5. 最小请求与验证

```json
{
  "areas": [2.0, 3.0],
  "mass_flux": [1.0, 1.0],
  "enthalpy": [300000.0, 300000.0],
  "target_mass_flow": 10.0,
  "target_enthalpy": 350000.0
}
```

提交到 `POST /coupling/conservation` 后，应返回 `action=corrected`、质量通量 `[2,2]`、
实际总流量 10 kg/s、平均比焓 350000 J/kg。

完整的四个可执行样例见 `sample_data/coupling_api/cases.json`：三个正常计算和一个零流量重算案例。

将上面的守恒JSON保存为`conservation.json`；抽气重分配的完整请求保存为`redistribute.json`：

```json
{"flows": [2.0, 3.0], "target_total": 9.0, "ratios": [1.0, 3.0]}
```

时间对齐的完整请求保存为`time-align.json`：

```json
{
  "source_times": [0.0, 1.0, 2.0],
  "values": [[2.0], [2.0], [2.0]],
  "target_times": [0.0, 0.5, 1.0, 1.5, 2.0],
  "conservative": true
}
```

```bash
curl -i -X POST "${BASE_URL}/coupling/conservation" -H "Content-Type: application/json" --data-binary @conservation.json
curl -i -X POST "${BASE_URL}/coupling/redistribute" -H "Content-Type: application/json" --data-binary @redistribute.json
curl -i -X POST "${BASE_URL}/coupling/time-align" -H "Content-Type: application/json" --data-binary @time-align.json
```

第二个请求应返回`action=corrected`、`flows=[3,6]`、`actual_total=9`；第三个应返回`action=direct`，五行值均为`[2]`，`source_integrals`与`result_integrals`均为`[4]`。这三个同步调用不返回训练job_id，无需调用`GET /jobs`轮询。

```powershell
# 隔离本地 HTTP 应用验证，不需要启动服务
& .\.venv38\Scripts\python.exe -B scripts/verify_coupling_api.py
# 对已启动的服务验证
& .\.venv38\Scripts\python.exe -B scripts/verify_coupling_api.py --base-url http://127.0.0.1:8080
```

## 6. 工作分配与部署验收

- 算法团队：维护计算、最终残差、边界检查、错误码、OpenAPI、样例与回归。
- 外部后端：代理三个端点，映射数据单位/变量/网格顺序，保存业务请求与结果审计，处理超时、
  重试和 `recompute`；不访问算法 Python 类，不读取内部 SQLite。
- 外部前端：展示输入单位、校正前后残差、动作和重算原因；未知或不可用结果不显示“耦合成功”；
  同步计算不进入训练任务轮询界面。
- 外部试验平台：推进模型与时间步，管理反馈迭代、收敛、回滚/重算，禁止自动使用诊断结果。
- 运维：入口网关设置请求体上限（建议起始值 4 MiB）、并发和超时限制；数组上限不等于原始
  HTTP 请求体上限。同步 CPU 运算会竞争服务资源，生产前需与训练并行压测，必要时部署独立实例。

目标机必须执行四个 API 样例、异常输入、前后端动作联调，以及延迟/并发测试。当前不承诺跨机
高频耦合的端到端实时性；网络超时也不代表平台已回滚模型状态。
