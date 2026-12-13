# DSNNML gRPC 推理服务

## 0.1.18：Python SDK 指定推理卡

训练、交付前回读、SDK 推理是三个独立选择。默认 `InferenceEngine()`、服务启动参数和交付前数值回读仍用 CPU；未增加 HTTP/gRPC 选卡参数。只有 SDK 可显式指定 `cuda:N`（进程可见的逻辑卡号，不接受 `auto`、`gpu` 或无编号的 `cuda`）。每个引擎绑定一张卡，不做多卡并行。现有基准、敏感性及无状态过渡分析适配器仍要求 CPU 引擎。

**环境**：现有 20261213.1 环境包提供的是 CPU 版 ONNX Runtime，即使其中 GPU 镜像可以训练，也不能据此启用 CUDA 推理。请在独立、受控的 Linux x86-64 SDK 环境使用经复核的 [onnxruntime-gpu 1.19.2](https://pypi.org/project/onnxruntime-gpu/1.19.2/) **替代** CPU 版，不能在同一 site-packages 混装。不要原地改服务镜像、依赖锁或替换过审文件。验收使用 Python 3.8、PyTorch 2.4.1+cu121、CUDA 12 / cuDNN 9（[匹配表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)），cp38 Linux x86-64 wheel 的 SHA-256 为 `b4a8562e1e6f1912870c60bfaf8233c82b86e5b93ae39f211b650ac0f2015430`。仅限可信模型，独立 SDK 的环境以自身实测为准。

示例：下载并核对本服务 LSTM step 模型，放在任务卷外的 `step.onnx`。实际业务请替换示例输入。

```python
import numpy as np
from dsnnml.inference import InferenceEngine

engine = InferenceEngine(device="cuda:0")
model = engine.register_model("sample", "step.onnx")
session = engine.create_session("sample")
try:
    y, latency_us = engine.step(session.session_id, np.ones(model.input_dim, dtype=np.float32))
    print(y, engine.execution_info("sample"))
finally:
    engine.close_session(session.session_id)
```

图像不是向量，不可直接交给 `InferenceEngine.predict`。下面使用已核验的 ResNet-18 下载字节；输入为 uint8 NCHW，不重复归一化。

```python
from pathlib import Path
import numpy as np
from dsnnml.inference import CudaOnnxSession

session = CudaOnnxSession(Path("resnet.onnx").read_bytes(), device="cuda:0")
logits, = session.run(["logits"], {"images": np.zeros((2, 3, 32, 32), dtype=np.uint8)})
print(logits.shape, session.execution_info())
```

SDK 检查实际 provider 和设备绑定，关闭运行失败后的自动回退。第一次推理需可写临时目录：从本次执行的 ORT profile 读取算子名，清理临时记录。只有拷贝或没有 CUDA 计算证明时拒绝返回，首次执行失败后请重建引擎。成功后 `cuda_ops`、`cpu_ops` 是首次执行的去重算子名，不是耗时占比，后续调用不重复采集。部分形状计算可能留在 CPU；不承诺全图 GPU。卷积工作区采用受限模式，不代表限制总显存或满足性能指标。

## 独立推理与维护任务卷（2026-12-06，D143）

独立推理服务不能直接共用以`maintainer_supervisor init --maintenance`登记的任务卷。`--model`来源、`--registry-dir`及`--transition-dir`位于该卷或其子目录时，启动明确拒绝（CLI退出2、不监听）；经符号链接指回该卷也拒绝。请通过既有交付流程取得**卷外独立副本**，并使用独立的模型登记与双轨状态目录，不要自行移走任务原件或检查点。

同一限制落在SDK共享的`InferenceEngine.register_model`、模型登记和双轨持久存储入口，不只是CLI参数检查。标记损坏、版本未知、无法读取、重定向或超限时不猜测为普通目录。标记最多4096字节，每条路径最多128层祖先，同时检查原路径与解析后的路径；读取标记造成的atime变化不当作修改，文件身份、大小及修改时间变化仍拒绝。

运行中的双轨持久访问重新检查目录边界；发生此类存储错误，沿原规则使控制器失效，不推进步数或写入状态，不能仅修复标记后继续旧控制器。初次错误沿原gRPC `INVALID_ARGUMENT`存储错误合同，后续对失效控制器为`FAILED_PRECONDITION`；重新恢复仍须通过原身份/摘要/版本检查。普通目录、合法旧非维护登记合同及已取得的卷外独立副本保持原行为；**旧合同不因此取得新维护能力**。

D143 Linux Python3.8实际42项通过：新增13项真实CLI/RPC（含运行中损坏拒绝）、原登记12、双轨存储8、模型身份7、双轨跨进程恢复2；不包含训练。初次误监听、atime误拒绝及异常类型未接入控制器失效的失败均已留证。未改变gRPC消息、训练或严格恢复协议。该路径检查不是持久使用租约，不保证任意宿主程序、硬链接、bind别名或恶意目录替换的隔离；完整使用协调和实际维护链仍未完成，不能据此隔离/删除制品。见[当前计划](../../design/当前推进计划-20261124.md)。

134批固定124候选补验：SQLite写入未提交、提交后未响应两种真实测试进程退出窗口，两平台均通过；Linux独立入口冲突配置/预先导入拒绝和SDK宿主环境不变一并验收。Windows8通过/16平台跳过、Linux24通过，不包含训练、部署或断电验收。[证据与下一步](../../design/算法服务演进计划.md)。

133批固定124候选补验：响应丢失/取消/最近步重放5项、持久控制器5项、真实CLI持久恢复2项，两平台各12通过，无训练。回环故障注入与测试自有进程重启不等于真实断网、断电或任意存储故障；[实际结果与剩余范围](../../design/算法服务演进计划.md)。本批只校准说明，不修改协议或模型执行。

125批固定124候选补验：存储、快照、不可变登记及真实gRPC登记重启两平台各55项通过（其中Field/TPE读取守卫为明确的非数值验证）。已登记模型使用保存字节，外部原文件变化不替换版本；完整登记损坏拒绝启动，未发布pending目录保留但不加载。普通Session仍不跨重启；CAS版本校验不是多活租约，不改变单活要求。无接口改动、不训练、不安装部署；[候选、实际分组与限制](../../design/算法服务演进计划.md)。旧113结果不转移为124资格。

121批接入口径校准：120批已补固定113候选的两个实际事务退出窗口；121批再验响应丢失/取消、最近步重放、存储异常与持久CLI恢复。当前双轨支持最近一个成功步的原请求重放；是否跨服务重启保留取决于是否显式配置持久目录。下文旧内存模式说明已据源码纠正，不新增接口或训练能力；实际结果和候选摘要见[演进计划](../../design/算法服务演进计划.md)。

## Linux 启动约束（2026-10-30）

2026-11-01 同日第二次确认重验：现有27项专项全部通过（19.40秒，退出0），无需改动实现。回执 `.artifact-work/grpc-policy-reconfirm-20261101-r2.xml` SHA256 `47e9ed2b498b7563410934551fb290cd48725b34e51396ff891f3976787e0467`。仅本机合成推理，不训练、安装或部署；不重复累计测试数量，不代替8项恢复专项或93冻结候选资格。

2026-10-31 按用户确认在既有 Linux Python 3.8 环境重验：22项入口策略、8项固定恢复检查全部通过。生产实现未重复修改；本轮证据及未验证边界见[当前计划](../../design/算法服务演进计划.md)。这是工作区专项结果，不代表全版本或生产部署资格。

2026-11-01 再次核对本次确认：既有实现符合限定范围，无需重复修改。Linux Python 3.8 实跑入口策略22项、切换示例2项、双轨示例3项，共27项通过（19.31秒）；回执 `.artifact-work/grpc-confirm-20261101.xml`，SHA256 `cbc04e8e00f73f8ce7bf90eb180f96973bf28c0461c3671edc7aebac446007c6`。本次未重跑上述8项恢复专项，不将历史结果计作本轮通过，也不并入冻结74候选矩阵；仅新建测试目录和本机临时端口，无训练、安装、部署或依赖变化。

独立服务和验收入口在导入 gRPC 前配置 `GRPC_ENABLE_FORK_SUPPORT=0`。未设置时仅为当前进程设置；已有值不是字面量 `0`（包括空串、`false`、`1`），或 gRPC 已被导入时，明确拒绝启动，退出码为 2，不覆盖配置。新进程仅支持 `spawn` 或 `fork` 后立即 `exec`；不支持 `fork` 后继续使用继承的 gRPC 状态。本约束不是拦截所有操作系统进程创建的沙箱。

以下是外部部署人员的调用示例，本文不会自动安装或启动生产服务：

```bash
GRPC_ENABLE_FORK_SUPPORT=0 python -m scripts.serve_inference \
  --registry-dir /srv/dsnnml/models --transition-dir /srv/dsnnml/transitions \
  --host 127.0.0.1 --port 50051
```

首次登记还需传 `--model id=/path/to/model.onnx`。两个持久目录须独立、单活。SDK 导入及嵌入式调用不修改宿主环境；宿主负责在任何 gRPC 初始化前明确配置，并使用全新进程。不要在已运行的宿主中补设环境变量来宣称约束已经生效。

固定微型 CPU 验收入口：`python -m scripts.run_grpc_acceptance --output-dir NEW_DIRECTORY`。拒绝覆盖已有输出，使用合成 ONNX 和临时回环端口，不训练、不安装、不部署。覆盖登记重启、提交前/提交后测试子进程退出及持久双轨重放；保存异常另含模拟故障检查。运行回执与资格边界见[当前计划](../../design/算法服务演进计划.md)。这不保证任意 fork 安全、断电恢复、恰好一次外部业务副作用或生产性能，也不开放 Linux TPE 监督执行。

## 当前对外接入索引（2026-10-24）

HTTP与gRPC职责、全部RPC分组和Python调用骨架见 [API接入总规范](../../design/API接入总规范.md)。线缆字段以本目录proto为准；普通会话与双轨的持久性不同，下方o-7显式持久模式覆盖早期“仅内存”范围。此服务不是业务资产库，安全网关/业务审批由外部负责；不能将原生CNN多维网格直接当二维向量Predict调用。

## 双轨持久模式（2026-10-07）

o-7新增显式持久模式：`python -m scripts.serve_inference --registry-dir MODEL_DIRECTORY --transition-dir TRANSITION_DIRECTORY --host 127.0.0.1 --port 50051`。首次用既有`--model id=path.onnx`登记两侧模型；后续从登记目录按原ID/摘要加载。两个目录必须独立且不能互相包含，均由算法服务管理；不迁移旧库、不配置TTL。默认未传transition-dir仍为内存会话，普通CreateSession不因此持久化。

持久模式启动时恢复活跃双轨ID；step在响应前同步保存两侧状态、步号/时间及最近响应。显式CloseTransition写关闭标记，停服务仅释放本进程会话。部署须保证同目录单活；新启动会认领版本并使旧控制器失效，不支持多活负载均衡。损坏/缺模型身份/超限记录会阻止启动，不静默跳过或从零恢复。新进程客户端持原transition_id可Get/重试最近同请求/继续，关闭ID不能复活。

除成功响应后重启及关闭后重启外，现有专项覆盖 SQLite 写入未提交、已提交但尚未返回响应这两个测试子进程退出窗口：重开显式持久双轨后恢复最后提交状态，同一最近请求安全重放、不重复推进。实际本轮结果见当前计划；不等于断电、任意存储故障、跨平台逐位保证或生产网络/TLS验收。当前仍明文，真实暴露由外部安全网关负责。容量为单快照16MiB、状态8MiB、有效载荷总64MiB和256记录（含关闭标记），不保证SQLite文件硬上限，也未自动清理关闭标记。

双轨完整调用顺序、错误后查询及重试边界见[双模型接入说明](../../design/双模型平滑评估接入说明.md)。可执行无训练样例：`python -m scripts.run_transition_example --output-dir NEW_DIRECTORY`（仅本机临时端口，拒绝覆盖目录）。l-6已验证真实预置/自定义LSTM各2 epoch CPU交付物；不代表物理稳定或生产验收。

## 双轨有状态平滑（LIB-01l-4，2026-10-04）

以下为早期内存模式说明。显式传入 `--transition-dir` 时，以前文持久模式为准：重启可恢复最近已提交响应；普通会话与未配置持久目录的双轨仍不会因此持久化。

双轨在锁内启动、每侧推理返回后及提交前检查gRPC取消。提交前观察到取消则两侧状态和步号不推进；原生ONNX调用仍不能被此检查抢占。最后检查之后才发生的断线/取消可能已提交，此时应保留原请求按最近步重放规则处理；不能以客户端取消断定服务端回滚，也不是外部业务副作用的恰好一次保证。停止回收需等待在途原生调用返回。

在原InferenceService上追加CreateTransition/GetTransition/StepTransition/CloseTransition；原方法及字段号不变。CreateTransition显式指定两侧已登记模型ID/SHA256、同序变量/单位、窗口c1/c2和initial_state_policy="zero"。创建独立零状态双轨，不接管已有Session、不认证物理语义。

StepTransition必须显式提供expected_step（首步0）和time_value（新步严格递增），inputs同送双方。全部输出与下一隐藏状态验证后共同提交；返回混合outputs、两侧实际身份/输出和completed_step。最近成功步的同序号、同时间、同float32输入字节请求返回原响应副本，不再次推理；不同内容、更旧步或跳步FAILED_PRECONDITION，缺字段INVALID_ARGUMENT。仅保留最近一条响应；内存模式重启丢失，显式持久模式可恢复，关闭后两种模式均不再允许重放；原latency_us也原样返回，不代表重放延迟。时间仅决定混合权重，不是动力学积分dt，也不认证模型训练采样间隔。

GetTransition返回next_step和可选last_time，不暴露底层session ID。响应丢失后应停止发送新步，保留原transition_id、expected_step、time_value和inputs；可先查询，再原样重试最近请求：未提交则执行，已提交且仍是最新步则返回保存的响应，不重复推进。不同内容或更旧步不能用来补取历史输出；未知/已关闭ID返回NOT_FOUND，不自动换ID或重置会话。仅内存模式重启丢失记录，显式持久模式可恢复最近已提交记录和响应。CloseTransition释放双方状态，持久模式还保存关闭标记；最多16个双轨、每个2048步，完成后需关闭。server.stop返回的事件在双轨回收结束后才完成。

双轨状态仅驻留内存，服务重开不恢复；仍沿用现有明文gRPC，不新增TLS/权限或原生推理硬超时。真实本机临时端口与微型有状态ONNX、原gRPC/协议快照联合12 passed/2.34秒，3条既有LSTM导出警告，非部署或真实业务模型验收。

本文面向平台后端、部署工程师和外部 Runtime 开发。权威线缆契约是
[inference.proto](protos/inference.proto)。
当前测试、交付和目标机待验收边界见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。

## 外部后端重试示例：先确认原步，再发送下一步

重启后的状态取决于事务是否已经提交，不能仅凭“连接断开”判断：

| 测试窗口 | 恢复后的服务端状态 | 外部调用方处理 |
|---|---|---|
| SQLite已经写入但事务尚未提交时进程退出 | 保留上一已提交步；未完成步不进入持久状态 | 保留原ID/序号/时间/输入，重试该步，成功后再推进 |
| SQLite提交完成但内存更新/响应尚未完成时进程退出 | 恢复新提交步及其最近响应 | 原样重试最近请求，取回保存响应，不重复推理 |
| 已关闭的持久ID重启后再次使用 | 仍为已关闭，不恢复为活跃会话 | 处理NOT_FOUND，不自动新建ID冒充原会话恢复 |

前两种情况由本机回环gRPC及真实测试进程终止验证，不保证断电、磁盘损坏、外部业务副作用或多活安全。算法服务拥有双轨持久库；外部团队维护调用记录，不重写其步号、摘要、状态或关闭标记。

沿用已建立的stub和真实transition_id，保存原请求的序号、时间与输入。以下示例只演示查询及一次显式重试，不是无限重试策略：

```python
from dsnnml.inference import inference_pb2 as pb

# 这是此前响应丢失的原请求，值须来自调用方保存的记录。
request = pb.TransitionStepRequest(
    transition_id=transition_id, expected_step=0, time_value=0.0, inputs=[0.0])
info = stub.GetTransition(pb.TransitionRef(transition_id=transition_id), timeout=5)
if info.next_step not in (request.expected_step, request.expected_step + 1):
    raise RuntimeError("当前步与原请求不匹配，停止自动推进并核对调用记录")
response = stub.StepTransition(request, timeout=5)
assert response.completed_step == request.expected_step
# 保存并确认response后，才按业务输入准备下一步；不要改原请求来绕过冲突。
```

查询不是锁：查询和重试之间若有其它调用推进，仍可能返回冲突。每个transition_id应由一个有序调用方协调；后端负责保存原请求/响应、处理超时与冲突，不直接修改算法持久库。前端应把“请求取消/响应未收到”与“服务端未提交”分开显示，不提供自动重置来掩盖未知结果。持久化保存错误会使旧控制器失效，即便保存可能已经提交；须由服务维护者重新加载并核验持久状态，不能继续使用失效控制器，也不能把重建新ID当作原ID恢复。

## 1. 定位

模型发布后可按实时性选择两条路径：

| 路径 | 适用场景 | 延迟口径 |
|---|---|---|
| ONNX 内联（FMU wrapper 规划中） | 1 ms 等硬实时主循环 | 进程内推理，不含网络 |
| gRPC | 在线试算、批量回放、跨进程/跨机、非硬实时集成 | 推理耗时 + 网络往返 |

`StepResponse.latency_us` 只统计服务端 ONNX 推理，不代表端到端网络延迟。硬实时是否达标必须在
目标硬件、网络和并发条件下重新测量。

## 2. 接口能力，不按算法类型分类

服务根据 ONNX I/O 签名识别对外接口：

| kind | 语义 | 调用方式 |
|---|---|---|
| `stateful_step` | 有状态逐步模型，服务端维护隐状态 | `CreateSession → Step × N → CloseSession` |
| `stateless` | 无状态单次或批量模型 | `Predict` |

一个内部含 POD、GNN、PINN 或重构组件的模型，对外仍只暴露一个稳定接口。调用方不需要知道其
内部组件图，但必须遵循模型卡中的变量顺序、单位、范围和状态语义。

## 3. RPC

```proto
service InferenceService {
  rpc ListModels    (Empty)                returns (ModelList);
  rpc CreateSession (CreateSessionRequest) returns (SessionInfo);
  rpc Step          (StepRequest)          returns (StepResponse);
  rpc ResetSession  (SessionRef)           returns (SessionInfo);
  rpc CloseSession  (SessionRef)           returns (Ack);
  rpc GetStats      (SessionRef)           returns (SessionStats);
  rpc Predict       (PredictRequest)       returns (PredictResponse);
  rpc GetSession    (SessionRef)           returns (SessionInfo);
  rpc SwitchSession (SwitchSessionRequest) returns (SessionInfo);
  rpc RollbackSession (RollbackSessionRequest) returns (SessionInfo);
  rpc CreateTransition (CreateTransitionRequest) returns (TransitionInfo);
  rpc GetTransition (TransitionRef) returns (TransitionInfo);
  rpc StepTransition (TransitionStepRequest) returns (TransitionStepResponse);
  rpc CloseTransition (TransitionRef) returns (Ack);
}
```

| 字段 | 说明 |
|---|---|
| `ModelInfo.kind/input_dim/output_dim` | 模型接口类型和维度 |
| `StepRequest.inputs` | 单步输入，长度必须等于 `input_dim` |
| `StepResponse.outputs` | 单步输出 |
| `StepResponse.latency_us` | 服务端纯推理耗时 |
| `PredictRequest.inputs/batch` | 展平的 `(batch × input_dim)` |
| `PredictResponse.outputs/batch` | 展平的 `(batch × output_dim)` |
| `SessionStats` | `count/p50_us/p95_us/p99_us` |
| `ModelInfo.model_sha256` | 实际加载ONNX字节摘要，不是批准/来源认证 |
| `SessionInfo.binding_revision` | 初始1，切换/回退递增；不是仿真步号 |
| `SessionInfo.rollback_model_id/rollback_model_sha256` | 最近切换前可恢复版本；无快照为空 |
| `StepRequest.expected_revision/expected_model_sha256` | optional字段，必须成对提供或同时省略；锁内核对 |
| `StepResponse.model_id/model_sha256/binding_revision` | 本次执行时捕获的身份，不是事后查询 |

切换须携带当前revision/摘要和目标ID/摘要，显式`state_policy="reset"`；回退须携带当前身份，
显式`state_policy="restore_snapshot"`。只保留最近一份快照，回退消费快照，连续切换替换快照。
同宽度不证明物理变量语义相同，调用方须核对模型卡。切换/回退清空统计；Reset只归零当前隐藏状态，
不改变绑定版本或删除回退快照。无状态模型也可创建会话以使用显式切换，回退仅恢复模型绑定。
回退不撤销已返回的输出或外部仿真时间。完整无训练本机样例：
`python -m scripts.run_inference_switch_example --output-dir NEW_DIRECTORY`。

## 4. 有状态调用

```text
CreateSession(model_id)
  → SessionInfo(session_id, kind, input_dim, output_dim)
Step(session_id, inputs) × N
  → 服务端按会话推进隐状态
ResetSession(session_id)
  → 状态归零，保留会话
CloseSession(session_id)
  → 释放资源
```

规则：

- 一路独立时序仿真对应一个会话；
- 同一会话的 `Step` 必须串行；
- 不同会话可以并发；
- 服务重启或连接恢复后不恢复会话状态，客户端必须重建并按业务需要重放；
- 模型卡是变量名、单位、归一化和适用边界的唯一业务依据。

## 5. 无状态调用

```text
Predict(model_id, inputs=[B × input_dim], batch=B)
  → outputs=[B × output_dim]
```

无状态接口允许批量并发。服务端仍应设置最大批量、最大消息和超时限制；当前 proto 未表达这些
部署策略，由平台网关配置。

## 6. 错误语义

| gRPC code | 典型原因 | 调用方处理 |
|---|---|---|
| `NOT_FOUND` | model_id/session_id 不存在 | 检查模型版本；会话失效则重建 |
| `INVALID_ARGUMENT` | 维度错误、接口类型用错 | 对照 `ModelInfo` 和模型卡修正 |
| `FAILED_PRECONDITION` | 绑定版本/摘要变化、无回退快照 | 重新查询并决定下一动作，不盲重试 |
| `UNAVAILABLE` | 服务或网络不可用 | 指数退避；恢复后重建会话 |

平台后端应在网关层补充：

有状态Step超时可能已执行，binding_revision不是幂等键，不能盲重试，也不提供恰好一次保证。

- 请求 ID 和模型版本日志；
- 超时、限流和最大消息；
- TLS/mTLS 与身份认证；
- 错误率、吞吐、CPU/内存和端到端延迟监控。

## 7. 部署

Python嵌入调用可使用`create_server(engine, port=0, host="127.0.0.1")`限制本机访问，返回值`server._port`为实际端口，调用方负责start/stop。`host`为仅关键字参数，默认`[::]`保持原有全网卡监听；IPv6地址需带方括号。命令行支持`--host 127.0.0.1`，省略仍为全网卡。参数不提供认证/TLS。本地集成测试绑定回环随机端口并关闭channel/server，不向其它网卡暴露测试服务。

```bash
pip install -e ".[inference]"

python scripts/serve_inference.py \
  --model blackbox=/models/blackbox/model.onnx \
  --model field=/models/field/reconstruct.onnx \
  --port 50051
```

没有模型上传/热加载管理RPC。SDK可显式注册新ID，CLI在启动监听前登记或恢复模型。
持久化可选：`InferenceEngine(registry_dir="专用目录")`或CLI `--registry-dir 专用目录`。
首次配合`--model id=path.onnx`导入，之后可仅指定相同登记目录启动，不再依赖原始源路径。
默认不指定仍为内存模式。目录内模型ID经SHA256编码为目录名，每项包含record.json/model.onnx，
128MiB单模型限制，先ORT合同检查，再临时目录写入/fsync和原子rename，成功后才发布到当前引擎。
同ID同字节幂等，异字节冲突拒绝，不覆盖；两实例竞争时按已发布字节比较。多模型导入逐项提交，
不是整批事务；其它已运行实例不自动发现新增登记，需重新构建引擎。
重启核对记录格式、ID目录、大小、摘要和ONNX合同；任一完成记录损坏就拒绝启动，不跳过。
`.pending-*`未完成目录被忽略并保留，不自动删除；该专用目录必须由服务独占管理写权限，
摘要不是对抗有目录写权限者的签名。单文件fsync/原子发布不等于断电、网络文件系统或跨平台认证。
会话、绑定revision、隐藏状态及回退快照仅内存，重启后重建/重放，不恢复原会话。
这只是算法自有推理登记，不实现外部业务资产库、用户授权或发布审批。

生产流量仍可采用外部滚动更新：

```text
资产版本发布
  → 校验签名、模型卡和接口维度
  → 启动新推理实例
  → ListModels 探针与试算
  → 切换流量
  → 排空旧会话并停止旧实例
```

不要直接覆盖正在服务的模型文件。

## 8. Python 客户端示例

```python
import grpc

from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as pb_grpc

channel = grpc.insecure_channel("localhost:50051")
stub = pb_grpc.InferenceServiceStub(channel)

for model in stub.ListModels(pb.Empty()).models:
    print(model.model_id, model.kind, model.input_dim, model.output_dim)

session = stub.CreateSession(
    pb.CreateSessionRequest(model_id="blackbox")
)
for inputs_at_t in input_sequence:
    result = stub.Step(
        pb.StepRequest(
            session_id=session.session_id,
            inputs=inputs_at_t,
        )
    )
    consume(result.outputs)
stub.CloseSession(pb.SessionRef(session_id=session.session_id))
```

## 9. 上线验收

ONLINE-02j本轮本机最小证据：真实CLI启动→gRPC注册模型发现/会话切换→停止子进程→不提供源文件重启→
模型摘要及批量预测一致；旧GetSession/Step/RollbackSession均NOT_FOUND，新会话零状态/revision1；
损坏完成登记后启动退出2，无监听就绪日志。测试仅停止自行创建的本机进程，未在写入中断电，
不证明跨平台/网络文件系统/目标容量/业务效果，也不替代下面的上线验收。

- [ ] 模型必须来自已发布资产版本，签名校验通过；
- [ ] `ListModels` 的 kind/维度与模型卡一致；
- [ ] 输入输出单位、顺序和边界完成联调；
- [ ] 有状态模型完成 Create/Step/Reset/Close 测试；
- [ ] 多会话并发无状态串扰；
- [ ] 错误维度和失效会话返回预期 code；
- [ ] 在目标部署环境测量服务端与端到端 p50/p95/p99；
- [ ] 完成超时、限流、TLS、滚动升级和回滚演练。

历史基准只能用于发现明显回退，不能作为目标环境验收结果。
