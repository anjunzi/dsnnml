# DSNNML gRPC 推理服务

本文面向平台后端、部署工程师和外部 Runtime 开发。权威线缆契约是
[inference.proto](protos/inference.proto)。
当前测试、交付和目标机待验收边界见
[项目当前状态与交付基线](../../design/项目当前状态与交付基线.md)。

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
| `UNAVAILABLE` | 服务或网络不可用 | 指数退避；恢复后重建会话 |

平台后端应在网关层补充：

- 请求 ID 和模型版本日志；
- 超时、限流和最大消息；
- TLS/mTLS 与身份认证；
- 错误率、吞吐、CPU/内存和端到端延迟监控。

## 7. 部署

```bash
pip install -e ".[inference]"

python scripts/serve_inference.py \
  --model blackbox=/models/blackbox/model.onnx \
  --model field=/models/field/reconstruct.onnx \
  --port 50051
```

当前模型集合在进程启动时固定，没有热加载管理 RPC。推荐滚动更新：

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

- [ ] 模型必须来自已发布资产版本，签名校验通过；
- [ ] `ListModels` 的 kind/维度与模型卡一致；
- [ ] 输入输出单位、顺序和边界完成联调；
- [ ] 有状态模型完成 Create/Step/Reset/Close 测试；
- [ ] 多会话并发无状态串扰；
- [ ] 错误维度和失效会话返回预期 code；
- [ ] 在目标部署环境测量服务端与端到端 p50/p95/p99；
- [ ] 完成超时、限流、TLS、滚动升级和回滚演练。

历史基准只能用于发现明显回退，不能作为目标环境验收结果。
