# GPU 持久监督与恢复接入说明

## 适用范围

本批复用普通 CPU 训练的启动登记、OS 进程身份、父进程退出联动、停止观察和祖先链事务检查，
将普通默认节点执行器扩展到已支持的 CUDA 训练路径。Python 3.8 保留，FMU 暂缓。
不是新增训练算法，也不是允许原本 CPU-only 的模型使用 GPU。

- CPU 保留 ordinary-local-cpu-launch-v1；CUDA 使用 ordinary-local-cuda-launch-v1。
- 凭据绑定订单、Run、来源/根 Run、attempt、执行模式和规范化设备（例如 cuda:0），以及进程作用域和创建身份。
- 服务器在启动前记录意图、启动后绑定真实子进程；只有监督方完成回收或恢复时完成 OS 观察才形成停止结论。
- GPU 默认服务也要求来源及祖先有完整凭据。旧 GPU Run、inline/未登记来源不能补造资格；不能用 failed、心跳超时、GPU 空闲或裸 PID 消失代替可信停止证明。
- 复用现有 thread+节点进程、process+Run进程+节点进程两条路径；不放宽超时、不静默从头训练、不自动迁移数据库。

## 外部后端调用

GPU 生产单仍使用 POST /production-orders，显式填写 device 为 cuda:0；其它图、数据与训练字段不变。
先通过 GET /capabilities/devices 判断设备可用性，不能自动把 CPU-only 模型改到 CUDA。
失败后按既有 API 操作，前后端不填写、复制或修改内部凭据。

~~~http
POST /jobs/{failed_job_id}/retry/validate
Content-Type: application/json

{}
~~~

预检通过时，响应中的 checked 包含 ordinary_source_authority、ordinary_launch_records、
ordinary_recorded_processes_stopped，resolved_device 保持来源设备。
eligible=true 仅表示当前准入检查通过，不代表完整检查点语义、数据、显存容量或后续执行已验收；
仍应展示 pending_checks。预检不会提交训练。

~~~http
POST /jobs/{failed_job_id}/retry
Content-Type: application/json

{"idempotency_key":"recover-gpu-order-001","reason":"服务重启后恢复已提交进度"}
~~~

成功受理返回 HTTP 202 和新 job_id；同源、同请求幂等键的重放不创建第二个任务。
使用 GET /jobs/{job_id} 轮询状态，查看 events、stages、card 和 model；前端区分“预检通过”“已受理”“恢复成功”。
来源 Run、检查点、祖先记录和部分产物保留，不覆盖父模型或把成功任务变成失败重试来源。

停止证据不足时：

~~~json
{"error":{"code":"RECOVERY_STOP_UNVERIFIED","message":"普通训练来源或祖先的持久启动/停止凭据未通过校验；拒绝恢复，不补造旧凭据或重新训练。"}}
~~~

实际提交为 HTTP 409；只读预检为 HTTP 200、eligible=false，并在 issues 中解释原因。
上述 JSON 仅展示核心错误字段，实际错误对象仍包含原有定位/建议等字段。
后端不得自动将此错误改为新训练，前端应引导维护者核对来源。用户若确需从头训练，必须明确走已有 fresh/retrain/新训练入口。
排队期间若祖先或停止证据发生变化，执行前再次拒绝，不进行模型优化。

## 已验收与边界

- Windows 本机真实 CPU/CUDA：22 项监督/恢复检查通过；受影响 HTTP 回归 27 通过，1 项 Linux 专属检查跳过且未授资格。
- Linux 断网新镜像：CPU 和 CUDA 监督各 11 项通过；GPU 数值/HTTP 既有恢复 12 项通过；Linux 围栏 6 项通过，覆盖上项平台检查。
- 新镜像回环 TCP gRPC 各7项通过，GPU镜像该检查在归档重新导入后执行；归档26个blob及全部引用完整，非全新Docker环境。
- 真实服务进程退出覆盖 CNN 的两种模式和两个窗口：完整 epoch 1 后恢复只训练 epoch 2；训练结束后恢复只交付，不重复优化。
- 缺失记录、CPU/CUDA 合同混用、设备/摘要/节点/作用域篡改、启动意图未闭合、旧未登记来源和排队后变更均拒绝；多代恢复保留祖先与来源文件。
- HTTP 监督专项使用真实应用处理器与真实子进程；既有 GPU 回归另包含真实 socket HTTP 交付。不是外部平台联网、TLS、鉴权或高负载验收。
- 持久证明只覆盖已登记的进程，不宣称任意未知后代、外部 CUDA/MPS 服务、GPU 驱动挂起或整机故障全部已闭合。
- 宿主/启动标识或容器 PID、mount namespace 改变时停止观察不可证明，继续拒绝。此批是同一可信作用域内服务进程重启，不是跨容器或跨宿主搬迁旧 Run。
- 单卡 RTX 3060 Laptop 6GB 已验；多卡、MIG/MPS、目标 Ubuntu 配置及完整模型族硬退出矩阵未验。ONNX Runtime 仍为 CPU。
- HPO、受控训练、POD、导入 ONNX 等专用合同不借本批自动放行；WIN01 待审。

## 交付与职责

新增能力只在本批后继源码/镜像中，原 DELIV-04/06 镜像与 ZIP 保留，不能视为自动更新。
镜像标签为 dsnnml-local:cpu-py38-stop-v1-20261112 和 dsnnml-local:gpu-py38-stop-v1-20261112。
准确身份、归档摘要和本轮回执见 deployment/docker/gpu-stop-image-candidates.json。
运行环境仍需 Docker；GPU 宿主还需匹配驱动与容器 GPU 支持，Python 和应用依赖已在镜像内。

算法服务负责凭据登记、观察、准入、队列重验、恢复和产物保留；外部后端负责提交、轮询与业务状态映射；
前端负责说明失败原因及取得显式新训练选择；运维负责可信宿主、目录权限、设备配置与发布批准。
任何外部团队都不应直接修改算法内部数据库、启动/停止凭据或检查点目录。
