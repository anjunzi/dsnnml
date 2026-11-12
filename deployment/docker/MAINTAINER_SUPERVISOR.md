# 维护者宿主监督：计划停机与恢复

状态：交付P0-2已完成本机限定验收，见[验收台账](maintainer-supervisor-p02-20261112.json)：CPU/CUDA各2条真实链路，包含三代仅交付恢复和直接／别名卷争用拒绝。不是目标Ubuntu或全部模型矩阵放行。此工具由算法服务维护者／运维控制，不是业务后端服务。保留镜像不包含本轮新增源码；本轮仅用只读源码挂载验收，**没有构建或导出新镜像**。P1完成后仍须用户确认才打包。

## 边界与职责

- 宿主工具：`python -m scripts.maintainer_supervisor`，Linux宿主本地Docker引擎，维护者拥有私有控制目录和引擎权限。首版固定UID/GID `10001:10001`，私有控制目录仅维护者可读。不要挂载Docker socket或签名私钥到算法容器。
- 算法入口：`python -m scripts.maintainer_serve --pin <独立保存的公钥SHA-256>`，必须是登记容器的PID 1；获得宿主实时许可后才创建任务管理器。既有非受管任务目录行为不变；受管目录不能改用普通入口绕过核验。
- 后端：仍调用 `POST /production-orders`、`GET /jobs/{id}`、`POST /jobs/{id}/retry/validate`、`POST /jobs/{id}/retry`。不接受后端上传停止声明、签名或容器PID。
- 前端：区分训练失败、用户取消、来源检查点不合法、停止证明不足；显示拒绝原因，不提供“忽略停止证明”选项。
- 数据团队：提供正常数据制品，不能读写算法任务SQLite、控制目录或恢复凭据。业务数据库不承担此监督功能。

首版只覆盖同宿主、同Docker引擎、同宿主启动周期、同一个不可复用容器ID及固定镜像／配置／任务目录的普通受监督训练。训练数学与检查点规则不变；专用搜索、受控训练、ONNX导入、POD专用恢复不因本工具自动开放。取消Run仍不可恢复。

不支持：直接 `docker restart`、容器删除重建、宿主重启、跨宿主迁移、私有状态回滚、旧任务补登记、任意后代／宿主进程停止声明。原生Docker或存储状态不可判定则拒绝，不靠前端确认或剩余模型文件放行。当前上限为同一存储256个Run、64个启动代次；达到上限应停止扩大使用，不能清掉证据绕过。

## 生命周期和最小命令

以下为维护者操作规范，不是对目标环境的部署批准。Linux Python3.8环境须已有项目及锁定依赖；不需要安装新包。`--root`必须是新目录，`--jobs`必须为空，二者不能互相包含；不能用真实历史任务目录试验。

```bash
python -B -m scripts.maintainer_supervisor init --root /srv/dsnnml-control --jobs /srv/dsnnml-jobs
python -B -m scripts.maintainer_supervisor daemon --root /srv/dsnnml-control
# daemon须在独立终端或由维护者管理的进程中保持运行。
python -B -m scripts.maintainer_supervisor enroll --root /srv/dsnnml-control --container <完整64位容器ID>
python -B -m scripts.maintainer_supervisor start --root /srv/dsnnml-control
python -B -m scripts.maintainer_supervisor status --root /srv/dsnnml-control
python -B -m scripts.maintainer_supervisor stop --root /srv/dsnnml-control --checkpoint-stop
python -B -m scripts.maintainer_supervisor start --root /srv/dsnnml-control
```

容器需预先创建但未启动：私有PID/IPC命名空间、非特权、丢弃全部额外能力、`no-new-privileges`、只读根目录、`restart=no`、无init代理；固定用户10001:10001。只有固定任务目录可读写并挂载到`/jobs`；`<root>/public`只读挂载到`/maintainer`。临时文件仅使用`/tmp`。不允许宿主PID、共享系统目录、隐式卷或含套接字／符号链接的代码挂载。只读绑定不意味着其中的Unix套接字只读，故另外检查。

`start`的active结果表示宿主许可已登记，不替代HTTP健康检查；应等待`GET /health`成功后提交订单。服务默认不自动重新派发旧Run。需要沿用常见8080端口时，在容器命令显式配置`maintainer_serve --port 8080`。

| 状态 | 含义与下一步 |
|---|---|
| unregistered | 新控制目录；没有任务恢复资格 |
| enrolled | 固定从未启动的容器及空任务目录，尚未授予会话 |
| starting | 启动意图已持久化，等真实PID 1与任务锁绑定；中断不能推定成功 |
| active | 实时核验会话与当前容器实例；任务开始时绑定该会话 |
| stopping | 已关闭新准入，正在确认登记实例停止；不能据此恢复 |
| stopped | 已完成实际停止和任务卷排他检查；只有符合来源条件的Run有停止回执 |
| revoked | 拒绝新准入与恢复，不删除来源；首版没有撤销回滚入口 |

`stop`必须显式给出`--checkpoint-stop`：关闭准入后终止已登记容器，不走业务取消流程；正在执行但尚未完整提交的epoch／批次进度可能丢失，只从合法检查点续接。SIGKILL只针对固定容器实例，不向宿主发现到的任意PID发信号。普通SIGTERM关闭或用户取消维持原语义；明确取消的Run不允许恢复。

撤销命令为 `python -B -m scripts.maintainer_supervisor revoke --root /srv/dsnnml-control`。撤销不等于已终止正在执行的工作；需要停止时继续执行维护者 `stop --checkpoint-stop`。宿主工具或控制状态不确定时保留现场，不能手工改状态、补造停止回执后继续。

## 现有HTTP如何恢复

计划停止并经工具重新启动后，服务重启核对将未完成的旧Run登记为失败；该失败状态本身不是停止证明。后端先做只读预检，再显式提交重试：

```http
POST /jobs/<source_job_id>/retry/validate
Content-Type: application/json

{}
```

预检`eligible=true`只代表当时观察；提交和排队执行仍重新核验：

```http
POST /jobs/<source_job_id>/retry
Content-Type: application/json

{"idempotency_key":"maintenance-retry-001","reason":"计划停机后从已提交检查点继续"}
```

成功受理返回202及新`job_id`，后端按原接口轮询新Run。完整epoch检查点只继续剩余epoch；已完成训练的合法检查点只做交付，不能悄悄从头训练。来源和祖先检查、冻结订单、设备、累计预算及检查点语义校验继续执行。

停止证明不充分时返回409，错误结构示例（message以实际响应为准）：

```json
{"error":{"code":"RECOVERY_STOP_UNVERIFIED","message":"维护者会话不可用；拒绝恢复。"}}
```

旧会话、撤销、活跃写入者、来源证据变化或监督进程不可达都应停止自动重试，交维护者检查。业务后端不应把此409转换成自动fresh/retrain；用户确实需要从头训练时应明确新建订单／重新训练。

## 证据、安全与限制

任务卷保存启动标识、OS排他锁及普通持久启动凭据；宿主私有目录保存签名密钥、固定宿主／容器／存储身份、代次和停止回执。回执绑定不可变订单、Run、启动权限、父子恢复声明；不把重启时变动的状态时间戳当成不可变来源。

停止证明不是“命令返回成功”：还须核对固定引擎／实例、私有PID命名空间的PID 1身份、已退出且非重启中的容器状态、原启动时间，以及任务锁已释放且没有其它运行容器可写挂载。其进程终止依据限于登记的私有PID命名空间，参见[Linux PID命名空间的init退出语义](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html)和[Docker kill语义](https://docs.docker.com/reference/cli/docker/container/kill/)；不能据此声称任意宿主进程或挂起GPU驱动已清理。

算法服务通过只读Unix通道请求随机挑战回复，核对独立配置的公钥摘要、签名、挑战、当前会话和来源摘要。旧签名文件或旧挑战回复不能单独授予恢复资格。监督进程不可达、未知停止和卷争用均默认拒绝。重复HTTP请求仍使用原有幂等语义，不把同一来源合法的多代恢复误当签名重放。

信任边界包括Linux宿主管理员、Docker引擎、内核和私有控制目录。此合同不是对恶意root、被攻陷Docker或磁盘快照回滚的远程可信证明，也不保证外部程序遵守任务卷锁；外部团队禁止直接访问任务卷。工具按规范化路径和文件系统目录身份检查其它运行容器的重叠可写挂载，别名不能绕过；其它可写挂载在本机无法观察时同样拒绝。服务还必须持有OS排他锁。

当前验收入口：`tests/deployment/test_maintainer_supervisor.py`、`test_maintainer_protocol.py`、显式启用的`test_maintainer_docker.py`。真实测试只管理独立临时容器及合成数据，不使用历史Run补造正例。实际结果以本轮回执和开发计划为准；旧镜像或P0-1的54项专项不能给本实现授予资格。
