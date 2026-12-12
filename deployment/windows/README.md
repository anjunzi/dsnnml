# Windows 10 + Docker Desktop 部署测试

2026-12-03现行边界：开发/检查/测试仅Python3.8.20，3.12仅留存；以[当前队列](../../design/当前推进计划-20261124.md)为准。本页历史包、运行及清理记录保留原身份，不代表当前源码或目标环境已获资格。不自动安装、部署、打包、清理或提交；命令只作操作说明，须满足各自前提。Linux TPE暂停、WIN01待审、FMU暂缓。

2026-12-03维护更新：Windows测试包与源码release使用相同的敏感路径、普通源目录和链接拒绝规则，详见[源码收集边界](../docker/OFFLINE_DELIVERY.md)。发现禁止项应先由维护者核对候选内容，不要删除任务/模型或绕过检查来打包。本轮无归档检查通过不代表实际Windows部署或新归档验收；旧两包继续保留，不自动重打包。

> **2026-11-25 运行时变更：**开发入口已回迁至 Python 3.8.20 / PyTorch 2.4.1，限定离线/受控环境与可信输入，不是联网生产安全基线。Windows/Linux本轮CPU兼容范围已验，旧Windows主环境已清理；GPU和更广恢复范围未复验。Windows使用 `.venv38`；S3依赖使用 `deployment/validation/requirements-s3-py38.txt`。本轮实测、待验与清理见[回迁记录](../../design/Python38受控回迁与清理记录.md)。本文此前3.12和旧候选通过数均按历史保留，不自动继承到新运行时；旧两包不回写、不重打包。

本目录面向 **完全离线的 Windows 10 + Docker Desktop Linux containers** 功能验证。算法服务仍运行在与
Ubuntu 相同的 CPython 3.8 Linux CPU 容器中，因此不会维护第二套 Windows 原生生产依赖。当前为受控兼容基线，本轮未重新生成此部署包，不据本机回迁验收授予目标机资格。

Windows 10 只是测试宿主机，不是生产准入环境。生产结论仍以目标 Ubuntu 物理服务器上的预检、
双模型全链路、重启恢复和镜像 RepoDigest 证据为准。

## 一键部署包

本页是独立Windows测试包流程，不是现存“环境镜像包＋release包”的启动入口；后者请使用[两份式交付说明](../docker/交付说明.md)。`All`会构建、启动并实际训练两个新合成订单；`Test`每次生成新幂等键，也会提交新订单，不是只读检查。执行前由维护者确认固定`dsnnml-windows-test`项目、网络、端口及任务卷专用于本次验收；如已存在则先核对身份和引用，不接管或覆盖未知实例。

维护者使用 `scripts/build_windows_test_bundle.py` 制作测试包时，`--output` 必须位于源码输入目录和 wheelhouse 之外，且不得指向基础镜像文件。工具会在读取打包内容前拒绝这些路径，包括尚不存在的源码子目录输出，防止覆盖输入或将上一次输出混入下一次打包。建议将输出放到独立制品目录；本检查不代替 wheel、镜像及目标环境验收。

正式生成的压缩包采用以下结构：

```text
dsnnml-windows10-docker-test-<date>/
├── Deploy-Windows10.ps1
├── README.md
├── WINDOWS-DEPLOYMENT-MANIFEST.json
├── images/
│   └── python-3.8.20-slim-bookworm-linux-amd64.tar
├── source/
└── wheelhouse/
```

前置条件：

- Windows 10 64 位；
- Docker Desktop 已启动；
- Docker Desktop 使用 Linux containers，推荐 WSL2 backend；
- 至少 4 个可用 CPU、8 GiB 可用内存和 8 GiB 空闲磁盘；
- 不需要互联网、内网软件源或 Docker 镜像仓库；Python 基础镜像和全部 Python wheel 已包含在包内。

必须使用 Debian Bookworm（glibc 2.36）或更新且 ABI 兼容的基础环境；本包包含的审核 wheel 中有
`manylinux_2_34` 制品，不能改用 Bullseye（glibc 2.31）或 Alpine/musl。

以普通 PowerShell 进入解压目录后运行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\Deploy-Windows10.ps1 -Action All
```

脚本依次完成：发布文件逐项 SHA-256 校验、Docker Linux 模式检查、基础镜像导入、47 个审核
wheel 的断网镜像构建、API启动、显式POD→GNN→PODDecoder场组合和LSTMBlackbox两类生产单测试。构建使用
`--network=none --pull=false`，不会执行 `docker pull` 或访问包管理源。

离线镜像在依赖安装及 `pip check` 后执行 `scripts/verify_native_imports.py`，
以容器内解释器分别检查五种原生库导入顺序，每项超时20秒，失败则中止构建。
这是Linux容器自身的导入检查，不使用Windows宿主机Python；不会修复宿主机的DLL问题。
导入通过只证明这一项环境门禁通过，不替代模型训练、导出、恢复及目标生产环境验收。
该接线已做源码合同检查；当前增量尚未重新构建镜像，不应引用旧包通过记录代替本版容器实测。

Windows Docker named volume 初次创建时属于 root。Compose 会先运行无网络的一次性 `jobs-init`
容器，仅把任务卷设置为 UID/GID `10001:10001` 后退出；正式 API 仍以非 root 用户运行。

常用命令：

```powershell
.\Deploy-Windows10.ps1 -Action Validate
.\Deploy-Windows10.ps1 -Action Build
.\Deploy-Windows10.ps1 -Action Start
.\Deploy-Windows10.ps1 -Action Test
.\Deploy-Windows10.ps1 -Action Status
.\Deploy-Windows10.ps1 -Action Logs
.\Deploy-Windows10.ps1 -Action Stop
```

注意：`Stop`实际执行`docker compose down`，移除容器和网络；默认保留named volume，但保留数据卷不等于保留容器身份或恢复资格。它不是仅停止进程的`docker compose stop`，不能用于有运行中或待恢复任务的计划停机。

`-RemoveData`会进一步永久删除任务卷，不可依靠重建容器恢复。只有维护者明确确认该项目/卷属于自己、仅含可丢弃的合成测试数据、必要证据已备份且无恢复/交付引用，才可另行批准下面的删除操作；当前文档修订不授予执行许可：

```powershell
.\Deploy-Windows10.ps1 -Action Stop -RemoveData
```

服务只绑定本机回环地址：

- 健康检查：`http://127.0.0.1:8080/health`
- OpenAPI：`http://127.0.0.1:8080/docs`
- 组件目录：`http://127.0.0.1:8080/capabilities/components`

不要把 8080 端口开放到局域网或公网。外部后端正式联调时仍应与算法容器加入受控 Docker 网络，
通过 `http://dsnnml-api:8080` 调用。

## 完整离线部署测试流程

### 1. 传输并核对外层压缩包

```powershell
Get-FileHash .\dsnnml-windows10-docker-offline-20260812.zip -Algorithm SHA256
```

结果必须与交付摘要一致。随后解压到本地 NTFS 目录；不要从 ZIP 内部直接运行脚本，也不要解压到
网络共享目录。

### 2. 检查 Docker Desktop

- 启动 Docker Desktop；
- Settings 中启用 WSL2 based engine；
- 切换到 Linux containers；
- 不要求 WSL Ubuntu 发行版内安装 Python 或项目依赖。

### 3. 校验包内全部文件

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\Deploy-Windows10.ps1 -Action Validate
```

脚本会验证基础镜像 tar、47 个 wheel、源码和部署文件的大小与 SHA-256。

### 4. 完全离线构建、启动和双模型测试

```powershell
.\Deploy-Windows10.ps1 -Action All
```

脚本自动导入固定镜像 ID 的 Python 3.8.20 Bookworm `linux/amd64` 基础镜像，断网构建 DSNNML，
启动服务并提交两张真实生产单。当前验证器使用`minimal_field_chain`（`PODReducer`、`GNNTopologyModel`、`PODDecoder`）和`minimal_lstm_blackbox`（`LSTMBlackbox`），不是固定`FieldSurrogate`执行器。最终应同时看到这两张订单的
`status: succeeded`、验收通过、`node_process` 执行器和非空 ONNX 字节数。

### 5. 手工检查接口

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/capabilities/components
.\Deploy-Windows10.ps1 -Action Status
```

### 6. 重启后的新单冒烟（不是旧Run续训）

先关闭新任务准入，确认没有排队、运行、取消中或待恢复任务，并核对该容器确为自有合成测试实例。`docker restart`会中断现有进程，不生成可信停止/恢复凭据。下面再次`Test`仅验证服务重启后可处理新订单，不证明失败任务续训、检查点恢复或跨容器资格；恢复验收另走原监督与retry合同。

```powershell
docker restart dsnnml-windows-test-api-1
Start-Sleep -Seconds 15
.\Deploy-Windows10.ps1 -Action Test
```

### 7. 查看日志与停止

```powershell
.\Deploy-Windows10.ps1 -Action Logs
.\Deploy-Windows10.ps1 -Action Stop
```

保留任务数据时不要加`-RemoveData`；普通`Stop`仍会移除容器，须先满足无活动/待恢复任务条件。只有按前文完成专用测试卷归属、备份及无恢复/交付引用检查，并获得明确删除批准后才执行：

```powershell
.\Deploy-Windows10.ps1 -Action Stop -RemoveData
```

wheelhouse 中是 **Linux x86_64 / CPython 3.8** wheel，只能供 Docker 镜像构建使用，禁止安装到
Windows 本机 Python。该 Windows 结果是离线功能回归证据，不是 Ubuntu 生产准入证据。
