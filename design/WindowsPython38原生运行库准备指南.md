# Windows Python 3.8 原生运行库准备

## 用途与限制

这是 Windows 本地验收的显式维护工具，不是算法 API、自动启动补丁或生产 Linux 部署步骤。
在本机独立安装的 CPython 3.8.10、pandas 2.0.3、PyArrow 17.0.0、ONNX 1.16.2 中，
先导入 pandas/PyArrow 会优先加载包内旧 MSVCP140，随后 ONNX 初始化失败。
`pip check` 无法发现此运行时冲突；先导入 ONNX 通过也不能替代顺序门禁。

已验证的准备方案是把**目标虚拟环境内两份已审查 DLL 改名保留**，由系统运行库参与加载。
不下载 DLL、不删除备份、不修改 Windows/System32 或基础 Python，也不改算法参数。
环境由此变成“独立安装后经过显式准备”，不能再称未经调整的干净安装。
本机验证不证明其它 Windows 主机、GPU、FMU 宿主或 Linux 已验收。

## 前提

- 使用专门的新虚拟环境，CPython 3.8 / Windows，关闭 system-site-packages。
- 停止该环境的所有服务、训练、Python 进程及安装器；工具锁只串行化本工具，不阻止其它写入者。
- 必须先运行 `scripts/verify_native_imports.py`，保留失败报告；不要对正常环境例行改名。
- 使用该环境自己的 Python；显式 `--expected-environment` 必须等于此解释器的虚拟环境绝对路径。
- 工具拒绝环境路径上的链接/reparse point、目标文件硬链接、未知摘要、原件/备份同时存在或同时缺失。
- 系统必须已经具备可用运行库；应用前在独立子进程预加载系统绝对路径并验证 pandas/PyArrow/ONNX。
  预检失败不改目标 DLL；缺失或不兼容的系统运行库交由机器维护者处理，不自动安装。

仅识别以下文件与 SHA-256，不按文件名或版本号盲目处理其它 DLL：

| 虚拟环境内相对路径 | SHA-256 |
|---|---|
| `Lib/site-packages/pyarrow/msvcp140.dll` | `10ddff48d704c6007e4c2d53fb4856b5e5e79479503366236246a323aaa76e9d` |
| `Lib/site-packages/pandas/_libs/window/msvcp140.dll` | `9fee6f36547d6f6ea7ca0338655555dba6bb0f798bc60334d29b94d1547da4da` |

## 操作

以下从算法仓库根目录执行。将示例路径替换为**新建、已停止使用**的验收环境，勿指向原生产环境：

```powershell
$acceptanceEnv = 'C:\path\to\new-acceptance-env'
$acceptancePython = Join-Path $acceptanceEnv 'Scripts\python.exe'

# 原始门禁：失败不应被隐藏
& $acceptancePython -I -B scripts/verify_native_imports.py

# 默认只预览，不启动系统运行库探针、不改文件
& $acceptancePython -I -B scripts/prepare_windows_native_runtime.py --expected-environment $acceptanceEnv

# 明确授权的准备操作
& $acceptancePython -I -B scripts/prepare_windows_native_runtime.py --expected-environment $acceptanceEnv --apply
# 确认上一步退出0，再验收；不要仅凭命令输出有JSON认定成功
& $acceptancePython -I -B scripts/verify_native_imports.py
& $acceptancePython -I -B -m pip check
```

原件改名为 `msvcp140.dll.dsnnml-preserved`，字节不变。重复应用不重复搬动文件。
报告 `acceptance_verified=false` 是有意的：环境准备不是训练、导出或发布验收。
导入门禁报告的 `environment_modified=false` 仅指**门禁本身**不修改环境，不能解释为此前未执行准备。
接下来必须运行目标组件的安装态最小 CPU 验收，再决定是否使用这个环境。

## 恢复与故障处理

```powershell
& $acceptancePython -I -B scripts/prepare_windows_native_runtime.py --expected-environment $acceptanceEnv --restore
```

恢复仅将匹配摘要的备份改回原名；不覆盖已存在原件。重复恢复可安全执行。
若第二次改名失败，可能留下“一份已准备、一份原状”；错误不能算成功，先预览，再显式恢复或重试。
不会宣称多文件改名具备崩溃原子性。进程崩溃可能遗留 `.dsnnml-native-runtime.lock`，工具拒绝继续；
由维护者确认原操作已终止、检查两份文件及摘要后处理锁，不凭超时自动删除锁。
依赖重新安装可能带回原 DLL，必须重新验证，不能沿用旧通过记录。

2026-10-09 本轮在新验收环境实测“失败→准备后五顺序通过→恢复后失败→重新准备通过”；
原虚拟环境和系统 DLL 未修改。完整组件覆盖、跨机器与正式发布结论以[交付基线](项目当前状态与交付基线.md)为准。
