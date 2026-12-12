# Python 3.12 显卡驱动升级准备

核对日期：2026-11-22；本日第二批补充官方热修复正文和安装器参数依据。范围：本机 Windows / WSL 驱动升级准备；两批均仅只读核查，未下载或运行驱动安装器、未安装、未重启。

## 结论与推荐

当前驱动 566.36 不满足候选 CUDA 13.x 的最低驱动系列要求，需要升级 Windows 宿主驱动，不能通过在 WSL 内安装另一份显示驱动解决。CUDA 13.x 的系列下限为 580，但该下限不等于 PyTorch 2.15.0+cu132 的完整功能验收通过；PTX 与新特性仍可能要求更新驱动。[NVIDIA CUDA 兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

推荐路线是选择支持本机的正式 WHQL 驱动，核实近期已知问题、实际安装包签名与禁止自动重启行为后，再在维护窗口升级。当前尚未批准一个“可立即无人值守安装”的具体包。不要仅因版本号较新就自动安装，也不要把旧驱动下的 CPU 验收当成 GPU 放行。

第二批已取得 [NVIDIA 621.35 官方公告](https://nvidia.custhelp.com/app/answers/detail/a_id/5940)：2026-11-20 发布的该热修复处理 `nvlog.nvlgstg` 后台过量写入（7116722）；官方将 Hotfix 定义为 beta、可选、缩短 QA，并建议最稳妥选择是等待下一 WHQL。故目前不把 621.35 自动升级为正式推荐，也不绕过该近期问题直接安装 621.24；等待并核对包含此修复的正式 WHQL 是优先路线。本轮没有证据证明这样的后续正式版已经发布，不等同于断言市场上绝无其它可用正式版。

用户已经允许安排升级；需要重启时须先通知用户。驱动切换本身也可能造成短暂黑屏、GPU 进程退出和当前桌面会话中断，安装开始前应通知用户并确认当前任务已安全停止。本轮不操作 Intel 核显、BIOS、ASUS 控制软件，不启动 Linux TPE、不修改旧两份交付包。

## 本机实际核对

本轮通过 `nvidia-smi`、Windows CIM 和 `wsl --version / --list --verbose` 只读查询：

| 项目 | 实测值 |
|---|---|
| 设备 | ASUSTeK COMPUTER INC. / ROG Zephyrus M16 GU603HM_GU603HM |
| 操作系统 | Windows 11 专业版，10.0.26200；WSL 返回完整版本 10.0.26200.9974 |
| NVIDIA GPU | GeForce RTX 3060 Laptop GPU，PCI device 0x252010DE |
| 当前 NVIDIA 驱动 | 566.36；Windows 驱动版本 32.0.15.6636，日期 2024-12-03 |
| 核显 | Intel UHD Graphics，31.0.101.5333；不在升级范围 |
| WSL | 2.4.13.0，内核 5.15.167.4-1；Ubuntu 和 docker-desktop 均为 WSL 2、运行中 |

本机是混合显卡笔记本。通用 NVIDIA 下载页列出该 GPU，不代表 ASUS 已对该版本在 GU603HM 上完成认证，也不代表该 Windows build 已经本项目验收。

## 候选来源与尚未完成的版本选择

| 官方入口 | 本轮可读取的事实 | 本项目处理 |
|---|---|---|
| [ASUS GU603HM 下载页](https://www.asus.com/bd/supportonly/gu603hm/helpdesk_download/) | 官方页面检索内容列出 NVIDIA V31.0.15.4680（546.80），2024-07-05；直接页面读取超时 | OEM 列出的该版本低于 CUDA 13 系列要求；不能作为本次升级目标，也不能据此断言 OEM 从无更新 |
| [NVIDIA Studio 617.42](https://www.nvidia.com/en-us/geforce/drivers/details/280102/) | 官方页面检索内容：2026-10-06，WHQL，Windows 10 x64 / Windows 11，支持 RTX 3060 Laptop GPU | 可作为正式版候选进行后续核查；不是最新版本，未完成当前安全公告、已知问题及本机验证，不直接指定为最终版本 |
| [NVIDIA Studio 621.24](https://www.nvidia.com/en-us/geforce/drivers/details/285318/) | 官方页面检索内容：2026-11-12，Windows 11，支持 RTX 3060 Laptop GPU | 需先核对近期问题；页面直接读取为动态占位内容，未取得其安装包与完整发布说明，不自动安装 |
| [NVIDIA 621.35 支持入口](https://nvidia.custhelp.com/app/answers/detail/a_id/5940) | 第一批 429；第二批网页工具取得官方正文，更新于 2026-11-20 13:54，明确修复 7116722，提供 Windows 10 / 11 x64 下载入口；同轮本机 HTTP 读取仍失败 | 已确认热修复事实；官方称 Hotfix 为 beta / 可选 / 缩短 QA，不能标成正式稳定放行，不下载或安装 |

以上给出的是官方落地页，不是已下载或签名验证过的安装器。本轮未从未经核验的第三方页面复制 `.exe` 地址；不猜测直链、摘要、命令参数或 WHQL 状态。官方热修复正文没有列出受影响版本的完整集合，也没有逐项确认 Studio 版本受影响；本项目不将此空缺扩写成“所有 621.xx / Studio 都受影响”或“旧候选一定不受影响”。下一步确认正式版发布说明包含修复 7116722、支持本机 GPU，并核对安全公告；若希望在下一正式版前采用热修复版，需明确接受它的发布类型及风险。

## 重启控制：有文档依据，但尚不足以直接自动安装

[NVIDIA Windows 安装指南](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/windows.html) 给出 `setup.exe -s -n Display.Driver`，并说明可附加日志选项；页面把 `-n` 描述为抑制重启提示，退出码 `0` 为成功，`1` 为成功但需要重启，其它值为失败。

第二批还读取了 NVIDIA 署名的 [Installer 2.0 Command Line Guide，DU-05230-01v06，2012-09-26，第 3 页](https://cdck-file-uploads-global.s3.dualstack.us-west-2.amazonaws.com/nvidia/original/3X/e/e/eefd529f360cd00050d5c2b0798a3b8c5c721ce3.pdf)。它明确说明 `-n` 在安装或卸载后即便需要重启也忽略重启；`-k` 则是强制重启，不得使用。第 9 页也说明退出码 `0` 为成功且无需重启，`1` 为成功但需要重启。该旧指南与现行官方指南使用相同 `-n` 命令，为不自动重启提供了明确的官方语义依据，不再把它记为“完全没有官方依据”。

边界仍然存在：旧指南不能代替最终 GeForce 安装器版本、签名和包内配置核对；第二批也没有下载或检查实际安装包。当前已有文档层面的禁止重启选项依据，但尚不能承诺本机具体安装流程已验证绝不自动重启。不得加入 `-k`，不得把其它 NVIDIA 产品的 `/norestart`、`/noreboot` 等参数套用过来，也不得为验证参数而试启动安装器。

实际执行前应补齐：

1. 最终版本、官网下载来源、适用硬件和发布说明，以及当前安全公告核查。
2. 安装器签名与包内配置核对；精确确认该包沿用已文档化的 `-n` 行为，并排除额外组件或外层包装器触发重启。若无法完成，改为用户可监督的安装流程，停止于重启选择，不执行自动安装。
3. 停止本项目 GPU 工作前先保留状态和证据；不替其它项目强制停止进程。记录旧驱动版本并准备可用的官方回退安装包或驱动备份，不先卸载现有驱动，不使用 DDU 强清理。
4. 保存安装日志和退出码；需要重启时通知用户，等待用户安排重启。安装成功且无需重启也不能直接跳过设备与 GPU 运行验收。

此处仅记录官方命令依据，不提供可直接执行的一键安装脚本。

## 安装包来源校验要求

下载应从 NVIDIA / ASUS 官方 HTTPS 页面跟随到官方分发地址，记录最终 URL、版本、大小、下载时间和 SHA-256。若官方未给独立摘要，本地计算的 SHA-256 只能作为后续一致性标识，不能单独证明来源可信。

在 Windows 使用 `Get-AuthenticodeSignature -LiteralPath <已下载的安装器绝对路径>` 核对 `Status=Valid`、签名主体与可信链；再核对包内适配硬件及驱动目录签名。不能仅因文件名含 NVIDIA 或版本符合预期即放行。签名查询能力见 [Microsoft PowerShell 官方说明](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/get-authenticodesignature?view=powershell-7.5)。本轮没有安装包，因此没有实际签名、文件摘要或硬件 INF 核对结果。

## 后续 GPU 验收顺序

1. 宿主升级完成且重启安排落实后，检查 Windows `nvidia-smi`、设备状态、显示与基本笔记本功能；不以静默安装退出码代替检查。
2. 在 WSL 复核同一宿主驱动及 GPU 可见性。NVIDIA 明确要求在 Windows 安装显示驱动，不在 WSL 安装 Linux 显示驱动。[CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
3. 保留当前 Python 3.12 CPU 环境，另建隔离 GPU 候选，完成 PyTorch 2.15.0+cu132 的完整依赖闭包、导入、设备计算和最小模型 / HTTP 验收；严格恢复与来源证据规则不变。
4. 再验收 WSL / Docker GPU 通路；这不是目标 Ubuntu 生产服务器的验收，不新增交付镜像或重新打包。

PyTorch cu132 候选的 wheel 身份与此前边界见 [Python312迁移运行时与GPU边界.md](Python312迁移运行时与GPU边界.md)。这些是此前元数据结果，不是本轮重做 GPU 训练的结果。

## 本批结果与未验证项

- 已完成：第一批硬件 / OS / WSL 只读核对；官方候选核查；第二批成功读取 621.35 官方问题与发布类型说明、现行安装指南及历史 Installer 2.0 的明确 `-n` 语义。第二批未重复硬件查询，也未重新验收训练。
- 未执行：驱动下载、签名验证、解包、安装、卸载、系统重启、GPU 训练 / HTTP 测试、镜像构建、Git 提交推送。
- 待补：包含近期修复且支持本机的最终正式驱动版本、安全公告核查、实际包签名与安装器 `-n` 适配确认、回退准备和维护窗口。没有将官方文档依据冒充实际安装验收。
- 保留：任务、模型、来源证据、现有 Python 3.12 CPU 环境和旧交付两包；FMU 暂缓，Linux TPE 暂停。

下一步不再反复扩大搜索范围：优先等待 / 读取修复 7116722 的正式版发布说明，再仅对选定的一个包做来源、签名和配置核对。若用户要求立即开展 GPU 验收，可集中讨论是否接受 621.35 热修复候选；在此之前继续不受 GPU 阻塞的开发与 CPU 验收，不安装驱动、不停止进程、不重启。
