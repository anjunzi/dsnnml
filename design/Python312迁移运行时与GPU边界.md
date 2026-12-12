# Python 3.12 迁移：独立运行时与 GPU 边界

核查日期：2026-11-22。范围：解释器来源、官方 PyTorch 2.15.0 GPU wheel 及宿主驱动条件；本文件不是 GPU 放行证明。

用户已确认整体迁移 Python 3.12，旧两份 Python 3.8 交付包暂留作历史回退资料，不与新环境混用，暂不重新打包。Linux TPE 继续暂停，FMU 暂缓。本文核查仅读取本地既有证据、官方文档和小型索引元数据；未安装依赖、下载 GPU wheel、升级驱动、运行 GPU 训练或生成交付包。

## 1. 结论与推进顺序

- Python 3.12 与 CPU 主线可继续迁移；既有 CPU 验收不代表 GPU 已通过。
- 本次核查的四条官方 GPU 索引中，PyTorch **2.15.0 的 cp312 Windows/Linux x86_64 wheel 只在 cu132 找到**；不能把旧 cu121 环境或不存在的 2.15.0+cu126/cu128/cu130 作为新 GPU 锁定配置。
- 主线程本机只读检查得到 **RTX 3060 Laptop GPU / Windows 驱动 566.36**。CUDA 13.x 的最低驱动家族是 580，566.36 不满足；应先确定并验证驱动更新方案，再验收 GPU。Docker/WSL 不能绕过此条件。[NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- Windows 应使用项目独立、固定来源和版本的解释器；Codex 应用附带 Python 3.12.14 只适合作为已经验证过的过渡候选，不能成为长期依赖。推荐固定 3.12.16 的受审独立发行版；若要求全部从 CPython 官方源码构建，需另做构建工具链和可复现性验收。

## 2. PyTorch 2.15.0 的实际 wheel

2026-11-22 已读取每条索引的完整 HTML，精确筛选 `torch-2.15.0`、`cp312-cp312` 和 `win_amd64`/`x86_64`；并非根据索引目录存在推断 wheel 存在。

| 官方索引 | Windows x64 / cp312 | Linux x86_64 / cp312 | 本轮结论 |
|---|---|---|---|
| [cu126](https://download.pytorch.org/whl/cu126/torch/) | 未找到 2.15.0 | 未找到 2.15.0 | 不可指定虚构版本 |
| [cu128](https://download.pytorch.org/whl/cu128/torch/) | 未找到 2.15.0 | 未找到 2.15.0 | 不可指定虚构版本 |
| [cu130](https://download.pytorch.org/whl/cu130/torch/) | 未找到 2.15.0 | 未找到 2.15.0 | 不可指定虚构版本 |
| [cu132](https://download.pytorch.org/whl/cu132/torch/) | 已列出 2.15.0+cu132 | 已列出 2.15.0+cu132，manylinux_2_28 | 仅确认可取得，不代表已验收 |

cu132 索引公布的文件名与 SHA-256：

| 平台 | 文件名 | 官方公布 SHA-256 |
|---|---|---|
| Windows | `torch-2.15.0+cu132-cp312-cp312-win_amd64.whl` | `14424b1514fc10a8a2352710234869c9af86a9223b582c3767b7512ec038f979` |
| Linux | `torch-2.15.0+cu132-cp312-cp312-manylinux_2_28_x86_64.whl` | `84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96` |

文件由该官方索引链接到 `download-r2.pytorch.org`。以上摘要来自索引，**不是本轮对已下载 wheel 的独立计算结果**。后续准备完整 GPU 环境时仍须核验全部传递依赖、平台标签、来源及本地摘要；不能只替换 torch 一项就宣称已有完整 GPU 锁。索引会变化，未来重新准备候选时应重新核查。

## 3. 驱动条件：不要混淆两类版本表

| CUDA 系列 | NVIDIA 官方兼容性条件 | 工具包对应驱动示例 | 当前 566.36 的含义 |
|---|---|---|---|
| 12.6 | CUDA 12.x 小版本兼容：Linux ≥525.60.13、Windows ≥528.33 | 12.6 GA：Linux ≥560.28.03，Windows ≥560.76 | 驱动条件可以覆盖此系列，但没有查到所需 2.15.0 wheel |
| 12.8 | 同上；小版本兼容有功能限制 | 12.8 GA：Linux ≥570.26，Windows ≥570.65 | 不能因低于570.65直接断言一切12.8程序都不能运行，也不能因满足528.33就保证所有功能可用；本轮未找到所需wheel |
| 13.0 / 13.2 | CUDA 13.x 驱动至少580家族 | 13.0 GA：Linux ≥580.65.06；13.2 GA：Linux ≥595.45.04；13.2表中Windows为N/A | 566.36连13.x家族最低条件也不满足 |

依据：[CUDA 12.6 发布说明](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)、[CUDA 12.8 发布说明](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)、[CUDA 13.2 发布说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)。

“工具包对应驱动”不是所有应用在小版本兼容模式下的绝对下限；反过来，最低家族版本也不是完整功能保证。使用新驱动功能或 PTX 的程序可能仍要求更新驱动。CUDA 13.2 的 Windows `N/A` 不等于无需驱动，而是不能从这张表编造一个 Windows 精确版本。驱动方案应选择支持该笔记本 GPU、Windows/WSL 和候选 CUDA 的厂商生产驱动，并补真实运行验收。[NVIDIA 兼容性限制](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

本轮不自动升级显卡驱动，不降级回旧 PyTorch 来绕过新环境验收，也不将 CPU 模式成功标为 GPU 成功。

## 4. Windows、WSL 与目标 Linux 的关系

- WSL 中 CUDA 使用 Windows 宿主提供的驱动映射；**不要在 WSL 安装 NVIDIA Linux 显示驱动**，也不要在算法容器中安装驱动来覆盖宿主。[NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- Docker Desktop 的 Linux 容器 GPU 透传依赖 WSL 2 后端、NVIDIA Windows 驱动及匹配的系统环境；一个 Linux wheel 能安装并不代表本机 GPU 可用。[Docker Desktop GPU 说明](https://docs.docker.com/desktop/features/gpu/)
- 目标原生 Ubuntu 使用其自身 Linux 驱动和容器 GPU 运行时，不能沿用 Windows 驱动号作部署证明。用户尚未提供目标 Ubuntu/GPU 配置，仍需另验。
- 既有 Python 3.12.16 Linux 候选是本机 WSL2 内核上的 Debian bookworm 容器、CPU-only，无 GPU 挂载；这不是 Ubuntu GPU 部署验收。实际回执见 [候选验证记录](Python312修复版PyTorch与Linux验证记录.json) 和 [验证入口说明](../deployment/validation/README.md)。

## 5. Python 3.12.16 的独立解释器来源

### 5.1 CPython 官方情况

Python 3.12.16 于2026-10-25发布，属于安全修复版本；3.12系列处于仅安全修复阶段，计划延续至2028-10。该发布页只提供源码，3.12.10是最后提供传统二进制安装器的完整修复版本。因此，不建议为了有安装器而将新基线退回3.12.10。[CPython 3.12.16 发布说明](https://www.python.org/downloads/release/python-31216/)

官方3.12.16 XZ源码公布摘要：`b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c`。Windows源码构建有官方PCbuild流程，但必须单独管理MSVC、外部库和构建/测试证据，不能把自构建产物称为PSF发布的安装器。[CPython Windows构建说明](https://github.com/python/cpython/blob/v3.12.16/PCbuild/readme.txt)

另核查了官方 [Windows Install Manager 主索引](https://www.python.org/ftp/python/index-windows.json)：其当前`pythoncore-3.12-64`实际指向**3.12.10**；不能把`py install 3.12`写成保证安装3.12.16的操作。安装管理器具有离线目录机制，但它不改变实际源目录的版本事实。[官方Windows运行时管理说明](https://docs.python.org/3/using/windows.html)

### 5.2 可评审的 Windows 独立发行版

Astral维护的`python-build-standalone`发布可独立运行的CPython二进制，uv也采用它；这是**维护方发行版，不是PSF官方Windows安装器**。[Astral项目说明](https://docs.astral.sh/python-build-standalone/)、[uv解释器来源说明](https://docs.astral.sh/uv/concepts/python-versions/#managed-python-distributions)

本轮通过维护方GitHub发布API确认 [20261110版本](https://github.com/astral-sh/python-build-standalone/releases/tag/20261110) 包含：

| Windows x64 3.12.16 产物 | 大小 / bytes | 发布元数据 SHA-256 |
|---|---:|---|
| `cpython-3.12.16+20261110-x86_64-pc-windows-msvc-install_only.tar.gz` | 47,438,699 | `e23fe5b16926de1d81661b1a97352e89fb167549c55a6825796ccd0f32ec7f1b` |
| `cpython-3.12.16+20261110-x86_64-pc-windows-msvc-install_only_stripped.tar.gz` | 22,365,213 | `355ee61b8207b91574491b1c6dc9b0ebb4408fc56bfafe498f3ef439314b52dc` |

建议首先评审并固定非stripped版本，放在项目专用运行时目录，从明确的解释器路径新建`.venv312`。不覆盖系统Python、不依赖应用安装目录、不启用隐式版本浮动；来源、构建日期和摘要应进入迁移记录。以上仅元数据核查，尚未在此研究批次下载、安装或验证该解释器。

Linux可继续使用已验证的官方Docker Python3.12.16 bookworm固定摘要或独立源码构建候选；固定镜像来源及版本事实见 [既有Linux候选记录](Python312修复版PyTorch与Linux验证记录.json)。现阶段不因此生成新交付镜像。

## 6. 尚待执行或确认

| 项目 | 状态 / 后续动作 |
|---|---|
| Windows独立3.12.16解释器 | 来源元数据已查；选定后核验实际归档摘要、解释器版本、SSL/SQLite和必要标准库，再从固定依赖重建环境并回归 |
| PyTorch2.15.0 GPU | cu132文件元数据已查；完整GPU依赖锁、安装、设备架构覆盖和运行均未验收 |
| 本机驱动 | 566.36不足以运行该CUDA13.x候选；升级涉及宿主图形环境及可能重启，方案应先确认，不在本研究中执行 |
| Windows/WSL GPU验收 | 驱动满足后分别验证CUDA发现、必要算子、微型训练、ONNX与严格恢复；记录`torch.version.cuda`及实际设备/驱动，不能复用旧cu121通过记录作新候选证据 |
| 跨版本恢复 | 保持既有严格拒绝规则；不补造来源、不填充缺失优化器字段、不静默重训。既有结果见 [跨版本验收记录](跨版本严格恢复验收记录.json) |
| 旧环境清理和交付 | 由主迁移计划按引用、持久状态和回退证据检查后处理；本文件未删除任何环境、任务或模型。旧两包暂留，不与3.12混用 |

本研究批次实际检查：四条PyTorch完整索引、NVIDIA版本/WSL文档、CPython发布/构建/管理器资料、Astral发布元数据、本地既有候选记录。没有将官方可用性、历史CPU测试或网页说明记作本轮GPU实测结果。
