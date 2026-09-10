# 算法演进安装包与 FMU 验证

本流程只用于开发验证，不执行镜像发布、远程 Worker 注册或生产模型晋升。
必须绑定实际受测 Git 提交及 wheel SHA-256；同版本号的不同开发检查点不能互相替代。

## 独立安装包

先使用满足 `pyproject.toml` 的构建环境生成 wheel，然后用生产 Python 3.8 安装到独立目录。
本机 `.venv38` 原有 setuptools=56.0.0 且无 wheel，不满足构建要求；不要将这误判为训练依赖失败。
可以使用已有构建环境生成通用 wheel，再验证其 Python 3.8 运行兼容性。

```text
python -m pip wheel . --no-deps --no-build-isolation --no-index --wheel-dir <唯一构建目录>
python38 -m pip install --no-index --no-deps --target <独立安装目录> <wheel路径>
python38 scripts/verify_installed_evolution.py --source <源码绝对路径> --installed <独立安装目录> --wheel <wheel路径> --report <报告路径> --fmu
```

验证程序将安装目录置于导入路径首位并排除源码根目录，检查实际导入路径；逐字节对照包内文件、
安装文件与源码，强制要求 FMU 模板入包。随后经 API 完成 JointTemporalField、SAC、CNN 三张生产单，
校验 ONNX 和 FMU 下载，并创建 CNN 候选、检查父模型字节不变。
0.1.12 起该程序还检查候选配对评估与待审批边界；应使用与受测源码对应版本的验证程序，
不能用新程序声称旧版本支持新接口。本安装冒烟复用一个合成测试集作为两个角色，
只验合同；独立种子场景与逐项 RMSE 重算由 `verify_candidate_assessment.py` 验证。
使用已有运行依赖，因此不等同于完整依赖离线引导验收。

## Linux 原生 FMU

在一次性 Linux Python 3.8 容器中运行 `scripts/verify_fmu_container.py`。
参数为 `--source`、`--wheel`、`--wheelhouse`、`--report`，均传容器内路径。
保持 `--network none`、源码/wheel 只读挂载，安装只写入临时目录，完成后自动清理。
FMU 与 lxml 等原生库需要允许动态库加载的临时文件系统；若临时挂载为 `noexec`，会出现
`failed to map segment from shared object`。验证容器可使用专属 `--tmpfs /tmp:rw,exec,size=1g`；
这不是要求放宽生产系统全部临时目录权限，生产应单独评审受控原生库执行目录。

本轮用于测试的可选 Linux 依赖为 pythonfmu=0.6.5、FMPy=0.3.20、attrs=24.2.0、
lark=1.2.2、lxml=5.3.0、msgpack=1.1.0；基础镜像已含 NumPy、ONNX Runtime 等服务依赖。
Windows 跨平台 pip 解析可能仍按宿主选择 pywin32，不要将 Windows wheel 填入 Linux wheelhouse。
容器内执行 `pip check`，验证真实 Linux 动态库，而非仅检查 ZIP 中存在 `.so`。

## 取消与失败边界

`tests/fmu/test_package_failure_boundaries.py` 在构建前、原生验证前、步进时、发布前注入取消，
另注入实例化失败和推理对照失败。要求保留原始异常/取消，不覆盖旧产物、不留下构建临时目录。
这些测试与目标仿真软件兼容性、真实物理精度及硬实时保证是不同验收项。

`tests/fmu/test_fmu_retry.py` 另验证失败 Run 不允许下载、重试后的交付身份隔离，以及同 Run
节点缓存。0.1.13 起 CNN/JointTemporalField/SAC 支持重试来源链中已完成 FMU 节点导入；
不匹配或构建未完成仍重新执行交付（CNN 可按既有断点规则恢复），见 [复用说明](FMU重试阶段复用说明.md)。
0.1.13 验证程序在三张 FMU 生产单的最终提交点模拟失败，再核对新 Run 命中、来源及 FMU 字节一致。

## 0.1.13 本地安装包验证记录

wheel：502685 字节，168 个包文件与源码/安装目录逐字节一致。
SHA-256：`e33643f47097db5b26fedff0076b9b9e7ca801218a3f0e436ee41d690ff1c805`。
文件位于 `.codex-tmp/release0113/dsnnml-0.1.13-py3-none-any.whl`。
Windows Python 3.8.10 / Linux Python 3.8.20 独立安装后，三类 FMU 成功节点在最终提交故障后的
retry 中均命中复用，来源及 FMU 字节一致；复用 CNN 后继续创建候选及配对评估通过，四个原生 FMU 取消点通过。
本轮安装验证使用进程内 HTTP 客户端和真实节点 Worker，不宣称该项等于外部网络/目标机验收。
未上传包仓库、部署或自动批准业务模型。

## 0.1.12 历史本地安装包验证记录

最终 wheel：501101 字节，167 个包文件与源码/安装目录逐字节一致。
SHA-256：`435edf5569d2970cda58fce54cc5404f9f0cfe7a5d3176f602180babdf68c02d`。
文件位于 `.codex-tmp/release0112-final/dsnnml-0.1.12-py3-none-any.whl`。
Windows Python 3.8.10 / 断网只读 Linux Python 3.8.20 的三类 FMU、CNN 候选配对评估、
父模型隔离与四个取消点全部通过。CPU/CUDA 真实 HTTP 候选评估及独立 RMSE 重算通过。
未上传包仓库或部署生产；全量回归记录以 [交付基线](项目当前状态与交付基线.md)为准。

## 0.1.11 历史本地验证记录

最终候选 wheel：497373 字节，165 个包文件与源码/安装目录逐字节一致。
SHA-256：`ffce7951abd23c699ee38a54ceb6798d30153a8712a337336042ae06481fef25`。
文件位于 `.codex-tmp/release0111-final/dsnnml-0.1.11-py3-none-any.whl`，未上传包仓库或部署生产。

- Windows Python 3.8.10：独立安装后的三类 FMU 生产单、CNN 候选隔离及四个取消检查点通过。
- Linux Python 3.8.20：同一 wheel 在断网容器中独立安装，上述 API 与原生 FMU/取消检查均通过。
- Windows CUDA：联合训练和 SAC 的独立 HTTP 训练、FMU 生成与下载复测通过；不代表目标硬件性能验收。
- FMU 专项：27 项通过，覆盖正常加载、取消、实例化失败、推理对照失败、重试、同任务缓存和相同模型连续打包。
- 最终全量回归：1936 通过、2 跳过、161 告警，647.41 秒；详见 [交付基线](项目当前状态与交付基线.md)。

本轮发现并修复两个资源生命周期缺陷：

1. `FMU2Slave` 构造时已加载动态库；未实例化便取消/失败时，必须单独卸载库，否则 Windows 临时目录清理会掩盖原始异常。
2. Python 模块可被缓存，`__file__` 会保留首次解压目录；FMU 模板应使用每次实例化传入的 `resources`，避免重复加载时引用已删除目录。

修复前均有稳定失败的最小测试，修复后在独立 Windows/Linux 安装包中重复验证；
无临时调试日志遗留。预防措施是将“库已加载但实例未创建”和“同模型多次加载”列为必测状态。
