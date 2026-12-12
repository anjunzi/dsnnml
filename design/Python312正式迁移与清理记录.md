# Python 3.12 正式迁移与清理记录

日期：2026-11-22。状态：CPU开发基线迁移及本批限定验收完成；GPU、目标Ubuntu和全仓静态质量收敛未完成，尚非新交付放行。

第三批追加：用户确认两份其它项目已停用且自行删除后，外部`Desktop/python_3.8`经精确路径、版本、进程和引用检查已清理（5,076文件、94,464,025逻辑字节）。当前`.venv312`指向独立`.runtime312`，pip check通过。静态提示进一步降至389；两个Shape模块OpenAPI/非注解AST保持一致，Windows/Linux各140项只读接口检查通过，各2项实际训练对照排除，另31项资料合同通过。驱动取得官方Hotfix风险及禁止重启参数依据，仍未安装或重启。详见[分批记录](Python312静态检查分批收敛记录.md)，下文外部环境保留待确认的文字只作历史。

追加批次：静态提示已从646降至553；扩展验收检出并修复六处未显式保留TorchScript导出器的调用，以及远程预检测试资料的旧版本字段。此前限定矩阵未覆盖这些完整服务路径，不能据此宣称所有导出器完成迁移。具体文件、首轮失败及复验见[分批记录](Python312静态检查分批收敛记录.md)。宿主驱动升级已获许可，尚未安装/重启；工作区外Python3.8因两份其它项目仍有引用而保留，待确认是否停用。下述646条及待授权表述保留为前一批历史。

用户确认整体迁移 Python 3.12；旧两份 Python 3.8 ZIP 暂留，不重打包。Linux TPE 继续暂停，FMU 暂缓、WIN01 待审；实际任务、模型、数据库、停止凭据和原验收证据不改。

## 当前基线与风险

- 包声明只支持 CPython 3.12；正式 CPU 依赖锁采用已验证的 PyTorch 2.15.0+cpu、NumPy 1.26.4、SciPy 1.11.4、pandas 2.2.3、setuptools 84.2.1。API 字段、训练参数和严格恢复规则不变。
- Windows 独立解释器采用 Astral python-build-standalone 3.12.16，不依赖 Codex 安装目录；不是 PSF Windows 安装器。发布归档 SHA-256 `e23fe5b16926de1d81661b1a97352e89fb167549c55a6825796ccd0f32ec7f1b` 已本地核对。项目专用解释器 `.runtime312/python/python.exe`，新环境 `.venv312`；未修改系统 Python。
- 已将本仓库离线安装为`.venv312`的editable开发包，`pip check`及`dsnnml-prepare-wheelhouse --help`通过，安装报告在`.artifact-work/py312-project-editable-20261122.json`。pip生成的临时editable wheel不是新交付包，不修改旧两份ZIP；开发源码仍为未提交工作区。Linux验收容器在所有测试结束后已停止并保留，WSL系统Python未升级，不用于运行新版算法。
- Linux 候选继续使用既有隔离 Python 3.12.16 验收容器；本轮不构建交付镜像。Windows/WSL GPU 仍待驱动方案，不能借 CPU 结果放行。来源和驱动边界见[专门说明](Python312迁移运行时与GPU边界.md)。
- wheelhouse 合同改为基础 `2.0` / 可选配置 `2.1`，ABI 为 `cp312`；仍要求完整依赖、摘要和独立来源核验。旧 `1.x/cp38` 清单不能用于新环境。
- 旧 AdamW 状态与新版结构不同，必须按[严格恢复验收](跨版本严格恢复验收记录.json)拒绝，不填充字段、不修改来源或静默重训。既有同版本/跨版本回执不冒充本轮回归。
- FMU 的版本固定清单仅保留作未放行候选；准备清单/Schema 检查成功不等于 FMU 功能或部署批准。S3 仍为独立服务草案，未启动真实服务。

## 执行与验收记录

1. 新增 Python 3.12 元数据合同测试，先验证原声明失败，再修改入口。
2. 更新依赖锁、轮子验证、交付版本核验及 Docker/开发入口；封存 `DELIVERY_VERSIONS.json` 与两份 ZIP 不回写。
3. 移除包导入时对旧 Torch 的全局 ONNX 补丁。各导出器仍显式 `dynamo=False`，不改变导出器或训练方式。
4. 独立解释器导入SSL/SQLite/venv/ensurepip通过；本地file-URI＋官方摘要安装73项固定候选依赖及Ruff/pip工具，pip check、21模块导入和NumPy/Torch互操作通过；未依赖已删除的3.8环境。
5. 第一轮合同测试保留失败日志：包含受限环境拒绝硬链接、旧版本常量与文档引用未对齐。继续在不放宽原子写入和身份校验的前提下修复、复验。
6. 补齐目标版本的依赖条件计算：此前 `python_version` 写死3.8，新增“3.12必须依赖不能被忽略”的合成轮子测试先失败，修复后通过；完整版本和主次版本现在来源一致。
7. 新运行时生成的 OpenAPI 与旧快照仅四处字段类型不同：GraphShapeAdapter、BlackboxConstraintCalculation、GraphConstraintCalculation、GraphShapeConstraint 的 `parameter_count` 从旧快照的boolean更正为源码`Literal[0]`对应的integer/const 0。同步机械快照并新增整数/布尔区分测试；未新增字段，不改Shape计算或训练。
8. 部署预检报告升为`2.0`/`python_3_12`，新环境ID限定`ENV-PY312-LINUX-AMD64-*`；旧Python版本/旧环境ID严格拒绝。封存旧工具保留原合同，不能混用。本机Windows测试资料入口的基础镜像ID同步为实际核对的3.12.16镜像，未导出归档。

### 本轮实际结果（按范围分别记录，不相加重叠项）

| 检查 | 结果 | 本机证据 |
|---|---|---|
| Windows最终依赖/版本/交付合同 | 219通过，1个Linux专属检查跳过 | `.artifact-work/py312-migration-closed-contracts-20261122.xml` |
| Linux最终同类合同及POSIX命令流程 | 252通过 | `.artifact-work/runtime-torch215-linux-20261121/migration-closed-contracts-20261122.xml` |
| 两平台模型/数据/ONNX/gRPC限定矩阵 | 各220通过，35条告警分别保留 | Windows `py312-migration-windows-matrix-20261122/matrix.xml`；Linux `runtime-torch215-linux-20261121/migration-matrix-20261122/matrix.xml`，均位于`.artifact-work` |
| 两平台LSTM严格恢复HTTP | 各5通过，5条告警分别保留 | 上述目录各自`strict-http.xml` |
| 独立新解释器同版本恢复对照 | 训练器/HTTP共2通过 | `.artifact-work/py312-migration-same-new-20261122.xml` |
| 旧3.8/Torch2.4.1来源→新3.12.16/Torch2.15 | 训练器/HTTP共2项不兼容拒绝通过；来源未改、不重训 | `.artifact-work/py312-migration-cross-old-20261122.xml`；来源环境随后清理，原合成任务和回执保留 |
| 资料及API快照 | 54通过；304份文档链接/JSON检查零错误 | `.artifact-work/py312-migration-docs-closed-20261122.xml` |
| 合成归档/Windows基础镜像引用检查 | 24通过；不重打包旧两包 | `.artifact-work/py312-bundle-identity-20261122.xml` |
| 样例静态检查 | 16份生产请求、4份仅预检请求通过；没有训练样例 | `scripts.prepare_sample_data --check`实际执行 |
| Python语法 | 2009个源码/脚本/测试文件AST解析通过，不导入/不写pyc | 本轮命令记录 |
| 静态质量 | 本批核心7文件Ruff通过；**全仓646条提示，未清零**，旧py38规则对照145条 | `.artifact-work/py312-style-statistics-20261122.log`及`py38-style-comparison-20261122.log` |

失败和中间记录不删除、不与最终结果累加：初轮44项失败包含受限硬链接、未对齐的常量和文档；后续Windows24项/Linux9项环境前缀不一致已修复，新最终矩阵全通过；新测试三条误用`name`而非`check_id`已修复并重验。格式/接口快照更正后的结果单独登记，不将历史3.8验收冒充新环境资格。新运行时仍使用TorchScript导出器，弃用告警未隐藏。

## 清理规则与待办

先验证新环境可用，再对明确的项目内 Python 3.8 虚拟环境逐项核对版本、容量、进程与文件引用；删除环境目录不等于删除任务和模型。工作区外 `C:/Users/anjun/Desktop/python_3.8` 和 WSL 系统 Python 不擅自删除。旧环境安装包/轮子若仍被封存证据引用，先保留。

本批Windows四个项目内3.8环境及WSL两个专用临时环境已核对并永久删除，共8,521,263,440逻辑字节，约8.52GB。目录、容量、恢复边界和保留项见[清理记录](../deployment/docker/清理记录.md)，本机回执`py38-environment-cleanup-20261122.json`及`py38-wsl-cleanup-20261122.json`均保留在`.artifact-work`。旧两份ZIP已重新计算SHA，与原登记一致。外部解释器、WSL系统Python和仍被证据引用的旧依赖/镜像先保留；没有压缩WSL虚拟磁盘。

待完成：全仓646条静态提示分批收敛、其它模型/模式全量回归、GPU驱动方案和完整候选锁、目标Ubuntu与新版离线镜像验收。新两包暂不准备；真实S3选型/许可另议；不恢复Linux TPE自动推进。需要集中确认的是宿主GPU驱动升级/可能重启的安排，以及是否清理工作区外的独立Python3.8安装（不包含WSL系统Python）。
