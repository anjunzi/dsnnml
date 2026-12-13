# Python 3.8 受控回迁与清理记录

**2026-12-13 更新**：3.12仅留存历史测试证据，原停用容器已归档测试现场后移除，项目不再保留 3.12 环境包。下文“旧两包保留”仅指当时状态；本机现存交付与恢复限制见[清理记录](../deployment/docker/清理记录.md)。

2026-12-03阅读边界：当前执行顺序只见[唯一执行队列](当前推进计划-20261124.md)。本页按日期保存回迁、失败与清理过程；旧“当前/下一步/未开放”不覆盖后续能力。限定同网格S3输入、场/时序输出及真实故障恢复已按各自范围留证，详见[存储方案](对象存储接入方案与开发计划.md)，不是全部自定义路径或生产放行。Python3.8.20唯一开发/检查/测试，3.12仅留存；Linux TPE暂停、WIN01待审、FMU暂缓，不自动安装、部署、打包、删除或提交。原失败/通过与环境保留记录不改写。

## 2026-11-28：P2检查点保留的长路径误判修复

承接上一片Windows默认临时目录5项失败，未缩短路径或放宽断言。先仅把既有`test_checkpoint_index.py`夹具时间戳操作改为`io_path`，14项中11通过/3项仍在测试侧文件观察失败；继续适配既有文件大小/存在性观察后，13通过/1项真正进入服务保留逻辑失败：应移除两份旧溢出检查点，实际只移除清单，报告检查点数量和回收字节均为0，而非预期2份/2240字节。此结果证明上一片问题不全是测试夹具。

原因：`CheckpointIndex._remove_epoch_files`对Windows较长的真实检查点路径使用普通`stat`，路径访问失败被当作文件不存在，随后清单被移除，可能留下孤立检查点。限定修复只对检查点的`is_symlink/stat/unlink`复用现有`io_path`；原逻辑路径、身份/父目录比较、保护名单、排序、数量/时间策略及默认禁用保留策略不变。没有扫描或清除历史孤立文件，也不改变完整并发引用保护尚未完成的事实。

修复后Windows原默认临时路径49项通过（8项HTTP仍未选），Linux同组含HTTP的57项通过。两端均Python3.8.20；所有清单/文件删改仅在本批测试生成的合成目录，不访问实际任务。未训练、真实MinIO、GPU、Windows正常HTTP、安装或打包。现有Python3.8弃用警告保留。新候选`R38-P2-checkpoint-longpath-20261128.1`仅改服务和现有测试两个源文件；不是纯排版，不能沿用前片非导入AST不变结论。

完整失败到通过的XML与身份检查封存于`.artifact-work/p2-index-longpath-acceptance-20261128.json`：原5项夹具失败、适配后的3项观察失败、1项服务行为失败和最终49/57通过分别记录，不称首次全绿。29份对象存储合同、预检Schema、49数值样例及原暂存补丁保持；不回写旧封存报告。

未验证：固定更深路径下清单自身超过Windows长度边界的完整登记/查询/重建/保存读取链路，已提出沿用现有检查点接口的合成验收范围确认；本片不据默认临时路径结果宣称所有深度均通过。历史孤立产物应先做引用审查，不自动删除。WIN01待审、FMU暂缓、Linux TPE暂停；自定义输出准入扩展仍待确认。

## 2026-11-28：P2三个服务模块的标准库导入

在前片完整AST不变排版之后，仅整理`dsnnml/service/acceptance.py`、`candidate_parent.py`、`checkpoint_index.py`的标准库导入：移动typing别名位置，合并datetime同模块导入。修改前后非导入AST、全部名称/别名绑定、future及项目模块导入顺序一致；这次完整AST不相同，不沿用前片的“完整编译语义相同”结论。独立新进程导入三个模块未加载torch/numpy/onnx/onnxruntime/grpc，三文件Ruff通过；无训练、准入或依赖变更。

Linux Python3.8.20的57项通过，包含验收规则、索引重建/保护/双线程首次初始化、父模型只读预检及不合格提交拒绝。Windows原49项有44通过/5失败，均在测试夹具`_epoch_store`对较长默认临时路径调用`os.utime`时出现WinError3；换新建短工作区测试目录后，源码和用例不变，同49项通过。另8项HTTP未在Windows选择，不重复WIN01正常路径复测。原失败XML保留，不写成首次全绿。

短路径对照支持路径相关原因，但不代表长路径完整保留/清理链路已验：现有测试先在夹具处失败，尚未到达该链路。后续单独最小复现、核对文件存在与路径适配，再决定是否修夹具或服务，不能靠缩短路径宣称缺口已修复。测试中涉及保留策略的删除只作用于本批生成的临时合成产物；没有操作实际任务、模型或历史证据，没有新增隔离/清理执行授权。

证据：`.artifact-work/p2-service-stdlib-before-20261128.json`、`p2-service-stdlib-{win,win-shortpath,linux}-20261128.xml`和`p2-service-stdlib-acceptance-20261128.json`；候选`R38-P2-service-stdlib-20261128.1`。前片2237源码身份集合内仅这三个文件变化，29对象存储合同、前片修正的预检Schema、49数值样例与原暂存补丁分别核对；不是全仓冻结或全算法回归。Ruff剩287项（273导入、14暂停搜索字符串格式）。保持P1-2新增输出合同待确认、Linux TPE暂停、WIN01待审、FMU暂缓；不安装、部署、打包、提交。

## 2026-11-28：P2完整语法树不变的导入排版

继纯领域7文件之后，重新扫描321项导入遗留，从建议修复中筛选完整AST相同的项，再排除搜索/HPO和FMU路径；仅40文件、45处空行或长导入换行符合本批条件。没有调整任何模块/名称/别名的导入顺序，包括函数内延迟导入和原生库加载。涉及模型、数据/评估、执行/发布事务及部分测试；精确文件和修改前后摘要见`.artifact-work/p2-format-only-before-20261128.json`及`p2-format-only-acceptance-20261128.json`，不以“纯排版”省略证据核对。

40文件完整AST和Python3.8编译语义一致；编译比较覆盖指令、常量、名称、参数、闭包等，仅排除文件名及源码行号/追踪表。公开注解、枚举、请求/响应、默认参数、训练/恢复/准入逻辑均未改；异常堆栈的源码行号可能改变。不能把新字节身份直接称为旧候选，也不能据此授予新模型或生产资格。

Windows/Linux同191项轻量检查通过：模型前向/状态/ONNX、POD/RBF/DMD/状态空间降维、数据切分/特征、评估、敏感度/覆盖及时间对齐。每端6项神经网络训练收敛或CUDA检查未选，不计通过；EWC仅微型梯度/状态合同核对、未优化训练模型。未运行真实存储、完整训练或Windows正常HTTP复测。原有ONNX跟踪/动态LSTM警告和Windows pyreadline3退出警告保留，不隐藏为生产放行。

初次补丁因Windows输出编码导致中文上下文不匹配而拒绝；再次生成前逐文件验证原摘要，确认未局部应用，使用显式UTF-8后应用成功。随后40文件AST/编译对照和两端191项通过，失败不称为算法故障或首次全绿。

服务补验首次72项中71通过/1失败：证据清单测试仍使用报告2.0/Python3.12的旧合成成功夹具，而预检生成器与生产门禁已要求3.0/Python3.8。Windows单项复现同样失败；只更新`test_remote_evidence_manifest.py`夹具后，Linux包含门禁拒绝检查的完整90项通过。生产门禁源码未改，不放宽旧运行时或旧报告准入。

同时发现随库`contracts/deployment-preflight-report.schema.json`仍为2.0/`python_3_12`。在`test_deployment_preflight.py`补两项实际生成报告对Schema的回归（合成原生Linux与WSL快照），先因旧版本失败，校准版本后又揭示旧检查项名称；两项均校准后Windows/Linux同6项专项通过（其余19项未选）。Schema现在准确描述已存在的3.0输出，旧报告不回写；这不是启用3.12、升级运行时或扩大模型输出许可。

Windows证据/门禁25项中23通过，两个CLI原子写入用例在隔离环境临时目录及新工作区目录均因硬链接权限拒绝；普通Windows上下文下仅重验这两项通过，未改ACL或原子写入方式，不把环境分批结果写成25项一次全绿。Linux90项及两端6项是独立回执，不混合累计。初始XML、复验XML、源码/合同身份均封存于`p2-format-only-acceptance-20261128.json`；候选`R38-P2-format-only-20261128.1`，共40排版源文件、2处测试修正/补充、1份机器合同校准。旧29份S3相关合同和49份数值样例不变。

Ruff遗留降为290项（276导入、14搜索字符串格式），本批无依赖变化；Python3.8.20唯一执行、3.12仅留存。自定义输出合同扩大仍待确认；Linux TPE暂停、WIN01待审、FMU暂缓，不安装/部署/打包/删除/提交。下面335项是前片历史基线，不覆盖本节。

## 2026-11-28：P2纯领域层导入整理

P1-2新输出范围待确认时，本批只推进已授权静态维护，不改变准入。全库重新盘点为328项I001导入格式、14项UP031字符串格式；14项均位于搜索监督及相关测试，随Linux TPE暂停保留，不为消除警告改动恢复语义。

仅修改`dsnnml/domain/`下`anomaly_parameters.py`、`artifacts.py`、`component_registry.py`、`delivery.py`、`execution.py`、`model_graph.py`、`training_capabilities.py`的顶部导入空行与标准库排序。保留所有导入及别名、项目内部导入顺序；非导入AST完全一致，Python3.8公开注解、枚举显示/JSON值、参数和算法逻辑不改。隔离审计导入七模块后未加载Torch/ONNX/ONNXRuntime/NumPy/gRPC；不把这一结果外推整个服务的原生库加载资格。

Windows/Linux同61项领域测试通过；Windows枚举5项通过。证据为`.artifact-work/p2-domain-imports-{win,linux}-20261128.xml`、`p2-domain-enums-win-20261128.xml`及`p2-domain-imports-acceptance-20261128.json`，修改前AST/源码摘要单独保存在`p2-domain-imports-before-20261128.json`。未训练或写真实存储、未运行Windows正常HTTP复测；原暂存补丁保持，未安装/部署/打包/删除/提交。旧证据不回写；后续源码复用须核对这7处差异，不能按旧文件摘要声称字节相同。

整理后领域目录Ruff无遗留，全库仍335项（321导入、14搜索字符串格式）。Python3.8.20唯一执行，3.12仅留存；WIN01待审、FMU暂缓、Linux TPE暂停。下一继续核对能保持运行行为的导入格式小批次；新增合同/模型输出资格仍等用户确认。

补验：Linux枚举5项及训练能力/样例图声明/只读OpenAPI28项共33项通过（34.23秒），没有创建训练任务；`p2-domain-capabilities-linux-20261128.xml`。此接口检查不等于全OpenAPI快照重新生成或全服务验收。最终身份及资料检查归入`p2-domain-imports-final-20261128.json`，候选`R38-P2-domain-imports-20261128.1`；完整持续目标未完成，前述输出范围仍待确认。

## 2026-11-26：唯一执行基线与保留规则

用户确认所有开发、检查和测试只用3.8；3.12仅保留。当前Windows `.venv38`实际3.8.20，基解释器`.runtime38/python`；`pip check`通过。PATH中的MSYS/Conda/WindowsApps不等于本项目解释器，命令应显式指定`.venv38/Scripts/python.exe`，不要为通过检查切换到3.12。`requires-python`仍为`>=3.8,<3.9`，Ruff目标`py38`，锁定依赖未修改。

Linux原环境`.artifact-work/python38-linux-20261125/venv`保留；性能验收用`/tmp/dsnnml-r38-native-20261125/venv/bin/python`（也是3.8.20），不是3.12。这个`/tmp`副本是本机临时环境，不是交付基线，可能被宿主回收；缺失时应从已保存3.8环境核对重建，不能回退3.12。

本轮现有9项运行时/入口/路径/导出适配检查：Windows9通过；Linux首次8通过/1失败（缺Ruff二进制）。初次复制命令因跨shell引号失败，未复制；随后一次复验仍8/1，两个原XML均保留。改为独立、限定路径脚本，从原3.8环境复制相同Ruff0.16.1文件，未下载、安装新包或升级，完整SHA-256为`455c163b13faaf36be559a64bd68b3fb9ebd70dc4d1e3487861f4db6b65f7e4f`；第三份Linux回执9通过。不是一次全绿、不是全算法验收。回执`.artifact-work/r38-overall-runtime-win-20261126.xml`、`r38-overall-runtime-linux-20261126.xml`、后缀`-attempt2.xml`和`-attempt3.xml`。

基础静态`F/E9`检查通过，仓库样例只读核对16生产/4预检通过；未重新训练、上传、运行GPU或进入暂停的Linux TPE。3.12仅保留停止容器`dsnnml-py312-torch215-validation-20261121`和原资料，不重建此前已删除的Windows环境，不启动3.12做验收。当前清理只涉及6.12MB纯缓存，详见[清理记录](../deployment/docker/清理记录.md)。下文此前迁移/清理过程按原日期保留。

日期：2026-11-25。状态：受控开发入口、Windows/Linux本批CPU兼容验收及主要旧环境清理完成；尚非全项目/GPU/生产放行。

用户明确要求从 Python 3.12 回迁到 3.8，并确认按“仅离线／受控环境、仅可信模型与数据、不作为联网生产安全基线”推进。本记录优先于旧 Python 3.12 开发入口；历史验收、交付身份和失败记录不回写，不把旧通过记录算成本轮通过。

## 基线和边界

### 当前离线候选依赖检查（2026-11-26，仅静态）

已对现有包与当前锁进行只读核对：包含S3/gRPC/Optuna及构建工具时，CPU64包、CUDA77包的Python3.8声明、Linux x86_64/glibc≥2.28标签和有效依赖关系无缺口。基础/S3文件摘要本轮重验，CUDA14包全字节结果复用前一片；没有安装或导入候选包，也未进行GPU运行。报告`.artifact-work/r38-runtime-closure-comparison-20261126.json`。

旧59包清单只含基础/gRPC/Optuna，不含S3新增5包；旧schema1.1及锁摘要也不符合当前严格入口。Linux原入口已实际拒绝，证据`.artifact-work/r38-runtime-gate-observation-20261126.json`。因此**包字节可供独立候选复用，不代表旧环境包已批准复用**；不改旧清单、不仅换release绕过。下一步仍需S3离线依赖合同、来源批准、独立环境及运行验收，暂不重新打包。Optuna静态检查不恢复暂停的Linux TPE开发。

### Linux启动性能对照（R38-P1-1，2026-11-25，本片终态）

最新：第二候选两平台各95项精确CPU/HTTP矩阵通过，记录`.artifact-work/r38-decoder-matrix-acceptance-20261125.json`；Linux为同一临时运行时12+83项，原挂载盘失败完整保留。此结论取代下面过程中的“仍在验收”，不是正式发布/GPU/任意深度资格。临时运行时约1.47GB逻辑容量仍供导入失败专项使用，不清理任务、模型、数据库或旧环境，不重打包。

后续多代验收发现Windows挂载盘上的现有Linux环境启动成本较高：独立decoder从启动到入口15.272秒；不训练的最小测量中ONNX导入1.983秒、Torch导入15.524秒、首次空Adam构造6.414秒，第二次约0.000115秒。不能把这些全部解释为算法训练或导出耗时，也不能直接延长30秒限制。

已建立专用临时副本`/tmp/dsnnml-r38-native-20261125`：只复制现有Python3.8.20及依赖，46,343文件及链接、1,469,344,592逻辑字节逐一验同；`venv --without-pip`创建新前缀，不下载/安装/升级任何包。原挂载盘环境、任务、模型、旧两包及失败证据不变。验同报告`.artifact-work/r38-native-runtime-20261125.json`；`pip check`通过，独立探针确认没有从`/mnt/c`映射共享库。两次无训练测量的Torch导入1.000/1.062秒、首次Adam0.427/0.473秒，相比挂载盘15.524/6.414秒明显降低。

该临时运行时用于继续限定性能诊断，不替换正式开发入口；约1.47GB新增逻辑容量不是已释放空间，不含任务模型，验收输出仍留在工作区。原12项深层用例在新目录实际11通过/1失败、406.05秒，第四代decoder仍30秒超时，因此不能将环境改善写成完整恢复已通过。原挂载盘9通过/3失败的回执和现场保留，下一步独立第四代交付诊断不重训来源。临时副本因后续对照验收仍需使用而暂留，结束后再明确保留或安全清理。

### 当前固定基线

性能后续（同一临时运行时、未换包）：第二候选`.2`去除同次观察中的重复请求预读取，保留每次最终完整字节/身份核验后，原12项全部通过/392.85秒；Windows对应46项全部通过/324.47秒。第四代清单约26秒，原30秒不变。受影响安全/HTTP矩阵仍在验收，不能把12/46项扩大成完整恢复或生产资格。临时运行时继续保留用于剩余Linux检查，未删除原环境/任务/模型，未生成交付包。

- 新 Windows 独立解释器：`.runtime38/python/python.exe`，Python 3.8.20；开发环境 `.venv38`，不改系统 Python。来源为 Astral python-build-standalone 20241002，不是 PSF Windows 安装器。下载归档 SHA256：`41b6709fec9c56419b7de1940d1f87fa62045aff81734480672dcb807eedc47e`，已与上游归档摘要核对。
- 依赖：PyTorch 2.4.1（CPU `+cpu`，CUDA `+cu121` 单独待验）、NumPy 1.24.4、SciPy 1.10.1、pandas 2.0.3；HTTP/gRPC及签名依赖复用历史固定兼容版本。开发入口 `requirements.txt` 指向 `requirements-py38.txt`；S3 独立使用 `deployment/validation/requirements-s3-py38.txt`。
- S3 客户端为 boto3/botocore 1.37.38、s3transfer 0.11.5、urllib3 1.26.20。MinIO 独立服务及存量对象不变；本批Windows真实隔离接入回归已通过，其它历史模型的S3资格仍须按3.8补验，不能套用3.12回执。
- Python 3.8 已停止官方维护；PyTorch 2.4.1 受官方 `GHSA-53q9-r3pm-6pq6` 检查点加载漏洞影响，`weights_only=True` 本身不足以证明安全。保留签名、可信来源和严格恢复，不接收不可信模型/检查点，不作联网生产安全承诺。
- 保留任务、模型、数据库、停止凭据、部分产物、历史验收与旧两份 ZIP。新版/旧版检查点不兼容时明确拒绝，不删字段、补造凭据或静默重新训练。
- Linux TPE 暂停，WIN01 待审，FMU 暂缓，公开同网格时序 S3 准入仍关闭。不自动生成交付包或提交推送。

## 修改和验收顺序

| 阶段 | 工作 | 当前状态 |
|---|---|---|
| R38-01 | 源码、依赖、环境及引用盘点；安全范围确认 | 已做静态盘点，用户已确认范围 |
| R38-02 | 独立 3.8.20 环境、精确依赖、源码及交付合同适配 | Windows/Linux安装、pip check、21模块/数值互操作探针通过 |
| R38-03 | Windows 导入、类型/Schema、OpenAPI、样例和模型/导出/严格恢复 CPU/HTTP | 最终452通过、1项POSIX专属跳过；另有MinIO真实HTTP和跨版本拒绝通过 |
| R38-04 | Linux 同候选、gRPC、真实隔离 MinIO及跨版本严格拒绝 | Linux原矩阵446通过/7代理错误，gRPC9项定向复验通过覆盖原7错误；真实MinIO及3.12→3.8拒绝在Windows完成 |
| R38-05 | 验证替代环境后移除 `.venv312`/`.runtime312`；核对独立候选及缓存 | 旧Windows主环境及两份候选已清理，共约4.00GB逻辑容量；旧Linux容器含证据，保持停止并保留 |
| R38-06 | 收敛文档与环境身份；另行安排 GPU 和交付 | 当前入口/状态/清理已同步；GPU、更广恢复、交付未放行，不重打包 |

源码适配只针对运行时差异：现代类型注解转换为 `typing`、UTC 使用等价 `timezone.utc`、路径包含检查保留原解析策略；ONNX 通过局部 TorchScript 适配器处理 `dynamo` 参数，不在包导入时修改全局 Torch。保留动态轴、归一化、评估公式、恢复证据与预算，需运行回归确认。

离线依赖合同采用新的基础 `3.0` / 可选 `3.1`、ABI `cp38`，部署预检报告为 `3.0`。拒绝直接套用历史1.x或3.12的2.x清单；不篡改旧两包或它们的摘要。即使都是3.8，也必须重新核对环境依赖、源码和独立身份后才能决定复用。

## 本轮事实与证据

- 全部2,131个Python文件静态扫描；106文件包含待核对点：52处新标准库导入、326处即时类型注解候选、10处方法候选、36处导出关键字候选。语法解析不等于3.8导入成功；延迟注解也需Pydantic运行检查。回执 `.artifact-work/python38-return-static-20261125.json`。
- 上一轮3.12临时验收容器确认仅有等待进程后停止，容器/证据未删除，独立MinIO保持运行；移除 `temporal_field_execution.py` 的临时计时输出，未实现或宣称修复原Linux交付超时。
- 首次使用新解释器联网安装因TLS/机器额外索引失败，未关闭TLS；改用现有下载环境、清除pip额外源配置，从官方CPU索引及PyPI下载，再离线安装。首轮离线解析发现缺少3.8专用 `pkgutil-resolve-name`，已补固定1.3.10，重试中。不是生产安全审查回执。
- 退役环境首份盘点记录了嵌套vendored依赖但未记录完整位置，删除前校验拒绝，尚未执行删除；追加精确路径盘点后才能删除。错误记录保留，不计清理收益。

### 本批追加结果（以此段覆盖上方过程状态）

- Windows独立解释器3.8.20（OpenSSL1.1.1w），固定依赖离线安装及editable注册完成，`pip check`通过。安装回执 `python38-return-install-20261125.json`、`python38-return-editable-20261125.json`；一次性editable wheel不是交付包。Linux独立解释器/虚拟环境位于 `.artifact-work/python38-linux-20261125/python` 与 `venv`，不改WSL系统3.8.10；安装回执、依赖检查和21模块探针已通过。Linux归档官方SHA256为 `285e141c36f88b2e9357654c5f77d1f8fb29cc25132698fe35bb30d787f38e87`。
- 兼容修复包括：现代类型注解及路由`response_model`、等价UTC、词法路径包含检查、Windows reparse拒绝、旧版严格查询解析对空字符串的差异、ONNX局部TorchScript适配。路径工具初轮同名文件编辑导致原`io_path/plain_path`导入失败，已恢复原函数并仅追加兼容函数；最终diff保留原实现。未削弱任何路径/来源校验。
- 保持五类字符串枚举既有`str/format`显示与JSON值；GraphShape的Literal改用已锁定typing_extensions实现，避免3.8把0与False混淆。OpenAPI和HTTP示例快照无需改动，35项接口/适配检查通过。初轮5项枚举、3项文档/Schema失败留证，新增文档索引已更新。
- Windows原生顺序门禁初轮5项中2项失败，与现有维护指南的两个已审查DLL精确一致。使用原显式工具，仅将新`.venv38`内两份DLL改名为`.dsnnml-preserved`；先系统绝对路径探针，未修改系统运行库，未删除备份。准备后5项全通过，前/准备/后回执分别 `python38-native-before-20261125.json`、`python38-native-prepared-20261125.json`、`python38-native-after-20261125.json`。这是经过显式准备的环境，不能声称未经调整的干净安装；WIN01仍待审。
- Windows最终合并回归 `python38-return-final-windows-20261125.xml`：**452通过、1跳过、284.30秒**；涵盖元数据、适配器、OpenAPI、依赖/交付合同、模型/导出/评估、gRPC、S3及LSTM普通/候选严格恢复。中间143项中4失败→S3/严格84项中1失败→路径46项全通过，均保留，不将重叠项相加。未执行完整17,668项。
- 全仓收集 **17,668项、81.49秒、退出0**，只收集不运行；日志 `python38-return-collection-20261125.log`。全仓Ruff的`F,E9`检查通过，**不是所有风格规则清零**。322项文档链接/JSON检查无错误；仓库样例16生产/4预检只读检查通过，不等于完整准备包18/5重跑。
- 微型同宿主3.12/Torch2.15→3.8/Torch2.4.1检查点恢复，原训练器及HTTP retry共 **2通过、59.42秒**：明确因优化器schema差异拒绝，无训练epoch/新模型、来源摘要不变。回执 `python38-return-cross-runtime-20261125.xml`。不保证所有跨版本权重都可继承。
- 已有回环隔离MinIO固定镜像核验后，采用全新`acceptance/http-python38-return-20261125`前缀，临时受限STS不把root凭据交给算法，真实S3预检/提交/1epoch/ONNX/重建幂等/错范围拒绝全部通过；证据 `python38-minio-http-20261125/acceptance.json`。原对象和样例快照未覆盖。仍非生产MinIO或任意组合资格。
- 两个历史3.12候选环境已永久删除63,786文件、2,609,568,049逻辑字节，身份清单及原验收留存。当前`.venv312`43,605文件/1,232,111,279字节，`.runtime312`3,561文件/153,403,554字节；已盘点未删除，不把待清理数字计入收益。
- 当前源码/合同2,149文件指纹保存于 `python38-return-source-20261125.json`，采集于Windows最终回归期间、Linux回归前；后续复核未变。历史第二十片11文件指纹不覆盖本次迁移，不混称同候选。

上述本机文件均位于 `.artifact-work/`，过程记录不删除，以下收尾结果为最新状态。公开同网格时序S3仍关闭。

### 收尾实测与清理结果

- Linux原453项矩阵结束：**446通过、7个setup错误、595.53秒**，无断言失败。7个错误来自同一gRPC回环连接夹具超时，保留原 `python38-linux-20261125/final-linux.xml`，不改写为全绿。
- 定向原测试再次复现（2通过/1错误）；独立无模型通信探针证实：WSL代理环境下端口有效、TCP可达但gRPC不连通，只有对回环地址设置进程级 `no_grpc_proxy=127.0.0.1,localhost,::1` 时通过。没有更改系统代理、全局SDK、算法代码或10秒超时。该配置不用于外部地址或绕过存储代理策略。
- 使用上述进程级配置重验原gRPC文件：**9通过、13.22秒**，`python38-linux-20261125/grpc-loopback-final.xml`逐项覆盖原7错误。Linux453个唯一用例全部有通过证据，但这是原矩阵加定向复验，**不是单次453全绿**；其中2项重复通过，不相加计数。Windows原453项为452通过/1POSIX平台跳过。
- 两平台源码与合同2,149文件指纹收尾复核未变；只读样例16生产/4预检、Ruff F/E9及Windows `pip check`再次通过。历史PyTorch告警/弃用告警保留，不认定安全风险已消除。
- 已再次核对Windows主3.12环境无运行进程、全目录无链接、精确目录范围、文件数量/容量与包元数据不变，然后永久移除 `.venv312`、`.runtime312`：47,166文件、1,385,514,833逻辑字节。回执 `python312-primary-cleanup-20261125.json`。加上前述两份候选，共 **110,952文件、3,995,082,882逻辑字节（约4.00GB）**；不是物理释放量或回收站可恢复承诺。保留解释器下载归档、包身份及wheel来源，可重新建立历史环境。
- 旧容器 `dsnnml-py312-torch215-validation-20261121`保持停止。只读检查发现其 `/tmp/pytest-of-root` 仍含检查点、ONNX和失败Run现场，因此不删除容器及其基础镜像；挂载的历史Linux证据不变。旧py312锁定文本标记退役/历史，不再是安装入口；保留小文件便于解释历史证据。第三方工具或系统自带Python不在清理范围。
- 两份封存ZIP再次校验完全不变：环境3292670619字节/SHA256 `10d1ae4e283c08aebb763474197d46d5ecf4f27daccefa15d96baee33570b2ed`；release12843914字节/SHA256 `3c133467a7218cc1421440bb27faba26d0aa88206e9972167ce88aa0b08b771c`。未新建交付包，未部署、提交或推送。
- 收尾文档/接口/运行时合同43项通过（12.55秒），回执 `python38-return-close-contracts-final-20261125.xml`。初轮42通过/1失败是README缺少“已确认”受控边界说明，补回已确认范围后重验，未修改测试断言。322文档复核无错误，`git diff --check`通过（既有换行提示保留）。独立收尾核对 `python38-return-close-20261125.json`验证两平台逐项对应、Linux原7错误均有通过复验、2,149源码/合同摘要未变、已删环境确实不存在、旧ZIP摘要不变；这只是证据核对，不重复计为新的训练验收。

### 下一步优先级

1. 在3.8受控基线上补齐CNN时序组合、FieldSurrogate及其它S3模型的受影响严格恢复场景；复用合同和原测试，不把3.12成功记录转计3.8，也不自动重训来源任务。
2. 对原P2-C7a多代PODDecoder超时和导入失败凭据窗口，以新的3.8候选分别定位；保留30秒限制、祖先证据、预算和最终重验。该问题不因本批基础回迁通过而关闭。
3. GPU/cu121单独核对驱动和依赖后补验；尚未安装GPU依赖或确认目标Ubuntu资格。WIN01待审、FMU暂缓，Linux TPE继续暂停。
4. 旧Linux容器的内部测试现场先单独归档、验摘要与引用后再清理；其余历史wheel/解释器归档暂留用于重建，不对未确认的模型/数据库批量删除。
5. 交付另行确认。环境复用须重新计算运行时/依赖/合同身份；不能仅因为回到3.8就宣称旧环境包可搭配新release。

## 2026-11-28：P2服务标准库导入整理

需求P2/static-nonsearch，候选`R38-P2-stdlib-imports-20261128.1`。从当前287项Ruff告警筛选57个服务文件，先保存原文/摘要和两端加载观察，再仅应用获批标准库导入重排、同模块导入合并与空行整理。非标准库导入相互顺序、类型注解和其余完整AST保持；标准库初始化顺序确有变化，不称完整AST/代码对象不变。搜索、TPE、HPO、图像和FMU路径排除，公共runner/order仅有该导入整理。

- 修改文件：完整57文件清单见本地`.artifact-work/p2-stdlib-plan-20261128.json`及`p2-stdlib-verification-20261128.json`，涉及只读API、数据校验、节点/订单、远端协议/存储及维护命令；另同步本记录、当前队列、状态、待办和Git审查清单。无新增公共接口或训练功能。
- 先后核对：Windows与Linux均使用Python3.8.20，57模块导入成功，自己定义的类/函数签名、方法签名及注解字符串前后一致；仅归一化对象地址，不声称完整`get_type_hints`或所有行为等价。原生入口沿用ONNX先于Torch，未启动服务/CLI主函数。
- 实际回归：Windows17项、Linux21项通过；共同14项远端协议序列化/状态/身份限制和3项3.8入口保护，Linux另外4项OpenAPI快照、整数/布尔类型、请求示例及来源检查。未训练、没有真实存储写入或服务退出试验。API文档快照保持。
- 静态结果：57文件3.8编译和完整Ruff通过；`dsnnml scripts tests`同口径由273 I001＋14 UP031降为216＋14，共230。与D-05身份比较，原2252源码仅这57处变化，余2195不变；另4个其它队列文件只观察、身份保持。
- 回执：本地`.artifact-work/p2-stdlib-before-{win,linux}-20261128.json`、`p2-stdlib-after-{win,linux}-20261128.json`、`p2-stdlib-guards-{win,linux}-20261128.xml`；计划、验证器、结果与最终`p2-stdlib-review-20261128.json`分别封存，不覆盖旧候选。
- 警告保留：cryptography的3.8弃用、WSL启动配置缺conda、Windows pytest成功退出后的pyreadline3析构OSError。无新的测试失败；这些环境提示未在本批修改。
- Standards硬违反0/可落实结构问题0；Spec可证明问题0。未做全仓回归、真实训练/GPU/MinIO/退出恢复、目标环境、安装/部署/打包/删除/提交，WIN01待审、FMU暂缓、Linux TPE暂停。下一继续剩余非搜索导入的分批审查；不因静态通过扩张自定义输出或生产资格。

## 2026-11-28：P2核心模块标准库导入与检查点测试路径

需求P2/static-nonsearch，候选`R38-P2-core-stdlib-20261128.1`。20核心模块重排标准库，保留全部其它AST及非标准库相互顺序：守恒过滤、ONNX校验/签名、推理引擎、PINN框架、异常/CNN/Parquet/时序场数据、构造/训练器、数据清洗/版本/日志、指标有效性/指标、增量与检查点模块。没有改函数体、公式、注解、HTTP合同或执行模式。`metrics.py`原CRLF导致工具替换块携带CR，本批只规范替换块换行，不改变文件正文；完整20清单及原文在本地`p2-core-stdlib-plan-20261128.json`。

Windows第一轮80项中74通过/6失败，Linux80全部通过；两端均未选择5项实际训练用例。Windows失败分别是检查点测试篡改文件、判断当前代存在、全局候选篡改、三种损坏归档写入，发生在测试调用普通Path I/O处。先用最小合成数据对照原源码与当前源码：360/361字符路径均保存1372字节检查点并恢复值1，扩展路径可读、普通Path读失败，确认不是服务漏写或本次导入引起。诊断原输出在`p2-core-path-diagnosis-20261128.json`，不以Linux通过掩盖Windows失败。

限定修正`tests/training/test_resume_checkpoint.py`：6处失败相关的读写/存在性/枚举表达式复用已有`io_path`，保留原逻辑路径、断言和默认临时目录，不缩短路径、不放宽恢复条件。没有改服务行为，亦未顺带重写其它用例。最终Windows/Linux同80项通过，5训练用例均不选；覆盖小张量指标/清洗/守恒、数据指纹、日志、签名和临时检查点身份/损坏/候选规则。独立Linux4项API文档/类型/请求样例检查通过，API快照不变。测试中的文件淘汰仅作用于本次临时合成检查点，无实际任务/旧模型清理。

前后两端各20模块实际加载、函数/类/方法签名及注解观察一致，不声称完整行为或全AST等价。精确差异守卫确认20模块其余AST未变、测试文件仅上述6处＋1导入；原2252源码仅本批21处变化，4个其它队列观察文件保持。21文件3.8编译与Ruff通过，全口径余196 I001＋14 UP031，共210。

证据：`.artifact-work/p2-core-before-{win,linux}-20261128.json`、`p2-core-after-{win,linux}-20261128.json`、初始`p2-core-checks-{win,linux}-20261128.xml`、最终`p2-core-checks-final-{win,linux}-20261128.xml`、`p2-core-api-linux-20261128.xml`、`p2-core-verification-20261128.json`及最终封存`p2-core-review-20261128.json`；原失败不覆盖。诊断脚本/合成文件留在明确的`.artifact-work/p2-core-path-*`范围，不新增生产调试代码。

cryptography 3.8弃用及WSL启动配置缺conda警告保留；没有真实训练、GPU、MinIO写入、HTTP监听、服务退出或完整深层路径链验收。5训练用例未运行不等于失败或已通过。没有安装/部署/打包/删除实际资料/提交；WIN01待审、FMU暂缓、Linux TPE暂停，VAR-02～04未答复前不扩大资格。下一分批核对脚本/测试的非搜索导入，保留原生加载顺序；完整并发引用保护/隔离执行及目标交付仍是独立未完成项。

## 2026-11-28：P2脚本与测试导入整理

需求P2/static-nonsearch，工具候选`R38-P2-tools-stdlib-20261128.1`。仅48文件标准库导入重排/合并与格式：16脚本、28测试模块及4测试辅助模块；不执行脚本主函数、训练、容量或部署路径。非标准库相互次序、全部其它AST（包括注解、测试断言及局部导入顺序）保持；部分局部导入只有空行/多行格式调整，不称完整AST完全相同。具体路径、原文及摘要见本地`p2-tools-stdlib-plan-20261128.json`，搜索/TPE/HPO/图像/FMU路径保持排除。

先核对48模块顶层代码并在两端保存导入基线，后复验函数/类/方法签名、注解，观察一致。只修改脚本/测试，原2252源码余2204项及4个其它队列观察文件保持，算法/29对象合同/49样例不变。首次补丁终端输出中文编码不匹配，应用被拒；逐一核对48原摘要均未改变。改用ASCII转义传送完整Unicode补丁成功，不删除中文上下文或重写正文。48文件3.8编译与完整Ruff通过，全口径告警210→155（141 I001、14 UP031）。

实际检查使用Python3.8.20：Windows首次74项中73通过，证据写入器创建临时硬链接被WinError5拒绝；不改原子不覆盖策略、不跳过该测试，授权执行环境中按相同74项复验全部通过。Linux74全部通过。选择包括3.8元数据、部署预检合同、模拟Docker命令、内存S3场发布合同及日志；无真实Docker调用、S3上传、模型训练或部署。该权限失败不归为WIN01，不重复Windows正常HTTP路径。

两端另验6个命令的`--help`：serve、prepare_minio_test、probe_gpu_memory、verify_cnn_capacity、verify_deployed_service及pinn_heat1d_benchmark；均在参数帮助后退出，没有运行GPU探测、容量测试、创建密钥、HTTP连接或训练。28个测试模块仅收集450项，按`not search and not tpe`不选3项，剩447项两端完整nodeid一致；**仅收集不是447项执行通过**，未运行训练/部署夹具。Linux收集实际耗时93.87秒后正常退出，没有重启或增加超时。

本地证据：`p2-tools-before-{win,linux}-20261128.json`、`p2-tools-after-{win,linux}-20261128.json`、`p2-tools-help-{win,linux}-20261128.json`、`p2-tools-collect-{win,linux}-20261128.json`；初始`p2-tools-checks-win-20261128.xml`、授权`p2-tools-checks-final-win-20261128.xml`、`p2-tools-checks-linux-20261128.xml`，以及`p2-tools-verification-20261128.json`、最终`p2-tools-review-20261128.json`，均在`.artifact-work`。保留cryptography 3.8弃用、WSL配置缺conda、Windows成功退出后pyreadline析构提示。

本批不证明全模型运行或生产资格，不将旧MinIO/训练/恢复证据改记为当前候选重验；没有安装、部署、打包、实际隔离/删除、提交。下一按模块审查剩余非标准库/局部导入的必要顺序，不继续全自动排序。Linux TPE暂停、WIN01待审、FMU暂缓，自定义输出VAR-02～04及完整清理执行仍等明确范围，不扩大许可。

## 2026-11-28：P2惰性导出适配器导入整理

需求P2/static-nonsearch，限定候选`R38-P2-lazy-export-imports-20261128.1`。剩余导入中35个文件将TorchScript适配器提前置于标准库/其它原生导入之前。核对`dsnnml/__init__.py`、空的`dsnnml/export/__init__.py`及`dsnnml/export/torchscript.py`：适配器顶层只导入inspect、定义函数，Torch在实际函数调用内加载。两端独立Python3.8进程确认导入适配器不会将torch/onnx/onnxruntime/numpy加入sys.modules；新增`tests/contracts/test_export_adapter_import_order.py`永久守卫这一前提。没有更改适配器实现或全局Torch设置。

在此依据上仅移动该适配器和标准库导入，35文件包括10算法/服务、2脚本、23测试；其它非标准库相互顺序、完整其余AST（函数体、注解、断言）保持，非“完整AST不变”。原2252源码只有35项变化，新增保护测试后2253；4个其它队列观察文件、29对象合同、49样例、原HEAD/暂存区保持。完整清单与前后原文在本地`p2-export-imports-plan-20261128.json`，精确差异守卫`p2-export-verification-20261128.json`，没有以旧报告代替本轮运行。

本轮Windows51项、Linux55项通过：1惰性加载保护＋5个既有3.8适配检查＋2个单/双层LSTM动态batch测试＋37个ONNX结构/边界检查＋6个CNN映射检查；Linux另加4个API快照、类型与请求示例检查。LSTM实际比较PyTorch与ONNX的y/h/c，batch1/2/4、非零初始状态、连续5步状态反馈及逐条一致性均验证。CNN实际导出1D/2D/3D、有/无BatchNorm的微型随机模型，检查全部权重精确映射、RNG/参数不变；映射通过仍不授予训练资格。没有训练或优化器更新，不外推完整组合交付/恢复或所有模型。

两端另各35模块前后加载、类/函数/方法签名及注解观察一致。36个变更/新增文件3.8编译和Ruff通过，全口径告警155→120（106 I001、14 UP031）。回执为`.artifact-work/p2-export-before-{win,linux}-20261128.json`、`p2-export-after-{win,linux}-20261128.json`、`p2-export-checks-{win,linux}-20261128.xml`及最终`p2-export-review-20261128.json`。LSTM导出的通用动态batch警告保留，实际状态输入/输出维度与数值已按上述批量核对；Linux的cryptography 3.8弃用、WSL缺conda提示保持，不通过隐藏警告声称无问题。

本轮无新的用例失败，无真实S3/GPU/HTTP监听/进程退出或生产环境验收，无安装/部署/打包/实际删除/提交。状态页的三条旧P2快讯合并为当前一句，原分片/失败/资格边界仍在本维护记录与审查清单保留。下一继续逐类核对剩余非标准库及局部导入，不能从静态工具建议推导可随意交换加载次序；Linux TPE暂停、WIN01待审、FMU暂缓，VAR-02～04与实际清理执行仍待范围确认。

## 2026-11-28：P2剩余标准库与局部导入排版

需求P2/static-nonsearch，限定候选`R38-P2-import-fragments-20261128.1`。逐告警检查而非整文件修复，7文件10处：服务`cnn_temporal_semantics_process.py`、`job_manager.py`、`maintainer_session.py`、`s3_service_config.py`，命令`scripts/offline_delivery.py`，测试`test_removed_runtime_overrides.py`、`test_evaluation_contract.py`。订单共享模块只变顶层标准库和普通提交/预检、POD识别恢复导入的空行或换行，不修改搜索分支、准入、停止/祖先/预算校验。其它非标准库相互顺序、全部其余AST（含注解、断言）、局部导入作用域保持；不是完整AST不变，也不是自动交换原生库。

两端Python3.8.20先保存7模块的导入/函数类方法签名及注解，修改后观察一致。原2253源码仅这7项变化、其余2246项及4个身份外观察文件保持；29对象合同、49样例、原HEAD/暂存区和旧两包保留，无新源码文件。7项编译通过，全口径Ruff120→110（96 I001、14 UP031）；修改文件内仍有11项非本批导入告警，不能称7文件Ruff全绿。

本片实际Windows52/Linux84通过：评估合同4、运行资源拒绝旧字段28、内联拒绝7、当前资源往返1、工作进程创建前拒绝7、合成安装文件身份5。Linux另28项订单/预检/retry接口旧字段拒绝及4项API快照/类型/请求示例；拒绝检查不执行任务。身份测试只操作独立合成临时文件，不安装或改交付包；不选搜索执行器、训练/真实存储/监督退出用例，也不重复WIN01正常HTTP路径。

本地记录`.artifact-work/p2-import-fragments-plan-20261128.json`保存精确前后文本及保留理由；`p2-fragments-before-{win,linux}-20261128.json`、`p2-fragments-after-{win,linux}-20261128.json`、`p2-fragments-checks-{win,linux}-20261128.xml`、`p2-fragments-verification-20261128.json`和`p2-fragments-review-20261128.json`绑定本片身份。没有新用例失败，cryptography 3.8弃用及WSL缺conda提示保留；观察导入一致不是完整运行等价证明。文档检查另列，不累加历史验收数。

下一分类剩余必要导入顺序及独立范围，不清除告警来伪装全仓完成。VAR-02～04新准入仍待确认；Linux TPE暂停、WIN01待审、FMU暂缓。无安装、部署、打包、实际任务隔离/删除或提交；严格恢复及旧证据不变。

## 2026-11-28：P2同模块名称导入整理

需求P2/static-nonsearch，限定候选`R38-P2-named-imports-20261128.1`。12文件各1处，只排序、拆分或合并**同一实际模块**的具名导入并整理标准库；不改变非标准库模块之间的加载先后、不提升局部导入、不改函数体/注解/测试断言。服务3项：`app.py`、`job_manager.py`、`maintainer_session.py`；脚本3项：`maintainer_supervisor.py`、`offline_delivery.py`、`split_delivery.py`；测试6项：`test_python38_adapters.py`、`test_environment_reuse.py`、`test_maintainer_docker.py`、`test_lstm_dynamic_batch.py`、`test_cnn_temporal_payload_variants_api.py`、`test_cnn_temporal_semantics_nd_api.py`。订单只整理同一S3降维恢复模块的函数名称，不改搜索/恢复条件；Docker测试仅改导入，不运行其容器夹具。

先逐处查看精确差异，限定名称必须来自已有普通`.py`模块的已定义绑定，不处理`from package import submodule`的潜在加载重排。两端先后导入12文件，类/函数/方法签名及注解一致；另对12个被重排名称的来源模块检查33属性均在模块字典中、无动态`__getattr__`，正向/反向导入均绑定同一对象，前后值/身份描述一致。来源文件摘要保持。AST校验只归一标准库及同模块名称组；模块顺序、作用域及其余AST保持，**不是完整AST不变或完整行为等价证明**。

特别检查`training/evaluation_contract.py`虽是纯映射函数，父包`training/__init__.py`会提前加载builder/data/metrics/report/trainer；因此本批没有把它当成可任意移动的惰性模块，也不照搬上一批TorchScript适配器的结论。此类跨模块/父包加载关系留后续独立核对。

Python3.8.20实际Windows49/Linux53通过：适配合同5、单/双层LSTM动态状态导出2、合成环境复用41、缺验收回执时导出拒绝1；Linux另API快照/类型/示例4。LSTM为随机微型模型，无优化器训练，比较batch1/2/4、非零h/c连续5步的PyTorch/ONNX与逐条运行。环境测试只创建独立合成文件/小型占位ZIP，Docker入口被模拟或拒绝，不安装、不改旧包、不生成实际交付。

6个修改测试模块在两端分别前后仅收集56项，nodeid及夹具函数/参数/作用域逐项一致；包含实际Docker与CNN组合训练夹具但**本片未执行**，不把56计为通过。12源码3.8编译通过，Ruff110→98（84 I001、14暂停UP031），修改文件仍有6项告警，未整文件全修。原2253源码仅12项变化，其余2241项、4个其它队列文件、29对象合同、49样例和原HEAD/暂存区保持。

本地证据：`.artifact-work/p2-named-imports-plan-20261128.json`、`p2-named-before-{win,linux}-20261128.json`、`p2-named-after-{win,linux}-20261128.json`、`p2-named-collect-{before,after}-{win,linux}-20261128.json`、`p2-named-checks-{win,linux}-20261128.xml`、`p2-named-verification-20261128.json`与`p2-named-review-20261128.json`。新用例无失败；LSTM通用动态batch警告、cryptography 3.8弃用、WSL缺conda及Windows成功退出后pyreadline析构提示保留，不隐藏告警。没有训练/真实S3/真实Docker/监督退出重验，不累计旧数值证据为本候选全仓资格。

下一审查剩余模块加载次序与父包副作用；VAR-02～04扩大准入仍待确认，Linux TPE暂停、WIN01待审、FMU暂缓。无安装、部署、实际交付打包、任务隔离/删除或提交；原严格恢复与历史证据保留。

## 2026-11-28：P2路径工具导入与阶段清单长路径修复

需求P2/static-nonsearch及限定path-I/O缺口，服务候选`R38-P2-stage-manifest-path-20261128.1`。先确认`dsnnml/__init__.py`只定义版本、`dsnnml/_paths.py`只导入os/pathlib并定义函数，不会初始化原生库；仅整理`scripts/sync_sample_data_minio.py`与`tests/service/test_s3_identification_stage.py`的顶层路径工具导入，非其它非标准库次序/AST调整。既有`tests/contracts/test_export_adapter_import_order.py`新增独立子进程保护：导入路径工具不加载Torch/ONNX/ORT/NumPy，不改环境、工作目录或Path类型/open/stat；工具实现未改，两端2模块导入反射一致。

首次完整Windows29项中12通过、17失败，均在POD识别拟合之前的`StageManifestStore.started→_write→temp.write_text`失败；同时Linux29通过。没有用较短临时目录、提升权限或放宽超时掩盖失败。独立最小清单复现0.94秒失败；三种假设依次核对：长临时名、父目录/权限、导入回归。工作区新合成目录对照确认短根80字符写入成功；长根235字符父目录存在、短文件可写，但299字符原子临时文件普通I/O失败，同名同内容通过io_path写入/读回成功。阶段清单源码摘要与上一候选一致，独立复现不经过两个修改调用方，确认是原服务文件I/O缺口。

在真实清单接口新增`tests/service/test_stage_manifest_path_io.py`：开始记录可见且重开一致、成功/失败保留原启动身份、原子替换失败时旧字节/清单不变并保留部分临时文件，共4项；修前4项全部失败。服务只改`_write`临时文件及替换目标、`_read`读取路径的io_path转换，目录/清单中逻辑身份保持，未改schema、预算/祖先/停止证明或恢复准入，也未改变原失败保留语义。逆向恢复三处I/O表达式及注释后精确匹配上一候选原文件摘要；没有其它服务变更。

修后Windows专项4项通过，原29项按同选择及默认临时路径复验全部通过。Linux修后同29项通过；两端再各17项阶段清单回归（既有13＋新增4）通过，分别保存而非声称全仓一次46项运行。实际覆盖：2适配器独立导入保护、5既有3.8路径/导出适配、5模拟S3样例镜像、17最小POD识别阶段导入/损坏拒绝/来源变化与部分产物保留、13既有清单行为、4新清单长路径/原子性。识别测试执行小规模线性拟合，恢复导入检查阻止再次拟合；不等于神经网络训练或真实S3/HTTP恢复验收，内部合成声明不生成公共停止许可。

证据均在`.artifact-work`：原`p2-paths-checks-{win,linux}-20261128.xml`，最小/扩展红灯`p2-paths-stage-red-win-20261128.xml`、`p2-paths-stage-expanded-red-win-20261128.xml`，诊断`p2-paths-stage-diagnosis-20261128.json`，专项绿灯`p2-paths-stage-green-win-20261128.xml`，最终`p2-paths-checks-final-{win,linux}-20261128.xml`、`p2-paths-stage-regression-{win,linux}-20261128.xml`，精确差异`p2-stage-path-verification-20261128.json`及封存`p2-stage-path-review-20261128.json`。诊断仅新合成目录保留为证据，无残留调试日志插入正式服务。Windows成功退出后的pyreadline析构提示、WSL缺conda提示保留。

原2253源码仅4文件变化（1服务I/O、1命令导入、2既有测试），新增1测试后2254；其余2249及4个独立队列文件、29对象合同、49样例、旧两包与原HEAD/暂存区不变。5文件3.8编译及Ruff通过，全口径98→96（82 I001、14暂停UP031）。这不是完整深目录清单/产物/检查点链路验收：本轮仅解决已经复现的清单读写，完整链路仍另定范围。下一继续模块/父包加载核对；VAR-02～04待确认，Linux TPE暂停、WIN01待审、FMU暂缓。无实际任务删除、安装部署、重新打包或提交。

## 2026-11-28：P2剩余导入分类与库顺序核对

最终封存补记：专项检查后另有11个非本批源码变化，候选未封存；逐项摘要及旧回执记录在`.artifact-work/p2-library-seal-drift-20261128.json`。原始验证结果保留，但“仅3项变化”和93项余量仅描述验证时快照，当前工作区须先核对新增差异并补受影响检查。未回退或覆盖这些改动，未创建成功封存报告。

需求P2/static-nonsearch，限定候选`R38-P2-library-imports-20261128.1`。先逐项保存原96告警的源码摘要、行号、所在函数及建议前后块，不直接执行修复。初版按文件名分类漏标`test_removed_runtime_overrides.py`内部search分支；补查实际导入模块后v2为35当前依赖审查、53暂停搜索（39 I001＋14 UP031）、5暂缓FMU、3独立镜像入口。原`p2-import-dependency-audit-20261128.json`保留，v2另写`p2-import-dependency-audit-v2-20261128.json`，不将分类当作重排安全证明。共享恢复入口三处明确单列。

本批仅3处顶层块：`dsnnml/service/graph_shapes_api.py`保持typing_extensions.Literal实现/解释，整理其与FastAPI/Pydantic的导入顺序；`scripts/maintainer_supervisor.py`、`tests/deployment/test_maintainer_protocol.py`整理标准库及cryptography异常/序列化/Ed25519、pytest。查看已装库源码确认异常与Ed25519均使用既有Rust绑定，未假称其无原生初始化；依靠限定运行核对，不升级依赖、不改签名协议、密钥/资格配置或Schema定义。全部顶层名称/别名多重集与非顶层AST保持，导入顺序确有变化，不称完整AST或全行为等价。

Windows/Linux各在修改前后对每个模块启动独立Python3.8进程，避免同一解释器缓存掩盖导入顺序。各3进程均成功：模块自定义类/方法/函数反射和Shape完整Schema一致；batch布尔拒绝、整数保持整数、零参数count为整数0而side_effects为布尔false。维护者模块均绑定同一InvalidSignature及Ed25519类，固定合成内存密钥的签名可验证、改动消息被该异常拒绝；不写维护者密钥/Run凭据、不初始化任务存储，测试字节明确不是Run证明。

本轮Windows4项协议歧义JSON拒绝通过；Linux18项通过：同4项、6项合成Unix挑战响应（有效/重放/签名/合同/超限/截断）、4项只读Shape HTTP（无数据/设备/模型/Run副作用和严格请求）、4项API快照/类型/示例。未选实际训练对照或维护者容器验收，不重跑WIN01正常路径；未启动维护者daemon/Docker、未训练、未连接真实S3。cryptography 3.8弃用、WSL缺conda与Windows成功退出后pyreadline提示保留。

本地`p2-library-before-{win,linux}-20261128.json`、`p2-library-after-{win,linux}-20261128.json`记录逐进程观察；`p2-library-checks-{win,linux}-20261128.xml`为实际验收；`p2-library-verification-20261128.json`逆向块替换精确匹配旧摘要，并记录当前逐项归类，封存`p2-library-review-20261128.json`。原2254源码仅3处变化，其余2251及4个独立队列文件、29对象合同、49样例、依赖/旧包/原HEAD/暂存区不变。3文件编译通过，Ruff96→93（79导入、14暂停格式）；维护者脚本局部stop块仍有告警，不称所有修改文件完全静态通过。

当前93项具体分工：32当前依赖审查，53暂停搜索，5暂缓FMU，3独立镜像入口。下一先评估模块及父包初始化，再共享恢复入口和测试夹具依赖；不交换原生库必要次序、不因目标持续而扩权。前片长路径修复和失败证据保持；VAR-02～04、完整深路径链路和实际清理执行仍须各自范围，Linux TPE暂停、WIN01待审、FMU暂缓，不安装/部署/打包/删除实际数据/提交。

## 2026-11-28：P2评估模块导入依赖整理

本片需求为P2非搜索静态维护；限定候选`R38-P2-evaluation-imports-20261128.1`只覆盖两个评估模块，不是并行工作区全量冻结。

- 修改文件：`dsnnml/training/report.py`、`dsnnml/training/streaming_regression.py`。只整理标准库及评估依赖的导入顺序；未改模型卡字段、指标公式、归一化、训练/恢复或准入。
- 先核对父包：`training.__init__`会经builder/trainer加载Torch和metrics；`metrics`又加载metric_validity。因此不能仅凭evaluation_contract自身为纯映射函数就假定父包惰性、无原生依赖。保留ONNX先于Torch的验收入口顺序。
- 修改前后，两端分别在每模块独立的新进程核对函数/类/方法签名与注解、MetricResult对象同一性及训练子模块实际加载顺序，结果相同。顶层导入绑定计数和其余AST相同；不声称完整AST或全仓行为等价。
- 实际Windows/Linux各65项通过：指标12、模型卡6、评估合同4、流式统计43；各自明确不选1项千次循环的内存容量检查。只使用小数组和未训练模型、临时模型卡，没有训练、GPU、HTTP、真实S3或容量压力测试。
- 两个目标文件Ruff无告警，12项父包/指标/Schema/测试支撑文件摘要保持。旧93项是此前的全仓快照，不能简单减2后当作并行图像变化后的当前计数。
- 证据：`.artifact-work/p2-evaluation-import-plan-20261128.json`、`p2-evaluation-import-{before,after}-{win,linux}-20261128.json`、`p2-evaluation-checks-{win,linux}-20261128.xml`、`p2-evaluation-import-verification-20261128.json`及`p2-evaluation-import-review-20261128.json`。
- 未验证项：D-06图像读取缺口与样例覆盖、全仓固定候选、完整深路径恢复链及隔离执行均未因本片完成；另会话共享文件未覆盖，不转授其历史通过记录。
- 下一步：先核对RBF/POD/ROM执行器的父包加载依赖；共享任务恢复入口待图像修改范围协调后再编辑。Linux TPE暂停、WIN01待审、FMU暂缓；不安装/部署/打包/删除任务或提交。

## 2026-11-28：P2数值执行器评估导入整理

限定候选`R38-P2-numerical-imports-20261128.1`覆盖P2非搜索导入维护，仅修改`dsnnml/service/rbf_execution.py`、`reduction_execution.py`、`rom_execution.py`。标准库、节点类型、惰性导出适配器和评估映射导入按常规排列；拟合、指标、来源验证、恢复与交付函数体及注解不变。

先核对service父包为按需导出，domain父包会加载图/目录等领域对象，training父包会加载Torch。两端每执行器各独立新进程，前后函数/类签名、注解、NodeExecutionContext/Result及评估函数对象绑定相同，训练子模块加载顺序相同。不是所有模块的加载先后均不变，也不外推为全仓等价。20项领域/节点/训练/导出和测试支撑文件摘要保持。

实际验收：Windows35通过，覆盖float32拒绝/float64 ROM边界及RBF来源只读重验、多通道ONNX batch1/2/4。Linux首轮35通过/5失败，失败发生在本批独立验收脚本被spawn子进程重新执行：脚本缺少主入口保护，不是可据此判定的算法回归。只修脚本、保持相同40项和原超时后，Linux40通过；新增五项为POD/DMD/Krylov/平衡截断/RBF的预置与派生定义评估对照、下载和显式重训。没有运行失败retry、神经网络训练、GPU、真实S3或Windows正常训练HTTP。合成拟合产生临时产物，不修改实际任务或旧模型。

修改前后导入绑定计数及其余AST一致，三个目标文件Ruff清零，Python3.8编译通过；不从旧93项直接减数宣称当前全仓余量。独立脚本首次批量缩进补丁匹配到字符串内标记而被拒绝，文件未改；随后使用明确入口判断修正，只保留主进程执行检查，原失败回执未覆盖。

证据位于`.artifact-work/p2-executor-import-plan-20261128.json`、`p2-executor-import-{before,after}-{win,linux}-20261128.json`、`p2-executor-checks-win-20261128.xml`、原失败`p2-executor-checks-linux-20261128.xml`、修正后`p2-executor-checks-final-linux-20261128.xml`、`p2-executor-import-verification-20261128.json`及`p2-executor-import-review-20261128.json`。

并行D-06只读复核：另一会话已修图像订单提前哈希；本线原超限预检/提交两项HTTP诊断通过，10项观察文件前后相同、271已加载仓库模块来源核对通过。样例覆盖、完整分类矩阵和全仓固定候选不因此完成；不覆盖另一会话服务文件，不转计其训练结果。下一核对不冲突的语义只读检查/数据门禁导入，保留共享恢复入口的协调要求；Linux TPE暂停、WIN01待审、FMU暂缓。

## 2026-11-29：P2只读检查导入与线程身份差异

需求：P2非搜索静态维护及CNN时序只读验收。候选标签`R38-P2-inspection-imports-20261128.1`只标识分片，不是发行或全通过资格。

- 修改文件：`service/cnn_temporal_semantics_process.py`只交换`inspect_run`内两条相邻领域导入；`service/pod_dataset_inspection.py`和`service/wheelhouse.py`只整理模块导入。绑定计数与除指定导入顺序外的AST保持；18项支撑文件不变，两端各3模块独立进程观察前后一致，三文件Ruff零问题。无依赖升级、下载、安装或训练规则变化。
- Windows：84项中初次83通过、1项临时目录硬链接WinError5；相同解释器、同84项经受审执行后全通过，不改原子发布或断言。`p2-inspection-checks-win-20261128.xml`及`p2-inspection-checks-final-win-20261128.xml`均保留。
- Linux：`p2-inspection-checks-linux-20261128.xml`共116项，114通过、2失败。114涵盖POD数据门禁/HTTP及离线依赖合同；两个CNN时序测试已成功生成预置/自定义CNN和组合微型任务，但成功Run的语义接口返回`SEMANTICS_INVALID`。后续损坏/伪报告断言未运行到，不能记整条用例通过。没有使用真实S3/GPU或压力测试。
- 诊断复用同一批实际成功Run，无新训练。`diagnose-p2-semantics-20261128.py`在独立只读适配器中读取原数据库，保留来源及任务文件。正常受监督子进程两组稳定拒绝；原运行条件下的直接只读完整检查均通过。将诊断进程匹配子进程单线程条件后，两组在`_read_stage`处拒绝，描述符唯一差异是生产`torch_threads=8`与检查`1`。内存重建排序前文件并核对原SHA后，原函数同样失败，排除本片导入改动造成。证据`p2-semantics-replay-{red,trace,cpuenv,oldorder}-20261128.json`均保留。
- 这不是模型或优化器损坏的证据，也不是HTTP通过。现有生产者身份绑定源码、数值库及线程条件；不得直接去掉字段、补造身份或把检查器线程设为未经约束的任意值。本轮保持训练、恢复、45秒监督及单线程限制不变。
- 待确认方案：限定只读检查从已通过文件及阶段身份核验的原记录验证生产条件，并与观察进程条件分开；不重算特征、不授予恢复/删除资格。需先补回归，覆盖合法线程差异、生产记录/摘要篡改、源码/数值库差异拒绝和无副作用，再用原Run重验HTTP。其它不冲突P2可继续。

本片不是整个工作区冻结；不改另一会话共享入口、不清理任务/模型/旧两包、不安装部署打包或提交。Python3.8.20唯一验收；Linux TPE暂停、WIN01待审、FMU暂缓。

## 2026-11-29：P2维护者与离线身份命令导入

需求P2非搜索维护；候选`R38-P2-command-imports-20261129.1`，仅限定工具范围，不是新离线发行。

- 修改`maintainer_serve.main`、`maintainer_supervisor.stop`、`offline_delivery_identity.main`的局部导入顺序，不移出原函数/try，不改守卫、异常处理、会话释放、身份或停机规则。局部导入归一后完整AST保持；九项支撑文件摘要保持，两端各三个独立进程真实执行导入块，其绑定及函数签名改前改后相同。不宣称所有模块加载顺序完全相同。
- 新增`tests/deployment/test_maintainer_entry_contract.py`七项：正常及创建/启动异常均释放会话；未登记/已停状态在任何Docker及持久操作前拒绝；实例身份无法证明时不改状态/停容器；离线身份错误在读取交付内容前拒绝。服务运行和Docker边界使用明确替身，无真实停机或部署。两端修改前各7通过；修改后纳入下述联合检查。
- Windows16通过；Linux普通用户25项中24通过、1项监督启动退出。复用合成现场的5秒有界诊断得到`Operation not permitted`，UID1000所属组不含10001，套接字路径86字节，不是路径长度或本片`stop`导入问题。未修改属组规则、主机组成员或服务代码。经受审仅以维护者身份对新临时合成目录执行同25项，全部通过；包含真实本机Unix监督通信和错误验证键拒绝，不涉及Docker连接。
- 回执：`p2-command-entry-before-{win,linux}-20261129.xml`、`p2-command-checks-win-20261129.xml`、`p2-command-checks-linux-20261129.xml`（原失败）、`p2-command-checks-maintainer-linux-20261129.xml`；诊断`p2-command-permissions-linux-20261129.json`。三工具和新测试Ruff通过。
- 未验证：真实容器计划停机/恢复、目标宿主、镜像内安装身份及交付重建；不以纯替身或本机套接字测试替代这些范围。不覆盖上一片CNN时序生产8线程/检查1线程合同问题，仍待确认；下一继续剩余非搜索测试导入与候选覆盖核对。

无训练/GPU/MinIO新对象、实际任务变更、安装、部署、打包或Git提交；保留全部原失败、任务、模型和旧两包。

## 2026-11-29：P2测试导入归并与当前队列去重

需求P2非搜索维护及P0-1资料收敛；限定标识`R38-P2-test-imports-20261129.1`，不是全仓或交付资格。

修改13个测试模块顶层导入，未改测试主体、算法、训练参数或恢复规则：`test_acceptance`、`test_anomaly_resume_api`、`test_cnn_resume_api`、`test_cnn_strict_retry_api`、`test_cnn_temporal_launch_authority`、`test_combination_nd_service_exit`、`test_field_inference_metadata`、`test_graph_field_inference_metadata`、`test_lstm_no_overrides`、`test_ordinary_recovery_admission`、`test_ordinary_service_exit_api`、`test_restart_stop_fence_api`（以上在`tests/service`），以及`tests/training/test_evaluation_contract.py`。真实Docker用例、局部搜索分支和共享运行入口未整理。

- 两端各13个独立模块的导入/函数/夹具绑定及签名对照一致；顶层导入绑定计数和其余完整AST保持，15项直接观察的算法/监督/评估支撑源码摘要保持。初次诊断脚本将内存元组与JSON列表比较而失败，修正脚本表示后对照通过，未调整服务或测试断言；原失败记录保留。
- Linux136项收集、14未选、实际122通过（623.97秒，整组总时长，不是放宽单项超时）。包含最小异常检测/CNN严格恢复、冻结CNN时序启动来源、Conv1d/3d组合真实服务退出、固定/显式场原始说明与ONNX数值、普通恢复/队列拒绝及重启停止围栏。选项明确排除CUDA和暂停Linux TPE；单线程仅设置在专用测试进程及其子进程。没有真实MinIO/Docker操作，不把本片通过扩展为生产或跨版本资格。
- Windows38项无训练选择未完成：输出停在LSTM旧字段拒绝用例附近。经过多次同一进程观察无新输出，复核PID/创建时间/解释器/批次命令一致且无直接子进程后，仅终止这次自建测试；实际终态exit1、无JUnit，正式通过数不填。不能断言是导入整理、Parquet或WIN01造成；未扩大追踪、不重新启动同一选择，也未执行Windows正常训练HTTP。现场记录`p2-test-windows-incomplete-20261129.json`保留。
- 当前静态重新盘点69项：55项I001、14项UP031；其中53暂停搜索、5暂缓FMU、3独立镜像、8项当前依赖审查（共享job_manager三处、时序场执行器两处、未授权真实Docker测试一处、非搜索拒绝分支两处）。这是当前扫描，不再沿用早期93项快照。
- 资料收敛：本次整理前85行执行队列逐字保存在`当前推进计划_批次证据至20261129.md`，原1114行历史不动；当前页压缩为41行，按P0～P3列剩余项和确认门槛。归档初次多一个尾部空行已校准并比对原文一致；在`tests/contracts/test_current_execution_queue.py`新增85行及原文SHA保护。文档初次4项/增加保护后5项通过，368份目录/链接检查无错误；不替代业务验收。已有详情仍保留，不删除失败或把旧日志当当前结论。

证据：`p2-test-imports-{before,after}-{win,linux}-20261129.json`、`p2-test-imports-checks-linux-20261129.xml`、`p2-test-observer-initial-failure-20261129.json`、`p2-remaining-inventory-20261129.json`。后续先时序场执行器及非搜索测试分支；Windows本片运行仍未完成，CNN语义线程合同、共享文件协调、变体准入及完整交付仍独立待处理。不安装/部署/打包/删除或提交，保留任务、模型、证据和旧两包。

## 2026-11-29：P2时序执行器导入与恢复拒绝断言校准

限定候选`R38-P2-temporal-imports-20261129.1`，需求P2非搜索维护；仅一个算法文件的导入变化，不改训练、来源资格、最终重验或公开合同。

1. `dsnnml/service/temporal_field_execution.py`整理顶层导入和`_deliver`初始导入块，原生库顺序保持；`tests/service/test_removed_runtime_overrides.py`只交换CNN/异常检测两个分支的两条导入，搜索分支原样保留。绑定计数及指定导入归一后其余AST相同，两端各两个独立模块观察/签名一致，21项观察支撑文件在此阶段保持。诊断脚本最初错误地假定函数所有局部导入均连续，限定到初始六条后完成基线；该失败不是算法测试失败。
2. Windows64项无HTTP拒绝检查通过，35项未选（搜索7、HTTP28）；没有重跑前片停滞路径。Linux183收集、7搜索项未选，初次176执行中174通过、2失败；包括三节点真实交付/缓存、导出失败、时序API与原始说明/数值及来源检查。不执行GPU、搜索、Docker或真实S3。
3. 两个失败来自`test_temporal_checkpoint_provenance.py`的`run_id`与`fresh`情况：服务先拒绝“trained import selection requires its owned active Run”，测试仍统一期待“checkpoint observation”。新旧执行器分别复现；旧版仅在独立诊断进程内逆向重建并匹配改前SHA，没有回退磁盘代码、补造Run凭据或修改原来源。
4. 只修测试：按这两个场景精确断言更早可信Run门禁，其它八种损坏仍要求检查点观察拒绝；同时禁止`RunCheckpointStore`构造、训练器调用和Adam更新，核对目标与来源全部文件不变。来源专项完整22项随后通过，原174过2败及旧版2失败回执保留；服务门禁未修改，不称一次176全通过。该测试由原21项支撑中单独列为第三个修改文件，其余20项保持。

证据：`p2-temporal-imports-{before,after}-{win,linux}-20261129.json`、`p2-temporal-imports-checks-{win,linux}-20261129.xml`、`p2-temporal-provenance-{old,final}-linux-20261129.xml`、`p2-temporal-observer-initial-failure-20261129.json`。静态当前65项：51项I001/14项UP031，53暂停搜索、5暂缓FMU、3独立镜像及4共享/独立Docker范围；不是全仓清零或生产资格。

下一回到P0-2逐文件需求/证据覆盖及可审查提交分组。前片Windows无训练运行停滞、CNN只读线程合同、共享文件协调及VAR-02～04仍开放；不安装、部署、打包、隔离/删除或提交，保留任务、模型、原失败与旧两包。

## 未完成开发不因回迁消失

上一片时序恢复冻结矩阵：Windows100通过，Linux98通过/2项PODDecoder真实30秒超时。该证据属于此前3.12候选；本轮不据此认定3.8通过。导入失败恢复窗口、交付性能优化及真实MinIO时序准入仍待。先完成回迁验收，再恢复这些开发项；不能以降级掩盖已有失败。

## 安装入口（候选验收后使用）

```powershell
.runtime38/python/python.exe -m venv .venv38
# 使用经核验的离线 wheel 目录；不混用 cp312 和 cp38。
.venv38/Scripts/python.exe -m pip install --no-index --find-links <wheel目录> -r requirements-py38.txt
.venv38/Scripts/python.exe -m pip install --no-index --find-links <wheel目录> -r deployment/validation/requirements-s3-py38.txt
.venv38/Scripts/python.exe -m pip check
```

不从任意软件源选择“最新版”；本批Linux CPU及Windows真实隔离S3已有上述限定验收，GPU、更广场景及生产交付仍待。旧当前3.12环境已在R38-03/04收尾后移除，不能再按历史命令引用 `.venv312`。

Linux本机gRPC验收若继承了代理，可在**本次测试命令的进程环境**设置 `no_grpc_proxy=127.0.0.1,localhost,::1`；并沿用独立服务原约束 `GRPC_ENABLE_FORK_SUPPORT=0`。不修改宿主全局环境，不支持fork后复用已有gRPC状态。

参考：[Python版本状态](https://devguide.python.org/versions/)、[PyTorch安全公告](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)、[独立构建发布](https://github.com/astral-sh/python-build-standalone/releases/tag/20241002)。
