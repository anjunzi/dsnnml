# Python 3.12 静态检查与扩展验收

日期：2026-11-22。当前为未封存开发工作区，不是新的离线交付资格。旧两包、任务、模型、来源证据保留；Linux TPE继续暂停，FMU暂缓、WIN01待审。

## 第五批：非搜索接口注解、原生导入顺序与枚举

### 修改和保留边界

- 21个非搜索接口/Schema/检查模块为明确名单，覆盖 ONNX 导入、POD 投影和辨识、在线观测/漂移、基准、覆盖率、过渡和耦合；原文件、路径和摘要见`.artifact-work/static-b5-annotations-20261122/proof.json`。规范化后21个非注解AST一致。只在耦合文件移除过渡期旧注解豁免并完成对应替换；不扩大全局豁免。保留`Number`和`Dimension`两个模块级`Union`别名，避免改变运行时类型对象。`app.py`与通用`schemas.py`跨普通和搜索路径，TPE模块、命令入口及与本批无关的注解不做整体替换。
- 用 Ruff 对81个报导入排序问题的文件预演，33个直接导入原生扩展。仅在 `cnn_temporal_cleanup.py`、`cnn_temporal_semantics.py`、`field_surrogate_execution.py`、`test_field_resume_fail_closed.py`、`test_pod_dataset_inspection.py` 接受整文件 AST 完全一致的排版修正；导入与执行顺序不变，未编辑搜索/HPO文件。其余实际调换或合并 import 的建议保留，证据`.artifact-work/static-b5-import-order-20261122/apply.json`及原文件。
- `ExecutionShape`、`ComponentKind`、`TrainingMode`、`NodeExecutorKind`、`RemoteNodeState`保留`str, Enum`。`StrEnum`会改变`str()`和格式化结果，故用五处行级说明而非改基类或全局忽略。`tests/contracts/test_string_enum_compatibility.py`验证原限定名显示、字符串相等/哈希、标准JSON与Pydantic往返；修订注释前基线5项通过。
- 扩展验收首跑178通过、8项测试准备错误；共同夹具`tests/training/test_onnx_cnn_mapping.py`隐式触发 Torch 的新导出器，缺少`onnxscript`。窄复现详见`.artifact-work/static-b5-onnx-fixture-red-20261122.xml`。只在该合成模型夹具显式设置`dynamo=False`，保留原导出器/opset/动态轴，不修改生产代码或依赖，也不改失败回执。

全仓提示 **334 → 206**：102 I001、64 UP035、21 UP006、15 UP031、3 UP007、1 UP032。减少中有5条是带行为证据的枚举兼容保留，不是已转换为`StrEnum`。最终清单`.artifact-work/static-b5-final-20261122.json`；不追求全局零提示。

### 验收与未关闭项

| 范围 | 实际结果 / 证据 |
|---|---|
| Windows第一轮非搜索矩阵 | 178通过、8项ONNX夹具准备错误，`.artifact-work/static-b5-annotations-win-20261122.xml` |
| Windows夹具修正、枚举、协议和API快照 | 94通过，其中前述准入9项均通过；`.artifact-work/static-b5-final-win-20261122.xml`；与第一轮重叠，不累加 |
| Windows耦合及等价排版补验 | 139通过，含最终OpenAPI/POD检查与严格拒绝一个缺失来源；`.artifact-work/static-b5-coupling-win-20261122.xml`；与前项重叠 |
| Linux耦合及等价排版补验 | 132通过，含最终OpenAPI/POD检查和同一缺失来源拒绝；`.artifact-work/runtime-torch215-linux-20261121/static-b5-coupling-linux-20261122.xml`；与广矩阵重叠 |
| Linux广矩阵 | 248通过、2条既有TorchScript弃用告警；`.artifact-work/runtime-torch215-linux-20261121/static-b5-linux-20261122.xml`；ONNX准入9项、在线观测/漂移、接口、枚举和执行协议均通过；最终耦合写法另以上一行验证 |
| Windows原生独立进程 | 8种序列5通过、3失败；`.artifact-work/static-b5-native-win-20261122.json`。`pandas→onnx`、`pyarrow→onnx`、`pandas→pyarrow→onnx→torch`均在加载ONNX时`ImportError`；`onnx→pandas→pyarrow`和两种Torch/ONNX/ORT次序通过。保留原加载顺序，WIN01继续待审，不据此要求重装或修改DLL。 |
| 断网Linux原生独立进程 | 相同8种序列全部通过；`.artifact-work/static-b5-native-linux-20261122.json`，仅本机Debian CPU候选，不授目标环境资格 |
| 文档及旧包 | 306份资料链接/JSON零错误，两份旧ZIP的完整SHA-256一致，未重新打包 |

Windows 原生门禁整体仍不通过，和已通过的 HTTP 合同回归分别记录；不把局部通过作为封包、部署或提升 Windows 资格的依据。专用 Linux CPU 验收容器核对只剩等待进程后已停止并保留，状态`exited`。Linux TPE暂停，不安装驱动、不重启、不提交推送、不打包。下一批只选择已明确风险的非接口机械改动；真正改变导入顺序须先单独验证，不全仓批改。

## 第四批：普通生产单连接收口与分析接口注解

- 普通生产单仓库 `dsnnml/service/order_repository.py` 的九个连接作用域改为先提交/回滚，再显式关闭。SQLite 的连接上下文原本不负责关闭，不能依赖垃圾回收；参见 [Python 3.12 官方文档](https://docs.python.org/3.12/library/sqlite3.html#how-to-use-the-connection-context-manager)。保留原有 SQLite 默认事务模式、`BEGIN IMMEDIATE`、WAL、外键、等待时间、SQL、重试准入和文件路径。关闭的是本方法拥有的连接，不强制清理 WAL，不迁移数据库，不改 `_connect` 的调用合同、其它仓库或 Linux TPE 专用流程。
- `tests/service/test_order_repository.py` 以实际连接复现查询、成功登记和失败回滚三个场景：修复前均未关闭，回执 `.artifact-work/sqlite-close-red2-20261122.xml`；更早 `sqlite-close-red-20261122.xml` 含测试表名误写，保留但不计作有效回滚复现。独立写事务未提交时，普通与只读 Run 观察器仍读到原有已提交状态，提交后读到新值。
- 仅现代化 `coverage_api.py`、`sensitivity_api.py`、`transition_schemas.py` 的注解及对应无用导入，包括两处 `response_model` 类型写法。备份与非注解 AST 对照见 `.artifact-work/static-b4-before-20261122/proof.json`；两处声明和完整接口快照同时按 API 合同验证，不改计算、字段默认值或响应结构。

全仓静态提示从 **389降至334**：99 UP006、108 I001、85 UP035、18 UP045、15 UP031、3 UP007、5 UP042、1 UP032。逐条快照 `.artifact-work/static-b4-20261122.json`，本批五个编辑的 Python 文件 Ruff 通过。下一批优先选择非搜索的接口注解，再独立核对导入顺序（尤其是 ONNX/Torch 等原生库）和枚举序列化；其它仓库的连接所有权另行验证，不推广本批结果。

| 第四批实际验收 | 结果与证据 |
|---|---|
| Windows仓库、引用、预检及图Shape | 40通过、2项真实GNN训练对照排除；`.artifact-work/sqlite-b4-win-20261122.xml` |
| Windows覆盖率、敏感性、过渡分析及API快照 | 59通过；`.artifact-work/static-b4-win-20261122.xml`；合成模型执行推理，不训练 |
| Windows普通LSTM显式重试 | 5通过、5条既有导出/训练告警；`.artifact-work/sqlite-b4-lstm-retry-20261122.xml`；有效恢复与缺失、身份不符、模型/优化器损坏拒绝均通过，不静默重训 |
| 断网Linux同范围仓库与分析接口 | 99通过、同2项GNN训练排除；`.artifact-work/runtime-torch215-linux-20261121/sqlite-static-b4-linux-20261122.xml`，不包含本批Windows追加LSTM专项；容器已停止并保留 |
| 文档/交付身份 | 306份资料检查零错误；两份旧ZIP的完整SHA-256与冻结登记一致 |

附加受限控制台探针超过90秒未返回，已仅停止本批探针进程并保留其临时目录，不计为通过，也不推断所有运行状态下均不生成 WAL/SHM。连接释放以真实连接三项红/绿对照及双平台回归为证。下方第三批及更早记录是独立验收，不累加历史通过数。GPU准备状态未变，本批不安装、不重启、不重新打包，也不恢复 Linux TPE。

## 第三批：Shape注解现代化与外部环境清理

本日后续批次将全仓静态提示从**553降至389**，净减少164条；只修改`dsnnml/service/model_shapes_api.py`、`graph_shapes_api.py`两处生产模块的类型注解和相应无用typing导入。没有修改Shape计算、路由字段/默认值、训练、恢复或数据库逻辑；运行时类型别名`Dimension = Union[...]`仍保留，不做unsafe自动转换。

修改前完整OpenAPI和两文件的未提交原内容已备份到`.artifact-work/static-shape-20261122`，`proof.json`确认完整OpenAPI一致、剥离注解及对应导入后的AST一致。批量工具首次输出遇到Windows GBK解码失败，代码修改已执行；修正诊断脚本为UTF-8后独立核对实际文件，未盲目重复覆盖或撤销原改动。

首轮只读Shape/预检HTTP矩阵：125通过、15失败、2项真实训练对照排除，证据`static-shape-http-20261122.xml`保留。独立前/后源码探针均证明Shape请求没有文件变化，而后续`GET /jobs`建立SQLite WAL/SHM临时文件，GC后消失：见`.artifact-work/shape-io-before-20261122/observations.json`与`shape-io-after-20261122/observations.json`。这是原测试把独立查询行为归给Shape的问题，不是本批注解改变导致。

修正五个测试模块：`test_blackbox_graph_shapes_api.py`、`test_cnn_temporal_shapes_api.py`、`test_field_constraint_shapes_api.py`、`test_field_template_shapes_api.py`、`test_temporal_graph_shapes_api.py`。把全文件字节对比紧接Shape响应、放在额外GET查询之前；仍保留无任务/无订单断言和禁止模型构建/数据访问的探针，不过滤SQLite文件、不加入GC以掩盖变化。

| 第三批实际验收 | 结果/证据 |
|---|---|
| Windows Shape/预检/API快照 | 140通过、2项真实训练对照排除；`.artifact-work/static-shape-http-final-20261122.xml` |
| Linux相同选择 | 140通过、同2项排除；`.artifact-work/runtime-torch215-linux-20261121/static-shape-http-final-20261122.xml`；断网Debian CPU容器，不授目标Ubuntu或GPU资格 |
| 其它文档合同 | 31通过，`.artifact-work/static-b3-docs-20261122.xml`；与矩阵内23项API资料检查分别登记 |
| 资料/环境/交付 | 306份资料链接/JSON零错误；新3.12解释器及pip check通过；旧两包完整SHA与原登记相同；`git diff --check`通过，仅已有换行提示 |

本批不训练、不运行GPU或Linux TPE，不安装驱动、不重启、不重新打包或提交推送。原失败125通过/15失败并未删除或改写，不能与最终通过数相加。

第三批Linux结束后已核对仅剩等待进程并停止专用验收容器，状态`exited`，容器和证据保留；最终计划编号检查1项通过，306份资料检查零错误。受限控制台已有的pyreadline3析构告警仍保留，未据此扩大本批修复范围。

剩余389条为140 UP006、108 I001、89 UP035、22 UP045、15 UP031、9 UP007、5 UP042、1 UP032；清单`.artifact-work/static-b3-20261122.json`。下一批需独立核对数据库连接显式关闭与事务回滚/提交、并发读取边界，再继续注解/导入及枚举行为，不在本批顺手改连接生命周期。

外部Python3.8在用户确认其它两份项目停用且删除后，重新检查并清理94.46MB，见[清理记录](../deployment/docker/清理记录.md)。驱动补齐官方Hotfix风险及`-n`文档证据，仍优先核对包含修复的正式WHQL，不安装beta、不自动重启，见[准备说明](Python312显卡驱动升级准备.md)。下述553条、外部解释器待确认及旧测试数字均为前两批历史，不覆盖本节。

## 修改原因及边界

1. 第一批将46个文件中73处`timezone.utc`改为Python3.12支持的`datetime.UTC`，随后清理冗余timezone导入并仅排序同一datetime模块内的名称。这两个对象实际相同，不改变时区、预算或停止凭据的计算。原有未提交内容先逐文件备份；规范化AST对照46项一致。
2. 第二批清理10个文件中的9个无用导入、3行分号语句及2处共享pytest fixture导入写法。共享fixture保留为显式别名，不因F401/F811提示而删除。搜索相关测试仅收集16项，未恢复Linux TPE执行。
3. 扩展验收发现远程生产预检合成资料仍使用旧1.1报告和Python3.8，更新为2.0/3.12.16；没有修改历史报告或放宽入口。
4. 扩展CPU/HTTP验收实际发现迁移遗漏：六处生产`torch.onnx.export`未显式指定`dynamo=False`，新版Torch走到另一导出器并报缺少`onnxscript`。CNN独立重现失败；新增静态防回归检查先检出六处，再修复CNN、异常检测、CNN时序组合、RBF、SAC和时序场导出调用。仍使用原TorchScript导出器、原动态轴和opset，不新增依赖、不修改训练或严格恢复规则。旧迁移记录中“各导出器均已显式指定”的表述不完整，以本批全调用检查为准。

## 已实际核对

| 项目 | 结果/证据 |
|---|---|
| 全仓Ruff | 646降至553条，未清零；F401/F811/E702/UP017清零。剩余248 UP006、108 I001、93 UP035、65 UP045、18 UP007、15 UP031、5 UP042、1 UP032 |
| UTC等价对照 | `.artifact-work/static-utc-20261122/final-proof.json`，46项一致；明确排除另行验收的预检fixture版本更正。此证明采集在六处导出修复之前，不冒充后续功能修改也等价 |
| 第二批原文件 | `.artifact-work/static-hygiene-20261122/before`，不覆盖用户原有改动 |
| UTC批次模型/严格恢复 | `.artifact-work/static-utc-matrix-20261122`：220项矩阵、5项LSTM严格恢复HTTP通过；不等于全服务模式覆盖 |
| 共享fixture发现 | 两个搜索测试模块16项成功收集，仅收集，不执行搜索 |
| 补充服务首轮 | `.artifact-work/static-b12-service-20261122.xml`：174通过、12跳过、18失败、8错误，原证据保留；不列为通过 |
| 远程资料修复复验 | `.artifact-work/static-remote-fixed-20261122.xml`：27通过，包含生产门禁和拒绝路径 |
| 远程门禁最终补充 | `.artifact-work/static-remote-final-20261122.xml`：31通过；新增4项拒绝旧1.1报告和3.8/3.11/3.13环境，重新绑定合成摘要后验证语义拒绝，不靠摘要不匹配碰巧失败 |
| Windows额外导出/恢复 | `.artifact-work/static-extra-export-20261122.xml`：RBF、时序场及SAC共25通过、11条告警保留 |
| 资料/API/样例 | `.artifact-work/static-docs-final-20261122.xml`：54通过；306份资料链接/JSON零错误；16份生产请求、4份仅预检请求有效，未训练样例；pip check通过 |
| Windows导出/严格恢复/服务退出/组合 | `.artifact-work/static-export-fixed-20261122.xml`：21通过、6个GPU跳过、3条告警；包括预置/自定义CNN时序组合可信启动、队列变化拒绝、无证明拒绝及多代交付 |
| Linux导出及严格恢复 | `.artifact-work/runtime-torch215-linux-20261121/static-export-20261122.xml`：34通过、2个GPU跳过、14条告警，覆盖CNN、异常检测、RBF、时序场及SAC |
| Linux组合及服务退出补充 | 同目录`static-combination-exit-20261122.xml`：6通过、4个GPU跳过；两种CNN组合真实HTTP交付及下载模型batch=1/2推理、四项服务退出后严格恢复通过 |
| 导出器回归 | `tests/contracts/test_onnx_exporter_selection.py`先失败、修复后双平台通过；扫描当前全部13处生产调用，不把将来别名导入或新导出器自动视为已覆盖 |

首轮服务失败包含6项旧预检资料失败、CNN/异常检测导出失败、CNN时序组合夹具失败及服务退出测试失败。服务退出等待超时不直接推定全由导出器引起，必须复验；不延长超时或削弱停止证明。另有12项平台/GPU跳过，不视为通过。

Windows复验服务退出四项CPU均通过（另四项GPU跳过），原45秒启动等待未放宽；没有仅凭通过就证明首轮所有超时均同一根因。全仓仍有553条静态提示，以上限定回归不代表全量模型/模式或全部源码安全审计完成。

当前两份旧ZIP重新计算完整SHA-256，与`deployment/docker/清理记录.md`登记相同。本批没有删除环境或任务、没有安装驱动、没有重启或重新打包，未提交推送Git。限定Linux验收复用原断网CPU容器，不授目标Ubuntu/GPU生产资格。

全部Linux测试结束后核对容器仅剩`sleep 7200`，已停止并保留`dsnnml-py312-torch215-validation-20261121`，状态为`exited`；没有遗留本批测试服务。最终文档检查306份零错误，计划编号及导出器选择检查2项通过，`git diff --check`通过（已有换行转换提示保留）。

全仓最终逐条静态清单保存于`.artifact-work/static-20261122-final.json`。受限Windows控制台的个别只读测试结束后出现已有`pyreadline3 Console.__del__`句柄告警，测试退出码为0；未屏蔽告警，也不将其记为算法执行失败。正式扩展HTTP专项使用独立日志，测试失败和平台跳过按各自XML如实记录。

## 后续顺序

上述限定导出与恢复专项已闭合，下一批处理注解和导入规则，随后核对枚举行为及更多未覆盖模式。原生库导入顺序可能影响加载，不能全仓盲目排序；`str, Enum`到`StrEnum`可能改变字符串行为，必须先检查合同。保留剩余提示，不通过全局忽略或unsafe批量修复制造全绿。

驱动升级许可已经收到，但安装器版本、来源、回退和禁止自动重启仍须核对，见[驱动准备](Python312显卡驱动升级准备.md)。工作区外Python3.8发现其它项目引用，待用户确认这些项目是否停用，暂不清理。所有本机证据路径均不是交付包内承诺。
