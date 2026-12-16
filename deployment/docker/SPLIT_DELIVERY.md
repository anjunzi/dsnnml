# 两份式离线交付与服务器操作规范

> 当前入口：[三方交付与联调清单](../../design/交付与联调清单-20261214-1.md) · [交付版本](交付版本.txt) · [快速启动](QUICKSTART_OFFLINE.md) · [动态 MinIO](../../design/MinIO训练与交付闭环.md)。以下为各批次维护记录及工具说明，历史摘要、设备限制、命令参数不代替现行启动步骤。

## 当前冻结配对：只复核资料，不重新打包

从带包外勘误的交付分支根目录，用项目 Python 3.8 分别执行以下检查。不要从 ZIP 内的旧脚本判断包外修订是否齐全。

```bash
python -B -m scripts.audit_documentation --check
python -B -m scripts.audit_documentation --release-zip dist/offline-split-20261214-1/dsnnml-release.zip
python -B -m scripts.build_api_documentation --check
python -B -m pytest -q tests/contracts/test_delivery_handoff.py tests/contracts/test_split_delivery_documentation.py
```

仓库文档不应存在失效或错版入口。当前冻结 ZIP 预期 `errors` 为空，`warnings` 列出清单中的六处勘误（两个旧核对单链接、三处输入限制及一处指标限制）。仅在原服务 ZIP 的 SHA-256 与外置登记一致、清单逐项标明包内路径和过时内容时，才把相应问题作为提示。出现其他结果先停止交接并核对分支、文件和登记，不要改包、改摘要或移动标签。

文档检查不替代两份 ZIP 和两张校验表的独立核验。保留原始验收记录；新增提示是对冻结资料的补充说明，不是对目标主机、后端 MinIO 或生产资格的确认。

## 历史：2026-12-13 新建环境与首次配对

明确区分以下两种维护操作。旧包不能就地升级，候选构建不是生产授权。

1. **新增 S3 客户端时新建环境**：受控配置的 `cpu.features` 显式填写 `["grpc","optuna","s3"]`，使用 3.2 清单和三份特性锁；省略仍为原 59 包。环境构建使用 `Dockerfile.runtime` 的 `DSNNML_S3=1`，CUDA 环境继承本次 CPU 父层。S3 仅指客户端依赖，不启动存储服务、不放宽订单 CPU 限制。
2. 从干净提交运行 `scripts.offline_delivery prepare`、`verify`。构建时使用固定基础镜像、只读的 verification / wheelhouse / cuda_wheels 上下文、断网与全新标签。两镜像的 `io.dsnnml.delivery.plan-sha256`、`io.dsnnml.delivery.environment` 和 `io.dsnnml.delivery.variant` 分别绑定计划摘要、环境版本和 cpu/gpu。记录镜像 ID、实际依赖、来源清单及构建输入。
3. `scripts.split_delivery environment` 在原参数外同时传 `--preparation`、`--plan-sha256` 和 `--environment-version`。首次 `release` 用 `--new-environment-version`，仍须提供前版登记及其独立摘要、环境摘要和新 release 版本。校对相同计划、合同、依赖、镜像与 wheel；不生成虚假复用报告。
4. **后续仅升级算法**：与首次路径互斥，`release` 改用 `--baseline-release`，仍须复用门禁通过。两种情况均需以 `scripts.split_delivery_verify` 核对两份清单和两项预期版本，再执行独立 ZIP 核验、导入、构建和应用验收。包内入口为 `release/README.md`。

## 历史：早期 WSL 适配范围

**冻结源码 `e3b162d` 已在指定的本机 WSL 目标完成两条独立验证：本地数据＋GPU；外部 MinIO＋CPU。尚未签发新两包。** 默认 CPU/GPU 镜像不含 MinIO 服务或 S3 SDK。后端提供外部 MinIO，运维提供端点、受信 CA、开启版本控制的桶、限定前缀及相互独立的读写权限；批准配置文件和摘要分开传递。由受控启动环境注入 `DSNNML_S3_ACCESS_KEY`、`DSNNML_S3_SECRET_KEY` 以及独立的 `DSNNML_S3_OUTPUT_ACCESS_KEY`、`DSNNML_S3_OUTPUT_SECRET_KEY`，使用 STS 时分别注入 `DSNNML_S3_SESSION_TOKEN`、`DSNNML_S3_OUTPUT_SESSION_TOKEN`。仅挂载文件不会自动读取凭据。不得写入请求、Git、镜像或日志。算法服务仍持久保存任务、恢复与停止凭据。

- **默认 CPU**：59项（含 gRPC、Optuna）。容器内监听 `0.0.0.0`、process 执行，宿主只发布回环端口；断网由宿主保障，不能用回环发布代替出站控制。
- **对接后端 MinIO**：本次独立 CPU 客户端验收镜像使用64项依赖，服务端不是算法镜像的一部分。现行 `scripts/serve.py` 要求应用进程绑定 `127.0.0.1`、thread 和绝对 jobs 目录。宿主端口映射不是容器内回环。不能直接给默认 Compose 追加 S3 参数；交付时需单独配置访问边界及调用入口，并复验后端实例权限。
- **旧包保留，不混装**：`ENV-PY38-LINUX-AMD64-20261113.1` 与 `REL-0.1.16-20261114.1` 仅作历史配对。当前环境复用门禁为 `review_required`，不能仅替换 release，也不能据此推断必须重建。审查运行输入、导入和动态调用后决定。比较用版本不是签发版本。
- **正式交付前**：本轮目标已确定为本机 WSL，无需等待另一台 Ubuntu 的配置。两包工具仍需校验环境、release 和配置身份；不能把单独环境 tar、源码 ZIP 或客户端验收镜像当作正式交付包。更换宿主、驱动或后端存储实例时需重新核对对应条件。

### 2026-12-13 WSL GPU 与真实 MinIO 验收

WSL2 Ubuntu 20.04.4 x86_64（内核 5.15.167.4），Docker 客户端 28.1.1、Docker Desktop 引擎 29.9.3、Compose 5.7.0。RTX 3060 Laptop 6144 MiB，驱动 566.36。与下文 CPU 候选共用源码及应用 wheel；本轮 Docker 操作均在本机，未推送镜像。

| 验收路径 | 实际结果 |
|---|---|
| GPU 离线构建 | Python 3.8.20、torch 2.4.1+cu121、CUDA 12.1、cuDNN 90100，张量计算及安装载荷核对通过。环境 tar 的9个 OCI 对象通过校验，由 WSL 在同一引擎重载、ID 不变。不是空机安装。 |
| GPU 镜像断网专项 | 恢复12项、停止凭据/退出11项、gRPC 7项通过，无跳过。gRPC 是通信验证，不表示使用 GPU 运算。 |
| WSL Compose | 使用 `compose.offline.yaml` 加 `compose.offline.gpu.yaml`，选择 GPU 0，实际订单明确指定 `device: cuda:0`。预检和任务阶段均记录 cuda:0。LSTM、POD→GNN→PODDecoder 下载成功；前者未要求精度门槛，后者通过样例条件。两个 ONNX 在断网 CPU 容器完成批量1/2/4及逐条对照，LSTM 非零状态回传4步。 |
| 独立 MinIO＋客户端 | [本机临时实例](../minio-test/README.md)，仅合成数据。独立 CPU 客户端在59包应用镜像上从已核验的 D119 清单离线补5项，未修改默认镜像。真实 HTTP 单轮 LSTM：版本化输入、整单预检、训练、模型下载、3项固定版本产物回读、重启后幂等通过。只读会话写入获403。 |
| 发布中断 | WSL 下真实模型卡 PUT 后模拟丢失成功响应、撤销本次发布会话。旧权限重试拒绝；独立服务进程换会话后新 Run 仅交付，不再训练或重新导出。保留原部分产物，5项检查通过。 |

本机证据 `.artifact-work/rc38-target-1213/summary.json`，SHA-256 `14a3a0d07a0c22ab325fc17e77128081eb46eb2f62609bc0fa1291b3f6eae731`。下列为验收身份，不是生产批准：

- GPU 环境：`sha256:0d2ec3bd4ccdaff5431f2286befdb8a43b7920c07e553c18a71ca3ab1fdc7ca5`；环境 tar：`sha256:fc2582ac3f56e7064ea94876fa8643cc59d3d9361cd27897c0f2af18784131e8`。
- GPU 应用：`sha256:b614f71b3b511e12a922520f769b5621274ec81d8639801ca5f83918df689121`。
- 独立 CPU＋S3 客户端：`sha256:27ad6d711d2828fab85f821132fc33602f3918214507cbb42444213dbfe7cd81`。

两条路径不可合并解读为 GPU＋S3 已开放；未在后端正式实例测试，未验证跨宿主恢复、生产容量或生产出站策略。

### 2026-12-13 前一批默认 CPU 验收记录（非生产）

干净提交 `e3b162d9d19e8a45a3e2aacdc49b634a7078fc65`，Python 3.8.20 / torch 2.4.1+cpu / linux/amd64。下列 SHA-256 仅标识本机候选，验收后的文档和测试修订未进入镜像。原始记录位于本机 `.artifact-work/rc38-1213/`。原部署测试仍预期16份模板，漏计已入库的 ResNet-18；后续改为逐项核对17份模板和数据摘要，运行代码与样例未变。

| 对象 | SHA-256 |
|---|---|
| 3.1 版 59 包清单 | `81b238d732583bbbfe7e425b2fca26019a6d76748fc66f48e2433c7e0d0d76bf` |
| 源码 ZIP（3132份） | `907d0d29283021dbf11d1040ae600d16ed5562873aa1e55d67841d8529635687` |
| 应用 wheel | `d79fd0142c42a36ae3b297d9d4108d2c3e0d866700fafb792c519c424caf67f8` |
| 环境镜像 | `a5dcc718aa45e9e95a653ef004babb90889558ce95b95fd47c4078cba21c6150` |
| 环境镜像验收 tar | `0499da8485eb733e302a803f2b5b348090d5ad51230d0788fb579d460a6602ba` |
| 应用镜像 | `07b4e981322f45773324e8cf0824c1894a67d6f295a11003f019eca4009b0dc4` |

1. 环境独立构建，8个 OCI 引用核验后同引擎重载，镜像身份未变；不是空机导入。应用核对3277份源码与样例文件、735份安装载荷。21个合成示例模型来自原样例包，不复用原 Run，不计作本次训练。
2. 断网只读容器：CPU 恢复6项、gRPC 7项通过。单容器 Compose 在桥接网络、宿主回环端口检查133条 HTTP 路径及方法。首次直接使用原始 LSTM 请求，缺少数据合同，预检拒绝提交；同一数据只补 `metadata.contract_id=timeseries-supervised-v1` 后可提交。务必按[部署手册](交付说明.md)先执行 `scripts.prepare_sample_data`（本次生成19份生产请求、5份仅预检）。图校验不能替代整单预检。
3. LSTM 及 POD→GNN→PODDecoder 整单预检、训练、模型卡和下载通过。前者未要求精度验收，后者通过样例条件。断网 ONNX Runtime 1.19.2 批量1/2/4与逐条结果一致，LSTM 非零状态连续回传4步，对照 y/h/c；不是生产精度证明。
4. S3 单独核对已批准的64包，在临时容器内存目录附加5个客户端依赖，合成 HTTPS 的配置、准入、LSTM 及发布专项50通过，2项 Schema 未入选。未改默认镜像，未连接真实 MinIO 或目标服务器。

[当前队列与审查状态](../../design/当前推进计划-20261124.md) · [部署步骤（对应已登记包）](交付说明.md)

## 既有记录（不是本次新包）

2026-12-06 D141：当前提交范围提案更新为987路径，217增量已关联、独立基准单列；原HEAD/暂存及旧两包不改。提案不是可直接打包的文件清单、独立提交片或生产批准。下一集中确认维护合同及目标Ubuntu/GPU/生产S3、新环境镜像/归档/Git实施，继续保留D119隔离CPU候选，不直接认定旧环境只换release可用。见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D140：当前阶段审计没有授予新交付资格。D80是旧837路径提案，当前987路径有217项新增/内容变化待关联后续证据，不可整包提交。旧两ZIP存在且大小匹配登记，本批未重散列或打包；环境复用仍需审查。三项测试静态缺口已修复，算法/依赖未变；下一完成增量关联后集中列出维护合同、目标Ubuntu/GPU、生产S3与镜像/归档/Git批准，见[需求级审计](../../design/BASE-03b_安装交付一致性.md)。

2026-12-06 D139：原安装候选补三类固定组合准备失败、准备者退出后仅交付恢复；真实MinIO、恢复0epoch、来源和原预算保持。仅验收辅助导入变化，732算法Python/64依赖未改，没有生成新环境或release包。下一完整阶段需求级审计与交付决策汇总；旧环境复用仍待审，隔离CPU批准不等于生产部署，见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D137～D138：原安装候选补三类固定组合的连续两次发布者退出与第三代仅交付成功；恢复0epoch，旧对象/来源/预算保持。64依赖和732算法Python未变，未生成新包。下一组合准备失败恢复的安装补验；旧两包仍保留且复用待审，隔离CPU通过不是生产或目标Ubuntu/GPU批准，见[当前范围](../../design/BASE-03b_安装交付一致性.md)。

2026-12-06 D136：当前安装候选补排队后祖先/产物变化的HTTP拒绝及失败收尾；无执行/停止凭据补造，不重训，SDK模拟资格与真实MinIO分开。732算法Python/64依赖保持，不产生环境或release包。下一固定场真实三代退出/恢复，当前范围见[覆盖表](../../design/BASE-03b_安装交付一致性.md)。

2026-12-06 D135：原批准安装候选补预算增/减、预算不足无准备意图的HTTP拒绝与原预算仅交付正向对照，依赖/算法不变。SDK模拟结果与前批真实MinIO分开，不外推部署；旧环境仍需审查，旧包保持。下一排队后祖先/产物变化验收，见[当前覆盖表](../../design/BASE-03b_安装交付一致性.md)。

2026-12-06 D134：当前安装候选与旧开发/冻结证据已分层，见[覆盖表和剩余计划](../../design/BASE-03b_安装交付一致性.md)。本次只读比较当前19个运行输入与旧展开release，16输入差异＋导入根/保守调用标记共18类，仍需审查；包含留存3.12资料的保守命中，不等于实际故障数。未重散列旧大ZIP、未重跑完整归档门禁。D119批准仅隔离CPU，不能转为生产或打包授权；下一补仅交付恢复预算/祖先及无意图拒绝，旧两包保留。以下日期段落为当批记录，“下一步”不覆盖当前队列。

2026-12-06 D132～D133：独立Linux CPU安装候选补保存GNN/派生POD代表链及gRPC取消、停止、提交前后进程退出。仅交付恢复不训练，gRPC不重复推进；旧环境和两包不变。验收命令须避免继承本机HTTP代理干扰回环连接：本批仅对验收进程移除http_proxy/https_proxy及大写、all_proxy/ALL_PROXY、grpc_proxy/GRPC_PROXY，未改宿主代理；原失败保留。新观察器写锁错误也已修正，算法/超时未改。下一做候选覆盖与复用/交付计划核对，不以代表链证明全变体、目标Ubuntu/GPU或生产部署资格，见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D130～D131：隔离Linux安装包补四条CNN时序/保存LSTM真实输出失败恢复及batch1/2/4原生/ONNX数值代表链，恢复零训练，旧版本/模型保留。当前732份算法Python及64依赖身份不变；仅测试辅助与文档更新。Windows本轮只读接口未完成，不能由Linux结果替代。保存GNN/派生POD、gRPC剩余故障窗口和目标环境资格继续独立排队；不据此更新旧两包或部署。见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D128～D129：隔离安装包补齐全14个真实算法gRPC方法代表链、三次CLI重启和四类启动拒绝。历史合成模型只读复用，无训练/安装/打包。原D129测试准备错误导致的超时与D129r2修正结果分别保留，不改超时或服务。当前732份算法Python、64依赖＋项目身份一致；方法覆盖不代表全部故障窗口或生产资格。下一CNN时序/保存组件代表链，旧两包保持不变，见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D126～D127：D120隔离候选已补LSTM训练服务退出恢复，以及固定场/显式GAT固定PINN/同网格POD-LSTM三条真实输出仅交付恢复；新安装实际资格和旧开发环境辅助回归分别留证。依赖、算法及旧两包未变。完整算法gRPC、CNN时序/保存组件、目标Ubuntu/GPU仍待，不因代表链成功生成镜像、打包或部署。详见[当前队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D124～D125：D120已安装候选新增检查点/停止证明四项拒绝、LSTM三代剩余轮恢复和准备失败后的仅交付恢复；运行包仍64依赖＋项目，无新增依赖。旧763对象版本及本地来源保留，恢复不静默重训。训练服务主进程退出、组合和完整算法gRPC仍独立待验，不等于生产放行；不更新旧两包、不生成镜像或部署。当前进度见[执行队列](../../design/当前推进计划-20261124.md)。

2026-12-06 D122～D123：D120新环境已补LSTM真实S3严格epoch恢复和发布回复丢失/会话撤销后的仅交付恢复；恢复分别只训练剩余轮数和0轮，原来源/部分产物/旧759对象版本不变。该结果仍非全模型、完整故障矩阵或生产放行。辅助验收不依赖pytest，64项运行依赖未改；不以此更新旧两包，未构建镜像、打包或部署。后续严格拒绝、多代、准备失败及组合等按[当前队列](../../design/当前推进计划-20261124.md)补验。

2026-12-06 D121补充：D120新环境已进一步通过真实MinIO输入的限定CPU HTTP链（固定版本、权限拒绝、准备缓存、训练/ONNX交付、重开幂等）。严格恢复及输出失败窗口尚未在此环境补验，不能把输入成功当整套S3资格；旧两包、原运行环境不变，仍未制作镜像或新交付包。

2026-12-05 D120当前状态：D119清单已由用户批准**仅用于隔离CPU验收**。新的Linux Python3.8环境已按现有离线入口安装，64依赖＋项目共65分发版本匹配，pip check/5组原生库导入/最小LSTM CPU HTTP交付通过；S3仅SDK桩、gRPC仅回环探针，不代表远端存储及完整算法接口资格。未改旧环境、未生成镜像或交付包，生产/目标环境仍未批准。下方D119“待审”描述保留当时状态，新批准不扩展到部署。

2026-12-05 D119：已获准仅复用本机现有文件，生成独立待审候选`.artifact-work/s3-offline-candidate-d119-20261205`（64包，wheel共378681392字节），完整验证及标准库引导一致性通过。清单摘要为`sha256:ff0187a2aaf4ff50a96b1eb8297cbbb6ffd059fecfcbebaa0a8558727c06be8f`，**这是待审摘要，不是独立批准**。原59包1.1清单不改名、不回写；新3.2按现锁重新生成。只核对历史来源记录，未重新联网认证；未下载安装、构建、打包或部署。下一步须明确独立批准及隔离安装验收范围，不把下文说明当执行许可。

## 当前复用差异与S3合同状态（D118，2026-12-04）

当前源码已具备限定S3算法链，不等于旧离线包具备相同依赖。D117实际只读核验旧环境完整ZIP及展开release绑定后，门禁返回`review_required`：15项运行输入、导入根、保守调用标记共17类。新增调用标记实际是ONNX推理的`session.run`，不是新建进程；仅作人工解释，不移除门禁。彼时18个运行输入与C01一致；D118新增S3固定锁，形成新的运行输入，不能继承D117的输入摘要或旧环境资格。旧环境/旧release不修改，未重新散列大包或生成新包。

默认基础47包、grpc＋optuna运行集合59包保持不变。S3新增boto3 1.37.38、botocore 1.37.38、s3transfer 0.11.5、urllib3 1.26.20、jmespath 1.0.1；python-dateutil 2.9.0.post0与six 1.17.0已在基础，不重复加入附加锁。59＋5＝64已由合同与合成文件验收，不是已构建/安装/放行的真实环境。

用户已确认的D118无安装阶段完成：显式S3的3.2合同、准备/校验/引导/复用入口与拒绝检查已验，Windows154、Linux230项通过。未下载、不安装、不生成镜像或两包、不启用FMU。后续真实候选来源、受维护存储及目标Ubuntu/GPU另行批准；命令与精确边界见下文。

本阶段不改变Python3.8受控兼容边界，不构成联网生产安全基线。具体当前工作与待确认范围见[执行队列](../../design/当前推进计划-20261124.md)，本页后续带日期的构建/通过记录仅证明当时交付。

> **2026-11-25 运行时变更：**开发入口已回迁至 Python 3.8.20 / PyTorch 2.4.1，限定离线/受控环境与可信输入，不是联网生产安全基线。Windows/Linux本轮CPU兼容范围已验，旧Windows主环境已清理；GPU和更广恢复范围未复验。Windows使用 `.venv38`；S3依赖使用 `deployment/validation/requirements-s3-py38.txt`。本轮实测、待验与清理见[回迁记录](../../design/Python38受控回迁与清理记录.md)。本文此前3.12和旧候选通过数均按历史保留，不自动继承到新运行时；旧两包不回写、不重打包。

2026-11-25运行时回迁：当前源码和维护者入口为Python3.8受控兼容基线；旧两包仍按原身份封存。即使Python大版本相同，也不能跳过依赖、ABI及新合同的环境复用判定。以下2026-11-13/14记录及命令示例属于封存包；执行随包脚本，不混用工作区新版脚本。新两包暂不生成，详见[回迁验收与边界](../../design/Python38受控回迁与清理记录.md)。

对象存储规划（2026-11-21）：MinIO/S3是外部独立服务，不装入算法容器；现有两包不含本轮候选SDK，不因探针通过而新增生产能力。若采用新SDK或Python，须重新通过环境身份/依赖和完整运行验收，不能仅替换release。当前不重打包、不回写旧包，见[分阶段方案](../../design/对象存储接入方案与开发计划.md)。

2026-11-13确认。交付拆成环境镜像包和算法代码资料包，运行时仍为一个完整算法服务容器。

2026-11-14同环境仅更新release已完成本机限定验收：环境包3.29GB保持不变，新算法资料包12.84MB，源码冻结`e2c3e33`。原环境重新导入后，CPU/GPU应用断网构建、各2条HTTP链路及各7项gRPC通过，见[本次记录](release-only-acceptance-20261114.json)。不重复累计[旧54项专项](split-delivery-acceptance-20261113.json)。Ubuntu脚本完整执行、目标配置／出站控制及生产批准尚未完成；后续记录外置维护，不回写封存包。
本页是已确认的实施合同；拆分打包器、绑定校验器、`Dockerfile.application`及`compose.offline.yaml`已加入。以下生成两包授权仅属于2026-11-13/14历史阶段，当时真实构建和验收独立登记；目标环境与生产批准不因此开放。接收方优先使用[快速操作](QUICKSTART_OFFLINE.md)。

## 1. 两份包分别包含什么

| 交付物 | 内容与身份 | 更新规则 |
|---|---|---|
| 环境镜像包 `environment/` | `images.tar`、`environment-manifest.json`、`SHA256SUMS`；操作系统用户空间、Python3.8、锁定依赖、CPU或CUDA类型、平台架构、镜像ID、依赖清单与摘要、验收范围 | 依赖或系统运行库改变才产生新环境版本；不含项目算法、任务、权重或私钥 |
| 算法代码资料包 `release/` | `release-manifest.json`、`SHA256SUMS`、算法wheel、配套源码、脚本、配置／合同、两种Compose配置、离线应用Dockerfile、README、`sample_data/`和经审样例模型附件 | 每次算法／资料发布独立版本；绑定允许的环境清单摘要、镜像ID、平台和依赖身份 |

第二份包不重复携带Python或完整wheelhouse。样例模型可作为该包内独立附件，清单分别标记数据、模型、资料的大小和摘要；需要减小时可明确选择不含模型附件的配置，不能悄悄缺失承诺的样例。
算法wheel、源码与实际加载模块必须一致；不能只比较`0.1.16`等版本字符串。资料变化也应产生新的发布清单，原批准摘要不复用。

环境与应用采用Docker镜像层复用，不是两个互借Python环境的容器。常规`docker save`包含父层，分别导出环境镜像和完整服务镜像不会得到小型应用增量包。因此第二份交付选择代码资料，而非再次导出完整镜像。
依据：[Docker镜像分层](https://docs.docker.com/get-started/docker-concepts/building-images/understanding-image-layers/)、[镜像导出](https://docs.docker.com/reference/cli/docker/image/save/)。

## 2. 首次部署前确认

目标机需要Docker Engine、Compose插件、已验的本地离线构建能力和充足空间；不依赖宿主Python、pip或互联网。
GPU版还需要宿主兼容驱动及NVIDIA容器支持。Ubuntu版本、CPU架构、GPU／驱动、内存与存储由目标方提供，不能从本机结果直接推断。
镜像内Debian用户空间与宿主Ubuntu不是同一发行版；以实际平台和驱动兼容验收为准。

运维准备独立目录：

| 宿主目录示例 | 容器用途 | 权限 |
|---|---|---|
| `/srv/dsnnml/releases/release-001` | 已核验代码资料；构建输入，不在运行时覆盖算法源码 | 运维维护，不让服务写入 |
| `/srv/dsnnml/data` | `/data`，数据版本和准备后的样例请求 | API容器只读；独立准备过程可写新子目录 |
| `/srv/dsnnml/jobs` | `/var/lib/dsnnml/jobs`，Run及算法内部状态 | UID/GID `10001:10001`可写，仅算法服务使用 |

以上目录必须经运维核实，不对未知既有目录递归改权限或清空。数据方与业务后端不直接读写任务目录。任务卷只能由一个获准实例排他使用。

## 3. 核验和导入环境包

通过独立可信渠道获得两个清单的批准SHA-256。包内自带的SHA256SUMS不是信任根。
清单必须绑定完整文件集合和相对路径，拒绝额外文件、路径逃逸、符号链接、缺件和摘要不符；如果以ZIP/TAR运输，先核验运输包摘要并安全解包。
自动入口为包内`start-offline.sh`及`tools/split_delivery_verify.py`。先用独立批准的运输ZIP和SHA256SUMS摘要完成信任引导，再借环境Python校验精确文件集合、OCI内容和两包绑定；不依赖宿主Python。以下仅说明低层步骤，完整操作使用快速指南。

```bash
# 在接收目录；逐项与独立批准的值比对，不是与旁边同来源文本自证
sha256sum environment/environment-manifest.json release/release-manifest.json
# 完整清单校验通过后，再使用清单绑定的SHA256SUMS复核文件
(cd environment && sha256sum -c SHA256SUMS)
(cd release && sha256sum -c SHA256SUMS)

docker load --input environment/images.tar
docker image inspect --format '{{.Id}}' "$ENVIRONMENT_TAG"
```

`ENVIRONMENT_TAG`及预期ID来自已批准清单，导入后必须逐字比对。离线导入可能没有仓库RepoDigest，不要求伪造`repo@sha256`；本地镜像ID和仓库manifest摘要是不同身份。导入前检查同名标签，冲突拒绝而非覆盖。
这里的本地身份用于限定验收，不替代正式生产批准。无内网仓库时，正式投产仍需运维独立批准离线身份登记方案；不能用本机通过自动放行。

## 4. 离线组合算法镜像

发布包须提供只安装本项目wheel、不解析新依赖的应用Dockerfile，并将配套源码／脚本／合同放入`/opt/dsnnml`。
安装使用`--no-index --no-deps`，不得联网或构建时临时补包；完成后检查`pip check`、原生库导入、加载源码与wheel一致性。
Dockerfile不得引入需在线拉取的构建前端或其他外部构建输入。环境身份、依赖、wheel和配置绑定在构建前校验，不能只靠FROM标签。

以下变量均取自已审发布配置，必须先赋值；应用标签是新标签，不覆盖现有服务：

```bash
: "${ENVIRONMENT_IMAGE_ID:?填入已核验的本地环境镜像sha256 ID}"
: "${ENVIRONMENT_TAG:?填入清单中的本地环境标签}"
: "${APPLICATION_TAG:?填入本次独立服务镜像标签}"
test "$(docker image inspect --format '{{.Id}}' "$ENVIRONMENT_TAG")" = "$ENVIRONMENT_IMAGE_ID" || exit 1
SOURCE_MANIFEST_SHA256=$(cat release/source-manifest.sha256)
TORCH_VERSION=2.4.1+cpu # GPU环境改为2.4.1+cu121，必须与已批准环境一致
docker build --pull=false --network=none \
  --build-arg RUNTIME_IMAGE="$ENVIRONMENT_TAG" \
  --build-arg SOURCE_MANIFEST_SHA256="$SOURCE_MANIFEST_SHA256" \
  --build-arg TORCH_VERSION="$TORCH_VERSION" \
  --file release/Dockerfile.application --tag "$APPLICATION_TAG" release
docker image inspect --format '{{.Id}}' "$APPLICATION_TAG"
```

保存构建回执：环境ID／批准摘要、发布清单摘要、Git提交、wheel与源码摘要、实际应用镜像ID及检查结果。
FROM使用已核验的本地标签，不把镜像配置ID拼成仓库摘要；构建期间标签禁止改指向。必须使用已验的本地镜像存储构建器，并核对产物实际继承的环境层；单次标签检查不能替代身份校验。语法见[Dockerfile FROM](https://docs.docker.com/reference/dockerfile/#from)。
不承诺不同机器重建的应用镜像ID相同；每次产生新回执。不需再导出完整服务镜像，除非另行要求。

## 5. Compose启动算法API

正式发布包的`compose.offline.yaml`应只有普通API服务；CPU/GPU差异由明确配置控制。
要求：`pull_policy: never`、UID/GID10001、只读根文件系统、独立tmpfs、丢弃多余能力、禁提权、固定资源边界、只读`/data`、可写任务目录、`GRPC_ENABLE_FORK_SUPPORT=0`。
初验仅绑定宿主`127.0.0.1:8080`，不开放公网。2026-11-13本机最小复现确认`internal=true`不发布宿主端口（内部健康正常但发布列表为空）；用户已批准改为普通桥接网络。禁止外连由离线宿主／运维出站策略保障，Compose本身不保证禁止外连，不自动修改宿主防火墙。构建及独立运行专项仍使用`--network=none`；不能据其结果声称Compose已有出站围栏。目标Ubuntu须另验网络策略。[Docker内部网络说明](https://docs.docker.com/reference/cli/docker/network/create/#network-internal-mode-internal)。
专用配置不需要远程worker变量或自动启用搜索；API健康检查不代表gRPC推理服务已启动。

新发布包验收完成后使用：

```bash
# deploy.env放在封存release目录之外；DSNNML_IMAGE使用本次核验过的应用镜像ID
docker compose --env-file deploy.env -f release/compose.offline.yaml config
# 核对镜像、目录、端口、权限与资源；以下才实际启动普通API
docker compose --env-file deploy.env -f release/compose.offline.yaml up -d --no-build --pull never api
docker compose --env-file deploy.env -f release/compose.offline.yaml ps
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/openapi.json
curl --fail http://127.0.0.1:8080/capabilities/components
```

GPU配置必须另外绑定已审GPU环境和设备，不靠`device=cuda`请求代替容器授权。正式平台连接由运维配置受控网络及鉴权入口；不得直接暴露开发API到公网。
上述普通Compose入口不包含维护者停机监督。需要该模式时必须使用单独受管配置，遵守PID1、`restart=no`、无init代理及固定容器ID约束；见[维护者规范](MAINTAINER_SUPERVISOR.md)。

## 6. 在容器路径中准备sample_data

不要直接提交从Windows或构建机复制的绝对URI。使用已安装算法的服务镜像，在与API一致的`/data`挂载位置生成新请求；准备容器可写，API仅只读。
下面是现有准备器的用法，后续镜像必须包含其脚本与原始样例；目录须事先按10001权限准备：

```bash
: "${DSNNML_IMAGE:?填入已核验的应用镜像ID}"
# 先做仓库样例只读检查
docker run --rm --pull=never --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,size=256m,mode=1777 --workdir /opt/dsnnml \
  "$DSNNML_IMAGE" python -B -m scripts.prepare_sample_data --check

# /data/samples-001必须不存在；不训练、不启动API、不覆盖旧样例
docker run --rm --pull=never --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,size=256m,mode=1777 --workdir /opt/dsnnml \
  --mount type=bind,src=/srv/dsnnml/data,dst=/data \
  "$DSNNML_IMAGE" python -B -m scripts.prepare_sample_data --output-dir /data/samples-001

# 宿主从宿主路径读取JSON，JSON内部URI则使用API可见的/data路径
curl --fail -H 'Content-Type: application/json' \
  --data-binary @/srv/dsnnml/data/samples-001/minimal_lstm_blackbox/production_order.local.json \
  http://127.0.0.1:8080/production-orders/validate
```

统一生产预检检查顶层`valid`、`submission_ready`及告警后，才由用户明确选择提交`POST /production-orders`；图校验的`production_ready`不能替代统一预检的`submission_ready`。
旧封存包准备器覆盖18份生产请求、5份仅预检请求；当前源码新增合成图像后为19份生产请求、5份预检请求，旧包不回写。三条CNN来源工作流及六类操作顺序按各自随包目录核对；仅预检请求不能当生产订单。
样例模型用于格式与推理联调；历史模型卡Run ID不授予目标服务的候选／恢复资格。继承与恢复必须先在目标服务真实产生来源。详见[sample_data说明](../../sample_data/README.md)。

## 7. 升级和回滚

依赖不变时只传新算法包；依赖改变时同时传匹配的新环境包。任何错配都停止，不自动升级Python或依赖。

环境和release使用独立交付版本，当前对应关系见[版本登记](DELIVERY_VERSIONS.json)。这是原冻结包的外置标记，不改写包内清单或运输ZIP；`0.1.16`只是软件版本，不足以唯一识别一次交付。每次release更新均需新的源码/wheel/清单/ZIP摘要及独立验收，不能沿用旧release的通过记录。

| 本次变动 | 应交付什么 |
|---|---|
| 仅算法、API、样例、资料变化，且无新增运行依赖/原生库要求 | 复用已核验环境，只生成新release；仍需断网构建、导入/运行及受影响链路验收 |
| Python、系统库/基础镜像、平台、CPU/CUDA、依赖增删/升级或可选特性配置变化 | 新环境版本和与其绑定的新release；先完成对应验收 |
| 不能确定新代码是否依赖环境中缺失的库 | 保留旧包，先输出兼容性差异，不现场联网补包或放宽校验 |
| 仅外置说明/清理记录补充，尚未发布新release | 原两包保持不变，明确资料修订与冻结包的区别 |

2026-11-14已接入保守的环境复用门禁，范围为**声明的运行输入＋静态变化检查**；“只更release”的本机真实断网构建与独立运行演练已通过，不等于生产任务升级或目标Ubuntu批准。接收方已有相同环境ZIP不必再次传输，但应保留原件及独立批准摘要，并按完整入口核验；不能把纯环境镜像直接当算法服务运行。

### 7.1 维护者：先判定环境能否复用

2026-11-26当前检查结论：原59包离线候选不包含S3所需新增5包，旧清单schema与锁摘要也不匹配当前入口；已由原Linux校验命令实际拒绝。现存包能满足CPU64/CUDA77的静态声明依赖，不等于旧环境已获复用许可。当前源码若启用S3，不能仅替换release；应先形成独立受审依赖候选并完成环境身份及运行验收，保留旧两包不回写。见[本轮检查记录](../../design/Python38受控回迁与清理记录.md)。本轮尚未生成新环境或release包，下方命令中的历史基线不构成当前批准。

2026-11-28补充：环境复用门禁已补独立`deployment/validation/requirements*-py38*.txt`，包含当前S3依赖；新增、删除、版本或文件内容变化均要求复审，历史包没有该文件时不补写。新增选择不包含留存的validation目录3.12候选；原根requirements和Docker锁的保守选择仍保留，不能据此解释为已启用3.12或FMU。

本轮Windows/Linux各41项合成门禁检查通过，选定CPU/S3/开发依赖的已安装元数据分别76/74包匹配，`pip check`通过；不是原生库、GPU、镜像内或生产验收。只读核验旧环境ZIP完整传输摘要、旧release ZIP及展开目录绑定后，当前源码实际返回`review_required`（15项输入文件差异＋import_roots），没有生成`REL-0.1.16-20261128.1`，该字符串仅作判定输入。旧两包仍保留、不损坏、不回写；不得绕过门禁只换release。精确证据与未验范围见[当前审查](../../design/阶段收敛与Git审查清单-20261128.md#p0-2补充c-01依赖基线与环境复用2026-11-28)。

以下命令在仓库根目录、现有开发Python3.8环境中运行；不会启动Docker、安装、训练、解压环境或打包。`CATALOG_SHA`必须来自已审登记的独立摘要，不能以“对未知登记现场算一个摘要”代替审核。维护者应提供最新批准基线，不使用过期登记规避版本递增。

```bash
CATALOG_SHA=填写已审DELIVERY_VERSIONS.json的SHA256
python -B -m scripts.environment_reuse \
  --source . \
  --baseline-release .artifact-work/release-only-20261114/release \
  --environment dist/offline-split-20261113/dsnnml-environment.zip \
  --catalog deployment/docker/DELIVERY_VERSIONS.json \
  --catalog-sha256 "$CATALOG_SHA" \
  --release-version REL-0.1.16-20261114.2
```

示例版本只是拟发布值，**不代表该release已生成**。退出码0且`reusable=true`表示本次已检查范围可复用；2表示变化需审核；1表示缺件、身份/版本错误等输入无效。报告包含`differences`、环境/基线release摘要、版本、源码观察摘要和环境合同摘要；`production_approved=false`、`offline_application_acceptance_required=true`始终保留。

检查项：Python/平台与CPU/GPU镜像身份；现有全部运行锁文件（包括仍暂缓的FMU声明）、requirements、环境和应用Dockerfile、pyproject（仅软件版本字段单独处理）、新增构建声明；算法源码的导入根集合、动态加载/原生库/外部进程调用及原生二进制载荷。`pyproject`与`dsnnml.__version__`须一致。新增或删除这些输入均不静默放行；纯版本递增、未引入上述变化的算法/资料修改可复用。

静态检查不能证明任意间接加载、运行时配置或宿主原生需求都兼容；变化被拒绝也不一定意味着必须重建环境，先查差异、审核需求，不能改旧基线消除告警。镜像包ZIP路径只核验完整运输摘要和固定清单，不冒充本轮重新检查镜像内部；正式release构建使用完整环境目录并重验镜像归档。已有环境目录可直接复用，没有则从原ZIP恢复一次，不复制为每个release专属环境。

### 7.2 维护者：通过门禁后才构建新release

沿用`offline_delivery prepare/verify`获取已提交、干净源码的准备目录及计划摘要。`release`入口现在要求以下新增参数，旧的无基线构建调用会停止；此入口首批限定**复用已有环境**，更换环境/未知兼容性需先审定新基线，不绕过门禁。

```bash
python -B -m scripts.split_delivery release \
  --preparation /绝对路径/已核验准备目录 --plan-sha256 已批准计划摘要 \
  --environment /绝对路径/已核验environment --environment-sha256 已批准环境清单摘要 \
  --baseline-release /绝对路径/原release \
  --catalog deployment/docker/DELIVERY_VERSIONS.json --catalog-sha256 "$CATALOG_SHA" \
  --release-version REL-0.1.16-20261114.2 --output /绝对路径/全新release目录
```

构建前重新计算决定，不接收手改“通过报告”；比较准备计划中的基础镜像、CPU/CUDA依赖归档和CUDA锁摘要，拒绝后不会调用Docker或创建输出。离线构建wheel后检查软件版本、Requires-Python、Requires-Dist和extras是否与基线相符，重验已复制源码观察摘要；失败保留部分输出，不封存为有效release。`environment-reuse.json`和`delivery_identity`随新清单绑定，不回写旧包。

环境版本保持原值；release使用`REL-<软件版本>-YYYYMMDD.<修订号>`，日期/修订号必须晚于提供的基线，软件版本不倒退。版本唯一性以维护者提供的最新已审登记为边界，不代替全局发布注册服务。便携校验器会核对新清单内版本和复用报告；还可显式给出`--environment-version`与`--release-version`同时校验独立期望值（需要`--release`和其摘要）。旧冻结包没有内嵌版本字段，仍按原摘要校验和外置登记识别，不补造新字段。

完成新候选断网构建、HTTP/gRPC及受影响样例验收后，才运行既有`archive`生成新release ZIP并更新登记、摘要和交付说明；环境未变不再运行`environment`导出。当前进展见[本批验收](environment-reuse-acceptance-20261114.json)。

### 7.3 切换与回退边界

升级前关闭新任务准入，确认旧任务终态及进程停止，保存一致的任务／配置备份和旧发布身份；不得把活动SQLite文件随意复制当完整备份。
普通Compose重建只能作为部署动作，不提供运行中任务跨容器续训资格。维护者首版固定镜像和容器，升级不能借其停止回执绕过新容器限制。
回滚也要确认代码／内部状态兼容性和任务卷排他；不自动回滚数据库、不删除新旧Run、权重或失败证据。优先用独立目录验证新版本，不能让两个实例争用同一任务卷。

<a id="s3离线交付的后续方案未实施"></a>

## S3离线配置合同（D118，2026-12-04；未制作交付包）

用户已确认实施显式S3配置。基础47包仍使用3.0；原grpc/fmu/optuna配置仍使用3.1；只有显式选择`--feature s3`才使用独立[3.2合同](../../contracts/python-wheelhouse-s3-manifest.schema.json)。默认runtime仍明确选grpc＋optuna共59包，不含S3或FMU；不修改已交付环境或自动启用S3。当前拒绝S3与FMU混用，原FMU合同存在不等于放行。向59包清单额外塞入S3轮子、只改版本号或从清单自动推断配置均不能通过校验。

新增[固定S3锁](requirements-s3-py38.lock)复用当前开发清单的版本，只含以下5项。显式配置的合并数量为：S3单独52、grpc＋S3为54、optuna＋S3为62、grpc＋optuna＋S3为64。这是合同及合成验收的集合大小，不是实际下载或已生成的64包交付：

| 显式附加项 | 固定版本 |
|---|---|
| boto3 | 1.37.38 |
| botocore | 1.37.38 |
| s3transfer | 0.11.5 |
| urllib3 | 1.26.20 |
| jmespath | 1.0.1 |

python-dateutil 2.9.0.post0、six 1.17.0已在基础锁中，版本相同；合并器继续拒绝重复项，不能直接复制7项开发清单当附加锁。新锁进入环境复用审查，不能仅更新release来宣称旧环境支持S3。存储服务保持独立，镜像不携带端点密钥/任务库；Python3.8仍只作为受控兼容基线，不代表联网生产安全资格。

### 维护者命令示例与前提

以下是后续获准准备真实依赖后的操作说明，**本批不执行下载、安装、构建、导出或部署**。使用受审Linux CPython3.8环境、可信固定源码和空候选目录；HTTPS软件源由维护者批准，不在URL中放凭据。准备端与校验端必须传相同的显式功能集合：

```bash
python -B -m dsnnml.service.wheelhouse_cli \
  --output-dir "$S3_WHEELHOUSE" \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --index-url "$APPROVED_PACKAGE_INDEX" \
  --pytorch-cpu-index-url "$APPROVED_CPU_INDEX" \
  --feature grpc --feature optuna --feature s3

python -B scripts/verify_wheelhouse_bootstrap.py \
  --wheelhouse-dir "$S3_WHEELHOUSE" \
  --manifest "$S3_WHEELHOUSE/wheelhouse-manifest.json" \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --expected-manifest-sha256 "$APPROVED_MANIFEST_SHA256" \
  --feature grpc --feature optuna --feature s3

python -B -m dsnnml.service.wheelhouse_verify_cli \
  --wheelhouse-dir "$S3_WHEELHOUSE" \
  --lock-file deployment/docker/requirements-service-py38.lock \
  --feature grpc --feature optuna --feature s3
```

`APPROVED_MANIFEST_SHA256`必须来自独立评审，格式为`sha256:`加64位小写十六进制；收到包后自行算出的摘要不等于批准。首条命令会联网下载，后两条只读校验、不安装；完整校验仍需现有`packaging`环境。引导校验不导入第三方库，先验证固定版本、锁与文件摘要、闭合文件集合；完整校验再检查wheel内部内容、目标标签和依赖闭包。

以后若获准安装，可沿用`verify-offline-wheelhouse.sh WHEELHOUSE_DIR SOURCE_DIR APPROVED_MANIFEST_SHA256 --feature grpc --feature optuna --feature s3`；该脚本**会安装**，不能当只读命令使用。`Dockerfile.offline`对应构建参数为`WHEELHOUSE_FEATURES="grpc optuna s3"`；默认`Dockerfile.runtime`未改，也未据此生成新镜像。两条流程先做标准库门禁，再安装已验证的引导工具并做完整校验，最后才安装运行依赖；元数据依赖冲突在运行依赖安装前拒绝，不能宣称所有语义错误都在任何引导安装之前拒绝。

本批以微型合成wheel执行真实校验器、shell及Docker RUN命令体，pip/原生检查/账户创建只记录，不实际执行；不能替代真实wheel来源审批、干净环境安装或S3镜像运行资格。详见[D118批次记录](../../design/阶段收敛与Git审查清单-20261128.md#p3d118显式s3离线配置与无安装验收2026-12-04)。

历史2026-11-28检查：Linux85项通过，Windows许可文件链接环境36通过/1个Linux-only跳过；首轮Windows受限执行17项在os.link报WinError5，19通过/1跳过，失败保留。彼时六个新增检查拒绝尚未支持的S3选项；本批改为显式3.2准入、未知功能仍拒绝。原结果不冒充本批验收，见[历史审查](../../design/阶段收敛与Git审查清单-20261128.md#p0-2补充c-02离线功能配置与交付边界2026-11-28)。

## 8. 实施顺序与验收（历史实施记录）

| 编号 | 待实现或验证内容 | 完成依据 |
|---|---|---|
| SPLIT-01 | 环境／算法清单和兼容合同、严格校验入口 | 缺件、篡改、多余文件、路径逃逸、平台／CPU-GPU／依赖错配均拒绝；独立批准摘要必需 |
| SPLIT-02 | 从现有固定依赖流水线分离纯环境镜像和应用构建 | 旧联合流程保留；环境不含算法；离线安装wheel且源码身份一致，构建失败保留现场 |
| SPLIT-03 | 单API离线Compose、GPU覆盖、数据／任务目录和停机边界 | 不拉取、不启远程预览；只读／权限／网络／卷排他、宿主健康访问和容器URI预检均验收 |
| SPLIT-04 | 样例与资料装包、搬迁、更新／回滚 | 完整文件清单；样例与模型分别绑定来源；换目录重新准备；无Run库、私钥或停止凭据 |
| SPLIT-05 | 用户确认生成后，CPU先行，再GPU及目标Ubuntu | 新两包真实导入、断网构建与运行；无宿主Python路径；同环境仅传新算法包演练；独立回执，不沿用旧镜像结果 |

历史2026-11-13/14：原P1限定CPU范围闭合后用户确认生成旧两包。当时新增`scripts.split_delivery`（environment/release/archive）与便携校验器；环境包导出只含环境镜像，应用包从已提交源码准备、离线构建wheel并校验载荷。运行回执独立登记，不沿用旧镜像的通过数。
Python3.8保留，FMU暂缓，WIN01待审；旧联合交付工具说明见[OFFLINE_DELIVERY](OFFLINE_DELIVERY.md)，历史身份与已删除归档见[历史部署记录](历史部署记录.md)。
