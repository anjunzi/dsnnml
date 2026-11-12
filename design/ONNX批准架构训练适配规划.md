# ONNX 批准架构训练适配

当前批次：ONNX-01f-4b公共合同，2026-10-30。已接显式展平源登记、配对根订单及现有CNN训练/恢复；source_input_layout默认grid，展平必须显式flat_channel_first_c_order并配fixed_source_constants。当前实现及本轮验收状态见[计划首节](算法服务演进计划.md)，公开用法见[展平接口示例](#展平来源公共调用01f-4b)。服务端停止资格、来源复验和部分产物保留不变。不是任意ONNX训练，不代表旧候选或目标部署更新；FMU暂缓，不安装、不部署。

## 展平输入内部适配进度（ONNX-01f-1）

正式CNN导出接受二维张量[N,C×空间元素数]，按通道优先C顺序恢复NCL/NCHW/NCDHW；二维输入不是指只适用Conv2d。本批明确支持的内部映射链为：

`flat[N,C×L/HW/DHW] → Reshape([-1,C,空间轴]) → Sub/Div源固定统计 → 批准CNN → Mul/Add源固定统计`

只允许单个前置Reshape，allowzero=0（可省略）；形状只能来自一维INT64内嵌initializer，或单个无输入、单value张量的Constant及已追踪Identity别名，必须精确等于目标[-1,C,空间轴]。不接受零维复制、固定reshape批量、多-1、动态Shape/Gather/Concat、额外Transpose/分支或只满足元素总数的轴顺序。输入flat宽度、输出K及批维声明也必须一致。变量/单位事实仍由数据方提供，结构一致不能证明原数据的物理排序。

仅在可信开发验收中使用以下Python入口；这些直接函数自身不提供20秒进程隔离，不应从HTTP线程调用处理不可信文件：

```python
from dsnnml.training.onnx_cnn_mapping import map_cnn_weights
from dsnnml.training.onnx_cnn_equivalence import verify_initial_equivalence

mapping, state = map_cnn_weights(
    raw_onnx_bytes, target, normalization_wrapper=True, flattened_input=True,
)
mapping, evidence = verify_initial_equivalence(
    raw_onnx_bytes, target, normalization_wrapper=True, flattened_input=True,
)
# mapping.contract == "onnx-controlled-cnn-flat-normalized-v1"
# mapping.input_layout记录flat_channel_first_c_order、flat_width、grid_shape、
# reshape_shape、shape_source、shape_source_type和allowzero，与源/目标/统计/权重共同绑定。
# evidence.contract == "onnx-cnn-flat-normalized-initial-equivalence-v1"
# 两者training_ready仍为False。
```

原ONNX按flat输入执行，映射CNN按同一字节顺序还原网格后执行；比较的是经源输出scale/mean恢复的物理预测。沿用四组有界CPU探针、容差、预算和状态/RNG保护，报告cases.shape记录真实flat形状。已覆盖三维度有/无显式BN、非方形轴、固定批1/2、形状常量来源及负向边界。另从当前训练器生成三种维度无BN的真实交付ONNX，逐张量比对原生权重、源统计及数值一致性；这不代表可恢复融合前BN或可将所有自产模型重新训练。

外部调用POST /onnx-initializations须显式选择source_input_layout=flat_channel_first_c_order且normalization=fixed_source_constants。省略布局仍按网格处理，flat图返回422/ONNX_CNN_MAPPING_UNSUPPORTED；内部flattened_input字段仍不是HTTP参数。不能把mapping、ZIP或登记成功当训练许可，完整订单仍须通过来源、数据、图和设备准入。

实现文件摘要变化后，旧包继续严格重验，不自动迁移或替换统计/凭据。当前公共网格调用示例及恢复规则仍按下文使用。

### 有界隔离检查（ONNX-01f-2）

算法内部使用现有inspect_local_onnx，不在HTTP线程直接解析外来文件：

```python
from dsnnml.service.onnx_import_preview import inspect_local_onnx

report = inspect_local_onnx(
    materialized_onnx_path, source_sha256, target=target,
    normalization_wrapper=True, flattened_input=True,
    verify_equivalence=True,  # False仅映射；不传training_probe/initialization_output
)
# report.training_ready=False；不写初始化ZIP、权重文件，不登记Run。
# report.layout_request_sha256绑定目标摘要及显式布局/统计选择；
# report.input_layout_sha256绑定映射报告中的完整input_layout。
```

必须显式布尔、配对固定统计且有target；01f-3b已允许flat的training_probe及initialization_output，须分别配对verify_equivalence=True和本次training_probe，缺失时ONNX_CNN_TARGET_INVALID。worker独立拒绝不配对或未知模式。父端检查选择摘要、专用合同、布局字段及类型/形状、布局摘要和报告一致性，严格匹配所请求的equivalence/训练探针/制品模式；网格调用不能带未请求的flat结果。

原文件仅读取受限单文件快照，结束后再次核对；20秒超时、32MiB来源、2MiB报告、单槽及临时目录清理不变，错误依旧为ONNX_PARSER_FAILED/ONNX_PARSER_TIMEOUT/ONNX_SOURCE_CHANGED等稳定码。本轮超时/异常退出场景使用边界注入，不是操作系统强杀或压力测试。进程隔离不等于恶意原生库OS安全沙箱，也不授予训练或业务发布许可；实际CPU/HTTP回归范围见计划。

### 展平探针与专用制品（ONNX-01f-3a）

以下为直接Python函数，不是HTTP接口；函数自身没有进程超时保护，仅供可信开发验收，不能直接用于处理不可信上传。01f-3b已另接下节有界入口：

```python
import hashlib
from dsnnml.training.onnx_training_probe import run_training_probe
from dsnnml.training.onnx_initialization import build_initialization, load_initialization

mapping, equivalence, probe = run_training_probe(
    raw_onnx_bytes, target, six_array_grid_npz_bytes, probe_request, owned_scratch,
    normalization_wrapper=True, flattened_input=True,
)
# probe.contract == "onnx-cnn-flat-normalized-training-probe-v1"
# probe.training_ready=False，probe_updates_discarded=True

package, manifest = build_initialization(
    raw_onnx_bytes, target, six_array_grid_npz_bytes, probe_request, owned_scratch,
    normalization_wrapper=True, flattened_input=True,
)
# build内部已完整执行一次探针；实际调用不需要先单独run_training_probe。
manifest, original_state = load_initialization(
    package, hashlib.sha256(package).hexdigest(), target,
    normalization_wrapper=True, flattened_input=True,
)
# 上例摘要只用于同一次可信构建的验证；后续读取必须使用服务端固定摘要，
# 不能把上传者同时提供的包和摘要当受信任来源。
# manifest.contract == "onnx-cnn-flat-normalized-initialization-v1"
```

flat只描述源ONNX的二维输入，训练数据仍为grid-supervised-v1六数组NPZ：train/validation/test各有grids和targets，grids保持NCL/NCHW/NCDHW，不接受展平训练数组。一次探针只取train前两行，使用源固定统计及source_normalized_output_mse、Adam学习率0.001做一步，检查有限梯度/状态/物理输出；不拟合统计、不用验证/测试标签更新。全部探针模型、优化器与更新丢弃，再由原源构建初始化状态，不是失败任务恢复或完整训练。

探针和manifest保存完整input_layout及input_layout_sha256，绑定源/目标/映射/初始一致性/数据；读取专用包时从source.onnx重新严格映射，核对原始权重字节、统计、合同和关联证据。布局用规范JSON摘要比较，整数改浮点也拒绝；即使重算运输摘要，布局/来源/权重不一致仍拒绝。包不含可加载pickle，不是检查点或签名；默认网格读取和遗漏模式均拒绝。training_ready与resume_supported仍false。

### 展平有界探针与制品发布（ONNX-01f-3b）

算法内部应通过有界入口调用，不从HTTP线程直接运行上述模型解析/探针函数：

```python
from dsnnml.service.onnx_import_preview import inspect_local_onnx

report = inspect_local_onnx(
    materialized_onnx_path, source_sha256, target=target,
    normalization_wrapper=True, flattened_input=True, verify_equivalence=True,
    training_probe={"training_data": grid_dataset_artifact_ref, "split": "train"},
    initialization_output=new_initialization_zip,  # 省略则只探针，不发布ZIP
)
# training_data是已有本地不可变ArtifactRef对象，须带版本、checksum和grid-supervised-v1元数据。
# report.training_ready仍False，不会创建登记、订单或Run。
# initialization包含sha256、size_bytes、manifest_sha256、input_layout_sha256、
# normalization_sha256、source_sha256及initial_state_sha256，resume_supported=False。
```

沿用20秒、单槽、32MiB源/数据、2MiB报告及64MiB包上限。worker执行一次探针、丢弃更新，构建原始状态包后再读包复映射；父端核对选择/布局/合同/来源/数据和原始状态，要求探针严格两行一步且行序[0,1]。包内检查不加载模型或pickle：限制ZIP成员数/总量及仅ZIP_STORED，核对清单身份、逐成员字节摘要、源/目标/证据与本次报告、固定统计/布局及非准入状态。此为可信子进程返回的传输与语义绑定，不是签名、恶意worker认证或OS沙箱；原始权重的完整源映射校验在受限worker内执行，后续读取仍须受信任固定摘要。

原文件和数据再次校验后才创建同目录临时包并fsync，在建立最终文件链接前再次复验两份来源；独占创建，已有目标文件拒绝且保持不变，失败删除本次待发布文件。无法消除外部存储持续并发篡改风险，数据方仍需提供不可变物化文件。超时/异常退出专项为边界注入，不冒充真实进程强杀。4a内部运行链见下节，4b公共选项复用同一链路，不得绕过公开准入。

### 展平源内部登记、订单及恢复（ONNX-01f-4a）

以下为算法维护者的内部Python接口；外部团队使用4b的HTTP登记，不直接写注册目录。登记根目录必须由受信任的算法服务维护者管理：

```python
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore

store = OnnxInitializationStore(service_owned_registration_root)
registered = store.create(
    materialized_onnx_path, source_sha256, target=target,
    training_probe={"training_data": grid_dataset_artifact_ref, "split": "train"},
    normalization_wrapper=True, flattened_input=True,
)
source = {
    "contract": "onnx-cnn-flat-normalized-initialization-v1",
    "node_id": "cnn",
    "normalization": "fixed_source_constants",
    "artifact": registered["artifact"],
}
# 放入内部完整订单initialization_source，initialization_policy=import_onnx；
# 仍需order_id、CPU、recipe_snapshot、cnn.training_data及原有完整订单校验。
# 4b公开订单接受该四字段source，但artifact必须来自该服务的受信任登记。
```

专用订单身份为onnx-order-flat-normalized-initialization-v1，绑定订单ID、完整source及目标；source只接受contract/node_id/normalization/artifact四字段，artifact元信息精确配对专用contract_id。完整包摘要包含真实布局，不接受客户端另传布局数组或来源合格标记。训练数据仍为grid-supervised-v1六数组NPZ，输入/输出变量顺序、版本、摘要须匹配，不因源输入flat而改成二维训练数组。

登记记录增加只读input_layout/input_layout_sha256并保留normalization_sha256；get核对记录及包摘要，inspect_order比较完整引用/目标、隔离重验实际包中的布局/统计，再重读登记。重算记录中的布局摘要不能掩盖其与实际包不一致，缺字段/替换合同/坏包拒绝。登记成功不代表training_ready或业务发布批准。

CNN节点再次以明确flat合同加载原始权重和源固定四组统计，不继承优化器或探针更新；初始化身份和模型卡保存完整input_layout及其摘要、normalization_sha256与source_normalized_output_mse。完整订单来源继续进入恢复指纹，改变订单、合同或包拒绝，不静默初始化或从头训练。沿用原训练器与检查点验证，不重拟合源统计。

验收区分：原生Conv1d/2d/3d中途与最终检查点恢复已比较连续基线；4b首个验收切片覆盖三个维度的epoch1与首个交付文件发布后真实节点退出，当时为内部根提交、重建应用、HTTP预检/重试/幂等/模型卡/下载，各平台35项通过。当前公开切片已将登记、根提交及连续基线改为真实HTTP并独立重验，终态见计划。两批均核对退出进程、实际恢复阶段和来源/部分产物，缺真实停止凭据则预检不合格、retry409；只恢复测试原有真实凭据，不为旧任务补造。不能将内部结果重绑为公开证据，也不能外推服务主进程退出或连续多代。

4b在上述链路上增加公开布局选择、只读响应字段及合同配对，见下方示例；三维度公开全链路证据与既有内部证据分开记录在计划，不能互相代替。02c-3a四代交付恢复、02c-3b二维服务主进程单次/连续退出已另验。下一步新候选包内及完整版本验收，其它维度/更深服务退出和宿主断电不外推。

### 展平来源公共调用（01f-4b）

该入口复用批准CNN及服务登记，不提供任意ONNX转换。以下以Conv2d、输入通道2、网格4×4为例：ONNX输入为`[N,32]`，实际Reshape为`[-1,2,4,4]`，训练NPZ仍为`[N,2,4,4]`。Conv1d/3d同理使用NCL/NCDHW；单位、变量顺序及物化文件真实性由数据方负责。

| 位置/参数 | 类型、可选值及默认 | 中文说明与约束 |
|---|---|---|
| 登记请求source_input_layout | 字符串；grid（默认）或flat_channel_first_c_order | 源模型输入布局，不是训练数据形状选项；不接受null、布尔值、任意reshape数组 |
| 登记请求normalization | 字符串；展平时必须fixed_source_constants | 只用源固定统计，不拟合新统计；省略或identity配flat直接422 |
| 登记响应input_layout | 只读对象；网格源为null | 服务从源图核验的policy、flat_width、grid_shape、reshape_shape、shape_source、shape_source_type、allowzero；各字段见生成的API Schema |
| 登记响应input_layout_sha256 | 只读64位小写摘要；网格为null | 绑定完整布局JSON，不接受回传为登记/订单配置；不是可训练证明 |
| 订单initialization_source.contract | 字符串；展平为onnx-cnn-flat-normalized-initialization-v1 | 必须与返回artifact.metadata.contract_id一致，且normalization为fixed_source_constants |
| 订单initialization_source.artifact | 服务返回的完整对象 | 原样保留ID、URI、版本、摘要及元信息；不自行造ZIP或更换布局 |

后端准备`target.json`（批准目标）、`data-artifact.json`（本地不可变grid-supervised-v1六数组NPZ引用）、`production-order.json`（完整独立CNN生产单，节点ID为cnn）。下面代码是外部后端调用示例，不在浏览器读取本机路径；地址和绝对源路径需换为实际服务环境：

```python
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"
source = Path("/srv/materialized/source-flat.onnx").resolve()
target = json.loads(Path("target.json").read_text(encoding="utf-8"))
data = json.loads(Path("data-artifact.json").read_text(encoding="utf-8"))

def post(path, body):
    request = Request(BASE_URL + path, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=60) as response:
        return json.load(response)

registered = post("/onnx-initializations", {
    "source_path": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "target": target,
    "training_probe": {"training_data": data, "split": "train"},
    "run_training_probe": True,
    "normalization": "fixed_source_constants",
    "source_input_layout": "flat_channel_first_c_order",
})  # 201，仅登记；两行一步CPU探针的更新已丢弃

order = json.loads(Path("production-order.json").read_text(encoding="utf-8"))
order.update(device="cpu", initialization_policy="import_onnx",
             idempotency_key="flat-cnn-order-001")
order["data_bindings"] = {"cnn.training_data": data}
order["initialization_source"] = {
    "contract": registered["artifact"]["metadata"]["contract_id"],
    "node_id": "cnn",
    "normalization": registered["normalization"],
    "artifact": registered["artifact"],
}
job = post("/production-orders", order)  # 202，仍须查询最终状态
print(job["job_id"])
# GET /jobs/{id}、/events、/card、/model沿用现有接口。
# 失败先POST /jobs/{id}/retry/validate，eligible=true后再POST /retry。
```

示例响应中`input_layout`应由服务给出，如`{"policy":"flat_channel_first_c_order","flat_width":32,"grid_shape":[2,4,4],"reshape_shape":[-1,2,4,4],"shape_source":"源图实际张量名","shape_source_type":"constant","allowzero":0}`；形状来源名称和摘要不能照抄或由前端重新生成。查询登记使用`GET /onnx-initializations/{artifact_id}`，响应`training_ready=false`表示制品不是订单许可。

前端：展示源输入为展平、训练数据为网格，布局/统计摘要只读；区分登记成功、订单受理、最终训练/交付成功，不将源归一化MSE与原单位MSE混比。后端：保留完整引用、订单/JobID与幂等键，不自动剥离包装或失败后改fresh；登记接口非幂等，响应丢失不能盲重试。数据方：维持版本、内容摘要、有序变量、轴、单位和切分独立性；算法不建设业务数据库或审批权限。

拒绝约定：未知布局、flat配identity、额外input_layout/统计/内部flattened_input为422/REQUEST_VALIDATION_FAILED，零登记零Job；网格图配flat或flat图未选flat为422/ONNX_CNN_MAPPING_UNSUPPORTED。订单合同与登记引用不符返回422，登记损坏为ONNX_INITIALIZATION_INVALID；槽忙503/ONNX_PREVIEW_BUSY。停止凭据缺失/旧进程存活或未知时，恢复预检不合格、实际retry409/ONNX_RECOVERY_NOT_READY，客户端不得上传“已停止”声明。仅交付恢复不重新训练；原来源及部分产物保留。

### 固定统计多代交付恢复（02c-3）

网格与展平固定统计来源沿用现有retry接口，不新增恢复模式字段。02c-3a专项覆盖三代依次在导出写入、首个交付文件发布、节点返回成功回执前退出，随后第四代交付；成功时只有根Run产生epoch1/2，后代无新增epoch。各代source_job_id指向直接来源、root_job_id不变，完整祖先证据、固定统计、布局身份及部分产物都必须保留。网格/展平各三维度成功与二维损坏拒绝、最早祖先停止凭据缺失拒绝已纳入双平台各28项通过（含回归与文档），精确范围见[当前计划](算法服务演进计划.md)，不是任意深度或服务主进程退出证明。

后端必须保留所有祖先的服务记录和制品，不能只保留最近失败Run。若最早祖先缺少可信停止凭据，即使直接父Run完整，预检仍不合格、实际retry409且不新建Run；不提供补造凭据或自动从头训练的兼容入口。

`retry/validate`检查停止资格和来源准入，但`checkpoint_eligibility=not_evaluated`仍表示检查点完整性待执行阶段检查。直接来源检查点损坏时，可能先得到eligible=true和retry202，随后新Run失败；它不会回退到更早祖先，也不会静默fresh重训。前端显示“恢复已受理/运行中/恢复失败”的真实状态，不能仅凭200/202展示“已恢复”，也不能在失败后自动改提交方式。

### 固定统计服务主进程退出（02c-3b）

沿用上述HTTP恢复流程，不新增客户端停止字段。服务端在放行计算前登记并绑定进程身份，恢复预检、提交与执行前复查全祖先停止资格；任务状态failed本身不是证明。记录缺失、启动意图未闭合、身份未知/损坏或旧进程仍活着均默认拒绝，不补造旧任务凭据。客户端不能上传PID或“已停止”标记替代这一检查。

本轮以公共登记的固定统计网格/展平Conv2d来源，验证thread/process两种执行方式的单次服务退出，以及连续两次服务退出后的第三代交付。测试在首个原生交付文件发布后让自建服务退出，必须实测节点及独立Run拥有者停止才请求恢复；没有用任务状态或演示观察文件替代服务端资格。逐代保存来源与部分产物，根Run完成两轮，后代无新增epoch，恢复权重、固定统计、损失策略及展平布局身份与来源一致。

双平台终态Windows31、Linux32项通过，零失败/错误/跳过，全部退出码为0、前后身份一致；包含无包装回归、停止资格拒绝和17项文档检查，Linux另1项显式联动对照。精确证据见[当前计划](算法服务演进计划.md)，不借旧无包装记录。这不是服务退出任意时刻、其它空间维度、宿主断电、跨主机迁移或GPU证明。后端继续使用原幂等键与完整登记引用并保留祖先；前端展示“资格未通过/已受理/执行中/交付成功”的实际状态，不能在拒绝时自动换为新训练。新候选包内与完整版本验收另行推进，不代表部署已更新。

### 交付候选与目标环境（02c-4）

当前新增候选把固定统计/展平公共登记及恢复链纳入源码归档与wheel，未安装或部署。源码归档2247文件、wheel660项目文件，归档/身份合同两端各23通过；独立解包CPU/HTTP两端各22组23项通过，零失败/错误/跳过，所有模块来自wheel且前后身份一致，每组未超120秒。覆盖三维度公开登记/训练/下载和明确的二维退出恢复/拒绝样本，不是所有模型或任意故障矩阵。另共享训练模式与参数目录各35项只读检查通过，不记为数值训练覆盖。构建路径、源码/wheel完整SHA256、原失败及修正版证据见[计划首节](算法服务演进计划.md)。

候选仍名为dsnnml-0.1.16-py3-none-any.whl，不能只凭文件名或版本号识别本批功能，须核对独立清单和摘要。旧候选、历史报告、源模型及部分产物原样保留；本批不修改API、训练行为或停止凭据。外部后端接入已部署服务前仍要读取其/openapi.json与实际能力目录；前端不能用工作区或原型的能力代替目标环境能力。包内验证不是安装、真实业务验收、GPU/容量或部署批准；含FMU离线包继续暂缓。

## 受控固定统计模型范围（ONNX-01d～02c-2）

本批只接受下列严格结构，不修改源权重，不从数据重新估计统计量：

`NCL/NCHW/NCDHW网格 → Sub(input_mean) → Div(input_scale) → 已批准CNN → Mul(output_scale) → Add(output_mean) → N×K`

| 常量 | float32形状 | 要求 |
|---|---|---|
| input_mean | `[1,C,1]` / `[1,C,1,1]` / `[1,C,1,1,1]` | 有限；C严格匹配变量顺序 |
| input_scale | 与input_mean相同 | 有限且严格大于0 |
| output_mean | `[K]` | 有限；K严格匹配输出变量顺序 |
| output_scale | `[K]` | 有限且严格大于0 |

四组常量只能来自源图内嵌initializer或已追踪Identity别名。拒绝反向除法、其它算子顺序、标量/宽松广播、动态或非float32常量、零/负scale、未使用张量及额外分支。源字节、常量值/名称/形状、目标架构、原始CNN状态和映射实现共同参与身份；改变常量即改变映射身份，即使CNN权重相同。

内部Python显式检查示例（仅用于可信开发验收；不直接在HTTP线程处理不可信模型）：

```python
from dsnnml.training.onnx_cnn_mapping import map_cnn_weights
from dsnnml.training.onnx_cnn_equivalence import verify_initial_equivalence

mapping, raw_cnn_state = map_cnn_weights(raw_onnx_bytes, target, normalization_wrapper=True)
mapping, evidence = verify_initial_equivalence(raw_onnx_bytes, target, normalization_wrapper=True)
# mapping.contract == "onnx-controlled-cnn-normalized-v1"
# evidence.contract == "onnx-cnn-normalized-initial-equivalence-v1"
# 两者 training_ready 均为 False，不是初始化制品或训练许可证。
```

数值比较使用原始ONNX与“同一CNN权重＋源固定统计”的PyTorch输出，沿用四组探针、CPU、预算与固定容差；不更新权重或改变调用方RNG。未传显式开关的旧调用仍拒绝包装。01e扩展了下节隔离入口；上述直接Python数值函数自身不具备20秒进程隔离，不用于直接处理不可信模型。

外部团队调用`POST /onnx-initializations`时须显式指定`normalization="fixed_source_constants"`才接受上述包装。省略或使用默认identity模式仍拒绝包装；反过来，fixed模式也拒绝没有该包装的原始CNN。`normalization_wrapper`是内部Python开关，不是HTTP字段。客户端不能提供统计数组、统计摘要或loss来覆盖源模型。前端应明确展示两种损失尺度，后端不能剥掉包装冒充同一来源。

当前正式CNN导出是二维展平输入后Reshape网格，再归一化和预测；默认网格入口不接受该包装，须走4b显式展平选项并重新验证批准目标。仍不反推融合前BN、未知训练目标或Dropout，不能声称所有自产ONNX已完整回流训练。

映射实现摘要发生变化后，旧初始化包继续按既有严格重验规则处理，不重写包、不修改旧来源或补造凭据；旧包若因实现身份不符被拒绝，不能静默重新初始化或重训。旧候选及其报告仍按原身份保留。

### 固定统计隔离探针和制品（ONNX-01e；由公共登记内部调用）

显式`normalization_wrapper=True`已接`inspect_local_onnx`的映射、一致性、探针及制品四种模式；不指定仍为旧合同。开关必须是布尔值且有target，子进程结果绑定目标摘要与该选择，父端核对映射/一致性/探针/制品的合同和统计摘要，复验源模型及数据后才独占发布。原单槽、20秒子进程上限和输出大小限制不放宽。

```python
from dsnnml.service.onnx_import_preview import inspect_local_onnx

report = inspect_local_onnx(
    materialized_onnx_path, source_sha256,
    target=target, verify_equivalence=True,
    training_probe={"training_data": dataset_artifact_ref, "split": "train"},
    initialization_output=new_private_zip_path,
    normalization_wrapper=True,
)
# 只返回检查证据并创建新的内部制品，不登记业务资产或创建Run。
# report["initialization"]["contract"] == "onnx-cnn-normalized-initialization-v1"
```

训练探针固定train前两行、一次Adam更新，输入使用源`(x-input_mean)/input_scale`，目标使用源`(y-output_mean)/output_scale`。损失合同为`source_normalized_output_mse`，即在标准化输出空间计算MSE；不同输出按源scale形成不同的原单位误差权重。这是本项目为新路径明确选择的训练目标，**不是从ONNX推断出的原始训练目标**。原无包装路径仍为`identity_preserve_source_semantics`和`raw_output_mse`，不改变既有训练行为。

例如源输出mean=`[10,-20]`、scale=`[2,.25]`，全零回归器、物理目标`[12,-19.5]`：新探针损失为2.5，而原单位MSE为2.125。两者不能混标。输入/目标变换及更新前后的归一化和物理输出均须有限；正但过小的scale导致溢出也拒绝。不从validation/test拟合统计或产生梯度，输出通过不证明收敛或业务可用。

探针报告合同`onnx-cnn-normalized-training-probe-v1`绑定完整源统计摘要、损失策略、原始/更新后/重建状态摘要及来源。探针模型和优化器全部丢弃，制品从原源字节重新映射；不是拿更新后权重改回去。初始化包保存原ONNX、目标、原始CNN权重、证据及四组统计/绑定；manifest明确normalization=`fixed_source_constants`、loss及normalization_sha256。加载必须显式选择同一合同，重新解析源并逐项比较权重和统计；不能修改统计或探针关联后仅重算ZIP摘要就通过。可信摘要仍须来自服务控制存储，不能用上传者自报摘要替代信任。

既有文件不覆盖，发布失败清理本次临时文件，不修改源模型/数据。02c-2由公共normalization字段选择已验的隔离路径，再经过登记与节点加载；停止资格与全部来源复验继续执行，公开开关不是跳过检查的许可。

### 登记、订单与执行（ONNX-02c-1～2）

| 路径 | 当前状态 | 初始化语义 |
|---|---|---|
| 已批准无包装CNN | 既有公共HTTP可用 | mean=0、scale=1，原单位MSE |
| 受控网格常量包装CNN | 公共登记显式fixed模式，根订单须配对专用合同 | 源固定四组统计，归一化输出MSE |
| 精确二维展平Reshape＋固定统计 | 4b公共登记显式flat布局＋fixed模式，订单使用专用flat合同 | 严格C顺序和目标空间轴，源固定统计，不猜测 |
| 其它包装 | 未支持 | 不剥离后假称同源 |

算法维护者内部可调用`OnnxInitializationStore.create(..., normalization_wrapper=True)`，仍必须从原始ONNX经真实隔离探针产生包，不接受直接上传ZIP或客户端passed标记。登记记录包含专用制品合同和`normalization_sha256`；`get`重读同一登记及包，`inspect_order`先比较完整引用/目标，再隔离重验实际制品并比较统计/损失，结束时复验登记未变。缺统计、替换合同、摘要不符均拒绝；不补录旧记录。

公共与内部冻结订单来源均为四个字段，合同须与布局及统计策略配对；以下为网格固定统计示例：

```python
initialization_source = {
  "contract": "onnx-cnn-normalized-initialization-v1",
  "node_id": "cnn",
  "normalization": "fixed_source_constants",
  "artifact": registered["artifact"]  # POST/GET登记返回的完整对象
}
```

将上述对象放入完整生产单的initialization_source，并指定initialization_policy=import_onnx。artifact.metadata必须精确为对应contract_id；固定订单ID、完整source和目标共同形成`onnx-order-normalized-initialization-v1`身份。Schema先拒绝合同与模式混配，实际登记/制品还会复验；不增加业务数据库、业务资产或权限系统。

节点执行重新编译冻结图、核对完整节点参数/CPU/数据声明，读取固定包并重映射原始权重和统计后加载；不得由运行请求传入替代统计。报告/模型卡的training.initialization保留normalization、normalization_sha256、loss、原始状态/包/订单身份以及new优化器和recipe_seed策略。已有CNN训练计算、固定统计检查及严格恢复校验直接复用，无额外训练器。

最小原生用例覆盖Conv1d/2d/3d两轮连续训练、epoch1后中断及epoch2后中断：恢复分别执行1/0次Adam更新，结果等同连续基线，四组源统计不变。改变订单、模式或包均拒绝，不静默随机重启。该组不是服务进程退出或跨Run验收。

02c-1历史专项仅覆盖内部根提交的Conv2d两个退出窗口。02c-2将其升级为三种维度的公共POST登记→POST生产单→真实自建节点退出→重建应用→HTTP retry/validate与retry：epoch1指针写入后恢复仅补epoch2，首个交付文件发布后恢复无新增epoch；与独立连续训练比较完整权重和四组统计、核对模型卡/下载/幂等，失败来源及部分产物字节不变。固定统计模式还复验停止凭据缺失、损坏、存活及排队后变化的拒绝行为。此矩阵不是服务主进程退出/宿主断电、更多代数或任意ONNX证明，实际结果以计划首节为准。

## 前后端调用顺序

1. 后端物化原始单文件ONNX和grid-supervised-v1六数组NPZ，固定SHA256、版本、变量顺序；不传浏览器本机路径或远程下载URL。
2. 调用 `POST /onnx-initializations`：必填source_path、source_sha256（裸64位小写）、target（批准定义/变量/空间轴）、training_probe（training_data ArtifactRef、split=train）及run_training_probe=true。normalization省略默认identity，无包装；固定统计网格须显式fixed_source_constants。这是显式两行一步CPU探针，同步20秒子进程上限/单槽；成功201，不创建Job，每次成功为新登记，创建尚无幂等键，不应自动盲重试。
3. 保存返回的完整artifact，通过 `GET /onnx-initializations/{artifact_id}` 重读。返回training_ready=false只表示制品不是许可，不表示受控导入训练功能未实现。
4. 图校验能力中的initialization_policies仅对符合条件的独立自定义CNN列出import_onnx。提交 `POST /production-orders`：完整配方/数据、device=cpu、initialization_policy=import_onnx，以及下面的initialization_source。target必须与图中定义、变量和轴一致；训练超参仍放节点parameters。可使用订单idempotency_key，成功202返回Job。
5. 使用原有Job状态/事件/模型卡/下载接口。失败使用原retry接口，不改参数；重训使用retrain得到fresh新单，仅复制配置、不继承导入权重，不能携带initialization_source。

仅受控Conv1d/2d/3d结构映射，源图须符合下方严格算子/形状要求；三维度HTTP真实CPU登记/训练/下载、重启服务后的独立node_process跨Run恢复专项已通过。注册失败返回稳定ONNX原因码；槽忙503/ONNX_PREVIEW_BUSY且retryable=true，非法字段/来源422，查询缺失404。生产单及retry的初始化来源错误保留ONNX原因码并定位initialization_source，不回显存储路径；训练数据声明错误ONNX_TRAINING_DATA_INVALID定位data_bindings。失败后登记损坏，retry拒绝且零新Run。

导入正式训练数据必须是带版本、小写sha256:摘要、grid-supervised-v1及有序input_variables/target_variables声明的NPZ，声明顺序与源目标一致；受理前及worker执行前双重校验。不只检查数组形状，不自动交换通道或猜测单位。此检查只能证明声明一致，真实物理含义、单位与分区独立性仍由数据方负责。

### 新字段及后端调用示例（02c-2）

| 位置/字段 | 值与中文含义 | 客户端职责 |
|---|---|---|
| 登记请求normalization | identity_preserve_source_semantics（默认，无包装原单位）；fixed_source_constants（源固定统计） | 根据真实源图显式选择，不自动剥离包装或转换失败后换模式盲试 |
| 登记响应normalization | 服务实际验证的模式 | 原样用于订单source |
| 登记响应normalization_sha256 | fixed为64位小写摘要；identity为null | 展示/审计只读，不当作可编辑统计参数，不在source增加此字段 |
| 登记响应loss | raw_output_mse或source_normalized_output_mse | 前端标明损失尺度不同，不直接横比数值，不让用户覆盖 |
| 订单initialization_source.contract | identity配onnx-cnn-initialization-v1；fixed配onnx-cnn-normalized-initialization-v1 | 与返回artifact.metadata.contract_id、normalization严格一致 |
| 订单initialization_source.artifact | 服务返回完整ArtifactRef | 不更换URI、版本、ID、摘要、元数据；不直接上传自造ZIP |

下面示例在**外部后端**执行，不是浏览器文件路径。先准备批准目标`target.json`、NPZ引用`data-artifact.json`、现有完整生产单`production-order.json`（独立CNN节点ID为cnn）。JSON中的真实文件路径、变量/网格、版本、校验和须由数据方/后端确认；示例不会替你生成业务数据或权限。本项目已有环境不因此安装任何依赖。

```python
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"  # 替换为获准访问的算法服务地址
source = Path("/srv/materialized/source-grid.onnx").resolve()
target = json.loads(Path("target.json").read_text(encoding="utf-8"))
data = json.loads(Path("data-artifact.json").read_text(encoding="utf-8"))

def post(path, body):
    request = Request(BASE_URL + path, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=60) as response:
        return json.load(response)

registered = post("/onnx-initializations", {
    "source_path": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "target": target,
    "training_probe": {"training_data": data, "split": "train"},
    "run_training_probe": True,
    "normalization": "fixed_source_constants",
})  # 201；仅登记与两行一步探针，不是正式训练或业务批准

order = json.loads(Path("production-order.json").read_text(encoding="utf-8"))
order.update(device="cpu", initialization_policy="import_onnx",
             idempotency_key="fixed-cnn-order-001")  # 每次新单用新键；网络重试同键
order["data_bindings"] = {"cnn.training_data": data}
order["initialization_source"] = {
    "contract": registered["artifact"]["metadata"]["contract_id"],
    "node_id": "cnn",
    "normalization": registered["normalization"],
    "artifact": registered["artifact"],
}
accepted = post("/production-orders", order)  # 202只表示受理
print(accepted["job_id"])  # 后端继续GET /jobs/{id}查询终态
```

前端分开显示“初始化已登记”“订单已受理”“训练/交付成功”；training_ready=false不是拒绝已实现能力，也绝不是可训练许可。后端保存登记ID和完整引用、正式单ID/JobID及幂等键；登记请求不是幂等接口，响应丢失时不要伪造ID或盲目重复探针。查询已知登记用GET /onnx-initializations/{artifact_id}，训练成功后通过GET /jobs/{id}/card核对training.initialization，通过GET /jobs/{id}/model下载。

错误处理：未知模式、额外统计字段或source合同/模式混配为422/REQUEST_VALIDATION_FAILED；图与所选模式不符为422/ONNX_CNN_MAPPING_UNSUPPORTED；登记引用不一致为422/ONNX_INITIALIZATION_INVALID。服务槽忙为503/ONNX_PREVIEW_BUSY，可按策略稍后重试但不能把失败响应当新登记；不支持源映射时应回到资料检查，不自动fresh重训。恢复继续使用下文停止资格预检与retry，客户端不得传入“已停止”声明。

## 订单受理与运行器

JobManager使用`jobs_dir/.onnx-initializations`作为算法注册根，内部submit_production_order在登记订单/Run前重验完整引用和包；DefaultJobRunner执行前再次验证，然后向CNN节点传送冻结订单。图配置指纹和CNN训练指纹均绑定订单初始化身份；同订单retry沿用身份，不同订单不能复用初始化训练的检查点。交付model_contract明确initialization_policy=import_onnx、initialization_scope=production_order。

公共POST /production-orders已接受配对的import_onnx与initialization_source，服务受理重新核验登记和数据/图/设备；失败订单可通过原retry接口请求新Run。服务重启后的真实node_process恢复已用最小CPU数据验收，与连续训练权重相同。源登记不等于任何图都可训练，也不授予业务发布资格。

## 算法拥有的初始化注册

内部 `service.onnx_initialization_store.OnnxInitializationStore(root)` 管理服务控制目录中的初始化记录，不是外部业务资产管理。`create(path, expected_sha256, target=..., training_probe=...)` 必须重新经过现有隔离解析/映射/一致性/最小探针，不能直接登记外来ZIP或信任客户端passed标记。制品与登记文件先写入私有暂存目录，再同目录原子rename发布服务生成的`oni-<32位hex>` ID。失败清理暂存目录；不覆盖已有记录。每次create代表新建初始化登记，尚未提供创建请求幂等键；重复读取同ID稳定，不自动重复执行探针。

`get(id)` 从服务目录派生路径，不使用客户端URI；限制登记256KiB和制品64MiB，核对类型、大小、摘要及目标身份，拒绝路径穿越/重定向。`inspect_order(profile, order)` 要求完整ArtifactRef及目标与登记相同，再执行隔离只读包验证，复核初始状态及期间登记是否变化；通过仅表示service_registration=verified，仍training_ready=false，不能替代正式订单受理或运行许可。

注册目录必须由可信服务进程/运维控制；该机制不提供对可改写整个目录的攻击者的签名保证，也不实现外部平台租户权限。业务授权仍由外部平台承担。公共注册/查询/提交、manager受理、runner传输及跨Run重试已接；不增加业务数据库。

## 节点执行与检查点恢复（已开放的无包装链路）

正式runner向节点worker的内部metadata传送 `onnx_initialization_order` 冻结订单。执行前重新编译图和规划，逐项要求节点ID、组件、完整参数和CPU设备一致。不得把这个内部传输字段作为对外绕过准入的方法。

执行期再次有界读取并验证初始化包，加载原始映射状态；无包装时mean=0、scale=1，fixed时采用源四组统计，均不调用数据统计拟合，保留原ONNX物理输入输出语义。创建新的Adam和配方seed，不继承探针或外来优化器。训练指纹加入初始化订单/来源身份，其余既有训练路径指纹不变；原生CNN严格检查点校验继续生效，来源身份不同拒绝，不静默随机重启。报告training.initialization记录原始状态摘要、来源包摘要、初始化身份及归一化/优化器/RNG策略。下列五窗口历史矩阵属于无包装路径，固定统计新增矩阵见前节，不能互相替代。

最小合成CPU专项覆盖2epoch连续训练、epoch1和epoch2保存后模拟中断恢复；早期内部节点专项直接检查中途恢复仅做剩余一步、完整检查点恢复零更新。02b-6对Conv1d/2d/3d完成两端HTTP异常恢复；02b-7进一步让实际受监督节点进程通过`os._exit(73)`在下列窗口直接退出，父服务保持存活，重建服务应用后通过默认node_process跨Run恢复。每个窗口覆盖三种空间维度、两轮/每轮两行一批，另有一次注册探针；所有恢复下载模型的初始化张量与连续训练完全一致，失败来源的检查点/部分交付字节不变。

| 节点退出窗口 | 本样例恢复起点 | 恢复Run新增epoch事件 |
|---|---|---|
| epoch1检查点指针已原子写入（索引登记前） | 已完成1轮 | 仅epoch2 |
| 导出器准备写入暂存ONNX文件前 | 已完成2轮 | 无 |
| 首个交付文件`cnn_field.pt`已发布 | 已完成2轮 | 无 |
| 最后一个模型文件已发布、节点尚未结束 | 已完成2轮 | 无 |
| 算法已返回、暂存目录已清理、成功回执未发送 | 已完成2轮 | 无 |

生产主进程已有延后清理检查点的生命周期机制，最后一个窗口验证它保留了恢复依据。以上不直接统计恢复子进程的优化器调用，不是外部终止信号、服务主进程退出或机器断电验收；也不证明任意中断时点、跨主机迁移或任意ONNX均可恢复。

### 后端如何续接，前端如何显示

**停止资格（ONNX-02b-9）：** `failed`本身不是旧执行已停止的证明。算法服务启动前持久化意图、释放启动门前绑定真实进程身份与请求摘要；预检、实际提交及执行前均核验来源和全祖先（有界最多64代）。原服务仍活时还须证明本次调用已返回；节点及隔离Run必须实际停止。缺失、未绑定意图、身份/作用域未知、损坏或仍活均拒绝；旧无凭据任务不补录。此为可信服务控制目录和本机OS身份下的证明，不是客户端声明、跨主机证明或抵抗整个控制目录被改写的签名。

后端可先进行无副作用检查，前端只展示返回结果，不能发送PID、停止标志或服务内部凭据：

```http
POST /jobs/{failed_job_id}/retry/validate
Content-Type: application/json

{"idempotency_key":"onnx-recovery-request-001"}
```

停止资格失败时返回HTTP200报告（以下为节选）：

```json
{
  "eligible": false,
  "checkpoint_eligibility": "not_evaluated",
  "issues": [{"code":"ONNX_RECOVERY_NOT_READY","description_zh":"导入CNN来源进程停止凭据缺失、未知或未通过校验；拒绝恢复，不补造旧凭据或重新训练。"}]
}
```

同样条件下实际`POST /jobs/{id}/retry`返回HTTP409、`error.code=ONNX_RECOVERY_NOT_READY`，不创建新Run、不修改来源和部分产物。通过预检时`checked`新增`onnx_source_authority/onnx_stopped_lineage/onnx_launch_records`；`pending_checks`仍含检查点完整性及执行前复查，因此不是恢复成功承诺。幂等重放既有Run不启动新执行。准备阶段尚未形成完整启动记录的失败同样默认拒绝，不能据此自动从头训练。

该检查覆盖整条来源链，不能只检查直接父Run。既有无包装来源的八代专项中，根或中间祖先日志缺失、进程证据/来源关系损坏、未返回的所有者或仍活节点都会使最新失败Run恢复被拒绝；固定统计网格/展平的本轮四代验收另见02c-3，不借用无包装八代记录。服务内部请求摘要必须为64位小写十六进制，nonce为32位小写十六进制；它们不是外部请求字段，前后端不负责填写或修复。预检通过后若排队期间祖先证据变化，已受理的新Run会在执行前失败且不训练，前端仍须查询最终状态，不能把此前200/202当成功。服务信任存储被完整改写的攻击不属于该格式校验的签名保证。

失败Run与初始化登记仍须保持可读且通过重验。后端向同一算法服务提交（`{failed_job_id}`替换为失败Run，幂等键由调用方为本次恢复生成并在网络重试时保持不变）：

```http
POST /jobs/{failed_job_id}/retry
Content-Type: application/json

{
  "reason": "导入CNN检查点后失败，按原订单恢复",
  "idempotency_key": "onnx-recovery-request-001"
}
```

成功受理为HTTP202，取响应`job_id`作为新Run，然后查询：

```http
GET /jobs/{new_job_id}
GET /jobs/{new_job_id}/events
GET /jobs/{new_job_id}/stages
```

- 不提交新架构、参数或替代的初始化包；retry不是重新训练接口。相同失败Run和幂等键重放返回同一新Run。
- 成功后查看`summary.resume_source_job_id`、`summary.resumed_from_epoch`及`summary.initialization_policy=import_onnx`。本批两轮样例分别从1/2恢复，不把这些固定数字写死到正式页面。
- 前端分别展示“恢复来源、已完成轮次、当前Run状态、交付状态”；最终检查点可没有新增epoch事件，不能据此判为卡住或直接判成功，最终以Job状态和交付结果为准。
- 损坏登记在已验场景返回422、`error.code=ONNX_INITIALIZATION_INVALID`、`error.location.field=initialization_source`，不新增Run。保持原始文件和错误证据，不能换个幂等键绕过验证。
- `202`只表示retry受理，不表示完整检查点已通过数值/运行重验。本轮实际破坏同长度检查点字节后，受理仍返回202，但新Run执行时变为failed、无新增epoch事件，模型下载为409；不能把202展示为“已成功续训”。
- 即使失败Run目录中已存在部分或全部模型文件，`GET /jobs/{failed_job_id}/model`仍为409。后端不能直接从工作目录拾取文件绕过交付状态；恢复产生的新Run成功后才按正式下载接口取模型。

算法侧负责来源、检查点、恢复执行和内部Run状态；外部后端负责业务授权、关联旧/新Run和查询，前端负责状态展示。这里没有新增接口或业务存储职责。

### 主动取消不是失败恢复

后端使用既有接口，不传停止凭据或进程标识：

```http
POST /jobs/{job_id}/cancel
Content-Type: application/json

{"reason":"用户停止本次执行"}
```

返回200表示取消请求已受理或队列任务已取消，响应可能仍为`canceling`；前端必须继续查询`GET /jobs/{job_id}`直至终态，不能据200显示“节点已停止”。仅当前服务拥有的活动任务可取消；服务退出后的来源按恢复资格检查处理，不能用取消请求给旧任务补造停止证明。

`canceled`与`failed`分开处理：前者当前不支持通过`retry`续训，即使已有完整检查点或可信停止记录。`retry/validate`返回200、`eligible=false`与`JOB_NOT_RETRYABLE`，实际`retry`返回409同码，零新Run；重启服务不会改变这一规则。原生产单/幂等键重放仍指向原取消Run，不会重新执行。另建任务或显式重新训练是独立用户决策，不可由外部后端自动代替恢复。

取消不等同于删除数据。检查点保持用于诊断，已出现的最终产物按既有规则隔离、不可通过成功模型接口下载；前端不得绕过409直接读取工作目录。ONNX-02b-13真实epoch1后协作/强制取消与普通异常恢复已在thread/process双模式、Windows/Linux分别6项通过，源码身份及共享影响面结果见[计划首节](算法服务演进计划.md)；不把测试IO等待等同任意数值算子中断，也不自动开放取消来源恢复。

## 显式订单来源合同

`domain.onnx_initialization.plan_import_initialization(profile, order)` 将批准目标与不可变来源绑定至具体生产单。`service.onnx_initialization_preview.inspect_order_initialization(profile, order)` 进一步在共享单槽20秒worker中只读验证包；不会运行探针/梯度更新，不登记Run，不发布文件，完成后复核原制品。报告始终training_ready=false；算法初始化注册与订单准入已接通，见本文公共接口流程，但业务使用授权仍由外部平台负责，摘要正确不代表有权使用。

订单新增字段如下（示意占位值必须换成注册返回的完整artifact，另补name/recipe_snapshot/data_bindings等正常订单字段）：

```json
{
  "order_id": "onnx-order-001",
  "device": "cpu",
  "initialization_policy": "import_onnx",
  "initialization_source": {
    "contract": "onnx-cnn-initialization-v1",
    "node_id": "cnn",
    "normalization": "identity_preserve_source_semantics",
    "artifact": {
      "artifact_id": "oni-<服务生成的32位hex>",
      "uri": "file:///C:/algorithm-artifacts/initialization.zip",
      "kind": "model_initialization",
      "format": "zip",
      "version": "1.0",
      "checksum": "sha256:<实际64位小写摘要>",
      "metadata": {"contract_id": "onnx-cnn-initialization-v1"}
    }
  }
}
```

其余正常订单字段仍由原合同管理。profile须来自该订单冻结的recipe_snapshot。目标从单个CNNFieldEncoder节点的固定component_definition、变量顺序及空间轴提取；训练超参不混入映射目标。当前仅受控独立CNN、dropout=0、显式CPU；不接受组合、incremental或HPO。初始化摘要绑定订单ID、完整来源及目标；同订单重试身份保持，新订单不同。不是父模型微调，不继承外来优化器/RNG；失败续训使用本订单产生的检查点，而不是初始化包。

validate_initialization仅在显式import_onnx下规划来源，其它策略携带initialization_source会明确拒绝；服务层额外核对注册来源，纯领域规划不构成许可。上例是无包装合同；fixed的完整配对见前节，不仅修改normalization。节点执行已接两种统计模式与训练/恢复身份、正式runner与HTTP。现有fresh/runtime_policy行为保持不变。

## 初始化制品（内部模式）

内部预检新增可选 `initialization_output` 本地输出路径；必须同时提供 training_probe 并启用 verify_equivalence。同一有界隔离进程先完成一致性与两行一步探针，再重新映射原ONNX，打包 source.onnx、target.json、evidence.json、manifest.json 和原始权重二进制。探针更新不进入制品；没有优化器、RNG、epoch或恢复进度。普通预检默认行为不变。

无包装制品合同 `onnx-cnn-initialization-v1`、identity_preserve_source_semantics；固定统计制品为onnx-cnn-normalized-initialization-v1、fixed_source_constants。制品内部kind=import_initialization，外部ArtifactRef.kind=model_initialization；仍training_ready=false、resume_supported=false：不是已训练父模型，也不是续训检查点。受控订单正式训练及恢复已接通，续训使用该订单的原生训练检查点。

读取需要服务可信存储中固定的整包SHA256；客户端自报摘要不构成授权。64MiB、128项、仅ZIP_STORED，不将内容解压到文件系统，不使用pickle；每项校验大小/摘要，再从内嵌原ONNX用当前映射器重建，对比全部权重名称、dtype、shape和字节。映射实现身份变化需重新准入，不自动迁移。读取/构建只应在有界隔离worker中执行，不在HTTP主进程直接解析外来制品。

父进程最后复核原模型和原数据后才发布；先在目的目录写入并fsync临时文件，再硬链接到新路径，不覆盖已有文件并清理临时文件。不支持硬链接的文件系统会拒绝发布，不降级为可能覆盖或半写入的路径。尚未提供跨机器可信制品注册、授权、签名或任意上传准入。

## 当前可用与不可用

已实现内部预检入口 `dsnnml.service.onnx_import_preview.inspect_local_onnx(path, expected_sha256, target=None, verify_equivalence=False, training_probe=None)`。
输入是外部团队已经物化的本地单文件及原始字节的64位小写SHA256。默认不训练；仅明确提供training_probe并启用verify_equivalence时做下述一次性训练探针。此内部函数不下载文件、不登记订单/Run；公共接口通过注册层和生产单层分别提供登记与训练准入。

执行顺序为：有界读取并核对摘要 → 父进程拥有的临时副本 → 单槽20秒独立解析进程 → 结果和源文件摘要复核。
仅解析模式使用内存protobuf，不调用路径式ONNX加载、Runtime推理或形状推断。提供target并显式设置verify_equivalence=True时才增加下述CPU数值比较。临时副本自动清理；超时为预检失败，不生成可训练父。
这些限制不是操作系统沙箱、硬内存预留或对恶意原生库漏洞的安全保证。公开接入前仍需按部署环境确定文件可访问边界和隔离策略。

结果始终包含 `training_ready=false`。标准算子在允许清单内，只证明满足本批解析限制，不代表整个架构已获批准或梯度可用。

提供可选`target`时，独立进程继续执行受控CNN映射；不提供时保持原结构检查。target精确包含固定`component_definition`、唯一的`input_variables/output_variables`以及对应空间轴字段，不夹带训练超参、HPO或继承标记。目标JSON上限256KiB，副本摘要`mapping_request_sha256`绑定本次请求。预检结束丢弃内存权重，不保存可训练父模型。

## 已接通的CNN映射范围

映射合同`onnx-controlled-cnn-v1`对应现有`DesignedCNN`，不新增执行器或修改现有训练行为。

| 源层/语义 | 映射要求 |
|---|---|
| 输入/输出 | 单float32网格NCL/NCHW/NCDHW输入、单回归输出；批维声明一致，C/K及空间轴与目标完全一致；变量/单位语义仍由外部提供，维度吻合不证明语义 |
| Conv1d/2d/3d | 目标奇数核、stride/dilation/group均为1、same padding数值明确一致；完整权重和bias，不猜测缺失偏置或额外预处理 |
| BatchNormalization | 仅目标明确声明且源图显式存在的推理BN；epsilon=1e-5、momentum=0.9（ONNX语义）；完整scale/bias/mean/非负variance；不反推已融合BN |
| 激活/池化 | 按目标逐层Relu/Tanh；GlobalAveragePool或GlobalMaxPool；Flatten axis=1 |
| 回归头 | Gemm含bias，alpha=beta=1、transA=0；transB=0时显式转置映射，=1时原样；隐藏层及激活与目标一一对应 |
| 状态与别名 | Identity只作可追踪别名；所有节点、初始化张量、别名及目标状态必须完整使用/映射；不忽略未知分支或额外权重 |
| 训练状态 | BN批计数新建为0，未继承优化器、随机状态或原训练轮次；目标dropout须为0，不从推理图猜测训练Dropout |

“批准”指服务版本化映射规则支持该结构，不代表业务资产审批或可直接训练。融合Conv可映射到明确无BN的目标，但不能据此恢复原BN训练架构；公开注册允许无包装网格、显式fixed模式的严格四常量包装，以及明确flat布局的单个受控Reshape＋固定统计链；其它算术包装拒绝。默认模式不会自动探测并接受包装或展平。

`mapping`返回源摘要、规范目标定义、逐权重绑定及转置/新计数说明、`mapped_state_sha256`、映射实现与CNN构造/校验文件摘要、`mapping_sha256`，始终`training_ready=false`。这些摘要绑定当前转换规则和内存权重，不是持久化训练产物；只做映射时也不是数值等价证据。

## 已接通的初始数值一致性

`verify_equivalence=True`必须同时提供目标；它在原20秒隔离预检进程内重新从原字节映射，不信任外部传入权重或通过标志。原ONNX用CPUExecutionProvider、单线程、顺序执行且关闭图优化；目标CNN严格装载同一映射state_dict并eval/no_grad。整个过程没有优化器更新。

固定四组float32输入为全0、全1、[-1,1]有序斜坡、固定种子1729的[-1,1]均匀输入。动态批维分别使用1/1/1/2，固定批维仅接受1或2。每组输入/输出≤262144元素，激活估算≤64MiB，两侧总MAC估算≤5000万；这些是探针拒绝阈值，不是生产容量或OS内存保证。

每个输出必须形状一致、float32且有限。固定判据为`abs(ONNX - mapped) <= 1e-5 + 1e-4 * abs(mapped)`，不给调用方放宽容差的入口。比较前后映射模型的完整状态摘要必须一致，调用方Torch RNG通过fork保留。数值错误、非有限/错误形状、非CPU provider和预算超限分别拒绝。

`equivalence`保存原始/映射/权重身份、实现与运行版本、输入形状与字节摘要、两侧输出摘要、最大绝对/按容差缩放误差、探针计划及`equivalence_sha256`。通过字段为`initial_equivalence_status=passed`、`scope=bounded_synthetic_cpu_probes`，仍`training_ready=false`。这不是全输入域数学证明，也不验证物理变量含义、真实数据精度或梯度。组合预检的当前未完成项以顶层pending_checks为准；mapping子报告仅代表其自身阶段。

## 已接通的隔离训练探针

`training_probe`精确包含`training_data`（现有ArtifactRef）和`split="train"`。数据必须是已有`grid-supervised-v1`六数组NPZ、非空版本、明确SHA256及与目标相同的`metadata.input_variables/target_variables`顺序；本地单文件，不接受网络共享、远程URI或重定向。压缩文件和成员展开合计各≤32MiB。模型/目标/探针请求/数据均由父进程制作临时快照，完成后重新核对原模型和数据摘要。

1. 先完成原始映射和初始数值一致性；探针前重新映射并核对同一身份。
2. 只取`train_grids/train_targets`的第0、1行，固定batch=2、Adam lr=0.001、一次更新。复用有界CNN数据读取器；validation/test只做完整文件质量检查，不参与梯度、选优或统计拟合。
3. 保持原ONNX的物理输入/输出语义，不重新拟合均值、标准差或目标缩放。无包装损失为原单位MSE，fixed模式为前节明确的源统计归一化输出MSE；检查前向/损失、全部可训练参数梯度、更新后权重/Adam状态和输出均为有限值。
4. 必须观察到参数变化。`ONNX_PROBE_UPDATE_NOT_OBSERVED`表示证据不充分（例如首批已零梯度），不等于认定模型不可训练。缺梯度/非有限更新分别拒绝；不静默换样本、裁剪梯度或放宽数值条件。
5. 丢弃整个探针模型、Adam、梯度和更新状态；用未污染的初始映射state重新构建一个新模型并核对摘要。只返回JSON证据，不写.pt、可训练父、订单或Run。正式初始化必须使用最初的映射状态，不能使用探针更新。

报告`training_probe`绑定原始/映射/一致性/数据/请求/初始状态和重建状态摘要，记录实际行索引、一次更新、输入/目标字节摘要、有限梯度及损失；更新后状态仅返回摘要。`loss_before_train_mode`与`loss_after_eval_mode`模式不同，尤其BN存在时不可据此宣称损失下降；本探针不判断收敛或泛化。当前预检共用20秒期限，训练阶段另核对两行输入的保守资源范围，仍不是OS资源隔离或容量证明。

通过时`training_probe_status=passed`、`probe_updates_discarded=true`，但`training_ready=false`。一次探针通过不能跳过初始化注册与正式训练准入；这两个后续步骤已由前述接口提供，不是尚未实现。数据元信息声明相同不证明物理语义/分区独立，外部团队仍负责来源事实。

## 首版解析上限

| 项目 | 当前限制 |
|---|---|
| 原文件 | 非空、≤32MiB、无路径重定向的本地普通文件，摘要绑定实际原始字节 |
| 格式 | IR 7～10；单个标准域opset 13～17；未知protobuf字段拒绝 |
| 图 | ≤1024节点；初始化及常量张量合计≤2048；value_info≤4096；输入/输出各1～8 |
| 接口 | float32普通张量、秩1～8，仅首批维可为符号；声明元素数≤8Mi |
| 权重/常量 | float32或int64，非分段；每张量/累计声明≤32MiB，秩≤8，维度正值；存储长度准确、数值有限 |
| 算子 | 受控标准前馈清单，见源码ALLOWED_OPERATORS；不因可解析就建立训练映射 |
| 拒绝 | 外部数据（包括Constant属性内）、本地函数、训练图、控制流/嵌套图、稀疏/量化标注、重复/未定义图值、混合存储和类型不一致属性 |
| 资源 | 一个解析槽、20秒子进程期限、输出≤2MiB；不是RSS/容量保证 |

当前依赖使用项目已有ONNX 1.16.2及Python 3.8环境；没有为导入安装或升级依赖。
上限是本批明确范围，后续批准更多结构时需同步版本、检查和验收，不绕过安全检查。

## 身份与状态

- `source_sha256/source_size_bytes`：原ONNX字节，包含元信息；原文件改变须重新检查。
- `graph_sha256`：当前解析器确定性序列化主图的摘要，包含图和权重，不是跨版本语义等价标识，也不是映射摘要。
- `parser_identity`：解析实现文件摘要、ONNX/NumPy/protobuf版本。
- `inputs/outputs/operators/tensors`：有界结构清单。张量只返回名称、类型、形状、大小和序列化摘要，不返回权重数组。
- `structural_status=verified`：仅结构检查通过。
- `pending_checks`：批准架构映射、映射身份、初始等价、隔离训练探针、丢弃探针更新、最终训练准入。

后续必须分别绑定原文件身份、版本化映射规则/目标组件定义、转换产物身份、数据与探针报告身份。不能用解析摘要、勾选全部清单或原型操作代替这些证据。

失败使用稳定原因码和中文说明，包括ONNX_BYTE_LIMIT、ONNX_EXTERNAL_DATA_FORBIDDEN、ONNX_GRAPH_INVALID、ONNX_SOURCE_CHANGED、ONNX_PARSER_TIMEOUT等；注册HTTP已映射，不回显底层本地路径或原生库异常。

## 实施范围与剩余项

1. ONNX-01b：原始CNN映射与隔离预检已接。01d/01e新增常量包装映射、隔离和固定统计制品，02c-1接内部运行，02c-2接网格公共合同。01f-1～4a完成限定flat输入内部链；4b接显式公共布局选择及专用订单合同，公开全链路验收见计划。02c-3a固定统计四代节点交付恢复、3b二维服务单次/连续退出已验；下一02c-4新候选包内，再推进完整版本。其它架构、融合前状态、宿主断电/跨主机/GPU仍待，不做任意算子转换，不拿无包装结果替代。
2. ONNX-01c：固定有界CPU初始一致性已接；01d内部扩展为固定统计包装比较。真实业务域和单位语义仍需数据方确认，不声称全域等价。
3. ONNX-02a：原始CNN的一次性CPU探针已接；01e新增固定源统计、明确归一化损失及丢弃重建。两类合同不混用，探针不等于训练许可。
4. ONNX-02b：初始化制品、算法HTTP Schema、订单/Run、重新检查、三维度CPU训练/评估/导出及失败续训已接。02b-8发现的Linux旧节点存活及停止资格缺口已在02b-9修复；Windows/Linux单次和连续两次服务退出、四代及八代交付恢复、来源拒绝、全祖先停止核验及排队后复查均已有对应专项证据。02b-11另修内部凭据格式检查。旧失败报告保留，但不再列为待修P0；包内验收与源码验收范围分别见计划。宿主退出/断电、外部终止信号的完整矩阵、跨主机迁移、任意深度及完整版本/业务验收仍未完成。外部任意ONNX训练仍不支持。

外部后端负责文件物化、对象存储和业务版本/权限；前端展示分阶段状态与中文原因，不能把结构通过展示为“可训练”。本仓库负责上述解析、映射、验证、执行与算法内部状态，不接管外部业务系统。

## 历史实际证据（02b-8及此前；当前结果见计划首节）

02b-8：三种维度各前三代交付失败、第四代成功；各代沿用同订单与直接来源，只有根Run有epoch1/2，之后无新增epoch事件；全部祖先证据/部分产物不变，下载模型张量等同连续训练。Conv2d最近来源被同长度篡改时，第四代失败而非退回更早完整祖先。两端各4项通过。服务退出Windows默认两项通过；Linux默认两项失败，显式启用节点退出联动的thread对照一项通过。这不是整个资格修复完成；精确日志、耗时、源码和失败回执见计划。生产实现未修改，测试自建进程已清理，未运行重叠恢复，未安装部署。

02b-7（2026-10-29）：新增`tests/service/test_onnx_import_hard_exit.py`，先验四窗口×三维度及Conv2d两项同长度篡改拒绝，Windows14通过/554.14秒、Linux14通过/419.65秒；随后增加回执前退出窗口，独立选择三维度，Windows3通过/153.01秒、Linux3通过/113.71秒，后批各14项未选中而非失败/平台跳过。两批均exit0，不能将前批报告重绑为后批源码或全版本证明。运行证据、源码身份和文档检查见[演进计划](算法服务演进计划.md)。未修改生产代码，不安装/部署/升级锁，含FMU离线包继续暂缓。

02b-6（2026-10-29）：`tests/service/test_onnx_import_order.py`两端各8项通过（Windows234.61秒、Ubuntu WSL187.62秒、均exit0），覆盖三种空间维度×两种失败窗口以及两项来源拒绝。使用既有Python3.8.10环境，未安装/部署/升级依赖，不运行GPU。两端精确日志/XML/摘要和下一步见[演进计划](算法服务演进计划.md)首节。以下为历史专项，不能相加声称全版本通过。

02a初17项9.11秒通过，每次仅一次两行CPU更新：三维度及有/无BN、初始状态重建/RNG保护、test标签改变不影响更新、坏用途/身份前置拒绝、无更新/缺梯度/非有限拒绝及真实隔离探针。补数据在子进程后变化与显式模式门禁，并联合既有预检回归的最终结果见CODEX_RECONCILIATION。没有把探针结果写成正式父模型。

01c初15 passed/4.92秒；补非默认BN统计/明确计数重建、固定批和最大池化后，与映射/结构/隔离预检联合95 passed/23.91秒。运行了真实CPU ONNXRuntime前向对比，没有训练；错误输出/provider测试使用注入，不是GPU运行。下一步ONNX-02a训练探针及丢弃权重，不得因为初始一致就开放正式训练。

01b首轮25项权重映射通过2.78秒；接隔离映射后连同结构/隔离解析共74 passed/19.72秒。覆盖1/2/3维及有/无显式BN，目标权重逐张量一致、RNG/输入不变和错误层序/属性/接口拒绝。追加Gemm转置和BN异常专项结果见CODEX_RECONCILIATION。以上未运行ONNXRuntime对比、训练或产物发布，不能称已可导入训练。

01a历史45项专项通过：合成protobuf负向边界、真实独立解析进程、摘要变化/忙/超时和异常退出处理，以及现有CNNFieldEncoder未经训练的最小CPU导出文件可解析。
其中超时和异常退出为测试注入，不是压力或完整隔离安全验收；CNN导出仅构造网络，不训练、不证明转换等价。
原交接ZIP在原Downloads路径已不存在，本批依据仓库回流手册/对照与演进计划实施，不声称重新读取了缺失包内scope matrix。
