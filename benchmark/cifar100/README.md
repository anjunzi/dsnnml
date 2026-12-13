# CIFAR-100 · ResNet-18 分类小样本

**验收环境**：当前源码限 Linux，HTTP 支持 CPU 和单卡 CUDA 训练及独立 fresh 重训，没有续训检查点。交付前 ONNX 回读仍用 CPU。下载后可用[独立 CUDA SDK](../../dsnnml/inference/README.md)验证推理；该专项使用合成图像，不能代替下方真实子集精度结果。下方 `scripts.verify_cifar100_production` 还需开发验收依赖 `jsonschema` 核对模型卡，建议使用已准备的 Linux Python 3.8 测试环境（见仓库 requirements-py38.txt）。0.1.17 精简交付镜像未包含此测试库；脚本缺包不表示算法执行失败，勿跳过 Schema 校验或在生产容器临时安装。

只从[官方 CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)的 `train.bin` 按文件顺序选每个细类前 10 张，共 1,000 张；官方测试集不参与。只保留整数像素、细类 ID、官方训练行号和本地切分。每类 8 张训练、1 张验证、1 张冒烟留出；后两者不代表官方测试结果。

```powershell
.\.venv38\Scripts\python.exe -B -m scripts.prepare_cifar100_subset --output benchmark/cifar100/prepared-new
```

下载采用有界流式读取，取够即关闭，不写完整归档；本次服务端压缩流实际读取 5,294,080 字节。子集 [来源与样本说明](../../design/模型效果基准落地.md)记录了使用边界；在本机 `prepared-1000/` 保存 NPZ 和摘要清单。数据不随仓库或服务镜像分发。

本地一轮训练与 ONNX 验证入口（建议使用既有 Linux Python 3.8）：

```bash
python -B -m scripts.run_resnet18_cifar100_smoke \
  --data benchmark/cifar100/prepared-1000/cifar100_train_1000.npz \
  --output benchmark/cifar100/runs/resnet18-cpu-new
```

分类网络使用 32×32 RGB 的 `3×3` 步长 1 输入层，不首层池化、不改 `CNNFieldEncoder`。ONNX 接口为 `uint8[batch,3,32,32]` → `float32[batch,100]`，内部除以 255，第 `i` 列为官方细类 ID `i` 的 logit。已接入既有生产订单、状态和下载端点，范围仅为下述基准链路。

2026-11-28 已在真实 1,000 张子集上完成一轮 Linux CPU 训练、ONNX 格式校验和 batch=1/2/4 数值对照。`runs/resnet18-cpu-20261128/smoke_report.json` 保留结果；Top-1 为 2%、Top-5 为 9%，仅是 100 张本地冒烟留出结果，不是精度验收。子集 2,805,498 字节，ONNX 44,870,769 字节。

## 仅验证集候选比较

```bash
python -B -m scripts.run_cifar100_validation \
  --data benchmark/cifar100/prepared-1000/cifar100_train_1000.npz \
  --output benchmark/cifar100/prepared-validation-new
```

本地 CPU 基准复用现有 ResNet-18 与固定 SHA-256 的千张子集。800 张训练、100 张验证；已查看的 100 张冒烟留出不参加训练、排序或推理，也不下载官方测试集。冻住 `0.003`、`0.01` 两个学习率，各两轮、同初始种子/随机顺序、相同 SGD 动量。仅按验证交叉熵选轮与候选；轮次平手取早、候选平手按 ID。Top-1/Top-5 只是验证观察。只导出胜出 ONNX，核对 batch 1/2/4 和全验证集交叉熵。此入口不提交 HTTP 订单，不修改算法服务，也不替代将来的独立精度验收。

2026-12-03 Ubuntu Python 3.8.20 结果：学习率 `0.003`／`0.01` 的最佳验证交叉熵分别为 `4.38532`／`4.50690`，均在第 2 轮。冻住 `0.003` 第 2 轮模型；下载范围未扩大，导出的 ONNX 验证 Top-1/Top-5 为 `5%/18%`，不是独立精度。证据及模型在 `prepared-validation-20261203/selection_report.json` 和 `selected.onnx`；Windows 定向 13 项通过。正式精度复验需先确认额外评估数据范围，不用既有冒烟留出回调候选。

## HTTP 只读文件预检

`GET /capabilities/dataset-contracts` 查看 `cifar100-train-subset-v1`，随后调用 `POST /datasets/validate`。以下 URI 是容器示例，须替换为算法进程可见的实际文件路径；数据不随说明分发：

```json
{
  "contract_id": "cifar100-train-subset-v1",
  "artifact": {
    "artifact_id": "cifar100-official-train-1000-v1",
    "uri": "file:///data/cifar100_train_1000.npz",
    "format": "npz",
    "kind": "dataset",
    "version": "v1-576e96e0a02c151c",
    "checksum": "sha256:576e96e0a02c151ce0a900abf46a48092ea9608a0fb2d35d1860f8238df66d1c",
    "metadata": {"contract_id": "cifar100-train-subset-v1"}
  }
}
```

该接口校验摘要和 4 MiB 上限，以及精确的四个 NPY 成员、像素布局、细类 ID、互不重复的训练行号和每类 8/1/1 切分。请求不携带训练参数。`valid:true` 仅表示当前文件满足合同；`source_provenance_verified:false`、`production_training_supported:false` 会明确显示，不创建任务或改写数据。

## HTTP 训练与下载（Linux CPU 或单卡 CUDA）

当前源码另验单卡：在下方命令追加 `--device cuda:0`，同时换一个新的 `--workspace`。2026-12-13 本机 CUDA Run `9fe5ef90af45`：800/100/100 切分，一轮训练，模型卡、下载摘要和 ONNX CPU 批量 1/2/4 对照通过。留出 Top-1 2%、Top-5 7%，非官方测试集或精度门槛。该能力不在封存 20261213.2 内。

1. 后端查看 `GET /capabilities/components`，选择独立 `ResNet18ImageClassifier`，不使用网格 CNN。单节点 `staged`，输入口 `training_data`，产物出口 `predictions`（其中 ONNX 张量名为 `logits`）。
2. 使用 `POST /production-orders/validate` 预检，再将同一订单提交 `POST /production-orders`。使用 `device:"cpu"` 或服务可见的 `device:"cuda:0"`，要求 `initialization_policy:"fresh"`、`requested_delivery_format:"onnx"`、两项 `delivery_options` 都为 `false`。输入 URI 必须是服务可读的 Linux 本地文件，绑定到 `image.training_data`；使用上节的固定版本、SHA-256 和合同元数据。
3. 轮询 `GET /jobs/{job_id}`；仅成功后取 `/jobs/{job_id}/card` 和 `/jobs/{job_id}/model`。前端按分类卡显示 Top-1、Top-5 和逐类正确数，不使用回归 RMSE。验收命令会自动核对同键重投、模型卡 Schema、下载摘要和 ONNX 批量对照：

```bash
python -B -m scripts.verify_cifar100_production \
  --data benchmark/cifar100/prepared-1000/cifar100_train_1000.npz \
  --workspace benchmark/cifar100/runs/resnet18-http-new
```

完整订单字段见命令的 [`order_for`](../../scripts/verify_cifar100_production.py)；逐层形状可用 [`POST /model-architectures/infer-shapes` 请求样例](../../examples/api_integration/resnet18_model_shape_request.json)。分类结构固定，`parameters` 只有 `epochs`、`batch_size`、`lr`、`seed`。留出仅用于选优完成后的冒烟评估，不用于调参。未开放 Windows 训练、对象存储、自定义架构、失败重试或父权重继承；不举证目标环境部署或生产精度资格。

Ubuntu WSL / Python 3.8.20 验收 Run `6365b5275397`（`runs/resnet18-http-20261128-d/http_acceptance.json`）通过整单与 Shape 预检、CPU 单轮、同键重投、卡契约和下载摘要；ONNX 对照批量 1、2、4。留出 Top-1 2%、Top-5 9% 只说明完整链路可运行，没有据此修改训练配置。下方 D-02/D-02B 和独立执行器是历史记录，不能用其未开放状态覆盖本节。

同轮最终 Ubuntu Python 3.8 回归：图像准入、失败不重试、Shape、接口快照、文件合同及前端资料共 **131 项通过**。数据预检、整单预检和提交均有实际读取上限回归；模拟失败不创建后继 Run。不转作 Windows 训练、GPU、对象存储或精度验收。

本次真实子集预检通过：`evidence/dataset-preflight-request-linux.json` 与 `evidence/dataset-preflight-report-linux.json` 是实际请求／报告，源 NPZ 摘要不变。Linux 58 项定向回归通过，涵盖拒绝错误摘要、缺版本、重复行号、错误切分、对象类型、额外成员、错误形状及混入训练参数。首次 HTTP 枚举遗漏产生的 422 回归记录保留；同步 HTTP/OpenAPI 和文件合同后通过。Windows 正常 HTTP 数值路径未获验收，不转授 Linux 结果。

## 独立执行器与分类模型卡

在 Linux Python 3.8 的项目环境执行下列命令，使用已有千张数据、一轮 CPU、独立工作进程；工作目录必须不存在，超时上限 120 秒。不启动公开 HTTP 服务：

```bash
python -B -m scripts.verify_cifar100_executor \
  --data benchmark/cifar100/prepared-1000/cifar100_train_1000.npz \
  --workspace benchmark/cifar100/runs/resnet18-executor-new
```

执行器只支持 `fresh`。可用训练参数为 `epochs` 1～6（默认 1）、`batch_size` 4～64（默认 32）、`lr` 0.00001～0.1（默认 0.01）、`seed` 0～2147483647（默认 31）。用 800 张训练、100 张验证的交叉熵选最佳轮次；最后才用另外 100 张对已导出 ONNX 计算 Top-1、Top-5 和每类命中数。并列分类分数按细类 ID 升序决胜，不读取官方测试集。

`image_delivery/model.onnx` 和 `image_delivery/card.json` 是同批交付。模型卡对照[独立 Schema](../../contracts/image-classifier-model-card-v1.schema.json)，记录输入字节摘要、选轮依据、逐类指标、输入输出顺序及 ONNX 摘要；不外发本地文件路径，不用回归指标凑字段。未生成训练检查点，不支持续训，不授生产资格。

真实子集的执行器回执保存在 `runs/resnet18-executor-20261128/executor_acceptance.json`：Linux CPU 单轮通过，ONNX batch=1/2/4 和 PyTorch 一致，交付摘要与上次本地冒烟的 ONNX 相同。100 张冒烟留出 Top-1 2%、Top-5 9%，不是精度门槛。下一阶段才通过现有生产订单、状态和可下载模型卡接口验收，不扩 GPU、MinIO 或恢复。

本片定向回归：Linux 22 项通过（含第一次优化器更新前取消、文件预检与既有公开 API 快照）；Windows 10 项通过，Linux 专用实算取消 1 项跳过。已交付目录拒绝覆盖，不根据目录或 ONNX 的存在推断训练可恢复。文档索引 365 项零错误。

### 2026-11-28 D-02增量核对

修复文件预检在大小门禁前由路径解析完整读取一次的缺口；现在只读取最多4 MiB＋1字节，超限立即拒绝，校验摘要和解析使用同一受限字节副本。版本、成员、形状及切分要求不变。Linux新超限用例先失败后通过；最终30项定向检查含图像HTTP、合同和基准准备，Windows纯准备9通过/1项Linux-only跳过。不重复真实CIFAR训练，不把旧58项转记当前源码验收。能力目录和生产预检/提交已明确验证：文件有效也不会开放`ResNet18ImageClassifier`生产训练，不能用该合同替代`CNNFieldEncoder`数据。

后续D-02B已单独复现并修复`run_resnet18_cifar100_smoke`的二次读取窗口：原文件摘要计算后被替换时，旧逻辑会用新内容通过校验；现一次读取、对同一字节快照求摘要并解析，训练数组和报告身份一致。保持原来源行号小于5000、每类8/1/1及训练设置；不把该工具当作服务端4 MiB有界预检。

命令入口的7个合成输入用例在Windows/Linux分别通过；均在创建训练输出前截停，未执行优化器更新、ONNX导出或真实数据训练。Linux另含准备和两样本梯度回归共18项通过，不叠加成新模型精度证明。原始红灯及旧真实结果保留，分类生产执行器和HTTP训练仍未接入。详见[D-02B审查与证据](../../design/阶段收敛与Git审查清单-20261128.md#p0-2补充d-02b基准脚本固定输入快照2026-11-28)。
