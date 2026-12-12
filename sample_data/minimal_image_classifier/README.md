# ResNet18 合成图像样例

这是程序生成的整数图案，不是真实 CIFAR 图片，不含下载数据或训练权重。
只用于数据、API 和交付链路联调；分类准确率没有业务含义。现有 `cifar100-train-subset-v1` 文件合同固定要求 1,000 行，因此本样例不缩减合同规定的行数。

## 数据与限制

`images.npz` 包含四个数组：

| 数组 | 类型及形状 | 含义 |
|---|---|---|
| images | uint8 `[1000,3,32,32]` | 合成RGB图案，NCHW，像素0～255 |
| labels | int64 `[1000]` | 合成类别0～99，每类10行 |
| source_indices | int32 `[1000]` | 合成行槽位0～999，不证明任何官方图片来源 |
| split | uint8 `[1000]` | 0训练、1验证、2留出；每类8/1/1，总计800/100/100 |

请求元数据明确 `synthetic:true`、`source_provenance_verified:false`。
不得改称官方训练子集；真实基准另见[benchmark](../../benchmark/cifar100/README.md)。
组件固定为 `ResNet18ImageClassifier`，不是 `CNNFieldEncoder`；仅Linux、显式CPU、fresh、本地文件、ONNX。样例使用1个epoch、batch_size=32、lr=0.01、seed=31。不支持GPU、S3输入、架构修改、父权重或失败retry；预检通过也不代表模型已经训练。

## 准备与调用

在匹配项目环境的Python3.8.20中，先使用已有准备器生成全新的目录，不直接提交仓库中的旧机器URI：

```bash
python -B -m scripts.prepare_sample_data --output-dir /srv/dsnnml/samples-new
```

服务必须能读取这个目录；容器使用容器内可见路径生成请求。Windows可准备或检查文件，但图像训练服务必须运行在Linux。准备器不训练、不联网、不打包。

生成目录下的 `minimal_image_classifier/production_order.json` 为完整请求；数据检查请求是同目录的 `dataset-validation.production_order.image.training_data.json`，其中 `parameters` 必须为空，不填epochs等训练参数。

```bash
BASE_URL=http://127.0.0.1:8000
ORDER=/srv/dsnnml/samples-new/minimal_image_classifier/production_order.json
curl -sS -X POST "$BASE_URL/production-orders/validate" \
  -H 'Content-Type: application/json' --data-binary "@$ORDER"
```

只有确认 `valid:true` 且 `submission_ready:true`，且确实要运行训练时，才将同一文件POST到 `/production-orders`。该操作会创建真实Run并训练；本目录的存在不授权自动执行。获得job_id后查询 `GET /jobs/{job_id}`，成功后下载 `/card`、`/model`。失败保留数据与产物，不通过retry或自动fresh绕过限制。

ONNX输入为uint8 `[batch,3,32,32]`，内部执行除255；输出为float32 `[batch,100]` logits，不是概率。模型卡使用Top-1/Top-5及逐类计数，不使用回归RMSE。

需要重新生成原始合成文件时，可运行 `python -B -m scripts.generate_image_sample --output-dir <新目录>`；已有目录会拒绝覆盖。旧离线两包及MinIO快照未包含本次新增样例，不回写或重新打包。

## 当前验收范围（2026-11-29）

本样例已用Linux Python3.8.20完成1epoch CPU训练及现有生产API验收：预检、幂等提交、任务查询、模型卡、模型下载；下载的ONNX通过batch=1/2/4与单条推理对照，100行留出集Top-1/Top-5和逐类计数独立重算一致。测试入口为`tests/deployment/test_image_sample_cpu.py`，会创建独立真实Run并训练，不是只读检查。

合成图案本次Top-1=0.01、Top-5=0.05，仅作链路核对，不能作为真实图片效果或上线验收。PyTorch/ONNX对照由现有执行器在交付前完成；外部测试独立复算下载ONNX，没有再次加载或训练权重。GPU、S3、失败恢复和生产许可未扩展；证据见[本批记录](../../design/阶段收敛与Git审查清单-20261128.md#p0-2d-10合成图像实际交付2026-11-29)。

下载补充（D-11）：若模型文件缺失、大小/摘要不符或完成回执损坏，`GET /jobs/{job_id}/model`返回409 `JOB_ARTIFACTS_INVALID`，且`retryable:false`；前后端应展示错误并联系维护者，不自动重训。非对象回执原先可能触发500，本批已补类型拒绝。此补验使用临时占位文件，不修改上述已训练Run，也不是新增数值模型验收。
