# CNN TPE 完整架构候选最小样例

用途：给外部前后端验证预检、提交、查询、模型卡和ONNX下载，不证明业务精度或搜索收益。算法服务默认不启用TPE提交，维护者必须批准数据目录并显式启用；本仓库不实现业务数据库或正式页面。

## 生成

在仓库根目录、已配置项目依赖的Python 3.8环境执行：

```powershell
python -m scripts.generate_cnn_tpe_architecture_samples --dimension 2 --output-dir .artifact-work/tpe-architecture-startup
python -m scripts.generate_cnn_tpe_architecture_samples --dimension 2 --adaptive --output-dir .artifact-work/tpe-architecture-adaptive
```

`--dimension`也支持1和3。必须使用不存在的新目录，生成器拒绝覆盖。只生成数据和请求并做完整订单编译，不训练、不提交任务。样例数据train/validation/test为9/5/5条，2输入通道、2输出变量，模型包含BatchNorm和Dropout。

| 模式 | 完整定义候选数 | 启动候选数 | 最多训练候选数 | 每候选epoch | 建议额度 |
|---|---:|---:|---:|---:|---:|
| 默认 | 2 | 2 | 2 | 1 | 64 |
| `--adaptive` | 16 | 2 | 3 | 1 | 64 |

自适应模式用于检查启动期之后第三个不同架构，而不是增加16次训练。重复建议也消耗建议额度；TPE不保证遍历候选，也不保证其他数据或种子在64次内完成。早期8定义样例曾合法耗尽额度，不能用随机补齐或把失败改为成功规避。

## 文件和接入顺序

1. `grid_supervised.npz`：符合grid-supervised-v1的合成网格数据。
2. `preflight.json`：原样POST到 `/cnn/tpe/preflight/configuration`，然后 `/cnn/tpe/preflight/data`。均包装为order，不会登记Run。
3. `submit.json`：确认维护者允许后，原样POST到 `/cnn/tpe/orders`，此步才启动训练。稳定order_id/idempotency_key用于原请求重放。
4. 查询 `/jobs/{id}`，成功后读取 `/jobs/{id}/card` 和 `/jobs/{id}/model`。卡片extra.component_definition才是实际选中完整定义，不能默认等于基准定义。
5. 若任务失败，仅向 `/cnn/tpe/jobs/{id}/retry` 提交新的稳定恢复幂等键和原因，不修改候选、种子或预算。数据/参数变更需创建新订单。

`order.json`是不含提交幂等键的冻结订单，可供审阅和构建预检包装。完整候选列表位于节点parameters.hpo.search_space.component_definition；每项含独立身份/版本/摘要，不要只发送ID或哈希。基准定义也被显式列为第一个候选。

所有URI和SHA256由本机实际文件生成。跨机器或换目录应重新生成，并为独立试验更换order_id和提交幂等键；不得修改NPZ后保留旧摘要，也不得把请求中的本机路径直接发往无法访问它的远端服务。正式平台应负责物化数据到算法服务批准目录。

更完整的字段边界、维护者开关和验收范围见[接入指南](../../design/CNN自定义架构HPO接入指南.md)及[当前交付基线](../../design/项目当前状态与交付基线.md)。本目录的启动/自适应二维生成包只供本机示例，跨机器请重新生成。
