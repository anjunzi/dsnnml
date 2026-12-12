# TransformerAnomalyDetector 最小全链路数据

2026-11-24 S3限定接入已验：原四数组NPZ及其摘要不变，模板本就带`metadata.contract_id:"window-anomaly-v1"`。维护者登记并提前准备后，将`detector.training_data.uri`换成获批固定versionId的S3对象，保持完整引用一致，设CPU/ONNX、`initialization_policy:"fresh"`和独立幂等键；先检查预检`valid/submission_ready`再提交。S3 retry只接受指定有效检查点，损坏/缺失/撤权不静默从头训练；明确重训用原retrain接口。普通本地策略保持原样，不能把此限定结果推广至自定义/候选/搜索或生产环境。详见[调用与证据](../../design/S3生产输入接入指南.md)。

2026-10-24：先用[统一准备入口](../README.md)生成当前本机请求并重新预检；原四数组数据不变。带独立选优验证集的[五数组搜索样例](../minimal_anomaly_search/README.md)另设目录，不能拿校准/测试窗口充当搜索验证集。以下生成器可能覆盖同名文件，verify脚本会训练。

本目录验证 `window-anomaly-v1` 数据契约和 `transformer-anomaly-v1` 单节点配方：
读取独立窗口 → 正常数据重构训练 → 正常校准窗口确定阈值 → 带标签测试 → 模型卡与 ONNX 交付。

它用于离线双向窗口异常检测。一个完整窗口是一次输入；合成数据上的链路通过和指标不能作为
工程精度、实际误报率或因果实时检测能力的证明。

0.1.3 无需改变本目录数据文件。服务已支持完整 epoch 续训与 NPZ 分批读取，详细状态字段和
临时磁盘要求见 [接入指南](../../design/Transformer异常检测接入指南.md)。失败 retry 与取消后
新建生产单的语义不同；样例冒烟只验证成功链路，故障恢复另由自动化回归覆盖。随样例保存的
预检报告是生成时快照，正式联调请使用当前服务和实际配方参数重新预检。

## 文件和规模

| 文件 | 用途 |
|---|---|
| `anomaly_windows_minimal.npz` | 16 个正常训练窗口、8 个正常校准窗口、8 个测试窗口 |
| `dataset_manifest.json` | 实际形状、dtype、摘要、生成方法、时间和变量单位 |
| `validation_report.json` | 已执行的结构预检报告，保留无法验证业务语义的告警 |
| `production_order.local.json` | 参考生产单，含生成位置URI和SHA-256；须先在服务可读位置物化并重新预检 |

每个窗口为 `(8,3)`：8 个时间步、3 个传感器，顺序为 `sensor_1/sensor_2/sensor_3`；
时间步长为 0.1 秒，传感器值使用无量纲合成单位 `1`。NPZ 四个必需成员为：

- `train_windows=(16,8,3)`：只用于拟合归一化和模型参数；
- `calibration_windows=(8,8,3)`：全部正常，只用于校准异常阈值；
- `test_windows=(8,8,3)`：只用于最终评估；
- `test_labels=(8,)`：4 个正常标签 `0`、4 个异常标签 `1`，逐窗口对应。

各组窗口独立生成，不共享原始采样点。异常通过向测试窗口的一个传感器注入短时突增构造。
训练仅运行 2 个 epoch；校准集很小，不能据此估计实际业务误报率。

## 生成和预检

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_anomaly_dataset.py --output-dir .artifact-work\anomaly-generated-01
```

生成器会同时执行真实文件预检并写入 `validation_report.json`。部署位置变化后应重新生成
生产单，或由外部后端将制品物化后更新运行时 URI，并保留内容摘要。

对接 `POST /datasets/validate` 时传 `contract_id=window-anomaly-v1`、生产单中的 ArtifactRef，
以及实际节点的 `seq_len` 和 `sensor_variables`。缺少这两项时可以只做数据质量预检，但响应
会明确提示适配检查缺失。完整结构预检通过也始终保留 `DATASET_ANOMALY_SEMANTICS_UNVERIFIED`：
算法只能检查数组，正常性、单位、来源和跨切分无泄漏必须由数据所有者确认。

## 提交生产

本地快速验证（下列三种方式任选一种，不要依次运行；均会实际训练，GPU另行验收）：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_anomaly_dataset.py --request .artifact-work\anomaly-generated-01\production_order.local.json
& .\.venv38\Scripts\python.exe scripts\verify_minimal_anomaly_dataset.py --request .artifact-work\anomaly-generated-01\production_order.local.json --transport http
& .\.venv38\Scripts\python.exe scripts\verify_minimal_anomaly_dataset.py --request .artifact-work\anomaly-generated-01\production_order.local.json --transport http --device cuda:0
```

默认模式调用 API handler；`http` 模式自动启动独立回环 HTTP 服务，经真实 TCP 验证并关闭
本次进程树。它不访问已有生产服务。省略 `--jobs-dir` 会清理临时任务目录；显式传入该参数
会保留生成结果。仍需本机安装服务依赖、可用设备及可读取的样例 NPZ。

已有服务联调时，将准备目录中的完整`production_order.local.json`先交`POST /production-orders/validate`，同时检查`valid=true`与`submission_ready=true`；确认执行后再提交给 `POST /production-orders`，轮询 `GET /jobs/{id}`，
到达 `succeeded/failed/canceled` 后停止。成功后读取 `/jobs/{id}/card` 和 `/jobs/{id}/model`。
模型卡和 ONNX 元数据记录实际输入、输出、归一化和校准阈值；本样例不设工程验收门槛。
