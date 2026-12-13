# SAC 离线模拟最小样例

**2026-12-13 本地文件**：预置普通训练可用 `python -B -m scripts.verify_minimal_sac_simulation_dataset --device cuda:0`，本机已通过。仅限普通运行策略；显式 fresh/retrain、完整步恢复及自定义 SAC 仍为 CPU。单独的[线性对照基准](../../benchmark/sac-linear/README.md)须明确指定初始化策略。下方 S3 说明不扩展到 GPU。

## S3 / MinIO 输入（2026-11-24）

预置SAC的本样例已通过Windows/Linux及隔离MinIO验收。维护者须先批准固定对象版本、SHA-256和大小，并prepare/check私有副本；将生产单`data_bindings["model.environment"]`改为批准的S3引用，保留`format: npz`和`metadata.contract_id: offline-control-v1`，设置CPU、fresh、ONNX及独立幂等键。HTTP不传存储密钥，也不临时下载数据。

先调用`POST /production-orders/validate`检查`valid/submission_ready`，再提交`POST /production-orders`并轮询`GET /jobs/{job_id}`；成功后通过`/model`下载策略。失败来源仅通过`/retry`按完整episode严格恢复；新训练请显式`/retrain`的fresh。完整请求及来源权限、恢复说明见[S3接入指南](../../design/S3生产输入接入指南.md)。

本轮新S3验收最多2回合×4步，静态样例仍为3回合×8步，未改数据字节。不是模型效果、真实设备或生产策略批准；自定义SAC的S3输入尚未开放。以下旧“本次未训练”为2026-10-24的数据整理记录，不覆盖本轮新增验收。

2026-10-24：优先使用[统一准备入口](../README.md)生成服务主机可读取的请求，原数据保持不变。静态请求为CPU、3回合、每回合8步；本次数据整理只做其合同/图/HTTP预检，没有重新运行SAC训练。生成器可能覆盖同名文件，验证器会执行模拟训练；GPU/真实设备不属于本次验收。

```powershell
# 仅生成到尚不存在的新目录；不要写回仓库sample_data。
& .\.venv38\Scripts\python.exe -B scripts\generate_evolution_datasets.py sac --output-dir .artifact-work\sac-generated-01
# 独立CPU冒烟：自行生成临时数据、启动回环HTTP并执行训练，结束清理自有临时目录。
& .\.venv38\Scripts\python.exe -B scripts\verify_minimal_sac_simulation_dataset.py --device cpu
```

验证器不读取上一步生成目录，且没有`--jobs-dir`保留参数；需要保留任务证据时，应使用统一准备器的新请求，通过维护者提供的持久任务服务预检/提交/轮询。FMU暂缓，不把脚本中的可选能力当作当前交付许可；GPU也不能沿用本节CPU证据。

契约 `offline-control-v1`：A=(1,1)、B=(1,1)，训练/验证/测试各两个互不重复初态。
服务在该离散线性模拟器中交互学习；不是历史轨迹离线强化学习，也不连接真实设备。
验证初态选优，测试初态只作最终评价。交付确定性 actor ONNX，不自动发布策略。
生成的生产单包含本机 URI 和 SHA-256，换机器须重新生成；不据此承诺真实控制安全。
