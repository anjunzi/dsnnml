# 独立降维与 ROM 最小全链路测试数据组

## S3输入：独立POD、DMD及ROM（2026-11-24）

P2-C3d2b：新ROM的rom.pt保存`projection.contract_id: rom-projection-v1`及实际左右变换（float64），report.json记录实际形状；严格retry现只复用完整可验证的原阶段，不重新降阶。先调用`POST /jobs/{job_id}/retry/validate`，再向retry提交`{"idempotency_key":"rom-stage-retry-001"}`；202后轮询新任务，成功summary为completed_stage_only，bundle保持原字节。缺投影旧包、损坏状态、来源或停止凭据不足拒绝，不补造。三代恢复须逐代证据及实际返回凭据，不代表任意服务退出资格。

Krylov/平衡截断使用下表两份ROM请求，保持`metadata.contract_id: continuous-lti-v1`，将`reducer.lti_system`替换为维护者批准并准备好的固定S3引用；CPU/fresh/bundle及原参数保持。NPZ原字节未改，A/B/C/D须有限、形状相容、连续系统稳定且D=0；Krylov仅单输入，提前耗尽时记录实际阶数；平衡截断可多输入输出。沿生产预检→提交→任务查询→bundle下载，ZIP仍含manifest.json、rom.pt、rom_matrices.npz、report.json，没有epochs。ROM_RECOVERY_NOT_READY（409）说明原阶段/数值/投影等未通过；RECOVERY_STOP_UNVERIFIED说明停止/祖先证据不足；前端不要自动fresh。用户明确从头降阶才通过retrain/fresh创建独立订单。各平台与真实MinIO/HTTP证据见[S3指南](../../design/S3生产输入接入指南.md)。

DMD支持S3新拟合、显式fresh和完整阶段严格retry，使用`production_order.dmd.local.json`；保持`dt: 0.1`、变量顺序和`field-snapshots-v1`合同，替换为维护者批准的固定对象版本引用并先准备私有副本。调用顺序与下方POD相同，均交付bundle而非ONNX；DMD报告另含频率与增长率。失败后先retry/validate再retry，独立核验复数模态、dt与报告，来源缺失/损坏即DMD_RECOVERY_NOT_READY，不重新拟合。连续交付失败的三代恢复须DMD专属纯复用返回及全祖先证据通过，不复用POD凭据，不承诺任意服务退出。原Parquet及拟合参数不变。专用POD投影/辨识已另有独立S3合同与阶段恢复范围，见[S3指南](../../design/S3生产输入接入指南.md)；不能套用本目录PODReducer的引用或恢复资格。

`production_order.pod.local.json`已补`metadata.contract_id: field-snapshots-v1`并使用新幂等键；Parquet字节、原12×4数据及参数不变。请先用统一准备器生成当前主机请求，或保留完整ArtifactRef、把`reducer.snapshots`绑定改成维护者批准的固定S3对象版本；维护者须先登记版本/摘要/大小并准备私有副本。设`initialization_policy: fresh`、`device: cpu`、`requested_delivery_format: bundle`，使用独立幂等键。

依次调用`POST /production-orders/validate`（同时检查valid/submission_ready）、`POST /production-orders`、`GET /jobs/{job_id}`，成功后`GET /jobs/{job_id}/bundle`下载。ZIP内含manifest、reducer.pt、report.json，不是ONNX；此样例按原80%时间顺序切分为9条拟合、3条留出评估，不存在epoch参数。

明确重新拟合可调用`POST /jobs/{job_id}/retrain`并指定`{"initialization_policy":"fresh","idempotency_key":"pod-fresh-001"}`。S3独立POD失败后，先`POST /jobs/{job_id}/retry/validate`检查准入，再`POST /jobs/{job_id}/retry`提交独立幂等键；**只复用已经完成且完整可验证的直接来源阶段**。缺失/损坏阶段、NaN/非法基底、来源身份变化或停止证明不足均拒绝，不自动重新拟合。成功Run显示`summary.recovery_mode: completed_stage_only`和`resume_source_job_id`；202不保证成功，执行前仍重验。连续两次交付失败后第三代恢复已有双平台和MinIO/HTTP证据：须新Run的服务端纯复用返回凭据及逐代原阶段检查通过；旧任务无凭据、空进程表或未返回均不能放行，不承诺任意多代/主进程退出。此限制不改变原本地数据路径，也不授予DMD严格恢复资格。验收范围与未完项见[S3指南](../../design/S3生产输入接入指南.md)。

2026-10-24：通过[统一准备入口](../README.md)一次生成四份本机生产请求和对应数据/图预检体；保留两份原数据字节和摘要。数据预检分别携带实际POD/DMD/Krylov/平衡截断参数，不用一个模型的参数代替其它模型。下面验证脚本会真实拟合并导出bundle。

本目录用两份共享输入覆盖四条独立生产链：

| 生产单 | 输入 | 组件 | 交付 |
|---|---|---|---|
| `production_order.pod.local.json` | `snapshots_minimal.parquet` | `PODReducer` | bundle |
| `production_order.dmd.local.json` | `snapshots_minimal.parquet` | `DMDReducer` | bundle |
| `production_order.krylov.local.json` | `lti_system_minimal.npz` | `KrylovReducer` | bundle |
| `production_order.balanced_truncation.local.json` | `lti_system_minimal.npz` | `BalancedTruncationReducer` | bundle |

`dataset_manifest.json` 记录两个数据文件的 SHA-256、形状、消费者和四个生产单。该目录只是
样例集合；生产数据库必须把快照文件按 `field-snapshots-v1`、LTI 文件按
`continuous-lti-v1` 登记为两个独立 DatasetVersion。快照数据为
12×4 的二模态合成序列；LTI 数据为稳定、严格真有理的 8 阶 SISO 系统，Krylov 和平衡截断均
降为 4 阶。这里的 bundle 是离线模型包，不是 ONNX 或 FMU。

DMD 样例使用生成器实际采样周期 `dt=0.1`，原快照字节和摘要保持不变。文件不含时间列，
按原行序消费；服务不会从场值反推出时间间隔。Krylov 此样例使用 SISO，不代表预置执行器只允许单输出。
固定基底 POD 投影及采样动力学辨识的另外两条 bundle 路径，由统一准备器生成独立数据和生产请求。

这些合成数据只验证输入校验、拟合/降阶、留出或频域评估、模型卡、bundle 打包和下载链路，
不能用于工程降维精度验收。

## 重新生成

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_reduction_rom_datasets.py --output-dir .artifact-work\reduction-generated-01
```

重新生成会同时刷新两份数据、manifest、四个生产单中的绝对 URI、摘要和幂等键。

## 一键验证四条真实链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_reduction_rom_datasets.py --sample-dir .artifact-work\reduction-generated-01
```

验证脚本逐一通过真实 FastAPI 提交四个订单，检查图生产就绪、单节点 `node_process` 执行、模型卡
组件身份、bundle 下载以及 ZIP 内的 `manifest.json/report.json`。保留运行产物：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_reduction_rom_datasets.py `
  --sample-dir .artifact-work\reduction-generated-01 --jobs-dir outputs\minimal-reduction-rom-jobs
```

## 对接已有服务

根据需要提交对应的 `production_order.*.local.json`；使用返回的 `job_id` 轮询状态。成功后从
`GET /jobs/{job_id}/bundle` 下载离线包，不要请求 `/model`。
