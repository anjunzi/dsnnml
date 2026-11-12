# 独立降维与 ROM 最小全链路测试数据组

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
& .\.venv38\Scripts\python.exe scripts\generate_minimal_reduction_rom_datasets.py
```

重新生成会同时刷新两份数据、manifest、四个生产单中的绝对 URI、摘要和幂等键。

## 一键验证四条真实链路

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_reduction_rom_datasets.py
```

验证脚本逐一通过真实 FastAPI 提交四个订单，检查图生产就绪、单节点 `node_process` 执行、模型卡
组件身份、bundle 下载以及 ZIP 内的 `manifest.json/report.json`。保留运行产物：

```powershell
& .\.venv38\Scripts\python.exe scripts\verify_minimal_reduction_rom_datasets.py `
  --jobs-dir outputs\minimal-reduction-rom-jobs
```

## 对接已有服务

根据需要提交对应的 `production_order.*.local.json`；使用返回的 `job_id` 轮询状态。成功后从
`GET /jobs/{job_id}/bundle` 下载离线包，不要请求 `/model`。
