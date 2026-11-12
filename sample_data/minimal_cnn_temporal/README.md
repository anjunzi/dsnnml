# 冻结 CNN → LSTM 的二维历史网格预检数据

本目录保留 3×4 的数据预检样例，不是可直接提交的生产单，也不能搭配仓库中 8×8 的预置 CNN 样例。
要运行二维固定组合，使用[统一准备包](../README.md)生成的 `minimal_cnn_temporal_2d/validation_request.json`
及目录中配对的 `minimal_cnn_field/production_order.local.json`，以该订单真实成功 Run 作为来源。

`grid_sequence.npz` 使用 `cnn-grid-sequence-v1`，精确五数组：

| 数组 | 形状/类型 | 含义 |
|---|---|---|
| grids | `(18,2,3,4)` / float32 | 两通道二维规则网格，按时间、通道、高、宽排序 |
| targets | `(18,1)` / float32 | 每帧第一通道的空间均值，预测时只用之前历史 |
| times | `(18,)` / float64 | 0～8.5，每0.5一个采样 |
| trajectory_ids | `(18,)` / int64 | 同一条合成轨迹 |
| split | `(18,)` / uint8 | 8帧训练(0)、5帧验证(1)、5帧测试(2) |

历史长度2、stride=1，分别形成6/3/3个一步预测窗口；不跨分区造窗。输入变量顺序 temperature、pressure，目标 next_temperature。
无真实物理单位或来源认证。预检不能证明已有CNN的训练数据与本数据独立。

按[总入口](../README.md)重新物化后，将 `validation_request.json` 提交 `POST /datasets/validate`。
真正组合生产还必须：成功CNN来源 → `POST /jobs/{id}/cnn-temporal-source/validate` → 绑定返回来源身份 → 组合图预检 → 专用生产接入。
不能手填成功任务ID/摘要或把预检请求直接提交 `/production-orders`。

2026-10-25：完整订单还可调用`POST /production-orders/validate`，统一取得真实来源和组合Shape解释（不自动训练）。[完整来源绑定及预检命令](../../examples/cnn_temporal_preflight/README.md#统一生产预检与真实来源shape2026-10-25)展示如何取得source_identity、组装订单及读取source_evidence；此目录数据格式不变。来源检查限时CPU，最终输出[B,K]，纯Shape声明与权重核验分开。字段详见[API总规范](../../design/API接入总规范.md#421-统一预检内嵌shapegraph-03e1)。

重建（只生成数据，选择新目录）：

```powershell
& .\.venv38\Scripts\python.exe -m scripts.generate_cnn_temporal_sample --output-dir .artifact-work\cnn-temporal-new
```

一维、三维等价数据位于 `minimal_cnn_1d`、`minimal_cnn_3d`，与各自监督训练数据分开保存。

## 组合训练失败后的恢复联调

恢复对象是 **CNN→LSTM 组合 Run**，不是已成功的 CNN 来源 Run。完整调用顺序和
错误处理见[组合恢复接入说明](../../design/CNN-LSTM网格时序数据与接入说明.md#失败恢复后端与前端如何调用)。
对失败组合调用 `POST /jobs/{组合RunID}/retry/validate`，请求 `{}`；只有 `eligible=true`
才提交 `POST /jobs/{组合RunID}/retry`，例如 `{"idempotency_key":"temporal-retry-001"}`，
取得新 `job_id` 后轮询。HTTP 202 是已接受任务，不代表完成或业务精度合格。

保留 CNN 来源、组合失败 Run、原网格数据与已保存特征。CNN 始终冻结，LSTM 从完整
检查点续训；训练完成后的恢复只完成后续交付，不额外训练。来源、数据或检查点不合法
时明确失败，不改成重新提取丢失特征或从头训练。CPU 支持范围不能推导为 GPU 支持。
历史模型包不包含可在新环境继承的恢复权限；在目标服务先建立实际来源和组合 Run。
