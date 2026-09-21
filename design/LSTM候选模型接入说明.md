# 独立 LSTM 候选模型接入说明

更新：2026-09-21；0.1.16 源码增量。仅算法服务接口，不要求外部团队读写算法数据库或检查点。

## 范围

支持成功的、单个可训练 LSTMBlackbox 节点、staged 编排的黑匣配方。
父 Run 必须有服务生成的版本化原生快照及 ONNX。继承父权重和实际归一化 buffer，
新建 AdamW；网络结构、变量顺序、窗口长度/步长、切分比例、变量映射及单位不变。
可修改新增数据、epochs、batch_size、lr、seed、device、reason 及可选 assessment。

不支持 LSTM+PINN、同网格组合、attention 候选、HPO、任意外部 ONNX 或缺少原生快照的历史模型。
不做历史快照迁移，不部分匹配加载，不修改父模型，不自动上线。完整边界见[原生快照](LSTM原生训练快照说明.md)。

## 调用顺序

1. `POST /model-graphs/validate` 读取图级 fine_tune 能力，不能用组件名代替。
2. `GET /jobs/{parent_id}/candidate-parent-validation` 只检查成功状态和文件前提；eligible 不是完整资格。
3. `POST /jobs/{parent_id}/candidates/validate` 提交下面的候选请求，检查配置、设备可用性、父快照与数据。
4. `POST /jobs/{parent_id}/candidates` 使用同一请求创建独立新生产单/Run；202 只是受理。
5. 轮询 `GET /jobs/{child_id}`，成功后读取 `/card`、`/model`、summary；交由平台审核发布。

预检采用现有单并发、45 秒子进程，不训练、不执行 ONNX、不创建任务、不预留设备。
检查通过不能证明设备容量、真实精度、数据独立性或发布批准，正式运行仍会校验文件和快照。

## 请求参数

与 CNN 共用 IncrementalCandidateSubmit，顶层字段和范围见[前端参数规范第 6 节](前端参数配置规范.md)。
epochs 默认 2（1..256）、batch_size 默认 16（1..1024）、lr 默认 0.0001（大于 0 且不超过 1）、
seed 默认 42（整数 0..2^32−1）；这些是候选入口默认，不覆盖普通黑匣新训练 seed 默认 0。
不提供自由编辑 incremental 的 UI，也不开放冻结结构的字段。

每份 LSTM 新训练/评估 ArtifactRef 都必须具备：

| 字段 | 要求 |
|---|---|
| kind / format | dataset / parquet（也接受 application/parquet） |
| uri | 平台物化的本地单轨迹 .parquet/.pq 文件，不接受目录或远端 URL |
| checksum | sha256: 加 64 位摘要；读取前后验证 |
| metadata.contract_id | timeseries-supervised-v1 |
| metadata.dataset_version | 非空的不可变数据版本 |
| metadata.input_variables / output_variables | 与父模型完全一致的变量顺序 |

文件、声明的 Parquet 解压内容、展开窗口各不超过 256 MiB，footer 不超过 8 MiB；
这些是读取/规模门禁，不是进程内存硬上限。每个时间切分至少能形成一个完整窗口；
全部所选输入/输出行必须在转为 float32 后仍有限，包括未进入完整窗口的尾部行。
重命名或重新压缩相同数据不能绕过“新数据”检查：LSTM 比较实际三切分窗口的内容摘要，不只比较文件字节。

请求轮廓（ArtifactRef 须按上表填写真实值，以下占位符不能直接提交）：

```json
{
  "artifact": "<新增训练 ArtifactRef 对象>",
  "reason": "新增工况适配",
  "epochs": 2,
  "batch_size": 16,
  "lr": 0.0001,
  "seed": 42,
  "assessment": {
    "retention_data": "<固定旧场景 ArtifactRef 对象>",
    "adaptation_data": "<固定新场景 ArtifactRef 对象>"
  },
  "idempotency_key": "<后端生成的本次提交键>"
}
```

## 评估与页面解释

assessment 可省略；提供时必须同时提供两份固定评估引用。只使用各自 test 时间段生成的窗口，
父子 ONNX 在相同窗口上逐步运行；每个窗口各自重置隐状态，不串接相邻窗口。
训练段和验证段不参与报告指标，评估也不参与训练、选优或阈值调整。

summary.candidate_assessment 和 card.evaluation.candidate_assessment 中：

- scope=fixed_test_windows_empirical_comparison，state_reset=each_window。
- window_count 是窗口数；sample_count 是窗口步观测数。stride<seq_len 时包含重复时间点，不能当作独立去重样本。
- comparison 给出各输出父/子 RMSE、增量/收益和 observed_regression；不作统计显著性或总体遗忘认证。
- source_independence_verified、production_approved、auto_publish 均为 false；数据来源和发布仍由平台审核。

预检 assessment_files 的 sample_unit=window_step、test_windows 为窗口数，test_samples 为窗口步观测数。
files_validated 只代表文件通过，不能在页面上显示“评估已完成”或“无退化”。

## 失败、重训与团队分工

新候选不读取其他订单的训练进度。失败后使用原 retry 接口，有效直接来源 epoch 检查点可恢复；
核对原配置、父快照摘要及当前窗口身份，实际进度以 resumed_from_epoch/resume_status 为准。
不承诺任意算子恢复、batch 恢复或跨设备逐位一致；训练完成后导出/评估失败可能需要重新执行训练。
取消任务不直接 retry；改变配置/数据要新候选。候选的 `/retrain` 会移除 incremental，建立不继承权重的 fresh 新单。

算法服务提供校验、训练、评估、报告和 ONNX；外部后端提供权限、不可变数据物化、业务版本映射、幂等键及审批；
前端按能力禁用不支持路径，展示冻结项、新旧场景对比和真实恢复结果；用户确认数据来源、单位和业务阈值。
当前合成数据测试只能证明实现链路，不证明真实业务精度。

本地节点内部使用独立临时文件传递 JSON 结果，避免大报告堵塞进程队列；
结果正文上限 16 MiB，超限明确失败而非截断。大型数据必须保存为制品并返回引用，
这不是对外训练数据或模型大小的新上限。正常退出后读取并清理临时响应；
截断响应、异常退出以及身份不符不能被当作成功。
