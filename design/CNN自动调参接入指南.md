# CNN 受控自动调参接入指南

适用：0.1.10 源码，Python 3.8，独立 `CNNFieldEncoder` 配方。初版有限候选搜索，
不是任意 AutoML、Optuna/TPE、联合训练或自动生产发布。仍是一张生产单交付一个最终模型。

## 1. 用户看到的流程

用户选择固定规则网格数据、给出若干候选参数和预算。算法顺序训练候选，只用验证损失选出
一个模型，再用独立测试集评估并交付 ONNX。候选数越多，耗时及临时磁盘开销越大；
“搜索完成”不等于“精度达标”。用户不能让测试集参与候选排序。

## 2. 请求与字段

沿用 `POST /production-orders`，数据仍为 `grid-supervised-v1` 六数组、绑定
`cnn.training_data`；在该节点 `parameters` 中增加可选 `hpo`。其它训练参数保持原义：

```json
{
  "epochs": 2,
  "hpo": {
    "search_space": {"lr": [0.001, 0.003]},
    "max_trials": 2,
    "timeout_seconds": 120,
    "seed": 9
  }
}
```

这只是节点参数片段；完整生产单仍须提供变量、网格尺寸及数据引用。省略 `hpo` 时所有
原训练/epoch/batch 恢复行为不变。`hpo=null`、空对象和未知字段均无效。不用 overrides 开启搜索。

| 字段 | 规则 |
|---|---|
| `search_space` | 非空对象，仅允许 lr、batch_size、channels、kernel_size；各值为不重复候选列表 |
| `lr` 候选 | 有限正数，≤1 |
| `batch_size` 候选 | 整数 1–1024 |
| `channels` 候选 | 每个候选为 1–4 层列表，每层整数 1–128 |
| `kernel_size` 候选 | 1、3、5、7 |
| `max_trials` | 整数 1–16，不得超过唯一组合数量 |
| `timeout_seconds` | 1–3600 秒，覆盖搜索与最终交付的协作预算 |
| `seed` | 整数 [0,2³²)，控制候选顺序；不覆盖网络训练 seed |

每项最多 16 个值，笛卡尔积最多 256 组。先按参数名固定排序，再用种子打乱组合，取前
`max_trials` 组；无放回。每候选的 epochs 固定，`max_trials × epochs ≤256`。
不能搜索 epochs、训练/验证/测试划分、变量、数据版本或验收阈值。未搜索参数沿用节点快照。
嵌套字段与说明可从组件目录 `parameter_schema.properties.hpo` 读取。

## 3. 选优、预算与失败边界

- 所有候选复用现有 CNN 训练实现和训练集归一化。目标是最小验证集标准化 MSE；
  验证损失相同则选择顺序靠前的候选。搜索期间不计算测试指标或导出候选模型。
- 最终仅加载选中候选的已验证最终 epoch 检查点，使用其最佳验证权重导出并评估测试集。
  检查点缺失/损坏时直接失败，禁止偷偷重新训练而增加预算或改变选优结果。
- 文件预检仍会检查测试数组的结构和有限值；这不等于测试标签参与参数选择。
- 任一候选失败、预算超时或取消都会使搜索停止，不跳过错误候选后假装完整成功。
  不交付部分搜索的“临时最优”。最终文件仍经现有暂存/校验/提交机制发布。
- 时间预算在安全点检查，不是 OS 硬限额。正在执行的卷积、导出、文件系统调用可能超过
  预算后才返回；需要硬超时的部署继续使用已有 Worker 隔离与任务超时策略。
- 候选顺序可复现，不承诺跨硬件/驱动逐位相同。GPU 显存不是该时间/轮数预算所能保证的；
  不提高生产并发或虚构 GPU 配额。内部候选权重与日志留在 Run 目录，按任务保留策略管理。

## 4. 状态与分工

仍用 SSE 或 `GET /jobs/{id}` 跟踪；最终按 succeeded-only 规则下载 ONNX 和读取模型卡。
新增事件 `hpo_start`、`hpo_trial_completed`、`hpo_completed`：候选完成不是图阶段完成，
不要提前把整个任务标记成功。候选事件包含 trial、parameters、best_epoch、best_val_loss。

摘要及模型卡 `training.hpo` 返回完整候选记录、selected_trial、目标、搜索配置与边界。
最终模型卡的训练参数属于选中候选；原生产单配方快照不修改。
`test_used_for_selection=false`；没有工程标准时验收继续为 `not_requested`。

首版 `search_resume_supported=false`、外层 `resume_supported=false`。失败 Run 仍可调用
现有 retry，但新 Run 从头执行搜索；候选内部用于交付的最终 epoch 恢复不是跨 Run 搜索续跑。
同一已完成阶段的缓存复用与“未完成搜索续跑”也不是一回事。

后端：透传搜索对象，保存订单/Run/模型关联和返回报告，不维护试验检查点表，不读写算法目录。
前端：高级设置中展示候选和预算；区分候选进度、搜索完成、任务成功及工程验收。
所有正式页面/业务数据库仍由外部团队开发，本项目只提供 API 与接入要求。

## 5. 模拟验证与剩余工作

```powershell
.\.venv38\Scripts\python.exe scripts/verify_cnn_hpo.py --output-dir .codex-tmp/hpo-example --device cpu
.\.venv38\Scripts\python.exe scripts/verify_cnn_hpo.py --output-dir .codex-tmp/hpo-cuda-example --device cuda:0
```

目录必须不存在。脚本生成 24/8/8 个独立模拟网格，搜索两个学习率、各训练 2 轮，
通过专属回环 HTTP 服务和独立节点进程验证预检、搜索、模型卡、ONNX 下载及指标一致性。
保留数据/报告/Run 证据，关闭自己的服务；结果固定标记 `production_approved=false`。

尚未实现：跨 Run 搜索断点续跑、跨候选部分恢复、候选并行、TPE/贝叶斯搜索、多目标排序、
操作系统硬资源预留和真实精度/容量验收。这些不因首版 API 接通而标记完成。
