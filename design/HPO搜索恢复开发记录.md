# HPO 搜索恢复开发记录

## 0.1.14：持久化搜索进度，尚未开放恢复

本轮完成安全恢复的第一步，不将 HPO 搜索恢复整体标记为已完成。
每次搜索在自有 `hpo/<attempt>/search-state.json` 记录以下内部状态：

- Run、节点、执行指纹、设备、参数、输入 ArtifactRef；
- 当前候选、已完成候选的参数和验证损失、所选候选；
- 已完成候选的检查点 JSON 指针快照及其 SHA-256；
- 已观察到的耗时、当前尝试预算范围、失败/取消原因。

阶段依次为 initialized、trial_running、trial_completed、selected_delivery、publishing、completed；
可捕获的异常记录 failed 或 canceled。每次使用临时文件、flush/fsync、原子替换写入，
替换失败时保留之前的完整记录并清理临时文件。取消时若磁盘也不可写，保留原取消异常，
不让写日志异常掩盖它。

这些状态是内部搜索进度，不是 Job 权威状态：节点完成后 Run 最终提交仍可能失败。
进程被硬终止时无法写终态，记录可能停留在 running/publishing；不能据此判断任务仍在运行。
fsync 文件不等于任意文件系统/断电条件下的绝对持久性保证。

## 明确没有实现的部分

`search_resume_supported=false`、`resume_status=search_restart` 保持不变。
新尝试使用新目录，不读取旧搜索记录，不跳过候选，不跨 Run 导入检查点，也不自动扩大预算。
检查点指针快照只是证据：`checkpoint_bytes_revalidated=false` 表示尚未验证、授权其用于跨任务恢复；
不能将 JSON 指针完整等同于模型内容有效、环境相容或来源可信。
`elapsed_seconds_observed` 是记录时观察值，不是硬中断后精确耗时，也不是跨尝试剩余预算。

现有训练、验证集选优、仅对所选模型测试/导出的规则不变。
新增状态写入会增加少量磁盘开销；写入失败会中止搜索。若最终交付文件已生成但状态写入失败，
任务仍可能失败，不能因存在文件就认定可交付。下载权限仍以 Job 状态为准。

## 外部团队不需要新增工作

本轮不新增 API 或业务数据库字段。后端继续使用既有任务、事件、模型卡接口；
不得读写算法内部搜索目录。前端不能展示“已支持搜索续跑”。
后续正式开放恢复时再补充稳定的恢复状态、来源和预算字段。

## 下一步实施顺序

1. 验证搜索计划、数据、环境、候选顺序、全部检查点内容身份；只导入受控重试来源。
2. 明确定义恢复预算：已完成轮次、重跑未提交工作、超时、硬终止时的保守记账。
3. 导入已完成候选并跳过重复训练；所选检查点缺失时失败，不擅自改变选优结果。
4. 补跨 Run 取消/超时/硬退出/篡改/连续重试，以及 CPU/CUDA/安装包验证后开放能力。

## 验证命令

```text
.venv38\Scripts\python.exe -m pytest tests/service/test_cnn_search.py tests/service/test_cnn_search_journal.py -q
.venv38\Scripts\python.exe scripts\verify_cnn_hpo.py --output-dir .codex-tmp\hpo-journal-cpu
.venv38\Scripts\python.exe scripts\verify_cnn_hpo.py --device cuda:0 --output-dir .codex-tmp\hpo-journal-cuda
```

冒烟输出目录必须不存在；重复验证使用新的专属目录。
合成数据只证明执行与记录链路，不代表搜索质量或真实工程精度验收。
