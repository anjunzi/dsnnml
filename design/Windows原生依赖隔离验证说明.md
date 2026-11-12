# Windows 原生依赖隔离验证（REL-02）

更新：2026-10-08。结论仅针对本机 Python 3.8.10 的独立依赖副本，不是生产认证。

## 当前结论

原 `.venv38` 中 pandas/PyArrow 先导入、随后导入 ONNX 会发生 DLL 初始化失败。
本机实测触发因素是随包旧 `MSVCP140.dll` 优先加载：PyArrow 为 14.28.29334.0，
pandas 为 14.29.30139.0；系统运行库为 14.50.35719.0。

经用户授权，将虚拟环境普通复制到 `.artifact-work/rel02-isolated-env`，未使用硬链接。
只在副本中将以下两个文件改名保留为原名加 `.rel02-disabled`：

- `Lib/site-packages/pyarrow/msvcp140.dll`
- `Lib/site-packages/pandas/_libs/window/msvcp140.dll`

未复制系统 DLL 到包目录，未安装/升级任何依赖，未改原环境或系统文件。
实际进程枚举确认副本加载系统运行库。副本约 5.1 GB，保留用于复核；不是从零安装的干净环境，
仍共享原 Python 基础安装的标准库。副本中的 `pip.exe` 等复制的启动器不能假定已经重定位；
实验只使用副本 `Scripts/python.exe`，不把副本加入全局 PATH。

## 验证证据

| 检查 | 实际结果 | 不证明什么 |
|---|---|---|
| 未修改的副本 | 五种顺序中三通过、两失败 | 复制环境本身不是修复 |
| 两份旧 DLL 改名后 | 五种顺序全部通过；屏蔽 PyArrow 后 pandas→ONNX 也通过 | 不保证其它系统运行库版本兼容 |
| 模态补偿 | 两项 CPU 训练/恢复测试通过，ONNX batch=1/3 对齐 | 不代表全部恢复故障窗口 |
| LSTM | 27行 Parquet，父/候选各2epochs，节点进程与ONNX下载/checker、配对评估通过 | 动态batch警告保留，未认证模型简化 |
| Transformer异常检测 | 16/8/8窗口，父/候选各2epochs，ORT阈值标记与配对评估通过 | 优化提示保留，不证明业务误报率 |
| CNN | 24/8/8个2×8×8网格，2epochs，ORT单/整批及模型卡RMSE对齐 | 仅预置2D，不代表全部架构或候选 |
| POD→GNN→Decoder | 12行，三阶段与父/候选各2epochs，冻结父基底、完整场ORT输出、配对评估通过 | 无PINN；极宽松冒烟阈值不等于工程验收 |
| 领域/公开合同联合检查 | 同次472通过、1跳过、1优化提示；包含静态部署与模拟导入门禁 | 缺可选jsonschema，不是完整Schema认证、全仓回归或实际镜像验收 |

测试先导入 pandas、PyArrow，再导入 ONNX，不使用 ONNX 优先导入或手工预加载运行库来掩盖问题。
API 验证使用本地 TestClient 和实际节点进程，不监听 TCP 端口；候选未自动发布，父模型保持不变。
完整命令、任务ID及输出目录见 [回流记录](../CODEX_RECONCILIATION.md) 的 REL-02f～j。

仅复查副本导入门禁（不训练）：

```powershell
& .\.artifact-work\rel02-isolated-env\Scripts\python.exe -B scripts\verify_native_imports.py --timeout-seconds 10
```

须在仓库根目录运行；退出0仅表示导入检查通过。报告 `environment_modified=false`
指门禁命令自身不改环境，不表示副本之前没有做过实验调整。

## 尚未完成与操作边界

- 原 `.venv38` 仍保留旧 DLL，没有应用修复；系统与原两份 DLL 摘要已核对未变。
- 不提供自动删除第三方 DLL、修改系统运行库或全局导入顺序的启动补丁。
- 副本内改名会与原 wheel 的文件清单不一致；重装包可能恢复旧文件，不能视作正式依赖封装方案。
- 全算法/全部恢复场景、真实数据、其它Windows机器、干净安装、GPU与压力测试未完成。
- REL-01 原生 worker 偶发退出是否同源仍未知，不能因本轮成功关闭。
- 原环境应用或正式依赖重封装需要单独确认；本次授权只覆盖独立副本实验和最小CPU验收。
- 离线 Dockerfile 已接同一导入门禁，但检查的是 Linux 容器；没有本轮最新镜像构建证据，不能用本机副本代替。

建议先保留副本作为后续受控测试环境，再决定原环境处理策略；任何原环境调整前都应保存完整环境与恢复步骤，
并在调整后重新跑导入、真实训练/导出及相应故障恢复检查。
