# RBFLifter 最小全链路数据

2026-11-25补验：导入/阶段提交失败、HTTP取消、事务前来源变化和交付复制失败的6个场景已双平台通过。文件齐全但未成功提交阶段不能作为恢复资格；失败Run的部分文件保留，不借祖先重拟合。详细范围见[实际验收](../../design/S3生产输入接入指南.md)，本样例数据/默认参数不变。

当前P2-C6d第二片：已接通受控S3输入、严格完整阶段retry和显式fresh重训，并通过真实隔离MinIO第三代网络HTTP恢复。使用原图和五数组NPZ，远程引用需维护者批准/准备，并声明`metadata.contract_id="rbf-interpolation-v1"`；CPU/fresh/ONNX，恢复限同宿主thread。严格恢复校验逐代停止/Run/完整直接阶段及数值状态，不重新拟合或借祖先；显式fresh形成新模型身份。[请求示例、证据和未验边界](../../design/S3生产输入接入指南.md)。前片ONNX batch=1/2/4证据保持，不代表生产/GPU/任意深度批准。

原**本地**拟合/验证/ONNX链路不变。默认自动选参`c=5、ridge=1e-6`的矩阵条件数约10367620，虽可完成原拟合，却不能通过新float32严格恢复门槛。样例字节/摘要、默认参数和历史模型保留，不自动增大正则或重新拟合。本轮维护者S3验收显式采用`c=.3`，只在测试请求中修改，不是推荐业务配置或对原样例重写；明确新拟合与失败恢复的差别。

193工作区修复RBF自动选参的LOOCV负对角线计算。样例数据无需重写，但新运行的`c`和误差可能与旧结果不同；显式指定`c`时`loocv_error=null`代表未选参，不是零误差。不要覆盖或自动重训历史Run。冻结157包尚不含修复，新候选交付待验；[接口、风险与前后端展示规则](../../design/API接入总规范.md#rbf自动选参与误差展示193数值修复)。

2026-10-24：优先使用[统一准备入口](../README.md)，保留原数据字节、校验摘要并生成本机请求和当前预检报告。以下生成器会写文件，验证器会执行拟合/评估/导出，不能当作只读检查批量运行。

该数据集验证独立 `RBFLifter` 的完整生产链路：NPZ 数据校验、RBF 离线拟合、独立验证、
节点进程执行、模型卡、验收标准和 ONNX 下载。

NPZ 必须包含：

- `source_coords`：`(S,d)` 源网格坐标；
- `target_coords`：`(G,d)` 目标网格坐标；
- `fit_samples`：`(M,S)` 或 `(M,S,V)`，仅用于选择 RBF 形状参数；
- `validation_source_values`：独立验证源网格值；
- `validation_target_values`：与之对应的目标网格真值。

最小样例使用 9 个源点、25 个目标点、6 组拟合样本和 3 组验证样本。它只验证链路，
不能作为工程精度结论。

`dataset_manifest.json` 声明数据契约 `rbf-interpolation-v1`；生产数据库中应按该契约登记为
一个不可变 DatasetVersion。

```powershell
& .\.venv38\Scripts\python.exe -B scripts\generate_minimal_rbf_dataset.py --output-dir .artifact-work\rbf-generated-01
& .\.venv38\Scripts\python.exe scripts\verify_minimal_rbf_dataset.py --request .artifact-work\rbf-generated-01\production_order.local.json
```

在线 ONNX 接口接受 `(batch,S)`，每一行代表一个场变量或样本，输出 `(batch,G)`。
