# 最小模态补偿数据

2026-11-25 P2-C5a：同一`data.npz`可通过维护者批准的固定版本S3输入，不另复制数据集。后台上传对象后仅替换ArtifactRef的`uri`为`s3://桶/key?versionId=实际固定版本`，保留业务版本、摘要及全部metadata；指定`initialization_policy=fresh`、CPU/ONNX，经维护者登记并显式准备副本后调用生产预检和提交。完整[HTTP步骤与验收边界](../../design/S3生产输入接入指南.md)。S3并非远程检查点：恢复状态仍保存在算法持久任务卷。

2026-10-24新增 `production_order.local.json`：复用原固定数据与当前配方，补齐CPU两轮训练和高阶系数ONNX交付请求。先按[统一准备入口](../README.md)重建本机URI并预检，不需手工拼接生产单。metadata必须保持下述精确字段；不要添加synthetic等任意字段，合成性质记录在样例说明/目录报告中。模态系数输出不是全场重建。

`data.npz`：6行、3维、固定单位POD基底，训练/验证/留出各2行。仅验证系数补偿接口链路，不证明POD来自训练集拟合、业务精度或物理稳定。

P2-C5b/C5c补充：此固定小数据同时用于两次节点退出后的第三代恢复、排队撤权和连续交付故障验收，不另造恢复包。达到配置总epoch或提前停止后的仅交付恢复会先保存新Run自己的已验状态；写失败则停止，不能借更早祖先。提前停止诊断使用`epochs=3, early_stopping_patience=1, early_stopping_min_delta=1000000`，实际两轮后停止；该极大阈值只用于触发验收，不是业务推荐值。旧合成Run仅为证据，不可把其ID当其它服务的恢复许可。

使用独立 `ModalTruncationCompensator`，参数 `n_low=1, hidden=4, epochs=2, batch_size=2`，显式CPU。生成器不运行训练。

物化为本机绝对路径后，创建kind=dataset、format=npz、version=v1的ArtifactRef，携带文件SHA-256，并设置以下精确metadata（不要把外部DatasetVersion整个对象放入metadata）：

```json
{
  "contract_id": "modal-supervision-npz-v1",
  "basis_version": "synthetic-basis-v1",
  "coordinate_frame": "synthetic-mesh-v1",
  "fields": [{"name":"f0","unit":"1"},{"name":"f1","unit":"1"},{"name":"f2","unit":"1"}]
}
```

外部交换记录见 `contracts/examples/dataset-version.modal-supervision-npz-v1.json`。其中对象存储地址、时间和报告地址仅为占位，由外部团队实际上传与维护。默认仍使用本地物化文件；开启受控S3配置时由维护者命令显式准备，生产请求只复验已批准副本与当前权限，不在请求中自动下载、覆盖坏缓存或补造恢复凭据。

复现：在仓库根运行 `.venv38/Scripts/python.exe scripts/generate_minimal_modal.py <新的输出路径>`。固定成员顺序、数值类型和ZIP时间戳；目标已存在会报错，不覆盖。正式联调步骤见 `design/模态截断补偿接入说明.md`。
