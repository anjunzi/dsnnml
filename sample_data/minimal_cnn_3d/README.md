# 自定义 Conv3d 最小样例

2026-11-24：本样例已补受控S3输入、最小CPU新训练、显式fresh重训及严格epoch恢复的Windows/Linux、隔离MinIO/网络HTTP验收。上传原`grid_supervised.npz`后只替换`cnn.training_data.uri`为批准的固定对象版本，保留原摘要、元数据和完整组件定义；明确`initialization_policy:"fresh"`，并新增本次唯一`idempotency_key`（本目录原请求没有此字段）。配置、接口顺序和未验范围见[S3输入指南](../../design/S3生产输入接入指南.md)。不支持借S3启用候选、搜索、控制计划或组合；不是GPU/生产资格。

更新：2026-10-24。独立 CNN 内部架构设计，不是组件组合。优先按[总入口](../README.md)生成新目录请求包；检入 JSON 的 file URI 只代表生成位置。

## 文件、结构与规模

| 文件 | 用途 |
|---|---|
| `grid_supervised.npz` | `grid-supervised-v1`，精确六数组；训练/验证/测试各9/5/5个样本 |
| `component_definition.json` | 带 definition_sha256 的保存组件定义；生产单已嵌入相同定义 |
| `production_order.json` | 独立CNN训练，CPU、2轮、batch=4、lr=0.001、seed=31 |
| `grid_sequence.npz` | 另一个18帧历史网格数据集，不是本次独立CNN训练输入 |
| `temporal_validation.json` | 历史网格数据预检体；不是可提交生产单，不含冻结CNN来源身份 |

监督网格形状为 `(N,2,2,3,4)`，轴顺序 `sample,channel,depth,height,width`；目标为 `(N,2)`。
两个通道依次为 temperature、pressure，两个目标是对应空间均值；数值完全合成，名字不构成真实物理单位认证。
三组样本独立生成；验证选优，测试只作最终评估，不声称真实业务来源独立。

受控结构逐层对应：

1. Conv3d：2输入通道→4输出通道，卷积核各轴3；BatchNorm + ReLU。
2. Conv3d：4→6通道，卷积核1；无BatchNorm，Tanh。
3. 全局平均池化→6维特征。
4. 回归头：6→5，ReLU、dropout=0.2，再映射到2维输出。

保存定义允许的字段、摘要重算和参数约束按[当前CNN指南](../../design/CNN规则网格回归接入指南.md)；
不能修改定义内容后继续复用旧摘要。交付ONNX输入按C序展平为 `(batch,48)`，输出 `(batch,2)`，不是逐点场输出。

## 重建与验证

```powershell
# 仅生成，目录必须尚不存在，不训练。
& .\.venv38\Scripts\python.exe -m scripts.generate_cnn_nd_samples --dimension 3 --output-dir .artifact-work\cnn-3d-new
# 以下会实际训练、评估并导出；默认进程内HTTP，追加 --transport http 使用专用回环服务。
& .\.venv38\Scripts\python.exe scripts\verify_minimal_cnn_dataset.py --request .artifact-work\cnn-3d-new\production_order.json --device cpu
```

网格时序另用 `cnn-grid-sequence-v1`：18帧按8/5/5切分，历史长度2、stride=1、采样间隔0.5。
只读取目标时刻之前的历史窗口；窗口不得跨切分或轨迹。真正组合生产还需当前成功CNN来源的服务端预检和身份绑定，
不是把 production_order 与 temporal_validation 合并即可。微调/重训/失败恢复也须走各自专用接口；本样例首次训练成功不证明恢复发生。
