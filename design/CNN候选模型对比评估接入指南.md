# CNN 候选模型对比评估（0.1.12）

2026-12-06 D161：配对评估最终复核两个评估路径及实际参与样本声明验证的训练路径，防止后续角色读取期间先前路径被保护却仍返回成功。两个评估角色的真实CPU/HTTP故障已验；样本声明训练路径专门故障仍待。结构迁移父验证源码本来已复用共享父制品守卫，继续复用，不重复实现。[跨角色合同](API接入总规范.md#配对评估跨数据角色复核2026-12-06-d161)。

2026-12-06 D160：实际worker的父快照及最终父/候选ONNX、配对NPZ数据与EWC旧训练数据读前读后补维护校验；入口通过后或一个完整epoch后目录变更，候选仍会失败，原父字节及已有进度保留。新增真实文件读完故障也已验，未替换算法执行器。成功CNN-EWC对照与评估原合同回归通过，不改学习计算；结构迁移前置文件、其它专用读者及全程连续协调仍待，不授清理权限。[运行期间响应说明](API接入总规范.md#候选运行期间的读取拒绝与进度保留2026-12-06-d160)。

2026-12-06 D159维护边界补充：两类评估数据和`cnn_ewc.old_training_data`不只是配置预检项；实际提交、排队执行前与普通retry也检查所在目录是否可安全读取。提交拒绝沿用422/`PRODUCTION_ORDER_INVALID`，队列期间变化会在训练前失败，retry预检不合格且提交409；不能自动换键绕过。已验最小CPU同结构CNN-EWC正常训练/评估、旧训练输入拒绝和可恢复来源重试拒绝，保留父模型与原检查点。训练全过程连续读取保护尚未完成，详见[API响应及分工](API接入总规范.md#候选提交与排队输入维护检查2026-12-06-d159)。

2026-12-03使用边界：开发/检查使用Python3.8.20，Python3.12仅留存；以下日期、冻结编号和通过数保留原候选含义，不代表当前整仓或目标环境资格。命令仅作操作说明，不自动执行训练、GPU、容量测试、部署或打包；Linux TPE暂停、WIN01待审、FMU暂缓，以[当前推进计划](当前推进计划-20261124.md)和部署实例的能力/预检为准。

2026-09-23 B4-CNN-2：父候选仍严格同结构、新Adam、冻结父数据归一化。
省略策略保留全量参数和BN统计更新；可选[cnn_update_policy](CNN指定模块微调接入指南.md)已支持仅头/指定模块及BN冻结。
结构适配已通过[cnn_transfer](CNN结构适配与部分权重继承指南.md)受控开放，物理轴/网格仍一致；所有策略可使用本文的固定test父子配对评估。

## 实现范围

现有 `POST /jobs/{parent_id}/candidates` 增加可选 `assessment`，不新增接口、组件或数据库。
仅支持现有独立 CNN 候选流程；不支持 HPO 父模型或其它算法的增量候选。
候选继承父模型权重和归一化，以新优化器训练。完成验证集选优、导出 ONNX 后，
父模型与候选模型在完全相同的评估样本上进行配对比较。评估数据不参与训练或选优。
不传 `assessment` 时保持原有行为。

## 请求合同

在原有候选请求的 `artifact`、`reason`、`epochs` 等字段旁增加：

```json
{
  "assessment": {
    "retention_data": {
      "artifact_id": "old-scenario-holdout-v1",
      "uri": "file:///mounted-data/old-scenario.npz",
      "kind": "dataset",
      "format": "npz",
      "checksum": "sha256:<实际文件的64位SHA-256>",
      "metadata": {
        "contract_id": "grid-supervised-v1",
        "dataset_version": "old-scenario-v1",
        "input_variables": ["temperature", "pressure"],
        "output_variables": ["mean_temperature", "mean_pressure"],
        "variable_units": {"temperature": "K", "pressure": "Pa", "mean_temperature": "K", "mean_pressure": "Pa"}
      }
    },
    "adaptation_data": "替换为新场景评估数据的完整 ArtifactRef 对象，结构同上"
  }
}
```

上例为结构说明，含占位值，不能原样提交。两类数据均必填，禁止多余角色。
变量名数组必须与父模型配方逐项、同顺序匹配，无空白名称或重复名称。
`dataset_version` 与带 `sha256:` 前缀的文件校验和必填；版本名不能代替内容校验和。
URI 必须指向算法运行环境可读取的本地文件/已挂载文件，不会自动下载远端 URL。

复用 `grid-supervised-v1` 六数组 NPZ：`train_grids`、`train_targets`、
`validation_grids`、`validation_targets`、`test_grids`、`test_targets`。
网格为float32，一维`[N,C,L]`、二维`[N,C,H,W]`、三维`[N,C,D,H,W]`，目标为float32 `[N,K]`，每个分区至少两行；
维度与空间轴沿用父模型完整`component_definition`及数据参数，不能跨维度配对，也不能只凭展平元素数相同判定兼容。预置CNN仍为二维。
沿用现有严格大小、形状、有限值和压缩包检查。评估只读取 test 分区参与指标计算；
其它分区仅验证结构，不参与拟合。整个解压数组预算为 256 MiB。
评估前后核对文件 SHA-256；调用期间不得修改文件。

## 结果及解释

通过 `GET /jobs/{child_id}` 的 `summary.candidate_assessment`，或
`GET /jobs/{child_id}/card` 的 `evaluation.candidate_assessment` 查看。
每个角色记录数据身份、测试样本数、父/候选逐输出变量指标和比较结果。

| 字段 | 含义 |
|---|---|
| `parent_rmse` / `candidate_rmse` | 同一固定测试集上的物理量 RMSE |
| `rmse_increase` | 候选减父模型；正值代表该变量误差增加 |
| `rmse_gain` | 父模型减候选；正值代表该变量误差降低 |
| `relative_rmse_increase` | 误差增量/父模型误差；父误差为零或结果不可表示时为 null |
| `observed_regression` | 是否观察到严格正误差增量，不带业务容差 |
| `statistical_significance_assessed` | 首版固定 false，未做显著性检验 |

`status=review_required` 表示待人工/平台审核，不是任务失败。
`auto_publish`、`production_approved`、`used_for_training_or_selection` 均为 false。
报告固定使用 CPU ONNX Runtime 做同条件比较，即使候选训练在 CUDA 上。
父/候选 ONNX 的 SHA-256 一并记录。不同单位的输出分别判断，不合并为上线结论。

“旧场景性能退化”只针对指定数据，不证明发生或未发生全局灾难性遗忘；
原有 `catastrophic_forgetting_evaluated` 仍为 false，完成本项时新增
`retention_regression_evaluated=true`。不得拿父/候选各自训练报告的不同测试集指标直接相减。

## 失败边界与团队分工

请求结构/元数据错误通常同步返回 422；文件缺失、校验和不符、数据不兼容或推理错误
会令已受理候选任务失败，不交付部分结果。评估沿用任务取消机制与临时文件清理。
父任务及模型不被修改；父模型文件必须在候选完成前保留。

- 外部后端：维护数据库及数据版本，准备可挂载且不可变的 ArtifactRef，保证轴顺序、单位、
  场景语义和来源隔离；保存父子任务关系与评估结果，负责审批/资产发布。不要读写算法内部数据库。
- 外部前端：分别展示旧场景和新场景的逐变量误差、增减和单位；null 显示“基线为零/不可计算”，
  不显示“0%”；展示“待审核”，不能仅因训练成功或某个指标改善显示已上线。
- 用户/业务专家：确认旧/新场景覆盖、可接受退化阈值和工程验收要求。首版不内置这些业务判断。

服务不能证明真实数据与训练集来源独立，所以 `source_independence_verified=false`。
不强制两角色文件不同；复用同一测试集会降低场景区分意义，业务方必须明确其依据。
评估增加两模型推理、文件哈希、临时磁盘和内存开销；256 MiB 不是进程内存上限。

## 合成数据复现

```text
& .venv38\Scripts\python.exe -B scripts\verify_candidate_assessment.py --report .artifact-work\assessment-cpu.json
& .venv38\Scripts\python.exe -B scripts\verify_candidate_assessment.py --device cuda:0 --report .artifact-work\assessment-cuda.json
```

脚本在自有临时目录用四个独立种子生成父训练、新训练、旧场景评估、新场景评估数据，
启动本地 HTTP 服务与独立 Worker，提交任务、核对父模型不变，并独立重算每个 RMSE。
结束清理模拟数据和任务目录；报告中的临时 URI 仅为验证记录，不是可长期下载的数据资产。
合成数据只证明链路可运行，不证明真实业务精度、来源隔离或生产可用。

后续：真实数据与阈值验收、经确认的审批规则、其它模型候选适配。
0.1.13 已补 [FMU 重试阶段复用](FMU重试阶段复用说明.md)，不等于独立订单全局缓存。
