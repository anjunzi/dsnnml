# POD 五类单文件预检样例

Python 3.8；在仓库根目录、已安装项目 CPU 依赖的环境运行。只生成最小合成文件与请求，不训练、不投影、不访问网络、不提交订单。

```powershell
python -m examples.pod_dataset_preflight.prepare_requests --output .artifact-work/pod-file-example
curl.exe -sS -X POST "http://127.0.0.1:8000/datasets/validate" -H "Content-Type: application/json" --data-binary "@.artifact-work/pod-file-example/pod-fixed-basis-v1.request.json"
curl.exe -sS -X POST "http://127.0.0.1:8000/datasets/validate" -H "Content-Type: application/json" --data-binary "@.artifact-work/pod-file-example/pod-identification-trajectory-v1.request.json"
```

生成器拒绝已存在的目标目录，请换一个新目录，不删除历史验收。HTTP 示例要求你已有本机算法服务，生成器不会自行启动服务。远程服务调用前应由后端在服务所在主机物化文件并保持摘要；不能直接使用另一台机器的本地路径。

每个合同输出一个未压缩 NPZ、一个完整 `.request.json` 和一个 `.dataset-version.json`。五类为连续源、固定基底、投影轨迹、辨识基底和辨识轨迹；两种轨迹请求均带 `sample_period_seconds=0.25`。数据版本记录仍为 `draft/pending`，对象存储地址为占位，没有上传或虚构验收。

成功返回节选（仍须保存完整报告）：

```json
{
  "valid": true,
  "observed": {
    "validation_scope": "single_file_only",
    "single_file_verified": true,
    "whole_order_admission_verified": false,
    "cross_file_consistency_verified": false,
    "numerical_admission_verified": false,
    "projection_artifact_identity_verified": false,
    "physical_provenance_verified": false
  }
}
```

一定显示 `POD_WHOLE_ORDER_NOT_VERIFIED` 告警。这不是完整生产数据集：轨迹是常数合成数据，不证明动力学可辨识；投影轨迹的全零摘要只是一条格式合法的声明，**没有对应合格投影包**。不得将这五个文件直接拼成可生产订单。

后端把 `DatasetVersion.shape_metadata.pod_metadata` 原样映射为物化 `ArtifactRef.metadata`，保持有序坐标和单位；`version/checksum` 同时绑定。整单预检另外返回 `pod_inputs` 检查跨文件声明/对齐/适用预算，本样例仍只是五份单文件请求，不是完整生产订单。前端分别展示单文件、整单输入与数值资格；即使前两者通过，也不自行把 `submission_ready` 改为 true。完整要求及整单调用示例见[数据规范](../../design/数据集与数据库对接规范.md)和[API规范](../../design/API接入总规范.md)。
