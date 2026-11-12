# POD投影身份预检最小样例

用于独立`POST /pod-projections/validate`及完整订单`POST /production-orders/validate`：两状态、一阶固定POD、一个输入/输出、三个时间区间。只核验固定输入、投影数值前提及真实包身份；不拟合、不推进轨迹、不评估误差、不登记、不创建订单或Run。

## 生成完整请求

在仓库根目录、已安装项目依赖的Python 3.8环境执行，输出目录必须不存在：

```powershell
python -m examples.pod_projection_preflight.prepare_request --output .artifact-work/pod-projection-preflight-demo
```

生成`source.npz`、`basis.npz`、`trajectory.npz`、独立`request.json`和完整`production-order.json`。生成器会调用原构建器做一次最小CPU投影及回读，以取得真实ZIP摘要；不是纯文本生成器，也不能用全零摘要代替。它不保存ZIP、不启动服务、不训练或登记模型。轨迹参考值由解析公式生成，不调用推进执行器。目录已存在时直接拒绝，失败后保留部分文件供检查，不覆盖重试。

实际数值环境可能影响投影包摘要；应在目标算法服务相同环境准备样例。不要要求不同数值库的包字节必然相同。用于真实数据时，轨迹的`projection_sha256`必须由其实际来源投影包确定，不能为了通过检查直接改成任意新摘要。

## 调用已运行的算法服务

```powershell
$body = Get-Content .artifact-work/pod-projection-preflight-demo/request.json -Raw -Encoding UTF8
$report = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/pod-projections/validate -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$report | ConvertTo-Json -Depth 20
```

请求四个必填字段：`source`、`basis`、`trajectory`均为完整固定版本/摘要的ArtifactRef，`sample_period_seconds`为正数秒。后端负责授权和物化到算法服务可读的绝对本地路径；远程服务不能直接使用前端电脑上的路径。来源合同/数组和单位见[API总规范](../../design/API接入总规范.md#pod投影实际包身份检查)。

成功HTTP200返回`pod-projection-identity-inspection-v1`报告：

- `artifact_sha256`等于轨迹声明的实际包摘要，`artifact_bytes`为内存构建包大小；不返回可下载制品或登记ID。
- `dimensions`为`states=2, pod_modes=1, inputs=1, outputs=1, steps=3`。
- `projection_artifact_identity_verified`、`numerical_prerequisites_verified`、`cross_file_consistency_verified`为true。
- `training_performed`、`rollout_performed`、`full_execution_verified`、`physical_provenance_verified`为false。

422表示请求不合法或检查失败；503表示共享CPU槽繁忙，可稍后重试；504表示子进程超时，检查未完成。30秒仅限制子进程，不含父进程重读文件，不是端到端响应承诺。不排队、不自动重试；失败时不返回部分通过报告。

`GET /pod-projections/contracts`的`projection_identity_validation`可发现入口和限制。不要误调用根`POST /pod-projections`：根接口会构建并登记模型。重复调用本样例只检查，但每次仍会重新读取和计算，不是缓存命中。

## 完整生产单只预检

```powershell
$body = Get-Content .artifact-work/pod-projection-preflight-demo/production-order.json -Raw -Encoding UTF8
$report = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/production-orders/validate -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$report.pod_numerical_validation | ConvertTo-Json -Depth 20
```

无需先调独立接口，也不上传旧报告。完整订单输入检查通过后，算法服务自行调用同一受限检查并比对本次输入观察。返回`pod_numerical_validation.component=PODProjection`，成功时`status=passed`，`report`与独立接口报告相同，`projection_artifact_identity_verified=true`；`checks[name=pod_numerics]`含同一状态和身份标志。

该统一接口以HTTP200返回业务检查结果：不匹配/来源失败令`valid=false`、数值阶段failed；忙/超时为warning、未核验；前置失败时not_applicable、不启动数值计算；这些情况report均为null。只有请求外壳不合法才直接422。单文件和`pod_inputs`/Shape仍保留其独立事实，输入观察内identity=false不被数值阶段覆盖；所以文件/Shape通过而数值失败是合理结果。

完整输入、整单一致性、数值与实际包身份均通过后，`checks[name=pod_submission]`汇总为passed，顶层`valid=true, submission_ready=true`；文件检查范围仍为单文件，原告警不删除。可查看汇总中的`verified_bindings`和`execution_checks_pending`；`full_execution_verified=false`表示运行后误差、验收和交付尚未发生，不是提交前永远不合格。忙/超时或任一前提未验均不能提交。此示例仅预检，不自动调用正式提交；不能上传报告作为免检证明，正式执行仍独立重验。
