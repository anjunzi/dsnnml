# HTTP API 完整源码索引（自动生成）

> 由 `scripts/build_api_documentation.py` 从当前注册路由和 OpenAPI 生成，不启动监听或训练。
> 路由存在不等于部署已启用或业务已批准；请求模板中的占位值必须替换，不能视为领域预检通过。

[人工接入总规范与完整流程示例](../API接入总规范.md) · [团队分工](../外部团队任务与验收清单.md) · [机器字段合同](openapi.json)

共 **134** 个 HTTP 方法/路径组合；不含框架 `/docs`、`/redoc`、`/openapi.json`。

## 使用规则

- 每项列出请求位置、必填条件、响应状态/媒体类型及实现文件；所有具名字段结构见下方 Schema 索引。
- 文本描述保留源码原文。开放 `object` 的嵌套键仍须查能力目录/专用合同，不能自由扩展。
- 这里的响应码是 OpenAPI 声明，不保证覆盖运行时全部故障；错误处理见总规范。
- curl 模板不包含自动鉴权；平台网关认证由外部后端实现。请求体文件按列出的 Schema 准备。
- POST 不都创建训练：校验/规划通常不建 Run；构建登记、分析任务、耦合会话可能有其它副作用，见源码摘要与专题。
- CNN 单目标/多种子/双目标 TPE 均默认关闭；双目标根提交与恢复使用独立维护者开关，能力查询不代表环境或数据检查通过。

## 方法目录

| 方法与路径 | 请求体 | 响应 Schema |
|---|---|---|
| `POST /benchmark/evaluate` | BenchmarkRequest | BenchmarkResponse |
| `POST /benchmark/reports` | BenchmarkRequest | BenchmarkReportRef |
| `GET /benchmark/reports/{report_id}` | 无 | BenchmarkResponse |
| `GET /benchmark/sources/reports/{report_id}` | 无 | BenchmarkSourceResponse |
| `GET /benchmark/sources/tasks/{task_id}` | 无 | BenchmarkTaskResponse |
| `POST /benchmark/sources/tasks/{task_id}/cancel` | 无 | BenchmarkTaskResponse |
| `POST /benchmark/sources/{job_id}/evaluate` | BenchmarkSourceRequest | BenchmarkSourceResponse |
| `POST /benchmark/sources/{job_id}/reports` | BenchmarkSourceRequest | BenchmarkReportRef |
| `POST /benchmark/sources/{job_id}/tasks` | BenchmarkTaskSubmit | BenchmarkTaskResponse |
| `GET /capabilities/acceptance-metrics` | 无 | AcceptanceMetricCatalog |
| `GET /capabilities/cnn-temporal` | 无 | object（开放结构，另见领域合同） |
| `GET /capabilities/cnn-tpe` | 无 | TPEPreflightCapabilities |
| `GET /capabilities/cnn-tpe-multi` | 无 | TPEMultiCapabilities |
| `GET /capabilities/cnn-tpe-seeded` | 无 | TPESeededCapabilities |
| `GET /capabilities/cnn-training-control` | 无 | object |
| `GET /capabilities/component-designs` | 无 | ComponentDesignCatalog |
| `GET /capabilities/components` | 无 | ComponentCatalog |
| `GET /capabilities/dataset-contracts` | 无 | DatasetContractCatalog |
| `GET /capabilities/devices` | 无 | ComputeDeviceCatalog |
| `GET /capabilities/training-modes` | 无 | TrainingCapabilities |
| `GET /capabilities/training-parameters` | 无 | TrainingParameterCatalog |
| `POST /cnn/tpe/jobs/{job_id}/retry` | TPERetryRequest | JobRetryRef |
| `POST /cnn/tpe/multi/jobs/{job_id}/retry` | TPERetryRequest | JobRetryRef |
| `POST /cnn/tpe/multi/orders` | MultiTPEOrderSubmit | ProductionOrderRef |
| `POST /cnn/tpe/orders` | TPEOrderSubmit | ProductionOrderRef |
| `POST /cnn/tpe/preflight/configuration` | TPEConfigurationPreviewRequest | TPEConfigurationPreview |
| `POST /cnn/tpe/preflight/data` | TPEDataPreviewRequest | TPEDataPreview |
| `POST /cnn/tpe/seeded/jobs/{job_id}/retry` | TPERetryRequest | JobRetryRef |
| `POST /cnn/tpe/seeded/orders` | SeededTPEOrderSubmit | ProductionOrderRef |
| `POST /component-definitions/algorithm/plan` | AlgorithmDefinitionPlanRequest | AlgorithmDefinitionPlanResult |
| `POST /component-definitions/gnn/plan` | GnnArchitecturePlanRequest | GnnArchitecturePlanResult |
| `POST /component-definitions/lstm/plan` | LstmArchitecturePlanRequest | LstmArchitecturePlanResult |
| `POST /component-definitions/sac/plan` | SacArchitecturePlanRequest | SacArchitecturePlanResult |
| `POST /component-definitions/transformer/plan` | TransformerArchitecturePlanRequest | TransformerArchitecturePlanResult |
| `POST /component-definitions/validate` | ComponentDefinitionValidationRequest | ComponentDefinitionValidationResult |
| `POST /component-features/cnn/temporal-data/validate` | CnnTemporalDataValidationRequest | CnnTemporalDataValidationResult |
| `POST /component-features/cnn/validate` | CnnFeatureValidationRequest | CnnFeatureValidationResult |
| `POST /composition-designs/pod-gnn/plan` | FieldDesignPlanRequest | FieldDesignPlanResult |
| `POST /composition-designs/pod-lstm/plan` | TemporalDesignPlanRequest | TemporalDesignPlanResult |
| `POST /coupling/conservation` | ConservationRequest | ConservationResponse |
| `POST /coupling/redistribute` | RedistributionRequest | RedistributionResponse |
| `POST /coupling/time-align` | TimeAlignmentRequest | TimeAlignmentResponse |
| `POST /coverage/evaluate` | CoverageRequest | CoverageResponse |
| `GET /coverage/lstm-runs/reports/{report_id}` | 无 | LSTMRunCoverageResponse |
| `GET /coverage/lstm-runs/tasks/{task_id}` | 无 | LSTMCoverageTaskResponse |
| `POST /coverage/lstm-runs/tasks/{task_id}/cancel` | 无 | LSTMCoverageTaskResponse |
| `POST /coverage/lstm-runs/{job_id}/evaluate` | LSTMRunCoverageRequest | LSTMRunCoverageResponse |
| `POST /coverage/lstm-runs/{job_id}/reports` | LSTMRunCoverageRequest | CoverageReportRef |
| `POST /coverage/lstm-runs/{job_id}/tasks` | LSTMCoverageTaskSubmit | LSTMCoverageTaskResponse |
| `POST /coverage/parquet/evaluate` | ParquetCoverageRequest | CoverageSourceResponse |
| `POST /coverage/parquet/reports` | ParquetCoverageRequest | CoverageReportRef |
| `GET /coverage/reports/{report_id}` | 无 | CoverageSourceResponse |
| `GET /coverage/sac-runs/reports/{report_id}` | 无 | SACRunCoverageResponse |
| `POST /coverage/sac-runs/{job_id}/evaluate` | SACRunCoverageRequest | SACRunCoverageResponse |
| `POST /coverage/sac-runs/{job_id}/reports` | SACRunCoverageRequest | CoverageReportRef |
| `POST /coverage/sources/evaluate` | CoverageSourceRequest | CoverageSourceResponse |
| `POST /coverage/sources/reports` | CoverageSourceRequest | CoverageReportRef |
| `POST /datasets/validate` | DatasetValidationRequest | DatasetValidationResult |
| `GET /health` | 无 | Health |
| `GET /jobs` | 无 | JobList |
| `GET /jobs/{job_id}` | 无 | JobInfo |
| `GET /jobs/{job_id}/bundle` | 无 | 实际成功响应为 application/zip 离线包，不是 JSON 对象。 |
| `POST /jobs/{job_id}/cancel` | JobCancelRequest | JobCancelRef |
| `GET /jobs/{job_id}/candidate-parent-validation` | 无 | CandidateParentValidation |
| `POST /jobs/{job_id}/candidates` | IncrementalCandidateSubmit | ProductionOrderRef |
| `POST /jobs/{job_id}/candidates/validate` | IncrementalCandidateSubmit | CandidateValidation |
| `GET /jobs/{job_id}/card` | 无 | object |
| `GET /jobs/{job_id}/checkpoint-validation` | 无 | CheckpointValidation |
| `POST /jobs/{job_id}/cnn-temporal-artifacts/validate` | 无 | CnnTemporalArtifactValidationResult |
| `POST /jobs/{job_id}/cnn-temporal-cleanup/preview` | 无 | CleanupPreviewResult |
| `POST /jobs/{job_id}/cnn-temporal-graph/validate` | CnnTemporalGraphValidationRequest | CnnTemporalGraphValidationResult |
| `POST /jobs/{job_id}/cnn-temporal-semantics/validate` | 无 | CnnTemporalSemanticsValidationResult |
| `POST /jobs/{job_id}/cnn-temporal-source/validate` | CnnTemporalSourceValidationRequest | CnnTemporalSourceValidationResult |
| `GET /jobs/{job_id}/events` | 无 | array<object> |
| `GET /jobs/{job_id}/fmu` | 无 | 实际成功响应为 application/zip 的 FMU 文件，不是 JSON 对象。 |
| `GET /jobs/{job_id}/logs` | 无 | 实际成功响应为 text/event-stream（SSE），不是 JSON；见总规范的重连与终态规则。 |
| `POST /jobs/{job_id}/modal-cleanup/preview` | 无 | CleanupPreviewResult |
| `GET /jobs/{job_id}/model` | 无 | 实际成功响应为 application/octet-stream 模型字节，不是 JSON 对象。 |
| `GET /jobs/{job_id}/references` | 无 | RunReferenceReport |
| `POST /jobs/{job_id}/restart` | JobRestartRequest | JobRestartRef |
| `POST /jobs/{job_id}/restart/validate` | JobRestartRequest | RestartValidation |
| `POST /jobs/{job_id}/retrain` | RetrainRequest | ProductionOrderRef |
| `POST /jobs/{job_id}/retry` | JobRetryRequest | JobRetryRef |
| `POST /jobs/{job_id}/retry/validate` | JobRetryRequest | RetryValidation |
| `POST /jobs/{job_id}/sac-candidates` | SACCandidateSubmit | ProductionOrderRef |
| `POST /jobs/{job_id}/sac-candidates/validate` | SACCandidateValidationRequest | CandidateValidation |
| `GET /jobs/{job_id}/stages` | 无 | array<object> |
| `POST /model-architectures/infer-shapes` | ModelShapeRequest | ModelShapeResult |
| `POST /model-graphs/infer-shapes` | GraphShapeRequest | GraphShapeResult |
| `POST /model-graphs/validate` | ModelGraphValidationRequest | ModelGraphValidationResult |
| `GET /online-drift/contracts` | 无 | object |
| `POST /online-drift/evaluate` | DriftRequest | object |
| `POST /online-drift/parents/{job_id}/evaluate` | ParentCNNDriftRequest | object |
| `GET /online-observations/contracts` | 无 | object |
| `POST /online-observations/evaluate` | OnlineObservationRequest | OnlineObservationResponse |
| `POST /online-observations/parents/{job_id}/candidate-review` | OnlineCandidateReviewRequest | object |
| `POST /online-observations/parents/{job_id}/candidates` | OnlineCandidateAdmissionRequest | ProductionOrderRef |
| `POST /online-observations/parents/{job_id}/evaluate` | OnlineObservationRequest | OnlineObservationResponse |
| `POST /onnx-initializations` | OnnxInitializationCreate | OnnxInitializationRecord |
| `GET /onnx-initializations/{artifact_id}` | 无 | OnnxInitializationRecord |
| `POST /pod-identifications` | IdentificationRequest | IdentificationRegistration |
| `GET /pod-identifications/contracts` | 无 | object |
| `POST /pod-identifications/validate` | IdentificationRequest | IdentificationInspectionReport |
| `GET /pod-identifications/{artifact_id}` | 无 | IdentificationRegistration |
| `GET /pod-identifications/{artifact_id}/model` | 无 | 见媒体类型 |
| `POST /pod-projections` | ProjectionBuildRequest | ProjectionRegistration |
| `GET /pod-projections/contracts` | 无 | object |
| `POST /pod-projections/evaluate` | ProjectionEvaluationRequest | ProjectionEvaluationResponse |
| `POST /pod-projections/validate` | ProjectionInspectionRequest | ProjectionInspectionReport |
| `GET /pod-projections/{artifact_id}` | 无 | ProjectionRegistration |
| `GET /pod-projections/{artifact_id}/model` | 无 | 见媒体类型 |
| `GET /production-orders` | 无 | ProductionOrderList |
| `POST /production-orders` | ProductionOrderSubmit | ProductionOrderRef |
| `POST /production-orders/validate` | ProductionOrderSubmit | ProductionOrderPreflightResult |
| `GET /production-orders/{order_id}` | 无 | object |
| `POST /sensitivity/plan` | SensitivityPlanRequest | SensitivityPlanResponse |
| `GET /sensitivity/reports/{report_id}` | 无 | object |
| `POST /sensitivity/sources/{job_id}/evaluate` | SensitivityEvaluationRequest | object |
| `POST /sensitivity/sources/{job_id}/reports` | SensitivityEvaluationRequest | SensitivityReportRef |
| `POST /sensitivity/sources/{job_id}/tasks` | SensitivityTaskSubmit | SensitivityTaskResponse |
| `GET /sensitivity/tasks/{task_id}` | 无 | SensitivityTaskResponse |
| `POST /sensitivity/tasks/{task_id}/cancel` | 无 | SensitivityTaskResponse |
| `POST /transitions/datasets/evaluate` | TransitionDatasetRequest | TransitionDatasetResponse |
| `POST /transitions/datasets/reports` | TransitionDatasetRequest | BenchmarkReportRef |
| `GET /transitions/datasets/reports/{report_id}` | 无 | TransitionDatasetResponse |
| `POST /transitions/datasets/tasks` | TransitionDatasetTaskSubmit | TransitionDatasetTaskResponse |
| `GET /transitions/datasets/tasks/{task_id}` | 无 | TransitionDatasetTaskResponse |
| `POST /transitions/datasets/tasks/{task_id}/cancel` | 无 | TransitionDatasetTaskResponse |
| `POST /transitions/evaluate` | TransitionRequest | TransitionResponse |
| `POST /transitions/reports` | TransitionRequest | BenchmarkReportRef |
| `GET /transitions/reports/{report_id}` | 无 | TransitionResponse |
| `POST /transitions/tasks` | TransitionTaskSubmit | TransitionTaskResponse |
| `GET /transitions/tasks/{task_id}` | 无 | TransitionTaskResponse |
| `POST /transitions/tasks/{task_id}/cancel` | 无 | TransitionTaskResponse |

## 逐接口调用合同

### `POST /benchmark/evaluate`

评估声明预测值与真值的指标阈值

实现：[dsnnml/service/benchmark_api.py](../../dsnnml/service/benchmark_api.py)。

请求体：`application/json`；必填；`BenchmarkRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /benchmark/reports`

评估并保存声明预测报告

实现：[dsnnml/service/benchmark_api.py](../../dsnnml/service/benchmark_api.py)。

请求体：`application/json`；必填；`BenchmarkRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / BenchmarkReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /benchmark/reports/{report_id}`

校验下载已保存的Benchmark报告

实现：[dsnnml/service/benchmark_api.py](../../dsnnml/service/benchmark_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/benchmark/reports/REPLACE_REPORT_ID"
```

### `GET /benchmark/sources/reports/{report_id}`

校验下载来源绑定Benchmark报告

实现：[dsnnml/service/benchmark_source_api.py](../../dsnnml/service/benchmark_source_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkSourceResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/benchmark/sources/reports/REPLACE_REPORT_ID"
```

### `GET /benchmark/sources/tasks/{task_id}`

查询Benchmark分析任务

实现：[dsnnml/service/benchmark_task_api.py](../../dsnnml/service/benchmark_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/benchmark/sources/tasks/REPLACE_TASK_ID"
```

### `POST /benchmark/sources/tasks/{task_id}/cancel`

取消排队或运行中的Benchmark分析

实现：[dsnnml/service/benchmark_task_api.py](../../dsnnml/service/benchmark_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/sources/tasks/REPLACE_TASK_ID/cancel"
```

### `POST /benchmark/sources/{job_id}/evaluate`

使用固定Parquet评估成功Run的ONNX输出

实现：[dsnnml/service/benchmark_source_api.py](../../dsnnml/service/benchmark_source_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`BenchmarkSourceRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / BenchmarkSourceResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/sources/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /benchmark/sources/{job_id}/reports`

执行并保存来源绑定Benchmark报告

实现：[dsnnml/service/benchmark_source_api.py](../../dsnnml/service/benchmark_source_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`BenchmarkSourceRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / BenchmarkReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/sources/REPLACE_JOB_ID/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /benchmark/sources/{job_id}/tasks`

提交异步Benchmark来源评估

实现：[dsnnml/service/benchmark_task_api.py](../../dsnnml/service/benchmark_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`BenchmarkTaskSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / BenchmarkTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/benchmark/sources/REPLACE_JOB_ID/tasks" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /capabilities/acceptance-metrics`

List Acceptance Metrics

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / AcceptanceMetricCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/acceptance-metrics"
```

### `GET /capabilities/cnn-temporal`

Cnn Temporal Capabilities

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object（开放结构，另见领域合同） |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/cnn-temporal"
```

### `GET /capabilities/cnn-tpe`

查询TPE预检接入合同与本机目录配置状态，不检查数据或训练依赖

实现：[dsnnml/service/tpe_preflight_api.py](../../dsnnml/service/tpe_preflight_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TPEPreflightCapabilities |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/cnn-tpe"
```

### `GET /capabilities/cnn-tpe-multi`

只读查询双目标CNN TPE独立提交/恢复开关与合同，不检查依赖或数据

实现：[dsnnml/service/tpe_preflight_api.py](../../dsnnml/service/tpe_preflight_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TPEMultiCapabilities |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/cnn-tpe-multi"
```

### `GET /capabilities/cnn-tpe-seeded`

只读查询多种子根订单支持与本机启用状态，不检查运行环境

实现：[dsnnml/service/tpe_preflight_api.py](../../dsnnml/service/tpe_preflight_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TPESeededCapabilities |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/cnn-tpe-seeded"
```

### `GET /capabilities/cnn-training-control`

Cnn Training Control Capability

服务配置可用性，不代表具体策略合格或订单获准执行。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/cnn-training-control"
```

### `GET /capabilities/component-designs`

Component Designs

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ComponentDesignCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/component-designs"
```

### `GET /capabilities/components`

List Components

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ComponentCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/components"
```

### `GET /capabilities/dataset-contracts`

获取算法服务支持的数据集文件契约

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / DatasetContractCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/dataset-contracts"
```

### `GET /capabilities/devices`

List Compute Devices

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ComputeDeviceCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/devices"
```

### `GET /capabilities/training-modes`

List Training Modes

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TrainingCapabilities |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/training-modes"
```

### `GET /capabilities/training-parameters`

List Training Parameters

聚合训练入口、同源请求 Schema 和组件参数目录；只读，不授予运行资格。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TrainingParameterCatalog |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/capabilities/training-parameters"
```

### `POST /cnn/tpe/jobs/{job_id}/retry`

维护者启用后的TPE失败恢复；冻结参数不变，登记独立恢复子Run

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`TPERetryRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / JobRetryRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/jobs/REPLACE_JOB_ID/retry" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/multi/jobs/{job_id}/retry`

独立开关启用后的多目标TPE多代失败恢复；冻结配置与累计预算，仅交付不重训，重放不派发

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`TPERetryRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / JobRetryRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/multi/jobs/REPLACE_JOB_ID/retry" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/multi/orders`

独立维护者开关启用后的CPU双目标CNN TPE根订单；默认关闭，固定目标与交付优先级

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

请求体：`application/json`；必填；`MultiTPEOrderSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/multi/orders" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/orders`

维护者显式启用后提交CPU/ONNX独立CNN TPE订单，默认关闭

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

请求体：`application/json`；必填；`TPEOrderSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/orders" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/preflight/configuration`

只读检查TPE配置与运行环境，不读取数据或登记任务

实现：[dsnnml/service/tpe_preflight_api.py](../../dsnnml/service/tpe_preflight_api.py)。

请求体：`application/json`；必填；`TPEConfigurationPreviewRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TPEConfigurationPreview |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/preflight/configuration" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/preflight/data`

在维护者允许目录内隔离检查数据，不登记任务（默认禁用）

实现：[dsnnml/service/tpe_preflight_api.py](../../dsnnml/service/tpe_preflight_api.py)。

请求体：`application/json`；必填；`TPEDataPreviewRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TPEDataPreview |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/preflight/data" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/seeded/jobs/{job_id}/retry`

独立开关启用后的多种子多代失败恢复；支持已证明的训练续接与仅交付，冻结配置且幂等重放不重新派发

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`TPERetryRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / JobRetryRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/seeded/jobs/REPLACE_JOB_ID/retry" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /cnn/tpe/seeded/orders`

独立维护者开关启用后的CPU多种子CNN TPE根订单；默认关闭，恢复使用独立开关和接口

实现：[dsnnml/service/tpe_submission_api.py](../../dsnnml/service/tpe_submission_api.py)。

请求体：`application/json`；必填；`SeededTPEOrderSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 403 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 500 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/cnn/tpe/seeded/orders" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/algorithm/plan`

Plan Algorithm Definition

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`AlgorithmDefinitionPlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / AlgorithmDefinitionPlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/algorithm/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/gnn/plan`

Plan Gnn Architecture

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`GnnArchitecturePlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / GnnArchitecturePlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/gnn/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/lstm/plan`

Plan Lstm Architecture

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`LstmArchitecturePlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / LstmArchitecturePlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/lstm/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/sac/plan`

Plan Sac Architecture

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`SacArchitecturePlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SacArchitecturePlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/sac/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/transformer/plan`

Plan Transformer Architecture

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`TransformerArchitecturePlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransformerArchitecturePlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/transformer/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-definitions/validate`

Validate Component Definition

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`ComponentDefinitionValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ComponentDefinitionValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-definitions/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-features/cnn/temporal-data/validate`

Validate Cnn Temporal Dataset

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`CnnTemporalDataValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnTemporalDataValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-features/cnn/temporal-data/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /component-features/cnn/validate`

Validate Cnn Features

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`CnnFeatureValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnFeatureValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/component-features/cnn/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /composition-designs/pod-gnn/plan`

Plan Pod Gnn Composition

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`FieldDesignPlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / FieldDesignPlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/composition-designs/pod-gnn/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /composition-designs/pod-lstm/plan`

Plan Pod Lstm Composition

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`TemporalDesignPlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TemporalDesignPlanResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/composition-designs/pod-lstm/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coupling/conservation`

IF-01 界面质量/比焓守恒校正

同步 CPU 运算，不创建 Job。recompute 表示结果只可用于诊断，平台不得自动推进下游。

实现：[dsnnml/service/coupling_api.py](../../dsnnml/service/coupling_api.py)。

请求体：`application/json`；必填；`ConservationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ConservationResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coupling/conservation" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coupling/redistribute`

IF-02 抽气口总流量残差重分配

实现：[dsnnml/service/coupling_api.py](../../dsnnml/service/coupling_api.py)。

请求体：`application/json`；必填；`RedistributionRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / RedistributionResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coupling/redistribute" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coupling/time-align`

多速率 Akima 时间对齐及可选积分守恒校正

仅完整时间窗口的离线/批量对齐；不保证因果实时性或任意输入无过冲。不创建 Job。

实现：[dsnnml/service/coupling_api.py](../../dsnnml/service/coupling_api.py)。

请求体：`application/json`；必填；`TimeAlignmentRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TimeAlignmentResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coupling/time-align" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/evaluate`

同步只读样本工况覆盖性分析

实现：[dsnnml/service/coverage_api.py](../../dsnnml/service/coverage_api.py)。

请求体：`application/json`；必填；`CoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CoverageResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /coverage/lstm-runs/reports/{report_id}`

校验下载已保存LSTM Run覆盖报告

实现：[dsnnml/service/lstm_coverage_api.py](../../dsnnml/service/lstm_coverage_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / LSTMRunCoverageResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/coverage/lstm-runs/reports/REPLACE_REPORT_ID"
```

### `GET /coverage/lstm-runs/tasks/{task_id}`

查询LSTM覆盖分析任务

实现：[dsnnml/service/lstm_coverage_task_api.py](../../dsnnml/service/lstm_coverage_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / LSTMCoverageTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/coverage/lstm-runs/tasks/REPLACE_TASK_ID"
```

### `POST /coverage/lstm-runs/tasks/{task_id}/cancel`

取消排队或运行中的LSTM覆盖分析

实现：[dsnnml/service/lstm_coverage_task_api.py](../../dsnnml/service/lstm_coverage_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / LSTMCoverageTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/lstm-runs/tasks/REPLACE_TASK_ID/cancel"
```

### `POST /coverage/lstm-runs/{job_id}/evaluate`

核验成功LSTM Run并分析窗口行覆盖

实现：[dsnnml/service/lstm_coverage_api.py](../../dsnnml/service/lstm_coverage_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`LSTMRunCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / LSTMRunCoverageResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/lstm-runs/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/lstm-runs/{job_id}/reports`

核验并保存LSTM Run覆盖报告

实现：[dsnnml/service/lstm_coverage_api.py](../../dsnnml/service/lstm_coverage_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`LSTMRunCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / CoverageReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/lstm-runs/REPLACE_JOB_ID/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/lstm-runs/{job_id}/tasks`

提交异步LSTM窗口覆盖分析

实现：[dsnnml/service/lstm_coverage_task_api.py](../../dsnnml/service/lstm_coverage_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`LSTMCoverageTaskSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / LSTMCoverageTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/lstm-runs/REPLACE_JOB_ID/tasks" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/parquet/evaluate`

只读分析Parquet显式列和物理行覆盖

实现：[dsnnml/service/coverage_parquet_api.py](../../dsnnml/service/coverage_parquet_api.py)。

请求体：`application/json`；必填；`ParquetCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CoverageSourceResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/parquet/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/parquet/reports`

分析并保存Parquet覆盖报告

实现：[dsnnml/service/coverage_parquet_api.py](../../dsnnml/service/coverage_parquet_api.py)。

请求体：`application/json`；必填；`ParquetCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / CoverageReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/parquet/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /coverage/reports/{report_id}`

校验并下载不可变覆盖报告

实现：[dsnnml/service/coverage_api.py](../../dsnnml/service/coverage_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CoverageSourceResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/coverage/reports/REPLACE_REPORT_ID"
```

### `GET /coverage/sac-runs/reports/{report_id}`

校验并下载已保存的SAC Run绑定覆盖报告

实现：[dsnnml/service/coverage_run_api.py](../../dsnnml/service/coverage_run_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SACRunCoverageResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/coverage/sac-runs/reports/REPLACE_REPORT_ID"
```

### `POST /coverage/sac-runs/{job_id}/evaluate`

只读分析成功SAC Run绑定的初始状态池

实现：[dsnnml/service/coverage_run_api.py](../../dsnnml/service/coverage_run_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SACRunCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SACRunCoverageResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/sac-runs/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/sac-runs/{job_id}/reports`

核验并保存SAC Run绑定覆盖报告

实现：[dsnnml/service/coverage_run_api.py](../../dsnnml/service/coverage_run_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SACRunCoverageRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / CoverageReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/sac-runs/REPLACE_JOB_ID/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/sources/evaluate`

只读分析固定数据制品的条件覆盖

实现：[dsnnml/service/coverage_api.py](../../dsnnml/service/coverage_api.py)。

请求体：`application/json`；必填；`CoverageSourceRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CoverageSourceResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/sources/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /coverage/sources/reports`

分析固定数据来源并原子保存覆盖报告

实现：[dsnnml/service/coverage_api.py](../../dsnnml/service/coverage_api.py)。

请求体：`application/json`；必填；`CoverageSourceRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / CoverageReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/coverage/sources/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /datasets/validate`

预检一个已由外部后端物化到本地的数据集文件

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`DatasetValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / DatasetValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/datasets/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /health`

Health

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / Health |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/health"
```

### `GET /jobs`

List Jobs

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / JobList |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs"
```

### `GET /jobs/{job_id}`

Get Job

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / JobInfo |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID"
```

### `GET /jobs/{job_id}/bundle`

Get Bundle

下载 POD/DMD 或 Krylov/BT 离线交付包；不等同于 ONNX/FMU。

> 解码提示：实际成功响应为 application/zip 离线包，不是 JSON 对象。成功媒体类型见下表；错误响应仍按 JSON 错误合同处理。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/zip / string |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/bundle"
```

### `POST /jobs/{job_id}/cancel`

Cancel Job

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`JobCancelRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / JobCancelRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cancel" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /jobs/{job_id}/candidate-parent-validation`

Validate Candidate Parent

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CandidateParentValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/candidate-parent-validation"
```

### `POST /jobs/{job_id}/candidates`

Create Incremental Candidate

从支持的成功父模型创建候选，含固定 POD/GNN（可选冻结场 PINN）及同网格 POD/LSTM；不修改父 Run、不执行发布。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`IncrementalCandidateSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/candidates" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/candidates/validate`

Validate Incremental Candidate

限时子进程预检候选配置、父权重和新数据；不创建任务、不训练。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`IncrementalCandidateSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CandidateValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/candidates/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /jobs/{job_id}/card`

Get Card

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/card"
```

### `GET /jobs/{job_id}/checkpoint-validation`

Validate Checkpoint Files

只读核对直接节点检查点文件；不保证断点续训，不修改恢复索引。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CheckpointValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/checkpoint-validation"
```

### `POST /jobs/{job_id}/cnn-temporal-artifacts/validate`

Validate Cnn Temporal Artifacts

只读制品摘要预检；不加载模型，不检查反向引用，不授权删除。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnTemporalArtifactValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-artifacts/validate"
```

### `POST /jobs/{job_id}/cnn-temporal-cleanup/preview`

Preview Cnn Temporal Cleanup

只读汇总固定CNN→LSTM的保留组与阻断条件；观察变化不生成计划，不提供隔离/删除授权。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CleanupPreviewResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-cleanup/preview"
```

### `POST /jobs/{job_id}/cnn-temporal-graph/validate`

Validate Cnn Temporal Graph

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`CnnTemporalGraphValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnTemporalGraphValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-graph/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/cnn-temporal-semantics/validate`

Validate Cnn Temporal Semantics

只读核验成功组合特征、来源、完整模型/优化器及最佳权重交付绑定；不重算预测、不训练、不授权恢复或清理。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnTemporalSemanticsValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-semantics/validate"
```

### `POST /jobs/{job_id}/cnn-temporal-source/validate`

Validate Cnn Temporal Source

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`CnnTemporalSourceValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CnnTemporalSourceValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-source/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /jobs/{job_id}/events`

Get Events

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / array<object> |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/events"
```

### `GET /jobs/{job_id}/fmu`

Get Fmu

下载显式请求并通过原生加载/步进校验的 FMI 2.0 CS 包；宿主须安装运行依赖。

> 解码提示：实际成功响应为 application/zip 的 FMU 文件，不是 JSON 对象。成功媒体类型见下表；错误响应仍按 JSON 错误合同处理。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/zip / string |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/fmu"
```

### `GET /jobs/{job_id}/logs`

Stream Logs

> 解码提示：实际成功响应为 text/event-stream（SSE），不是 JSON；见总规范的重连与终态规则。成功媒体类型见下表；错误响应仍按 JSON 错误合同处理。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | text/event-stream / string |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/logs"
```

### `POST /jobs/{job_id}/modal-cleanup/preview`

Preview Modal Cleanup

模态补偿恢复点保留预演；有界只读检查，不授权删除或启动训练。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CleanupPreviewResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/modal-cleanup/preview"
```

### `GET /jobs/{job_id}/model`

Get Model

下载当前 Run 交付的 ONNX 模型。

> 解码提示：实际成功响应为 application/octet-stream 模型字节，不是 JSON 对象。成功媒体类型见下表；错误响应仍按 JSON 错误合同处理。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/octet-stream / string |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/model"
```

### `GET /jobs/{job_id}/references`

Get Run References

同一已提交快照的引用方状态及已知字段有界直接/间接声明；无引用不等于可以删除。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / RunReferenceReport |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/references"
```

### `POST /jobs/{job_id}/restart`

Restart Job

显式从固定模型父重新训练Joint候选；新订单/Run，不是失败续训。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`JobRestartRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / JobRestartRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/restart" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/restart/validate`

Validate Restart

Joint候选无进度失败显式重启预检；不登记、不读取张量。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`JobRestartRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / RestartValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/restart/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/retrain`

Retrain Job

复制配置创建独立fresh单；控制配置默认继承并复验资格，不继承权重、进度、动作或预算。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`RetrainRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 400 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/retrain" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/retry`

Retry Job

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`JobRetryRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / JobRetryRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 400 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/retry" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/retry/validate`

Validate Retry

只读重试受理预检；不创建任务，不保证可断点续训。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`JobRetryRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / RetryValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/retry/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/sac-candidates`

Create Sac Candidate

继承同一最佳回合完整SAC网络，新建CPU/ONNX候选；不覆盖或自动发布父模型。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SACCandidateSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/sac-candidates" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /jobs/{job_id}/sac-candidates/validate`

Validate Sac Candidate

只读SAC父/新数据隔离预检；conditional仍须提交时重新校验。

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SACCandidateValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / CandidateValidation |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/sac-candidates/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /jobs/{job_id}/stages`

Get Stages

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / array<object> |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/jobs/REPLACE_JOB_ID/stages"
```

### `POST /model-architectures/infer-shapes`

推导神经模型及POD/DMD/RBF/ROM结构Shape及参数量，不读取数据、不训练

实现：[dsnnml/service/model_shapes_api.py](../../dsnnml/service/model_shapes_api.py)。

请求体：`application/json`；必填；`ModelShapeRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ModelShapeResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/model-architectures/infer-shapes" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /model-graphs/infer-shapes`

解释独立LSTM及训练约束、固定场图、FieldSurrogate、同网格/Joint及冻结CNN→LSTM的真实Shape，不读数据或训练

实现：[dsnnml/service/graph_shapes_api.py](../../dsnnml/service/graph_shapes_api.py)。

请求体：`application/json`；必填；`GraphShapeRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / GraphShapeResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/model-graphs/infer-shapes" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /model-graphs/validate`

Validate Model Graph

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`ModelGraphValidationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ModelGraphValidationResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/model-graphs/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /online-drift/contracts`

查询输入漂移文件与策略合同

与实际读取器共享数组及预算；不代表生产训练数据合同或模型输入认证。

实现：[dsnnml/service/online_drift_api.py](../../dsnnml/service/online_drift_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/online-drift/contracts"
```

### `POST /online-drift/evaluate`

比较固定参考与当前输入窗口的分布

只读CPU隔离，与POD/在线观测共享每应用进程单槽，子进程30秒，请求/报告各2MiB。零Run、不推理/训练/发布；不认证模型绑定、真实来源、显著性或模型精度。外部接入方负责本地来源访问授权。

实现：[dsnnml/service/online_drift_api.py](../../dsnnml/service/online_drift_api.py)。

请求体：`application/json`；必填；`DriftRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-drift/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /online-drift/parents/{job_id}/evaluate`

绑定服务CNN父订单并核对漂移输入网格

参数和参考训练数据由服务父订单选择，不能由请求替换。只读隔离核对固定网格点，不推理/训练/发布；不认证单位或真实采样来源。

实现：[dsnnml/service/online_drift_api.py](../../dsnnml/service/online_drift_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`ParentCNNDriftRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-drift/parents/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /online-observations/contracts`

查询在线观测专用文件合同与边界

与实际NPZ读取器共享数组/预算规则，仅只读外供预测评估；不是通用datasets/validate或生产订单准入。

实现：[dsnnml/service/online_observation_api.py](../../dsnnml/service/online_observation_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/online-observations/contracts"
```

### `POST /online-observations/evaluate`

核对外供预测来源并评估标签误差

同步CPU隔离评估，与POD共享单应用进程单槽、30秒；请求/报告各2MiB。无推理/训练/登记/订单/Run，不验证ONNX有效性或预测出处；外部接入层负责来源访问授权。缺标签不是正常，建议不是执行许可。

实现：[dsnnml/service/online_observation_api.py](../../dsnnml/service/online_observation_api.py)。

请求体：`application/json`；必填；`OnlineObservationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / OnlineObservationResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-observations/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /online-observations/parents/{job_id}/candidate-review`

只读汇总CNN在线候选与直接父历史声明

复用父观测评估和候选文件预检；核对不可变父订单与样本声明，不认证真实来源/数值映射/完整祖先历史，不创建训练任务。

实现：[dsnnml/service/online_observation_api.py](../../dsnnml/service/online_observation_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`OnlineCandidateReviewRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-observations/parents/REPLACE_JOB_ID/candidate-review" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /online-observations/parents/{job_id}/candidates`

Create Reviewed Online Candidate

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`OnlineCandidateAdmissionRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-observations/parents/REPLACE_JOB_ID/candidates" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /online-observations/parents/{job_id}/evaluate`

绑定服务内成功父Run并只读评估观测

复用候选父来源检查，评估前后复核Run/配方/原生快照/ONNX字节；外供模型副本必须同摘要。不证明预测执行或候选准入，不创建任务、不训练。

实现：[dsnnml/service/online_observation_api.py](../../dsnnml/service/online_observation_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`OnlineObservationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / OnlineObservationResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/online-observations/parents/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /onnx-initializations`

验证并登记受控CNN初始化制品

同步有界CPU验证及两行一步探针；不创建Job。默认无包装网格CNN，可选择fixed_source_constants保留源固定统计；展平源另须显式source_input_layout=flat_channel_first_c_order，仅受控单Reshape，不推断布局或原训练目标。每次成功新建登记，非幂等；不支持任意ONNX、GPU或网络下载。

实现：[dsnnml/service/onnx_import_api.py](../../dsnnml/service/onnx_import_api.py)。

请求体：`application/json`；必填；`OnnxInitializationCreate`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / OnnxInitializationRecord |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/onnx-initializations" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /onnx-initializations/{artifact_id}`

查询已登记的初始化制品

实现：[dsnnml/service/onnx_import_api.py](../../dsnnml/service/onnx_import_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `artifact_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / OnnxInitializationRecord |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/onnx-initializations/REPLACE_ARTIFACT_ID"
```

### `POST /pod-identifications`

辨识、验收并登记固定基底离散模型

同步CPU子进程，单应用进程与POD投影共享单槽，30秒上限。拟合离散仿射算子，不训练基底、不创建订单/Run。非幂等，响应未知请勿盲目重试；外部接入层负责来源授权。

实现：[dsnnml/service/pod_identification_api.py](../../dsnnml/service/pod_identification_api.py)。

请求体：`application/json`；必填；`IdentificationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / IdentificationRegistration |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/pod-identifications" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /pod-identifications/contracts`

查询辨识专用数据合同与预算

与实际NPZ读取器共用数组规则；不是通用数据校验或生产图准入声明。

实现：[dsnnml/service/pod_identification_api.py](../../dsnnml/service/pod_identification_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-identifications/contracts"
```

### `POST /pod-identifications/validate`

只校验固定基底辨识的输入与数值前提

同步限时CPU子进程，与原POD计算共享每进程单槽；子进程30秒上限，父进程复核来源字节，不保证端到端30秒。检查组互斥/去重/预算及基底正交、仅训练设计矩阵SVD；不拟合权重、不登记制品、不创建订单/Run。报告不批准正式执行或业务交付；正式辨识仍重验。忙时不排队、不自动重试；只读取已授权本地固定文件。

实现：[dsnnml/service/pod_identification_api.py](../../dsnnml/service/pod_identification_api.py)。

请求体：`application/json`；必填；`IdentificationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / IdentificationInspectionReport |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/pod-identifications/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /pod-identifications/{artifact_id}`

查询辨识制品及来源报告

实现：[dsnnml/service/pod_identification_api.py](../../dsnnml/service/pod_identification_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `artifact_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / IdentificationRegistration |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-identifications/REPLACE_ARTIFACT_ID"
```

### `GET /pod-identifications/{artifact_id}/model`

下载已校验的离散辨识模型包

实现：[dsnnml/service/pod_identification_api.py](../../dsnnml/service/pod_identification_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `artifact_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | Successful Response |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-identifications/REPLACE_ARTIFACT_ID/model"
```

### `POST /pod-projections`

构建并登记POD源算子投影制品

同步CPU构建，不训练或创建Run。成功即新登记，非幂等，请勿在响应未知时盲目重试。

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

请求体：`application/json`；必填；`ProjectionBuildRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / ProjectionRegistration |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/pod-projections" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /pod-projections/contracts`

查询POD投影专用数据合同

与投影数值读取器共用数组及大小规则；不是训练图组件输入合同，也不授予生产订单资格。

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-projections/contracts"
```

### `POST /pod-projections/evaluate`

评估固定POD投影的自由轨迹预测误差

同步只读CPU子进程，单应用进程单槽、限时30秒，不训练、不创建订单/Run、不登记模型；来源访问授权由外部接入层负责。

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

请求体：`application/json`；必填；`ProjectionEvaluationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ProjectionEvaluationResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/pod-projections/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /pod-projections/validate`

只核验投影输入、数值前提及实际包身份

读取固定源/基底/轨迹，在共享单槽CPU子进程中实际构建并回读投影包，比对轨迹声明摘要；不拟合、不自由推进、不评估误差、不保存或登记包、不创建订单/Run。子进程30秒，父进程重读来源不含在时限内，不是端到端SLA。忙不排队，不接受客户端通过证明；来源访问授权由外部接入层负责，结果不是完整提交或业务资格。

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

请求体：`application/json`；必填；`ProjectionInspectionRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ProjectionInspectionReport |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/pod-projections/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /pod-projections/{artifact_id}`

查询投影登记及来源

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `artifact_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ProjectionRegistration |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-projections/REPLACE_ARTIFACT_ID"
```

### `GET /pod-projections/{artifact_id}/model`

下载已核验摘要的投影ZIP

实现：[dsnnml/service/pod_projection_api.py](../../dsnnml/service/pod_projection_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `artifact_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | Successful Response |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/pod-projections/REPLACE_ARTIFACT_ID/model"
```

### `GET /production-orders`

List Production Orders

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ProductionOrderList |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/production-orders"
```

### `POST /production-orders`

Submit Production Order

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`ProductionOrderSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / ProductionOrderRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 400 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/production-orders" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /production-orders/validate`

统一预检完整生产训练订单，不创建订单或启动训练

Check datasets including temporary, version-pinned S3 reads without creating a Run.

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

请求体：`application/json`；必填；`ProductionOrderSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / ProductionOrderPreflightResult |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/production-orders/validate" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /production-orders/{order_id}`

Get Production Order

实现：[dsnnml/service/app.py](../../dsnnml/service/app.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `order_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/production-orders/REPLACE_ORDER_ID"
```

### `POST /sensitivity/plan`

只读规划敏感性采样及预算

不访问文件、模型仓或推理器，不创建任务、不训练；只验证请求字段和累计预测行数。

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

请求体：`application/json`；必填；`SensitivityPlanRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SensitivityPlanResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/sensitivity/plan" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /sensitivity/reports/{report_id}`

读取并校验已保存的敏感性报告

校验内容摘要后返回JSON附件；不重新推理或要求原模型仍存在。

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/sensitivity/reports/REPLACE_REPORT_ID"
```

### `POST /sensitivity/sources/{job_id}/evaluate`

对成功Run交付的向量ONNX进行只读敏感性评估

读取服务选定的ONNX并固定摘要，CPU子进程最多30秒，完成后重验来源；无状态二维输入、单行推理和显式输出列。同步返回报告、不持久化、不创建Run；非内存沙箱或精度认证。

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SensitivityEvaluationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / object |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/sensitivity/sources/REPLACE_JOB_ID/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /sensitivity/sources/{job_id}/reports`

同步评估并保存不可变敏感性报告

执行同一有界评估后原子保存报告，不创建训练Run；不是异步分析任务，不提供HTTP取消或重试幂等键。

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SensitivityEvaluationRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / SensitivityReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/sensitivity/sources/REPLACE_JOB_ID/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /sensitivity/sources/{job_id}/tasks`

提交可查询和取消的异步敏感性分析

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `job_id` | path | 是 | string | — | 见路径/Schema |

请求体：`application/json`；必填；`SensitivityTaskSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / SensitivityTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/sensitivity/sources/REPLACE_JOB_ID/tasks" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /sensitivity/tasks/{task_id}`

查询分析任务状态

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SensitivityTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/sensitivity/tasks/REPLACE_TASK_ID"
```

### `POST /sensitivity/tasks/{task_id}/cancel`

取消排队或运行中的分析任务

实现：[dsnnml/service/sensitivity_api.py](../../dsnnml/service/sensitivity_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / SensitivityTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/sensitivity/tasks/REPLACE_TASK_ID/cancel"
```

### `POST /transitions/datasets/evaluate`

以固定Parquet评估双模型平滑输出

实现：[dsnnml/service/transition_dataset_api.py](../../dsnnml/service/transition_dataset_api.py)。

请求体：`application/json`；必填；`TransitionDatasetRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionDatasetResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/datasets/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /transitions/datasets/reports`

执行并保存数据集绑定平滑报告

实现：[dsnnml/service/transition_dataset_api.py](../../dsnnml/service/transition_dataset_api.py)。

请求体：`application/json`；必填；`TransitionDatasetRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / BenchmarkReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/datasets/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /transitions/datasets/reports/{report_id}`

校验下载数据集绑定平滑报告

实现：[dsnnml/service/transition_dataset_api.py](../../dsnnml/service/transition_dataset_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionDatasetResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/transitions/datasets/reports/REPLACE_REPORT_ID"
```

### `POST /transitions/datasets/tasks`

提交异步Transition来源评估

实现：[dsnnml/service/transition_dataset_task_api.py](../../dsnnml/service/transition_dataset_task_api.py)。

请求体：`application/json`；必填；`TransitionDatasetTaskSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / TransitionDatasetTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/datasets/tasks" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /transitions/datasets/tasks/{task_id}`

查询Transition分析任务

实现：[dsnnml/service/transition_dataset_task_api.py](../../dsnnml/service/transition_dataset_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionDatasetTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/transitions/datasets/tasks/REPLACE_TASK_ID"
```

### `POST /transitions/datasets/tasks/{task_id}/cancel`

取消排队或运行中的Transition分析

实现：[dsnnml/service/transition_dataset_task_api.py](../../dsnnml/service/transition_dataset_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionDatasetTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/datasets/tasks/REPLACE_TASK_ID/cancel"
```

### `POST /transitions/evaluate`

评估两个成功Run的平滑输出，不切换会话

实现：[dsnnml/service/transition_api.py](../../dsnnml/service/transition_api.py)。

请求体：`application/json`；必填；`TransitionRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/evaluate" -H "Content-Type: application/json" --data-binary @request.json
```

### `POST /transitions/reports`

执行并保存平滑评估报告

实现：[dsnnml/service/transition_api.py](../../dsnnml/service/transition_api.py)。

请求体：`application/json`；必填；`TransitionRequest`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 201 | application/json / BenchmarkReportRef |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/reports" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /transitions/reports/{report_id}`

校验并下载平滑评估报告

实现：[dsnnml/service/transition_api.py](../../dsnnml/service/transition_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `report_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |
| 504 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/transitions/reports/REPLACE_REPORT_ID"
```

### `POST /transitions/tasks`

提交异步Transition来源评估

实现：[dsnnml/service/transition_task_api.py](../../dsnnml/service/transition_task_api.py)。

请求体：`application/json`；必填；`TransitionTaskSubmit`。

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 202 | application/json / TransitionTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/tasks" -H "Content-Type: application/json" --data-binary @request.json
```

### `GET /transitions/tasks/{task_id}`

查询Transition分析任务

实现：[dsnnml/service/transition_task_api.py](../../dsnnml/service/transition_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X GET "${BASE_URL}/transitions/tasks/REPLACE_TASK_ID"
```

### `POST /transitions/tasks/{task_id}/cancel`

取消排队或运行中的Transition分析

实现：[dsnnml/service/transition_task_api.py](../../dsnnml/service/transition_task_api.py)。

| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |
|---|---|---|---|---|---|
| `task_id` | path | 是 | string | — | 见路径/Schema |

| HTTP 状态 | 媒体类型 / 数据结构 |
|---|---|
| 200 | application/json / TransitionTaskResponse |
| 404 | application/json / ApiErrorResponse |
| 405 | application/json / ApiErrorResponse |
| 422 | application/json / ApiErrorResponse |
| 409 | application/json / ApiErrorResponse |
| 503 | application/json / ApiErrorResponse |

调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：

```bash
curl -i -X POST "${BASE_URL}/transitions/tasks/REPLACE_TASK_ID/cancel"
```

## 字段 Schema 索引

类型名对应 `openapi.json#/components/schemas/<类型名>`。嵌套类型按名称继续查本节；条件组合以 JSON 原文为准。

### `AcceptanceCriterionSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `criterion_id` | 是 | string | minLength=1; maxLength=128; pattern="^[A-Za-z0-9][A-Za-z0-9._-]*$" | 生产单内唯一且随快照冻结的验收规则 ID |
| `metric` | 是 | string | — | 来自验收指标能力目录的稳定指标名 |
| `operator` | 是 | string | enum=["gte", "lte"] | 显式比较方向，必须与指标目录一致 |
| `threshold` | 是 | number | — | 有限数值阈值；拒绝布尔值、字符串及 NaN/Infinity |
| `scope` | 是 | string | — | end_to_end 或 output.<variable>；至少一个端到端规则必须为必选 |
| `unit` | 是 | string | minLength=1 | 显式单位；物理量单位须匹配 ArtifactRef.metadata.variable_units |
| `required` | 否 | boolean | default=true | 必选规则失败会阻止发布；可选规则失败仅形成告警 |

### `AcceptanceMetricCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `requires_metric_validity` | 是 | boolean | — | 是否要求同一评估报告提供机器可读的指标有效性证据；不能由前端自行声明合格 |
| `description_zh` | 是 | string | — | 该指标验收资格的中文说明 |
| `metric` | 是 | string | — | 稳定指标名；生产单不得提交目录外的名称 |
| `operator` | 是 | string | enum=["gte", "lte"] | 该指标固定的通过方向：gte 为不低于，lte 为不高于 |
| `unit_policy` | 是 | string | enum=["fixed", "output_variable", "output_variable_squared"] | 单位规则：fixed 使用 fixed_unit；output_variable 从数据 ArtifactRef 的 metadata.variable_units 校验；squared 使用变量单位平方 |
| `fixed_unit` | 是 | string | — | 固定单位；动态物理单位指标为空字符串 |
| `supported_scopes` | 是 | array<string> | — | 允许的作用域模板：end_to_end 和/或 output.* |

### `AcceptanceMetricCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 验收指标能力目录 Schema 版本 |
| `criteria_versions` | 是 | array<string> | — | 服务接受的生产单验收规则版本 |
| `scope_patterns` | 是 | array<string> | — | v2 作用域格式；output.<variable> 中变量名来自数据契约 |
| `metrics` | 是 | array<AcceptanceMetricCapability> | — | 指标、方向、单位策略和作用域目录 |

### `AlgorithmDefinitionPlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | 已校验并带摘要的非神经网络派生配置定义 |
| `dimensions` | 是 | object | — | 算法专属尺寸对象；只接受明确整数，不读取文件。POD/DMD用samples/features；LTI用states/inputs/outputs；RBF用source_points/target_points/coordinate_dim/fit_samples |

### `AlgorithmDefinitionPlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅配置及尺寸通过；不是拟合成功或生产资格 |
| `plan` | 否 | object / null | — | 数组元素规模和必须另验的数据条件；不是内存峰值保证 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 派生配置已接通独立CPU拟合；不是当前数据或生产单资格 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存组件、不读取数据、不拟合、不创建任务 |
| `error_items` | 否 | array<ApiError> | — | 定义、身份或尺寸错误 |

### `ApiError`

稳定的业务错误对象，作为响应 ``error`` 字段返回。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `code` | 是 | string | — | 稳定错误码；调用方应按此字段分支 |
| `message` | 是 | string | — | 面向人的错误摘要；不得作为程序分支条件 |
| `location` | 否 | ErrorLocation | — | 可定位到字段、节点、阶段或组件的位置 |
| `suggestion` | 否 | string | default="" | 推荐处理方式；仅作用户提示 |
| `retryable` | 否 | boolean | default=false | 修正外部条件后是否适合重试 |
| `details` | 否 | object | — | 可扩展诊断信息；消费者必须容忍未知键 |

### `ApiErrorResponse`

The sole handled HTTP error envelope.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `error` | 是 | ApiError | — | 供后端和前端稳定消费的结构化错误对象 |

### `ArtifactQuarantine`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | default="" | 隔离记录 Schema 版本 |
| `quarantined_at` | 否 | string | default="" | 完成隔离的 ISO 8601 时间；未发生时为空 |
| `reason` | 否 | string | default="" | 触发隔离的原因，例如 canceled 或 timeout |
| `safe_point` | 否 | string | default="" | Runner 最后确认的安全停止点 |
| `complete` | 否 | boolean | default=true | 是否成功隔离所有不应公开的最终交付物 |
| `manifest_error` | 否 | string | default="" | 隔离清单写入错误；成功时为空 |
| `entries` | 否 | array<ArtifactQuarantineEntry> | — | 逐文件隔离结果 |

### `ArtifactQuarantineEntry`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source` | 是 | string | — | 被隔离产物的原相对位置；仅用于审计 |
| `destination` | 是 | string | — | 隔离后的相对位置；不得作为下载地址 |
| `status` | 是 | string | — | 单个产物的隔离结果 |
| `error` | 否 | string | default="" | 隔离失败原因；成功时为空 |

### `BenchmarkCaseIdentity`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | — | 用例名称。 |
| `sample_count` | 是 | integer | — | 实际参与本用例计算的标量对数量。 |
| `output_name` | 是 | string | — | 声明输出变量名。 |
| `output_unit` | 是 | string | — | 声明输出单位。 |
| `pass_rule` | 是 | string | — | 实际使用的通过规则。 |
| `min_pass` | 是 | integer | — | 实际使用的最少通过指标数。 |

### `BenchmarkCaseResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | — | 用例名称。 |
| `metric_results` | 是 | array<BenchmarkMetricResult> | — | 按请求顺序返回的指标结果。 |
| `passed` | 是 | boolean | — | 按本用例规则判定是否通过。 |

### `BenchmarkExecutionSettings`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `device` | 是 | string | const="cpu" | 本次推理设备，固定CPU。 |
| `inference_batch_size` | 是 | integer | — | 逐行推理，固定整数1。 |
| `cooperative_timeout_seconds` | 是 | integer | — | 内部协作时限秒数；外层另有进程墙钟限制。 |

### `BenchmarkInputCase`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | minLength=1; maxLength=128 | 本请求内唯一用例名称。 |
| `predictions` | 是 | array<integer / number> | minItems=1; maxItems=2048 | 声明预测值；单输出有限标量，不代表服务执行模型。 |
| `targets` | 是 | array<integer / number> | minItems=1; maxItems=2048 | 等长真值；二分类标签必须0/1；相对误差要求非零真值，不限制非零值量纲；R²要求至少两个非恒定真值。 |
| `metrics` | 是 | array<BenchmarkMetric> | minItems=1; maxItems=6 | 不重复的指标及阈值。 |
| `pass_rule` | 否 | string | enum=["all", "any", "atleast"]; default="all" | 全部通过、任一通过、至少min_pass项通过。 |
| `min_pass` | 否 | integer | minimum=1.0; maximum=6.0; default=1 | atleast时不超过指标数；其它规则必须为1。 |
| `output_name` | 是 | string | minLength=1; maxLength=128 | 明确所评估的单输出变量名称。 |
| `output_unit` | 是 | string | minLength=1; maxLength=128 | 声明输出单位；服务不认证单位。 |

### `BenchmarkMetric`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | enum=["r2", "rmse", "mape", "max_rel_error", "f1", "auc"] | 固定指标名；R2/F1/AUC越大越好，其余越小越好。 |
| `threshold` | 是 | integer / number | — | 调用方业务阈值；MAPE为百分数，max_rel_error为比例，RMSE为输出单位。 |

### `BenchmarkMetricResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | enum=["r2", "rmse", "mape", "max_rel_error", "f1", "auc"] | 指标名称。 |
| `value` | 是 | number | — | 有限指标值；具体单位依指标而定。 |
| `threshold` | 是 | integer / number | — | 实际使用的声明阈值。 |
| `direction` | 是 | string | enum=["ge", "le"] | ge为大于等于，le为小于等于。 |
| `passed` | 是 | boolean | — | 该指标是否达到阈值。 |

### `BenchmarkModelIdentity`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_id` | 是 | string | — | 隔离引擎内部登记名，不是业务模型标识。 |
| `model_sha256` | 是 | string | — | 实际执行ONNX完整字节摘要。 |
| `input_dim` | 是 | integer | — | 无状态向量输入维数。 |
| `output_dim` | 是 | integer | — | 模型输出向量维数。 |

### `BenchmarkNumericalEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="registered-onnx-benchmark-v1" | 已登记ONNX实际推理报告版本。 |
| `report` | 是 | BenchmarkResults | — | 实际预测对应的指标及判定结果。 |
| `cases` | 是 | array<BenchmarkCaseIdentity> | — | 逐用例输出语义及样本计数。 |
| `submitted_samples` | 是 | integer | — | 评估的标量预测/真值对总数。 |
| `model_execution_verified` | 是 | boolean | — | true表示已执行固定摘要模型，不表示业务批准。 |
| `dataset_binding_verified` | 是 | boolean | — | 数值层固定false；文件绑定由外层证明。 |
| `training_performed` | 是 | boolean | — | 固定false，只运行推理。 |
| `limitations` | 是 | array<string> | — | 指标定义及未认证事项。 |
| `model` | 是 | BenchmarkModelIdentity | — | 已执行模型身份与维度。 |
| `input_request_sha256` | 是 | string | — | 数值层完整用例请求摘要。 |
| `selections` | 是 | array<BenchmarkSelection> | — | 实际输出列及声明输入语义。 |
| `execution` | 是 | BenchmarkExecutionSettings | — | 推理执行配置。 |
| `report_sha256` | 是 | string | — | 数值报告摘要，外层保留不改写。 |

### `BenchmarkReportRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `report_id` | 是 | string | — | 报告内容摘要与下载标识。 |
| `persisted` | 是 | boolean | — | 保存完成时为true。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不创建训练或分析任务，整数0。 |
| `download_url` | 是 | string | — | 同服务报告下载地址。 |

### `BenchmarkRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `cases` | 是 | array<BenchmarkInputCase> | minItems=1; maxItems=16 | 1至16用例，总样本不超过8192；逐用例评估，不跨输出聚合。 |

### `BenchmarkResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="declared-prediction-benchmark-v1" | 声明预测评估报告版本。 |
| `report` | 是 | BenchmarkResults | — | 指标与阈值结果。 |
| `cases` | 是 | array<BenchmarkCaseIdentity> | — | 用例语义与计数。 |
| `submitted_samples` | 是 | integer | — | 所有用例标量对总数。 |
| `model_execution_verified` | 是 | boolean | — | 固定false，未认证模型实际执行。 |
| `dataset_binding_verified` | 是 | boolean | — | 固定false，未绑定可信数据源。 |
| `training_performed` | 是 | boolean | — | 固定false，不运行训练。 |
| `limitations` | 是 | array<string> | — | 中文指标口径和使用限制。 |
| `request_sha256` | 是 | string | — | 含默认值的完整声明请求规范JSON摘要；非来源认证。 |
| `report_sha256` | 是 | string | — | 除本字段外完整报告规范JSON摘要。 |

### `BenchmarkResults`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `cases` | 是 | array<BenchmarkCaseResult> | — | 逐用例结果。 |
| `all_passed` | 是 | boolean | — | 全部用例是否通过；不是生产批准。 |

### `BenchmarkRunEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 成功来源Run标识。 |
| `order_id` | 是 | string | — | 来源所属权威订单标识。 |
| `model_sha256` | 是 | string | — | 当前服务ONNX交付字节摘要。 |
| `model_size_bytes` | 是 | integer | — | 实际交付模型字节数。 |
| `run_state_sha256` | 是 | string | — | 服务Run视图规范摘要。 |
| `order_snapshot_sha256` | 是 | string | — | 磁盘订单原始字节摘要。 |
| `authoritative_order_sha256` | 是 | string | — | 数据库权威订单规范摘要。 |
| `authoritative_run_sha256` | 是 | string | — | 数据库权威Run规范摘要。 |
| `scope` | 是 | string | — | 证据范围为成功服务Run当前交付字节。 |
| `model_contract_checked` | 是 | boolean | — | 读取层固定false，模型合同由数值层解析执行。 |
| `physical_semantics_verified` | 是 | boolean | — | 固定false，不认证物理语义。 |

### `BenchmarkSelection`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | — | 用例名称。 |
| `output_index` | 是 | integer | — | 实际比较的模型输出列，从0开始。 |
| `input_names` | 是 | array<string> | — | 声明输入变量顺序。 |
| `input_units` | 是 | array<string> | — | 声明输入单位顺序。 |

### `BenchmarkServiceEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-benchmark-evaluation-v1" | 服务来源评估报告版本。 |
| `source` | 是 | BenchmarkRunEvidence | — | 计算前后不变的来源Run/订单/交付证据。 |
| `report` | 是 | BenchmarkNumericalEvidence | — | 保留摘要的隔离推理结果。 |
| `input_request_sha256` | 是 | string | — | 固定用例输入摘要。 |
| `model_execution_verified` | 是 | boolean | — | 已核对来源并执行模型，成功为true。 |
| `dataset_binding_verified` | 是 | boolean | — | 该层固定false，数据文件证据在外层。 |
| `training_performed` | 是 | boolean | — | 固定false，不执行训练。 |
| `persisted` | 是 | boolean | — | 原评估快照固定false，保存以回执确认。 |
| `created_jobs` | 是 | integer | minimum=0.0; maximum=0.0 | 不创建训练Run或分析任务，整数0。 |
| `source_scope` | 是 | string | — | 来源权威范围，不等于阶段历史/业务资产认证。 |
| `report_sha256` | 是 | string | — | 服务子报告摘要，外层保留不改写。 |

### `BenchmarkSourceCase`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | minLength=1; maxLength=128 | 评估用例名称。 |
| `metrics` | 是 | array<BenchmarkMetric> | minItems=1; maxItems=6 | 固定指标及声明阈值，指标不可重复。 |
| `pass_rule` | 否 | string | enum=["all", "any", "atleast"]; default="all" | 全部、任一或至少指定数量指标达标。 |
| `min_pass` | 否 | integer | minimum=1.0; maximum=6.0; default=1 | atleast时有效且不超过指标数；其它规则固定1。 |
| `output_index` | 是 | integer | minimum=0.0; maximum=4095.0 | 模型输出向量中用于比较的列下标，从0开始。 |
| `output_name` | 是 | string | minLength=1; maxLength=128 | 声明输出变量名称。 |
| `output_unit` | 是 | string | minLength=1; maxLength=128 | 声明输出单位，不自动认证或换算。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=32 | 按模型输入顺序声明的唯一变量名称。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=32 | 按输入顺序声明单位，长度必须匹配。 |

### `BenchmarkSourceRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 来源Run当前ONNX交付完整字节SHA256，不含前缀。 |
| `artifact` | 是 | ParquetCoverageArtifact | — | 已授权物化的本地固定摘要Parquet，最多8MiB。 |
| `input_columns` | 是 | array<string> | minItems=1; maxItems=32 | 原始输入列名，顺序就是模型输入顺序，不重命名或造窗。 |
| `target_column` | 是 | string | minLength=1; maxLength=128 | 单一真值列名，不能同时作为输入列。 |
| `row_start` | 是 | integer | minimum=0.0 | 包含的物理起始行，不按时间排序。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 不包含的物理结束行；本次最多2048行。 |
| `case` | 是 | BenchmarkSourceCase | — | 模型输出选择、语义和判定规则。 |

### `BenchmarkSourceResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-parquet-benchmark-v1" | 固定Parquet及服务模型来源报告合同。 |
| `evaluation` | 是 | BenchmarkServiceEvidence | — | 完整保留摘要的服务执行证据与实际推理数值子报告。 |
| `dataset` | 是 | CoverageSourceEvidence | — | 实际文件摘要、版本、物理行和列选择证据。 |
| `input_columns` | 是 | array<string> | — | 实际输入列顺序。 |
| `target_column` | 是 | string | — | 实际真值列。 |
| `dataset_binding_verified` | 是 | boolean | — | 成功为true，只验证取值来自固定文件字节。 |
| `dataset_contract_verified` | 是 | boolean | — | 固定false，不认证完整训练数据合同。 |
| `independent_holdout_verified` | 是 | boolean | — | 固定false，不认证训练/测试独立性或无数据泄漏。 |
| `persisted` | 是 | boolean | — | 原评估快照false；保存由单独回执确认。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 评估计算不创建训练Run，整数0；异步分析任务由单独任务回执标识。 |
| `report_sha256` | 是 | string | — | 除本字段外规范JSON摘要。 |

### `BenchmarkTaskResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `task_id` | 是 | string | — | Benchmark分析任务标识，不是训练Run。 |
| `status` | 是 | string | enum=["pending", "running", "canceling", "canceled", "succeeded", "failed"] | 任务状态；重开不自动重跑遗留任务。 |
| `report_id` | 否 | string / null | — | 仅成功任务关联的来源报告摘要。 |
| `error_code` | 否 | string / null | — | 失败代码，不暴露本地路径或原始异常。 |
| `idempotent_replay` | 否 | boolean | default=false | 提交是否重放已有任务；查询和取消为false。 |
| `download_url` | 否 | string / null | — | 成功报告下载地址，与同步报告合同相同。 |

### `BenchmarkTaskSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 来源Run当前ONNX交付完整字节SHA256，不含前缀。 |
| `artifact` | 是 | ParquetCoverageArtifact | — | 已授权物化的本地固定摘要Parquet，最多8MiB。 |
| `input_columns` | 是 | array<string> | minItems=1; maxItems=32 | 原始输入列名，顺序就是模型输入顺序，不重命名或造窗。 |
| `target_column` | 是 | string | minLength=1; maxLength=128 | 单一真值列名，不能同时作为输入列。 |
| `row_start` | 是 | integer | minimum=0.0 | 包含的物理起始行，不按时间排序。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 不包含的物理结束行；本次最多2048行。 |
| `case` | 是 | BenchmarkSourceCase | — | 模型输出选择、语义和判定规则。 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 同键同请求重放原任务；重做失败任务需换键。 |

### `BlackboxConstraintCalculation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="blackbox-residual-shapes-v1" | 黑匣代数约束静态解释，不是新训练接口 |
| `mode` | 是 | string | const="training_and_diagnostics" | 分别描述训练惩罚和测试诊断，不是单次推理调用 |
| `strict_rules` | 是 | boolean | — | 由原配方的incremental/component_definition决定严格规则；不能由请求单独切换 |
| `input_shapes` | 是 | object | — | 物理单位inputs[B,T,F]及同次模型反归一化predictions[B,T,K] |
| `buffer_shapes` | 是 | object | — | 固定Python标量常数的空轴尺寸，不是nn.Module注册buffer |
| `constants` | 是 | object | — | 原构造默认热物性/裕度/eps及固定权重值；只读解释，不是可配置参数接口 |
| `layers` | 是 | array<ShapeLayer> | — | 真实变量选择、残差、排序、规约及聚合；索引为int64，其他数值按现有float32路径解释 |
| `layer_conditions` | 是 | object | — | 符号B的局部输出引用到B<2或B>=2条件；未激活分支不执行，B-1仅在B>=2分支有效 |
| `variable_bindings` | 是 | object | — | 按规则列出每次变量选择的实际列名/索引，避免位置默认值误读 |
| `diagnostic_sources` | 是 | object | — | 已解析规则到局部层输出引用；诊断在测试窗口集合上调用 |
| `training_sources` | 是 | object | — | 启用时unweighted及weighted的局部引用；无有效训练规则或零权时为空，不伪造训练调用 |
| `output_shapes` | 是 | object | — | 每项已解析诊断残差均为标量[] |
| `training_output_shapes` | 是 | object | — | 启用时两项训练聚合输出为标量[]，否则为空 |
| `requested_equations` | 是 | array<string> | — | 图执行器合并、裁剪空白并去重后的请求规则 |
| `resolved_equations` | 是 | array<string> | — | 真正完成变量绑定的规则，不含跳过项 |
| `training_equations` | 是 | array<string> | — | 原工厂的训练规则列表；严格模式mass_conservation只诊断，普通模式仍列入 |
| `penalty_enabled` | 是 | boolean | — | 有有效训练规则且权重大于零；只说明损失分支，不授予训练许可 |
| `parameter_count` | 是 | integer | const=0 | 固定规则不增加可学习参数 |
| `warnings` | 是 | array<string> | — | 原普通工厂的缺变量/未知规则跳过说明，保留原文本；严格模式不允许跳过 |
| `formulations` | 是 | object | — | 中文真实公式说明及物理边界，SFC实际为相对误差而非log_space |
| `limitations` | 是 | array<string> | — | 训练/诊断、单位、默认常数、符号分支和非生产许可边界 |

### `BlackboxVariableBinding`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `index` | 是 | integer | — | 有序输入或输出末轴的零基实际列号 |
| `variable_name` | 是 | string | — | 该列的实际变量名；普通能量规则位置回退时可能不叫Wf，不能据此确认物理适用 |

### `CNNControlPolicyReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `policy_id` | 是 | string | minLength=1; maxLength=128 | 已登记控制策略ID；不是任意文件路径 |
| `policy_version` | 是 | string | minLength=1; maxLength=128 | 不可变策略版本 |
| `policy_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 原始ONNX策略字节的SHA-256摘要，小写十六进制 |
| `target_component` | 是 | string | const="CNNFieldEncoder" | 目标组件；首版仅支持独立CNN |
| `architecture_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 解析后CNN架构、输入输出变量及网格形状摘要 |
| `initial_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 完整初始控制计划摘要，必须与本次训练参数一致 |
| `qualification_version` | 是 | string | minLength=1; maxLength=128 | 服务端维护者资格记录版本；引用版本不代表已获资格 |

### `CNNDriftFeatureMapping`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `feature_name` | 是 | string | minLength=1; maxLength=128 | 与漂移features同序的特征名称 |
| `channel` | 是 | string | minLength=1; maxLength=128 | 父CNN输入通道名，按保存的input_variables核对 |
| `spatial_index` | 是 | array<integer> | minItems=1; maxItems=3 | 零起始空间位置，1D为[L]、2D为[H,W]、3D为[D,H,W]；不池化 |

### `CNNLearningRateControl`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `warmup` | 是 | integer | minimum=1.0 | 预热完整epoch数；预热期间不由策略调整学习率 |
| `interval` | 是 | integer | minimum=1.0 | 策略决策间隔epoch数；首个决策边界为warmup+interval且须早于最后epoch |
| `minimum` | 是 | number | exclusiveMinimum=0.0 | 允许的学习率下界；须覆盖初始学习率 |
| `maximum` | 是 | number | exclusiveMinimum=0.0 | 允许的学习率上界；必须严格大于下界 |
| `fallback` | 否 | string | enum=["stop", "hold_last"]; default="stop" | 异常策略动作处理：stop停止并保留检查点；hold_last沿用上一学习率，不自动裁剪 |

### `CNNTrainingControl`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | minLength=1; maxLength=128 | 受控CNN节点ID，必须精确匹配独立CNN配方 |
| `control` | 是 | CNNLearningRateControl | — | 冻结的学习率控制配置；epochs和初始lr继续取配方参数，不能在此重复指定 |
| `policy_reference` | 是 | CNNControlPolicyReference | — | 已登记策略的完整固定引用；服务端仍须复验登记字节和当前资格 |
| `budget_seconds` | 是 | integer | minimum=1.0; maximum=3600.0 | 本单根Run累计训练预算，整数秒1～3600；失败重试不得重置，不包含策略兼容预检许可 |

### `CandidateAssessmentFileValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | — | 已检查的评估数据制品 ID，不包含服务端文件路径 |
| `checksum` | 是 | string | — | 已通过读前/读后验证的声明 SHA-256；不证明来源独立 |
| `test_samples` | 是 | integer | minimum=1.0 | test/holdout 观测数；CNN 为网格样本，LSTM/FieldSurrogate 为窗口步，Transformer 为整窗，GNN 为完整场样本；只检查结构 |
| `sample_unit` | 否 | string | enum=["sample", "window_step", "window", "field_sample", "next_field_target"]; default="sample" | 计数单位；LSTM/FieldSurrogate 窗口步不是去重时间点，FieldSurrogate 每步为完整密场且未乘节点数；GNN 场样本不是节点数，同网格 next_field_target 表示窗口对应的唯一下一时刻完整场 |
| `test_windows` | 否 | integer / null | — | LSTM/Transformer/FieldSurrogate 测试窗口数；可重叠，不证明来源统计独立；CNN 不适用 |

### `CandidateAssessmentSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `retention_data` | 是 | object | — | 旧场景固定 test/holdout 评估引用；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；FieldSurrogate CPU 候选: temporal-field-surrogate-v1 NPZ，须含 condition_variables/field_variables 且粗/密坐标与父模型完全一致。必须有 SHA-256、metadata.dataset_version 和对应变量顺序，GNN 另需 topology，同网格时序场另需有序 point_ids/field_variables |
| `adaptation_data` | 是 | object | — | 新场景评估 ArtifactRef；同样仅 test 切分；父子模型使用同一数据，不参与选优，不自动发布。CNN可在metadata提供sample_provenance（cnn-sample-provenance-v1）；若启用，候选训练/旧评估/新评估三份都须提供同namespace及train/validation/test逐行sample_ids/group_ids，校验行数及声明交叉，不认证真实来源或父训练历史。 |

### `CandidateParentIssue`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `code` | 是 | string | — | 父模型提交前提不满足的稳定原因码 |
| `description_zh` | 是 | string | — | 中文原因，不包含服务端文件路径 |

### `CandidateParentValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 预检报告版本 |
| `job_id` | 是 | string | — | 已检查的父任务 |
| `check_scope` | 是 | string | enum=["submission_prerequisites", "sac_parent_numerical"] | submission_prerequisites仅检查文件/配置不加载张量；sac_parent_numerical在限时隔离进程检查SAC父环境及选优权重，不训练或执行ONNX |
| `eligible` | 是 | boolean | — | 是否通过check_scope指定的本次检查；不代表提交已开放，不保证训练成功、执行环境或新数据兼容 |
| `submission_status` | 否 | string | enum=["not_evaluated", "not_available", "conditional"]; default="not_evaluated" | 提交能力独立于本次检查；受支持运行模式的Joint/SAC父可为conditional，仍需新数据/运行环境及提交重验；SAC仅默认thread+默认节点spawn。不支持模式为not_available，即使eligible=true也不可提交 |
| `parent_eligibility` | 是 | string | const="not_fully_evaluated" | 完整父模型资格仍须执行待检查项 |
| `pending_checks` | 是 | array<string> | — | 训练阶段必须继续执行的检查 |
| `observed_hashes` | 是 | object | — | 本次观察的 SHA-256；不是历史完整性证明或可复用授权令牌 |
| `issues` | 是 | array<CandidateParentIssue> | — | 不满足项；不启动任务、不修改父制品 |

### `CandidateValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `cnn_transfer_plan` | 否 | object / null | — | CNN结构适配的逐键继承/初始化/计数重置及未使用父状态清单；不是权重已加载或函数等价证明 |
| `cnn_update_plan` | 否 | object / null | — | 显式 CNN 更新策略的实际模块/参数/缓冲清单；仅配置预览，不代表已训练；未请求或未完成检查为 null |
| `schema_version` | 是 | string | const="1.0" | 候选文件与配置预检报告版本 |
| `job_id` | 是 | string | — | 父任务 ID，不创建候选任务 |
| `submission_status` | 否 | string | enum=["not_evaluated", "not_available", "conditional"]; default="not_evaluated" | not_evaluated表示未检查提交能力，not_available表示不可提交；受支持模式的FieldSurrogate/Joint/SAC可返回conditional，仍须eligible=true并经提交/运行时复核；SAC仅默认thread+默认节点spawn，不保证成功或质量达标 |
| `resolved_device` | 否 | string / null | — | 设备可用性检查通过后的规范设备名；未通过或未检查为 null，不代表容量足够或资源已预留 |
| `assessment_status` | 否 | string | enum=["not_requested", "not_checked", "files_validated"]; default="not_requested" | 未请求评估、评估文件未全部通过、两份文件检查通过；不表示模型评估完成 |
| `assessment_files` | 否 | object | — | 已通过检查的 retention_data/adaptation_data，失败时可仅有部分结果 |
| `check_scope` | 是 | string | const="candidate_files_and_configuration" | 检查配置、父快照权重/归一化及新增训练数据，不运行训练或 ONNX |
| `eligible` | 是 | boolean | — | 本次文件与配置检查是否通过；不代表完整运行资格、精度达标或发布批准 |
| `checked` | 是 | array<string> | — | 本次已通过的检查阶段；失败时可能仅完成部分检查 |
| `pending_checks` | 是 | array<string> | — | 仍须检查的设备容量、实际运行、评估数据、来源独立性及发布审批 |
| `observed_hashes` | 是 | object | — | 本次读取的父制品与新数据 SHA-256；不是授权令牌，提交/训练会重新校验 |
| `issues` | 是 | array<CandidateParentIssue> | — | 未通过原因；含稳定错误码和中文说明，不含内部路径 |

### `CheckpointNodeValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | — | 原订单节点 ID |
| `component` | 是 | string | — | 算法组件名 |
| `status` | 是 | string | enum=["not_checked", "not_found", "files_verified", "rejected"] | 未检查、未找到、文件通过或文件拒绝；不代表完整恢复资格 |
| `reason` | 是 | string | — | 稳定机器原因码，不包含文件路径 |
| `description_zh` | 是 | string | — | 本次节点检查结果的中文解释 |

### `CheckpointValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 检查报告版本 |
| `job_id` | 是 | string | — | 失败来源任务 ID |
| `check_scope` | 是 | string | const="direct_node_checkpoint_files" | 仅原任务直接节点检查点文件，不递归搜索或加载张量 |
| `status` | 是 | string | enum=["not_checked", "incomplete", "files_verified"] | 范围内检查进展；files_verified 不是可恢复训练保证 |
| `checkpoint_eligibility` | 是 | string | const="not_fully_evaluated" | 训练恢复资格仍需运行期检查 |
| `nodes` | 是 | array<CheckpointNodeValidation> | — | 支持的训练节点逐项观察，可包含部分结果 |
| `pending_checks` | 是 | array<string> | — | 仍需执行的指纹、训练状态和数据检查 |
| `excluded_scopes` | 是 | array<string> | — | 本接口不覆盖的搜索候选、阶段复用和其他来源 |
| `issues` | 是 | array<CandidateParentIssue> | — | 检查未完成的原因及中文提示 |

### `CleanupPreviewResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 源码未声明；参见专题/领域校验，不推断业务含义 |
| `job_id` | 是 | string | — | 预演目标Run |
| `status` | 否 | string | const="blocked"; default="blocked" | 当前仅解释阻断条件，没有可执行计划 |
| `cleanup_allowed` | 否 | boolean | const=false; default=false | 不授权清理 |
| `execution_supported` | 否 | boolean | const=false; default=false | 无清理执行能力 |
| `observations_atomic` | 否 | boolean | const=false; default=false | 文件与数据库检查不是原子快照或锁 |
| `estimated_reclaimable_bytes` | 否 | null | — | 不计算可释放空间；null不是0字节 |
| `checks` | 否 | object | — | 检查状态、错误码及引用声明数量，不复制原文件或数据库记录 |
| `blockers` | 否 | array<object> | — | 阻断代码、description_zh中文原因及相关未验证范围 |
| `retention_plan` | 否 | object / null | — | 固定CNN→LSTM的非执行性保留组、已提交引用状态计数和隔离前置缺口；不是实际文件清单、移动目标或批准凭据，其它合同可为null |
| `description_zh` | 是 | string | — | 预演范围说明 |

### `CnnEwcRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `old_training_data` | 是 | object | — | 父模型原训练数据ArtifactRef；固定版本、摘要及物理轴；摘要必须匹配父原生快照，只取train，不用评估数据拟合 |
| `lambda_ewc` | 是 | number | exclusiveMinimum=0.0 | EWC惩罚强度，有限正数；越大越限制偏离父权重，不保证降低遗忘 |
| `sample_count` | 是 | integer | minimum=1.0; maximum=1024.0 | 旧train按存储顺序前N行，不能超过实际行数；输入目标合计最多100万元素 |
| `batch_size` | 是 | integer | minimum=1.0; maximum=32.0 | 重要性估计批量；统计为批次均值MSE梯度平方的等权均值，非逐样本Fisher；与候选训练批量独立 |

### `CnnFeatureValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `parameters` | 是 | object | — | 仅结构字段：input_variables/output_variables及空间轴（一维grid_length、二维grid_height/grid_width、三维再加grid_depth），可选channels/kernel_size或component_definition；1D/3D必须使用含spatial_dimension的自定义定义；不含训练、HPO、incremental或文件路径 |

### `CnnFeatureValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅特征结构合同有效，不表示权重、数据或组合训练通过 |
| `feature_contract` | 否 | object / null | — | 真实池化特征形状和语义，不是可连线的生产端口 |
| `error_items` | 否 | array<ApiError> | — | 结构校验失败原因；不读文件、不训练、不创建任务 |

### `CnnModuleMapping`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source` | 是 | string | pattern="^(head\|blocks\\.(0\|[1-9][0-9]*))$" | 父模块ID：blocks.N或head；完整模块，不支持张量切片或单键猜测匹配 |
| `target` | 是 | string | pattern="^(head\|blocks\\.(0\|[1-9][0-9]*))$" | 目标模块ID：blocks.N或head；要求局部结构、类型、形状完全兼容；一对一映射 |

### `CnnTemporalArtifactValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 源码未声明；参见专题/领域校验，不推断业务含义 |
| `job_id` | 是 | string | — | 被只读检查的Run编号 |
| `status` | 是 | string | enum=["not_checked", "files_verified", "invalid", "incomplete"] | 未检查/指定范围文件摘要一致/无效/预算内未完成；不是可恢复或可删除结论 |
| `check_scope` | 是 | string | const="registered_delivery_and_recovery_files" | 登记交付、内部副本、恢复点文件及运行配置/特征摘要/声明身份关联；不载入模型 |
| `files` | 否 | array<object> | — | 已核验的相对路径、文件字节数及SHA-256；不含文件内容 |
| `source_files` | 否 | array<object> | — | 来源CNN的记录、阶段及模型文件摘要；只核对当前凭据，不重算冻结编码身份或验证张量 |
| `issues` | 否 | array<object> | — | 机器错误码及description_zh中文说明 |
| `cleanup_allowed` | 否 | boolean | const=false; default=false | 本接口永不授权清理 |
| `references_checked` | 否 | boolean | const=false; default=false | 未扫描来源及反向引用 |
| `pending_checks` | 是 | array<string> | — | 模型及特征数组语义、实际来源/数据、未知文件及实际恢复等未检查项 |
| `description_zh` | 是 | string | — | 中文范围说明 |

### `CnnTemporalDataValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | object | — | 本地NPZ的版本及SHA-256固定ArtifactRef；metadata含cnn-grid-sequence-v1及input_variables/target_variables |
| `parameters` | 是 | object | — | 有序输入/目标变量、网格高宽、sequence_length、stride及sample_period_seconds；范围见capabilities/cnn-temporal |

### `CnnTemporalDataValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 文件/时间/切分/窗口校验结果，不等于来源模型或生产训练资格 |
| `report` | 否 | object / null | — | 成功时返回数据身份、各切分有效窗口数及未验收边界；不返回原数组 |
| `error_items` | 否 | array<ApiError> | — | 读取/语义错误，不修改输入或创建任务 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 服务支持固定冻结CNN→LSTM的CPU/ONNX生产；不表示本请求valid、已训练或已获发布批准 |

### `CnnTemporalGraphValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | object | — | 固定版本/摘要的原始五数组时序NPZ ArtifactRef，不是特征缓存或模型文件 |
| `recipe_snapshot` | 是 | object | — | 冻结CNN来源→可训练LSTM的完整两节点配方；范围见capabilities/cnn-temporal.graph_contract；不是生产提交 |

### `CnnTemporalGraphValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 完整受控图、来源/数据和LSTM参数规模预检通过，不等于运行资源准入或生产可训练 |
| `report` | 否 | object / null | — | 来源/数据证据、补齐默认值的配方、recipe_identity及真实特征维/可训练参数数；不返回原始数据或本地路径 |
| `error_items` | 否 | array<ApiError> | — | 读取/语义错误，不修改输入或创建任务 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 服务支持固定冻结CNN→LSTM的CPU/ONNX生产；不表示本请求valid、已训练或已获发布批准 |

### `CnnTemporalSemanticsValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.1"; default="1.1" | 限定语义检查报告结构版本；1.1增加完整模型/优化器及最佳权重交付绑定 |
| `job_id` | 是 | string | — | 被只读检查的成功组合Run编号 |
| `status` | 是 | string | enum=["not_checked", "semantics_verified", "invalid", "incomplete"] | 未检查/限定语义范围通过/无效/未完成；不表示完整可恢复 |
| `check_scope` | 是 | string | const="feature_source_model_and_optimizer" | 特征结构、原数据、冻结CNN来源、完整LSTM模型/Adam/随机状态及最佳权重交付绑定；不实际恢复 |
| `model_identity` | 否 | string / null | — | 从已验证最佳权重和训练上下文重建的交付模型身份；未通过为null |
| `checks` | 否 | array<string> | — | 本次已核验的范围；不是生产或清理许可 |
| `feature_shape` | 否 | array<integer> / null | — | 已核验特征形状[帧数,特征宽度]；两个正整数，float32总字节不超过64MiB，不含数值 |
| `source_identity` | 否 | string / null | — | 已重验的固定CNN来源身份 |
| `dataset_identity` | 否 | string / null | — | 实际数据摘要和时序参数绑定身份 |
| `stage_identity` | 否 | string / null | — | 已核验描述符的特征阶段身份 |
| `issues` | 否 | array<object> | — | 机器错误码及description_zh中文说明，不泄露本机路径 |
| `feature_values_recomputed` | 否 | boolean | const=false; default=false | 不重新运行CNN前向来重算特征值 |
| `training_performed` | 否 | boolean | const=false; default=false | 本接口不训练、不恢复优化器 |
| `cleanup_allowed` | 否 | boolean | const=false; default=false | 本接口不授权删除 |
| `references_checked` | 否 | boolean | const=false; default=false | 未完成反向引用检查 |
| `pending_checks` | 是 | array<string> | — | 仍未验证的特征重算、ONNX数值一致性、实际恢复、跨版本、引用和发布等范围；失败时checks为空 |
| `description_zh` | 是 | string | — | 中文范围及限制说明 |

### `CnnTemporalSourceValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | object | — | 本地NPZ的版本及SHA-256固定ArtifactRef；metadata含cnn-grid-sequence-v1及input_variables/target_variables |
| `parameters` | 是 | object | — | 有序输入/目标变量、网格高宽、sequence_length、stride及sample_period_seconds；范围见capabilities/cnn-temporal |
| `expected_source_identity` | 否 | string / null | — | 可选：上次来源预检返回的source_identity；再次检查时必须完全一致，不能作为免检凭据 |

### `CnnTemporalSourceValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 成功CNN来源/完成阶段/权重/物理轴及数据预检通过，不代表数据来源独立或组合可训练 |
| `report` | 否 | object / null | — | 来源身份与摘要、冻结输入统计、数据报告及联合binding_identity；不返回权重或本地路径 |
| `error_items` | 否 | array<ApiError> | — | 读取/语义错误，不修改输入或创建任务 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 服务支持固定冻结CNN→LSTM的CPU/ONNX生产；不表示本请求valid、已训练或已获发布批准 |

### `CnnTransferRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `target_definition` | 是 | object | — | 经component-definitions/validate返回的带摘要完整新CNN组件定义；目标仍保持父输入输出变量及网格 |
| `module_mapping` | 是 | array<CnnModuleMapping> | minItems=1; maxItems=9 | 显式父→目标完整模块映射，1..9项；未映射目标使用固定种子初始化，未使用父状态列入报告 |
| `initialization` | 是 | string | const="pytorch_default_seeded" | 明确选择当前PyTorch构造器默认初始化，使用候选seed；不保证跨版本/设备相同，不继承父优化器 |

### `CnnUpdatePolicy`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `mode` | 是 | string | enum=["all", "head_only", "selected_modules"] | CNN 目标参数更新范围：全部参数、仅整个回归头、指定模块；结构适配时所有新初始化模块必须选中 |
| `modules` | 否 | array<string> | — | 仅 selected_modules 填非空去重列表：blocks.N（从0开始的整个卷积块，含BN仿射参数）或 head（整个回归头）；其它模式须为空 |
| `batch_norm_statistics` | 是 | string | enum=["freeze", "update_selected"] | freeze 保留全部父 BN 均值/方差/计数；update_selected 只更新选中块的统计，其计数从0开始；未选中块统计始终冻结 |

### `ComponentCapabilityItem`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `component` | 是 | string | — | 算法服务稳定组件标识 |
| `display_name` | 是 | string | — | 面向用户的组件名称 |
| `kind` | 是 | string | — | 组件类别，对应 ModelGraph 节点 kind |
| `status` | 是 | string | — | production 可正式生产；library 仅代码存在；planned 尚未实现 |
| `trainable` | 否 | boolean | default=false | 是否包含可训练参数 |
| `training_only` | 否 | boolean | default=false | 是否只在训练阶段生效、不能独立推理 |
| `export_formats` | 否 | array<string> | — | 当前可交付格式；是模型/订单交付能力，不是节点输出端口 |
| `planned_formats` | 否 | array<string> | — | 规划中的交付格式；不得据此开放下载或发布 |
| `readiness_checks` | 否 | array<string> | — | 交付前需要额外通过的就绪检查 |
| `parameter_schema` | 否 | object | — | JSON Schema 参数对象；参数及已有嵌套字段含 description_zh 中文展示说明，保留 description；校验使用类型和约束字段，不解析说明文本 |
| `default_parameters` | 否 | object | — | 组件级参数默认值；具体用法只取 node_contracts.parameter_names 中的键 |
| `node_contracts_complete` | 否 | boolean | default=true | 是否已声明全部受支持节点用法；false 时不得自动创建或连线 |
| `node_contracts` | 否 | array<ComponentNodeContractCapability> | — | 按使用场景区分的端口与参数契约；同一组件可有多项 |
| `description` | 否 | string | default="" | 组件职责、限制或组合语义说明 |

### `ComponentCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 组件能力目录 Schema 版本；2.0 删除旧 parameters 类型映射，参数定义只读取 parameter_schema |
| `components` | 是 | array<ComponentCapabilityItem> | — | 组件能力目录；JSON 对象和数组不得在平台层二次字符串化 |

### `ComponentDefinitionValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | component-designs目录中神经网络架构或非神经网络配置完整定义；首次可省略definition_sha256；已有摘要必须匹配；定义有效不等于生产执行资格 |

### `ComponentDefinitionValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅结构合同校验，不表示通过数据、设备或训练验收 |
| `definition` | 否 | object / null | — | 成功时返回规范化、带内容摘要的完整定义；交给外部组件库存储 |
| `error_items` | 否 | array<ApiError> | — | 结构或身份错误的稳定错误对象，不读取文件或创建任务 |
| `persisted` | 否 | boolean | const=false; default=false | 此接口不保存业务组件库 |

### `ComponentDesignCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `base_component` | 是 | string | — | 支持设计的算法执行器类型，不是外部业务组件ID |
| `contract` | 是 | string | — | 当前支持的受控内部架构合同 |
| `definition_schema` | 是 | object | — | 完整可提交定义的JSON Schema；含中文说明，不允许未知结构字段 |
| `max_trainable_parameters` | 是 | integer | — | 神经网络可训练参数上限；非神经网络配置为0，不表示拟合制品零内存；不是内存或耗时保证 |
| `validation_endpoint` | 是 | string | — | 只读定义校验接口，不保存业务组件库 |
| `execution_parameter` | 是 | string / null | — | 完整定义在生产配方中的绑定位置；尚未接通执行时为null |
| `production_training_supported` | 是 | boolean | — | 此自定义架构是否已接通生产训练；不代表具体订单资格 |
| `planning_endpoint` | 否 | string / null | — | 只读结构规模规划接口；不验证数据或创建任务 |
| `execution_shapes` | 是 | array<string> | — | 已接通执行形状；不据此开放任意组件组合 |
| `hpo_supported` | 是 | boolean | — | 该自定义架构是否可使用现有受控HPO |
| `feature_validation_endpoint` | 否 | string / null | — | 只读特征结构校验接口；不表示组合生产端口已接通 |
| `description_zh` | 是 | string | — | 中文能力和职责边界 |

### `ComponentDesignCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 架构设计能力目录版本 |
| `definitions` | 是 | array<ComponentDesignCapability> | — | 受控内部架构或算法配置合同；必须逐项检查生产支持状态，不包含外部组件库业务记录 |

### `ComponentNodeContractCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | — | 组件内稳定的使用契约 ID；创建节点时应与配方场景一起保存 |
| `description` | 否 | string | default="" | 该用法与其他用法的区别 |
| `execution_shapes` | 否 | array<string> | — | 算法服务支持此节点契约的生产执行形状 |
| `recipe_ids` | 否 | array<string> | — | 使用该契约的内置示例配方 graph_id |
| `input_ports` | 否 | array<ComponentPortCapability> | — | 此用法的输入端口；不能从 export_formats 推导 |
| `output_ports` | 否 | array<ComponentPortCapability> | — | 此用法的输出端口；不能从 export_formats 推导 |
| `parameter_names` | 否 | array<string> | — | 该用法可使用的参数名；详细类型与默认值见 parameter_schema |

### `ComponentPortCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | — | 端口名；与 ModelGraph 节点及边中的端口名完全一致 |
| `data_kind` | 是 | string | — | 端口语义：dataset \| stage_output \| model \| delivery |
| `required` | 否 | boolean | default=true | 该使用契约下是否必须绑定此端口 |
| `artifact_formats` | 否 | array<string> | — | 该端口接受或产生的制品格式/MIME；不是最终交付能力 |
| `description` | 否 | string | default="" | 面向对接人员的端口用途说明 |

### `ComputeDeviceCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `s3_routes` | 否 | S3Routes / null | — | 仅披露存储能力和配额，不提供地址、凭据或授权 |
| `schema_version` | 是 | string | — | 计算设备能力目录 Schema 版本 |
| `default_device` | 否 | string | default="cpu" | 未指定设备时使用的默认值 |
| `accepted_values` | 是 | array<string> | — | device 请求字段接受的格式 |
| `torch_version` | 是 | string | — | 当前算法运行时 PyTorch 版本 |
| `cuda_compiled` | 是 | boolean | — | PyTorch 是否包含 CUDA 支持 |
| `cuda_runtime_version` | 否 | string | default="" | PyTorch 编译使用的 CUDA 运行时版本 |
| `cuda_available` | 是 | boolean | — | 当前进程是否至少有一块可用 CUDA GPU |
| `cuda_device_count` | 是 | integer | — | 当前可见 CUDA 设备数量 |
| `cuda_unavailable_reason` | 否 | string | default="" | CUDA 不可用原因；可用时为空 |
| `onnxruntime_providers` | 否 | array<string> | — | 当前进程 ONNX Runtime 声明的执行提供器，探测失败为空。与 PyTorch 训练设备独立；出现 CUDAExecutionProvider 也不证明模型已在 GPU 上运行，须核对推理 SDK 的实际算子。 |
| `gpu_accelerated_execution_shapes` | 是 | array<string> | — | 当前真正使用 GPU 训练的生产执行形状 |
| `gpu_accelerated_components` | 是 | array<string> | — | 可在 GPU 生产形状中执行的算法组件 |
| `devices` | 是 | array<ComputeDeviceInfo> | — | 可见 CPU/CUDA 设备明细 |

### `ComputeDeviceInfo`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `id` | 是 | string | — | 规范设备 ID：cpu 或 cuda:N |
| `kind` | 是 | string | — | 设备类别：cpu \| cuda |
| `index` | 否 | integer / null | — | CUDA 设备序号；CPU 为 null |
| `name` | 是 | string | — | 运行时报告的设备名称 |
| `available` | 是 | boolean | — | 当前进程是否可使用该设备 |
| `total_memory_bytes` | 否 | integer / null | — | CUDA 设备总显存字节数；未知或 CPU 为 null |
| `compute_capability` | 否 | string | default="" | CUDA Compute Capability，例如 8.6 |
| `reason` | 否 | string | default="" | 设备不可用原因；可用时为空 |

### `ConservationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `areas` | 是 | array<number> | maxItems=4096 | 各界面单元实际面积，m²；严格正数，非归一化权重，长度 N |
| `mass_flux` | 是 | array<number> | maxItems=4096 | 各单元质量通量，kg/(m²·s)；非负，长度 N；不是单元总流量 |
| `enthalpy` | 是 | array<number> | maxItems=4096 | 各单元比焓，J/kg；长度 N；不可传入温度 |
| `target_mass_flow` | 是 | number | — | 目标总质量流量，kg/s，非负；等于 Σ(area_i × mass_flux_i) |
| `target_enthalpy` | 是 | number | — | 目标质量流量加权平均比焓，J/kg |
| `lower_enthalpy` | 否 | array<number> / null | — | 可选的逐单元比焓下限，J/kg，长度 N；截断后再次检查守恒 |
| `mass_tol` | 否 | number | default=0.001 | 质量相对残差容限，0 < 值 <= 1；默认 0.1% |
| `energy_tol` | 否 | number | default=0.005 | 加权比焓相对残差容限，0 < 值 <= 1；默认 0.5% |
| `mach_pred` | 否 | number / null | — | 可选预测马赫数，非负；必须与 mach_reference 同时提供 |
| `mach_reference` | 否 | number / null | — | 可选参考马赫数，非负；与预测值比较，不触发自动重算 |
| `mach_tol` | 否 | number | default=0.02 | 马赫数相对偏差容限，0 < 值 <= 1；默认 2% |

### `ConservationResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 耦合计算契约版本 |
| `device` | 否 | string | const="cpu"; default="cpu" | 本版同步计算固定使用 CPU float64；与训练设备目录无关 |
| `action` | 是 | string | enum=["direct", "corrected", "scaled", "recompute"] | direct=直接使用；corrected=空间守恒校正；scaled=时间积分比例校正；recompute=不可自动推进下游 |
| `reasons` | 否 | array<string> | — | 需要重算的机器可读原因；空数组表示无重算原因；服务不自动执行重算 |
| `mass_flux` | 是 | array<number> | — | 最终质量通量，kg/(m²·s)；recompute 时仅供诊断 |
| `enthalpy` | 是 | array<number> | — | 最终比焓（含下限截断），J/kg；recompute 时仅供诊断 |
| `actual_mass_flow` | 是 | number | — | 最终实际总质量流量，kg/s |
| `actual_enthalpy` | 是 | number / null | — | 最终质量加权平均比焓，J/kg；实际流量 <=1e-12 时未定义，返回 null |
| `mass_residual_before` | 是 | number | — | 校正前总流量相对残差，分母为 abs(target)+1e-12 |
| `mass_residual_after` | 是 | number | — | 最终总流量相对残差 |
| `energy_residual_before` | 是 | number | — | 能量校正前的加权比焓残差；零流量时仅为数值诊断，不代表定义了比焓均值 |
| `energy_residual_after` | 是 | number / null | — | 截断后的真实比焓残差；零流量未定义时为 null |
| `mass_corrected` | 是 | boolean | — | 是否实际应用质量比例修正；零流量无法比例修正时为 false |
| `energy_corrected` | 是 | boolean | — | 是否实际应用比焓平移修正 |
| `clipped_count` | 是 | integer | — | 低于指定比焓下限并被截断的单元数 |

### `CoverageArtifact`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权的不可变数据制品标识。 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地路径或file URI；拒绝网络共享、远程地址和路径重定向。 |
| `kind` | 是 | string | const="dataset" | 固定为dataset。 |
| `format` | 是 | string | const="npz" | 未压缩NPZ，文件和展开数据均不超过8MiB，总元素不超过500000。 |
| `version` | 是 | string | minLength=1; maxLength=128 | 不可变数据版本；不替代字节校验。 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 授权来源提供的完整文件小写SHA256，包含sha256:前缀。 |
| `metadata` | 是 | CoverageSourceMetadata | — | 明确的原数据集合同。 |

### `CoverageMetrics`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `n_samples` | 是 | integer | — | 纳入统计的包线内整行样本数，不含越界行。 |
| `n_dims` | 是 | integer | — | 样本维数。 |
| `marginal_coverage` | 是 | number | — | 各列分箱占据率的算术平均。 |
| `pairwise_coverage` | 是 | number | — | 所有两两投影网格占据率的算术平均；单维取边缘占据率。 |
| `boundary_coverage` | 是 | number | — | 有样本的边界带数除以2倍维数。 |
| `dims` | 是 | array<DimensionCoverage> | — | 按输入顺序排列的逐列覆盖和空窗。 |

### `CoverageParameters`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `bounds` | 是 | array<array<integer / number>> | minItems=1; maxItems=16 | 每列有限[下限,上限]，下限严格小于上限，端点计入工况范围。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=16 | 按样本列排列的唯一非空中文或英文名称，每项最长128字符。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=16 | 同序单位，每项最长128字符；无量纲为1，不换算或认证。 |
| `n_bins` | 否 | integer | minimum=2.0; maximum=64.0; default=10 | 每维等宽分箱数，默认10；两两网格为该数的平方。 |
| `boundary_band` | 否 | integer / number | default=0.05 | 上下边界带各占量程的比例，默认0.05；端点包含。 |

### `CoverageReportRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `report_id` | 是 | string | pattern="^[0-9a-f]{64}$" | 保存报告的内容摘要，同时作为下载标识。 |
| `persisted` | 否 | boolean | const=true; default=true | 已原子保存报告；下载内容保留原评估快照。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不创建训练Run或异步分析任务，固定整数0。 |
| `download_url` | 是 | string | — | 本算法服务上的报告JSON下载相对地址。 |

### `CoverageRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `bounds` | 是 | array<array<integer / number>> | minItems=1; maxItems=16 | 每列有限[下限,上限]，下限严格小于上限，端点计入工况范围。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=16 | 按样本列排列的唯一非空中文或英文名称，每项最长128字符。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=16 | 同序单位，每项最长128字符；无量纲为1，不换算或认证。 |
| `n_bins` | 否 | integer | minimum=2.0; maximum=64.0; default=10 | 每维等宽分箱数，默认10；两两网格为该数的平方。 |
| `boundary_band` | 否 | integer / number | default=0.05 | 上下边界带各占量程的比例，默认0.05；端点包含。 |
| `samples` | 是 | array<array<integer / number>> | minItems=1; maxItems=4096 | 1至4096行样本，每行与输入列等宽（最多16列）；有限数值，任意列越界则整行排除。 |

### `CoverageResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="sample-coverage-report-v1" | 覆盖性报告合同版本。 |
| `report` | 是 | CoverageMetrics | — | 仅包线内整行样本贡献的覆盖指标。 |
| `submitted_rows` | 是 | integer | — | 原请求样本行数。 |
| `included_rows` | 是 | integer | — | 所有列均在范围内的行数。 |
| `excluded_rows` | 是 | integer | — | 至少一列越界的行数，每行只计一次。 |
| `outside_rows_per_input` | 是 | array<integer> | — | 各列越界行数，同一行可在多列计数，不应求和作为排除行数。 |
| `bounds` | 是 | array<array<number>> | — | 实际使用的逐列工况范围。 |
| `input_names` | 是 | array<string> | — | 输入列名，顺序与样本一致。 |
| `input_units` | 是 | array<string> | — | 调用方声明的输入单位。 |
| `n_bins` | 是 | integer | — | 实际每维等宽分箱数。 |
| `boundary_band` | 是 | number | — | 边界带占单列量程的比例。 |
| `out_of_bounds_policy` | 是 | string | const="exclude_whole_row" | 任意列越界即排除整行，不压入边箱。 |
| `persisted` | 否 | boolean | const=false; default=false | 本接口不保存样本或报告。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不创建训练Run或异步任务，固定整数0。 |
| `training_performed` | 否 | boolean | const=false; default=false | 不执行训练或推理。 |
| `physical_semantics_verified` | 否 | boolean | const=false; default=false | 不验证物理语义、单位或模型精度。 |
| `limitations_zh` | 是 | array<string> | — | 统计口径与适用限制的中文说明。 |

### `CoverageSourceEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | — | 已核对来源制品标识。 |
| `version` | 是 | string | — | 来源声明的固定版本。 |
| `checksum` | 是 | string | — | 实际读取并验证的完整文件SHA256。 |
| `contract_id` | 是 | string | — | 来源声明的数据合同，不表示已完成全部合同验证。 |
| `member` | 是 | string | enum=["conditions", "train_initial_states", "validation_initial_states", "test_initial_states", "physical_rows"] | NPZ成员或Parquet物理行；SAC仅初始状态而非执行轨迹。 |
| `columns` | 是 | array<integer / string> | — | 实际选择的列顺序；NPZ是整数下标，Parquet是物理列名。 |
| `row_start` | 是 | integer | — | 实际行区间起点，包含。 |
| `row_stop` | 是 | integer | — | 实际行区间终点，不包含。 |
| `source_shape` | 是 | array<integer> | — | 完整所选成员矩阵的行列数，不是选取子集形状。 |
| `size_bytes` | 是 | integer | — | 本次已验证文件字节数。 |

### `CoverageSourceMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | enum=["annulus-field-pairs-v1", "temporal-field-surrogate-v1", "offline-control-v1"] | 既有条件场或SAC离线控制数据合同；不替代完整数据预检或实际训练Run绑定。 |

### `CoverageSourceRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | CoverageArtifact | — | 授权并物化的固定版本输入文件。 |
| `member` | 否 | string | enum=["conditions", "train_initial_states", "validation_initial_states", "test_initial_states"]; default="conditions" | 场数据仅conditions；SAC须显式选择某个初始状态切分，不自动合并或选择训练成员。 |
| `columns` | 是 | array<integer> | minItems=1; maxItems=16 | 所选数组中按期望顺序选择的唯一非负列下标。 |
| `row_start` | 是 | integer | minimum=0.0 | 显式起始行，包含该行，不自动确定训练切分。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 显式终止行，不包含该行；选中1至4096行。 |
| `parameters` | 是 | CoverageParameters | — | 按所选列顺序提供范围、名称、单位与分箱参数。 |

### `CoverageSourceResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-coverage-source-v1" | 带来源覆盖报告合同版本。 |
| `coverage` | 是 | CoverageResponse | — | 所选条件样本的覆盖报告。 |
| `source` | 是 | CoverageSourceEvidence | — | 文件内容身份和精确选择范围，不返回本地路径。 |
| `dataset_contract_verified` | 否 | boolean | const=false; default=false | 不替代完整数据集合同预检。 |
| `training_split_verified` | 否 | boolean | const=false; default=false | 不认证所选区间为实际训练集。 |
| `persisted` | 否 | boolean | const=false; default=false | 当前入口不持久化报告。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不新增训练Run或分析任务，固定整数0。 |
| `report_sha256` | 是 | string | — | 除本字段外整份报告的规范JSON SHA256。 |

### `DatasetContractCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 数据集契约目录版本 |
| `contracts` | 否 | array<object> | — | 数据集契约目录；包含格式、消费者、端口、成员、最小规模和形状/顺序规则 |

### `DatasetValidationFinding`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `code` | 是 | string | — | 稳定问题码；调用方应按此字段分支 |
| `message` | 是 | string | — | 面向人的问题说明 |
| `category` | 是 | string | enum=["data_quality", "training_fit"] | 数据本身质量或面向指定训练配置的适配问题 |
| `field` | 否 | string | default="" | 问题对应的请求字段、列名或数组成员；无法定位时为空 |
| `severity` | 是 | string | enum=["issue", "warning"] | issue 阻止使用；warning 不阻止但建议处理 |

### `DatasetValidationRequest`

POST /datasets/validate request after external materialization.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | enum=["timeseries-supervised-v1", "field-snapshots-v1", "annulus-field-pairs-v1", "temporal-field-surrogate-v1", "continuous-lti-v1", "rbf-interpolation-v1", "window-anomaly-v1", "window-anomaly-search-v1", "grid-supervised-v1", "same-grid-temporal-v1", "offline-control-v1", "cnn-grid-sequence-v1", "modal-supervision-npz-v1", "pod-continuous-source-v1", "pod-fixed-basis-v1", "pod-projection-trajectory-v1", "pod-identification-basis-v1", "pod-identification-trajectory-v1", "cifar100-train-subset-v1"] | 数据集文件契约 ID；取值来自 contracts/dataset-contracts.json |
| `artifact` | 是 | object | — | 外部后端已物化的不可变 ArtifactRef；必须含 artifact_id、uri，建议含 format、checksum。uri 只允许本地路径或 file URI |
| `parameters` | 否 | object | — | 可选训练适配参数；时序可用 input_variables/output_variables/seq_len/stride/train_ratio/val_ratio/test_ratio，场数据可用 columns/component、n_rings/n_sectors/n_vars，FieldSurrogate 可用 seq_len，LTI 可用 component/order，CNN规则网格使用input_variables/output_variables；二维H/W，一维grid_length，三维D/H/W；一维/三维须提供匹配component_definition。window-anomaly-search-v1可传完整Transformer参数及hpo，共享实际候选规划校验；省略hpo仅校验数据并告警，不表示搜索配置有效。CNN→LSTM使用完整graph.metadata.cnn_temporal_data，包含input_variables/target_variables、空间轴、sequence_length和sample_period_seconds。五类专用POD文件只支持sample_period_seconds；轨迹必须提供，源/基底可省略。POD单文件有效不证明整单准入或数值资格。cifar100-train-subset-v1仅校验文件，不接收训练参数，不授生产资格。请传实际生产配置；省略窗口或阶次时报告会告警，valid 不代表相应适配已检查 |

### `DatasetValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 数据集预检报告 Schema 版本 |
| `validator_version` | 是 | string | — | 执行预检的 DSNNML 校验器版本 |
| `validated_at` | 是 | string | — | 校验完成时间，ISO 8601 UTC 时间 |
| `contract_id` | 是 | string | — | 本次执行的数据集文件契约 ID |
| `artifact_id` | 是 | string | — | 调用方提供的不可变制品 ID |
| `artifact_checksum` | 否 | string | default="" | 服务对实际读取文件计算的 sha256 摘要；未完成摘要计算时为空 |
| `valid` | 是 | boolean | — | 本次已执行检查是否没有阻塞性 issue；warning 不影响该字段。须同时查看缺参告警，不能据此推断省略的训练适配检查已经通过 |
| `findings` | 否 | array<DatasetValidationFinding> | — | 全部阻塞问题与非阻塞告警 |
| `observed` | 否 | object | — | 服务实际读取到的格式、大小、成员、列和形状摘要 |
| `summary` | 否 | object | — | 阻塞项、告警及 data_quality/training_fit 分类数量 |

### `DeliveryOptions`

交付选项不得覆盖节点训练参数。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `onnx_simplify` | 否 | boolean | default=true | 是否执行支持路径的 ONNX 图简化 |
| `fmu_readiness_check` | 否 | boolean | default=true | 是否执行支持路径的 FMU 模拟就绪检查；不代表生成 FMU |

### `DimensionCoverage`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | — | 输入列名称。 |
| `marginal_coverage` | 是 | number | — | 该列已占据箱数除以总箱数。 |
| `lower_boundary_covered` | 是 | boolean | — | 至少一个纳入统计的样本位于下边界带。 |
| `upper_boundary_covered` | 是 | boolean | — | 至少一个纳入统计的样本位于上边界带。 |
| `empty_bins` | 是 | array<array<number>> | — | 原单位下无样本的区间；左闭右开，最后一箱包含上限。 |

### `DriftReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向 |
| `kind` | 是 | string | const="dataset" | 来源类型固定dataset |
| `format` | 是 | string | const="npz" | 未压缩NPZ，inputs[N,K]及times_seconds[N]；每文件至多16MiB |
| `metadata` | 是 | DriftWindowMetadata | — | 窗口、物理列与样本时间声明，不是模型输入合同认证 |

### `DriftRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `reference` | 是 | DriftReference | — | 固定参考窗口，不在当前窗口上拟合基线 |
| `current` | 是 | DriftReference | — | 参考之后的当前窗口，不执行模型推理 |
| `thresholds` | 是 | array<number> | minItems=1; maxItems=512 | 每特征显式距离阈值[0,1]，严格大于才超限；无通用默认值，不是p值 |
| `minimum_samples` | 是 | integer | minimum=1.0; maximum=10000.0 | 两个窗口各自所需最小样本数；不足不判正常，无通用默认值 |

### `DriftWindowMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="online-input-drift-window-v1" | 固定输入漂移窗口合同 |
| `window_id` | 是 | string | minLength=1; maxLength=128 | 窗口标识，两窗口必须不同 |
| `sample_ids` | 是 | array<string> | minItems=1; maxItems=10000 | 逐行唯一有序样本ID，各1..128字符；两窗口声明不交叉 |
| `sample_namespace` | 是 | string | minLength=1; maxLength=128 | 样本标识命名空间，两窗口相同；不认证真实来源 |
| `features` | 是 | array<OnlineCoordinate> | minItems=1; maxItems=512 | 输入特征名称和单位，与inputs列同序；两窗口完全一致 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 两窗口相同的坐标系或测量位置声明 |
| `time_origin` | 是 | string | minLength=1; maxLength=128 | 两窗口相同的显式UTC原点，如2026-10-01T00:00:00Z |
| `time_unit` | 是 | string | const="s" | 偏移单位固定秒；当前首时刻严格晚于参考末时刻 |

### `ErrorLocation`

前端可定位的错误位置；空字段表示仅能定位到当前请求。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `field` | 否 | string / null | — | 请求字段或数据字段路径 |
| `node_id` | 否 | string / null | — | 模型图节点 ID |
| `stage_id` | 否 | string / null | — | 执行阶段 ID |
| `component` | 否 | string / null | — | 算法组件名称 |

### `FieldDesignPlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `recipe_snapshot` | 是 | object | — | 派生POD/自定义GNN/Decoder固定配方，可附单固定单变量场PINNConstraint；不接受任意DAG或PDE |
| `train_samples` | 是 | integer | minimum=2.0; maximum=1000000.0 | 调用方声明的实际训练切分行数，不是数据总行数；本接口不读取数据 |

### `FieldDesignPlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅固定连线、定义与联合尺寸规划通过，不代表数据、训练预算或生产资格 |
| `plan` | 否 | object / null | — | 尺寸上界、定义、基底所有权及可选固定physics配置；非实际拟合/物理算子验证或内存保证 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 派生POD与自定义GNN固定CPU路径，可附单固定场物理约束；不等于当前数据或生产单资格 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存业务组件、不创建任务、不读取数据或训练 |
| `error_items` | 否 | array<ApiError> | — | 配方、定义或联合尺寸错误 |

### `GnnArchitecturePlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | 含正确摘要的固定GNN定义 |
| `cond_dim` | 是 | integer | minimum=1.0; maximum=256.0 | 条件变量数 |
| `n_rings` | 是 | integer | minimum=1.0; maximum=1024.0 | 环面径向圈数 |
| `n_sectors` | 是 | integer | minimum=1.0; maximum=1024.0 | 环面周向扇区数；总节点不超过1024 |
| `n_vars` | 是 | integer | minimum=1.0; maximum=32.0 | 每节点场变量数 |
| `pod_modes` | 是 | integer | minimum=1.0; maximum=512.0 | 实际或预期POD模态数，不能超过场维度 |

### `GnnArchitecturePlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 定义及规模通过，不代表数据或订单资格 |
| `plan` | 否 | object / null | — | 参数、邻接和POD基底规模；不是内存保证 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 固定POD/GNN/Decoder自定义CPU路径，可附单固定单变量场PINNConstraint；不代表当前数据、物理规则或订单已获准，仍需组合与生产校验 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存业务组件、不创建训练任务 |
| `error_items` | 否 | array<ApiError> | — | 定义或规模错误 |

### `GraphBasisLink`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_node` | 是 | string | — | 产生POD基底/均值的节点 |
| `target_node` | 是 | string | — | 使用同一基底的节点 |
| `basis_shape` | 是 | array<integer / string> | — | 同一基底[D,R]，不是额外可学习参数 |
| `mean_shape` | 是 | array<integer / string> | — | 同一均值[D] |
| `description_zh` | 是 | string | — | 共享/复制及身份校验边界 |

### `GraphConstraintCalculation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="fixed-field-residual-shapes-v1" | 固定标量场残差尺寸合同，不是任意PDE执行许可 |
| `mode` | 是 | string | const="training_loss" | 训练损失关系，不是模型forward或公开推理模式 |
| `input_shapes` | 是 | object | — | 同次预测重建场field[B,D]，不包含真实数据内容 |
| `buffer_shapes` | 是 | object | — | 固定面积权重[D]、邻接[D,D]和固定lambda标量；解释常量尺寸，不声称是nn.Module注册buffer |
| `layers` | 是 | array<ShapeLayer> | — | 实际残差计算、空间规约、批均值、各标量求和与固定权重；主/侧引用相对此calculation |
| `output_shapes` | 是 | object | — | 各规范残差名及unweighted/weighted均为标量空轴[] |
| `output_sources` | 是 | object | — | 每个标量输出对应的局部layers[i].output_shape引用 |
| `residual_names` | 是 | array<string> | — | 原规则归一名称，momentum_smoothness对应momentum_conservation，不重复求和 |
| `parameter_count` | 是 | integer | const=0 | 固定规则/算子无可学习参数 |
| `operators_verified` | 是 | boolean | const=false | 静态解释不构造数值算子或核验实际摘要，始终false |
| `formulations` | 是 | object | — | 真实离散残差的中文含义，不能解读成完整物理方程 |
| `limitations` | 是 | array<string> | — | 固定范围、训练/候选批量限制及非生产准入边界 |

### `GraphParameterCounts`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `trainable` | 是 | integer | — | 本组合优化器更新的参数数量 |
| `frozen` | 是 | integer | — | 组合实际持有但不更新的参数数量，不含BN统计等buffer |
| `total` | 是 | integer | — | trainable+frozen；不包含未复制的来源CNN回归头 |

### `GraphPortShape`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `transport` | 是 | string | enum=["dataset_artifact", "pod_checkpoint", "gnn_checkpoint", "temporal_checkpoint", "cnn_feature_artifact", "model_artifact"] | 端口实际传递的数据/阶段/交付制品，不表示直接传递张量；cnn_feature_artifact为冻结特征阶段 |
| `tensor_shape` | 是 | array<integer / string> | — | 端口关联的逻辑数值尺寸；训练目标与推理中间量按role区别；NPZ多数组容器可为空列表，具体尺寸见data_shapes，并非标量 |
| `role` | 是 | string | enum=["training_data", "training_target", "inference_intermediate", "inference_output"] | 逻辑角色；训练目标不是GNN.forward的输入 |
| `description_zh` | 是 | string | — | 端口运输与数值语义中文解释 |

### `GraphShapeAdapter`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `call_path` | 是 | string | — | 真实适配操作所属方法，如_lift/reconstruct_channels；不是新增配方节点 |
| `operation` | 是 | string | — | 实际reshape/轴展开/最后时刻选择的说明名称，不可作为执行表达式 |
| `input_shape` | 是 | array<integer / string> | — | 适配前尺寸 |
| `output_shape` | 是 | array<integer / string> | — | 适配后尺寸，保持批量/序列/空间/变量轴语义 |
| `parameter_count` | 是 | integer | const=0 | reshape/选择/detach适配不增加可学习参数 |
| `description_zh` | 是 | string | — | 源码行为与连接位置的中文说明 |

### `GraphShapeConstraint`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | — | 原训练约束节点ID |
| `source_node_ids` | 否 | array<string> | — | LSTM多个普通约束节点合并后的全部原节点ID；只计算一个bundle，不重复乘权。其他路径未分组时为空 |
| `target_node` | 是 | string | — | 约束的可训练GNN或LSTM节点 |
| `component` | 是 | string | const="PINNConstraint" | 训练规则，不是独立推理模型 |
| `input_shape` | 是 | array<integer / string> | — | 固定场为重建场[B,D]；LSTM为物理单位预测[B,T,K]且另依赖inputs，见calculation |
| `output_shape` | 是 | array<integer / string> | — | 损失如启用则为标量空轴列表；普通LSTM可禁用，须看calculation.penalty_enabled而非据此认定执行 |
| `parameter_count` | 是 | integer | const=0 | 固定规则不持有可学习参数 |
| `equations` | 是 | array<string> | — | 原固定规则名称，不转换成任意PDE执行支持 |
| `weight` | 是 | number | — | 原固定lambda_pde；场图/严格候选须正数，普通LSTM允许0并禁用训练惩罚 |
| `calculation` | 否 | GraphConstraintCalculation / BlackboxConstraintCalculation / null | — | 按contract区分固定场与黑匣残差；真实逐运算、训练/诊断与权重，不影响原图推理输出 |
| `description_zh` | 是 | string | — | 训练依赖及不属于推理链的说明 |

### `GraphShapeDimensions`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `batch` | 否 | integer / string | default="B" | 逻辑调用批量1～1000000或B；不是数据总行数N，不改变训练batch_size |
| `pod_modes` | 否 | integer / string / null | — | 共享实际POD阶数声明；自动选阶未知时R，已配置n_modes则沿用且不允许冲突；还受GNN/拟合样本/场维限制 |

### `GraphShapeEdge`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_node` | 是 | string | — | 来源节点 |
| `source_port` | 是 | string | — | 来源端口 |
| `target_node` | 是 | string | — | 目标节点 |
| `target_port` | 是 | string | — | 目标端口 |
| `source_shape` | 是 | array<integer / string> | — | 源逻辑张量尺寸 |
| `target_shape` | 是 | array<integer / string> | — | 目标所需逻辑张量尺寸 |
| `role` | 是 | string | enum=["training_supervision", "inference_dataflow"] | 训练监督来源或推理计算关系，不混为一条前向链 |
| `transport` | 是 | string | enum=["pod_checkpoint", "gnn_checkpoint", "temporal_checkpoint", "cnn_feature_artifact"] | 既有阶段边真正传递的制品 |
| `adapter` | 否 | string / null | — | 无适配为null；CNN逐帧特征恢复序列为RestoreFeatureSequence，模型实际操作另列顶层adapters，不是新建配方节点 |
| `description_zh` | 是 | string | — | 边及计算时机的中文解释 |

### `GraphShapeNode`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | — | 原配方节点ID，不按列表位置推断身份 |
| `component` | 是 | string | — | 既有执行器名称 |
| `call` | 是 | ModelShapeResult / null | — | 单模型节点局部报告；固定组合模板为null，内部调用在internal_calls，不伪装成独立模型 |
| `internal_calls` | 否 | object | — | 固定模板内部真实模块/函数报告，层引用在各报告内局部有效；pod.encode_training_target为单独训练监督来源，不串接到条件输入 |
| `input_ports` | 是 | object | — | 原节点输入端口的制品及逻辑尺寸 |
| `output_ports` | 是 | object | — | 原节点输出端口的制品及逻辑尺寸 |
| `shape_ignored_parameters` | 是 | array<string> | — | 不影响本次尺寸的现有参数名；不代表其值已经过训练/候选准入校验 |

### `GraphShapeRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 图Shape请求版本 |
| `graph` | 是 | object | — | 完整ModelGraph；支持独立LSTM及实际训练约束、POD→GNN→Decoder、FieldSurrogate、同网格POD→LSTM→Decoder及JointTemporalField、冻结CNN→LSTM固定图，不是任意DAG |
| `mode` | 否 | string | enum=["inference", "forward", "reconstruct", "reconstruct_channels", "step"]; default="inference" | 默认解释组合推理；FieldSurrogate默认等于reconstruct，可另选系数forward、分通道重建或batch=1有状态step。显式GNN固定图仅inference；同网格/Joint/冻结CNN/独立LSTM图的inference等于forward，不支持step；独立LSTM有状态step用单模型接口 |
| `task_dimensions` | 否 | GraphShapeDimensions | — | 逻辑调用批量与共享POD秩声明 |
| `input_shapes` | 否 | object | — | GNN为pod.snapshots/network.conditions；FieldSurrogate为节点.training_data下五数组；同网格为pod.snapshots.times/snapshots，Joint为joint.training_data.times/snapshots；冻结CNN为节点.training_data下grids/targets/times/trajectory_ids/split。独立LSTM为节点.training_data.input_variables/output_variables两项[N,变量数]有序列投影，不声称Parquet持有同名数组；可省略，N未知不猜窗口数。节点ID沿用原图，不读取文件 |
| `source_models` | 否 | object | — | 仅冻结CNN→LSTM必填对应CNN节点ID的来源声明；不得将来源结构塞进原图parameters，不读取来源权重 |

### `GraphShapeResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 报告版本 |
| `contract` | 是 | string | const="graph-shapes-v1" | 固定组合静态解释合同 |
| `mode` | 是 | string | — | 实际解释模式，FieldSurrogate默认inference解析为reconstruct；同网格/Joint/冻结CNN解析为forward |
| `graph_id` | 是 | string / null | — | 原图标识；解析失败为空 |
| `execution_shape` | 是 | string / null | — | 复用原执行分类：blackbox为独立LSTM，field_surrogate为场代理图/模板，same_grid_temporal_v1为同网格，joint_temporal_v1为Joint，cnn_temporal_v1为冻结CNN→LSTM；具体计算结构看nodes/internal_calls |
| `valid` | 是 | boolean | — | 当前支持范围内图关系和尺寸可解释；不是可训练或生产就绪 |
| `shape_status` | 是 | string | enum=["exact", "symbolic", "data_dependent", "unresolved"] | 精确、符号、拟合依赖或未能推导；最终场维已知不抹去中间R依赖 |
| `side_effects` | 是 | boolean | const=false | 不读数据/模型文件、不探测设备、不写任务 |
| `dispatch_authorized` | 是 | boolean | const=false | Shape从不授权执行 |
| `input_shapes` | 是 | object | — | 选定调用的数值输入，非数据文件；独立LSTM为inputs[B,T,F]；FieldSurrogate序列为[B,T,C]，step为[1,C]并附状态；同网格/Joint为history[B,T*D]；冻结CNN为grid_history[B,T*C*空间体积] |
| `output_shapes` | 是 | object | — | 选定调用的真实返回；GNN图为全场，FieldSurrogate.forward为系数，其余模式为稠密场/分通道场/状态；同网格/Joint最终next_field[B,D]，非内部[B,T,R]；冻结CNN最终next_targets[B,K]，非LSTM内部[B,T,K] |
| `data_shapes` | 是 | object | — | 数据端口或容器内部数组的声明尺寸；N为对齐数据行数，非B或序列窗口长度 |
| `nodes` | 是 | array<GraphShapeNode> | — | 按固定计算角色列节点与局部逐层说明，约束另列 |
| `adapters` | 是 | array<GraphShapeAdapter> | — | 模板源码实际执行的reshape/选择/detach；无则为空，不自动发明reshape |
| `edges` | 是 | array<GraphShapeEdge> | — | 原配方阶段边；单节点模板为空，内部调用不能伪造为新增配方边 |
| `basis_links` | 是 | array<GraphBasisLink> | — | POD到GNN/LSTM及Decoder的基底依赖，非额外配方边；Joint内部共享基底不伪造节点连线 |
| `constraints` | 是 | array<GraphShapeConstraint> | — | 训练约束关系；不算入推理输出或新神经网络 |
| `split_sizes` | 是 | object | — | 已知N时按原比例推导；GNN键train/validation/holdout，FieldSurrogate及同网格/Joint键train/validation/test，未知为空 |
| `window_counts` | 是 | object | — | 已知N时各分区窗口数，未知为空；FieldSurrogate同时间窗口为N_split-T+1，同网格/Joint下一步窗口为floor((N_split-T-1)/stride)+1 |
| `parameter_count` | 是 | integer / null | — | 组合可学习参数只计实际网络一次（GNN或LSTM）；Joint额外计入残差头，零初始化不豁免。未知R时null，基底/均值/RBF不重复计数；冻结CNN只计LSTM，另见parameter_counts |
| `parameter_counts` | 否 | GraphParameterCounts / null | — | 冻结CNN组合的参数归属；parameter_count等于trainable，不把冻结骨干或未用旧head算成训练参数。其他图未单列时null |
| `source_bindings` | 否 | object | — | 冻结CNN来源声明一致性；不是来源文件、权重或独立数据已核验 |
| `symbols` | 是 | object | — | B/N/R含义，不能将声明当文件证据 |
| `data_dependencies` | 是 | object | — | 拟合依赖的共享POD秩及上界 |
| `request_sha256` | 是 | string / null | — | 成功请求摘要；缓存还需服务版本，不是执行或来源凭据 |
| `error_items` | 是 | array<ApiError> | — | 统一中文错误与location.field定位 |
| `limitations` | 是 | array<string> | — | 范围、忽略项与生产复验边界 |

### `GraphShapeSourceBinding`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_job_id` | 是 | string | — | 与图声明一致的来源任务ID |
| `source_identity` | 是 | string | — | 与图声明一致的固定摘要，不是本次实读凭据 |
| `weights_verified` | 是 | boolean | const=false | 静态Shape不读取权重或核验来源，始终false |

### `GraphShapeSourceDeclaration`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_job_id` | 是 | string | — | 来源CNN任务ID，须与原图source_job_id一致；此处不读取任务 |
| `source_identity` | 是 | string | — | 须与原图expected_source_identity一致的64位摘要声明；一致不等于来源已核验 |
| `structure` | 是 | object | — | 来源预检report.source.structure的完整结构子集：有序输入/旧输出变量、网格轴、预置channels/kernel_size或保存CNN定义。不含权重/统计/路径；不猜来源默认值 |

### `Health`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `status` | 否 | string | default="ok" | 服务健康状态 |
| `service` | 否 | string | default="dsnnml" | 服务标识 |
| `active_jobs` | 否 | integer | default=0 | 当前 pending/running/canceling 运行数量 |

### `IdentificationArtifactRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="model" | 投影制品类型，固定model |
| `format` | 是 | string | const="zip" | pod-identified-discrete-v1离散辨识ZIP，最大16MiB，无pickle |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | object | — | 固定contract_id=pod-identified-discrete-v1，与源算子投影包不同 |

### `IdentificationBasisMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="pod-identification-basis-v1" | 固定基底来源合同 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 固定物理坐标系标识 |
| `states` | 是 | array<IdentificationCoordinate> | minItems=1; maxItems=2048 | 有序全阶状态坐标 |
| `fit_group_ids` | 是 | array<string> | minItems=1; maxItems=128 | 基底拟合使用的实验组，只能来自训练组，不得含验收组 |

### `IdentificationBasisRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="dataset" | 固定dataset类型 |
| `format` | 是 | string | const="npz" | 未压缩basis/mean两数组NPZ，最大8MiB |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | IdentificationBasisMetadata | — | 基底物理坐标与拟合来源声明 |

### `IdentificationCoordinate`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | minLength=1; maxLength=128 | 物理坐标名称，同一轴内不可重复，顺序必须对应数组列 |
| `unit` | 是 | string | minLength=1; maxLength=128 | 物理单位，所有来源必须一致，不自动换算 |

### `IdentificationDesignInspection`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="pod-identification-design-inspection-v1" | 只分析训练设计矩阵的数值前提合同 |
| `scope` | 是 | string | const="training_design_only" | 仅训练设计；独立验收数据不参与SVD |
| `numerical_prerequisites_verified` | 是 | boolean | const=true | 本次固定基底正交及训练设计满秩/条件数检查已通过，不是完整运行资格 |
| `basis_orthonormal` | 是 | boolean | const=true | 固定基底通过欧氏列正交归一核验，不自动正交化 |
| `design_rank` | 是 | integer | minimum=3.0; maximum=385.0 | 列缩放设计矩阵的SVD秩，必须等于design_width |
| `scaled_condition_number` | 是 | number | minimum=1.0; maximum=100000000.0 | 列缩放矩阵最大/最小奇异值比，不是原物理坐标矩阵条件数 |
| `rank_relative_cutoff` | 是 | number | const=1e-08 | 奇异值严格大于最大奇异值乘该阈值才计入秩 |
| `condition_limit` | 是 | number | const=100000000.0 | 允许的列缩放条件数上限；秩截断规则同时适用 |
| `basis_absolute_tolerance` | 是 | number | const=1e-05 | 基底V转置乘V与单位阵的绝对容差；相对容差为零 |
| `trajectory_count` | 是 | integer | minimum=1.0; maximum=128.0 | 参与设计矩阵的独立训练轨迹数 |
| `transition_count` | 是 | integer | minimum=3.0; maximum=10000.0 | 训练轨迹内转移数之和，不跨轨迹首尾拼接 |
| `design_width` | 是 | integer | minimum=3.0; maximum=385.0 | 待辨识特征数r+m+1，包含常数仿射项 |
| `sample_period_seconds` | 是 | number | exclusiveMinimum=0.0 | 已检查的固定采样周期，单位秒 |
| `training_input_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 原模型身份前缀的basis/mean/states/controls/outputs/dt归一化数值摘要；不是原文件摘要或训练后模型身份 |
| `training_performed` | 是 | boolean | const=false | 未求解模型权重，也没有优化器训练 |
| `full_execution_verified` | 是 | boolean | const=false | 未验证拟合权重、自由推进、独立误差或最终交付 |
| `physical_provenance_verified` | 是 | boolean | const=false | 未认证提供方物理来源真实性 |
| `description_zh` | 是 | string | — | 数值前提范围的中文解释 |

### `IdentificationInspectionReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="pod-identification-numerical-inspection-v1" | 固定来源的整单输入及训练数值前提检查合同 |
| `design` | 是 | IdentificationDesignInspection | — | 仅训练轨迹的正交、满秩及条件数结果 |
| `basis` | 是 | IdentificationInspectionSource | — | 本次固定基底身份及声明 |
| `training` | 是 | array<IdentificationInspectionSource> | minItems=1; maxItems=128 | 按请求顺序核验的训练来源 |
| `evaluation` | 是 | array<IdentificationInspectionSource> | minItems=1; maxItems=128 | 只做整单输入检查的独立验收来源，未评估预测误差 |
| `estimated_work` | 是 | integer | minimum=1.0; maximum=50000000.0 | 原整单读取器的累计运算估算，不是耗时或内存SLA |
| `cross_file_consistency_verified` | 是 | boolean | const=true | 坐标、角色、分组互斥、去重、对齐与原累计预算已通过 |
| `training_performed` | 是 | boolean | const=false | 本接口没有辨识权重或训练模型 |
| `full_execution_verified` | 是 | boolean | const=false | 不授予正式执行、交付或业务发布资格 |
| `physical_provenance_verified` | 是 | boolean | const=false | 来源真实性仍由数据提供方负责 |
| `description_zh` | 是 | string | — | 检查结果和未验证范围的中文解释 |

### `IdentificationInspectionSource`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1 | 原始固定文件标识，不是本接口新建的制品 |
| `version` | 是 | string | minLength=1 | 本次核验的不可变来源版本 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 本次实际读取并由父进程复核的固定字节摘要 |
| `metadata` | 是 | object | — | 原请求的精确物理坐标、单位、角色及来源组声明；不认证物理真实性 |

### `IdentificationRegistration`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | IdentificationArtifactRef | — | 服务登记的不可变辨识模型引用 |
| `report` | 是 | object | — | 来源、训练诊断及逐条验收误差；不等于业务发布许可 |

### `IdentificationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `basis` | 是 | IdentificationBasisRef | — | 已拟合固定基底，本接口不重新拟合基底 |
| `training` | 是 | array<IdentificationTrajectoryRef> | minItems=1; maxItems=128 | 参与离散仿射辨识的独立轨迹 |
| `evaluation` | 是 | array<IdentificationTrajectoryRef> | minItems=1; maxItems=128 | 不参与拟合的验收轨迹，来源组不得与训练重叠 |
| `sample_period_seconds` | 是 | number | exclusiveMinimum=0.0 | 所有轨迹一致的正数采样周期，单位秒 |

### `IdentificationTrajectoryMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="pod-identification-trajectory-v1" | 离散辨识轨迹合同 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 须与基底一致的坐标系 |
| `states` | 是 | array<IdentificationCoordinate> | minItems=1; maxItems=2048 | 有序状态列，与基底一致 |
| `controls` | 是 | array<IdentificationCoordinate> | minItems=1; maxItems=128 | 有序区间控制列 |
| `outputs` | 是 | array<IdentificationCoordinate> | minItems=1; maxItems=512 | 有序区间起点输出列 |
| `group_id` | 是 | string | minLength=1; maxLength=128 | 来源实验组；同组切片必须使用同一标识，训练与验收组互斥 |
| `role` | 是 | string | enum=["training", "evaluation"] | 轨迹用途：训练或独立验收，须与所在列表一致 |
| `time_unit` | 是 | string | const="s" | 时间单位固定秒 |
| `control_hold` | 是 | string | const="zero_order" | 每个区间的控制保持常数 |
| `output_alignment` | 是 | string | const="interval_start" | 输出对应区间起点，不是推进后时刻 |

### `IdentificationTrajectoryRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="dataset" | 固定dataset类型 |
| `format` | 是 | string | const="npz" | 未压缩states/controls/outputs/times_seconds四数组NPZ，最大32MiB |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | IdentificationTrajectoryMetadata | — | 轨迹有序物理坐标、时间和拆分声明 |

### `IncrementalCandidateSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | object | — | 新增训练 ArtifactRef；CNN: grid-supervised-v1 NPZ，独立 LSTM: timeseries-supervised-v1 Parquet，Transformer: window-anomaly-v1 NPZ，固定 POD/GNN: annulus-field-pairs-v1 NPZ，同网格 POD/LSTM: same-grid-temporal-v1 NPZ；FieldSurrogate CPU 候选: temporal-field-surrogate-v1 五数组 NPZ，冻结父 POD/RBF/归一化/有序坐标。须满足对应摘要、版本和有序轴元数据合同；GNN 另需 topology，可选场 PINN 的规则冻结且父快照须有证明；同网格时序场冻结父 POD/归一化/窗口/采样间隔；实际训练数据须不同，来源隔离由数据方负责 |
| `assessment` | 否 | CandidateAssessmentSubmit / null | — | 可选训练后父子对比；省略不评估旧场景退化；数据来源独立性由平台审核。Joint受控CPU候选使用same-grid-temporal-v1 NPZ，固定版本/摘要/有序point_ids与field_variables，按真实历史窗口做test单步场预测比较，不是递归滚动评估；支持普通或受控成功候选父，只比较指定直接父，不递归评估祖先 |
| `reason` | 是 | string | minLength=1; maxLength=1000 | 增量候选训练原因；不代表发布批准 |
| `epochs` | 否 | integer | minimum=1.0; maximum=256.0; default=2 | 候选的新训练总轮次，不是父任务追加轮次 |
| `batch_size` | 否 | integer | minimum=1.0; maximum=1024.0; default=16 | 候选训练批量大小 |
| `temporal_checkpoint_interval_batches` | 否 | integer / null | — | 同网格POD/LSTM候选检查点批次间隔；省略沿用父配方，0完整轮，正值仅显式CPU，每N个完整更新及尾批保存。其它模型不可使用。 |
| `joint_checkpoint_interval_batches` | 否 | integer / null | — | 仅JointTemporalField候选：省略沿用父配方，0完整轮，正整数每N次双网络共享Adam完整更新及尾批保存，仅显式CPU；不改变批量、POD或联合损失。 |
| `gnn_checkpoint_interval_batches` | 否 | integer / null | — | 仅固定POD/GNN候选：省略沿用父候选设置（普通父默认为0）；0按完整轮保存，正整数每N个完整优化器更新及尾批保存，仅显式CPU。不是训练批量，不改变POD或物理规则。 |
| `lr` | 否 | number | maximum=1.0; exclusiveMinimum=0.0; default=0.0001 | 新优化器学习率；CNN/Transformer/GNN/同网格 POD-LSTM 使用 Adam，Joint双网络使用共享Adam，独立 LSTM/FieldSurrogate 使用 AdamW |
| `seed` | 否 | integer | minimum=0.0; exclusiveMaximum=4294967296.0; default=42 | 候选训练随机种子 |
| `device` | 否 | string / null | — | 省略沿用父任务设备；FieldSurrogate和Joint候选仅CPU，父为CUDA时须显式cpu；不自动降级。Joint另需thread任务管理器+DefaultJobRunner |
| `cnn_update_policy` | 否 | CnnUpdatePolicy / null | — | CNN更新策略；预置和自定义均支持，其它模型拒绝。同结构省略保持原行为；cnn_transfer时必填且按目标结构解析，不继承父候选策略 |
| `cnn_transfer` | 否 | CnnTransferRequest / null | — | 可选CNN受控结构变化与显式部分权重继承；必须同时提供cnn_update_policy；其它算法拒绝。不是任意ONNX导入或自动形状匹配 |
| `cnn_ewc` | 否 | CnnEwcRequest / null | — | 可选CPU同结构CNN EWC候选策略；必须同时提供assessment，不与cnn_transfer共用；省略不启用，不继承父候选EWC策略 |
| `idempotency_key` | 否 | string / null | — | 复用现有生产单幂等语义 |

### `JobCancelRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 被请求取消的算法运行 ID |
| `status` | 是 | string | — | 取消请求后的状态；pending 可直接变 canceled，running 通常先变 canceling |
| `cancel_reason` | 否 | string | default="" | 服务端保存的取消原因 |
| `cancel_requested` | 否 | boolean / null | — | TPE持久化取消请求是否已记录；不代表进程已停止或Run已取消，仍须查询status；非TPE响应省略此字段 |

### `JobCancelRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `reason` | 否 | string | maxLength=500; default="" | 可选的人工取消原因；随运行保存，仅用于审计 |

### `JobInfo`

GET /jobs/{id} 状态详情。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 算法运行 ID |
| `publication` | 否 | S3PublicationStatus / null | — | 维护者配置的S3输出交付状态；未启用为null，独立于acceptance精度验收，不返回内部意图或停止证明 |
| `runtime_observation` | 否 | RunOwnerObservation / null | — | TPE只读本机所有者观察；其它执行合同为null，不写入Run、状态副本或账单 |
| `status` | 是 | string | — | 运行状态：pending \| running \| canceling \| canceled \| failed \| succeeded |
| `subject_id` | 否 | string | default="" | 算法报告标识，生产单可能为空 |
| `order_id` | 否 | string | default="" | 关联生产单 ID |
| `order_name` | 否 | string | default="" | 提交时冻结的生产单名称 |
| `device` | 否 | string | default="cpu" | 规范化后的目标训练设备：cpu 或 cuda:N |
| `submitted_at` | 是 | string | — | 算法服务受理时间，ISO 8601 北京时间（UTC+08:00） |
| `started_at` | 否 | string / null | — | 开始执行时间，ISO 8601 北京时间（UTC+08:00）；未开始时为 null |
| `finished_at` | 否 | string / null | — | 进入终态时间，ISO 8601 北京时间（UTC+08:00）；未结束时为 null |
| `error` | 否 | string / null | — | 兼容错误摘要；程序应优先使用结构化 error 对象或事件 |
| `cancel_reason` | 否 | string | default="" | 取消原因；未取消时为空 |
| `cancel_safe_point` | 否 | string | default="" | Runner 最后确认的取消安全点 |
| `artifact_quarantine` | 否 | ArtifactQuarantine | — | 取消、超时或异常后对最终交付物的隔离证据 |
| `summary` | 否 | object | — | 运行诊断摘要（保留内部恢复数值），不是跨量纲综合精度；精度展示读取模型卡evaluation.per_variable。字段可扩展，消费者必须容忍未知键 |
| `acceptance_status` | 否 | string | default="not_requested" | 验收状态：not_requested \| passed \| failed \| error；不改变运行终态 |
| `acceptance` | 否 | object | — | 逐项验收结果及 publishable 门禁；failed/error 时禁止发布 |
| `source_job_id` | 否 | string | default="" | 直接重试来源运行 ID；首次运行为空 |
| `root_job_id` | 否 | string | default="" | 重试血缘根运行 ID；无血缘时通常等于 job_id |
| `attempt` | 否 | integer | default=1 | 当前运行在重试血缘中的序号 |
| `retry_reason` | 否 | string | default="" | 创建本次重试时记录的人工原因 |
| `restart` | 否 | JobRestartDetails / null | — | Joint显式无进度重启来源；非重启为null。自身后续retry保留该来源，但恢复仅读取source_job_id指定的同单失败Run |
| `execution_mode` | 否 | string | default="thread" | 整 Job 执行隔离模式：thread \| process |
| `cancel_grace_seconds` | 否 | number | default=30.0 | 协作取消宽限秒数；到期后进程模式可强制回收 |
| `run_timeout_seconds` | 否 | number / null | — | 整 Job 硬超时秒数；null 表示未配置 |
| `process_termination` | 否 | object | — | 进程树回收审计摘要；线程模式或未触发回收时可能为空 |

### `JobList`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `jobs` | 是 | array<JobInfo> | — | 按服务端约定顺序返回的运行列表 |

### `JobRestartDetails`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `mode` | 是 | string | const="from_parent" | 从固定模型父重新开始候选训练，不是checkpoint恢复 |
| `source_job_id` | 是 | string | — | 本次显式重启参考的无进度失败Run，不是模型父或优化器恢复来源 |
| `source_order_id` | 是 | string | — | 保留不变的原失败订单ID；重启创建另一张订单 |
| `reason` | 是 | string | — | 用户明确提供的重启原因 |

### `JobRestartRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 重启创建的初始Run；幂等重放不返回后续retry Run |
| `order_id` | 是 | string | — | 新订单ID；配方、父模型、数据、预算和交付选项保持原订单内容 |
| `status` | 是 | string | — | 当前Run状态；202不代表训练成功 |
| `restart` | 是 | JobRestartDetails | — | 显式重启来源与原因；新Run的source_job_id为空，attempt为1 |
| `idempotent_replay` | 是 | boolean | — | 是否仅重放原结果；true不再次派发训练 |

### `JobRestartRequest`

Joint无进度失败的显式重启；与原样retry不同，不允许改训练参数。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `mode` | 是 | string | const="from_parent" | 必须显式选择from_parent：从原订单固定的模型父权重重新开始候选训练，不恢复失败Run进度，不随机重建POD |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填来源Run内重启幂等键；同键同请求只创建一个新订单/Run，重放始终返回该初始Run |
| `reason` | 是 | string | minLength=1; maxLength=500 | 必填重启原因，保留原失败记录；不得由前端自动确认重启 |

### `JobRetryRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 新创建或幂等重放返回的运行 ID |
| `status` | 是 | string | — | 新运行的当前状态，通常为 pending |
| `source_job_id` | 是 | string | — | 本次重试直接来源的失败运行 ID |
| `root_job_id` | 是 | string | — | 整条重试血缘的首个运行 ID |
| `attempt` | 是 | integer | — | 血缘内运行序号；首个运行取 1 |
| `idempotent_replay` | 否 | boolean | default=false | 是否命中既有幂等结果；true 表示没有新建运行 |

### `JobRetryRequest`

POST /jobs/{id}/retry 请求体；不接受参数变更。

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `idempotency_key` | 否 | string / null | — | 同一来源任务的客户端重试键；受控CNN恢复必填非空键，相同请求只创建一个新运行，重放仅返回已有运行、不重新派发 |
| `reason` | 否 | string | maxLength=500; default="" | 可选的人工重试原因，仅用于审计 |

### `LSTMCoverageTaskResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `task_id` | 是 | string | — | 覆盖分析任务标识，不是训练Run。 |
| `status` | 是 | string | enum=["pending", "running", "canceling", "canceled", "succeeded", "failed"] | 分析状态；重开不自动重跑遗留任务。 |
| `report_id` | 否 | string / null | — | 仅成功任务关联的不可变覆盖报告摘要。 |
| `error_code` | 否 | string / null | — | 失败代码，不包含本地路径或原始异常。 |
| `idempotent_replay` | 否 | boolean | default=false | 本次提交是否返回已存在任务；查询和取消为false。 |
| `download_url` | 否 | string / null | — | 成功报告下载地址。 |

### `LSTMCoverageTaskSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `dataset_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 期望Run绑定Parquet的完整SHA256，不含前缀，不接受路径。 |
| `split` | 是 | string | enum=["train", "validation", "test"] | 显式选择训练、验证或测试段，切分与造窗参数从权威订单读取。 |
| `columns` | 是 | array<integer> | minItems=1; maxItems=16 | 按模型input_variables顺序的唯一非负列下标，不是文件物理列号。 |
| `parameters` | 是 | CoverageParameters | — | 所选列的范围、展示名称、声明单位和分箱参数。 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 同请求同键返回原分析任务；重做失败任务须换键。 |

### `LSTMNumericalReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | — | 隔离数值核验合同。 |
| `snapshot_sha256` | 是 | string | — | 核验的原生快照字节摘要。 |
| `dataset_sha256` | 是 | string | — | 核验的原Parquet字节摘要。 |
| `window_fingerprint` | 是 | WindowFingerprint | — | 与快照一致的三段实际窗口张量身份。 |
| `configuration_sha256` | 是 | string | — | 实际模型配置规范JSON摘要。 |
| `preprocessing_sha256` | 是 | string | — | 切分/造窗/映射/物理配置的规范摘要。 |
| `split_window_counts` | 是 | array<integer> | — | 按训练、验证、测试顺序的窗口数。 |
| `columns` | 是 | array<integer> | — | 模型输入变量中的实际列下标。 |
| `input_variables` | 是 | array<string> | — | 实际所选模型输入变量名称。 |
| `result` | 是 | WindowCoverageResult | — | 窗口行覆盖结果。 |
| `run_authority_verified` | 是 | boolean | — | 隔离数值层不认证服务权威，固定false；外层完成认证。 |
| `request_sha256` | 是 | string | — | 隔离计算请求的规范摘要。 |
| `report_sha256` | 是 | string | — | 隔离计算报告摘要，不含本字段。 |

### `LSTMRunBinding`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 成功CPU LSTM Run标识。 |
| `order_id` | 是 | string | — | 权威订单标识。 |
| `order_sha256` | 是 | string | — | 权威订单规范摘要。 |
| `run_sha256` | 是 | string | — | 权威Run记录规范摘要。 |
| `stage_sha256` | 是 | string | — | 完成阶段记录规范摘要。 |
| `execution_fingerprint` | 是 | string | — | 根据权威执行配置重算且与完成阶段一致的指纹。 |
| `snapshot_sha256` | 是 | string | — | 原生快照实际字节摘要。 |
| `model_sha256` | 是 | string | — | 完成阶段ONNX实际字节摘要。 |
| `dataset_sha256` | 是 | string | — | 原数据文件实际字节摘要。 |

### `LSTMRunCoverageRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `dataset_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 期望Run绑定Parquet的完整SHA256，不含前缀，不接受路径。 |
| `split` | 是 | string | enum=["train", "validation", "test"] | 显式选择训练、验证或测试段，切分与造窗参数从权威订单读取。 |
| `columns` | 是 | array<integer> | minItems=1; maxItems=16 | 按模型input_variables顺序的唯一非负列下标，不是文件物理列号。 |
| `parameters` | 是 | CoverageParameters | — | 所选列的范围、展示名称、声明单位和分箱参数。 |

### `LSTMRunCoverageResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-lstm-run-coverage-v1" | 服务LSTM Run窗口行覆盖报告合同。 |
| `run_binding` | 是 | LSTMRunBinding | — | 订单、Run、完成阶段和源制品的一致性证据。 |
| `numerical` | 是 | LSTMNumericalReport | — | 隔离核验的原始报告，摘要保留不改写。 |
| `window_dataset_binding_verified` | 是 | boolean | — | 已核对实际窗口张量指纹与来源Run快照一致；成功响应为true。 |
| `optimizer_visits_verified` | 是 | boolean | — | 不认证每个优化步实际访问次数或顺序，固定false。 |
| `persisted` | 是 | boolean | — | 原评估快照为false，保存成功由单独回执确认。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不新增训练Run，固定整数0。 |
| `report_sha256` | 是 | string | — | 除本字段外整份服务报告规范JSON摘要。 |

### `LstmArchitecturePlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | 已通过定义校验、含正确摘要的完整 LSTM 定义 |
| `input_dim` | 是 | integer | minimum=1.0; maximum=4096.0 | 预期输入变量数量；仅规模规划，不校验实际数据 |
| `output_dim` | 是 | integer | minimum=1.0; maximum=4096.0 | 预期输出变量数量；仅规模规划，不校验实际数据 |

### `LstmArchitecturePlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 定义与给定维度满足参数预算，不代表数据、恢复或训练资格通过 |
| `plan` | 否 | object / null | — | 逐层映射、输出投影参数量和总参数量；不是显存预算 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 独立无PINN自定义LSTM已接通CPU训练；不是当前数据、父模型或订单资格 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存组件，不创建订单或任务 |
| `error_items` | 否 | array<ApiError> | — | 结构、摘要或规模错误 |

### `ModelGraphValidationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `graph` | 是 | object | — | 待校验的不可变 ModelGraph 快照；包含 graph_id、nodes、edges 和 outputs |

### `ModelGraphValidationResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 图结构和字段契约是否有效 |
| `training_capabilities` | 否 | TrainingCapabilities / null | — | 仅图可生产时返回；不替代具体父任务和制品校验 |
| `error_items` | 否 | array<ApiError> | — | 图结构错误的稳定错误对象列表 |
| `execution_plan` | 否 | object | — | 校验通过后生成的阶段执行计划；无效图可能为空 |
| `production_ready` | 否 | boolean | default=false | 当前算法服务是否可按该图正式生产；与 valid 分开判断 |
| `execution_shape` | 否 | string | default="" | 算法服务识别出的生产执行形状；未知或无效时为空 |
| `readiness_error_items` | 否 | array<ApiError> | — | 阻止正式生产的稳定错误对象列表 |
| `delivery_capability` | 否 | object | — | 该图可请求、可下载、可部署及规划中的交付格式能力快照 |

### `ModelShapeRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | Shape请求合同版本 |
| `component` | 是 | string | minLength=1; maxLength=128 | 执行器或逻辑组件名：CNNFieldEncoder、LSTMBlackbox、TransformerAnomalyDetector、GNNTopologyModel、SACAgent、PODReducer、PODDecoder、DMDReducer、RBFLifter、KrylovReducer、BalancedTruncationReducer、ModalTruncationCompensator、PODProjection、PODIdentification；不是custom身份 |
| `mode` | 否 | string | enum=["forward", "step", "policy", "networks", "encode", "decode", "predict", "reconstruct", "frequencies", "growth_rates", "lift", "lift_channels", "reduce", "transfer_function", "project", "derivative", "output", "rollout", "identify"]; default="forward" | 按组件选择真实方法：LSTM可step，SAC须policy/networks，PODReducer用forward/encode/decode，PODDecoder只decode；DMD无forward，选predict/reconstruct/frequencies/growth_rates；RBF选forward/lift/lift_channels；ROM只选reduce或降阶后transfer_function；PODProjection选project/encode/decode/derivative/output/step/rollout，无forward；PODIdentification仅identify/rollout，无独立step或encode |
| `parameters` | 是 | object | — | 结构子集：CNN/LSTM/Transformer/GNN/SAC按各自合同；模态补偿仅n_low/hidden，不支持派生定义；POD用n_modes/energy_threshold，DMD另有dt，RBF用c/ridge，ROM必填order及Krylov可选expansion_point，或传完整component_definition；PODDecoder空对象；PODProjection/PODIdentification仅必填有限正数sample_period_seconds，无派生定义。配置与定义互斥，不接收epochs/lr/文件。详见架构能力对照 |
| `task_dimensions` | 否 | ShapeDimensions | — | 不读取数据时的显式维度声明 |

### `ModelShapeResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 报告版本 |
| `contract` | 是 | string | const="model-shapes-v1" | 统一静态Shape解释合同 |
| `component` | 是 | string | — | 所请求的执行器 |
| `mode` | 是 | string | enum=["forward", "step", "policy", "networks", "encode", "decode", "predict", "reconstruct", "frequencies", "growth_rates", "lift", "lift_channels", "reduce", "transfer_function", "project", "derivative", "output", "rollout", "identify"] | 本报告解释的调用或网络清单模式，不改变训练或执行许可 |
| `execution_scope` | 否 | string | enum=["single_call", "network_inventory", "algorithm_stages"]; default="single_call" | 单次调用、SAC独立网络清单或降阶/辨识/轨迹算法阶段；后两者不是神经网络forward/update |
| `valid` | 是 | boolean | — | 结构与任务维度是否在当前推导支持范围内；不是生产就绪 |
| `shape_status` | 是 | string | enum=["exact", "symbolic", "data_dependent", "unresolved"] | 整体维度状态；不支持或非法输入为unresolved，不假装数据依赖 |
| `side_effects` | 否 | boolean | const=false; default=false | 不读数据文件、不构造模型、不探测设备、不建订单或Run |
| `dispatch_authorized` | 否 | boolean | const=false; default=false | 推导报告绝不授予执行权限 |
| `input_shapes` | 是 | object | — | 所选调用的张量输入；LSTM step另列state.h/c及空kv_cache，不是数据集容器或展平物理包装 |
| `output_shapes` | 是 | object | — | CNN predictions=[B,K]；LSTM序列/状态；Transformer reconstruction=[B,T,F]；GNN coefficients=[B,R]；SAC action/网络分项；POD encode为coefficients=[B,(T),R]，forward/decode为reconstruction=[B,(T),D]。不是固定图最终输出 |
| `parameter_shapes` | 否 | object | — | 独立可训练叶张量尺寸；SAC networks的log_alpha=[1]不是缓冲区或请求输入 |
| `parameter_summary` | 否 | ShapeParameterSummary / null | — | SAC完整智能体参数分项；policy的逐层总数仅等于策略模块参数，不代表整个智能体 |
| `buffer_shapes` | 否 | object | — | 固定邻接/位置/POD基等缓冲区尺寸，不计入可学习参数，不证明POD已拟合或挂载 |
| `buffer_dtypes` | 否 | object | — | DMD/RBF/ROM及PODProjection/PODIdentification既有路径的缓冲区类型；DMD模态/谱/幅值为complex64、dt为float32；RBF为float32；ROM及PODProjection/PODIdentification为float64，后者持有只读NumPy数组而非nn.Module buffer。非任意dtype迁移推导 |
| `input_dtypes` | 否 | object | — | 已解释的调用输入类型；DMD只有步数控制值无输入张量，所以为空 |
| `output_dtypes` | 否 | object | — | 已解释的输出类型；DMD预测取实部及RBF为float32，ROM矩阵为float64、频域为complex128；未填类型不猜测 |
| `data_dependencies` | 否 | object | — | 数据依赖符号及原因；GNN/POD/DMD模态数R需拟合；模态补偿Q=R−n_low，Krylov可能提前结束为R；最终输出尺寸已知也可能仍有中间数据依赖 |
| `topology` | 否 | ShapeTopology / null | — | GNN固定环面拓扑及真实邻域规模；其他模型为空 |
| `intermediate_shapes` | 是 | object | — | 可解释的中间张量，pooled_features不是自动开放的组合图端口 |
| `layers` | 是 | array<ShapeLayer> | — | 逐层操作清单；SAC networks按独立call_group分别列前向操作，不虚构单次Agent调用 |
| `parameter_count` | 是 | integer / null | — | 当前视图逐层拥有参数总数；SAC networks含目标网络/温度、policy含双头；POD仅拟合缓冲区故为0，即使秩未知也不是null。预置Transformer窗口未知、GNN或模态补偿秩未知、推导失败为null；不是显存估计 |
| `definition_sha256` | 是 | string / null | — | 自定义组件原定义摘要；预置模型为null |
| `request_sha256` | 是 | string / null | — | 成功请求的结构/维度摘要；缓存还须绑定contract和服务版本，不是执行许可 |
| `symbols` | 是 | object | — | 运行时符号及解释，不执行表达式 |
| `error_items` | 是 | array<ApiError> | — | 沿用统一错误合同，按code分流并使用location.field定位 |
| `limitations` | 是 | array<string> | — | 解释范围及不可外推的能力 |

### `MultiTPEOrderSubmit`

Preserve the ordinary order fields; compilation remains separately required.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `publication_required` | 否 | boolean | default=false | true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。 |
| `training_control` | 否 | CNNTrainingControl / null | — | 可选独立CNN学习率控制；省略为普通训练，显式null拒绝。仅Windows默认thread管理器/受监督节点、CPU/ONNX且已配置可信策略与维护者资格清单时可用；先查询/capabilities/cnn-training-control。重新训练使用新Run/预算。失败恢复支持完整epoch续训或训练完成后的仅交付；逐次重验资格、检查点及同根剩余预算，不重置预算，预检不是执行许可。 |
| `initialization_policy` | 否 | string | enum=["runtime_policy", "fresh"]; default="runtime_policy" | 仅普通新单初始化，不接受外部ONNX继承或增量候选搜索 |
| `initialization_source` | 否 | OnnxInitializationSource / null | — | 仅import_onnx必填：node_id及完整服务登记artifact；无包装contract=onnx-cnn-initialization-v1配identity_preserve_source_semantics；网格固定统计contract=onnx-cnn-normalized-initialization-v1、展平固定统计contract=onnx-cnn-flat-normalized-initialization-v1均配fixed_source_constants。布局选择仅用于登记，订单不另传布局；禁止任意路径/统计替换或与fresh/incremental/HPO混用 |
| `delivery_options` | 否 | object | — | 仅允许空对象；TPE不接受通用ONNX简化/FMU就绪选项，不静默丢弃这些字段 |
| `name` | 是 | string | — | 生产单显示名称 |
| `recipe_snapshot` | 是 | object | — | 提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改 |
| `data_bindings` | 否 | object | — | 数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。默认仅本地文件。S3 使用 s3://桶/key?versionId=固定版本；v2 动态接收预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder，CPU/CUDA、fresh、ONNX，必填 metadata.contract_id、metadata.size_bytes、version 和 checksum。预检临时读取，提交持久缓存，恢复不补下载。需要回存请指定 publication_required=true。以下为 v1 预备模式：S3限定独立预置LSTM/Parquet、CNN/NPZ（预置二维及受控自定义一/二/三维结构）、固定FieldSurrogate/NPZ、预置TransformerAnomalyDetector/window-anomaly-v1 NPZ、预置SACAgent/offline-control-v1环境NPZ，或预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，不含候选或搜索。独立ModalTruncationCompensator支持modal-supervision-npz-v1固定基底/快照/互斥切分单NPZ，CPU/fresh/ONNX；按原n_low及受控参数训练高阶系数，不拟合基底或重建全场。S3失败retry沿同宿主可信停止及指定epoch检查点严格恢复，损坏模型/优化器/来源拒绝，不静默从头训练；显式retrain另建fresh订单。独立RBFLifter支持interpolation_data端口的rbf-interpolation-v1五数组float32 NPZ、预置c/ridge/field_variables，CPU/fresh/ONNX；严格retry限同宿主thread执行、完整直接阶段，逐代校验普通停止凭据、固定输入、数值状态、报告及原模型身份，不重新拟合或跳过坏祖先。病态状态即使曾导出成功也可拒绝恢复；显式retrain另建fresh订单。只读检查有尺寸/数组/工作预算；不支持S3自定义RBF、候选、任意组合或搜索。SAC绑定node_id.environment而非training_data；恢复进度为episode，不是epoch，模拟策略不代表真实设备批准。另支持独立预置PODReducer的node_id.snapshots、field-snapshots-v1 Parquet、CPU/fresh/bundle；新拟合、原配置fresh重拟合及已完成直接来源阶段的严格retry。POD恢复只复用完整拟合阶段，不存在epoch；缺失/损坏阶段或停止证明不足拒绝，不回退全局缓存或重新拟合。新建POD纯阶段复用Run如再次交付失败，仅在服务端记录无子进程调用已返回并通过全祖先证据重验时允许再次retry；空进程列表、未返回或旧任务缺凭据均不能放行。独立预置DMDReducer亦支持field-snapshots-v1 Parquet及CPU/fresh/bundle的新拟合、显式fresh和完整阶段严格retry；恢复独立核验复数状态、dt及频率/增长率，指定来源缺失或损坏即拒绝，不重新拟合。连续交付失败须新Run的DMD专属纯复用返回凭据和全祖先重验通过，不复用POD凭据或补造历史记录。独立预置KrylovReducer/ BalancedTruncationReducer支持node_id.lti_system、continuous-lti-v1 NPZ的A/B/C/D矩阵，CPU/fresh/bundle新降阶和显式fresh；稳定连续系统、D=0，Krylov仅单输入。严格阶段retry要求完整原阶段、实际投影、矩阵/报告一致性及停止/祖先凭据；只复用原bundle，缺证旧包拒绝，不补造、不重新降阶。PODProjection另支持source/basis/trajectory三份专用合同NPZ分别固定S3版本，CPU/runtime_policy/bundle；保留坐标、单位、采样周期及轨迹的projection_sha256，不训练，不支持fresh/retrain。内部使用三对象v3绑定；S3投影retry仅复用验证完整的直接阶段，逐代核验专用停止凭据、固定投影包和来源，不自动重建或跳过损坏祖先。PODIdentification支持固定basis及连续编号training_0..N/evaluation_0..M轨迹，共3至32个专用NPZ端口分别固定S3版本；CPU/runtime_policy/bundle，保留角色、组和坐标/时间语义，实际执行为最小二乘辨识，不重新拟合基底、不使用epoch优化器。内部多对象v4绑定；S3 retry仅在直接完成阶段、数值状态、专用停止与逐代Run凭据均通过时复用，不重新辨识、不借其它祖先，保留部分产物；不支持fresh/retrain。显式场组合两个外部端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持独立多文件、派生组件或任意拓扑；服务逐端口保存来源绑定。不接受请求提供endpoint、密钥、size_bytes、storage或内部绑定凭据。预检/提交/执行均复验且不自动下载；缺失/篡改/撤权拒绝。S3来源可经现有retry按同宿主停止证明与检查点严格恢复，Transformer的S3 retry只允许指定来源，不回退全局检查点或从头训练；本地普通任务策略不因此改变。或经retrain按原配置显式fresh重训；不支持远程检查点或跨宿主迁移，202不保证恢复成功。 |
| `acceptance_criteria` | 否 | array<AcceptanceCriterionSubmit> | — | 验收规则快照：仅接受 v2 规则数组；省略或 [] 表示未申请验收且不可发布。非空时至少一条必选 end_to_end 规则；不接受旧对象或 null |
| `created_by` | 否 | string | default="" | 外部平台提交人标识；用于审计，不用于算法计算 |
| `order_id` | 是 | string | minLength=1; maxLength=128; pattern="^[A-Za-z0-9][A-Za-z0-9._-]*$" | 必填稳定生产单ID；TPE不会为重复请求重新随机生成订单身份 |
| `device` | 否 | string | const="cpu"; default="cpu" | 首版TPE公共合同仅CPU，不自动降级GPU请求 |
| `requested_delivery_format` | 是 | string | const="onnx" | 必须显式要求ONNX交付；不支持FMU或bundle |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填非空白提交幂等键；重放只返回原始Run，不重复派发 |

### `NodeRecoveryCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | — | 图内节点 ID |
| `component` | 是 | string | — | 组件名，能力必须结合具体图执行路径解释 |
| `internal_progress_status` | 是 | string | enum=["conditional", "unsupported", "not_evaluated", "not_applicable"] | 内部进度恢复声明；不是当前任务可恢复性 |
| `granularities` | 是 | array<string> | — | 本路径可能恢复的进度单位；预置及自定义SAC仅CPU，默认completed_episode完整回合，正checkpoint_interval_steps为completed_step完整交互步，不是任意算子中点；空列表不授予任何粒度 |
| `description_zh` | 是 | string | — | 适用条件或限制的中文解释 |

### `OnlineCNNInputMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="online-cnn-input-window-v1" | CNN物理输入窗口合同，grids保留N,C及空间轴 |
| `namespace` | 是 | string | minLength=1; maxLength=128 | 与候选清单及observation_namespace一致 |
| `window_id` | 是 | string | minLength=1; maxLength=128 | 与观测相同窗口 |
| `sample_ids` | 是 | array<string> | minItems=1; maxItems=10000 | 与观测完全同序的样本ID |
| `input_variables` | 是 | array<string> | minItems=1; maxItems=512 | 与父CNN输入通道相同的变量顺序 |

### `OnlineCNNInputReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向 |
| `kind` | 是 | string | const="dataset" | 数据集来源 |
| `format` | 是 | string | const="npz" | 未压缩NPZ，仅含grids；最多16MiB，与观测和标签合计100万元素 |
| `metadata` | 是 | OnlineCNNInputMetadata | — | 明确窗口、样本顺序、namespace和输入通道 |

### `OnlineCandidateAdmissionRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `review` | 是 | OnlineCandidateReviewRequest | — | 与已审查内容一致的完整请求；candidate.idempotency_key必须非空 |
| `expected_review_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 调用方确认的review_identity_sha256；受理时重新审查，变化则拒绝 |
| `acknowledge_unverified_provenance` | 是 | boolean | — | 必须显式true：已知清单/数值复算不认证真实来源、真实标签或物理单位；不是算法发布批准 |

### `OnlineCandidateReviewRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `input_drift` | 否 | ParentCNNDriftRequest / null | — | 可选父绑定漂移证据；当前窗口及inputs必须与本次观测完全一致，不自动授权训练 |
| `observation` | 是 | OnlineObservationRequest | — | 重新读取并评估的观测请求，不接受已有报告作为许可 |
| `candidate` | 是 | IncrementalCandidateSubmit | — | 拟提交的CPU CNN候选请求，必须带旧/新评估及三份样本清单；本接口不提交训练 |
| `observation_namespace` | 是 | string | minLength=1; maxLength=128 | 声明观测sample_ids与候选清单共用的namespace；不证明输入/标签数值相同 |
| `cnn_inputs` | 否 | OnlineCNNInputReference / null | — | 数值映射所需固定CNN输入窗口；缺失可只读审查，但不能从审查绑定入口提交候选 |

### `OnlineCoordinate`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | minLength=1; maxLength=128 | 输出物理量名称，顺序与数值列相同 |
| `unit` | 是 | string | minLength=1; maxLength=128 | 物理单位；无量纲明确填写1 |

### `OnlineIdentity`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |

### `OnlineLabelMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `window_id` | 是 | string | minLength=1; maxLength=128 | 观测窗口标识，不代表已认证的新样本 |
| `sample_ids` | 是 | array<string> | minItems=1; maxItems=10000 | 唯一有序样本ID，每项1至128字符；标签必须完全同序 |
| `outputs` | 是 | array<OnlineCoordinate> | minItems=1; maxItems=512 | 与模型声明一致的输出顺序与单位 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 与模型声明相同的坐标系 |
| `time_origin` | 是 | string | minLength=1; maxLength=128 | 显式UTC时区的ISO时间原点，如2026-10-01T00:00:00Z |
| `time_unit` | 是 | string | const="s" | times_seconds的单位固定为秒，相对time_origin |
| `contract_id` | 是 | string | const="online-label-window-v1" | 逐行对齐的观测标签合同 |
| `label_source` | 是 | string | minLength=1; maxLength=128 | 标签测量或审核来源声明，不证明真实性 |

### `OnlineLabelReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向 |
| `kind` | 是 | string | const="dataset" | 标签来源类型固定dataset |
| `format` | 是 | string | const="npz" | 未压缩NPZ，最多16MiB，包含targets[N,K]和times_seconds[N]，不插值或广播 |
| `metadata` | 是 | OnlineLabelMetadata | — | 与观测完全一致的样本/时间/物理轴及标签来源声明 |

### `OnlineModelMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="online-model-reference-v1" | 仅绑定模型字节身份的合同 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 坐标系或测量位置标识 |
| `outputs` | 是 | array<OnlineCoordinate> | minItems=1; maxItems=512 | 有序输出名称和单位声明，不是从模型解析获得 |

### `OnlineModelReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向 |
| `kind` | 是 | string | const="model" | 来源类型固定model |
| `format` | 是 | string | const="onnx" | 声明ONNX，最多128MiB；只核对摘要，不解析或执行模型 |
| `metadata` | 是 | OnlineModelMetadata | — | 模型物理输出与坐标声明 |

### `OnlineObservationMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `window_id` | 是 | string | minLength=1; maxLength=128 | 观测窗口标识，不代表已认证的新样本 |
| `sample_ids` | 是 | array<string> | minItems=1; maxItems=10000 | 唯一有序样本ID，每项1至128字符；标签必须完全同序 |
| `outputs` | 是 | array<OnlineCoordinate> | minItems=1; maxItems=512 | 与模型声明一致的输出顺序与单位 |
| `coordinate_frame` | 是 | string | minLength=1; maxLength=128 | 与模型声明相同的坐标系 |
| `time_origin` | 是 | string | minLength=1; maxLength=128 | 显式UTC时区的ISO时间原点，如2026-10-01T00:00:00Z |
| `time_unit` | 是 | string | const="s" | times_seconds的单位固定为秒，相对time_origin |
| `contract_id` | 是 | string | const="online-observation-window-v1" | 外供预测观测窗口合同 |
| `model` | 是 | OnlineIdentity | — | 产生预测时声明使用的模型身份；本接口不验证模型执行 |
| `scale_reference` | 是 | OnlineScaleReference | — | 误差尺度的来源声明 |

### `OnlineObservationReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=128 | 不可变来源制品标识 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源版本，必须明确提供 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 完整文件小写SHA256，含sha256:前缀 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向 |
| `kind` | 是 | string | const="dataset" | 观测来源类型固定dataset |
| `format` | 是 | string | const="npz" | 未压缩NPZ，最多16MiB，包含predictions[N,K]、times_seconds[N]、error_scales[K] |
| `metadata` | 是 | OnlineObservationMetadata | — | 模型身份、样本/时间/物理轴和尺度声明 |

### `OnlineObservationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model` | 是 | OnlineModelReference | — | 只校验版本/摘要的模型来源，不调用推理 |
| `observations` | 是 | OnlineObservationReference | — | 外部提供的预测窗口，不是训练数据 |
| `labels` | 否 | OnlineLabelReference / null | — | 可省略或null；无标签时报告awaiting_labels，不判为正常 |
| `runtime_hours` | 是 | number | minimum=0.0 | 外部声明的运行小时，必须有限非负；本接口不认证运行时长 |
| `policy` | 否 | OnlineTriggerPolicy | — | 建议策略，不授权训练；默认阈值仅作为已有策略起点 |

### `OnlineObservationResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `report` | 是 | object | — | 完整观测报告；普通入口合同为online-supplied-observation-assessment-v1，父Run入口为online-parent-bound-observation-assessment-v1并附parent_binding。含指标、来源、策略、摘要及证据边界；source_binding_verified仅指字节/声明一致，execution_authorized恒false。 |

### `OnlineScaleReference`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `reference_id` | 是 | string | minLength=1; maxLength=128 | 固定误差尺度的规范或校准记录标识，仅声明不认证 |
| `version` | 是 | string | minLength=1; maxLength=128 | 尺度来源版本，不从当前窗口拟合 |

### `OnlineTriggerPolicy`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `point_err_thresh` | 否 | number | minimum=0.0; default=0.05 | 最大点误差阈值，0.05为声明尺度的5%，不是除以标签的相对误差 |
| `mean_err_thresh` | 否 | number | minimum=0.0; default=0.02 | 最大逐输出平均误差阈值，0.02为声明尺度的2% |
| `batch_interval_h` | 否 | number | minimum=0.0; default=100.0 | 建议批量更新所需的最小声明运行小时 |
| `retrain_interval_h` | 否 | number | minimum=0.0; default=500.0 | 保留的重训策略阈值；本单窗口入口不评估趋势、不建议全量重训 |
| `batch_min_samples` | 否 | integer | minimum=1.0; default=100 | 批量建议所需标签样本数；本接口不认证样本全新 |
| `retrain_min_samples` | 否 | integer | minimum=1.0; default=1000 | 保留的全量重训样本阈值，本入口不执行 |
| `expand_min_samples` | 否 | integer | minimum=1.0; default=500 | 保留的工况扩展样本阈值，本入口不评估输入漂移 |

### `OnnxFlatInputLayout`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `policy` | 是 | string | const="flat_channel_first_c_order" | 服务核验的通道优先C顺序展平策略，只读 |
| `flat_width` | 是 | integer | minimum=1.0 | 每条展平输入的元素总数，等于通道数乘各空间轴长度 |
| `grid_shape` | 是 | array<integer> | minItems=2; maxItems=4 | 不含批维度的目标网格形状：[C,L]、[C,H,W]或[C,D,H,W]，顺序不可改 |
| `reshape_shape` | 是 | array<integer> | minItems=3; maxItems=5 | 源单个Reshape实际形状，必须为[-1,C,空间轴]；-1仅用于批维度 |
| `shape_source` | 是 | string | minLength=1 | ONNX图中经解析的形状张量来源名称，只读且参与摘要 |
| `shape_source_type` | 是 | string | enum=["constant", "initializer"] | 形状来自固定Constant节点或initializer，不允许动态形状计算 |
| `allowzero` | 是 | integer | minimum=0.0; maximum=0.0 | 源Reshape的allowzero固定为0，不允许零尺寸替换语义 |

### `OnnxInitializationCreate`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_path` | 是 | string | minLength=1; maxLength=4096 | 外部后端已物化的绝对本地ONNX文件路径；不接受URL、网络共享或外部权重文件，最大32MiB |
| `source_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 原始ONNX完整字节的64位小写SHA256，不含sha256:前缀 |
| `target` | 是 | object | — | 批准CNN目标：固定component_definition、input_variables/output_variables及对应空间轴；不含训练超参 |
| `training_probe` | 是 | object | — | 显式探针数据：training_data为带版本/摘要/变量合同的本地NPZ ArtifactRef，split固定train；仅前2行、Adam一步 |
| `run_training_probe` | 是 | boolean | const=true | 必须显式true：授权本请求执行两行一步CPU探针，更新立即丢弃；不是正式训练Run |
| `normalization` | 否 | string | enum=["identity_preserve_source_semantics", "fixed_source_constants"]; default="identity_preserve_source_semantics" | 初始化归一化模式：默认仅无包装网格CNN；fixed_source_constants保留源Sub/Div→CNN→Mul/Add固定统计，使用归一化输出MSE；展平输入必须同时显式选择source_input_layout，不接受客户端统计 |
| `source_input_layout` | 否 | string | enum=["grid", "flat_channel_first_c_order"]; default="grid" | 源ONNX输入布局：默认grid为NCL/NCHW/NCDHW；flat_channel_first_c_order为[N,C×空间元素数]，仅允许单个受控Reshape且须配fixed_source_constants。训练NPZ始终保持六数组网格，不自动猜测布局 |

### `OnnxInitializationRecord`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | object | — | 算法服务登记的初始化ArtifactRef；提交订单时必须完整保留，不替换URI/版本/摘要 |
| `target` | 是 | object | — | 该初始化制品绑定的批准CNN结构、变量顺序和空间轴 |
| `initial_state_sha256` | 是 | string | — | 原始映射权重摘要，不是探针更新权重 |
| `training_ready` | 否 | boolean | const=false; default=false | 制品本身不授予训练许可；订单还需通过数据/图/设备/来源准入 |
| `normalization` | 否 | string | enum=["identity_preserve_source_semantics", "fixed_source_constants"]; default="identity_preserve_source_semantics" | 经源图核验的初始化统计策略；订单必须使用同一模式 |
| `normalization_sha256` | 否 | string / null | — | 固定源统计及其绑定的SHA256，仅fixed模式必有；无包装模式为null，不是客户端可修改参数 |
| `loss` | 否 | string | enum=["raw_output_mse", "source_normalized_output_mse"]; default="raw_output_mse" | 训练损失尺度：无包装为原单位MSE，固定统计包装为源统计归一化后的输出MSE；不声称继承原ONNX训练目标 |
| `input_layout` | 否 | OnnxFlatInputLayout / null | — | 服务从源图核验的完整展平布局，仅展平合同必有；网格合同为null，不能作为请求参数回传 |
| `input_layout_sha256` | 否 | string / null | — | 完整input_layout规范JSON的SHA256，仅展平合同必有；绑定原始输入顺序，不是训练许可证 |

### `OnnxInitializationSource`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | enum=["onnx-cnn-initialization-v1", "onnx-cnn-normalized-initialization-v1", "onnx-cnn-flat-normalized-initialization-v1"] | 服务初始化制品合同版本，须与登记artifact及normalization严格配对 |
| `node_id` | 是 | string | minLength=1; maxLength=256 | 配方中独立CNNFieldEncoder节点ID，须与目标组件一致 |
| `normalization` | 是 | string | enum=["identity_preserve_source_semantics", "fixed_source_constants"] | identity保留无包装源单位(mean=0/scale=1)；fixed仅使用源Sub/Div→CNN→Mul/Add的固定统计，不重新拟合；对应专用制品合同 |
| `artifact` | 是 | object | — | POST /onnx-initializations返回的完整artifact对象；服务核对ID、URI、版本、SHA256与合同 |

### `ParentCNNDriftRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `drift` | 是 | DriftRequest | — | 固定参考/当前窗口；参考样本ID须来自父原训练train切分 |
| `inputs` | 是 | OnlineCNNInputReference | — | 与当前漂移窗口相同ID/顺序的CNN网格输入，不执行预测 |
| `feature_mapping` | 是 | array<CNNDriftFeatureMapping> | minItems=1; maxItems=512 | 每个漂移特征显式映射一个通道/空间位置；拒绝重复位置，不认证物理单位 |

### `ParquetCoverageArtifact`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权的不可变数据制品标识。 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地路径或file URI；拒绝网络共享、远程地址和路径重定向。 |
| `kind` | 是 | string | const="dataset" | 固定为dataset。 |
| `format` | 是 | string | const="parquet" | 单个Parquet，文件/声明展开最多8MiB、footer最多128KiB，不接受目录。 |
| `version` | 是 | string | minLength=1; maxLength=128 | 不可变数据版本；不替代字节校验。 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 授权来源提供的完整文件小写SHA256，包含sha256:前缀。 |
| `metadata` | 是 | ParquetCoverageMetadata | — | 固定时序数据合同声明。 |

### `ParquetCoverageMetadata`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract_id` | 是 | string | const="timeseries-supervised-v1" | 既有监督时序数据合同，不表示已证明实际Run使用。 |

### `ParquetCoverageRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | ParquetCoverageArtifact | — | 已授权物化并固定摘要的时序文件。 |
| `columns` | 是 | array<string> | minItems=1; maxItems=16 | 1至16个唯一物理列名，按分析顺序，不执行训练变量映射。 |
| `row_start` | 是 | integer | minimum=0.0 | 物理行起点，包含该行；不按时间列重新排序。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 物理行终点，不含；选择1至4096行，不自动推断训练段。 |
| `parameters` | 是 | CoverageParameters | — | 按所选列顺序声明范围、单位、名称和分箱参数。 |

### `ProductionOrderList`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `orders` | 是 | array<object> | — | 生产单快照列表；条目字段可扩展，外部平台应按 order_id 建立业务映射 |

### `ProductionOrderPreflightCheck`

One stable section in the side-effect-free production preflight report.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `name` | 是 | string | enum=["graph", "data_bindings", "datasets", "shape", "device", "delivery", "acceptance", "runtime_admission", "pod_inputs", "pod_numerics", "pod_submission"] | 检查分组稳定名称；前端可据此定位配置页签 |
| `status` | 是 | string | enum=["passed", "failed", "warning", "not_applicable"] | 分组结果；failed阻止提交，warning须展示，not_applicable表示无需此项或前置未过而未执行，须结合中文说明 |
| `description_zh` | 是 | string | — | 该分组本次结果的中文解释 |
| `details` | 否 | object | — | 分组结构化证据；pod_submission含本次prerequisites_verified、verified_bindings、unresolved_bindings及execution_checks_pending，完整执行/物理来源/可复用授权均false；datasets含原单文件缺口、专项覆盖及剩余unverified_count。消费者须容忍新增键，不得绕过正式提交/执行复验 |

### `ProductionOrderPreflightResult`

Read-only aggregate validation of an exact ProductionOrderSubmit body.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 统一生产训练预检报告版本 |
| `validator_version` | 是 | string | — | 执行本次预检的DSNNML服务版本 |
| `validated_at` | 是 | string | — | 预检完成时间，ISO 8601 UTC时间 |
| `request_sha256` | 是 | string | — | 规范化完整请求正文的SHA-256；后端用其识别配置变化，不能当执行许可 |
| `valid` | 是 | boolean | — | 所有已执行的阻断性检查是否通过；warning不改变此字段 |
| `submission_ready` | 是 | boolean | — | 是否已完成当前订单适用的提交前必要检查并可尝试正式提交；POD须查看checks.pod_submission的本次联检汇总。不是执行成功或业务许可，正式提交/执行仍权威复验 |
| `side_effects` | 否 | boolean | const=false; default=false | 固定为false：不创建生产单、Run、队列任务、检查点或训练产物 |
| `order_id` | 是 | string | — | 本次预检使用或临时生成的订单ID；未提交，不占用该ID |
| `resolved_device` | 否 | string | default="" | 服务解析后的实际设备；设备检查失败时为空 |
| `execution_shape` | 否 | string | default="" | 识别出的执行形状；图检查失败时为空 |
| `execution_plan` | 否 | object | — | 只读阶段执行计划 |
| `training_capabilities` | 否 | TrainingCapabilities / null | — | 具体图的训练能力声明；不表示父模型或运行时资源已获准 |
| `delivery_capability` | 否 | object | — | 图级交付能力快照 |
| `checks` | 是 | array<ProductionOrderPreflightCheck> | — | 按固定分组返回的检查结果 |
| `dataset_validations` | 否 | array<object> | — | 逐数据绑定的真实文件预检报告；含binding_name及DatasetValidationResult字段 |
| `shape_validation` | 否 | ProductionShapeReport / null | — | 复用设计接口内核的结构/尺寸说明；前置阻断时未运行而为null。未覆盖/缺维度明确warning，不改变原生产权限；真实数据/图冲突仍由原分组阻断 |
| `pod_numerical_validation` | 否 | ProductionPODNumericalReport / null | — | 独立PODIdentification/PODProjection的限时CPU数值阶段，输入成功后分别核验训练设计矩阵或实际投影包身份；其它模型或更早拒绝为null，不属于纯Shape计算 |
| `error_items` | 否 | array<ApiError> | — | 阻止正式提交的稳定错误对象 |
| `warning_items` | 否 | array<ApiError> | — | 前后端必须展示或记录的稳定告警；warning不改变valid，但检查未完成仍可能使submission_ready=false，不能仅按告警级别开放提交 |

### `ProductionOrderRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `order_id` | 是 | string | — | 生产单 ID |
| `job_id` | 是 | string | — | 生产单创建或复用的算法运行 ID |
| `status` | 是 | string | — | 关联运行的当前状态，提交后通常为 pending |
| `idempotent_replay` | 否 | boolean | default=false | 是否命中既有幂等结果；true 表示没有新建生产单或运行 |
| `delivery_capability` | 否 | object | — | 提交时核定的交付能力；运行完成后仍应按实际 available_formats 门禁 |

### `ProductionOrderSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `publication_required` | 否 | boolean | default=false | true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。 |
| `training_control` | 否 | CNNTrainingControl / null | — | 可选独立CNN学习率控制；省略为普通训练，显式null拒绝。仅Windows默认thread管理器/受监督节点、CPU/ONNX且已配置可信策略与维护者资格清单时可用；先查询/capabilities/cnn-training-control。重新训练使用新Run/预算。失败恢复支持完整epoch续训或训练完成后的仅交付；逐次重验资格、检查点及同根剩余预算，不重置预算，预检不是执行许可。 |
| `initialization_policy` | 否 | string | enum=["runtime_policy", "fresh", "import_onnx"]; default="runtime_policy" | 初始化策略：runtime_policy 保持已校验恢复策略；fresh 按新单隔离旧权重；import_onnx 仅批准的独立自定义CNN/CPU且必须绑定服务登记的initialization_source。同单失败重试仍可恢复。 |
| `initialization_source` | 否 | OnnxInitializationSource / null | — | 仅import_onnx必填：node_id及完整服务登记artifact；无包装contract=onnx-cnn-initialization-v1配identity_preserve_source_semantics；网格固定统计contract=onnx-cnn-normalized-initialization-v1、展平固定统计contract=onnx-cnn-flat-normalized-initialization-v1均配fixed_source_constants。布局选择仅用于登记，订单不另传布局；禁止任意路径/统计替换或与fresh/incremental/HPO混用 |
| `delivery_options` | 否 | DeliveryOptions | — | 交付选项，不含训练参数 |
| `name` | 是 | string | — | 生产单显示名称 |
| `recipe_snapshot` | 是 | object | — | 提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改 |
| `data_bindings` | 否 | object | — | 数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。默认仅本地文件。S3 使用 s3://桶/key?versionId=固定版本；v2 动态接收预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder，CPU/CUDA、fresh、ONNX，必填 metadata.contract_id、metadata.size_bytes、version 和 checksum。预检临时读取，提交持久缓存，恢复不补下载。需要回存请指定 publication_required=true。以下为 v1 预备模式：S3限定独立预置LSTM/Parquet、CNN/NPZ（预置二维及受控自定义一/二/三维结构）、固定FieldSurrogate/NPZ、预置TransformerAnomalyDetector/window-anomaly-v1 NPZ、预置SACAgent/offline-control-v1环境NPZ，或预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，不含候选或搜索。独立ModalTruncationCompensator支持modal-supervision-npz-v1固定基底/快照/互斥切分单NPZ，CPU/fresh/ONNX；按原n_low及受控参数训练高阶系数，不拟合基底或重建全场。S3失败retry沿同宿主可信停止及指定epoch检查点严格恢复，损坏模型/优化器/来源拒绝，不静默从头训练；显式retrain另建fresh订单。独立RBFLifter支持interpolation_data端口的rbf-interpolation-v1五数组float32 NPZ、预置c/ridge/field_variables，CPU/fresh/ONNX；严格retry限同宿主thread执行、完整直接阶段，逐代校验普通停止凭据、固定输入、数值状态、报告及原模型身份，不重新拟合或跳过坏祖先。病态状态即使曾导出成功也可拒绝恢复；显式retrain另建fresh订单。只读检查有尺寸/数组/工作预算；不支持S3自定义RBF、候选、任意组合或搜索。SAC绑定node_id.environment而非training_data；恢复进度为episode，不是epoch，模拟策略不代表真实设备批准。另支持独立预置PODReducer的node_id.snapshots、field-snapshots-v1 Parquet、CPU/fresh/bundle；新拟合、原配置fresh重拟合及已完成直接来源阶段的严格retry。POD恢复只复用完整拟合阶段，不存在epoch；缺失/损坏阶段或停止证明不足拒绝，不回退全局缓存或重新拟合。新建POD纯阶段复用Run如再次交付失败，仅在服务端记录无子进程调用已返回并通过全祖先证据重验时允许再次retry；空进程列表、未返回或旧任务缺凭据均不能放行。独立预置DMDReducer亦支持field-snapshots-v1 Parquet及CPU/fresh/bundle的新拟合、显式fresh和完整阶段严格retry；恢复独立核验复数状态、dt及频率/增长率，指定来源缺失或损坏即拒绝，不重新拟合。连续交付失败须新Run的DMD专属纯复用返回凭据和全祖先重验通过，不复用POD凭据或补造历史记录。独立预置KrylovReducer/ BalancedTruncationReducer支持node_id.lti_system、continuous-lti-v1 NPZ的A/B/C/D矩阵，CPU/fresh/bundle新降阶和显式fresh；稳定连续系统、D=0，Krylov仅单输入。严格阶段retry要求完整原阶段、实际投影、矩阵/报告一致性及停止/祖先凭据；只复用原bundle，缺证旧包拒绝，不补造、不重新降阶。PODProjection另支持source/basis/trajectory三份专用合同NPZ分别固定S3版本，CPU/runtime_policy/bundle；保留坐标、单位、采样周期及轨迹的projection_sha256，不训练，不支持fresh/retrain。内部使用三对象v3绑定；S3投影retry仅复用验证完整的直接阶段，逐代核验专用停止凭据、固定投影包和来源，不自动重建或跳过损坏祖先。PODIdentification支持固定basis及连续编号training_0..N/evaluation_0..M轨迹，共3至32个专用NPZ端口分别固定S3版本；CPU/runtime_policy/bundle，保留角色、组和坐标/时间语义，实际执行为最小二乘辨识，不重新拟合基底、不使用epoch优化器。内部多对象v4绑定；S3 retry仅在直接完成阶段、数值状态、专用停止与逐代Run凭据均通过时复用，不重新辨识、不借其它祖先，保留部分产物；不支持fresh/retrain。显式场组合两个外部端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持独立多文件、派生组件或任意拓扑；服务逐端口保存来源绑定。不接受请求提供endpoint、密钥、size_bytes、storage或内部绑定凭据。预检/提交/执行均复验且不自动下载；缺失/篡改/撤权拒绝。S3来源可经现有retry按同宿主停止证明与检查点严格恢复，Transformer的S3 retry只允许指定来源，不回退全局检查点或从头训练；本地普通任务策略不因此改变。或经retrain按原配置显式fresh重训；不支持远程检查点或跨宿主迁移，202不保证恢复成功。 |
| `acceptance_criteria` | 否 | array<AcceptanceCriterionSubmit> | — | 验收规则快照：仅接受 v2 规则数组；省略或 [] 表示未申请验收且不可发布。非空时至少一条必选 end_to_end 规则；不接受旧对象或 null |
| `created_by` | 否 | string | default="" | 外部平台提交人标识；用于审计，不用于算法计算 |
| `order_id` | 否 | string / null | — | 可选指定生产单 ID；仅允许字母、数字、点、下划线和连字符 |
| `device` | 否 | string | default="cpu" | 目标训练设备：cpu \| gpu（cuda:0 别名）\| cuda \| cuda:N |
| `requested_delivery_format` | 否 | string / null | — | 要求本次运行必须产生的交付格式：onnx \| bundle \| fmu；真实 .fmu 未生成前 fmu 会被拒绝。 |
| `idempotency_key` | 否 | string / null | — | 客户端提交幂等键；同一键必须始终携带完全相同的请求快照 |

### `ProductionPODNumericalReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="production-pod-numerics-v1" | 统一订单下固定来源数值前提报告外壳，不是完整生产许可 |
| `node_id` | 是 | string | — | 本次订单的独立POD辨识或连续源投影节点ID |
| `component` | 是 | string | enum=["PODIdentification", "PODProjection"] | 按节点类型核验辨识设计矩阵或实际投影包身份；不混用两类报告 |
| `status` | 是 | string | enum=["passed", "failed", "warning", "not_applicable"] | 已通过、明确失败、忙/超时未核验、或前置输入未过而未执行 |
| `report` | 否 | IdentificationInspectionReport / ProjectionInspectionReport / null | — | 同对应独立校验接口的完整报告，按contract区分辨识/投影；失败/忙/超时/未执行均为null |
| `error_codes` | 否 | array<string> | — | 稳定的数值检查或证据不一致代码，不泄露路径/原始异常 |
| `numerical_prerequisites_verified` | 否 | boolean | default=false | 本次固定绑定下基底正交和辨识设计矩阵或投影数值前提是否已核验，不是完整执行资格 |
| `projection_artifact_identity_verified` | 否 | boolean | default=false | 仅PODProjection通过时为true；辨识或失败/未核验为false，不修改输入观察阶段的固定false |
| `full_execution_verified` | 否 | boolean | const=false; default=false | 未拟合权重、自由推进、独立误差或交付验收；提交前资格由checks.pod_submission独立汇总，不以运行后成功作为提交前置 |
| `description_zh` | 是 | string | — | 执行状态与未核验范围的中文解释 |

### `ProductionPODObservation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="pod-input-observations-v1" | 专用POD固定输入与整单声明/对齐/适用预算观察合同，不是数值拟合/交付结果 |
| `node_id` | 是 | string | — | 本次订单中被观察的独立节点ID |
| `component` | 是 | string | enum=["PODProjection", "PODIdentification"] | 连续源投影或采样辨识，不能混用维度/轨迹 |
| `status` | 是 | string | enum=["passed", "warning"] | 有界读取和当前观察规则通过，或忙/检查失败；不表示数值算法已执行 |
| `task_dimensions` | 是 | object | — | 实际文件确定的n/r/m/p及辨识独立训练轨迹步数；不是声明猜测 |
| `input_evidence` | 是 | array<ProductionShapeEvidence> | — | 实际观察的确切绑定、专用合同及固定SHA256；失败时不保留部分成功 |
| `array_shapes` | 是 | object | — | 按节点.端口.数组列出真实输入轴，辨识训练与评估轨迹分开 |
| `error_codes` | 是 | array<string> | — | 尺寸观察忙或检查失败的稳定代码；不泄露文件路径/内容 |
| `cross_file_consistency_verified` | 否 | boolean | default=false | 本次整单声明、对齐、去重及适用预算是否通过；不包含正交/可辨识或真实来源认证 |
| `cross_file_checks` | 否 | array<string> | — | 本次完成的跨文件检查中文清单；失败/忙时为空 |
| `budget_evidence` | 否 | object | — | 原读取器核验的累计输入/运算或推进输出/运算估算及上限，不是时间/内存SLA；失败时为空 |
| `numerical_admission_verified` | 是 | boolean | const=false | 没有执行正交/可辨识性/条件数等全部数值准入，不批准运行 |
| `projection_artifact_identity_verified` | 是 | boolean | const=false | 没有构建投影包，未验证轨迹声明的最终投影包摘要 |
| `description_zh` | 是 | string | — | 专用观察结果的中文解释 |
| `limitations` | 是 | array<string> | — | 字节/轴/元素限制和未验证事项；整单观察不改变单文件范围或放宽submission_ready |

### `ProductionShapeEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `binding_name` | 是 | string | — | 本次数据预检的确切节点.端口绑定 |
| `contract_id` | 是 | string | — | 实际匹配的数据合同，不从元数据推测数组尺寸 |
| `artifact_checksum` | 是 | string | — | 原数据预检读取时的摘要；不是后续执行许可 |

### `ProductionShapeReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="production-shapes-v1" | 统一预检的同内核Shape解释合同 |
| `status` | 是 | string | enum=["passed", "warning", "not_applicable"] | 解释已完成、信息/范围不足或不适用；Shape为说明项，不替换原阻断性校验 |
| `scope` | 是 | string | enum=["model", "graph", "none"] | 单模型调用、固定图或未选择；用于解析report内合同 |
| `node_id` | 是 | string / null | — | 单模型原节点ID；组合图为空 |
| `report` | 是 | object / null | — | 同一内核的model-shapes-v1或graph-shapes-v1结果，字段同对应设计接口；必要观察缺失时null，不伪造空成功。错误转换为统一ApiError |
| `task_dimensions` | 是 | object | — | 本次实际传入内核的尺寸，不将训练批量替代B；未知拟合秩仍保留符号 |
| `input_shapes` | 是 | object | — | 固定图本次使用的数据尺寸；来自已成功的数据预检观察，不重新读文件 |
| `dataset_evidence` | 是 | array<ProductionShapeEvidence> | — | 实际使用的本次成功通用/专用尺寸观察来源；专用观察不等于完整数值准入。空表示仅原配方结构，不表示已读数据 |
| `source_evidence` | 否 | array<ProductionShapeSourceEvidence> | — | 冻结CNN本次限时单并发CPU专项来源观察；可读取并校验权重，绝不训练；其他路径为空 |
| `specialized_observation` | 否 | ProductionPODObservation / null | — | POD投影/辨识的真实专用输入尺寸观察；其余为空。读取与实际拟合/投影分离，不创建产物 |
| `ignored_parameters` | 是 | object | — | 单模型按节点列出未传入Shape内核的训练/交付等参数；不是值已合法或可忽略生产准入 |
| `unresolved_fields` | 是 | array<string> | — | 缺少观察、超出静态范围或尚未覆盖的位置；必须显示，不能据此称整个结构已核验 |
| `description_zh` | 是 | string | — | 本次Shape解释结果的中文说明 |
| `side_effects` | 是 | boolean | const=false | 该适配与Shape计算不新增读文件、构造模型、设备访问或状态写入；外层预检原有I/O仍存在 |
| `dispatch_authorized` | 是 | boolean | const=false | 任何Shape结果均不授予执行或候选资格 |
| `limitations` | 是 | array<string> | — | 数据来源、静态预算、单调用范围及非生产许可边界 |

### `ProductionShapeSourceEvidence`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `node_id` | 是 | string | — | 冻结CNN图节点ID，不是来源CNN内部节点ID |
| `source_job_id` | 是 | string | — | 本服务管理的固定来源Run；不接受外部文件路径 |
| `source_identity` | 是 | string | — | 请求固定的来源身份；只有status=passed表示本次来源专项核验匹配 |
| `status` | 是 | string | enum=["passed", "warning"] | 本次来源观察状态；失败/忙/超时不提供结构 |
| `weights_verified` | 是 | boolean | — | 本次限时CPU来源专项是否核验权重；不修改纯Shape内层weights_verified=false语义 |
| `dataset_rechecked` | 是 | boolean | — | 来源专项独立重读数据，并与同次通用预检摘要/尺寸/窗口观察匹配；不是零I/O |
| `artifact_digests` | 是 | object | — | 成功观察的order/stage/checkpoint/model SHA256；不授权跳过执行重验 |
| `error_codes` | 是 | array<string> | — | 来源专项失败/忙/超时或观察不一致的稳定错误码，不泄露本地路径 |
| `description_zh` | 是 | string | — | 来源观察及限制的中文说明；不证明数据独立性或生产资格 |

### `ProjectionArtifactRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="model" | 投影制品类型，固定model |
| `format` | 是 | string | const="zip" | pod-source-projection-v1未压缩ZIP制品，最大64MiB |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | object | — | 须精确声明contract_id=pod-source-projection-v1，不接受额外元数据 |

### `ProjectionBuildInput`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="dataset" | 轨迹类型，固定dataset |
| `format` | 是 | string | const="npz" | 未压缩原矩阵NPZ；源算子A/B/C/D或固定基底basis/mean |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | object | — | 源pod-continuous-source-v1或基底pod-fixed-basis-v1合同及有序坐标、单位、坐标系 |

### `ProjectionBuildRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source` | 是 | ProjectionBuildInput | — | 连续源算子A/B/C/D，已授权本地文件，最大64MiB |
| `basis` | 是 | ProjectionBuildInput | — | 已有固定POD基底basis和mean，最大8MiB，不拟合新基底 |
| `sample_period_seconds` | 是 | number | exclusiveMinimum=0.0 | 正数固定推进周期，单位秒 |

### `ProjectionEvaluationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `projection` | 是 | ProjectionArtifactRef | — | 已构建的源算子POD投影包，不是原始快照或普通POD权重 |
| `trajectory` | 是 | ProjectionTrajectoryRef | — | 包含初态、控制、时间及全阶参考状态/输出的固定坐标验收轨迹 |

### `ProjectionEvaluationResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="pod-projection-evaluation-v1" | 评估报告合同版本 |
| `metrics` | 是 | object | — | 逐坐标RMSE、最大绝对误差和初态投影残差；仅所给轨迹范围 |
| `projection` | 是 | object | — | 实际评估投影包的标识、版本与摘要 |
| `trajectory` | 是 | object | — | 实际评估轨迹的标识、版本与摘要 |
| `coordinates` | 是 | object | — | 状态、控制、输出的有序坐标和物理单位 |
| `source_version` | 是 | string | — | 投影包内原算子声明版本 |
| `basis_version` | 是 | string | — | 投影包内POD基底声明版本 |
| `sample_period_seconds` | 是 | number | — | 固定推进周期，单位秒 |
| `description_zh` | 是 | string | — | 评估含义及不适用范围的中文说明 |

### `ProjectionInspectionDimensions`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `states` | 是 | integer | minimum=1.0; maximum=2048.0 | 原始状态维数n |
| `pod_modes` | 是 | integer | minimum=1.0; maximum=256.0 | 固定基底保留阶数r，不能超过n |
| `inputs` | 是 | integer | minimum=1.0; maximum=128.0 | 控制输入维数m |
| `outputs` | 是 | integer | minimum=1.0; maximum=512.0 | 观测输出维数p |
| `steps` | 是 | integer | minimum=1.0; maximum=10000.0 | 轨迹内固定周期控制区间数；本检查不推进轨迹 |

### `ProjectionInspectionReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="pod-projection-identity-inspection-v1" | 实际构建投影包与轨迹绑定身份核验合同 |
| `source` | 是 | ProjectionInspectionSource | — | 连续源算子的精确身份与声明 |
| `basis` | 是 | ProjectionInspectionSource | — | 固定POD基底的精确身份与声明 |
| `trajectory` | 是 | ProjectionInspectionSource | — | 声明投影包摘要的固定轨迹身份与声明 |
| `dimensions` | 是 | ProjectionInspectionDimensions | — | 实际输入维度及轨迹步数 |
| `artifact_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 本次在内存构建并回读核验的真实投影ZIP摘要；不是已登记制品 |
| `artifact_bytes` | 是 | integer | maximum=67108864.0; exclusiveMinimum=0.0 | 实际投影包字节数；本检查不持久化或返回ZIP |
| `sample_period_seconds` | 是 | number | exclusiveMinimum=0.0 | 投影构建及轨迹对齐的固定采样周期，单位秒 |
| `budget` | 是 | object | — | 原轨迹返回元素和推进运算预算；检查预算但不实际自由推进 |
| `projection_artifact_identity_verified` | 是 | boolean | const=true | 轨迹声明摘要与本次实际生成投影包摘要一致 |
| `cross_file_consistency_verified` | 是 | boolean | const=true | 固定来源、坐标、时间、尺寸和原预算已通过 |
| `numerical_prerequisites_verified` | 是 | boolean | const=true | 原构建器的基底正交与投影/离散数值检查通过，不证明轨迹误差或业务资格 |
| `training_performed` | 是 | boolean | const=false | 未训练、拟合基底或辨识动力学 |
| `rollout_performed` | 是 | boolean | const=false | 没有推进或评估参考轨迹 |
| `full_execution_verified` | 是 | boolean | const=false | 未验证完整订单执行、交付或业务达标 |
| `physical_provenance_verified` | 是 | boolean | const=false | 不认证数据提供方物理来源真实性 |
| `description_zh` | 是 | string | — | 本检查的范围与未验证内容 |

### `ProjectionInspectionRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source` | 是 | ProjectionBuildInput | — | 连续源算子A/B/C/D，已授权本地文件，最大64MiB |
| `basis` | 是 | ProjectionBuildInput | — | 已有固定POD基底basis和mean，最大8MiB，不拟合新基底 |
| `sample_period_seconds` | 是 | number | exclusiveMinimum=0.0 | 正数固定推进周期，单位秒 |
| `trajectory` | 是 | ProjectionTrajectoryRef | — | 绑定实际投影包摘要的固定参考轨迹；只核对输入及身份，不推进或评估误差 |

### `ProjectionInspectionSource`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1 | 原请求的固定来源标识；不新建制品 |
| `version` | 是 | string | minLength=1 | 本次核验的固定来源版本 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 由工作进程读取并由父进程重读核对的来源字节摘要 |
| `metadata` | 是 | object | — | 原请求精确坐标、单位及来源声明；不认证物理真实性 |

### `ProjectionRegistration`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact` | 是 | ProjectionArtifactRef | — | 服务登记的不可变投影制品引用，可用于轨迹评估 |
| `provenance` | 是 | object | — | 两份原来源的标识/版本/摘要、产物摘要及构建周期；不是业务授权凭据 |

### `ProjectionTrajectoryRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `artifact_id` | 是 | string | minLength=1; maxLength=256 | 外部授权来源制品标识 |
| `uri` | 是 | string | minLength=1; maxLength=4096 | 已物化的绝对本地文件路径或file URI，不支持远程或网络共享 |
| `kind` | 是 | string | const="dataset" | 轨迹类型，固定dataset |
| `format` | 是 | string | const="npz" | 五数组未压缩NPZ，最大32MiB；实数、固定时间网格 |
| `version` | 是 | string | minLength=1; maxLength=128 | 来源制品不可变版本，不替代内容摘要 |
| `checksum` | 是 | string | pattern="^sha256:[0-9a-f]{64}$" | 可信来源提供的完整文件SHA256，含sha256:前缀 |
| `metadata` | 是 | object | — | pod-projection-trajectory-v1合同、projection_sha256、coordinate_frame、有序states/controls/outputs名称单位、秒/零阶保持/起点输出声明；须与制品完全一致 |

### `RecoveryCapabilities`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `scope` | 是 | string | enum=["service", "graph"] | 服务级不列节点，图级按节点说明 |
| `checkpoint_eligibility` | 是 | string | const="not_evaluated" | 未读取并验证具体任务检查点，不代表可续训 |
| `nodes` | 是 | array<NodeRecoveryCapability> | — | 已校验生产图的逐节点声明 |
| `stage_reuse` | 是 | string | enum=["runtime_verification_required", "unsupported"] | runtime_verification_required表示须运行时验证；unsupported表示该图不复用完成阶段，不能与epoch/batch续训混同 |
| `possible_outcomes` | 是 | array<string> | — | 重试可能结果，不保证某一项发生 |
| `requirements_zh` | 是 | array<string> | — | 前后端必须保留的恢复边界说明 |

### `RedistributionRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `flows` | 是 | array<number> | maxItems=4096 | 各抽气口总质量流量，kg/s，非负；长度 N；不做面积加权 |
| `target_total` | 是 | number | — | 目标总质量流量，kg/s，非负 |
| `ratios` | 是 | array<number> | maxItems=4096 | 残差分配比例，非负、长度 N、总和 > 1e-12；服务内部归一化 |
| `mass_tol` | 否 | number | default=0.001 | 总流量相对残差容限，0 < 值 <= 1 |

### `RedistributionResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 耦合计算契约版本 |
| `device` | 否 | string | const="cpu"; default="cpu" | 本版同步计算固定使用 CPU float64；与训练设备目录无关 |
| `action` | 是 | string | enum=["direct", "corrected", "scaled", "recompute"] | direct=直接使用；corrected=空间守恒校正；scaled=时间积分比例校正；recompute=不可自动推进下游 |
| `reasons` | 否 | array<string> | — | 需要重算的机器可读原因；空数组表示无重算原因；服务不自动执行重算 |
| `flows` | 是 | array<number> | — | 最终各口流量，kg/s；产生负流量候选时返回原输入且 action=recompute |
| `actual_total` | 是 | number | — | 返回数组的总流量，kg/s |
| `mass_residual_before` | 是 | number | — | 原始总流量相对残差 |
| `mass_residual_after` | 是 | number | — | 返回数组的真实总流量相对残差 |

### `RestartValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 显式重启预检版本 |
| `job_id` | 是 | string | — | 原无进度失败Run |
| `check_scope` | 是 | string | const="restart_from_parent_admission" | 只读受理/文件检查；不加载模型、不预留任务、不训练 |
| `eligible` | 是 | boolean | — | 本次文件和身份检查通过；提交仍重新做父/数据数值预检，不保证训练成功 |
| `idempotent_replay` | 是 | boolean | — | 同键同请求是否已有重启Run |
| `existing_job_id` | 是 | string / null | — | 已有初始重启Run ID；未创建为null |
| `checked` | 是 | array<string> | — | 已通过的检查范围 |
| `pending_checks` | 是 | array<string> | — | 仍需检查父数值、数据、容量及训练质量 |
| `issues` | 是 | array<CandidateParentIssue> | — | 中文阻断原因；不回显内部文件路径 |

### `RetrainRequest`

Omitted configuration fields inherit; supplied objects replace in full.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `publication_required` | 否 | boolean | default=false | true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。 |
| `training_control` | 否 | CNNTrainingControl | — | 省略继承来源控制配置（普通来源仍无控制）；提供对象则完整替换且重新校验固定策略/当前资格，显式null拒绝。重训创建独立Run及预算，不继承父权重、控制动作或进度。 |
| `initialization_policy` | 否 | string | const="fresh"; default="fresh" | 重训固定fresh，不继承来源权重或恢复状态；本新单失败重试仍按能力门禁恢复完整epoch或仅交付。受控CNN逐次重验资格、检查点及同根剩余预算，不重置预算或自动从零回退。 |
| `delivery_options` | 否 | DeliveryOptions | — | 完整替换交付选项；省略继承，提供对象时应用其自身默认值 |
| `name` | 否 | string | — | 新生产单名称；省略时生成重训名称，显式 null 不接受 |
| `recipe_snapshot` | 否 | object | — | 完整替换配方；省略复制原配方并移除 CNN/LSTM/Transformer/GNN/FieldSurrogate/JointTemporalField incremental；GNN另移除batch_size/seed/checkpoint_interval_batches，FieldSurrogate另移除seed，Joint保留这些普通训练参数；显式配方不自动删除设置 |
| `data_bindings` | 否 | object | — | 完整替换数据绑定；省略复制原绑定，不做字典深层合并 |
| `acceptance_criteria` | 否 | array<AcceptanceCriterionSubmit> | — | 完整替换验收数组；省略继承，[] 清空，null 不接受 |
| `created_by` | 否 | string | default="" | 外部平台提交人标识；用于审计，不用于算法计算 |
| `order_id` | 否 | string / null | — | 可选指定生产单 ID；仅允许字母、数字、点、下划线和连字符 |
| `device` | 否 | string | — | 新训练设备；省略沿用配置来源任务设备，仍须当前设备准入 |
| `requested_delivery_format` | 否 | string / null | — | 要求本次运行必须产生的交付格式：onnx \| bundle \| fmu；真实 .fmu 未生成前 fmu 会被拒绝。 |
| `idempotency_key` | 否 | string / null | — | 客户端提交幂等键；同一键必须始终携带完全相同的请求快照 |

### `RetryValidation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 重试受理预检版本 |
| `job_id` | 是 | string | — | 失败来源任务 ID |
| `check_scope` | 是 | string | const="retry_admission" | 重试受理准备；Joint核对完整epoch文件；SAC候选做限时父数值/数据/运行预检；受控HPO监督恢复核对来源文件并隔离检查数值状态，不执行恢复或创建任务 |
| `eligible` | 是 | boolean | — | 当前是否可准备重试或重放既有请求，不代表可断点续训 |
| `checkpoint_eligibility` | 是 | string | enum=["not_evaluated", "not_fully_evaluated"] | not_evaluated表示未检查；专项检查通过后为not_fully_evaluated，具体已查项见checked；HPO或受控CNN可检查张量/优化器/RNG及资格，但实际恢复和执行环境仍须执行期重验，预检不授予执行许可 |
| `idempotent_replay` | 是 | boolean | — | 相同幂等请求是否已有任务；预检不创建或占用幂等键 |
| `existing_job_id` | 是 | string / null | — | 幂等重放时的既有任务 ID；新请求为 null，不预留任务 ID |
| `resolved_device` | 是 | string / null | — | 新请求为准入设备，幂等重放为既有任务设备且不重新探测；失败为 null |
| `checked` | 是 | array<string> | — | 通过的受理检查；POD新重试核对逐代Run/订单及启动/停止证据，确未调用者须有同库事务关闭的原许可，提交事务及执行前仍复验；普通幂等重放不重新派发。Joint仍重验父/来源/epoch文件；Transformer搜索公开门禁关闭期间仅观察状态/根订单/持久预算，不代表检查点或恢复许可 |
| `pending_checks` | 是 | array<string> | — | 仍待执行的数据、检查点、运行兼容和资源检查 |
| `issues` | 是 | array<CandidateParentIssue> | — | 稳定原因码及中文提示，不回显内部路径 |

### `RunOwnerObservation`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `scope` | 是 | string | const="local_tpe_owner" | 仅为当前算法服务进程的TPE所有者观察，不是跨实例存活证明 |
| `observed_status` | 是 | string | — | 本次观察时的仓库Run状态；与外层status分次读取，可能因并发完成而不同 |
| `owner_active` | 是 | boolean | — | 本机存在未结束Future及取消token；不保证子进程存活，false也不证明子进程已停止 |
| `cancel_request_status` | 是 | string | enum=["absent", "recorded", "unreadable"] | 取消请求证据：未记录、有效已记录、无法可靠读取；不可读不等于没有请求 |
| `cancel_requested` | 是 | boolean / null | — | 已记录取消意图为true，未记录为false，证据不可读为null；不代表已取消 |
| `coordination_required` | 是 | boolean | — | 非终态无本机所有者或请求证据不可读时为true；需所有者协调，不授权自动重跑或修改状态 |

### `RunReferenceReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.1"; default="1.1" | 只读引用观察版本；包含已提交引用方状态 |
| `job_id` | 是 | string | — | 被引用的目标Run |
| `status` | 是 | string | enum=["not_checked", "scanned", "incomplete"] | 未执行、完成本次限定范围扫描或未完整扫描；不是可删除判定 |
| `check_scope` | 是 | string | const="persisted_known_run_reference_graph" | 单个已提交数据库快照内的已知引用字段图；非全依赖图或清理锁 |
| `references` | 否 | array<object> | — | 直接声明的所有者/关联Run/已提交状态、字段、JSON Pointer及目标；reserved_without_run表示订单预留但无Run记录，非进程停止证明 |
| `indirect_references` | 否 | array<object> | — | 经已知字段间接可达的Run；每Run一条最短chain、distance与已提交状态，不代表实际恢复或停止证明 |
| `target_status` | 否 | string | default="not_observed" | 同一数据库快照的目标状态；not_registered/unknown/not_observed均不能判定已停止 |
| `scanned_records` | 是 | integer | — | 已完整处理的记录数 |
| `cleanup_allowed` | 否 | boolean | const=false; default=false | 无论是否发现引用，均不授权清理 |
| `issues` | 否 | array<object> | — | 机器错误码及中文说明 |
| `excluded_scopes` | 是 | array<string> | — | 未提交记录、文件内容、外部平台、其它字段、实时读者及已知字段图之外的依赖；已知图内有界间接声明另列indirect_references |
| `description_zh` | 是 | string | — | 中文范围说明 |

### `S3PublicationReceipt`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `uri` | 是 | string | — | 输出对象固定版本S3地址，带versionId；不是下载签名或访问凭据 |
| `size_bytes` | 是 | integer | exclusiveMinimum=0.0 | 固定版本对象的实际字节数 |
| `checksum` | 是 | string | — | 完整对象SHA-256摘要，格式sha256:加64位小写十六进制 |

### `S3PublicationStatus`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | — | 固定为s3-service-publication-v1；算法输出存储回执合同 |
| `qualification` | 是 | string | — | 固定为storage_receipt_only；不代表业务精度通过、模型资产登记或生产批准 |
| `status` | 是 | string | — | preparing准备意图、pending等待发布结算、succeeded已回读并结算、failed失败、canceled取消；任务排队/运行仍看Run.status |
| `source_run_id` | 是 | string | — | 最初冻结模型与模型卡的Run；仅发布重试仍引用该来源，不复制或重导出 |
| `publication_only` | 是 | boolean | — | 是否为新Run仅发布恢复；true不训练、不重导出、不重新生成模型卡 |
| `objects` | 否 | object | — | 已持久登记的固定版本对象：基础交付含model、model_card、manifest；已支持的场模型与时序组合交付另含inference_metadata推理说明。失败时可为部分回执，不表示整体发布成功 |

### `S3Routes`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `input_mode` | 是 | string | enum=["disabled", "prepared", "dynamic_versioned"] | 禁用、维护者预备或固定版本动态读取 |
| `dynamic_contracts` | 否 | object | — | 动态读取的预置组件与合同；GNNTopologyModel 代表预置 POD→GNN→PODDecoder |
| `preset_publication` | 否 | array<string> | — | v9 发布配置启用的预置路径，不表示已连接或精度达标 |
| `cuda_s3` | 否 | boolean | default=false | 本机 CUDA 可用，且存在动态输入与 v9 发布交集；具体订单以统一预检为准 |
| `max_cache_bytes` | 否 | integer | default=0 | 动态输入私有缓存总配额，0 表示未开启动态模式 |
| `max_input_bytes` | 否 | integer | default=0 | 单个输入对象字节上限，0 表示未配置 |
| `max_publication_bytes` | 否 | integer | default=0 | 一次发布字节上限，0 表示未配置 |

### `SACCandidateParameters`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `checkpoint_interval_steps` | 否 | integer / null | — | 完整交互步保存间隔；省略/null沿父，父未设置按0；0完整回合，正值每N个完整模拟转移与所需优化后及回合尾保存。仅CPU，重试不可改。 |
| `episodes` | 是 | integer | minimum=1.0; maximum=256.0 | 本次新训练回合数，不追加父进度；与horizon乘积不得超过10000 |
| `horizon` | 是 | integer | minimum=1.0; maximum=256.0 | 每回合最大交互步数 |
| `batch_size` | 是 | integer | minimum=1.0; maximum=256.0 | 每次更新采样数，不得超过总交互预算 |
| `lr` | 是 | number | exclusiveMinimum=0.0; exclusiveMaximum=1.0 | 新优化器学习率，不继承父优化器状态 |
| `seed` | 是 | integer | minimum=0.0; maximum=4294967295.0 | 新随机种子，重建回放与随机序列 |

### `SACCandidateSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | SAC候选预检请求版本 |
| `environment` | 是 | object | — | 新offline-control-v1本地ArtifactRef，含checksum和metadata.control_semantics；不下载远程文件 |
| `parameters` | 是 | SACCandidateParameters | — | 五项均须显式提供；预置hidden或自定义结构、gamma/tau仅取权威父配置，不允许覆盖或转换架构类别 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填，同一父Run下的提交幂等键；同键同请求不重复训练，不得包含首尾空白或控制字符 |

### `SACCandidateValidationRequest`

Read-only SAC preview, not a candidate creation request.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | SAC候选预检请求版本 |
| `environment` | 是 | object | — | 新offline-control-v1本地ArtifactRef，含checksum和metadata.control_semantics；不下载远程文件 |
| `parameters` | 是 | SACCandidateParameters | — | 五项均须显式提供；预置hidden或自定义结构、gamma/tau仅取权威父配置，不允许覆盖或转换架构类别 |

### `SACRunCoverageBinding`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `job_id` | 是 | string | — | 经过权威及数值核对的成功CPU SAC Run。 |
| `order_id` | 是 | string | — | 服务权威订单标识。 |
| `execution_fingerprint` | 是 | string | — | 完成阶段的执行配置指纹。 |
| `environment_sha256` | 是 | string | — | 与数值快照一致的来源环境完整文件摘要。 |
| `model_sha256` | 是 | string | — | 完成阶段交付模型摘要。 |
| `control_semantics_sha256` | 是 | string | — | Run控制语义声明摘要，不认证真实物理含义。 |
| `order_sha256` | 是 | string | — | 本次权威订单规范JSON摘要。 |

### `SACRunCoverageRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `environment_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 期望成功Run所绑定环境文件摘要；不含sha256:前缀，不接受外部路径。 |
| `member` | 是 | string | enum=["train_initial_states", "validation_initial_states", "test_initial_states"] | 显式选择初始状态成员，不默认使用训练集。 |
| `columns` | 是 | array<integer> | minItems=1; maxItems=16 | 按顺序选择唯一非负状态列下标。 |
| `row_start` | 是 | integer | minimum=0.0 | 成员行区间起点，包含。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 成员行区间终点，不含；不得超过原切分实际行数。 |
| `parameters` | 是 | CoverageParameters | — | 所选列对应的范围、名称、单位和分箱参数。 |

### `SACRunCoverageResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-sac-run-coverage-v1" | Run绑定覆盖报告合同。 |
| `source_report` | 是 | CoverageSourceResponse | — | 文件来源和所选初始状态子集的原始覆盖报告。 |
| `run_binding` | 是 | SACRunCoverageBinding | — | 权威订单、完成阶段及数值快照核对证据。 |
| `training_pool_binding_verified` | 是 | boolean | — | 仅选择train_initial_states且核对成功时为true；不证明每行均被episode抽中。 |
| `visited_states_verified` | 否 | boolean | const=false; default=false | 未分析实际策略访问状态轨迹。 |
| `persisted` | 否 | boolean | const=false; default=false | 当前入口同步返回，不保存Run绑定报告。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 不创建新Run，固定整数0。 |
| `limitations_zh` | 是 | array<string> | — | 绑定证据与覆盖对象的限制说明。 |
| `report_sha256` | 是 | string | — | 除本字段外完整Run绑定报告的规范JSON摘要。 |

### `SacArchitecturePlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | 已校验并带正确摘要的SAC受控MLP定义；仅独立CPU/ONNX模拟环境训练 |
| `state_dim` | 是 | integer | minimum=1.0; maximum=16.0 | 环境状态维数，1至16；仅调用方声明，不读取环境矩阵 |
| `action_dim` | 是 | integer | minimum=1.0; maximum=16.0 | 连续动作维数，1至16；边界固定[-1,1]，不是离散动作数 |

### `SacArchitecturePlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅定义、维度和规模规划有效，不是环境或生产资格 |
| `plan` | 否 | object / null | — | Actor双头、双Critic/目标网络逐层映射和参数量；不是内存或导出大小保证 |
| `production_training_supported` | 否 | boolean | const=true; default=true | SAC自定义定义已绑定独立CPU/ONNX模拟训练及受控完整回合恢复；不是当前环境、订单或检查点资格 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存组件、不读取数据、不构造模型、不训练或创建任务 |
| `error_items` | 否 | array<ApiError> | — | 定义、摘要或尺寸错误 |

### `SeededTPEOrderSubmit`

Root only; no retry request, route or operator enablement is implied.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `publication_required` | 否 | boolean | default=false | true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。 |
| `training_control` | 否 | CNNTrainingControl / null | — | 可选独立CNN学习率控制；省略为普通训练，显式null拒绝。仅Windows默认thread管理器/受监督节点、CPU/ONNX且已配置可信策略与维护者资格清单时可用；先查询/capabilities/cnn-training-control。重新训练使用新Run/预算。失败恢复支持完整epoch续训或训练完成后的仅交付；逐次重验资格、检查点及同根剩余预算，不重置预算，预检不是执行许可。 |
| `initialization_policy` | 否 | string | enum=["runtime_policy", "fresh"]; default="runtime_policy" | 仅普通新单初始化，不接受外部ONNX继承或增量候选搜索 |
| `initialization_source` | 否 | OnnxInitializationSource / null | — | 仅import_onnx必填：node_id及完整服务登记artifact；无包装contract=onnx-cnn-initialization-v1配identity_preserve_source_semantics；网格固定统计contract=onnx-cnn-normalized-initialization-v1、展平固定统计contract=onnx-cnn-flat-normalized-initialization-v1均配fixed_source_constants。布局选择仅用于登记，订单不另传布局；禁止任意路径/统计替换或与fresh/incremental/HPO混用 |
| `delivery_options` | 否 | object | — | 仅允许空对象；TPE不接受通用ONNX简化/FMU就绪选项，不静默丢弃这些字段 |
| `name` | 是 | string | — | 生产单显示名称 |
| `recipe_snapshot` | 是 | object | — | 提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改 |
| `data_bindings` | 否 | object | — | 数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。默认仅本地文件。S3 使用 s3://桶/key?versionId=固定版本；v2 动态接收预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder，CPU/CUDA、fresh、ONNX，必填 metadata.contract_id、metadata.size_bytes、version 和 checksum。预检临时读取，提交持久缓存，恢复不补下载。需要回存请指定 publication_required=true。以下为 v1 预备模式：S3限定独立预置LSTM/Parquet、CNN/NPZ（预置二维及受控自定义一/二/三维结构）、固定FieldSurrogate/NPZ、预置TransformerAnomalyDetector/window-anomaly-v1 NPZ、预置SACAgent/offline-control-v1环境NPZ，或预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，不含候选或搜索。独立ModalTruncationCompensator支持modal-supervision-npz-v1固定基底/快照/互斥切分单NPZ，CPU/fresh/ONNX；按原n_low及受控参数训练高阶系数，不拟合基底或重建全场。S3失败retry沿同宿主可信停止及指定epoch检查点严格恢复，损坏模型/优化器/来源拒绝，不静默从头训练；显式retrain另建fresh订单。独立RBFLifter支持interpolation_data端口的rbf-interpolation-v1五数组float32 NPZ、预置c/ridge/field_variables，CPU/fresh/ONNX；严格retry限同宿主thread执行、完整直接阶段，逐代校验普通停止凭据、固定输入、数值状态、报告及原模型身份，不重新拟合或跳过坏祖先。病态状态即使曾导出成功也可拒绝恢复；显式retrain另建fresh订单。只读检查有尺寸/数组/工作预算；不支持S3自定义RBF、候选、任意组合或搜索。SAC绑定node_id.environment而非training_data；恢复进度为episode，不是epoch，模拟策略不代表真实设备批准。另支持独立预置PODReducer的node_id.snapshots、field-snapshots-v1 Parquet、CPU/fresh/bundle；新拟合、原配置fresh重拟合及已完成直接来源阶段的严格retry。POD恢复只复用完整拟合阶段，不存在epoch；缺失/损坏阶段或停止证明不足拒绝，不回退全局缓存或重新拟合。新建POD纯阶段复用Run如再次交付失败，仅在服务端记录无子进程调用已返回并通过全祖先证据重验时允许再次retry；空进程列表、未返回或旧任务缺凭据均不能放行。独立预置DMDReducer亦支持field-snapshots-v1 Parquet及CPU/fresh/bundle的新拟合、显式fresh和完整阶段严格retry；恢复独立核验复数状态、dt及频率/增长率，指定来源缺失或损坏即拒绝，不重新拟合。连续交付失败须新Run的DMD专属纯复用返回凭据和全祖先重验通过，不复用POD凭据或补造历史记录。独立预置KrylovReducer/ BalancedTruncationReducer支持node_id.lti_system、continuous-lti-v1 NPZ的A/B/C/D矩阵，CPU/fresh/bundle新降阶和显式fresh；稳定连续系统、D=0，Krylov仅单输入。严格阶段retry要求完整原阶段、实际投影、矩阵/报告一致性及停止/祖先凭据；只复用原bundle，缺证旧包拒绝，不补造、不重新降阶。PODProjection另支持source/basis/trajectory三份专用合同NPZ分别固定S3版本，CPU/runtime_policy/bundle；保留坐标、单位、采样周期及轨迹的projection_sha256，不训练，不支持fresh/retrain。内部使用三对象v3绑定；S3投影retry仅复用验证完整的直接阶段，逐代核验专用停止凭据、固定投影包和来源，不自动重建或跳过损坏祖先。PODIdentification支持固定basis及连续编号training_0..N/evaluation_0..M轨迹，共3至32个专用NPZ端口分别固定S3版本；CPU/runtime_policy/bundle，保留角色、组和坐标/时间语义，实际执行为最小二乘辨识，不重新拟合基底、不使用epoch优化器。内部多对象v4绑定；S3 retry仅在直接完成阶段、数值状态、专用停止与逐代Run凭据均通过时复用，不重新辨识、不借其它祖先，保留部分产物；不支持fresh/retrain。显式场组合两个外部端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持独立多文件、派生组件或任意拓扑；服务逐端口保存来源绑定。不接受请求提供endpoint、密钥、size_bytes、storage或内部绑定凭据。预检/提交/执行均复验且不自动下载；缺失/篡改/撤权拒绝。S3来源可经现有retry按同宿主停止证明与检查点严格恢复，Transformer的S3 retry只允许指定来源，不回退全局检查点或从头训练；本地普通任务策略不因此改变。或经retrain按原配置显式fresh重训；不支持远程检查点或跨宿主迁移，202不保证恢复成功。 |
| `acceptance_criteria` | 否 | array<AcceptanceCriterionSubmit> | — | 验收规则快照：仅接受 v2 规则数组；省略或 [] 表示未申请验收且不可发布。非空时至少一条必选 end_to_end 规则；不接受旧对象或 null |
| `created_by` | 否 | string | default="" | 外部平台提交人标识；用于审计，不用于算法计算 |
| `order_id` | 是 | string | minLength=1; maxLength=128; pattern="^[A-Za-z0-9][A-Za-z0-9._-]*$" | 必填稳定生产单ID；TPE不会为重复请求重新随机生成订单身份 |
| `device` | 否 | string | const="cpu"; default="cpu" | 首版TPE公共合同仅CPU，不自动降级GPU请求 |
| `requested_delivery_format` | 是 | string | const="onnx" | 必须显式要求ONNX交付；不支持FMU或bundle |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填非空白提交幂等键；重放只返回原始Run，不重复派发 |

### `SensitivityEvaluationRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 来源成功Run交付ONNX的固定SHA256，无前缀。 |
| `analysis` | 是 | SensitivityPlanRequest | — | 分析方法、输入范围及采样预算。 |
| `selection` | 是 | SensitivitySelection | — | 模型输入单位和显式标量输出列，不接受表达式或自动聚合。 |

### `SensitivityPlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `method` | 是 | string | enum=["sobol", "morris"] | 分析方法；Sobol方差分解或Morris随机基点基本效应筛选。 |
| `bounds` | 是 | array<array<integer / number>> | minItems=1; maxItems=32 | 按模型输入列顺序排列的1至32组[下限,上限]，有限且下限小于上限；独立均匀采样。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=32 | 与范围等长的非空唯一输入名称；单项最长128字符，不认证模型轴或物理单位。 |
| `sample_count` | 是 | integer | minimum=2.0; maximum=4096.0 | Sobol基础样本数或Morris随机基点数；累计预测行数另受65536上限约束，不代表置信度保证。 |
| `seed` | 否 | integer | minimum=0.0; maximum=4294967295.0; default=0 | 局部采样随机种子，不修改模型或训练随机种子。 |
| `delta_frac` | 否 | integer / number / null | — | 仅Morris可用的扰动占输入量程比例，(0,1]，省略用0.1；Sobol禁止显式提交。 |

### `SensitivityPlanResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 否 | boolean | const=true; default=true | 仅表示分析参数及行数预算通过，不代表模型可执行。 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存模型、分析任务或Run。 |
| `model_checked` | 否 | boolean | const=false; default=false | 未读取或执行模型，未验证摘要、输入轴或输出选择。 |
| `execution_supported` | 否 | boolean | const=false; default=false | 此规划接口不授予模型执行资格；独立evaluate或tasks接口另验来源、模型及执行预算。 |
| `plan` | 是 | object | — | 规范化采样参数、输入分布及预计模型评估行数。 |
| `pending_checks` | 是 | array<string> | — | 提交实际分析前仍需完成的模型、输出语义及资源隔离检查。 |

### `SensitivityReportRef`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `report_id` | 是 | string | pattern="^[0-9a-f]{64}$" | 不可变报告内容摘要，也是下载标识。 |
| `persisted` | 否 | boolean | const=true; default=true | 已完成报告原子写入；不代表创建了训练或分析任务。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 同步评估不创建训练Run，固定整数0。 |
| `download_url` | 是 | string | — | 同一算法服务上的报告JSON附件相对地址。 |

### `SensitivitySelection`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `output_index` | 是 | integer | minimum=0.0; maximum=4095.0 | ONNX唯一输出张量中所选标量的列下标，从0开始。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=32 | 按输入列顺序声明单位，无量纲请写1；不自动换算。 |
| `output_name` | 是 | string | minLength=1; maxLength=128 | 调用方声明的所选标量输出名称。 |
| `output_unit` | 是 | string | minLength=1; maxLength=128 | 调用方声明的输出单位，不代表算法认证。 |

### `SensitivityTaskResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `task_id` | 是 | string | — | 算法分析任务标识，不是训练Run ID。 |
| `status` | 是 | string | enum=["pending", "running", "canceling", "canceled", "succeeded", "failed"] | 分析状态；服务中断不会自动重跑。 |
| `report_id` | 否 | string / null | — | 仅成功任务关联的不可变报告标识。 |
| `error_code` | 否 | string / null | — | 失败代码；中断重新分析需要新幂等键。 |
| `idempotent_replay` | 否 | boolean | default=false | 本次提交是否重放已有任务；查询和取消固定false。 |
| `download_url` | 否 | string / null | — | 成功报告的JSON附件相对地址。 |

### `SensitivityTaskSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 来源成功Run交付ONNX的固定SHA256，无前缀。 |
| `analysis` | 是 | SensitivityPlanRequest | — | 分析方法、输入范围及采样预算。 |
| `selection` | 是 | SensitivitySelection | — | 模型输入单位和显式标量输出列，不接受表达式或自动聚合。 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 同请求重复提交返回原任务；改变请求须使用新键。 |

### `ShapeDimensions`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `batch` | 否 | integer / string | default="B" | 批量：1～1000000整数或符号B，不分配张量；PODProjection省略此字段为一维向量，显式传入才为二维批，project/rollout禁止 |
| `spatial_shape` | 否 | array<integer / string> / null | — | 按L/HW/DHW顺序的空间尺寸：2～1000000整数或对应轴符号；省略优先使用网格参数，否则保留符号。不得与网格参数冲突 |
| `sequence_length` | 否 | integer / string / null | — | LSTM forward为1～1000000整数或T；Transformer为2～max_len整数或T；两者省略用seq_len，否则T，step不可传。POD可选1～1000000或T，省略仅[B,D/R]，给出为[B,T,D/R]沿末轴投影 |
| `pod_modes` | 否 | integer / string / null | — | GNN/POD/模态补偿的实际POD阶数声明；GNN为1～min(512,节点数×变量数)，POD受features/fit_samples及元素预算限制。缺省或R依赖拟合；POD配置固定n_modes时使用配置，不得冲突。模态补偿还须n_low＜R≤min(features,512)。PODProjection/PODIdentification必须显式整数1～min(states,256)，不接受R。不是已拟合证明 |
| `features` | 否 | integer / null | — | POD/DMD必填全场末轴D，1～1000000；模态补偿可选全场维数1～4096，仅限制POD秩，不是网络输入。调用方负责展平/变量顺序，接口不做reshape |
| `fit_samples` | 否 | integer / null | — | 实际拟合行数，可省略；POD/RBF为2～1000000，DMD为3～1000000。不是batch或切分前总行数；RBF多通道须填转成二维后的M×V行数 |
| `retained_modes` | 否 | integer / string / null | — | 仅DMD：实际保留模态数或R，不得冲突固定n_modes；N已知时≤min(D,N-1)，缺省自动阶数不猜值 |
| `prediction_steps` | 否 | integer / string / null | — | DMD predict必填、reconstruct可选：1～1000000或T。reconstruct省略时源码取模态数R，不是拟合N；从拟合起始时刻预测，无batch轴 |
| `source_points` | 否 | integer / null | — | RBF必填源点数S，2～1000000，受规划元素预算约束 |
| `target_points` | 否 | integer / null | — | RBF必填目标点数G，1～1000000，受规划元素预算约束 |
| `coordinate_dim` | 否 | integer / null | — | RBF必填坐标维数1、2或3，源点和目标点维数一致 |
| `channels` | 否 | integer / null | — | 仅RBF lift_channels必填：通道数V，1～1000000；空间轴升维而V保持不变，forward/lift不可传 |
| `state_dim` | 否 | integer / null | — | 仅SAC且必须显式提供：状态维度1～16，不读取环境矩阵猜测 |
| `states` | 否 | integer / null | — | ROM必填全阶状态数n，2～1000000且order<n；PODProjection/PODIdentification必填1～2048，均受原尺寸/预算约束 |
| `inputs` | 否 | integer / null | — | ROM必填输入数m，1～1000000；Krylov须1；PODProjection/PODIdentification必填1～128 |
| `outputs` | 否 | integer / null | — | ROM必填输出数p，1～1000000；Krylov须1；PODProjection/PODIdentification必填1～512 |
| `reduced_order` | 否 | integer / string / null | — | ROM实际降阶结果1～order或R；Krylov可能提前结束，未知保留R；BT成功时固定order。不是拟合证据 |
| `frequency_points` | 否 | integer / string / null | — | ROM transfer_function复频点数，1～1000000或F，默认F；不是生产评估frequency_points参数，不指定网格数值；reduce不可传 |
| `action_dim` | 否 | integer / null | — | 仅SAC且必须显式提供：连续动作维度1～16，不是离散动作类别数 |
| `trajectory_steps` | 否 | integer / null | — | PODProjection/PODIdentification rollout必填控制区间数T，1～10000整数；返回T+1状态及T起点输出，按现有元素/运算预算校验，不接受符号T |
| `training_trajectory_steps` | 否 | array<integer> / null | — | 仅PODIdentification identify必填：每条独立训练轨迹的控制区间数列表，每项1～10000，总转移≤10000且≥r+m+1；不跨轨迹配对，受既有元素/运算预算限制；无batch/sequence_length |

### `ShapeLayer`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `index` | 是 | integer | — | 零基操作索引；单次调用按真实顺序，SAC networks在每个call_group内按真实顺序 |
| `module_path` | 是 | string / null | — | 模型真实named_modules路径；函数式操作为null；共享Dropout可重复调用，不伪造模块名 |
| `operation` | 是 | string | — | 真实操作名称，包括激活、归一化、池化及展平 |
| `operation_kind` | 是 | string | enum=["module", "functional", "algorithm"] | 模块、函数操作或降阶/固定POD复合算法阶段；algorithm必须按说明解释，不冒充单个张量操作 |
| `description_zh` | 否 | string / null | — | 复合算法阶段、循环汇集等的中文语义说明 |
| `loop_group` | 否 | string / null | — | 循环体分组；frequency_points或trajectory_intervals内各行按单次迭代顺序重复，不把它当作批量solve |
| `repeat_count` | 否 | integer / string / null | — | 循环重复次数，如复频点数F或整数；不表示神经网络参数复制 |
| `additional_output_shapes` | 否 | object | — | 同一次操作的其他输出；BT SVD主输出为sv，这里为U及Vh，可被后续侧输入引用 |
| `additional_output_dtypes` | 否 | object | — | 其他输出类型，与additional_output_shapes对应 |
| `call_group` | 否 | string / null | — | SAC所属独立调用，如policy.forward、actor.forward、q1_t.forward或agent.alpha；networks中的不同组不能当成一条串行前向链 |
| `input_shape` | 是 | array<integer / string> | — | 该操作输入维度 |
| `output_shape` | 是 | array<integer / string> | — | 该操作输出维度 |
| `input_dtype` | 否 | string / null | — | DMD/RBF/ROM操作主输入类型；未解释类型或DMD生成步号无张量输入时为空 |
| `output_dtype` | 否 | string / null | — | DMD/RBF/ROM操作输出类型；DMD复数计算与取实部分开。未填写不推断成float32 |
| `side_input_dtypes` | 否 | object | — | 已解释的侧输入类型，与side_input_sources对应；其他模型可为空 |
| `input_source` | 否 | string / null | — | 有显式分支时的主输入来源，如layers[2].output_shape或buffer_shapes.node_pos；空表示沿顺序主链，不执行引用字符串 |
| `shape_status` | 是 | string | enum=["exact", "symbolic", "data_dependent"] | 精确、含运行时符号或依赖拟合数据；当前CNN不生成数据依赖维度 |
| `parameter_count` | 是 | integer / null | — | 本行拥有的可学习参数数量，不含缓冲区；Transformer未知窗口的位置编码、GNN未知秩的末层为null；GAT注意力向量计在函数式打分行，不重复计容器 |
| `source_field` | 是 | string | — | 结构参数来源字段，供前端定位 |
| `state_input_shapes` | 否 | object | — | 本层显式状态张量输入；LSTM step为h/c，forward使用隐式零状态故为空 |
| `state_output_shapes` | 否 | object | — | 本层产生的状态张量；LSTM forward会丢弃这些h/c，step则传回，不等同于整体模型输出 |
| `side_input_shapes` | 否 | object | — | 非主链侧输入；Transformer残差加法包含同形状的原始分支 |
| `side_input_sources` | 否 | object | — | 侧输入来源，如layers[1].output_shape；用于画连线，不能当成可执行表达式 |
| `parameter_shapes` | 否 | object | — | 需展开说明的真实参数路径及尺寸；注意力含QKV/out_proj，已计入该行，不重复计数；预置Transformer位置编码长度可为T；不是模块调用路径 |
| `logical_shapes` | 否 | object | — | 内部计算的逻辑尺寸；多头Q/K/V及分数不等于已物化张量、返回值或显存估计 |

### `ShapeParameterSummary`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `actor_parameter_count` | 是 | integer | minimum=0.0 | Actor全部参数，含mean与log_std两个头 |
| `critic_parameter_count` | 是 | integer | minimum=0.0 | 单个Critic参数数；q1/q2/q1_t/q2_t各自独立拥有 |
| `temperature_parameter_count` | 是 | integer | minimum=0.0 | 自动温度log_alpha参数数，固定1 |
| `optimizer_parameter_count` | 是 | integer | minimum=0.0 | 优化器持有：Actor+两个Critic+温度；不含两个目标网络 |
| `target_parameter_count` | 是 | integer | minimum=0.0 | 两个目标网络参数总数，软更新而非优化器更新 |
| `total_network_parameter_count` | 是 | integer | minimum=0.0 | 完整智能体参数总数，含目标网络和温度；不是各分项再次相加 |
| `policy_module_parameter_count` | 是 | integer | minimum=0.0 | 交付策略模块持有参数，等于完整Actor含双头 |
| `deterministic_path_parameter_count` | 是 | integer | minimum=0.0 | 影响确定性输出的参数，Actor除log_std头；不是策略模块存储量，双头实际仍执行 |

### `ShapeTopology`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `kind` | 是 | string | const="annulus" | 当前仅固定环面拓扑，不是任意用户图 |
| `aggregator` | 是 | string | enum=["sage", "gat"] | 均值聚合或稀疏多头邻域注意力 |
| `node_count` | 是 | integer | — | 节点数量=n_rings×n_sectors，最多1024 |
| `directed_edge_count` | 是 | integer | — | 去重后有向邻居项总数；GAT含显式自环，SAGE仅按实际周期邻接；不是无向边数或补齐槽位数 |
| `max_neighbors` | 是 | integer | — | 真实最大度；GAT索引/掩码的第二轴K，不能固定假设为5 |
| `n_rings` | 是 | integer | — | 径向圈数 |
| `n_sectors` | 是 | integer | — | 周向扇区数，首尾环绕 |
| `field_dimension` | 是 | integer | — | 节点数×场变量数；仅尺寸声明，不证明POD基或重建有效 |

### `TPEConfigurationPreview`

Configuration observation only, never a data check or execution ticket.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="cnn-tpe-order-v1" | CNN串行TPE订单合同；专用受理默认关闭，合同或预检报告不代表维护者已启用或授予执行权 |
| `configuration_valid` | 是 | boolean | const=true | 当前完整订单配置编译通过；不证明数据有效或训练可完成 |
| `runtime_versions` | 是 | object | — | 本次观察到的运行依赖版本；不是长期有效的执行许可 |
| `order_fingerprint` | 是 | string | pattern="^[0-9a-f]{64}$" | 当前订单合同指纹；不是Run ID或数据摘要 |
| `data_validation` | 是 | string | const="not_performed" | 配置预检不读取训练数据；数据预检须单独执行 |
| `dispatch_authorized` | 是 | boolean | const=false | 固定false：预检绝不授予执行权或登记任务 |
| `writes_performed` | 是 | boolean | const=false | 固定false：不写入订单、Run或训练工作区 |

### `TPEConfigurationPreviewRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `order` | 是 | object | — | 完整内部TPE订单配置快照，包含order_id、recipe_snapshot、data_bindings等；不登记生产单、不接受执行许可或任务状态字段 |

### `TPEDataPreview`

Bounded data observation, not a dataset lease or execution permission.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="cnn-tpe-order-v1" | CNN串行TPE订单合同；专用受理默认关闭，合同或预检报告不代表维护者已启用或授予执行权 |
| `configuration_valid` | 是 | boolean | const=true | 当前完整订单配置编译通过；不证明数据有效或训练可完成 |
| `runtime_versions` | 是 | object | — | 本次观察到的运行依赖版本；不是长期有效的执行许可 |
| `order_fingerprint` | 是 | string | pattern="^[0-9a-f]{64}$" | 当前订单合同指纹；不是Run ID或数据摘要 |
| `data_validation` | 是 | string | const="observed_valid" | 本次观察的数据检查通过；不保证源文件后续不变 |
| `dispatch_authorized` | 是 | boolean | const=false | 固定false：预检绝不授予执行权或登记任务 |
| `writes_performed` | 是 | boolean | const=true | 固定true：隔离预检写过临时报告，不表示修改订单或训练数据 |
| `dataset_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 本次实际读取数据文件的SHA256；不等于预留不可变数据版本 |
| `split_rows` | 是 | object | — | train、validation、test三个分区的正整数样本数 |
| `input_channels` | 是 | integer | exclusiveMinimum=0.0 | 实际数据输入通道数 |
| `output_variables` | 是 | integer | exclusiveMinimum=0.0 | 实际数据输出变量数 |
| `spatial_shape` | 是 | array<integer> | minItems=1; maxItems=3 | 实际网格空间尺寸；1～3个正整数，不包含样本或通道维 |
| `data_identity_reserved` | 是 | boolean | const=false | 固定false：没有锁定文件或取得数据租约 |
| `inspection_mode` | 是 | string | const="owned_process" | 由受控独立子进程完成观察 |
| `process_stopped` | 是 | boolean | const=true | 已验证本次预检进程树停止；不是其他训练进程或跨实例状态证明 |
| `write_scope` | 是 | string | const="temporary_report_only" | 写入仅限预检临时报告 |
| `persistent_state_modified` | 是 | boolean | const=false | 固定false：不创建或修改持久化Run/订单 |

### `TPEDataPreviewRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `order` | 是 | object | — | 完整内部TPE订单配置快照，包含order_id、recipe_snapshot、data_bindings等；不登记生产单、不接受执行许可或任务状态字段 |
| `timeout_seconds` | 否 | integer | minimum=1.0; maximum=45.0; default=30 | 数据预检超时秒数1～45，默认30；客户端断开不等于已取消，服务端仍按有界超时监督。不是训练预算。 |

### `TPEMultiCapabilities`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="cnn-multi-tpe-capabilities-v1" | 双目标CNN TPE接入能力合同；不是执行许可或环境检查结果 |
| `training_submission_supported` | 是 | boolean | const=true | 支持专用CPU/ONNX独立CNN双目标根订单；当前仅Windows默认thread管理器与自有节点进程，不支持任意目标、组合图或多种子重复 |
| `training_submission_enabled` | 是 | boolean | — | 仅反映维护者独立根提交开关，默认关闭，不证明操作系统或运行环境可用；单目标与多种子开关不启用此能力 |
| `failure_retry_supported` | 是 | boolean | const=true | 支持实际已闭合失败谱系的训练续接或仅交付恢复；重验完整祖先、检查点、累计预算和最终证明，仅交付不重新训练 |
| `failure_retry_enabled` | 是 | boolean | — | 维护者独立恢复开关，默认关闭；根提交开关不启用恢复 |
| `data_directories_configured` | 是 | boolean | — | 维护者已配置非空数据允许目录，不保证数据当前可读或有效 |
| `runtime_checked` | 是 | boolean | const=false | 能力查询不检查操作系统、管理器、依赖或数据、不创建Run；实际提交仍须通过运行环境及目录授权检查 |
| `submission_endpoint` | 是 | string | const="/cnn/tpe/multi/orders" | POST双目标根订单专用入口，不能使用通用production-orders或其它TPE入口 |
| `retry_endpoint_template` | 是 | string | const="/cnn/tpe/multi/jobs/{job_id}/retry" | POST失败恢复入口，job_id只能引用直接失败来源；请求只接受幂等键和审计原因 |
| `retry_scope` | 是 | string | const="closed_training_preparation_or_delivery_failure_lineage" | 支持已证明关闭的训练、准备、导出、发布、仅交付导入及最终化失败；保留全部祖先、部分产物与累计账目；缺少实际停止证明、预算耗尽、取消或提交不确定时拒绝自动恢复，须核对协调状态 |
| `automatic_restart_supported` | 是 | boolean | const=false | 服务重启不自动重新派发；同键重放只返回原Run，队列拒绝留下的pending登记也不再次派发 |
| `standalone_preflight_supported` | 是 | boolean | const=false | 现有独立TPE预检只支持单目标；双目标受理内部执行配置与数据观察 |
| `parameter_schema` | 是 | object | — | 双目标TPE参数Schema及中文说明；固定最小化验证标准化MSE和可训练参数量，预先指定交付优先级，不证明完整订单有效或精度达标 |

### `TPEOrderSubmit`

Reuse order fields, with explicit supported TPE differences.

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `publication_required` | 否 | boolean | default=false | true 要求匹配服务端 S3 发布配置并完成固定版本回读；不匹配不建任务。false 沿用服务策略，不保证发布。 |
| `training_control` | 否 | CNNTrainingControl / null | — | 可选独立CNN学习率控制；省略为普通训练，显式null拒绝。仅Windows默认thread管理器/受监督节点、CPU/ONNX且已配置可信策略与维护者资格清单时可用；先查询/capabilities/cnn-training-control。重新训练使用新Run/预算。失败恢复支持完整epoch续训或训练完成后的仅交付；逐次重验资格、检查点及同根剩余预算，不重置预算，预检不是执行许可。 |
| `initialization_policy` | 否 | string | enum=["runtime_policy", "fresh"]; default="runtime_policy" | 仅普通新单初始化，不接受外部ONNX继承或增量候选搜索 |
| `initialization_source` | 否 | OnnxInitializationSource / null | — | 仅import_onnx必填：node_id及完整服务登记artifact；无包装contract=onnx-cnn-initialization-v1配identity_preserve_source_semantics；网格固定统计contract=onnx-cnn-normalized-initialization-v1、展平固定统计contract=onnx-cnn-flat-normalized-initialization-v1均配fixed_source_constants。布局选择仅用于登记，订单不另传布局；禁止任意路径/统计替换或与fresh/incremental/HPO混用 |
| `delivery_options` | 否 | object | — | 仅允许空对象；TPE不接受通用ONNX简化/FMU就绪选项，不静默丢弃这些字段 |
| `name` | 是 | string | — | 生产单显示名称 |
| `recipe_snapshot` | 是 | object | — | 提交时冻结的 ModelGraph/配方快照；后续运行不得原地修改 |
| `data_bindings` | 否 | object | — | 数据端口绑定：键必须为已声明的 node_id.port，值必须为含 artifact_id 的 ArtifactRef 对象；不接受字符串、id 别名或未知字段，扩展信息放入 metadata。默认仅本地文件。S3 使用 s3://桶/key?versionId=固定版本；v2 动态接收预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder，CPU/CUDA、fresh、ONNX，必填 metadata.contract_id、metadata.size_bytes、version 和 checksum。预检临时读取，提交持久缓存，恢复不补下载。需要回存请指定 publication_required=true。以下为 v1 预备模式：S3限定独立预置LSTM/Parquet、CNN/NPZ（预置二维及受控自定义一/二/三维结构）、固定FieldSurrogate/NPZ、预置TransformerAnomalyDetector/window-anomaly-v1 NPZ、预置SACAgent/offline-control-v1环境NPZ，或预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，不含候选或搜索。独立ModalTruncationCompensator支持modal-supervision-npz-v1固定基底/快照/互斥切分单NPZ，CPU/fresh/ONNX；按原n_low及受控参数训练高阶系数，不拟合基底或重建全场。S3失败retry沿同宿主可信停止及指定epoch检查点严格恢复，损坏模型/优化器/来源拒绝，不静默从头训练；显式retrain另建fresh订单。独立RBFLifter支持interpolation_data端口的rbf-interpolation-v1五数组float32 NPZ、预置c/ridge/field_variables，CPU/fresh/ONNX；严格retry限同宿主thread执行、完整直接阶段，逐代校验普通停止凭据、固定输入、数值状态、报告及原模型身份，不重新拟合或跳过坏祖先。病态状态即使曾导出成功也可拒绝恢复；显式retrain另建fresh订单。只读检查有尺寸/数组/工作预算；不支持S3自定义RBF、候选、任意组合或搜索。SAC绑定node_id.environment而非training_data；恢复进度为episode，不是epoch，模拟策略不代表真实设备批准。另支持独立预置PODReducer的node_id.snapshots、field-snapshots-v1 Parquet、CPU/fresh/bundle；新拟合、原配置fresh重拟合及已完成直接来源阶段的严格retry。POD恢复只复用完整拟合阶段，不存在epoch；缺失/损坏阶段或停止证明不足拒绝，不回退全局缓存或重新拟合。新建POD纯阶段复用Run如再次交付失败，仅在服务端记录无子进程调用已返回并通过全祖先证据重验时允许再次retry；空进程列表、未返回或旧任务缺凭据均不能放行。独立预置DMDReducer亦支持field-snapshots-v1 Parquet及CPU/fresh/bundle的新拟合、显式fresh和完整阶段严格retry；恢复独立核验复数状态、dt及频率/增长率，指定来源缺失或损坏即拒绝，不重新拟合。连续交付失败须新Run的DMD专属纯复用返回凭据和全祖先重验通过，不复用POD凭据或补造历史记录。独立预置KrylovReducer/ BalancedTruncationReducer支持node_id.lti_system、continuous-lti-v1 NPZ的A/B/C/D矩阵，CPU/fresh/bundle新降阶和显式fresh；稳定连续系统、D=0，Krylov仅单输入。严格阶段retry要求完整原阶段、实际投影、矩阵/报告一致性及停止/祖先凭据；只复用原bundle，缺证旧包拒绝，不补造、不重新降阶。PODProjection另支持source/basis/trajectory三份专用合同NPZ分别固定S3版本，CPU/runtime_policy/bundle；保留坐标、单位、采样周期及轨迹的projection_sha256，不训练，不支持fresh/retrain。内部使用三对象v3绑定；S3投影retry仅复用验证完整的直接阶段，逐代核验专用停止凭据、固定投影包和来源，不自动重建或跳过损坏祖先。PODIdentification支持固定basis及连续编号training_0..N/evaluation_0..M轨迹，共3至32个专用NPZ端口分别固定S3版本；CPU/runtime_policy/bundle，保留角色、组和坐标/时间语义，实际执行为最小二乘辨识，不重新拟合基底、不使用epoch优化器。内部多对象v4绑定；S3 retry仅在直接完成阶段、数值状态、专用停止与逐代Run凭据均通过时复用，不重新辨识、不借其它祖先，保留部分产物；不支持fresh/retrain。显式场组合两个外部端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持独立多文件、派生组件或任意拓扑；服务逐端口保存来源绑定。不接受请求提供endpoint、密钥、size_bytes、storage或内部绑定凭据。预检/提交/执行均复验且不自动下载；缺失/篡改/撤权拒绝。S3来源可经现有retry按同宿主停止证明与检查点严格恢复，Transformer的S3 retry只允许指定来源，不回退全局检查点或从头训练；本地普通任务策略不因此改变。或经retrain按原配置显式fresh重训；不支持远程检查点或跨宿主迁移，202不保证恢复成功。 |
| `acceptance_criteria` | 否 | array<AcceptanceCriterionSubmit> | — | 验收规则快照：仅接受 v2 规则数组；省略或 [] 表示未申请验收且不可发布。非空时至少一条必选 end_to_end 规则；不接受旧对象或 null |
| `created_by` | 否 | string | default="" | 外部平台提交人标识；用于审计，不用于算法计算 |
| `order_id` | 是 | string | minLength=1; maxLength=128; pattern="^[A-Za-z0-9][A-Za-z0-9._-]*$" | 必填稳定生产单ID；TPE不会为重复请求重新随机生成订单身份 |
| `device` | 否 | string | const="cpu"; default="cpu" | 首版TPE公共合同仅CPU，不自动降级GPU请求 |
| `requested_delivery_format` | 是 | string | const="onnx" | 必须显式要求ONNX交付；不支持FMU或bundle |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填非空白提交幂等键；重放只返回原始Run，不重复派发 |

### `TPEPreflightCapabilities`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="cnn-tpe-preflight-capabilities-v1" | 预检能力发现合同，不是执行合同或任务许可 |
| `configuration_endpoint` | 是 | string | const="/cnn/tpe/preflight/configuration" | POST配置预检入口，不读取训练数据 |
| `data_endpoint` | 是 | string | const="/cnn/tpe/preflight/data" | POST隔离数据预检入口，需维护者配置目录且运行环境满足要求 |
| `data_directories_configured` | 是 | boolean | — | 本服务已配置非空数据允许目录；不证明目录当前可读、数据有效或运行环境满足要求 |
| `runtime_checked` | 是 | boolean | const=false | 能力查询不检查操作系统、管理器或训练依赖；每次预检另行检查实际环境，不授予执行资格 |
| `training_submission_supported` | 是 | boolean | const=true | 已实现专用独立CNN CPU/ONNX TPE提交入口；当前仅Windows默认thread管理器与自有节点进程，不代表本机已启用或通用生产单接口支持TPE |
| `training_submission_enabled` | 是 | boolean | — | 仅反映本机维护者配置的提交开关，不证明操作系统或运行环境可用；即使为true，实际请求仍须通过数据与环境检查 |
| `submission_endpoint` | 是 | string | const="/cnn/tpe/orders" | 专用POST提交入口；不是通用production-orders接口 |
| `failure_retry_supported` | 是 | boolean | const=true | 已实现专用失败恢复入口；仅接受支持的已关闭失败TPE来源，仍须验证检查点与预算 |
| `failure_retry_enabled` | 是 | boolean | — | 本机维护者是否启用TPE恢复，与提交开关一致 |
| `retry_endpoint_template` | 是 | string | const="/cnn/tpe/jobs/{job_id}/retry" | POST失败恢复入口，job_id为直接失败来源；不修改训练参数 |
| `http_cancellation_supported` | 是 | boolean | const=false | 没有独立HTTP预检取消句柄 |
| `client_disconnect_cancels` | 是 | boolean | const=false | 客户端断开不会自动取消预检；服务端继续有界监督 |
| `max_timeout_seconds` | 是 | integer | const=45 | 数据预检可配置的最大超时秒数，不是训练预算 |
| `default_timeout_seconds` | 是 | integer | const=30 | 数据预检默认超时秒数 |
| `parameter_schema` | 是 | object | — | TPE参数JSON Schema，带中文说明；通过它不等于完整订单或数据有效 |

### `TPERetryRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 必填来源Run内幂等键；只创建一个恢复子Run，重放不再次派发 |
| `reason` | 否 | string | maxLength=500; default="" | 可选的人工重试原因，仅用于审计 |

### `TPESeededCapabilities`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="cnn-seeded-tpe-capabilities-v1" | 多种子根订单能力发现合同，不是执行许可 |
| `training_submission_supported` | 是 | boolean | const=true | 代码已支持专用多种子根订单提交；当前仅Windows默认thread管理器与自有节点进程，不是任意组合或通用生产单入口 |
| `training_submission_enabled` | 是 | boolean | — | 仅反映维护者独立提交开关，不证明操作系统、运行环境和数据已通过检查；为true不授予执行资格 |
| `data_directories_configured` | 是 | boolean | — | 已配置非空允许目录；不保证数据当前可读或有效 |
| `runtime_checked` | 是 | boolean | const=false | 查询不检查操作系统、管理器或训练依赖，不执行数据检查或创建Run；实际提交仍须检查运行环境 |
| `submission_endpoint` | 是 | string | const="/cnn/tpe/seeded/orders" | POST多种子根订单专用入口 |
| `failure_retry_supported` | 是 | boolean | const=true | 支持已闭合训练失败根Run及训练失败/异常退出/准备失败闭合子Run的多代恢复；已闭合明确导出/发布失败根Run、明确交付失败子Run及已提交并闭合的仅交付导入失败子Run支持新Run仅交付恢复，不重新训练；须重验实际停止、完整数值来源和累计预算，不保证短预算内完成 |
| `failure_retry_enabled` | 是 | boolean | — | 维护者独立恢复开关，默认关闭；根订单/单种子开关不会启用恢复 |
| `retry_endpoint_template` | 是 | string | const="/cnn/tpe/seeded/jobs/{job_id}/retry" | POST多种子专用恢复入口；不能使用单种子或通用重试接口 |
| `retry_scope` | 是 | string | const="closed_training_preparation_or_delivery_failure_lineage" | 已闭合训练失败根Run、已闭合明确导出/发布失败根Run及已证明训练失败/异常退出/准备失败或明确导出/发布失败的failed子Run；根交付失败须有已提交failed结算、实际停止、受保护闭合与历史终态重验；仅交付导入失败须结算并闭合，从完整祖先重新导入，保留直接父谱系与累计账目，不复用半成品；交付恢复不重新训练、不增加epoch预留；保留部分产物、祖先证据及累计耗时；仅交付来源预算耗尽时登记前422拒绝，不创建新Run；凭据落盘但数据库提交不确定时保留原凭据并需维护者协调，不自动闭合或重新派发；停止证明缺失、取消、未闭合、提交不确定及异常退出根Run不支持 |
| `automatic_restart_supported` | 是 | boolean | const=false | 服务重启不自动重派发未完成多种子任务；须核对协调状态 |
| `standalone_preflight_supported` | 是 | boolean | const=false | 现有独立TPE预检接口仅接受单种子；多种子提交内部仍执行检查 |
| `parameter_schema` | 是 | object | — | 多种子TPE参数JSON Schema及中文说明；不等同完整订单校验 |

### `TemporalDesignPlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `recipe_snapshot` | 是 | object | — | 派生POD和LSTM的固定同网格三节点配方；包含temporal_data时序及轴约定 |
| `total_rows` | 是 | integer | minimum=3.0; maximum=1000000.0 | 调用方声明的总时间行数；不是窗口数，不读取文件 |

### `TemporalDesignPlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 仅定义、图、时间段窗口数及尺寸预算通过，不是数据或生产资格 |
| `plan` | 否 | object / null | — | 时间切分、窗口数、POD阶数上界、系数维度和归一化所有权 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 固定派生POD/LSTM同网格CPU路径已接通；不等于当前数据或生产单资格 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存组件、不读取数据、不拟合或训练、不创建任务 |
| `error_items` | 否 | array<ApiError> | — | 定义、配方或时间切分规划错误 |

### `TimeAlignmentRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_times` | 是 | array<number> | maxItems=4096 | 源时间点，秒；严格递增，至少 3 点，最多 4096 点 |
| `values` | 是 | array<array<number>> | maxItems=4096 | 源数据矩阵 [T_source,D]；D=1..32，总元素 <=65536；同一通道单位必须一致 |
| `target_times` | 是 | array<number> | maxItems=4096 | 目标时间点，秒；严格递增，至少 2 点；不得超出源区间，输出元素 <=65536 |
| `conservative` | 否 | boolean | default=true | 是否保持各通道时间积分；true 要求源/目标区间端点完全相同；不是一般信号都需要此约束 |
| `tol_direct` | 否 | number | default=0.001 | 无需修正的相对积分残差阈值；0 < 值 <= tol_scale |
| `tol_scale` | 否 | number | default=0.01 | 允许比例修正的残差上限；tol_direct <= 值 <= 1；达到上限即 recompute |

### `TimeAlignmentResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 否 | string | const="1.0"; default="1.0" | 耦合计算契约版本 |
| `device` | 否 | string | const="cpu"; default="cpu" | 本版同步计算固定使用 CPU float64；与训练设备目录无关 |
| `action` | 是 | string | enum=["direct", "corrected", "scaled", "recompute"] | direct=直接使用；corrected=空间守恒校正；scaled=时间积分比例校正；recompute=不可自动推进下游 |
| `reasons` | 否 | array<string> | — | 需要重算的机器可读原因；空数组表示无重算原因；服务不自动执行重算 |
| `target_times` | 是 | array<number> | — | 目标时间轴，秒 |
| `values` | 是 | array<array<number>> | — | 对齐后的 [T_target,D] 矩阵，单位与输入相同；recompute 时仅供诊断 |
| `cons_residual_before` | 是 | number / null | — | 插值后修正前的最大通道积分相对残差；非守恒模式为 null |
| `cons_residual_after` | 是 | number / null | — | 最终返回数据的最大通道积分相对残差；非守恒模式为 null |
| `source_integrals` | 是 | array<number> / null | — | 源数据各通道梯形时间积分；单位=输入通道单位×秒；非守恒模式为 null |
| `result_integrals` | 是 | array<number> / null | — | 返回数据各通道梯形时间积分；非守恒模式为 null |

### `TrainingCapabilities`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | — | 训练操作声明版本 |
| `scope` | 是 | string | enum=["service", "graph"] | 全局规则或已通过生产形状检查的具体图 |
| `parent_eligibility` | 是 | string | const="not_evaluated" | 本声明未检查父任务、原生快照及数据资格，不代表可直接微调 |
| `modes` | 是 | array<TrainingOperationCapability> | — | 四种训练操作能力 |
| `recovery` | 是 | RecoveryCapabilities | — | 恢复粒度声明，不改变重试接口或授予任务恢复资格 |

### `TrainingOperationCapability`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `operation` | 是 | string | enum=["new_training", "retrain", "retry", "fine_tune"] | 用户操作；不同于图的 staged/joint 训练编排 |
| `name_zh` | 是 | string | — | 中文入口名 |
| `description_zh` | 是 | string | — | 操作的中文语义 |
| `status` | 是 | string | enum=["conditional", "planned", "unsupported"] | conditional 仍须预检；planned/unsupported 不可开放 |
| `endpoint` | 否 | string / null | — | 现有提交入口；null 表示不可提交 |
| `initialization` | 是 | string | — | 初始化或恢复机制；规划入口不代表已实现 |
| `initialization_policies` | 否 | array<string> | — | 本入口当前可选初始化策略；服务级为候选集合，提交前须查询具体图；非新建入口为空 |
| `reason_code` | 是 | string | — | 稳定限制原因码 |
| `reason_zh` | 是 | string | — | 限制或待校验原因 |
| `editable_fields` | 是 | array<string> | — | 本入口可提交的字段；类型与范围读取对应 OpenAPI 请求模型 |
| `frozen_fields` | 是 | array<string> | — | 不得在本入口变更的配置或模型语义 |
| `requirements_zh` | 是 | array<string> | — | 使用条件与尚未校验的限制 |

### `TrainingParameterCatalog`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `schema_version` | 是 | string | const="1.0" | 训练参数聚合目录版本，不是模型或组件目录版本 |
| `validation_scope` | 是 | string | const="declarative_only" | 仅声明式表单约束；未执行图、文件、跨字段或运行资格校验 |
| `training_capabilities` | 是 | TrainingCapabilities | — | 同源服务级训练入口声明，不代表具体模型图或父模型已通过检查 |
| `request_schemas` | 是 | object | — | 按 operation 索引的独立请求 JSON Schema，含本地 $defs；未实现入口为 null。每份 Schema 须单独解析，不能合并 $defs |
| `component_catalog` | 是 | ComponentCatalog | — | 与组件目录接口同源；含参数定义、中文解释、默认值及节点使用合同，不表示任意组合可训练 |
| `validation_notes_zh` | 是 | array<string> | — | 前端建表单与校验时必须保留的语义边界 |

### `TransformerArchitecturePlanRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `definition` | 是 | object | — | 含正确摘要的固定Transformer整窗重构定义 |
| `n_sensors` | 是 | integer | minimum=1.0; maximum=4096.0 | 传感器数量，实际数据另验 |
| `seq_len` | 是 | integer | minimum=2.0; maximum=4096.0 | 窗口长度，不能超过定义max_len |

### `TransformerArchitecturePlanResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `valid` | 是 | boolean | — | 结构、维度和预算通过，不等于当前订单/数据资格 |
| `plan` | 否 | object / null | — | 固定定义、参数量及每样本注意力规模；不是显存保证 |
| `production_training_supported` | 否 | boolean | const=true; default=true | 独立自定义Transformer仅接通CPU整窗异常检测 |
| `persisted` | 否 | boolean | const=false; default=false | 不保存组件、不创建任务 |
| `error_items` | 否 | array<ApiError> | — | 定义、摘要或规模错误 |

### `TransitionDatasetRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `high` | 是 | TransitionSource | — | 过渡前模型，固定成功Run及ONNX摘要。 |
| `low` | 是 | TransitionSource | — | 过渡后模型，变量顺序与单位须与前侧一致。 |
| `artifact` | 是 | ParquetCoverageArtifact | — | 已授权物化的固定摘要本地Parquet，最多8MiB。 |
| `input_columns` | 是 | array<string> | minItems=1; maxItems=32 | 按模型输入顺序选择物理列，不排序、不换算或填补。 |
| `time_column` | 是 | string | minLength=1; maxLength=128 | 独立时间列，以float64读取，所选行须有限且非递减。 |
| `row_start` | 是 | integer | minimum=0.0 | 包含的物理起始行，下标从0开始。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 不包含的结束行；最多选择2048行。 |
| `window` | 是 | TransitionWindow | — | 同时间列单位的平滑窗口，不认证物理稳定。 |

### `TransitionDatasetResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-parquet-transition-v1" | 数据集绑定平滑评估合同。 |
| `evaluation` | 是 | TransitionResponse | — | 保留摘要的双Run推理证据；其内层数据绑定标记仍为false。 |
| `dataset` | 是 | CoverageSourceEvidence | — | 固定文件字节、版本和物理行列选择证据。 |
| `input_columns` | 是 | array<string> | — | 实际模型输入列顺序。 |
| `time_column` | 是 | string | — | 实际时间列。 |
| `selection_dtype` | 是 | string | const="float64" | 文件数值读取精度；模型输入另校验float32范围。 |
| `input_request_sha256` | 是 | string | — | 完整数据集请求规范JSON摘要。 |
| `dataset_binding_verified` | 是 | boolean | — | 成功为true，仅认证取值来自固定文件。 |
| `dataset_contract_verified` | 是 | boolean | — | 固定false，不认证完整训练数据合同。 |
| `physical_semantics_verified` | 是 | boolean | — | 固定false，不认证单位、采样语义或物理稳定。 |
| `training_performed` | 是 | boolean | — | 固定false，不训练模型。 |
| `session_mutated` | 是 | boolean | — | 固定false，不推进在线会话。 |
| `persisted` | 是 | boolean | — | 报告快照为false，保存以独立回执确认。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 新增训练Run数量，固定整数0。 |
| `report_sha256` | 是 | string | — | 除本字段外完整报告规范摘要。 |

### `TransitionDatasetTaskResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `task_id` | 是 | string | — | Transition分析任务标识，不是训练Run。 |
| `status` | 是 | string | enum=["pending", "running", "canceling", "canceled", "succeeded", "failed"] | 任务状态；重开不自动重跑遗留任务。 |
| `report_id` | 否 | string / null | — | 仅成功任务关联的来源报告摘要。 |
| `error_code` | 否 | string / null | — | 失败代码，不暴露本地路径或原始异常。 |
| `idempotent_replay` | 否 | boolean | default=false | 提交是否重放已有任务；查询和取消为false。 |
| `download_url` | 否 | string / null | — | 成功报告下载地址，与同步报告合同相同。 |

### `TransitionDatasetTaskSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `high` | 是 | TransitionSource | — | 过渡前模型，固定成功Run及ONNX摘要。 |
| `low` | 是 | TransitionSource | — | 过渡后模型，变量顺序与单位须与前侧一致。 |
| `artifact` | 是 | ParquetCoverageArtifact | — | 已授权物化的固定摘要本地Parquet，最多8MiB。 |
| `input_columns` | 是 | array<string> | minItems=1; maxItems=32 | 按模型输入顺序选择物理列，不排序、不换算或填补。 |
| `time_column` | 是 | string | minLength=1; maxLength=128 | 独立时间列，以float64读取，所选行须有限且非递减。 |
| `row_start` | 是 | integer | minimum=0.0 | 包含的物理起始行，下标从0开始。 |
| `row_stop` | 是 | integer | exclusiveMinimum=0.0 | 不包含的结束行；最多选择2048行。 |
| `window` | 是 | TransitionWindow | — | 同时间列单位的平滑窗口，不认证物理稳定。 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 同键同请求重放原任务；重做失败任务需换键。 |

### `TransitionModel`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 固定ONNX完整字节SHA256。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=32 | 按输入列顺序声明的唯一变量名，双方须一致。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=32 | 按输入列顺序声明单位；不自动换算。 |
| `output_names` | 是 | array<string> | minItems=1; maxItems=4096 | 按输出列顺序声明唯一变量名；双方须一致。 |
| `output_units` | 是 | array<string> | minItems=1; maxItems=4096 | 对应输出单位；声明一致不代表已认证物理语义。 |
| `model_id` | 是 | string | — | 隔离执行器中的固定模型标识。 |

### `TransitionNumericalReport`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="registered-onnx-transition-v1" | 隔离数值报告合同。 |
| `high` | 是 | TransitionModel | — | 高侧模型摘要与声明语义。 |
| `low` | 是 | TransitionModel | — | 低侧模型摘要与声明语义。 |
| `window` | 是 | TransitionWindow | — | 实际采用的过渡窗口。 |
| `times` | 是 | array<integer / number> | — | 实际评估时间序列。 |
| `high_weights` | 是 | array<integer / number> | — | 各时刻高侧权重；低侧权重为1减此值。 |
| `high_outputs` | 是 | array<array<integer / number>> | — | 高侧实际模型输出。 |
| `low_outputs` | 是 | array<array<integer / number>> | — | 低侧实际模型输出。 |
| `outputs` | 是 | array<array<integer / number>> | — | 父进程已复核的逐元素混合输出。 |
| `input_request_sha256` | 是 | string | — | 数值层完整请求规范JSON摘要。 |
| `model_execution_verified` | 是 | boolean | — | 成功为true，两侧均实际推理。 |
| `physical_semantics_verified` | 是 | boolean | — | 固定false，不认证物理语义。 |
| `session_mutated` | 是 | boolean | — | 固定false，不修改在线会话。 |
| `execution` | 是 | BenchmarkExecutionSettings | — | CPU单行执行与协作期限；外层另有隔离期限。 |
| `report_sha256` | 是 | string | — | 数值子报告规范摘要。 |

### `TransitionRequest`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `high` | 是 | TransitionSource | — | 窗口前权重1的一侧，不凭名称认证高保真。 |
| `low` | 是 | TransitionSource | — | 窗口后权重1的一侧；必须输出相同物理量和布局。 |
| `inputs` | 是 | array<array<integer / number>> | minItems=1; maxItems=2048 | 每行同送两模型的显式输入；float32有限，最多32列。 |
| `times` | 是 | array<integer / number> | minItems=1; maxItems=2048 | 与输入等长的有限非递减时间；不推进在线会话。 |
| `window` | 是 | TransitionWindow | — | 平滑窗口与阶次；最多8192个输出标量。 |

### `TransitionResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | const="service-transition-evaluation-v1" | 双Run平滑评估报告合同。 |
| `sources` | 是 | TransitionSources | — | 权威订单、Run与交付字节证据。 |
| `report` | 是 | TransitionNumericalReport | — | 保留原摘要的数值子报告。 |
| `input_request_sha256` | 是 | string | — | 服务层完整请求规范摘要。 |
| `model_execution_verified` | 是 | boolean | — | 成功为true。 |
| `dataset_binding_verified` | 是 | boolean | — | 固定false，输入为内联声明而非已绑定数据集。 |
| `physical_semantics_verified` | 是 | boolean | — | 固定false。 |
| `training_performed` | 是 | boolean | — | 固定false，不训练。 |
| `session_mutated` | 是 | boolean | — | 固定false，不切换现有会话。 |
| `persisted` | 是 | boolean | — | 原报告false，保存以单独回执确认。 |
| `created_jobs` | 否 | integer | minimum=0.0; maximum=0.0; default=0 | 创建训练Run数量，整数0。 |
| `source_scope` | 是 | string | — | 只认证成功服务Run当前交付字节。 |
| `report_sha256` | 是 | string | — | 除本字段外整个报告的规范摘要。 |

### `TransitionSource`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `model_sha256` | 是 | string | pattern="^[0-9a-f]{64}$" | 固定ONNX完整字节SHA256。 |
| `input_names` | 是 | array<string> | minItems=1; maxItems=32 | 按输入列顺序声明的唯一变量名，双方须一致。 |
| `input_units` | 是 | array<string> | minItems=1; maxItems=32 | 按输入列顺序声明单位；不自动换算。 |
| `output_names` | 是 | array<string> | minItems=1; maxItems=4096 | 按输出列顺序声明唯一变量名；双方须一致。 |
| `output_units` | 是 | array<string> | minItems=1; maxItems=4096 | 对应输出单位；声明一致不代表已认证物理语义。 |
| `job_id` | 是 | string | pattern="^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$" | 本服务成功交付ONNX的来源Run。 |

### `TransitionSources`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `high` | 是 | BenchmarkRunEvidence | — | 高侧计算前后不变的服务来源证据。 |
| `low` | 是 | BenchmarkRunEvidence | — | 低侧计算前后不变的服务来源证据。 |

### `TransitionTaskResponse`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `task_id` | 是 | string | — | Transition分析任务标识，不是训练Run。 |
| `status` | 是 | string | enum=["pending", "running", "canceling", "canceled", "succeeded", "failed"] | 任务状态；重开不自动重跑遗留任务。 |
| `report_id` | 否 | string / null | — | 仅成功任务关联的来源报告摘要。 |
| `error_code` | 否 | string / null | — | 失败代码，不暴露本地路径或原始异常。 |
| `idempotent_replay` | 否 | boolean | default=false | 提交是否重放已有任务；查询和取消为false。 |
| `download_url` | 否 | string / null | — | 成功报告下载地址，与同步报告合同相同。 |

### `TransitionTaskSubmit`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `high` | 是 | TransitionSource | — | 窗口前权重1的一侧，不凭名称认证高保真。 |
| `low` | 是 | TransitionSource | — | 窗口后权重1的一侧；必须输出相同物理量和布局。 |
| `inputs` | 是 | array<array<integer / number>> | minItems=1; maxItems=2048 | 每行同送两模型的显式输入；float32有限，最多32列。 |
| `times` | 是 | array<integer / number> | minItems=1; maxItems=2048 | 与输入等长的有限非递减时间；不推进在线会话。 |
| `window` | 是 | TransitionWindow | — | 平滑窗口与阶次；最多8192个输出标量。 |
| `idempotency_key` | 是 | string | minLength=1; maxLength=128 | 同键同请求重放原任务；重做失败任务需换键。 |

### `TransitionWindow`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `t_start` | 是 | integer / number | — | 过渡起点，须小于终点；单位与times一致。 |
| `t_end` | 是 | integer / number | — | 过渡终点，窗口长度须有限正数。 |
| `smoothness` | 是 | string | enum=["c1", "c2"] | c1端点一阶导为零；c2端点一、二阶导为零。 |

### `WindowCoverageResult`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `contract` | 是 | string | — | 内部窗口行覆盖合同。 |
| `selection` | 是 | WindowRowSelection | — | 实际窗口行选择证据。 |
| `coverage` | 是 | CoverageResponse | — | 进入窗口的不同原始行的覆盖指标。 |
| `run_binding_verified` | 是 | boolean | — | 内部计算层不认证Run，固定false；外层另附权威证据。 |
| `training_performed` | 是 | boolean | — | 分析过程未执行训练，固定false。 |

### `WindowFingerprint`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `kind` | 是 | string | — | 指纹种类lstm-window-tensors-v1。 |
| `sha256` | 是 | string | — | 三段窗口输入和目标的float32张量摘要。 |

### `WindowRowSelection`

| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |
|---|---|---|---|---|
| `source_row_count` | 是 | integer | — | 完整原始轨迹行数。 |
| `split` | 是 | string | — | 所选数据段。 |
| `segment_start` | 是 | integer | — | 所选段起点，包含。 |
| `segment_stop` | 是 | integer | — | 所选段终点，不含。 |
| `seq_len` | 是 | integer | — | 实际训练配置的窗口长度。 |
| `stride` | 是 | integer | — | 实际训练配置的段内窗口步长。 |
| `ratios` | 是 | array<number> | — | 训练、验证、测试比例；前两段向下取整，测试取剩余。 |
| `window_count` | 是 | integer | — | 所选段实际可构造的窗口数。 |
| `window_step_count` | 是 | integer | — | 窗口数乘长度，含重叠重复位置，不是覆盖统计行数。 |
| `selected_row_count` | 是 | integer | — | 至少进入一个窗口的不同原始行数。 |
| `omitted_segment_rows` | 是 | integer | — | 所选段因步长间隙或尾部不足而未进入窗口的行数。 |
| `row_intervals` | 是 | array<array<integer>> | — | 合并后实际选中行区间，左闭右开。 |
| `row_indices` | 是 | array<integer> | — | 不同物理行的原始下标，按顺序，不重复计重叠窗口。 |
| `sample_unit` | 是 | string | — | 统计单位固定为unique_physical_row_in_windows，不是高维窗口特征。 |
