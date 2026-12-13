# dsnnml/service/app.py
"""
create_app()：薄制御面 FastAPI。路由层只做受理与查询，训练交给 JobManager 后台。

SSE（/jobs/{id}/logs）：追尾 events.jsonl，逐行作为 data: 帧推送，任务到终态后收尾。
后端可据此实时展示训练进度，无需轮询。
"""

from __future__ import annotations

import json
import threading
import time
import typing as _typing
import uuid
from contextlib import asynccontextmanager
from datetime import timezone
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from dsnnml import __version__
from dsnnml.service.acceptance import (
    AcceptanceCriteriaError,
    acceptance_metric_catalog,
    normalize_acceptance_criteria,
    supported_acceptance_metrics,
    variable_units_from_bindings,
)
from dsnnml.service.compute_device import (
    ComputeDeviceError,
    ComputeDeviceRuntime,
)
from dsnnml.service.coupling_api import router as coupling_router
from dsnnml.service.errors import ApiHTTPException, error_payload
from dsnnml.service.job_manager import (
    _TPE_CONTRACTS,
    JobManager,
    JobNotCancelableError,
    JobNotRetryableError,
    JobStatus,
)
from dsnnml.service.online_observation_api import OnlineCandidateAdmissionRequest
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.runner import JobRunner
from dsnnml.service.schemas import (
    AcceptanceMetricCatalog,
    AlgorithmDefinitionPlanRequest,
    AlgorithmDefinitionPlanResult,
    ApiErrorResponse,
    CandidateParentValidation,
    CandidateValidation,
    CheckpointValidation,
    CleanupPreviewResult,
    CnnFeatureValidationRequest,
    CnnFeatureValidationResult,
    CnnTemporalArtifactValidationResult,
    CnnTemporalDataValidationRequest,
    CnnTemporalDataValidationResult,
    CnnTemporalGraphValidationRequest,
    CnnTemporalGraphValidationResult,
    CnnTemporalSemanticsValidationResult,
    CnnTemporalSourceValidationRequest,
    CnnTemporalSourceValidationResult,
    ComponentCatalog,
    ComponentDefinitionValidationRequest,
    ComponentDefinitionValidationResult,
    ComponentDesignCatalog,
    ComputeDeviceCatalog,
    DatasetContractCatalog,
    DatasetValidationRequest,
    DatasetValidationResult,
    FieldDesignPlanRequest,
    FieldDesignPlanResult,
    GnnArchitecturePlanRequest,
    GnnArchitecturePlanResult,
    Health,
    IncrementalCandidateSubmit,
    JobCancelRef,
    JobCancelRequest,
    JobInfo,
    JobList,
    JobRestartRef,
    JobRestartRequest,
    JobRetryRef,
    JobRetryRequest,
    LstmArchitecturePlanRequest,
    LstmArchitecturePlanResult,
    ModelGraphValidationRequest,
    ModelGraphValidationResult,
    ProductionOrderList,
    ProductionOrderPreflightResult,
    ProductionOrderRef,
    ProductionOrderSubmit,
    RestartValidation,
    RetrainRequest,
    RetryValidation,
    RunReferenceReport,
    SacArchitecturePlanRequest,
    SacArchitecturePlanResult,
    SACCandidateSubmit,
    SACCandidateValidationRequest,
    TemporalDesignPlanRequest,
    TemporalDesignPlanResult,
    TrainingCapabilities,
    TrainingParameterCatalog,
    TransformerArchitecturePlanRequest,
    TransformerArchitecturePlanResult,
)
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from dsnnml.training.onnx_import import OnnxImportError


class _VerifiedModelResponse(StreamingResponse):
    """Own the private verified stream even if headers/send/disconnect fail."""

    def __init__(self, stream, filename):
        self._verified_stream = stream

        def chunks():
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                yield block

        super().__init__(chunks(), media_type="application/octet-stream",
                         headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._verified_stream.close()


_TERMINAL = {
    JobStatus.SUCCEEDED,
    JobStatus.FAILED,
    JobStatus.CANCELED,
}


def _error_responses(*status_codes: int) -> Dict[int, Dict[str, Any]]:
    descriptions = {
        405: "请求方法不支持",
        400: "请求参数或数据制品不可用",
        404: "资源不存在或产物尚未生成",
        409: "资源状态、幂等键或标识冲突",
        422: "请求字段、模型图或生产形状校验失败",
        503: "受控预检槽忙，请稍后重试",
    }
    return {
        status_code: {
            "model": ApiErrorResponse,
            "description": descriptions[status_code],
        }
        for status_code in status_codes
    }


def create_app(
    jobs_dir: _typing.Union[_typing.Union[str, Path], None] = None,
    runner: _typing.Union[JobRunner, None] = None,
    max_workers: int = 1,
    execution_mode: str = "thread",
    cancel_grace_seconds: float = 30.0,
    run_timeout_seconds: _typing.Union[float, None] = None,
    compute_devices: _typing.Union[ComputeDeviceRuntime, None] = None,
    checkpoint_retention_days: _typing.Union[int, None] = None,
    checkpoint_retention_per_identity: int = 3,
    cnn_control_config=None,
    tpe_data_roots=None,
    tpe_submission_enabled=False,
    tpe_seeded_submission_enabled=False,
    tpe_seeded_retry_enabled=False,
    tpe_multi_submission_enabled=False,
    tpe_multi_retry_enabled=False,
    maintainer_session=None,
    s3_inputs=None,
    s3_outputs=None,
) -> FastAPI:
    """构造服务实例。runner 可注入（测试用快速 fake），jobs_dir 缺省用临时目录。"""
    import tempfile

    from dsnnml.service.tpe_data_access import normalize_data_roots

    tpe_data_roots = normalize_data_roots([] if tpe_data_roots is None else tpe_data_roots)
    for enabled in (tpe_multi_submission_enabled, tpe_multi_retry_enabled):
        if type(enabled) is not bool or (enabled and not tpe_data_roots):
            raise ValueError("multi-objective TPE enablement requires a boolean and nonempty operator data directories")
    if type(tpe_seeded_retry_enabled) is not bool or (tpe_seeded_retry_enabled and not tpe_data_roots):
        raise ValueError("seeded TPE recovery requires a boolean and nonempty operator data directories")
    if type(tpe_seeded_submission_enabled) is not bool or (tpe_seeded_submission_enabled and not tpe_data_roots):
        raise ValueError("seeded TPE submission requires a boolean and nonempty operator data directories")
    if type(tpe_submission_enabled) is not bool or (tpe_submission_enabled and not tpe_data_roots):
        raise ValueError("TPE submission enablement requires a boolean and nonempty operator data directories")

    jobs_dir = jobs_dir or (Path(tempfile.gettempdir()) / "dsnnml_jobs")
    compute_devices = compute_devices or ComputeDeviceRuntime()
    manager = JobManager(
        jobs_dir=jobs_dir,
        runner=runner,
        max_workers=max_workers,
        execution_mode=execution_mode,
        cancel_grace_seconds=cancel_grace_seconds,
        run_timeout_seconds=run_timeout_seconds,
        compute_devices=compute_devices,
        checkpoint_retention_days=checkpoint_retention_days,
        checkpoint_retention_per_identity=checkpoint_retention_per_identity,
        cnn_control_config=cnn_control_config,
        maintainer_session=maintainer_session,
        s3_inputs=s3_inputs,
        s3_outputs=s3_outputs,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            try:
                with _app.state.sensitivity_lock:
                    _app.state.sensitivity_closed = True
                    analysis = _app.state.sensitivity_tasks
                if analysis is not None:
                    analysis.shutdown()
            finally:
                try:
                    with _app.state.coverage_lstm_lock:
                        _app.state.coverage_lstm_closed = True
                        coverage = _app.state.coverage_lstm_tasks
                    if coverage is not None:
                        coverage.shutdown()
                finally:
                    try:
                        with _app.state.benchmark_lock:
                            _app.state.benchmark_closed = True
                            benchmark = _app.state.benchmark_tasks
                        if benchmark is not None:
                            benchmark.shutdown()
                    finally:
                        try:
                            with _app.state.transition_lock:
                                _app.state.transition_closed = True
                                transition = _app.state.transition_tasks
                            if transition is not None:
                                transition.shutdown()
                        finally:
                            try:
                                with _app.state.transition_dataset_lock:
                                    _app.state.transition_dataset_closed = True
                                    dataset_transition = _app.state.transition_dataset_tasks
                                if dataset_transition is not None:
                                    dataset_transition.shutdown()
                            finally:
                                manager.shutdown(wait=True)

    app = FastAPI(
        title="DSNNML 训练控制面",
        version=__version__,
        lifespan=lifespan,
        responses=_error_responses(404, 405, 422),
    )
    app.state.manager = manager
    app.state.tpe_data_roots = tpe_data_roots
    app.state.tpe_submission_enabled = tpe_submission_enabled
    app.state.tpe_seeded_submission_enabled = tpe_seeded_submission_enabled
    app.state.tpe_seeded_retry_enabled = tpe_seeded_retry_enabled
    app.state.tpe_multi_submission_enabled = tpe_multi_submission_enabled
    app.state.tpe_multi_retry_enabled = tpe_multi_retry_enabled
    app.state.sensitivity_lock = threading.Lock()
    app.state.sensitivity_tasks = None
    app.state.sensitivity_closed = False
    app.state.coverage_lstm_lock = threading.Lock()
    app.state.coverage_lstm_tasks = None
    app.state.coverage_lstm_closed = False
    app.state.benchmark_lock = threading.Lock()
    app.state.benchmark_tasks = None
    app.state.benchmark_closed = False
    app.state.transition_lock = threading.Lock()
    app.state.transition_tasks = None
    app.state.transition_closed = False
    from dsnnml.service.transition_task_api import router as transition_task_router

    app.include_router(transition_task_router)
    from dsnnml.service.benchmark_task_api import router as benchmark_task_router

    app.include_router(benchmark_task_router)
    from dsnnml.service.lstm_coverage_task_api import router as lstm_coverage_task_router

    app.include_router(lstm_coverage_task_router)
    app.include_router(coupling_router)
    from dsnnml.service.benchmark_api import router as benchmark_router

    app.include_router(benchmark_router)
    from dsnnml.service.benchmark_source_api import router as benchmark_source_router

    app.include_router(benchmark_source_router)
    from dsnnml.service.transition_api import router as transition_router

    app.include_router(transition_router)
    from dsnnml.service.transition_dataset_api import router as transition_dataset_router

    app.include_router(transition_dataset_router)
    app.state.transition_dataset_lock = threading.Lock()
    app.state.transition_dataset_tasks = None
    app.state.transition_dataset_closed = False
    from dsnnml.service.transition_dataset_task_api import router as transition_dataset_task_router

    app.include_router(transition_dataset_task_router)
    from dsnnml.service.onnx_import_api import router as onnx_import_router

    app.include_router(onnx_import_router)
    from dsnnml.service.pod_projection_api import router as pod_projection_router

    app.include_router(pod_projection_router)
    from dsnnml.service.pod_identification_api import router as pod_identification_router

    app.include_router(pod_identification_router)
    from dsnnml.service.online_observation_api import router as online_observation_router

    app.include_router(online_observation_router)
    from dsnnml.service.online_drift_api import router as online_drift_router

    app.include_router(online_drift_router)
    from dsnnml.service.sensitivity_api import router as sensitivity_router

    app.include_router(sensitivity_router)
    from dsnnml.service.coverage_api import router as coverage_router

    app.include_router(coverage_router)
    from dsnnml.service.coverage_run_api import router as coverage_run_router

    app.include_router(coverage_run_router)
    from dsnnml.service.coverage_parquet_api import router as coverage_parquet_router

    app.include_router(coverage_parquet_router)
    from dsnnml.service.lstm_coverage_api import router as lstm_coverage_router

    app.include_router(lstm_coverage_router)
    from dsnnml.service.tpe_preflight_api import capabilities_router as tpe_capabilities_router
    from dsnnml.service.tpe_preflight_api import router as tpe_preflight_router

    app.include_router(tpe_preflight_router)
    app.include_router(tpe_capabilities_router)
    from dsnnml.service.tpe_submission_api import router as tpe_submission_router

    app.include_router(tpe_submission_router)
    from dsnnml.service.model_shapes_api import router as model_shapes_router

    app.include_router(model_shapes_router)
    from dsnnml.service.graph_shapes_api import router as graph_shapes_router

    app.include_router(graph_shapes_router)

    from dsnnml.service.sensitivity_owner_lock import AnalysisStateUnavailable

    @app.exception_handler(AnalysisStateUnavailable)
    async def analysis_state_error_handler(_request: Request, _exc: AnalysisStateUnavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": error_payload(
            "ANALYSIS_DISPATCHER_UNAVAILABLE", "分析状态目录无法安全访问；请由维护者核验后重试。")})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        error = getattr(exc, "error", None)
        if error is None:
            error = error_payload(
                f"HTTP_{exc.status_code}",
                str(exc.detail),
            )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": error},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        validation_errors = []
        for item in exc.errors():
            location = [
                str(part)
                for part in item.get("loc", ())
                if str(part) not in {"body", "query", "path", "header"}
            ]
            validation_errors.append(
                {
                    "field": ".".join(location),
                    "message": str(item.get("msg", "")),
                    "type": str(item.get("type", "")),
                }
            )
        first_field = validation_errors[0]["field"] if validation_errors else None
        return JSONResponse(
            status_code=422,
            content={
                # Do not echo arbitrary request data (NaN, huge arrays, secrets) or
                # non-JSON exception objects from Pydantic's input/ctx fields.
                "error": error_payload(
                    "REQUEST_VALIDATION_FAILED",
                    "请求参数校验失败",
                    field=first_field,
                    suggestion="请按字段位置修正请求后重新提交。",
                    details={"errors": validation_errors},
                ),
            },
        )

    def _info(job_id: str) -> Dict[str, Any]:
        info = manager.get(job_id)
        if info is None:
            raise ApiHTTPException(
                404,
                "JOB_NOT_FOUND",
                f"任务不存在: {job_id}",
                field="job_id",
                suggestion="请刷新任务列表并确认任务标识。",
                details={"job_id": job_id},
            )
        return info

    def _resolve_device(requested: str) -> str:
        try:
            return compute_devices.resolve(requested)
        except ComputeDeviceError as exc:
            raise ApiHTTPException(
                422,
                exc.code,
                str(exc),
                field="device",
                suggestion=(
                    "请先读取 /capabilities/devices；CUDA 不可用时使用 cpu，"
                    "或部署带 CUDA PyTorch 的 GPU Worker。"
                ),
                details={"requested": exc.requested, **exc.details},
            ) from exc

    @app.get("/health", response_model=Health)
    def health() -> Health:
        active = sum(
            1
            for j in manager.list()
            if j["status"]
            in (
                JobStatus.PENDING,
                JobStatus.RUNNING,
                JobStatus.CANCELING,
            )
        )
        return Health(active_jobs=active)

    @app.get("/capabilities/components", response_model=ComponentCatalog)
    def list_components() -> ComponentCatalog:
        from dsnnml.domain.component_registry import (
            COMPONENT_CATALOG_SCHEMA_VERSION,
            component_catalog,
        )

        return ComponentCatalog(
            schema_version=COMPONENT_CATALOG_SCHEMA_VERSION,
            components=[item.to_dict() for item in component_catalog()],
        )

    @app.get("/capabilities/cnn-training-control")
    def cnn_training_control_capability() -> Dict[str, Any]:
        """服务配置可用性，不代表具体策略合格或订单获准执行。"""
        return manager.cnn_control_capability()

    @app.get("/capabilities/devices", response_model=ComputeDeviceCatalog)
    def list_compute_devices() -> ComputeDeviceCatalog:
        from dsnnml.service.s3_production_inputs import DYNAMIC_CONTRACTS

        devices = compute_devices.catalog()
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
        except (ImportError, OSError, RuntimeError):
            providers = []  # Keep training discovery available even if native ORT loading fails.
        dynamic = bool(s3_inputs and s3_inputs.max_cache_bytes)
        scopes = s3_outputs.config.components if s3_outputs else ()
        return ComputeDeviceCatalog(**devices, onnxruntime_providers=providers, s3_routes=dict(
            input_mode="dynamic_versioned" if dynamic else "prepared" if s3_inputs else "disabled",
            dynamic_contracts=DYNAMIC_CONTRACTS if dynamic else {}, preset_publication=list(scopes),
            cuda_s3=bool(dynamic and scopes and devices["cuda_available"]),
            max_cache_bytes=s3_inputs.max_cache_bytes if s3_inputs else 0,
            max_input_bytes=s3_inputs.materializer.store.profile.max_object_bytes if s3_inputs else 0,
            max_publication_bytes=s3_outputs.config.profile.max_publication_bytes if s3_outputs else 0))

    @app.get(
        "/capabilities/dataset-contracts",
        response_model=DatasetContractCatalog,
        summary="获取算法服务支持的数据集文件契约",
    )
    def list_dataset_contracts() -> DatasetContractCatalog:
        # Runtime data ships in the wheel; the repository root is not an
        # installation contract. File-contract tests guard the public copy.
        catalog = resources.read_text("dsnnml.domain", "dataset-contracts.json", encoding="utf-8")
        return DatasetContractCatalog(**json.loads(catalog))

    @app.post(
        "/datasets/validate",
        response_model=DatasetValidationResult,
        responses=_error_responses(422),
        summary="预检一个已由外部后端物化到本地的数据集文件",
    )
    def validate_dataset(body: DatasetValidationRequest) -> DatasetValidationResult:
        from dsnnml.service.dataset_validation import validate_dataset_artifact

        report = validate_dataset_artifact(
            body.contract_id,
            body.artifact,
            body.parameters,
            read_guard=manager.validate_storage_read,
        )
        return DatasetValidationResult(**report.to_dict())

    @app.get(
        "/capabilities/acceptance-metrics",
        response_model=AcceptanceMetricCatalog,
    )
    def list_acceptance_metrics() -> AcceptanceMetricCatalog:
        return AcceptanceMetricCatalog(**acceptance_metric_catalog())

    @app.get("/capabilities/training-modes", response_model=TrainingCapabilities)
    def list_training_modes() -> TrainingCapabilities:
        from dsnnml.domain.training_capabilities import training_capabilities

        return TrainingCapabilities(**training_capabilities())

    @app.get("/capabilities/training-parameters", response_model=TrainingParameterCatalog)
    def list_training_parameters() -> TrainingParameterCatalog:
        """聚合训练入口、同源请求 Schema 和组件参数目录；只读，不授予运行资格。"""
        from dsnnml.service.training_parameters import training_parameter_catalog

        return training_parameter_catalog()

    @app.get("/capabilities/component-designs", response_model=ComponentDesignCatalog)
    def component_designs():
        from dsnnml.domain.algorithm_definition import algorithm_design_capabilities
        from dsnnml.domain.cnn_architecture import MAX_PARAMETERS, cnn_definition_schema
        from dsnnml.domain.gnn_architecture import gnn_definition_schema
        from dsnnml.domain.lstm_architecture import MAX_PARAMETERS as LSTM_MAX_PARAMETERS
        from dsnnml.domain.lstm_architecture import lstm_definition_schema
        from dsnnml.domain.sac_architecture import MAX_PARAMETERS as SAC_MAX_PARAMETERS
        from dsnnml.domain.sac_architecture import sac_definition_schema
        from dsnnml.domain.transformer_architecture import (
            MAX_PARAMETERS as TRANSFORMER_MAX_PARAMETERS,
        )
        from dsnnml.domain.transformer_architecture import transformer_definition_schema

        return {"schema_version": "1.0", "definitions": [{
            "base_component": "CNNFieldEncoder", "contract": "cnn-sequential-v1",
            "definition_schema": cnn_definition_schema(), "max_trainable_parameters": MAX_PARAMETERS,
            "validation_endpoint": "POST /component-definitions/validate",
            "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
            "execution_shapes": ["grid_regression"], "hpo_supported": True,
            "production_training_supported": True,
            "feature_validation_endpoint": "POST /component-features/cnn/validate",
            "description_zh": "受控CNN内部架构：统一Conv1d/Conv2d/Conv3d，spatial_dimension省略为2，预置CNN不变；数据轴须匹配。支持固定定义调参或同空间维度完整定义列表HPO。生产单携带定义，业务组件库由外部维护；不是任意DAG、跨维度继承或继承权重搜索。",
        }, {
            "base_component": "LSTMBlackbox", "contract": "lstm-stacked-v1",
            "definition_schema": lstm_definition_schema(), "max_trainable_parameters": LSTM_MAX_PARAMETERS,
            "validation_endpoint": "POST /component-definitions/validate",
            "planning_endpoint": "POST /component-definitions/lstm/plan",
            "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
            "execution_shapes": ["blackbox", "same_grid_temporal_v1", "cnn_temporal_v1"], "hpo_supported": False,
            "production_training_supported": True,
            "description_zh": "受控单向逐层LSTM。自定义独立黑匣（可附单个固定PINNConstraint）和派生POD/LSTM/Decoder同网格固定组合仅CPU；冻结CNN→LSTM支持CPU或单卡CUDA训练LSTM，完整批次恢复仅CPU。定义与hidden_dims/dropout/attention_heads/hpo互斥。黑匣固定物理路径要求有效输出相关规则、固定正权重、明确目标和匹配变量/单位；候选冻结父定义、物理配置及归一化。同网格不支持物理节点，普通CPU在256轮、batch_size不超过1024时支持epoch恢复；候选冻结父基底和归一化并支持epoch恢复。不支持任意PDE、动态物理权重或任意组合。设计只读，valid不是订单或父模型资格，不自动发布。",
        }, {
            "base_component": "TransformerAnomalyDetector", "contract": "transformer-reconstruction-v1",
            "definition_schema": transformer_definition_schema(), "max_trainable_parameters": TRANSFORMER_MAX_PARAMETERS,
            "validation_endpoint": "POST /component-definitions/validate",
            "planning_endpoint": "POST /component-definitions/transformer/plan",
            "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
            "execution_shapes": ["anomaly_detection"], "hpo_supported": True,
            "production_training_supported": True,
            "description_zh": "受控双向整窗重构Transformer，GELU/Pre-LN/双通道位置编码固定；仅独立CPU。有限HPO仅Windows受控节点进程/ONNX，须五数组合同与幂等键，失败重试须隔离数值/来源证据校验及根预算。结构字段由定义提供，窗口不得超过max_len；不支持GPU/因果预测/任意组合/跨结构迁移。候选冻结父归一化，不自动发布。",
        }, {
            "base_component": "GNNTopologyModel", "contract": "gnn-annulus-v1",
            "definition_schema": gnn_definition_schema(), "max_trainable_parameters": 5_000_000,
            "validation_endpoint": "POST /component-definitions/validate",
            "planning_endpoint": "POST /component-definitions/gnn/plan",
            "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
            "execution_shapes": ["field_surrogate"], "hpo_supported": False,
            "production_training_supported": True,
            "description_zh": "受控GraphSAGE/GAT内部结构，仅CPU固定POD/GNN/Decoder，可附单固定单变量场PINNConstraint，POD可为预置或受支持派生定义；固定环面拓扑、POD与物理规则合同，不支持任意PDE/动态权重/任意图/HPO/GPU/跨结构迁移。外部保存组件库，候选冻结父POD及物理规则；目录说明不是订单或父模型准入许可，不自动发布。",
        }, {
            "base_component": "SACAgent", "contract": "sac-mlp-v1",
            "definition_schema": sac_definition_schema(), "max_trainable_parameters": SAC_MAX_PARAMETERS,
            "validation_endpoint": "POST /component-definitions/validate",
            "planning_endpoint": "POST /component-definitions/sac/plan",
            "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
            "execution_shapes": ["sac_simulation_v1"], "hpo_supported": False,
            "production_training_supported": True,
            "description_zh": "SAC受控独立CPU/ONNX模拟环境训练：Actor和Critic分别配置1至4层、每层1至256宽，固定ReLU、双Critic/目标和高斯双头。完整定义与显式hidden互斥；支持fresh配置重训、同单直接失败Run完整回合或显式完整交互步续训及受控候选，仍须具体订单/父模型预检，缺失或损坏恢复点拒绝。checkpoint_interval_steps=0按完整回合，正值按完整交互步保存；完整步包含模拟转移、回放写入及本步所需优化完成，不是任意算子中断点。仅显式CPU，仍须完整来源与数值资格；HPO、GPU及自定义FMU未开放。设计接口只读，valid不是订单资格或安全批准；外部保存业务组件。预置hidden路径支持CPU fresh/恢复及同结构CPU/ONNX候选，不允许与自定义架构相互转换。",
        }] + algorithm_design_capabilities()}

    @app.post("/component-definitions/validate", response_model=ComponentDefinitionValidationResult)
    def validate_component_definition(body: ComponentDefinitionValidationRequest):
        from dsnnml.domain.algorithm_definition import CONTRACTS, validate_algorithm_definition
        from dsnnml.domain.cnn_architecture import validate_cnn_definition
        from dsnnml.domain.gnn_architecture import validate_gnn_definition
        from dsnnml.domain.lstm_architecture import validate_lstm_definition
        from dsnnml.domain.sac_architecture import validate_sac_definition
        from dsnnml.domain.transformer_architecture import validate_transformer_definition

        component = body.definition.get("base_component")
        try:
            if component == "CNNFieldEncoder":
                definition = validate_cnn_definition(body.definition, require_digest=False)
            elif component == "LSTMBlackbox":
                definition = validate_lstm_definition(body.definition, require_digest=False)
            elif component == "TransformerAnomalyDetector":
                definition = validate_transformer_definition(body.definition, require_digest=False)
            elif component == "GNNTopologyModel":
                definition = validate_gnn_definition(body.definition, require_digest=False)
            elif component == "SACAgent":
                definition = validate_sac_definition(body.definition, require_digest=False)
            elif isinstance(component, str) and component in CONTRACTS:
                definition = validate_algorithm_definition(body.definition, require_digest=False)
            else:
                raise ValueError("base_component must be a supported component-designs entry")
        except ValueError as exc:
            return ComponentDefinitionValidationResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition", component=component if isinstance(component, str) else None,
                suggestion="请按对应受控组件 Schema 修正定义；修改已有内容时创建新版本并重新校验摘要；校验不授予训练资格。",
            )])
        return ComponentDefinitionValidationResult(valid=True, definition=definition)

    @app.post("/component-definitions/lstm/plan", response_model=LstmArchitecturePlanResult)
    def plan_lstm_architecture(body: LstmArchitecturePlanRequest):
        from dsnnml.domain.lstm_architecture import lstm_architecture_plan

        try:
            plan = lstm_architecture_plan(body.definition, body.input_dim, body.output_dim)
        except ValueError as exc:
            return LstmArchitecturePlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition", component="LSTMBlackbox",
                suggestion="请先校验并固定定义摘要，再检查维度和总参数预算；本接口不训练。",
            )])
        return LstmArchitecturePlanResult(valid=True, plan=plan)

    @app.post("/composition-designs/pod-lstm/plan", response_model=TemporalDesignPlanResult)
    def plan_pod_lstm_composition(body: TemporalDesignPlanRequest):
        from dsnnml.domain.temporal_design import plan_temporal_design

        try:
            plan = plan_temporal_design(body.recipe_snapshot, body.total_rows)
        except (ValueError, KeyError, TypeError) as exc:
            return TemporalDesignPlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="recipe_snapshot",
                suggestion="请检查固定定义、同网格轴、时间切分和窗口长度；预检不授予生产资格。",
            )])
        return TemporalDesignPlanResult(valid=True, plan=plan)

    @app.post("/composition-designs/pod-gnn/plan", response_model=FieldDesignPlanResult)
    def plan_pod_gnn_composition(body: FieldDesignPlanRequest):
        from dsnnml.domain.field_design import plan_field_design

        try:
            plan = plan_field_design(body.recipe_snapshot, body.train_samples)
        except (ValueError, KeyError, TypeError) as exc:
            return FieldDesignPlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="recipe_snapshot",
                suggestion="请检查固定三节点连线、定义摘要、变量及训练切分尺寸；规划不授予生产资格。",
            )])
        return FieldDesignPlanResult(valid=True, plan=plan)

    @app.post("/component-definitions/algorithm/plan", response_model=AlgorithmDefinitionPlanResult)
    def plan_algorithm_definition(body: AlgorithmDefinitionPlanRequest):
        from dsnnml.domain.algorithm_definition import algorithm_definition_plan

        try:
            plan = algorithm_definition_plan(body.definition, body.dimensions)
        except ValueError as exc:
            return AlgorithmDefinitionPlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition",
                suggestion="请按算法专属配置和尺寸合同修正；本接口不拟合、不授予生产资格。",
            )])
        return AlgorithmDefinitionPlanResult(valid=True, plan=plan)

    @app.post("/component-definitions/sac/plan", response_model=SacArchitecturePlanResult)
    def plan_sac_architecture(body: SacArchitecturePlanRequest):
        from dsnnml.domain.sac_architecture import sac_architecture_plan

        try:
            plan = sac_architecture_plan(**body.model_dump())
        except ValueError as exc:
            return SacArchitecturePlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition", component="SACAgent",
                suggestion="请先校验并固定定义摘要，再检查状态/动作维度；本接口只规划，尚不可提交自定义SAC训练。",
            )])
        return SacArchitecturePlanResult(valid=True, plan=plan)

    @app.post("/component-definitions/gnn/plan", response_model=GnnArchitecturePlanResult)
    def plan_gnn_architecture(body: GnnArchitecturePlanRequest):
        from dsnnml.domain.gnn_architecture import gnn_architecture_plan

        try:
            plan = gnn_architecture_plan(**body.model_dump())
        except ValueError as exc:
            return GnnArchitecturePlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition", component="GNNTopologyModel",
                suggestion="请检查固定定义、拓扑/POD维度及预算；本接口不训练。",
            )])
        return GnnArchitecturePlanResult(valid=True, plan=plan)

    @app.post("/component-definitions/transformer/plan", response_model=TransformerArchitecturePlanResult)
    def plan_transformer_architecture(body: TransformerArchitecturePlanRequest):
        from dsnnml.domain.transformer_architecture import transformer_architecture_plan

        try:
            plan = transformer_architecture_plan(body.definition, body.n_sensors, body.seq_len)
        except ValueError as exc:
            return TransformerArchitecturePlanResult(valid=False, error_items=[error_payload(
                "COMPONENT_DEFINITION_INVALID", str(exc), field="definition", component="TransformerAnomalyDetector",
                suggestion="请检查固定定义、头数整除、seq_len<=max_len及预算；本接口不训练。",
            )])
        return TransformerArchitecturePlanResult(valid=True, plan=plan)

    @app.post("/component-features/cnn/validate", response_model=CnnFeatureValidationResult)
    def validate_cnn_features(body: CnnFeatureValidationRequest):
        from dsnnml.domain.cnn_features import cnn_feature_contract

        try:
            contract = cnn_feature_contract(body.parameters)
        except ValueError as exc:
            return CnnFeatureValidationResult(valid=False, error_items=[error_payload(
                "CNN_FEATURE_CONTRACT_INVALID", str(exc), field="parameters", component="CNNFieldEncoder",
                suggestion="仅提交CNN结构和物理轴字段；自定义定义须先校验摘要。特征不等于回归预测值或组合生产资格。",
            )])
        return CnnFeatureValidationResult(valid=True, feature_contract=contract)

    @app.get("/capabilities/cnn-temporal")
    def cnn_temporal_capabilities():
        from dsnnml.domain.cnn_temporal import cnn_temporal_capability

        return cnn_temporal_capability()

    @app.post("/component-features/cnn/temporal-data/validate", response_model=CnnTemporalDataValidationResult)
    def validate_cnn_temporal_dataset(body: CnnTemporalDataValidationRequest):
        import zipfile
        import zlib

        from dsnnml.service.cnn_temporal_validation import validate_cnn_temporal_data

        try:
            from dsnnml.domain.artifacts import ArtifactRef

            path = ArtifactRef.from_value(body.artifact).local_uri_path()
            if path is not None:
                manager.validate_storage_read(path)
            report = validate_cnn_temporal_data(body.artifact, body.parameters)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            return CnnTemporalDataValidationResult(valid=False, error_items=[error_payload(
                "CNN_TEMPORAL_DATA_INVALID", str(exc), field="artifact_or_parameters", component="CNNFieldEncoder",
                suggestion="按cnn-grid-sequence-v1提供本地固定摘要数据、等间隔轨迹和显式切分；窗口不可跨轨迹/切分。",
            )])
        return CnnTemporalDataValidationResult(valid=True, report=report)

    @app.post("/jobs/{job_id}/cnn-temporal-source/validate", response_model=CnnTemporalSourceValidationResult,
              responses=_error_responses(404, 422))
    def validate_cnn_temporal_source(job_id: str, body: CnnTemporalSourceValidationRequest):
        from dsnnml.service.cnn_temporal_source_validation import cnn_temporal_source_report

        _info(job_id)
        return CnnTemporalSourceValidationResult(**cnn_temporal_source_report(
            manager.order_path(job_id).parent, body.model_dump(), read_guard=manager.validate_storage_read))

    @app.post("/jobs/{job_id}/cnn-temporal-graph/validate", response_model=CnnTemporalGraphValidationResult,
              responses=_error_responses(404, 422))
    def validate_cnn_temporal_graph(job_id: str, body: CnnTemporalGraphValidationRequest):
        from dsnnml.service.cnn_temporal_source_validation import cnn_temporal_source_report

        _info(job_id)
        return CnnTemporalGraphValidationResult(**cnn_temporal_source_report(
            manager.order_path(job_id).parent, body.model_dump(), read_guard=manager.validate_storage_read))

    @app.post("/model-graphs/validate", response_model=ModelGraphValidationResult)
    def validate_model_graph(
        body: ModelGraphValidationRequest,
    ) -> ModelGraphValidationResult:
        from dsnnml.domain.delivery import delivery_capability_for_profile
        from dsnnml.domain.execution import (
            GraphExecutionProfile,
            ProductionReadinessError,
        )
        from dsnnml.domain.model_graph import (
            ExecutionPlanner,
            GraphValidationError,
            ModelGraph,
        )
        from dsnnml.domain.training_capabilities import training_capabilities

        try:
            from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

            graph = ModelGraph.from_dict(normalize_cnn_temporal_recipe(body.graph))
            plan = ExecutionPlanner.build(graph)
        except (GraphValidationError, KeyError, TypeError, ValueError) as exc:
            errors = getattr(exc, "issues", None) or [str(exc)]
            return ModelGraphValidationResult(
                valid=False,
                error_items=[
                    error_payload(
                        "GRAPH_INVALID",
                        str(issue),
                        field="graph",
                        suggestion="请修正模型图中标记的节点、端口或连接。",
                    )
                    for issue in errors
                ],
            )
        try:
            profile = GraphExecutionProfile.compile(graph, plan)
            from dsnnml.domain.anomaly_search import require_public_search_ready

            require_public_search_ready(graph, new_training=True)
            if any(node.component == "TransformerAnomalyDetector" and "hpo" in node.parameters for node in graph.nodes):
                from dsnnml.service.anomaly_search_lifecycle import require_runtime
                try:
                    require_runtime(manager, graph.nodes[0].node_id)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
        except ProductionReadinessError as exc:
            return ModelGraphValidationResult(
                valid=True,
                execution_plan=plan.to_dict(),
                production_ready=False,
                readiness_error_items=[
                    error_payload(
                        "GRAPH_NOT_PRODUCTION_READY",
                        str(exc),
                        field="graph",
                        suggestion="请改用可生产组件或平台支持的执行形状。",
                    )
                ],
            )
        return ModelGraphValidationResult(
            valid=True,
            execution_plan=plan.to_dict(),
            production_ready=True,
            execution_shape=profile.shape.value,
            training_capabilities=training_capabilities(profile),
            delivery_capability=delivery_capability_for_profile(profile).to_dict(),
        )

    def _prepare_production_order_snapshot(body: ProductionOrderSubmit, configuration_source=None):
        """Normalize and validate the immutable order without persisting it."""
        from dsnnml.domain.delivery import (
            delivery_capability_for_profile,
            validate_delivery_request,
        )
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph, ProductionOrder

        order_id = body.order_id or f"po-{uuid.uuid4().hex[:12]}"
        raw_acceptance = [item.model_dump(mode="json") for item in body.acceptance_criteria]
        from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

        graph = ModelGraph.from_dict(normalize_cnn_temporal_recipe(body.recipe_snapshot))
        plan = ExecutionPlanner.build(graph)
        profile = GraphExecutionProfile.compile(graph, plan)
        from dsnnml.service.compute_device import ensure_candidate_device

        ensure_candidate_device(body.recipe_snapshot, body.device)
        device = _resolve_device(body.device)
        compute_devices.ensure_execution_shape(device, profile.shape.value)
        delivery_capability = delivery_capability_for_profile(profile)
        requested_delivery_format = validate_delivery_request(
            delivery_capability,
            body.requested_delivery_format,
        )
        variable_units = variable_units_from_bindings(body.data_bindings)
        normalize_acceptance_criteria(raw_acceptance, variable_units=variable_units)
        order = ProductionOrder(
            order_id=order_id,
            name=body.name,
            recipe_snapshot=graph,
            data_bindings=body.data_bindings,
            acceptance_criteria=raw_acceptance,
            created_by=body.created_by,
        )
        order_snapshot = order.to_dict()
        order_snapshot["requested_delivery_format"] = requested_delivery_format
        order_snapshot["delivery_options"] = body.delivery_options.model_dump()
        order_snapshot["initialization_policy"] = body.initialization_policy
        if body.publication_required:
            if not manager.publication_available(order_snapshot, device):
                raise ApiHTTPException(422, "S3_PUBLICATION_NOT_AVAILABLE",
                    "该订单没有匹配的 S3 发布配置，不能保证交付。", field="publication_required",
                    suggestion="请核对服务发布范围、模型、设备及 fresh/ONNX 选项。")
            order_snapshot["publication_required"] = True
            order_snapshot["publication_config_sha256"] = s3_outputs.config.sha256
        if body.training_control is not None:
            order_snapshot["training_control"] = body.training_control.model_dump(mode="json")
        if body.initialization_source is not None:
            order_snapshot["initialization_source"] = body.initialization_source.model_dump(mode="json")
        if body.initialization_policy == "import_onnx":
            order_snapshot["device"] = device
        if configuration_source is not None:
            order_snapshot["configuration_source"] = configuration_source
        from dsnnml.service.s3_production_inputs import S3InputError, prepare_s3_order

        manager.validate_input_storage(order_snapshot)
        try:
            replay = (s3_inputs is not None and s3_inputs.max_cache_bytes
                      and manager.existing_submission(order_id, body.idempotency_key))
            order_snapshot = prepare_s3_order(order_snapshot, device=device, config=s3_inputs, reuse_only=bool(replay))
        except S3InputError as exc:
            if s3_inputs and s3_inputs.max_cache_bytes:
                raise ApiHTTPException(422, "S3_INPUT_NOT_READY", str(exc), field="data_bindings",
                    suggestion="核对 capabilities/devices 的 s3_routes、对象 versionId、合同、大小、摘要和缓存配额。") from exc
            raise ApiHTTPException(422, "S3_INPUT_NOT_READY", str(exc), field="data_bindings",
                suggestion="独立RBF另支持rbf-interpolation-v1五数组float32 NPZ、CPU/fresh/ONNX；严格retry要求同宿主thread、完整直接阶段、逐代停止与数值证明，不重新拟合。仅提交维护者已登记且已准备副本的固定版本；LSTM、受控CNN、固定FieldSurrogate、预置Transformer/SAC、独立模态补偿modal-supervision-npz-v1或预置POD/GNN/PODDecoder共享NPZ组合采用CPU/fresh/ONNX；独立POD/DMD采用field-snapshots-v1 Parquet，Krylov/平衡截断采用continuous-lti-v1 NPZ，均CPU/fresh/bundle。PODProjection三输入和PODIdentification基底/多轨迹采用CPU/runtime_policy/bundle，均不支持fresh；辨识S3 retry仅允许完整直接阶段、数值状态及逐代停止凭据验证后的复用。严格恢复需各自完整数值及来源/停止凭据，不自动重新拟合或降阶。") from exc
        return order_snapshot, graph, plan, profile, device, delivery_capability

    @app.post(
        "/production-orders/validate",
        response_model=ProductionOrderPreflightResult,
        summary="统一预检完整生产训练订单，不创建订单或启动训练",
        responses=_error_responses(422, 503),
    )
    def validate_production_order(body: ProductionOrderSubmit) -> ProductionOrderPreflightResult:
        """Check datasets including temporary, version-pinned S3 reads without creating a Run."""
        from dsnnml.service.s3_production_inputs import preview_inputs

        with preview_inputs(s3_inputs):
            return _validate_production_order(body)

    def _validate_production_order(body):
        import hashlib
        from datetime import datetime

        from dsnnml.domain.delivery import DeliveryCapabilityError
        from dsnnml.domain.execution import ProductionReadinessError
        from dsnnml.domain.model_graph import GraphValidationError
        from dsnnml.service.dataset_validation import validate_dataset_artifact

        check_names = (
            "graph", "data_bindings", "datasets", "shape", "device", "delivery",
            "acceptance", "runtime_admission",
        )
        checks = {
            name: {
                "name": name,
                "status": "not_applicable",
                "description_zh": "尚未执行；请先修正前置阻断项。",
                "details": {},
            }
            for name in check_names
        }
        errors = []
        warnings = []
        datasets = []
        request_sha256 = hashlib.sha256(json.dumps(
            body.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        report_identity = {
            "schema_version": "1.0",
            "validator_version": f"dsnnml-{__version__}",
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "request_sha256": f"sha256:{request_sha256}",
        }
        graph_result = validate_model_graph(ModelGraphValidationRequest(graph=body.recipe_snapshot))
        if not graph_result.valid or not graph_result.production_ready:
            errors.extend(
                item.model_dump(mode="json")
                for item in graph_result.error_items + graph_result.readiness_error_items
            )
            checks["graph"].update(
                status="failed",
                description_zh="模型图结构无效或当前服务尚不能按该执行形状生产。",
                details={"production_ready": graph_result.production_ready},
            )
            return ProductionOrderPreflightResult(
                **report_identity, valid=False, submission_ready=False,
                order_id=body.order_id or "", execution_plan=graph_result.execution_plan,
                execution_shape=graph_result.execution_shape,
                training_capabilities=graph_result.training_capabilities,
                delivery_capability=graph_result.delivery_capability,
                checks=list(checks.values()), error_items=errors,
            )
        checks["graph"].update(
            status="passed", description_zh="模型图、节点参数、执行计划和生产形状检查通过。",
            details={"execution_shape": graph_result.execution_shape},
        )

        try:
            order, graph, plan, profile, device, delivery_capability = _prepare_production_order_snapshot(body)
            checks["data_bindings"].update(
                status="passed", description_zh="外部输入端口均已绑定合法的不可变ArtifactRef。",
                details={"binding_count": len(order.get("data_bindings", {}))},
            )
            checks["device"].update(
                status="passed", description_zh="请求设备存在且支持该执行形状。",
                details={"requested": body.device, "resolved": device},
            )
            checks["delivery"].update(
                status="passed", description_zh="请求交付格式和交付选项受该图支持。",
                details={"requested_delivery_format": order.get("requested_delivery_format"),
                         "publication_required": body.publication_required,
                         "publication_available": manager.publication_available(order, device)},
            )
            checks["acceptance"].update(
                status="passed", description_zh="验收指标、方向、作用域和单位合同检查通过。",
                details={"criterion_count": len(order.get("acceptance_criteria", []))},
            )
            profile, device = manager.validate_production_order_submission(
                order=order,
                device=device,
                delivery_options=body.delivery_options.model_dump(),
                idempotency_key=body.idempotency_key,
            )
            checks["runtime_admission"].update(
                status="passed", description_zh="初始化、专项执行形状和当前运行时准入检查通过。",
                details={"execution_shape": profile.shape.value},
            )
        except (
            ApiHTTPException,
            AcceptanceCriteriaError,
            ComputeDeviceError,
            DeliveryCapabilityError,
            FileNotFoundError,
            GraphValidationError,
            KeyError,
            OnnxImportError,
            OSError,
            ProductionReadinessError,
            TypeError,
            ValueError,
        ) as exc:
            prebuilt_error = None
            if isinstance(exc, ApiHTTPException):
                prebuilt_error = exc.error
                code = str(prebuilt_error.get("code") or "PRODUCTION_ORDER_INVALID")
                field = str((prebuilt_error.get("location") or {}).get("field") or "")
                if code.startswith(("CUDA_", "DEVICE_", "COMPUTE_")) or field == "device":
                    failed_check = "device"
                elif field == "publication_required":
                    failed_check = "delivery"
                else:
                    failed_check = "runtime_admission"
            elif isinstance(exc, ComputeDeviceError):
                failed_check, code, field = "device", exc.code, "device"
            elif isinstance(exc, DeliveryCapabilityError):
                failed_check, code, field = "delivery", "DELIVERY_FORMAT_UNSUPPORTED", "requested_delivery_format"
            elif isinstance(exc, AcceptanceCriteriaError):
                failed_check, code, field = "acceptance", "PRODUCTION_ORDER_INVALID", "acceptance_criteria"
            elif isinstance(exc, (GraphValidationError, ProductionReadinessError)):
                failed_check, code, field = "graph", "GRAPH_NOT_PRODUCTION_READY", "recipe_snapshot"
            elif isinstance(exc, FileNotFoundError):
                failed_check, code, field = "data_bindings", "ARTIFACT_NOT_FOUND", "data_bindings"
            elif isinstance(exc, OnnxImportError):
                failed_check, code, field = "runtime_admission", exc.code, "initialization_source"
            else:
                failed_check, code, field = "runtime_admission", "PRODUCTION_ORDER_INVALID", "recipe_snapshot"
            checks[failed_check].update(
                status="failed", description_zh="生产训练预检未通过。",
                details={"error": str(exc)},
            )
            errors.append(prebuilt_error or error_payload(
                code, str(exc), field=field,
                suggestion="请按检查分组和错误位置修正完整订单后重新预检。",
                retryable=isinstance(exc, OnnxImportError) and exc.code == "ONNX_PREVIEW_BUSY",
            ))
            return ProductionOrderPreflightResult(
                **report_identity, valid=False, submission_ready=False,
                order_id=body.order_id or "", execution_plan=graph_result.execution_plan,
                execution_shape=graph_result.execution_shape,
                training_capabilities=graph_result.training_capabilities,
                delivery_capability=graph_result.delivery_capability,
                checks=list(checks.values()), error_items=errors,
            )

        contract_catalog = json.loads(
            resources.read_text("dsnnml.domain", "dataset-contracts.json", encoding="utf-8")
        )
        supported_contracts = {item["contract_id"] for item in contract_catalog["contracts"]}
        from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS

        node_by_id = {node.node_id: node for node in graph.nodes}
        dataset_issue_count = 0
        dataset_warning_count = 0
        dataset_unverified_count = 0
        for binding_name, artifact in order.get("data_bindings", {}).items():
            metadata = artifact.get("metadata") or {}
            contract_id = metadata.get("contract_id")
            if contract_id not in supported_contracts:
                warnings.append(error_payload(
                    "DATASET_PREFLIGHT_NOT_APPLICABLE",
                    f"绑定{binding_name}未声明通用数据集契约，或由专项订单校验器负责。",
                    field=f"data_bindings.{binding_name}.metadata.contract_id",
                    suggestion="训练数据应声明/capabilities/dataset-contracts中的contract_id；专项制品保持其专属合同。",
                ))
                dataset_warning_count += 1
                dataset_unverified_count += 1
                continue
            node_id = binding_name.rsplit(".", 1)[0]
            parameters = dict(node_by_id[node_id].parameters)
            if contract_id == "cnn-grid-sequence-v1":
                parameters = dict(graph.metadata.get("cnn_temporal_data") or {})
            elif contract_id == "cifar100-train-subset-v1" and profile.shape.value == "image_classification_v1":
                parameters = {}  # Standalone file contract, not training parameters.
            elif contract_id == "same-grid-temporal-v1":
                from dsnnml.domain.temporal_graph import DATA_PARAMETERS

                parameters = ({key: value for key, value in parameters.items() if key in DATA_PARAMETERS}
                              if node_by_id[node_id].component == "JointTemporalField"
                              else dict(graph.metadata.get("temporal_data") or {}))
            elif (contract_id == "annulus-field-pairs-v1" and profile.shape.value == "field_surrogate"
                  and node_by_id[node_id].component == "PODReducer"
                  and "component_definition" in parameters):
                from dsnnml.domain.gnn_incremental import field_candidate_nodes

                # The fixed graph's pair dataset belongs to the GNN geometry,
                # not the independent POD snapshot/parquet contract. Graph and
                # saved POD identity were already checked by runtime admission.
                _, network, _ = field_candidate_nodes(graph)
                parameters = dict(network.parameters)
            elif (contract_id in {"field-snapshots-v1", "continuous-lti-v1"}
                  and node_by_id[node_id].component in {"PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer"}):
                parameters["component"] = node_by_id[node_id].component
            report = validate_dataset_artifact(contract_id, artifact, parameters,
                read_guard=manager.validate_storage_read).to_dict()
            report["binding_name"] = binding_name
            datasets.append(report)
            if contract_id in POD_DATASET_CONTRACTS:
                # Single-file coverage must never silently authorize a whole
                # POD order. Cross-file and numerical checks remain separate.
                dataset_unverified_count += 1
            for finding in report.get("findings", []):
                target = errors if finding["severity"] == "issue" else warnings
                target.append(error_payload(
                    finding["code"], finding["message"],
                    field=f"data_bindings.{binding_name}.{finding.get('field') or 'artifact'}",
                    node_id=node_id,
                    suggestion="请修正数据文件、数据合同或与该节点相关的训练参数。",
                ))
                if finding["severity"] == "issue":
                    dataset_issue_count += 1
                else:
                    dataset_warning_count += 1
        if dataset_issue_count:
            dataset_status = "failed"
            dataset_text = "至少一个真实数据文件与其数据合同或训练参数不适配。"
        elif dataset_warning_count:
            dataset_status = "warning"
            dataset_text = "数据预检无阻断项，但存在须展示或补充的告警。"
        else:
            dataset_status = "passed"
            dataset_text = "所有适用的真实数据文件及数据相关训练参数检查通过。"
        checks["datasets"].update(
            status=dataset_status,
            description_zh=dataset_text,
            details={"validated_count": len(datasets), "issue_count": dataset_issue_count,
                     "warning_count": dataset_warning_count,
                     "unverified_count": dataset_unverified_count},
        )
        from dsnnml.domain.production_shapes import production_shape_report
        from dsnnml.service.production_pod_numerics import production_pod_numerics
        from dsnnml.service.production_pod_observations import production_pod_observations
        from dsnnml.service.production_pod_qualification import production_pod_qualification
        from dsnnml.service.production_shape_sources import production_shape_sources

        source_observations = production_shape_sources(manager, graph, order.get("data_bindings", {}), datasets)
        pod_observation = production_pod_observations(graph, order.get("data_bindings", {}))
        if pod_observation is not None:
            verified = (pod_observation["status"] == "passed"
                        and pod_observation.get("cross_file_consistency_verified") is True)
            invalid = "POD_SHAPE_OBSERVATION_INVALID" in pod_observation["error_codes"]
            checks["pod_inputs"] = dict(name="pod_inputs",
                status="passed" if verified else "failed" if invalid else "warning",
                description_zh="整单POD声明/对齐/适用预算检查通过，数值资格仍未验证。" if verified else
                    "整单POD输入不一致、不可读或超过原预算。" if invalid else "整单POD输入检查尚未完成，不可视为已核验。",
                details=dict(cross_file_consistency_verified=verified,
                    checks_completed=pod_observation.get("cross_file_checks", []),
                    budget_evidence=pod_observation.get("budget_evidence", {}),
                    numerical_admission_verified=False, projection_artifact_identity_verified=False,
                    physical_provenance_verified=False))
            if not verified:
                target = errors if invalid else warnings
                target.append(error_payload("POD_ORDER_INPUTS_INVALID" if invalid else "POD_ORDER_INPUTS_UNVERIFIED",
                    checks["pod_inputs"]["description_zh"], field="data_bindings",
                    suggestion="核对整单源/基底/轨迹、分组及预算；检查繁忙时稍后主动重验，不跳过提交门槛。",
                    retryable="POD_SHAPE_OBSERVATION_BUSY" in pod_observation["error_codes"]))
        pod_numerical = production_pod_numerics(graph, order.get("data_bindings", {}), pod_observation,
                                               inputs_valid=not errors)
        if pod_numerical is not None:
            checks["pod_numerics"] = dict(name="pod_numerics", status=pod_numerical["status"],
                description_zh=pod_numerical["description_zh"], details=dict(
                    numerical_prerequisites_verified=pod_numerical["numerical_prerequisites_verified"],
                    projection_artifact_identity_verified=pod_numerical["projection_artifact_identity_verified"],
                    full_execution_verified=False))
            if pod_numerical["status"] in {"failed", "warning"}:
                target = errors if pod_numerical["status"] == "failed" else warnings
                for code in pod_numerical["error_codes"]:
                    target.append(error_payload(code, pod_numerical["description_zh"], field="data_bindings",
                        suggestion="核对固定来源、周期、独立训练激励或投影包身份；忙/超时需稍后主动重验，不使用旧报告跳过执行校验。",
                        retryable=code in {"POD_IDENTIFICATION_INSPECTION_BUSY", "POD_PROJECTION_INSPECTION_BUSY"}))
        pod_qualification = production_pod_qualification(
            graph, order.get("data_bindings", {}), datasets, pod_observation, pod_numerical, inputs_valid=not errors)
        if pod_qualification is not None:
            checks["pod_submission"] = pod_qualification
            covered = len(pod_qualification["details"]["verified_bindings"])
            checks["datasets"]["details"].update(
                single_file_unverified_count=dataset_unverified_count, specialized_verified_count=covered)
            dataset_unverified_count -= covered
            checks["datasets"]["details"]["unverified_count"] = dataset_unverified_count
        shape_report = production_shape_report(graph, datasets, source_observations, pod_observation)
        if shape_report["report"] is not None:
            from dsnnml.service.graph_shapes_api import GraphShapeResult
            from dsnnml.service.model_shapes_api import ModelShapeResult

            shape_report["report"]["error_items"] = [
                error_payload(item["code"], item["description_zh"], field=item["field"],
                              suggestion="核对实际配方与已观察尺寸；静态解释范围不替代原生产准入。")
                for item in shape_report["report"]["error_items"]
            ]
            shape_schema = GraphShapeResult if shape_report["scope"] == "graph" else ModelShapeResult
            shape_report["report"] = shape_schema.model_validate(shape_report["report"]).model_dump(mode="json")
        checks["shape"].update(status=shape_report["status"], description_zh=shape_report["description_zh"],
            details={"scope": shape_report["scope"], "unresolved_fields": shape_report["unresolved_fields"],
                     "dataset_evidence_count": len(shape_report["dataset_evidence"]), "dispatch_authorized": False})
        if shape_report["status"] == "warning":
            warnings.append(error_payload("SHAPE_PREFLIGHT_UNRESOLVED", shape_report["description_zh"],
                field="shape_validation", suggestion="查看缺失观察及原内核错误，不能将未解释项标记为已核验；仍按原生产准入处理。"))
        valid = not errors
        return ProductionOrderPreflightResult(
            **report_identity, valid=valid,
            submission_ready=valid and dataset_unverified_count == 0,
            order_id=order["order_id"], resolved_device=device,
            execution_shape=profile.shape.value, execution_plan=plan.to_dict(),
            training_capabilities=graph_result.training_capabilities,
            delivery_capability=delivery_capability.to_dict(), checks=list(checks.values()),
            dataset_validations=datasets, shape_validation=shape_report, pod_numerical_validation=pod_numerical,
            error_items=errors, warning_items=warnings,
        )

    @app.post(
        "/production-orders",
        response_model=ProductionOrderRef,
        status_code=202,
        responses=_error_responses(400, 409, 422, 503),
    )
    def submit_production_order(body: ProductionOrderSubmit) -> ProductionOrderRef:
        return _submit_production_order(body)

    def _submit_production_order(body: ProductionOrderSubmit, configuration_source=None) -> ProductionOrderRef:
        from dsnnml.domain.delivery import DeliveryCapabilityError
        from dsnnml.domain.execution import ProductionReadinessError
        from dsnnml.domain.model_graph import GraphValidationError
        from dsnnml.service.s3_production_inputs import S3InputError

        try:
            order_snapshot, _, _, _, device, delivery_capability = _prepare_production_order_snapshot(
                body, configuration_source
            )
            info, persisted_order_id, replayed = manager.submit_production_order(
                order=order_snapshot,
                device=device,
                delivery_options=body.delivery_options.model_dump(),
                idempotency_key=body.idempotency_key,
            )
        except S3InputError as exc:
            raise ApiHTTPException(422, "S3_INPUT_NOT_READY", str(exc), field="data_bindings",
                suggestion="请核对服务端来源登记、原副本与当前读取权限；不自动修复或重新训练。") from exc
        except ComputeDeviceError as exc:
            raise ApiHTTPException(
                422,
                exc.code,
                str(exc),
                field="device",
                suggestion="请按设备能力目录选择与执行形状兼容的cpu或cuda:N。",
                details={"requested": exc.requested, **exc.details},
            ) from exc
        except ProductionReadinessError as exc:
            raise ApiHTTPException(
                422,
                "GRAPH_NOT_PRODUCTION_READY",
                str(exc),
                field="recipe_snapshot",
                suggestion="请改用可生产组件或平台支持的执行形状。",
            ) from exc
        except DeliveryCapabilityError as exc:
            raise ApiHTTPException(
                422,
                "DELIVERY_FORMAT_UNSUPPORTED",
                str(exc),
                field="requested_delivery_format",
                suggestion=(
                    "请从图校验返回的 downloadable_formats 中选择交付格式；"
                    "FMU 需等待真实打包能力接入。"
                ),
            ) from exc
        except OnnxImportError as exc:
            raise ApiHTTPException(503 if exc.code == "ONNX_PREVIEW_BUSY" else 422, exc.code,
                exc.description_zh, field="data_bindings" if exc.code == "ONNX_TRAINING_DATA_INVALID" else "initialization_source",
                retryable=exc.code == "ONNX_PREVIEW_BUSY") from exc
        except FileNotFoundError as exc:
            raise ApiHTTPException(
                400,
                "ARTIFACT_NOT_FOUND",
                str(exc),
                field="data_bindings",
                suggestion="请确认绑定的数据制品已由后端物化且路径可访问。",
            ) from exc
        except OrderConflictError as exc:
            raise ApiHTTPException(
                409,
                "ORDER_CONFLICT",
                str(exc),
                suggestion="请沿用原请求查询结果，或使用新的幂等键/订单标识。",
            ) from exc
        except AcceptanceCriteriaError as exc:
            raise ApiHTTPException(
                422,
                "PRODUCTION_ORDER_INVALID",
                "验收标准校验失败",
                field="acceptance_criteria",
                suggestion="请使用算法服务指标目录中的名称和比较方向。",
                details={
                    "errors": [str(exc)],
                    "supported_metrics": list(supported_acceptance_metrics()),
                },
            ) from exc
        except (GraphValidationError, KeyError, TypeError, ValueError) as exc:
            errors = getattr(exc, "issues", None) or [str(exc)]
            raise ApiHTTPException(
                422,
                "PRODUCTION_ORDER_INVALID",
                "生产单校验失败",
                field="recipe_snapshot",
                suggestion="请根据错误列表修正模型图、数据绑定或订单字段。",
                details={"errors": [str(item) for item in errors]},
            ) from exc
        return ProductionOrderRef(
            order_id=persisted_order_id,
            job_id=info["job_id"],
            status=info["status"],
            idempotent_replay=replayed,
            delivery_capability=delivery_capability.to_dict(),
        )

    @app.post("/jobs/{job_id}/retrain", response_model=ProductionOrderRef, status_code=202,
              responses=_error_responses(400, 404, 409, 422))
    def retrain_job(job_id: str, body: RetrainRequest) -> ProductionOrderRef:
        """复制配置创建独立fresh单；控制配置默认继承并复验资格，不继承权重、进度、动作或预算。"""
        from dsnnml.service.retraining import build_retraining_request

        source = _info(job_id)
        try:
            order = manager.require_order_snapshot(job_id)
            if "s3_input_binding" in order:
                # A changed authoritative snapshot cannot launder the original
                # Run's source through a new fresh order.
                if json.loads(manager.order_path(job_id).read_text(encoding="utf-8")) != order:
                    raise ValueError("S3 source Run snapshot differs from the current order")
            request, provenance = build_retraining_request(source, order, body, s3_inputs=s3_inputs)
        except FileNotFoundError as exc:
            raise ApiHTTPException(400, "RETRAIN_SNAPSHOT_UNAVAILABLE", "来源生产单快照缺失，无法复制配置。", field="job_id") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiHTTPException(422, "RETRAIN_CONFIGURATION_INVALID", "来源配置或替换字段无法构成有效的新生产单。", field="recipe_snapshot") from exc
        return _submit_production_order(request, provenance)

    @app.get("/production-orders", response_model=ProductionOrderList)
    def list_production_orders() -> ProductionOrderList:
        from dsnnml.service.s3_publication_service import public_order

        return ProductionOrderList(orders=[public_order(record) for record in manager.list_orders()])

    @app.get(
        "/production-orders/{order_id}",
        responses=_error_responses(404),
    )
    def get_production_order(order_id: str) -> Dict[str, Any]:
        result = manager.get_order(order_id)
        if result is None:
            raise ApiHTTPException(
                404,
                "ORDER_NOT_FOUND",
                f"production order does not exist: {order_id}",
                field="order_id",
                suggestion="请刷新生产单列表并确认订单标识。",
                details={"order_id": order_id},
            )
        from dsnnml.service.s3_publication_service import public_order

        return public_order(result)

    @app.get("/jobs", response_model=JobList)
    def list_jobs() -> JobList:
        from dsnnml.service.s3_publication_service import public_status

        return JobList(jobs=[JobInfo(**{**i, "runtime_observation": manager.runtime_observation(i["job_id"]),
                                      "publication": public_status(i)})
                             for i in manager.list()])

    @app.get(
        "/jobs/{job_id}",
        response_model=JobInfo,
        responses=_error_responses(404),
    )
    def get_job(job_id: str) -> JobInfo:
        from dsnnml.service.s3_publication_service import public_status

        info = _info(job_id)
        return JobInfo(**{**info, "runtime_observation": manager.runtime_observation(job_id),
                          "publication": public_status(info)})

    @app.post(
        "/jobs/{job_id}/cancel",
        response_model=JobCancelRef,
        response_model_exclude_none=True,
        responses=_error_responses(404, 409, 422),
    )
    def cancel_job(job_id: str, body: JobCancelRequest) -> JobCancelRef:
        initial = _info(job_id)
        try:
            info = manager.cancel(job_id, reason=body.reason)
        except KeyError as exc:
            raise ApiHTTPException(
                404,
                "JOB_NOT_FOUND",
                f"job does not exist: {job_id}",
                field="job_id",
                suggestion="Refresh the job list and verify the job identifier.",
                details={"job_id": job_id},
            ) from exc
        except JobNotCancelableError as exc:
            current = _info(job_id)
            raise ApiHTTPException(
                409,
                "JOB_NOT_CANCELABLE",
                str(exc),
                field="job_id",
                suggestion=(
                    "Only live pending or running jobs can be canceled; "
                    "terminal jobs keep their recorded outcome."
                ),
                details={"job_id": job_id, "status": current["status"]},
            ) from exc
        except (ValueError, OSError) as exc:
            if initial.get("internal_execution_contract") != MULTI_CONTRACT:
                raise
            # Invalid ownership/evidence is not a successful cancellation. Keep
            # authority intact and do not expose filesystem details to clients.
            raise ApiHTTPException(
                409,
                "TPE_CANCELLATION_UNVERIFIED",
                "无法验证多目标 TPE 的取消凭据；本次请求未确认取消成功。",
                field="job_id",
                suggestion="查询当前任务状态并联系算法服务维护者核对祖先和队列证据；不要自动重试或修改凭据。",
                details={"job_id": job_id},
            ) from exc
        return JobCancelRef(
            job_id=info["job_id"],
            status=info["status"],
            cancel_reason=info["cancel_reason"],
            cancel_requested=(info.get("cancel_requested", False)
                              if info.get("internal_execution_contract") in _TPE_CONTRACTS else None),
        )

    @app.get("/jobs/{job_id}/checkpoint-validation", response_model=CheckpointValidation,
             responses=_error_responses(404))
    def validate_checkpoint_files(job_id: str) -> CheckpointValidation:
        """只读核对直接节点检查点文件；不保证断点续训，不修改恢复索引。"""
        _info(job_id)
        return CheckpointValidation(**manager.validate_checkpoint_files(job_id))

    @app.post("/jobs/{job_id}/retry/validate", response_model=RetryValidation,
              responses=_error_responses(404, 409, 422))
    def validate_retry(job_id: str, body: JobRetryRequest) -> RetryValidation:
        """只读重试受理预检；不创建任务，不保证可断点续训。"""
        _info(job_id)
        from dsnnml.service import joint_candidate_api
        from dsnnml.service.candidate_parent import CandidateParentError

        try:
            from dsnnml.service import sac_candidate_http
            if sac_candidate_http.handles(manager, job_id):
                return RetryValidation(**sac_candidate_http.retry_report(manager, job_id, body))
            if joint_candidate_api.handles(manager, job_id, candidate=True):
                return RetryValidation(**joint_candidate_api.retry_report(manager, job_id, body))
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh, field="job_id") from exc
        return RetryValidation(**manager.validate_retry(
            job_id, idempotency_key=body.idempotency_key, reason=body.reason,
        ))

    @app.post(
        "/jobs/{job_id}/retry",
        response_model=JobRetryRef,
        status_code=202,
        responses=_error_responses(400, 404, 409, 422, 503),
    )
    def retry_job(job_id: str, body: JobRetryRequest) -> JobRetryRef:
        _info(job_id)
        from dsnnml.service import joint_candidate_api
        from dsnnml.service.candidate_parent import CandidateParentError

        try:
            from dsnnml.service import sac_candidate_http
            if sac_candidate_http.handles(manager, job_id):
                info, replayed = sac_candidate_http.retry(manager, job_id, body)
            elif joint_candidate_api.handles(manager, job_id, candidate=True):
                info, replayed = joint_candidate_api.retry(manager, job_id, body)
            else:
                info, replayed = manager.retry(job_id, idempotency_key=body.idempotency_key, reason=body.reason)
        except OnnxImportError as exc:
            raise ApiHTTPException(503 if exc.code == "ONNX_PREVIEW_BUSY" else 422, exc.code,
                exc.description_zh, field="data_bindings" if exc.code == "ONNX_TRAINING_DATA_INVALID" else "initialization_source",
                retryable=exc.code == "ONNX_PREVIEW_BUSY") from exc
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh, field="job_id") from exc
        except KeyError as exc:
            raise ApiHTTPException(
                404,
                "JOB_NOT_FOUND",
                f"任务不存在: {job_id}",
                field="job_id",
                suggestion="请刷新任务列表并确认任务标识。",
                details={"job_id": job_id},
            ) from exc
        except JobNotRetryableError as exc:
            raise ApiHTTPException(
                409,
                getattr(exc, "code", "JOB_NOT_RETRYABLE"),
                str(exc),
                field="job_id",
                suggestion=("请检查HPO来源凭据、检查点及剩余预算；如需从头训练请新建生产单。"
                    if getattr(exc, "code", "") == "HPO_RECOVERY_NOT_READY" else
                    "图像分类无续训检查点。仅在确认从头训练时调用 POST /jobs/{job_id}/retrain；只复制配置，不继承权重。"
                    if getattr(exc, "code", "") == "IMAGE_RETRY_UNSUPPORTED" else
                    "请核对POD原任务及祖先停止凭据、完成阶段和产物完整性；不补造凭据。新建须遵循对应组件合同，投影/辨识不支持fresh。"
                    if getattr(exc, "code", "") == "POD_RECOVERY_NOT_READY" else
                    "请核对DMD原阶段、复数状态、dt与来源身份；不回退其它缓存，重新拟合须明确fresh。"
                    if getattr(exc, "code", "") == "DMD_RECOVERY_NOT_READY" else
                    "请核对S3投影三份固定输入、直接完成阶段、祖先及专用停止凭据；保留原产物，不自动重建，也不要改成fresh。"
                    if getattr(exc, "code", "") == "POD_PROJECTION_RECOVERY_NOT_READY" else
                    "请核对S3辨识固定基底、全部轨迹、数值状态、直接完成阶段及逐代停止凭据；保留原产物，不重新辨识，也不要改成fresh。"
                    if getattr(exc, "code", "") == "POD_IDENTIFICATION_RECOVERY_NOT_READY" else
                    "请核对ROM原阶段、投影、矩阵/报告与来源及停止凭据；保留原产物，不补造旧证据，重新降阶须明确fresh。"
                    if getattr(exc, "code", "") == "ROM_RECOVERY_NOT_READY" else
                    "请由算法维护者核对原任务及祖先的启动记录和实际停止状态；不要补造PID或摘要。"
                    if getattr(exc, "code", "") in {"POD_RECOVERY_NOT_READY", "ONNX_RECOVERY_NOT_READY", "RECOVERY_STOP_UNVERIFIED"} else
                    "请提供非空幂等键并核对维护者资格、来源检查点及同根剩余预算；预检通过后执行前仍会复验。"
                    if getattr(exc, "code", "") == "CNN_CONTROL_RECOVERY_NOT_READY" else
                    "Joint候选仍未开放提交/重试，请等待服务准入接通。" if hasattr(exc, "code") else
                    "仅失败任务可原样重试；成功任务请使用后续调参重训入口。"),
                details={
                    "job_id": job_id,
                    "status": _info(job_id)["status"],
                },
            ) from exc
        except ComputeDeviceError as exc:
            raise ApiHTTPException(
                422,
                exc.code,
                str(exc),
                field="device",
                suggestion="原运行使用的 CUDA 当前不可用；恢复 GPU Worker 后再重试。",
                details={"requested": exc.requested, **exc.details},
            ) from exc
        except FileNotFoundError as exc:
            raise ApiHTTPException(
                400,
                "RETRY_SNAPSHOT_UNAVAILABLE",
                str(exc),
                field="job_id",
                suggestion="请检查原运行的不可变生产单与恢复制品是否完整。",
            ) from exc
        except OrderConflictError as exc:
            raise ApiHTTPException(
                409,
                "JOB_RETRY_CONFLICT",
                str(exc),
                field="idempotency_key",
                suggestion="请沿用原请求及幂等键查询已有任务；恢复链占用不能通过更换键绕过。",
            ) from exc
        return JobRetryRef(
            job_id=info["job_id"],
            status=info["status"],
            source_job_id=info["source_job_id"],
            root_job_id=info["root_job_id"],
            attempt=info["attempt"],
            idempotent_replay=replayed,
        )

    @app.post("/jobs/{job_id}/restart/validate", response_model=RestartValidation,
              responses=_error_responses(404, 422))
    def validate_restart(job_id: str, body: JobRestartRequest):
        """Joint候选无进度失败显式重启预检；不登记、不读取张量。"""
        _info(job_id)
        from dsnnml.service.joint_candidate_restart import report

        return report(manager, job_id, body.model_dump())

    @app.post("/jobs/{job_id}/restart", response_model=JobRestartRef, status_code=202,
              responses=_error_responses(404, 409, 422))
    def restart_job(job_id: str, body: JobRestartRequest):
        """显式从固定模型父重新训练Joint候选；新订单/Run，不是失败续训。"""
        _info(job_id)
        from dsnnml.service.candidate_parent import CandidateParentError

        try:
            info, replayed = manager._restart_joint_candidate_order(job_id, body.model_dump())
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh, field="job_id") from exc
        return dict(job_id=info["job_id"], order_id=info["order_id"], status=info["status"],
            restart=info["restart"], idempotent_replay=replayed)

    @app.get("/jobs/{job_id}/references", response_model=RunReferenceReport, responses=_error_responses(404))
    def get_run_references(job_id: str):
        """同一已提交快照的引用方状态及已知字段有界直接/间接声明；无引用不等于可以删除。"""
        _info(job_id)
        return manager.inspect_run_references(job_id)

    @app.post("/jobs/{job_id}/modal-cleanup/preview", response_model=CleanupPreviewResult,
              responses=_error_responses(404, 409))
    def preview_modal_cleanup(job_id: str):
        """模态补偿恢复点保留预演；有界只读检查，不授权删除或启动训练。"""
        _info(job_id)
        try:
            return manager.preview_modal_cleanup(job_id)
        except ValueError as exc:
            raise ApiHTTPException(409, "MODAL_CLEANUP_NOT_APPLICABLE", str(exc), field="job_id") from exc

    @app.post("/jobs/{job_id}/cnn-temporal-cleanup/preview", response_model=CleanupPreviewResult,
              responses=_error_responses(404))
    def preview_cnn_temporal_cleanup(job_id: str):
        """只读汇总固定CNN→LSTM的保留组与阻断条件；观察变化不生成计划，不提供隔离/删除授权。"""
        _info(job_id)
        return manager.preview_cnn_temporal_cleanup(job_id)

    @app.post("/jobs/{job_id}/cnn-temporal-artifacts/validate", response_model=CnnTemporalArtifactValidationResult,
              responses=_error_responses(404))
    def validate_cnn_temporal_artifacts(job_id: str) -> Dict[str, Any]:
        """只读制品摘要预检；不加载模型，不检查反向引用，不授权删除。"""
        _info(job_id)
        return manager.validate_cnn_temporal_artifacts(job_id)

    @app.post("/jobs/{job_id}/cnn-temporal-semantics/validate", response_model=CnnTemporalSemanticsValidationResult,
              responses=_error_responses(404))
    def validate_cnn_temporal_semantics(job_id: str) -> Dict[str, Any]:
        """只读核验成功组合特征、来源、完整模型/优化器及最佳权重交付绑定；不重算预测、不训练、不授权恢复或清理。"""
        _info(job_id)
        return manager.validate_cnn_temporal_semantics(job_id)

    @app.get(
        "/jobs/{job_id}/events",
        responses=_error_responses(404),
    )
    def get_events(job_id: str) -> List[Dict[str, Any]]:
        _info(job_id)  # 存在性检查
        events = manager.get_events(job_id)
        if events is None:
            return []
        return events

    @app.get(
        "/jobs/{job_id}/card",
        responses=_error_responses(404, 409),
    )
    def get_card(job_id: str) -> Dict[str, Any]:
        info = _info(job_id)
        if info["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(
                409,
                "JOB_ARTIFACTS_UNAVAILABLE",
                f"job is not succeeded: {job_id}",
                field="job_id",
                suggestion="Wait for success or inspect the run events and status.",
                retryable=info["status"]
                in (
                    JobStatus.PENDING,
                    JobStatus.RUNNING,
                    JobStatus.CANCELING,
                ),
                details={"job_id": job_id, "status": info["status"]},
            )
        try:
            card = manager.get_card(job_id)
        except (ValueError, OSError) as exc:
            if info.get("internal_execution_contract") not in _TPE_CONTRACTS:
                raise
            raise ApiHTTPException(
                409, "JOB_ARTIFACTS_INVALID", "TPE最终卡片的成功绑定或交付证据未通过校验。",
                field="job_id", suggestion="请由算法服务维护者检查冻结证据，不要用阶段卡片替代最终卡片。",
                retryable=False, details={"job_id": job_id},
            ) from exc
        if card is None:
            raise ApiHTTPException(
                404,
                "MODEL_CARD_NOT_READY",
                f"模型卡片尚未生成: {job_id}",
                field="job_id",
                suggestion="请等待任务完成后重试。",
                retryable=True,
                details={"job_id": job_id},
            )
        return card

    @app.get(
        "/jobs/{job_id}/stages",
        responses=_error_responses(404),
    )
    def get_stages(job_id: str) -> List[Dict[str, Any]]:
        stages = manager.get_stages(job_id)
        if stages is None:
            raise ApiHTTPException(
                404,
                "JOB_NOT_FOUND",
                "job not found",
                field="job_id",
                suggestion="请刷新任务列表并确认任务标识。",
                details={"job_id": job_id},
            )
        return stages

    @app.get(
        "/jobs/{job_id}/model",
        response_class=FileResponse,
        responses={200: {"description": "成功Run交付的ONNX模型字节；不是JSON。",
                         "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}},
                   **_error_responses(404, 409)},
    )
    def get_model(job_id: str) -> FileResponse:
        """下载当前 Run 交付的 ONNX 模型。"""
        info = _info(job_id)
        if info["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(
                409,
                "JOB_ARTIFACTS_UNAVAILABLE",
                f"job is not succeeded: {job_id}",
                field="job_id",
                suggestion="Wait for success or inspect the run events and status.",
                retryable=info["status"]
                in (
                    JobStatus.PENDING,
                    JobStatus.RUNNING,
                    JobStatus.CANCELING,
                ),
                details={
                    "job_id": job_id,
                    "status": info["status"],
                    "artifact": "onnx",
                },
            )
        if info.get("internal_execution_contract") in _TPE_CONTRACTS:
            try:
                stream = manager.open_verified_tpe_model(job_id)
            except (ValueError, OSError) as exc:
                raise ApiHTTPException(
                    409, "JOB_ARTIFACTS_INVALID", "TPE模型字节或完成证据未通过校验。",
                    field="job_id", suggestion="请由算法服务维护者检查冻结交付证据。",
                    retryable=False, details={"job_id": job_id, "artifact": "onnx"},
                ) from exc

            return _VerifiedModelResponse(stream, f"{job_id}_cnn_regressor.onnx")
        summary = info.get("summary") or {}
        if summary.get("execution_shape") == "image_classification_v1":
            from dsnnml.service.image_job import open_image_download

            try:
                stream = open_image_download(manager.model_path(job_id), summary["image_model"])
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ApiHTTPException(409, "JOB_ARTIFACTS_INVALID", "图像分类ONNX与完成回执不一致。",
                                       field="job_id", retryable=False) from exc
            return _VerifiedModelResponse(stream, f"{job_id}_image_classifier.onnx")
        path = manager.model_path(job_id)
        if not path.exists():
            raise ApiHTTPException(
                404,
                "MODEL_ARTIFACT_NOT_READY",
                f"ONNX 模型尚未生成: {job_id}",
                field="job_id",
                suggestion="请等待模型导出完成，或检查任务是否成功。",
                retryable=True,
                details={"job_id": job_id, "artifact": "onnx"},
            )
        component = str((info.get("summary") or {}).get("component") or "")
        filename = (
            f"{job_id}_rbf_lifter.onnx"
            if component == "RBFLifter"
            else f"{job_id}_anomaly_detector.onnx"
            if component == "TransformerAnomalyDetector"
            else f"{job_id}_cnn_regressor.onnx"
            if component == "CNNFieldEncoder"
            else f"{job_id}_blackbox_step.onnx"
        )
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=filename,
        )

    @app.get(
        "/jobs/{job_id}/candidate-parent-validation",
        response_model=CandidateParentValidation,
        responses=_error_responses(404),
    )
    def validate_candidate_parent(job_id: str) -> CandidateParentValidation:
        from dsnnml.service.candidate_parent import candidate_parent_report
        from dsnnml.service.joint_candidate_api import submission_report

        parent = _info(job_id)
        sac_report = manager.sac_parent_validation(job_id)
        if sac_report is not None:
            from dsnnml.service.sac_candidate_http import submission_report as sac_submission_report
            return CandidateParentValidation(**sac_submission_report(manager, sac_report))
        report = candidate_parent_report(
            parent, manager.order_path(job_id), manager.model_path(job_id),
            authority_check=manager.joint_parent_authority_guard(parent),
            read_guard=manager.validate_storage_read,
        )
        return CandidateParentValidation(**submission_report(manager, job_id, report))

    @app.post("/jobs/{job_id}/sac-candidates/validate", response_model=CandidateValidation,
              responses=_error_responses(404, 422))
    def validate_sac_candidate(job_id: str, body: SACCandidateValidationRequest) -> CandidateValidation:
        """只读SAC父/新数据隔离预检；conditional仍须提交时重新校验。"""
        _info(job_id)
        from dsnnml.service.sac_candidate_http import submission_report as sac_submission_report
        return CandidateValidation(**sac_submission_report(manager, manager.sac_candidate_validation(job_id, body.model_dump(exclude_none=True))))

    @app.post("/jobs/{job_id}/sac-candidates", response_model=ProductionOrderRef, status_code=202,
              responses=_error_responses(404, 409, 422))
    def create_sac_candidate(job_id: str, body: SACCandidateSubmit) -> ProductionOrderRef:
        """继承同一最佳回合完整SAC网络，新建CPU/ONNX候选；不覆盖或自动发布父模型。"""
        from dsnnml.service.candidate_parent import CandidateParentError
        from dsnnml.service.sac_candidate_http import create
        _info(job_id)
        try:
            return ProductionOrderRef(**create(manager, job_id, body))
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh, field="job_id") from exc

    @app.post(
        "/jobs/{job_id}/candidates/validate",
        response_model=CandidateValidation,
        responses=_error_responses(404, 422),
    )
    def validate_incremental_candidate(job_id: str, body: IncrementalCandidateSubmit) -> CandidateValidation:
        """限时子进程预检候选配置、父权重和新数据；不创建任务、不训练。"""
        from dsnnml.service.candidate_validation import candidate_validation_report
        from dsnnml.service.joint_candidate_api import submission_report

        parent = _info(job_id)
        report = candidate_validation_report(
            parent, manager.order_path(job_id), manager.model_path(job_id), body.model_dump(),
            authority_check=manager.joint_parent_authority_guard(parent),
            read_guard=manager.validate_storage_read,
        )
        return CandidateValidation(**submission_report(manager, job_id, report))

    @app.post(
        "/jobs/{job_id}/candidates",
        response_model=ProductionOrderRef,
        status_code=202,
        responses=_error_responses(404, 409, 422),
    )
    def create_incremental_candidate(
        job_id: str, body: IncrementalCandidateSubmit
    ) -> ProductionOrderRef:
        """从支持的成功父模型创建候选，含固定 POD/GNN（可选冻结场 PINN）及同网格 POD/LSTM；不修改父 Run、不执行发布。"""
        return _create_incremental_candidate(job_id, body)

    def _create_incremental_candidate(job_id, body, reviewed_parent=None):
        from dsnnml.service.candidate_parent import (
            CandidateParentError,
            candidate_recipe,
            inspect_candidate_parent,
        )

        parent = _info(job_id)
        try:
            from dsnnml.service import joint_candidate_api

            if joint_candidate_api.handles(manager, job_id):
                if reviewed_parent is not None:
                    raise CandidateParentError("ONLINE_PARENT_CHANGED", "审查父类型已变化，未创建候选。", 409)
                return ProductionOrderRef(**joint_candidate_api.create(manager, job_id, body))
            order, hashes = inspect_candidate_parent(
                parent, manager.order_path(job_id), manager.model_path(job_id),
                read_guard=manager.validate_storage_read,
            )
            if reviewed_parent is not None:
                from dsnnml.service.online_candidate_admission import recheck_reviewed_parent

                recheck_reviewed_parent(manager, job_id, reviewed_parent, hashes)
        except CandidateParentError as exc:
            raise ApiHTTPException(
                exc.http_status, exc.code, exc.message_zh, field="job_id",
            ) from exc
        try:
            recipe = candidate_recipe(order, job_id, hashes, body.model_dump())
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh,
                                   field={"CNN_TRANSFER_INVALID": "cnn_transfer", "CNN_EWC_INVALID": "cnn_ewc"}.get(exc.code, "cnn_update_policy")) from exc
        node = next((item for item in recipe["nodes"] if item["component"] == "LSTMBlackbox"), recipe["nodes"][0])
        bindings = {node["node_id"] + ".training_data": body.artifact}
        if any(item["component"] == "GNNTopologyModel" for item in recipe["nodes"]):
            from dsnnml.domain.gnn_incremental import field_candidate_bindings
            from dsnnml.domain.model_graph import ModelGraph

            bindings = field_candidate_bindings(ModelGraph.from_dict(recipe), body.artifact)
        elif {item["component"] for item in recipe["nodes"]} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
            pod = next(item for item in recipe["nodes"] if item["component"] == "PODReducer")
            bindings = {pod["node_id"] + ".snapshots": body.artifact}
        return submit_production_order(
            ProductionOrderSubmit(
                name="Incremental candidate of " + job_id,
                recipe_snapshot=recipe,
                data_bindings=bindings,
                device=body.device or parent.get("device", "cpu"),
                requested_delivery_format="onnx",
                idempotency_key=body.idempotency_key,
            )
        )

    @app.post("/online-observations/parents/{job_id}/candidates", response_model=ProductionOrderRef,
              status_code=202, responses={**_error_responses(404, 409, 422, 503),
                                          504: {"model": ApiErrorResponse, "description": "观测隔离评估超时"}})
    def create_reviewed_online_candidate(job_id: str, body: OnlineCandidateAdmissionRequest):
        from dsnnml.service.candidate_parent import CandidateParentError
        from dsnnml.service.online_candidate_admission import prepare_reviewed_candidate
        from dsnnml.service.pod_projection_worker import ProjectionEvaluationError

        try:
            candidate, expected = prepare_reviewed_candidate(manager, job_id, body)
            return _create_incremental_candidate(job_id, candidate, reviewed_parent=expected)
        except CandidateParentError as exc:
            raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
        except ProjectionEvaluationError as exc:
            status = {"ONLINE_OBSERVATION_BUSY": 503, "ONLINE_OBSERVATION_TIMEOUT": 504,
                      "ONLINE_CNN_MAPPING_BUSY": 503, "ONLINE_CNN_MAPPING_TIMEOUT": 504,
                      "ONLINE_CNN_DRIFT_BUSY": 503, "ONLINE_CNN_DRIFT_TIMEOUT": 504}.get(exc.code, 422)
            raise ApiHTTPException(status, exc.code, "受理前观测重检未完成。", retryable=status == 503) from exc

    @app.get("/jobs/{job_id}/fmu", response_class=FileResponse,
             responses={200: {"description": "FMU文件（ZIP容器）；不是JSON。",
                              "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}},
                        **_error_responses(404, 409)})
    def get_fmu(job_id: str) -> FileResponse:
        """下载显式请求并通过原生加载/步进校验的 FMI 2.0 CS 包；宿主须安装运行依赖。"""
        info = _info(job_id)
        if info.get("internal_execution_contract") in _TPE_CONTRACTS:
            raise ApiHTTPException(404, "FMU_ARTIFACT_NOT_READY", "TPE当前不提供FMU交付。", field="job_id")
        if info["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(
                409, "JOB_ARTIFACTS_UNAVAILABLE", "FMU requires a succeeded job", field="job_id"
            )
        path = manager.card_path(job_id).parent / "fmu/model.fmu"
        if not path.is_file():
            raise ApiHTTPException(
                404,
                "FMU_ARTIFACT_NOT_READY",
                "No verified FMU was requested or generated",
                field="job_id",
            )
        return FileResponse(path, media_type="application/zip", filename=f"{job_id}.fmu")

    @app.get(
        "/jobs/{job_id}/bundle",
        response_class=FileResponse,
        responses={200: {"description": "离线降维/ROM交付ZIP包；不是JSON。",
                         "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}},
                   **_error_responses(404, 409)},
    )
    def get_bundle(job_id: str) -> FileResponse:
        """下载 POD/DMD 或 Krylov/BT 离线交付包；不等同于 ONNX/FMU。"""
        info = _info(job_id)
        if info.get("internal_execution_contract") in _TPE_CONTRACTS:
            raise ApiHTTPException(404, "BUNDLE_ARTIFACT_NOT_READY", "TPE当前不提供降维包交付。", field="job_id")
        if info["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(
                409,
                "JOB_ARTIFACTS_UNAVAILABLE",
                f"job is not succeeded: {job_id}",
                field="job_id",
                suggestion="Wait for success or inspect the run events and status.",
                retryable=info["status"]
                in (
                    JobStatus.PENDING,
                    JobStatus.RUNNING,
                    JobStatus.CANCELING,
                ),
                details={
                    "job_id": job_id,
                    "status": info["status"],
                    "artifact": "reduction_bundle",
                },
            )
        path = manager.bundle_path(job_id)
        if not path.exists():
            raise ApiHTTPException(
                404,
                "BUNDLE_ARTIFACT_NOT_READY",
                f"离线降维/ROM 交付包尚未生成: {job_id}",
                field="job_id",
                suggestion="请确认任务使用独立降维或 ROM 配方并已成功完成。",
                retryable=False,
                details={
                    "job_id": job_id,
                    "artifact": "reduction_bundle",
                },
            )
        return FileResponse(
            path,
            media_type="application/zip",
            filename=f"{job_id}_reduction_bundle.zip",
        )

    @app.get(
        "/jobs/{job_id}/logs",
        response_class=StreamingResponse,
        responses={200: {"description": "SSE文本流，每个data帧内为JSON事件；不是单个JSON响应或JSON数组。",
                         "content": {"text/event-stream": {"schema": {"type": "string"}}}},
                   **_error_responses(404)},
    )
    def stream_logs(job_id: str) -> StreamingResponse:
        _info(job_id)  # 存在性检查

        def _gen():
            # 仅按「完整行」（带换行结尾）推送，并全程在字符空间计数——
            # 切勿用 stat().st_size（字节），Windows 文本写入会把 \n 变 \r\n，
            # 字节数 ≠ 字符数，会导致终止条件永不成立而挂到 deadline。
            path = manager.events_path(job_id)
            emitted = 0
            deadline = time.monotonic() + 600  # 兜底，防异常下永久挂起
            while True:
                text = path.read_text(encoding="utf-8") if path.exists() else ""
                complete = text.split("\n")[:-1]  # 末段无换行 → 视为未完成行，暂不推
                while emitted < len(complete):
                    line = complete[emitted].strip()
                    emitted += 1
                    if line:
                        yield f"data: {line}\n\n"
                info = manager.get(job_id)
                terminal = info is not None and info["status"] in _TERMINAL
                if terminal and emitted >= len(complete):
                    final = json.dumps(
                        {"event": "stream_end", "status": info["status"]},
                        ensure_ascii=False,
                    )
                    yield f"data: {final}\n\n"
                    return
                if time.monotonic() > deadline:
                    yield 'data: {"event": "stream_timeout"}\n\n'
                    return
                time.sleep(0.05)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app
