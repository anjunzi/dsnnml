# dsnnml/service/app.py
"""
create_app()：薄制御面 FastAPI。路由层只做受理与查询，训练交给 JobManager 后台。

SSE（/jobs/{id}/logs）：追尾 events.jsonl，逐行作为 data: 帧推送，任务到终态后收尾。
后端可据此实时展示训练进度，无需轮询。
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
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
    JobManager,
    JobNotCancelableError,
    JobNotRetryableError,
    JobStatus,
)
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.runner import JobRunner
from dsnnml.service.schemas import (
    AcceptanceMetricCatalog,
    ApiErrorResponse,
    CandidateParentValidation,
    CandidateValidation,
    CheckpointValidation,
    ComponentCatalog,
    ComputeDeviceCatalog,
    DatasetContractCatalog,
    DatasetValidationRequest,
    DatasetValidationResult,
    Health,
    IncrementalCandidateSubmit,
    JobCancelRef,
    JobCancelRequest,
    JobInfo,
    JobList,
    JobRetryRef,
    JobRetryRequest,
    ModelGraphValidationRequest,
    ModelGraphValidationResult,
    ProductionOrderList,
    ProductionOrderRef,
    ProductionOrderSubmit,
    RetrainRequest,
    RetryValidation,
    TrainingCapabilities,
    TrainingParameterCatalog,
)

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
    }
    return {
        status_code: {
            "model": ApiErrorResponse,
            "description": descriptions[status_code],
        }
        for status_code in status_codes
    }


def create_app(
    jobs_dir: str | Path | None = None,
    runner: JobRunner | None = None,
    max_workers: int = 1,
    execution_mode: str = "thread",
    cancel_grace_seconds: float = 30.0,
    run_timeout_seconds: float | None = None,
    compute_devices: ComputeDeviceRuntime | None = None,
    checkpoint_retention_days: int | None = None,
    checkpoint_retention_per_identity: int = 3,
) -> FastAPI:
    """构造服务实例。runner 可注入（测试用快速 fake），jobs_dir 缺省用临时目录。"""
    import tempfile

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
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            manager.shutdown(wait=True)

    app = FastAPI(
        title="DSNNML 训练控制面",
        version=__version__,
        lifespan=lifespan,
        responses=_error_responses(404, 405, 422),
    )
    app.state.manager = manager
    app.include_router(coupling_router)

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

    @app.get("/capabilities/devices", response_model=ComputeDeviceCatalog)
    def list_compute_devices() -> ComputeDeviceCatalog:
        return ComputeDeviceCatalog(**compute_devices.catalog())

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
            graph = ModelGraph.from_dict(body.graph)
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

    @app.post(
        "/production-orders",
        response_model=ProductionOrderRef,
        status_code=202,
        responses=_error_responses(400, 409, 422),
    )
    def submit_production_order(body: ProductionOrderSubmit) -> ProductionOrderRef:
        return _submit_production_order(body)

    def _submit_production_order(body: ProductionOrderSubmit, configuration_source=None) -> ProductionOrderRef:
        from dsnnml.domain.delivery import (
            DeliveryCapabilityError,
            delivery_capability_for_profile,
            validate_delivery_request,
        )
        from dsnnml.domain.execution import (
            GraphExecutionProfile,
            ProductionReadinessError,
        )
        from dsnnml.domain.model_graph import (
            ExecutionPlanner,
            GraphValidationError,
            ModelGraph,
            ProductionOrder,
        )

        order_id = body.order_id or f"po-{uuid.uuid4().hex[:12]}"
        raw_acceptance = [item.model_dump(mode="json") for item in body.acceptance_criteria]
        try:
            graph = ModelGraph.from_dict(body.recipe_snapshot)
            plan = ExecutionPlanner.build(graph)
            profile = GraphExecutionProfile.compile(graph, plan)
            device = _resolve_device(body.device)
            try:
                compute_devices.ensure_execution_shape(device, profile.shape.value)
            except ComputeDeviceError as exc:
                raise ApiHTTPException(
                    422,
                    exc.code,
                    str(exc),
                    field="device",
                    suggestion=(
                        "独立降维/ROM/RBF 拟合使用 cpu；神经网络和场代理训练可使用 cuda:N。"
                    ),
                    details={"requested": exc.requested, **exc.details},
                ) from exc
            delivery_capability = delivery_capability_for_profile(profile)
            requested_delivery_format = validate_delivery_request(
                delivery_capability,
                body.requested_delivery_format,
            )
            variable_units = variable_units_from_bindings(body.data_bindings)
            normalize_acceptance_criteria(
                raw_acceptance,
                variable_units=variable_units,
            )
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
            if configuration_source is not None:
                order_snapshot["configuration_source"] = configuration_source
            info, persisted_order_id, replayed = manager.submit_production_order(
                order=order_snapshot,
                device=device,
                delivery_options=body.delivery_options.model_dump(),
                idempotency_key=body.idempotency_key,
            )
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
        """复制来源配置创建独立 fresh 生产单，不继承来源权重、训练进度或发布状态。"""
        from dsnnml.service.retraining import build_retraining_request

        source = _info(job_id)
        try:
            order = manager.require_order_snapshot(job_id)
            request, provenance = build_retraining_request(source, order, body)
        except FileNotFoundError as exc:
            raise ApiHTTPException(400, "RETRAIN_SNAPSHOT_UNAVAILABLE", "来源生产单快照缺失，无法复制配置。", field="job_id") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiHTTPException(422, "RETRAIN_CONFIGURATION_INVALID", "来源配置或替换字段无法构成有效的新生产单。", field="recipe_snapshot") from exc
        return _submit_production_order(request, provenance)

    @app.get("/production-orders", response_model=ProductionOrderList)
    def list_production_orders() -> ProductionOrderList:
        return ProductionOrderList(orders=manager.list_orders())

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
        return result

    @app.get("/jobs", response_model=JobList)
    def list_jobs() -> JobList:
        return JobList(jobs=[JobInfo(**i) for i in manager.list()])

    @app.get(
        "/jobs/{job_id}",
        response_model=JobInfo,
        responses=_error_responses(404),
    )
    def get_job(job_id: str) -> JobInfo:
        return JobInfo(**_info(job_id))

    @app.post(
        "/jobs/{job_id}/cancel",
        response_model=JobCancelRef,
        responses=_error_responses(404, 409, 422),
    )
    def cancel_job(job_id: str, body: JobCancelRequest) -> JobCancelRef:
        _info(job_id)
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
        return JobCancelRef(
            job_id=info["job_id"],
            status=info["status"],
            cancel_reason=info["cancel_reason"],
        )

    @app.get("/jobs/{job_id}/checkpoint-validation", response_model=CheckpointValidation,
             responses=_error_responses(404))
    def validate_checkpoint_files(job_id: str) -> CheckpointValidation:
        """只读核对直接节点检查点文件；不保证断点续训，不修改恢复索引。"""
        _info(job_id)
        return CheckpointValidation(**manager.validate_checkpoint_files(job_id))

    @app.post("/jobs/{job_id}/retry/validate", response_model=RetryValidation,
              responses=_error_responses(404, 422))
    def validate_retry(job_id: str, body: JobRetryRequest) -> RetryValidation:
        """只读重试受理预检；不创建任务，不保证可断点续训。"""
        _info(job_id)
        return RetryValidation(**manager.validate_retry(
            job_id, idempotency_key=body.idempotency_key, reason=body.reason,
        ))

    @app.post(
        "/jobs/{job_id}/retry",
        response_model=JobRetryRef,
        status_code=202,
        responses=_error_responses(400, 404, 409, 422),
    )
    def retry_job(job_id: str, body: JobRetryRequest) -> JobRetryRef:
        _info(job_id)
        try:
            info, replayed = manager.retry(
                job_id,
                idempotency_key=body.idempotency_key,
                reason=body.reason,
            )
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
                "JOB_NOT_RETRYABLE",
                str(exc),
                field="job_id",
                suggestion="仅失败任务可原样重试；成功任务请使用后续调参重训入口。",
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
                suggestion="沿用原请求，或更换新的幂等键。",
            ) from exc
        return JobRetryRef(
            job_id=info["job_id"],
            status=info["status"],
            source_job_id=info["source_job_id"],
            root_job_id=info["root_job_id"],
            attempt=info["attempt"],
            idempotent_replay=replayed,
        )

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
        card = manager.get_card(job_id)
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
        responses=_error_responses(404, 409),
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

        parent = _info(job_id)
        return CandidateParentValidation(**candidate_parent_report(
            parent, manager.order_path(job_id), manager.model_path(job_id),
        ))

    @app.post(
        "/jobs/{job_id}/candidates/validate",
        response_model=CandidateValidation,
        responses=_error_responses(404, 422),
    )
    def validate_incremental_candidate(job_id: str, body: IncrementalCandidateSubmit) -> CandidateValidation:
        """限时子进程预检候选配置、父权重和新数据；不创建任务、不训练。"""
        from dsnnml.service.candidate_validation import candidate_validation_report

        parent = _info(job_id)
        return CandidateValidation(**candidate_validation_report(
            parent, manager.order_path(job_id), manager.model_path(job_id), body.model_dump(),
        ))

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
        from dsnnml.service.candidate_parent import (
            CandidateParentError,
            candidate_recipe,
            inspect_candidate_parent,
        )

        parent = _info(job_id)
        try:
            order, hashes = inspect_candidate_parent(
                parent, manager.order_path(job_id), manager.model_path(job_id),
            )
        except CandidateParentError as exc:
            raise ApiHTTPException(
                exc.http_status, exc.code, exc.message_zh, field="job_id",
            ) from exc
        recipe = candidate_recipe(order, job_id, hashes, body.model_dump())
        node = recipe["nodes"][0]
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

    @app.get("/jobs/{job_id}/fmu", responses=_error_responses(404, 409))
    def get_fmu(job_id: str) -> FileResponse:
        """下载显式请求并通过原生加载/步进校验的 FMI 2.0 CS 包；宿主须安装运行依赖。"""
        info = _info(job_id)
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
        responses=_error_responses(404, 409),
    )
    def get_bundle(job_id: str) -> FileResponse:
        """下载 POD/DMD 或 Krylov/BT 离线交付包；不等同于 ONNX/FMU。"""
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
        responses=_error_responses(404),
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
