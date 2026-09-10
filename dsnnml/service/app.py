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
from dsnnml.service.runner import _ALLOWED_OVERRIDES, JobRunner
from dsnnml.service.schemas import (
    AcceptanceMetricCatalog,
    ApiErrorResponse,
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
    JobRef,
    JobRetryRef,
    JobRetryRequest,
    JobSubmit,
    ModelGraphValidationRequest,
    ModelGraphValidationResult,
    ProductionOrderList,
    ProductionOrderRef,
    ProductionOrderSubmit,
)

_TERMINAL = {
    JobStatus.SUCCEEDED,
    JobStatus.FAILED,
    JobStatus.CANCELED,
}


def _error_responses(*status_codes: int) -> Dict[int, Dict[str, Any]]:
    descriptions = {
        400: "请求参数或兼容配置不可用",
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
    shared_defaults_path: str | Path | None = None,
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
        shared_defaults_path=shared_defaults_path,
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
            content={"detail": exc.detail, "error": error},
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
                "detail": [
                    {key: item[key] for key in ("loc", "msg", "type") if key in item}
                    for item in exc.errors()
                ],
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

        try:
            graph = ModelGraph.from_dict(body.graph)
            plan = ExecutionPlanner.build(graph)
        except (GraphValidationError, KeyError, TypeError, ValueError) as exc:
            errors = getattr(exc, "issues", None) or [str(exc)]
            return ModelGraphValidationResult(
                valid=False,
                errors=errors,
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
                readiness_errors=[str(exc)],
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
            requires_legacy_config=profile.requires_legacy_config,
            delivery_capability=delivery_capability_for_profile(profile).to_dict(),
        )

    @app.post(
        "/jobs",
        response_model=JobRef,
        status_code=202,
        responses=_error_responses(400, 409, 422),
    )
    def submit_job(body: JobSubmit) -> JobRef:
        unknown = set(body.overrides) - _ALLOWED_OVERRIDES
        if unknown:
            message = (
                f"未知的 overrides 字段: {sorted(unknown)}；允许: {sorted(_ALLOWED_OVERRIDES)}"
            )
            raise ApiHTTPException(
                400,
                "INVALID_OVERRIDE",
                message,
                field="overrides",
                suggestion="请删除未知字段或从能力 Schema 选择可覆写参数。",
                details={
                    "unknown": sorted(unknown),
                    "allowed": sorted(_ALLOWED_OVERRIDES),
                },
            )
        device = _resolve_device(body.device)
        try:
            info = manager.submit(
                config_path=body.config_path,
                device=device,
                shared_defaults_path=body.shared_defaults_path,
                job_id=body.job_id,
                overrides=body.overrides,
            )
        except FileNotFoundError as exc:
            raise ApiHTTPException(
                400,
                "CONFIG_NOT_FOUND",
                str(exc),
                field="config_path",
                suggestion="请确认配置文件已经由后端登记且路径可访问。",
            ) from exc
        except OrderConflictError as exc:
            raise ApiHTTPException(
                409,
                "JOB_CONFLICT",
                str(exc),
                field="job_id",
                suggestion="请使用新的任务标识，或查询原任务。",
            ) from exc
        return JobRef(job_id=info["job_id"], status=info["status"])

    @app.post(
        "/production-orders",
        response_model=ProductionOrderRef,
        status_code=202,
        responses=_error_responses(400, 409, 422),
    )
    def submit_production_order(body: ProductionOrderSubmit) -> ProductionOrderRef:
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

        unknown = set(body.overrides) - _ALLOWED_OVERRIDES
        if unknown:
            message = f"unknown overrides: {sorted(unknown)}"
            raise ApiHTTPException(
                400,
                "INVALID_OVERRIDE",
                message,
                field="overrides",
                suggestion="请删除未知字段或从能力 Schema 选择可覆写参数。",
                details={
                    "unknown": sorted(unknown),
                    "allowed": sorted(_ALLOWED_OVERRIDES),
                },
            )
        order_id = body.order_id or f"po-{uuid.uuid4().hex[:12]}"
        raw_acceptance = body.acceptance_criteria
        if isinstance(raw_acceptance, list):
            raw_acceptance = [item.model_dump(mode="json") for item in raw_acceptance]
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
            if profile.requires_legacy_config and not str(body.config_path or "").strip():
                raise ApiHTTPException(
                    422,
                    "EXECUTION_CONFIG_REQUIRED",
                    (
                        "当前生产形状仍需要 config_path 兼容配置；"
                        "独立降维/ROM/RBF 和固定 FieldSurrogate 可省略"
                    ),
                    field="config_path",
                    suggestion=(
                        "请由平台后端提供算法服务可访问的配置快照，或改用已经图原生化的生产形状。"
                    ),
                    details={"execution_shape": profile.shape.value},
                )
            if profile.shape.value in {"anomaly_detection", "grid_regression", "same_grid_temporal_v1", "joint_temporal_v1", "sac_simulation_v1"} and body.overrides:
                component_name = profile.graph.nodes[0].component
                node_id = profile.graph.nodes[0].node_id
                raise ApiHTTPException(
                    422,
                    "INVALID_OVERRIDE",
                    f"{component_name} 训练参数必须写入配方快照，不支持临时 overrides。",
                    field="overrides",
                    suggestion=f"请将训练参数写入 {node_id} 节点的 parameters 后重新提交。",
                    details={"execution_shape": profile.shape.value},
                )
            delivery_capability = delivery_capability_for_profile(profile)
            requested_delivery_format = validate_delivery_request(
                delivery_capability,
                body.requested_delivery_format,
                body.overrides,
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
            info, persisted_order_id, replayed = manager.submit_production_order(
                order=order_snapshot,
                config_path=body.config_path,
                device=device,
                shared_defaults_path=body.shared_defaults_path,
                overrides=body.overrides,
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
                "CONFIG_NOT_FOUND",
                str(exc),
                field="config_path",
                suggestion="请确认配置文件已经由后端登记且路径可访问。",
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
                legacy_detail=errors,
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
                field="config_path",
                suggestion="请恢复原运行引用的配置快照后重试。",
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

    @app.post("/jobs/{job_id}/candidates", response_model=ProductionOrderRef, status_code=202,
              responses=_error_responses(404, 409, 422))
    def create_incremental_candidate(job_id: str, body: IncrementalCandidateSubmit) -> ProductionOrderRef:
        """从已成功普通 CNN 模型创建独立增量候选；不修改父 Run、不执行发布。"""
        import copy
        import hashlib

        parent = _info(job_id)
        if parent["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(409, "PARENT_NOT_SUCCEEDED", "Candidate parent must be succeeded", field="job_id")
        order_path = manager.order_path(job_id)
        if not order_path.is_file():
            raise ApiHTTPException(422, "CANDIDATE_PARENT_UNSUPPORTED", "Parent must have a production order", field="job_id")
        order = json.loads(order_path.read_text(encoding="utf-8"))
        recipe = copy.deepcopy(order["recipe_snapshot"])
        if len(recipe["nodes"]) != 1 or recipe["nodes"][0]["component"] != "CNNFieldEncoder":
            raise ApiHTTPException(422, "CANDIDATE_PARENT_UNSUPPORTED", "Initial candidate API supports standalone CNN only", field="job_id")
        node = recipe["nodes"][0]
        if "hpo" in node["parameters"]:
            raise ApiHTTPException(422, "CANDIDATE_PARENT_UNSUPPORTED", "HPO parents require an explicit selected-model recipe; not supported yet", field="job_id")
        checkpoint = order_path.parent / "cnn/cnn_field.pt"
        model = manager.model_path(job_id)
        if not checkpoint.is_file() or not model.is_file():
            raise ApiHTTPException(409, "PARENT_ARTIFACT_MISSING", "Parent CNN snapshot and ONNX are required", field="job_id")
        for path in (checkpoint, model):
            if path.resolve() != path.absolute() or path.stat().st_size > 128 * 1024 * 1024:
                raise ApiHTTPException(409, "PARENT_ARTIFACT_INVALID", "Parent artifacts must be bounded service-owned files", field="job_id")
        node["parameters"].update(epochs=body.epochs, batch_size=body.batch_size, lr=body.lr, seed=body.seed,
            incremental={"parent_job_id": job_id, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "reason": body.reason})
        if body.assessment is not None:
            node["parameters"]["incremental"]["assessment"] = body.assessment.model_dump()
        return submit_production_order(ProductionOrderSubmit(name="Incremental candidate of " + job_id,
            recipe_snapshot=recipe, data_bindings={node["node_id"] + ".training_data": body.artifact},
            device=body.device or parent.get("device", "cpu"), requested_delivery_format="onnx",
            idempotency_key=body.idempotency_key))

    @app.get("/jobs/{job_id}/fmu", responses=_error_responses(404, 409))
    def get_fmu(job_id: str) -> FileResponse:
        """下载显式请求并通过原生加载/步进校验的 FMI 2.0 CS 包；宿主须安装运行依赖。"""
        info = _info(job_id)
        if info["status"] != JobStatus.SUCCEEDED:
            raise ApiHTTPException(409, "JOB_ARTIFACTS_UNAVAILABLE", "FMU requires a succeeded job", field="job_id")
        path = manager.card_path(job_id).parent / "fmu/model.fmu"
        if not path.is_file():
            raise ApiHTTPException(404, "FMU_ARTIFACT_NOT_READY", "No verified FMU was requested or generated", field="job_id")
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
