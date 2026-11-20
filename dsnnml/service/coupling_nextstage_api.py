"""Surface operators and operator-registered steady solver groups.

Public requests cannot contain endpoints, credentials, executable commands or a
new model graph.  The owning service injects a trusted CouplingRuntime.
"""
from typing import Union

from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from dsnnml.coupling.boundary_operators import (
    reconstruct_mass_flow_inlet,
    reconstruct_pressure_outlet,
)
from dsnnml.coupling.rom_decision import ROMDecisionError, assess_rom_replacement
from dsnnml.coupling.surface_operators import (
    CouplingOperatorError,
    surface_average,
    surface_integral,
    surface_summary,
)
from dsnnml.service.coupling_nextstage_schemas import (
    MassFlowBoundaryRequest,
    PressureBoundaryRequest,
    ROMAssessmentRequest,
    SolverGroupRequest,
    SurfaceAverageRequest,
    SurfaceIntegralRequest,
    SurfaceSummaryRequest,
)

router = APIRouter(prefix="/coupling", tags=["高空稳态耦合"])


def _error(status, code, message, field=None):
    location = {"field": field} if field else {}
    return JSONResponse(status_code=status, content={"error": {
        "code": code, "message": message, "location": location,
        "suggestion": "核对接口合同及接入证据后重试；未知运行状态不得自动重算。",
        "retryable": False, "details": {},
    }})


def _execute(operation, body, *, drop_mode=False):
    data = body.model_dump()
    if drop_mode:
        data.pop("mode", None)
    try:
        return operation(**data)
    except CouplingOperatorError as exc:
        return _error(422, exc.code, str(exc), exc.field)
    except ROMDecisionError as exc:
        return _error(422, "ROM_EVIDENCE_INVALID", str(exc))
    except ArithmeticError:
        return _error(422, "COUPLING_NUMERICAL_FAILURE", "数值溢出或非有限结果；结果不可用于下游。")


@router.get("/capabilities")
def capabilities(request: Request):
    runtime = getattr(request.app.state, "coupling_runtime", None)
    return {"schema_version": "1.0", "operators": ["SurfaceIntegral", "SurfaceAverage",
            "SurfaceSummary", "MassFlowInletReconstruction", "PressureOutletReconstruction"],
            "solver_modes": ["steady_serial_fixed", "steady_serial_aitken"],
            "registered_groups": runtime.list_groups() if runtime else [],
            "runtime_configured": runtime is not None,
            "real_model_connection_verified": None,
            "real_model_status_source": "per-group preflight and run evidence",
            "transient_cosimulation": False, "automatic_rom_replacement": False,
            "normal_convention": "outward", "units": "SI", "max_surface_faces": 4096}


@router.post("/surface-integral", summary="截面面积积分或法向通量积分")
def integral(body: SurfaceIntegralRequest):
    return _execute(surface_integral, body)


@router.post("/surface-average", summary="显式面积/质量加权平均；零净流量不定义均值")
def average(body: SurfaceAverageRequest):
    return _execute(surface_average, body)


@router.post("/surface-summary", summary="汇总截面质量流量、总焓流及显式压力平均")
def summary(body: SurfaceSummaryRequest):
    return _execute(surface_summary, body)


@router.post("/boundary-reconstruct", summary="受约束入口重构或压力出口边界")
def boundary(body: Union[MassFlowBoundaryRequest, PressureBoundaryRequest]):
    fn = reconstruct_mass_flow_inlet if body.mode == "mass_flow_inlet" else reconstruct_pressure_outlet
    return _execute(fn, body, drop_mode=True)


@router.get("/solver-groups/{group_id}/preflight", summary="只读检查已注册模型的协议与固定身份")
def group_preflight(group_id: str, request: Request):
    runtime = getattr(request.app.state, "coupling_runtime", None)
    if runtime is None:
        return _error(503, "COUPLING_RUNTIME_NOT_CONFIGURED", "尚未配置受控高维模型和耦合求解组。")
    try:
        return runtime.preflight(group_id)
    except KeyError:
        return _error(404, "COUPLING_GROUP_NOT_FOUND", "求解组未注册。", "group_id")
    except RuntimeError as exc:
        return _error(getattr(exc, "http_status", 409), getattr(exc, "code", "COUPLING_PREFLIGHT_FAILED"), str(exc))


@router.post("/solver-groups/{group_id}/solve", summary="有界同步稳态求解；使用幂等键防重复执行")
def solve(group_id: str, body: SolverGroupRequest, request: Request):
    runtime = getattr(request.app.state, "coupling_runtime", None)
    if runtime is None:
        return _error(503, "COUPLING_RUNTIME_NOT_CONFIGURED", "尚未配置受控高维模型和耦合求解组。")
    from dsnnml.coupling.runtime import CouplingRuntimeError

    try:
        return runtime.solve(group_id, body.initial_state, body.idempotency_key)
    except KeyError:
        return _error(404, "COUPLING_GROUP_NOT_FOUND", "求解组未注册。", "group_id")
    except CouplingRuntimeError as exc:
        return _error(exc.http_status, exc.code, str(exc))
    except ValueError as exc:
        return _error(422, "COUPLING_GROUP_INPUT_INVALID", str(exc), "initial_state")


@router.post("/solver-groups/{group_id}/runs", status_code=202,
             summary="异步提交有界耦合运行；同键重放不会再次调用模型")
def submit(group_id: str, body: SolverGroupRequest, request: Request):
    runtime = getattr(request.app.state, "coupling_runtime", None)
    if runtime is None:
        return _error(503, "COUPLING_RUNTIME_NOT_CONFIGURED", "尚未配置受控高维模型和耦合求解组。")
    from dsnnml.coupling.runtime import CouplingRuntimeError
    try:
        return runtime.submit(group_id, body.initial_state, body.idempotency_key)
    except KeyError:
        return _error(404, "COUPLING_GROUP_NOT_FOUND", "求解组未注册。", "group_id")
    except CouplingRuntimeError as exc:
        return _error(exc.http_status, exc.code, str(exc))
    except ValueError as exc:
        return _error(422, "COUPLING_GROUP_INPUT_INVALID", str(exc), "initial_state")


@router.get("/solver-groups/{group_id}/result", summary="按幂等键查询持久运行回执")
def result(group_id: str, request: Request,
           idempotency_key: str = Query(..., min_length=1, max_length=128)):
    runtime = getattr(request.app.state, "coupling_runtime", None)
    if runtime is None:
        return _error(503, "COUPLING_RUNTIME_NOT_CONFIGURED", "尚未配置受控高维模型和耦合求解组。")
    from dsnnml.coupling.runtime import CouplingRuntimeError
    try:
        return runtime.get_result(group_id, idempotency_key)
    except KeyError:
        return _error(404, "COUPLING_GROUP_NOT_FOUND", "求解组未注册。", "group_id")
    except CouplingRuntimeError as exc:
        return _error(exc.http_status, exc.code, str(exc))
    except ValueError as exc:
        return _error(422, "COUPLING_GROUP_INPUT_INVALID", str(exc), "idempotency_key")


@router.post("/rom-assessments", summary="按真实高维成本与独立验证证据提出ROM评审建议")
def rom_assessment(body: ROMAssessmentRequest):
    return _execute(assess_rom_replacement, body)


def create_coupling_app(runtime=None):
    """Small service for integration and contract tests; no training dependency.

    The existing DSNNML application includes the same router.  A production
    platform still supplies authentication and exclusive solver ownership.
    """
    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if runtime is not None:
                runtime.close()

    app = FastAPI(title="DSNNML Steady Coupling", version="1.0", lifespan=lifespan)
    app.state.coupling_runtime = runtime
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _exception):
        return _error(422, "REQUEST_VALIDATION_FAILED", "请求不符合有界字段合同。")

    return app
