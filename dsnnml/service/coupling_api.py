"""HTTP adapter for bounded synchronous coupling operations (no Job/DB writes)."""
from fastapi import APIRouter

from dsnnml.coupling import operations
from dsnnml.service.coupling_schemas import (
    ConservationRequest,
    ConservationResponse,
    RedistributionRequest,
    RedistributionResponse,
    TimeAlignmentRequest,
    TimeAlignmentResponse,
)
from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.schemas import ApiErrorResponse

router = APIRouter(prefix="/coupling", tags=["耦合基础运算"], responses={422: {"model": ApiErrorResponse}})


def _execute(operation, body):
    try:
        return operation(**body.model_dump())
    except operations.CouplingInputError as exc:
        raise ApiHTTPException(
            422, "COUPLING_INPUT_INVALID", str(exc), field=exc.field,
            suggestion="核对单位、数组维度、数值范围和时间窗口后重新提交。",
        ) from exc
    except ArithmeticError as exc:
        raise ApiHTTPException(
            422, "COUPLING_NUMERICAL_FAILURE", str(exc),
            suggestion="检查数据尺度与退化输入；不要继续向下游传递结果。",
        ) from exc


@router.post("/conservation", response_model=ConservationResponse,
             summary="IF-01 界面质量/比焓守恒校正",
             description="同步 CPU 运算，不创建 Job。recompute 表示结果只可用于诊断，平台不得自动推进下游。")
def conserve(body: ConservationRequest):
    return _execute(operations.conserve, body)


@router.post("/redistribute", response_model=RedistributionResponse,
             summary="IF-02 抽气口总流量残差重分配")
def redistribute(body: RedistributionRequest):
    return _execute(operations.redistribute, body)


@router.post("/time-align", response_model=TimeAlignmentResponse,
             summary="多速率 Akima 时间对齐及可选积分守恒校正",
             description="仅完整时间窗口的离线/批量对齐；不保证因果实时性或任意输入无过冲。不创建 Job。")
def time_align(body: TimeAlignmentRequest):
    return _execute(operations.time_align, body)
