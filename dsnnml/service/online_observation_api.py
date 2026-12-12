"""Read-only supplied-observation HTTP; not online training admission."""
import typing as _typing
from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import Field, field_validator

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.online_drift_schemas import ParentCNNDriftRequest
from dsnnml.service.online_source_schemas import (
    OnlineCNNInputMetadata as OnlineCNNInputMetadata,
)
from dsnnml.service.online_source_schemas import (
    OnlineCNNInputReference as OnlineCNNInputReference,
)
from dsnnml.service.online_source_schemas import (
    OnlineCoordinate as OnlineCoordinate,
)
from dsnnml.service.online_source_schemas import (
    OnlineIdentity as OnlineIdentity,
)
from dsnnml.service.online_source_schemas import (
    OnlineLocalReference as OnlineLocalReference,
)
from dsnnml.service.online_source_schemas import (
    OnlineStrictModel as OnlineStrictModel,
)
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError, observe_isolated
from dsnnml.service.schemas import ApiErrorResponse, IncrementalCandidateSubmit


class OnlineModelMetadata(OnlineStrictModel):
    contract_id: Literal["online-model-reference-v1"] = Field(..., description="仅绑定模型字节身份的合同")
    coordinate_frame: str = Field(..., min_length=1, max_length=128, description="坐标系或测量位置标识")
    outputs: _typing.List[OnlineCoordinate] = Field(..., min_length=1, max_length=512, description="有序输出名称和单位声明，不是从模型解析获得")


class OnlineWindowMetadata(OnlineStrictModel):
    window_id: str = Field(..., min_length=1, max_length=128, description="观测窗口标识，不代表已认证的新样本")
    sample_ids: _typing.List[str] = Field(..., min_length=1, max_length=10000, description="唯一有序样本ID，每项1至128字符；标签必须完全同序")
    outputs: _typing.List[OnlineCoordinate] = Field(..., min_length=1, max_length=512, description="与模型声明一致的输出顺序与单位")
    coordinate_frame: str = Field(..., min_length=1, max_length=128, description="与模型声明相同的坐标系")
    time_origin: str = Field(..., min_length=1, max_length=128, description="显式UTC时区的ISO时间原点，如2026-10-01T00:00:00Z")
    time_unit: Literal["s"] = Field(..., description="times_seconds的单位固定为秒，相对time_origin")


class OnlineScaleReference(OnlineStrictModel):
    reference_id: str = Field(..., min_length=1, max_length=128, description="固定误差尺度的规范或校准记录标识，仅声明不认证")
    version: str = Field(..., min_length=1, max_length=128, description="尺度来源版本，不从当前窗口拟合")


class OnlineObservationMetadata(OnlineWindowMetadata):
    contract_id: Literal["online-observation-window-v1"] = Field(..., description="外供预测观测窗口合同")
    model: OnlineIdentity = Field(..., description="产生预测时声明使用的模型身份；本接口不验证模型执行")
    scale_reference: OnlineScaleReference = Field(..., description="误差尺度的来源声明")


class OnlineLabelMetadata(OnlineWindowMetadata):
    contract_id: Literal["online-label-window-v1"] = Field(..., description="逐行对齐的观测标签合同")
    label_source: str = Field(..., min_length=1, max_length=128, description="标签测量或审核来源声明，不证明真实性")




class OnlineModelReference(OnlineLocalReference):
    kind: Literal["model"] = Field(..., description="来源类型固定model")
    format: Literal["onnx"] = Field(..., description="声明ONNX，最多128MiB；只核对摘要，不解析或执行模型")
    metadata: OnlineModelMetadata = Field(..., description="模型物理输出与坐标声明")


class OnlineObservationReference(OnlineLocalReference):
    kind: Literal["dataset"] = Field(..., description="观测来源类型固定dataset")
    format: Literal["npz"] = Field(..., description="未压缩NPZ，最多16MiB，包含predictions[N,K]、times_seconds[N]、error_scales[K]")
    metadata: OnlineObservationMetadata = Field(..., description="模型身份、样本/时间/物理轴和尺度声明")


class OnlineLabelReference(OnlineLocalReference):
    kind: Literal["dataset"] = Field(..., description="标签来源类型固定dataset")
    format: Literal["npz"] = Field(..., description="未压缩NPZ，最多16MiB，包含targets[N,K]和times_seconds[N]，不插值或广播")
    metadata: OnlineLabelMetadata = Field(..., description="与观测完全一致的样本/时间/物理轴及标签来源声明")


class OnlineTriggerPolicy(OnlineStrictModel):
    point_err_thresh: float = Field(.05, ge=0, allow_inf_nan=False, description="最大点误差阈值，0.05为声明尺度的5%，不是除以标签的相对误差")
    mean_err_thresh: float = Field(.02, ge=0, allow_inf_nan=False, description="最大逐输出平均误差阈值，0.02为声明尺度的2%")
    batch_interval_h: float = Field(100., ge=0, allow_inf_nan=False, description="建议批量更新所需的最小声明运行小时")
    retrain_interval_h: float = Field(500., ge=0, allow_inf_nan=False, description="保留的重训策略阈值；本单窗口入口不评估趋势、不建议全量重训")
    batch_min_samples: int = Field(100, strict=True, ge=1, description="批量建议所需标签样本数；本接口不认证样本全新")
    retrain_min_samples: int = Field(1000, strict=True, ge=1, description="保留的全量重训样本阈值，本入口不执行")
    expand_min_samples: int = Field(500, strict=True, ge=1, description="保留的工况扩展样本阈值，本入口不评估输入漂移")

    @field_validator("*", mode="before")
    @classmethod
    def numeric_only(cls, value):
        if type(value) not in (int, float):
            raise ValueError("策略值必须为数值，不接受布尔或字符串")
        return value


class OnlineObservationRequest(OnlineStrictModel):
    model: OnlineModelReference = Field(..., description="只校验版本/摘要的模型来源，不调用推理")
    observations: OnlineObservationReference = Field(..., description="外部提供的预测窗口，不是训练数据")
    labels: _typing.Union[OnlineLabelReference, None] = Field(None, description="可省略或null；无标签时报告awaiting_labels，不判为正常")
    runtime_hours: float = Field(..., ge=0, allow_inf_nan=False, description="外部声明的运行小时，必须有限非负；本接口不认证运行时长")
    policy: OnlineTriggerPolicy = Field(default_factory=OnlineTriggerPolicy, description="建议策略，不授权训练；默认阈值仅作为已有策略起点")

    @field_validator("runtime_hours", mode="before")
    @classmethod
    def numeric_runtime(cls, value):
        if type(value) not in (int, float):
            raise ValueError("运行小时必须为数值，不接受布尔或字符串")
        return value


class OnlineObservationResponse(OnlineStrictModel):
    report: _typing.Dict[str, Any] = Field(..., description="完整观测报告；普通入口合同为online-supplied-observation-assessment-v1，父Run入口为online-parent-bound-observation-assessment-v1并附parent_binding。含指标、来源、策略、摘要及证据边界；source_binding_verified仅指字节/声明一致，execution_authorized恒false。")






class OnlineCandidateReviewRequest(OnlineStrictModel):
    input_drift: _typing.Union[ParentCNNDriftRequest, None] = Field(None, description="可选父绑定漂移证据；当前窗口及inputs必须与本次观测完全一致，不自动授权训练")
    observation: OnlineObservationRequest = Field(..., description="重新读取并评估的观测请求，不接受已有报告作为许可")
    candidate: IncrementalCandidateSubmit = Field(..., description="拟提交的CPU CNN候选请求，必须带旧/新评估及三份样本清单；本接口不提交训练")
    observation_namespace: str = Field(..., min_length=1, max_length=128, description="声明观测sample_ids与候选清单共用的namespace；不证明输入/标签数值相同")
    cnn_inputs: _typing.Union[OnlineCNNInputReference, None] = Field(None, description="数值映射所需固定CNN输入窗口；缺失可只读审查，但不能从审查绑定入口提交候选")


class OnlineCandidateAdmissionRequest(OnlineStrictModel):
    review: OnlineCandidateReviewRequest = Field(..., description="与已审查内容一致的完整请求；candidate.idempotency_key必须非空")
    expected_review_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="调用方确认的review_identity_sha256；受理时重新审查，变化则拒绝")
    acknowledge_unverified_provenance: bool = Field(..., strict=True, description="必须显式true：已知清单/数值复算不认证真实来源、真实标签或物理单位；不是算法发布批准")

    @field_validator("acknowledge_unverified_provenance")
    @classmethod
    def acknowledgement_required(cls, value):
        if value is not True:
            raise ValueError("必须明确确认尚未验证的来源边界")
        return value


router = APIRouter(prefix="/online-observations", tags=["在线观测只读评估"],
    responses={422: {"model": ApiErrorResponse}, 503: {"model": ApiErrorResponse}, 504: {"model": ApiErrorResponse}})


@router.post("/evaluate", response_model=OnlineObservationResponse, summary="核对外供预测来源并评估标签误差",
    description="同步CPU隔离评估，与POD共享单应用进程单槽、30秒；请求/报告各2MiB。无推理/训练/登记/订单/Run，不验证ONNX有效性或预测出处；外部接入层负责来源访问授权。缺标签不是正常，建议不是执行许可。")
def evaluate(body: OnlineObservationRequest):
    try:
        return {"report": observe_isolated(body.model_dump())}
    except ProjectionEvaluationError as exc:
        status = {"ONLINE_OBSERVATION_BUSY": 503, "ONLINE_OBSERVATION_TIMEOUT": 504}.get(exc.code, 422)
        description = {503: "受控CPU评估槽忙，请稍后重试。", 504: "在线观测只读评估超过30秒限制。",
                       422: "在线观测来源、声明、数值或报告未通过校验。"}[status]
        raise ApiHTTPException(status, exc.code, description, retryable=status == 503) from exc


@router.get("/contracts", response_model=_typing.Dict[str, Any], summary="查询在线观测专用文件合同与边界",
    description="与实际NPZ读取器共享数组/预算规则，仅只读外供预测评估；不是通用datasets/validate或生产订单准入。")
def contracts():
    from dsnnml.service.online_observation_contracts import observation_contract_catalog

    return observation_contract_catalog()


@router.post("/parents/{job_id}/evaluate", response_model=OnlineObservationResponse,
    summary="绑定服务内成功父Run并只读评估观测",
    description="复用候选父来源检查，评估前后复核Run/配方/原生快照/ONNX字节；外供模型副本必须同摘要。不证明预测执行或候选准入，不创建任务、不训练。",
    responses={404: {"model": ApiErrorResponse}, 409: {"model": ApiErrorResponse}})
def evaluate_parent(job_id: str, body: OnlineObservationRequest, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.online_parent_observation import assess_parent_observations

    try:
        return {"report": assess_parent_observations(request.app.state.manager, job_id, body.model_dump())}
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
    except ProjectionEvaluationError as exc:
        status = {"ONLINE_OBSERVATION_BUSY": 503, "ONLINE_OBSERVATION_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, "绑定父任务的在线观测评估未完成。", retryable=status == 503) from exc


@router.post("/parents/{job_id}/candidate-review", response_model=_typing.Dict[str, Any],
    summary="只读汇总CNN在线候选与直接父历史声明",
    description="复用父观测评估和候选文件预检；核对不可变父订单与样本声明，不认证真实来源/数值映射/完整祖先历史，不创建训练任务。",
    responses={404: {"model": ApiErrorResponse}, 409: {"model": ApiErrorResponse}})
def candidate_review(job_id: str, body: OnlineCandidateReviewRequest, request: Request):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.online_candidate_review import review_candidate

    try:
        return review_candidate(request.app.state.manager, job_id, body.model_dump())
    except CandidateParentError as exc:
        raise ApiHTTPException(exc.http_status, exc.code, exc.message_zh) from exc
    except ProjectionEvaluationError as exc:
        status = {"ONLINE_OBSERVATION_BUSY": 503, "ONLINE_OBSERVATION_TIMEOUT": 504,
                  "ONLINE_CNN_MAPPING_BUSY": 503, "ONLINE_CNN_MAPPING_TIMEOUT": 504,
                  "ONLINE_CNN_DRIFT_BUSY": 503, "ONLINE_CNN_DRIFT_TIMEOUT": 504}.get(exc.code, 422)
        raise ApiHTTPException(status, exc.code, "候选观测评估未完成。", retryable=status == 503) from exc
