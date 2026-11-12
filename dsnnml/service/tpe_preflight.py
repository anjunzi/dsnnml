"""Sanitized configuration preflight contract, not a public submission route."""

import copy

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
from dsnnml.service.tpe_admission import preview
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_data_preview import TPEPreviewBusy, TPEPreviewTimeout, inspect_isolated
from dsnnml.service.tpe_manager import TPERuntimeUnavailable
from dsnnml.service.tpe_schemas import CNNTPEParameters, TPEConfigurationPreview, TPEDataPreview

_ERRORS = {
    "TPE_CONFIGURATION_INVALID": (422, "TPE订单配置不符合当前合同，请核对参数、架构与预算。"),
    "TPE_RUNTIME_UNAVAILABLE": (503, "当前算法服务运行环境不满足TPE要求，请联系算法服务维护者。"),
    "TPE_PREFLIGHT_FAILED": (500, "TPE配置预检未能完成，请联系算法服务维护者检查服务日志。"),
    "TPE_DATA_PREVIEW_BUSY": (409, "本机数据预检正在进行，请稍后重试；未登记训练任务。"),
    "TPE_DATA_PREVIEW_TIMEOUT": (504, "数据预检超时，已确认本次预检进程停止；未授予执行许可。"),
    "TPE_DATA_PREVIEW_CANCELED": (409, "数据预检已取消；未授予执行许可。"),
    "TPE_PREVIEW_OWNERSHIP_UNKNOWN": (503, "预检进程停止状态未获确认，需维护者协调；请勿自动重试。"),
    "TPE_DATA_PREVIEW_REJECTED": (422, "数据或预检结果未通过校验；未授予执行许可。"),
    "TPE_DATA_ACCESS_DENIED": (403, "数据来源不在服务维护者允许的本地目录内，或不满足访问约束。"),
}


class TPEPreflightError(ValueError):
    """Stable suggested HTTP mapping; raw cause is for server diagnostics only."""

    def __init__(self, code):
        self.code = code
        self.status_code, message = _ERRORS[code]
        super().__init__(message)

    def public_detail(self):
        return {"code": self.code, "message": str(self)}


def configuration_preflight(manager, order):
    """Validate the actual order without reserving, reading data or dispatching."""
    try:
        CNNTPEParameters.model_validate(order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"])
        report = preview(manager, order)
    except TPERuntimeUnavailable as exc:
        raise TPEPreflightError("TPE_RUNTIME_UNAVAILABLE") from exc
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise TPEPreflightError("TPE_CONFIGURATION_INVALID") from exc
    except Exception as exc:
        raise TPEPreflightError("TPE_PREFLIGHT_FAILED") from exc

    try:
        return TPEConfigurationPreview.model_validate(report).model_dump()
    except Exception as exc:
        # An inconsistent internal result is never reported as invalid input.
        raise TPEPreflightError("TPE_PREFLIGHT_FAILED") from exc


def data_preflight(manager, order, *, timeout_seconds=30, cancellation_token=None, allowed_roots=None):
    """Return a sanitized observation only after proved owned-process exit."""
    owned = copy.deepcopy(order)
    configuration = configuration_preflight(manager, owned)
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 45:
        raise TPEPreflightError("TPE_CONFIGURATION_INVALID")
    try:
        report = inspect_isolated(manager, owned, timeout_seconds=timeout_seconds,
                                  cancellation_token=cancellation_token, allowed_roots=allowed_roots)
    except TPEDataAccessDenied as exc:
        raise TPEPreflightError("TPE_DATA_ACCESS_DENIED") from exc
    except TPERuntimeUnavailable as exc:
        raise TPEPreflightError("TPE_RUNTIME_UNAVAILABLE") from exc
    except TPEPreviewBusy as exc:
        raise TPEPreflightError("TPE_DATA_PREVIEW_BUSY") from exc
    except PreviewOwnershipUnknown as exc:
        raise TPEPreflightError("TPE_PREVIEW_OWNERSHIP_UNKNOWN") from exc
    except CancellationRequested as exc:
        raise TPEPreflightError("TPE_DATA_PREVIEW_CANCELED") from exc
    except TPEPreviewTimeout as exc:
        raise TPEPreflightError("TPE_DATA_PREVIEW_TIMEOUT") from exc
    except ValueError as exc:
        raise TPEPreflightError("TPE_DATA_PREVIEW_REJECTED") from exc
    except Exception as exc:
        raise TPEPreflightError("TPE_PREFLIGHT_FAILED") from exc
    try:
        stopped = report["process_observation"]
        tree = stopped["tree"]
        if (stopped["timed_out"] is not False or stopped.get("canceled", False) is not False
                or type(tree["active_processes"]) is not int or tree["active_processes"] != 0
                or type(tree["exitcode"]) is not int or tree["exitcode"] != 0):
            raise ValueError("invalid stopped preview observation")
        if any(report[key] != configuration[key] for key in
               ("contract", "configuration_valid", "runtime_versions", "order_fingerprint", "dispatch_authorized")):
            raise ValueError("configuration changed during data preview")
        public = {key: value for key, value in report.items() if key != "process_observation"}
        return TPEDataPreview.model_validate({**public, "process_stopped": True}).model_dump()
    except Exception as exc:
        raise TPEPreflightError("TPE_PREFLIGHT_FAILED") from exc
