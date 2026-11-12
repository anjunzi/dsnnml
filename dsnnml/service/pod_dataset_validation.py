"""Public single-file POD reports; numerical/whole-order qualification is separate."""

import math
import threading
import zipfile

POD_DATASET_CONTRACTS = (
    "pod-continuous-source-v1", "pod-fixed-basis-v1", "pod-projection-trajectory-v1",
    "pod-identification-basis-v1", "pod-identification-trajectory-v1",
)
_SLOT = threading.BoundedSemaphore(1)


def validate_pod_dataset(contract_id, artifact, parameters, report):
    """Fill the existing report without exposing local paths or queuing reads."""
    params = dict(parameters or {})
    period = params.get("sample_period_seconds")
    required = contract_id.endswith("trajectory-v1")
    try:
        if set(params) - {"sample_period_seconds"}:
            raise ValueError("unsupported parameters")
        if required or "sample_period_seconds" in params:
            if isinstance(period, bool) or not isinstance(period, (int, float)):
                raise ValueError("invalid period type")
            period = float(period)
            if not math.isfinite(period) or period <= 0:
                raise ValueError("invalid period value")
    except (TypeError, ValueError, OverflowError):
        report.issue("DATASET_VALIDATION_PARAMETER_INVALID",
                     "POD仅支持sample_period_seconds参数；轨迹必填，须为有限正数秒。",
                     category="training_fit", field_name="parameters")
        return
    if not _SLOT.acquire(blocking=False):
        report.issue("POD_DATASET_VALIDATION_BUSY", "已有POD单文件检查执行中；本次未读取，不排队或自动重试。",
                     field_name="artifact")
        return
    try:
        from dsnnml.service.pod_dataset_inspection import inspect_pod_dataset

        observed = inspect_pod_dataset(contract_id, artifact, sample_period_seconds=period)
        report.artifact_checksum = observed["artifact_checksum"]
        report.observed.update(observed, format="npz", validation_scope="single_file_only",
                               whole_order_admission_verified=False)
        report.warning("POD_WHOLE_ORDER_NOT_VERIFIED",
                       "仅单文件检查通过；跨文件一致性、分组/累计预算、正交/可辨识性和投影包身份仍须专项核验。",
                       field_name="artifact")
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError, EOFError, zipfile.BadZipFile):
        # Never surface the raw exception: it may contain paths or caller data.
        report.issue("POD_DATASET_INVALID",
                     "POD文件的固定引用、摘要、合同、存储预算、尺寸、时间或声明检查未通过。",
                     field_name="artifact")
    finally:
        _SLOT.release()
