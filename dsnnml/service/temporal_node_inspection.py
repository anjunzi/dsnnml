"""Bounded ancestry inspection inside an already enrolled CPU decoder process.

Callers must first verify the active node PID, Run, request and launch identity.
Owner-side admission and training checks retain the isolated worker path.
No numerical result or source bytes are cached across these calls.
"""

import json


def inspect_ancestors(context, body, *, ready=False):
    from dsnnml.service.pod_projection_worker import (
        _SLOT,
        MAX_JSON_BYTES,
        ProjectionEvaluationError,
    )
    from dsnnml.service.temporal_field_execution import _cancel

    if ready:
        from dsnnml.service.temporal_ready_observation import inspect_worker as inspect
        from dsnnml.service.temporal_ready_observation import verify_report as verify
    else:
        from dsnnml.service.temporal_lineage_validation import inspect_lineage_worker as inspect
        from dsnnml.service.temporal_lineage_validation import verify_lineage_report as verify

    operation = "temporal_ready_inspection" if ready else "temporal_lineage_inspection"
    if not _SLOT.acquire(blocking=False):
        raise ProjectionEvaluationError(operation.upper() + "_BUSY", "已有受控CPU核验运行。")
    try:
        _cancel(context, "temporal_delivery_ancestor_inspection")
        raw = json.dumps({"operation": operation, "body": body},
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("temporal delivery ancestor request exceeds budget")
        clean_body = json.loads(raw)["body"]
        report = inspect(clean_body)
        encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_JSON_BYTES:
            raise ValueError("temporal delivery ancestor report exceeds budget")
        report = verify(clean_body, json.loads(encoded))
        _cancel(context, "temporal_delivery_ancestor_inspected")
        return report
    finally:
        _SLOT.release()
