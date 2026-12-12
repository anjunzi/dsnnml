"""Lean spawned callback: alter JSON whitespace, never numerical observations."""

import json
from unittest.mock import patch


def encoded_decoder(context):
    """Only JSON whitespace changes; PID, authority and numerical readers stay real."""
    import onnx  # noqa: F401 -- native import order; isort: skip

    from dsnnml.service.pod_projection_worker import _SLOT
    from dsnnml.service.temporal_field_execution import execute_temporal_node

    _, branch, direction, encoding, size = context.runtime.run_id.split("-")
    size = int(size)
    operation = "temporal_" + ("ready" if branch == "ready" else "lineage") + "_inspection"
    report_keys = ({"request_sha256", "pod_stage", "recovery_authorized"} if branch == "ready"
                   else {"request_sha256", "observation"})
    original, observations = json.dumps, []

    def encoded(value, *args, **kwargs):
        text = original(value, *args, **kwargs)
        # Canonical identity/digest serialization is deliberately not modified.
        if (type(value) is not dict or kwargs.get("ensure_ascii") is not False
                or kwargs.get("allow_nan") is not False):
            return text
        target = (set(value) == {"operation", "body"} and value["operation"] == operation
                  if direction == "request" else set(value) == report_keys)
        if not target:
            return text
        assert ("时序" in text) == (encoding == "zh")
        byte_length = len(text.encode("utf-8"))
        assert byte_length < size
        padded = text + " " * (size - byte_length)
        assert len(padded.encode("utf-8")) == size
        assert json.loads(padded) == value
        observations.append({"bytes": size, "characters": len(padded), "same_value": True,
                             "contains_chinese": "时序" in padded})
        return padded

    try:
        with patch.object(json, "dumps", encoded):
            return execute_temporal_node(context)
    finally:
        released = _SLOT.acquire(blocking=False)
        if released:
            _SLOT.release()
        context.runtime.workspace_path("message-limit-observation.json").write_text(
            original({"messages": observations, "slot_released": released}), encoding="utf-8")
