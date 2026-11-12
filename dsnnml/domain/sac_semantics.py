"""Ordered control-variable declarations; no unit conversion or safety approval."""

import hashlib
import json
import math
import re


def validate_control_semantics(raw, state_dim, action_dim):
    keys = {"schema_version", "state_variables", "action_variables", "time_step_seconds"}
    if not isinstance(raw, dict) or set(raw) != keys or raw["schema_version"] != "1.0":
        raise ValueError("control_semantics requires exact v1 fields")
    result = {"schema_version": "1.0"}
    for field, size in (("state_variables", state_dim), ("action_variables", action_dim)):
        if type(size) is not int or not 1 <= size <= 16:
            raise ValueError("control_semantics requires 1..16 states/actions")
        rows = raw[field]
        if not isinstance(rows, list) or len(rows) != size:
            raise ValueError("control_semantics variable count differs from matrices")
        seen, values = set(), []
        for item in rows:
            if not isinstance(item, dict) or set(item) != {"id", "unit"}:
                raise ValueError("control variable requires id and unit")
            identifier, unit = item["id"], item["unit"]
            if (not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", identifier)
                    or identifier in seen or not isinstance(unit, str) or not 1 <= len(unit) <= 64
                    or unit != unit.strip() or not unit or any(ord(c) < 32 for c in unit)):
                raise ValueError("invalid or duplicate control variable id/unit")
            seen.add(identifier)
            values.append(dict(id=identifier, unit=unit))
        result[field] = values
    step = raw["time_step_seconds"]
    if type(step) not in (int, float):
        raise ValueError("control time step must be finite and positive")
    try:
        step = float(step)
    except OverflowError as exc:
        raise ValueError("control time step exceeds numeric range") from exc
    if not math.isfinite(step) or step <= 0:
        raise ValueError("control time step must be finite and positive")
    result["time_step_seconds"] = step
    try:
        canonical = json.dumps(result, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("control units require valid UTF-8") from exc
    return dict(definition=result, sha256=hashlib.sha256(canonical).hexdigest())
