"""Pure metadata contract: no numerical model or training."""

from copy import deepcopy

import pytest

from dsnnml.domain.sac_semantics import validate_control_semantics


def declaration():
    return dict(schema_version="1.0", state_variables=[dict(id="position", unit="1"), dict(id="speed", unit="1")],
                action_variables=[dict(id="command", unit="1")], time_step_seconds=.1)


def test_order_units_and_step_are_pinned_without_mutating_input():
    raw = declaration()
    before = deepcopy(raw)
    result = validate_control_semantics(raw, 2, 1)
    assert raw == before and len(result["sha256"]) == 64
    for change in ("order", "unit", "time"):
        edited = deepcopy(raw)
        if change == "order":
            edited["state_variables"].reverse()
        elif change == "unit":
            edited["state_variables"][0]["unit"] = "m"
        else:
            edited["time_step_seconds"] = .2
        assert validate_control_semantics(edited, 2, 1)["sha256"] != result["sha256"]
    assert validate_control_semantics(dict(raw, time_step_seconds=1), 2, 1) == validate_control_semantics(
        dict(raw, time_step_seconds=1.0), 2, 1)


@pytest.mark.parametrize("fault", ["null", "extra", "count", "duplicate", "id", "unit", "surrogate",
                                  "bool", "zero", "negative", "nan", "infinity", "string", "huge"])
def test_invalid_declarations_rejected(fault):
    raw = declaration()
    if fault == "null":
        raw = None
    elif fault == "extra":
        raw["normalization"] = True
    elif fault == "count":
        raw["state_variables"].pop()
    elif fault == "duplicate":
        raw["state_variables"][1]["id"] = "position"
    elif fault == "id":
        raw["state_variables"][0]["id"] = "x\n"
    elif fault in {"unit", "surrogate"}:
        raw["state_variables"][0]["unit"] = " " if fault == "unit" else "\ud800"
    else:
        raw["time_step_seconds"] = {"bool": True, "zero": 0, "negative": -1,
                                    "nan": float("nan"), "infinity": float("inf"), "string": "1", "huge": 10**400}[fault]
    with pytest.raises(ValueError):
        validate_control_semantics(raw, 2, 1)
