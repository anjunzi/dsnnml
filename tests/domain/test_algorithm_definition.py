import copy

import pytest

from dsnnml.domain.algorithm_definition import (
    CONTRACTS,
    algorithm_definition_plan,
    algorithm_definition_schema,
    validate_algorithm_definition,
)

CONFIGS = {
    "PODReducer": {"n_modes": None, "energy_threshold": .99},
    "DMDReducer": {"n_modes": None, "energy_threshold": .99, "dt": 1.0},
    "KrylovReducer": {"order": 2, "expansion_point": 0},
    "BalancedTruncationReducer": {"order": 2},
    "RBFLifter": {"c": None, "ridge": .000001},
}
DIMENSIONS = {
    "PODReducer": {"samples": 6, "features": 4},
    "DMDReducer": {"samples": 6, "features": 4},
    "KrylovReducer": {"states": 4, "inputs": 1, "outputs": 1},
    "BalancedTruncationReducer": {"states": 4, "inputs": 2, "outputs": 2},
    "RBFLifter": {"source_points": 4, "target_points": 8, "coordinate_dim": 2, "fit_samples": 6},
}


def draft(component):
    return {"schema_version": "1.0", "component_id": "custom:example", "component_version": "1",
            "display_name": "配置示例", "base_component": component,
            "configuration": dict(CONFIGS[component], contract=CONTRACTS[component])}


@pytest.mark.parametrize("component", CONTRACTS)
def test_identity_plan_and_chinese_schema(component):
    raw = draft(component)
    pinned = validate_algorithm_definition(raw, require_digest=False)
    assert validate_algorithm_definition(pinned) == pinned
    raw["configuration"].clear()
    assert pinned["configuration"]
    plan = algorithm_definition_plan(pinned, DIMENSIONS[component])
    assert plan["production_training_supported"]
    assert plan["array_elements"] and plan["data_checks_required_zh"]
    schema = algorithm_definition_schema(component)
    assert schema["additionalProperties"] is False
    for value in schema["properties"].values():
        assert value["description_zh"]
    for value in schema["properties"]["configuration"]["properties"].values():
        assert value["description_zh"]
    pinned["component_version"] = "2"
    with pytest.raises(ValueError, match="sha256"):
        validate_algorithm_definition(pinned)


@pytest.mark.parametrize("component,key,value", [
    ("PODReducer", "n_modes", True), ("PODReducer", "energy_threshold", 0),
    ("DMDReducer", "dt", float("nan")), ("DMDReducer", "dt", float("inf")),
    ("KrylovReducer", "expansion_point", 10**1000), ("KrylovReducer", "order", 2.5),
    ("BalancedTruncationReducer", "order", "2"), ("RBFLifter", "ridge", 0),
    ("RBFLifter", "c", -1), ("RBFLifter", "c", True),
])
def test_invalid_parameters(component, key, value):
    raw = draft(component)
    raw["configuration"][key] = value
    with pytest.raises(ValueError):
        validate_algorithm_definition(raw, require_digest=False)


@pytest.mark.parametrize("mutation", ["weights", "architecture", "missing", "null", "unknown", "unicode"])
def test_no_weights_or_implicit_fields(mutation):
    raw = draft("PODReducer")
    if mutation == "missing":
        raw["configuration"].pop("n_modes")
    elif mutation == "null":
        raw["configuration"] = None
    elif mutation == "unknown":
        raw["base_component"] = "PODDecoder"
    elif mutation == "unicode":
        raw["display_name"] = "\ud800"
    else:
        raw[mutation] = {}
    with pytest.raises(ValueError):
        validate_algorithm_definition(raw, require_digest=False)


@pytest.mark.parametrize("component", CONTRACTS)
def test_strict_dimensions_and_budget(component):
    pinned = validate_algorithm_definition(draft(component), require_digest=False)
    dims = copy.deepcopy(DIMENSIONS[component])
    key = next(iter(dims))
    for bad in (True, 2.5, "4", 0, 1_000_001):
        dims[key] = bad
        with pytest.raises(ValueError):
            algorithm_definition_plan(pinned, dims)
    dims = {key: 1_000_000 for key in DIMENSIONS[component]}
    with pytest.raises(ValueError):
        algorithm_definition_plan(pinned, dims)
    with pytest.raises(ValueError):
        algorithm_definition_plan(pinned, dict(DIMENSIONS[component], uri="file.npz"))


def test_dimension_semantics_and_array_counts():
    def pin(name):
        return validate_algorithm_definition(draft(name), require_digest=False)
    assert algorithm_definition_plan(pin("PODReducer"), DIMENSIONS["PODReducer"])["array_elements"] == {
        "snapshot_elements": 24, "basis_or_modes_elements_upper_bound": 16}
    for component, dims in (("DMDReducer", {"samples": 2, "features": 4}),
                            ("KrylovReducer", {"states": 4, "inputs": 2, "outputs": 1}),
                            ("BalancedTruncationReducer", {"states": 2, "inputs": 1, "outputs": 1})):
        with pytest.raises(ValueError):
            algorithm_definition_plan(pin(component), dims)
