"""Pure algorithm definition samples; no test-framework dependency."""

from dsnnml.domain.algorithm_definition import CONTRACTS

CONFIGS = {
    "PODReducer": {"n_modes": None, "energy_threshold": .99},
    "DMDReducer": {"n_modes": None, "energy_threshold": .99, "dt": 1.0},
    "KrylovReducer": {"order": 2, "expansion_point": 0},
    "BalancedTruncationReducer": {"order": 2},
    "RBFLifter": {"c": None, "ridge": .000001},
}


def draft(component):
    return {"schema_version": "1.0", "component_id": "custom:example", "component_version": "1",
            "display_name": "配置示例", "base_component": component,
            "configuration": dict(CONFIGS[component], contract=CONTRACTS[component])}
