"""Pure variable binding shared with the actual blackbox constraint factory.

This preserves the ordinary factory's permissive behavior and strict candidate
rule selection. Construction and production admission remain outside this module.
"""

import math


def blackbox_graph_rule_spec(graph, target_node_id):
    """Original graph snapshot merge: trim/deduplicate and one shared weight."""
    from dsnnml.domain.model_graph import ComponentKind

    constraints = [node for node in graph.nodes if node.kind is ComponentKind.PHYSICS_CONSTRAINT
                   and str(node.parameters.get("target_node")) == target_node_id]
    if not constraints:
        return None
    equations, weights = [], []
    for node in constraints:
        raw = node.parameters.get("equations", [])
        if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
            raise ValueError(f"constraint {node.node_id} equations must be a list of strings")
        equations.extend(item.strip() for item in raw)
        weight = node.parameters.get("lambda_pde", .1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)):
            raise ValueError("lambda_pde must be a finite number")
        weight = float(weight)
        if weight < 0:
            raise ValueError("lambda_pde must be >= 0.0")
        weights.append(weight)
    if len({round(weight, 15) for weight in weights}) > 1:
        raise ValueError("blackbox constraint nodes must use the same lambda_pde")
    unique = list(dict.fromkeys(equations))
    return dict(enabled=bool(unique), equations=unique, lambda_pde=weights[0])


def candidate_blackbox_rule_plan(equations, weight, input_variables, output_variables):
    """Original strict factory guards, without tensor construction or admission."""
    if (not isinstance(equations, list)
            or any(not isinstance(item, str) or not item for item in equations)
            or len(set(equations)) != len(equations)):
        raise ValueError("physics candidate equations must be unique nonempty strings")
    try:
        valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight > 0
    except OverflowError:
        valid_weight = False
    if not valid_weight:
        raise ValueError("physics candidates require a finite positive weight")
    for variables in (input_variables, output_variables):
        if (not isinstance(variables, list) or not variables
                or any(not isinstance(item, str) or not item for item in variables)
                or len(set(variables)) != len(variables)):
            raise ValueError("physics candidate variables must be unique nonempty names")
    if ("energy_conservation" in equations and "W_air" in input_variables
            and "Wf" not in input_variables):
        raise ValueError("energy balance with airflow requires named Wf input")
    bindings, warnings = blackbox_rule_bindings(equations, input_variables, output_variables)
    if warnings or len(bindings) != len(equations):
        raise ValueError("all candidate physics rules must resolve without warnings")
    training = [binding["equation"] for binding in bindings if binding["equation"] != "mass_conservation"]
    if not training:
        raise ValueError("physics candidates need a prediction-dependent training rule")
    return bindings, training


def blackbox_rule_bindings(equations, input_variables, output_variables):
    bindings, warnings = [], []

    def idx(names, name):
        return names.index(name) if name in names else None

    for equation in dict.fromkeys(equations):
        kwargs = None
        if equation == "temperature_bound":
            t4, t3 = idx(output_variables, "T4"), idx(input_variables, "T3")
            if t4 is not None and t3 is not None:
                kwargs = dict(T4_idx=t4, T3_idx=t3)
        elif equation == "thrust_monotonicity":
            thrust, fuel = idx(output_variables, "F"), idx(input_variables, "Wf")
            if thrust is not None and fuel is not None:
                kwargs = dict(F_idx=thrust, Wf_idx=fuel)
        elif equation == "mass_conservation":
            fuel = idx(input_variables, "Wf")
            if fuel is not None:
                kwargs = dict(Wf_idx=fuel)
        elif equation == "sfc_consistency":
            thrust, sfc, fuel = idx(output_variables, "F"), idx(output_variables, "SFC"), idx(input_variables, "Wf")
            if thrust is not None and sfc is not None and fuel is not None:
                kwargs = dict(F_idx=thrust, SFC_idx=sfc, Wf_idx=fuel)
        elif equation == "energy_conservation":
            t4, t3, fuel = idx(output_variables, "T4"), idx(input_variables, "T3"), idx(input_variables, "Wf")
            if t4 is not None and t3 is not None:
                # Preserve the ordinary historical positional fallback; strict
                # candidates reject unnamed fuel before reaching this factory.
                kwargs = dict(T4_idx=t4, T3_idx=t3, Wf_idx=fuel if fuel is not None else 2,
                              W_air_idx=idx(input_variables, "W_air"))
        else:
            warnings.append(f"equation '{equation}' is not supported for a blackbox network")
            continue
        if kwargs is None:
            warnings.append(f"equation '{equation}' is missing required input/output variables")
        else:
            bindings.append(dict(equation=equation, kwargs=kwargs))
    return bindings, warnings
