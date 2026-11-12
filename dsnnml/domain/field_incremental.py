"""Fixed condition-to-field candidate policy, shared by admission and identity."""

import math

from dsnnml.domain.incremental import validate_incremental


def field_candidate_budget(parameters):
    validate_incremental(parameters.get("incremental"), component="FieldSurrogate")
    if "hpo" in parameters:
        raise ValueError("FieldSurrogate candidates do not support HPO")
    budget = {key: parameters.get(key, default) for key, default in
              (("epochs", 4), ("batch_size", 8), ("lr", .001), ("seed", 42))}
    if (type(budget["epochs"]) is not int or not 1 <= budget["epochs"] <= 256
            or type(budget["batch_size"]) is not int or not 1 <= budget["batch_size"] <= 1024
            or type(budget["seed"]) is not int or not 0 <= budget["seed"] < 2**32
            or type(budget["lr"]) not in (int, float) or not math.isfinite(budget["lr"])
            or not 0 < budget["lr"] <= 1):
        raise ValueError("invalid field candidate budget")
    return budget


def field_execution_parameters(delivery_options, candidate_id=None):
    # Batched validation affects reduction order and best-epoch selection;
    # keep the ordinary v2 identity unchanged, without a second runner constant.
    parameters = {**delivery_options, "__field_surrogate_artifact_contract__": "2.0",
                  "__field_surrogate_execution_contract__": "2.0"}
    if candidate_id is not None:
        parameters.update(__field_surrogate_candidate_contract__="1.0",
                          __field_surrogate_candidate_order__=candidate_id)
    return parameters
