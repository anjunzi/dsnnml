"""Reconstruct a completed candidate parent's contract without tensor imports.

This validates structure and immutable order bindings, not repository authority.
Callers must still authenticate the Run, stage and numerical artifacts.
"""

import re
from copy import deepcopy

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_candidate_request import candidate_request_parameters
from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.service.sac_candidate_order import CONTRACT, HASH_KEYS, _digest
from dsnnml.service.sac_runtime_preview import validate_sac_runtime


def parent_training_parameters(order):
    """Normalize an already authenticated parent; never relax public graph parsing."""
    raw = order["recipe_snapshot"]["nodes"][0]["parameters"]
    return candidate_parent_contract(order)[0] if "incremental" in raw else sac_parameters(raw)


def candidate_parent_contract(order):
    node = order["recipe_snapshot"]["nodes"][0]
    parameters = deepcopy(node["parameters"])
    spec = parameters.pop("incremental")
    keys = {"contract", "parent_job_id", "parent_order_id", "parent_order_sha256",
            "observed_hashes", "runtime", "request_sha256"}
    if not isinstance(spec, dict) or set(spec) != keys or spec["contract"] != CONTRACT:
        raise ValueError("invalid SAC candidate parent order contract")
    for key in ("parent_job_id", "parent_order_id"):
        if not isinstance(spec[key], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec[key]):
            raise ValueError("invalid SAC candidate parent identity")
    if spec["parent_order_id"] == order["order_id"]:
        raise ValueError("SAC candidate order cannot inherit itself")
    hashes = spec["observed_hashes"]
    if not isinstance(hashes, dict) or set(hashes) != HASH_KEYS:
        raise ValueError("incomplete SAC candidate parent observations")
    for value in [spec["parent_order_sha256"], spec["request_sha256"], *hashes.values()]:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid SAC candidate parent digest")
    validate_sac_runtime(spec["runtime"], spec["runtime"])
    parameters = sac_parameters(parameters)
    artifact = ArtifactRef.from_value(order["data_bindings"][node["node_id"] + ".environment"])
    request = dict(schema_version="1.0", environment=artifact.to_dict(),
                   parameters=candidate_request_parameters(parameters))
    if (artifact.checksum != "sha256:" + hashes["candidate_environment"]
            or _digest(request) != spec["request_sha256"]
            or order.get("initialization_policy") != "runtime_policy"
            or order.get("delivery_options") != {"onnx_simplify": False, "fmu_readiness_check": False}):
        raise ValueError("SAC candidate parent request differs from owned order")
    return parameters, spec


def check_candidate_initialization(identity, spec):
    """Bind direct initialization to admission's pinned parent content digest."""
    if (not isinstance(identity, dict) or set(identity) != {"contract", "parent_training_id",
            "parent_weights_sha256", "parent_selected_episode", "parent_environment_sha256"}
            or identity.get("contract") != "sac-candidate-initialization-v1"
            or identity.get("parent_training_id") != spec["parent_order_id"]
            or identity.get("parent_weights_sha256") != spec["observed_hashes"]["selected_content"]
            or type(identity.get("parent_selected_episode")) is not int
            or identity["parent_selected_episode"] < 1
            or not isinstance(identity.get("parent_environment_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity["parent_environment_sha256"])):
        raise ValueError("SAC candidate initialization differs from admitted parent")
    return deepcopy(identity)
