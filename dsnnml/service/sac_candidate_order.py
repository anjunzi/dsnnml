"""Internal immutable SAC candidate order preparation, not admission.

The lifecycle must freshly authenticate the parent and numerical observations,
then reserve with SQLite authority_observations. This pure builder does neither.
The incremental marker intentionally keeps ordinary graph submission closed.
"""

import hashlib
import json
import re
from copy import deepcopy

from dsnnml.domain.model_graph import ModelGraph, ProductionOrder
from dsnnml.domain.sac_candidate_request import (
    candidate_request_parameters,
    resolve_sac_candidate_request,
)
from dsnnml.service.sac_runtime_preview import validate_sac_runtime

CONTRACT = "sac-candidate-order-v1"
HASH_KEYS = {"model", "checkpoint", "selected_weights", "base_card", "environment", "selected_content",
             "control_semantics", "candidate_environment"}
CHECKS = {"sac_parent_authority", "sac_parent_numerical", "sac_candidate_parameters", "control_semantics",
          "frozen_dynamics", "direct_parent_split_separation", "sac_spawn_startup_runtime"}


def _digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prepare_sac_candidate_order(parent, request, report, runtime, *, idempotency_key):
    """Return deterministic order and reservation fingerprint, without any IO.

    Same parent/key selects the same order identity; changed content changes the
    fingerprint so the existing repository must reject an idempotency conflict.
    Do not accept parent/report/runtime directly from an HTTP request.
    """
    parent, request, report, runtime = deepcopy((parent, request, report, runtime))
    from dsnnml.service.sac_candidate_parent_contract import parent_training_parameters

    if (not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 128
            or idempotency_key.strip() != idempotency_key or any(ord(c) < 32 for c in idempotency_key)):
        raise ValueError("SAC candidate requires an explicit bounded idempotency key")
    run, original = parent["run"], parent["order"]
    parent_id = run.get("job_id")
    if (not isinstance(parent_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", parent_id)
            or run.get("status") != "succeeded" or run.get("device") != "cpu"
            or run.get("order_id") != original.get("order_id") or not original.get("order_id")
            or run.get("internal_execution_contract") not in (None, "", CONTRACT)):
        raise ValueError("SAC candidate requires an owned successful CPU parent")
    graph = ModelGraph.from_dict(original["recipe_snapshot"])
    if len(graph.nodes) != 1 or graph.nodes[0].component != "SACAgent":
        raise ValueError("SAC candidate requires a standalone SAC parent")
    node = graph.nodes[0]
    if ("incremental" in node.parameters) != (run.get("internal_execution_contract") == CONTRACT):
        raise ValueError("SAC parent order and Run execution contracts differ")
    parameters, artifact = resolve_sac_candidate_request(request, parent_training_parameters(original))
    if (report.get("job_id") != parent_id or report.get("eligible") is not True or report.get("issues") != []
            or report.get("submission_status") != "not_available"
            or report.get("check_scope") != "candidate_files_and_configuration"
            or not CHECKS.issubset(set(report.get("checked", [])))):
        raise ValueError("SAC candidate requires fresh complete preflight observations")
    hashes = report.get("observed_hashes")
    if (not isinstance(hashes, dict) or set(hashes) != HASH_KEYS
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
            or artifact.checksum != "sha256:" + hashes["candidate_environment"]):
        raise ValueError("SAC candidate observations do not pin the new data")
    validate_sac_runtime(runtime, runtime)
    order_id = "sac-candidate-" + _digest([parent_id, idempotency_key])[:24]
    if order_id == original["order_id"]:
        raise ValueError("SAC candidate must own a new order")
    node.parameters.clear()
    node.parameters.update(parameters)
    order = ProductionOrder(order_id=order_id, name="SAC candidate of " + parent_id,
        recipe_snapshot=graph, data_bindings={node.node_id + ".environment": artifact.to_dict()}).to_dict()
    order.update(requested_delivery_format="onnx", initialization_policy="runtime_policy",
                 delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
    # Added only after ordinary graph serialization. Normal compilation rejects
    # this marker; the explicit lifecycle/worker adapter must validate it.
    order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"] = {
        "contract": CONTRACT, "parent_job_id": parent_id, "parent_order_id": original["order_id"],
        "parent_order_sha256": _digest(original), "observed_hashes": hashes,
        "runtime": runtime, "request_sha256": _digest({"schema_version": "1.0", "environment": artifact.to_dict(),
            "parameters": candidate_request_parameters(parameters)})}
    return {"order": order, "reservation_fingerprint": _digest(order),
            "reservation_key": "sac-candidate:" + _digest([parent_id, idempotency_key])}


def validate_prepared_sac_order(prepared, parent, request, report, runtime, *, idempotency_key):
    """Exact reconstruction detects edited lineage/config; still not authority."""
    expected = prepare_sac_candidate_order(parent, request, report, runtime, idempotency_key=idempotency_key)
    if prepared != expected:
        raise ValueError("SAC prepared order differs from pinned parent/request observations")
    return deepcopy(expected)
