"""Internal immutable-order adapter, not HTTP or JobManager admission.

The public graph compiler still rejects Joint candidates. This module prepares
only the existing node transport; it never grants authority to submit or retry.
Completed-stage caches are deliberately disabled: owned epoch recovery must
revalidate the pinned parent, new data and numerical state on every execution.
"""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactBindingSet, ArtifactRef
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.joint_incremental import _profile
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.candidate_parent import _read_file


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def joint_candidate_order_identity(order):
    """Pure bounded-contract preparation; no file/model/device access.

    Reattach only the already validated incremental specification to an internal
    profile. Never pass this as proof of public production readiness.
    """
    order = deepcopy(order)
    if not isinstance(order, dict):
        raise ValueError("joint candidate requires an immutable order")
    candidate_id = order.get("order_id")
    if (not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id)
            or order.get("device", "cpu") != "cpu" or order.get("requested_delivery_format", "onnx") != "onnx"
            or order.get("initialization_policy", "runtime_policy") != "runtime_policy"
            or order.get("configuration_source") is not None):
        raise ValueError("joint candidate requires its stable order ID, CPU/ONNX and runtime_policy")
    options = order.get("delivery_options", {})
    if (not isinstance(options, dict) or set(options) - {"onnx_simplify", "fmu_readiness_check"}
            or any(value is not False for value in options.values())):
        raise ValueError("joint candidate optional delivery processing must be disabled")
    profile, spec = _profile(order.get("recipe_snapshot"), candidate=True)
    profile.graph.nodes[0].parameters["incremental"] = deepcopy(spec)
    node = profile.graph.nodes[0]
    raw_bindings = order.get("data_bindings")
    if not isinstance(raw_bindings, dict) or set(raw_bindings) != {node.node_id + ".training_data"}:
        raise ValueError("joint candidate requires exactly its owned training_data binding")
    source = ArtifactRef.from_value(raw_bindings[node.node_id + ".training_data"])
    if (source.kind != "dataset" or source.format not in {"npz", "application/x-npz"}
            or not source.checksum or not source.metadata.get("dataset_version")
            or source.metadata.get("contract_id") != "same-grid-temporal-v1"):
        raise ValueError("joint candidate requires a versioned checksum-pinned same-grid dataset")
    parameters = {**options, "__joint_candidate_contract__": "1.0", "__joint_candidate_order__": candidate_id,
        "__joint_candidate_order_binding__": hashlib.sha256(_canonical(order).encode("utf-8")).hexdigest()}
    return profile, source, execution_config_digest(profile, order), parameters


@dataclass(frozen=True)
class JointCandidateRuntime:
    profile: object
    bindings: ArtifactBindingSet
    config_digest: str
    metadata: dict


def prepare_joint_candidate_runtime(ctx):
    """Validate service-owned execution context and its explicit direct retry.

    Saved status/order checks supplement, not replace, future JobManager
    authority. Malformed or missing explicit sources never become fresh runs.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    def check():
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested("joint_candidate_order_prepare")

    check()
    order = deepcopy(ctx.extra.get("production_order"))
    profile, source, digest, _ = joint_candidate_order_identity(order)
    root = Path(ctx.job_dir).absolute()
    if (not isinstance(ctx.job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", ctx.job_id)
            or root.name != ctx.job_id or root.resolve() != root or not root.is_dir()
            or ctx.device != "cpu" or ctx.delivery_options != order.get("delivery_options", {})
            or ModelGraph.from_dict(ctx.extra.get("model_graph")).to_dict() != profile.graph.to_dict()):
        raise ValueError("joint candidate execution context differs from its owned order")
    for path, relative in ((ctx.events_path, "events.jsonl"), (ctx.card_path, "card.json"),
                           (ctx.model_path or root / "onnx/blackbox_step.onnx", "onnx/blackbox_step.onnx")):
        if Path(path).absolute() != root / relative or Path(path).resolve() != root / relative:
            raise ValueError("joint candidate delivery paths must stay at owned Run locations")
    spec = profile.graph.nodes[0].parameters["incremental"]
    if spec["parent_job_id"] == ctx.job_id:
        raise ValueError("joint model parent cannot be the candidate Run")
    sources = ctx.extra.get("run_resume_sources", [])
    stages = ctx.extra.get("stage_restore_sources", [])
    if not isinstance(sources, (list, tuple)) or len(sources) > 1 or not isinstance(stages, (list, tuple)):
        raise ValueError("joint candidate permits only one explicit direct retry source")
    source_id = ""
    observed = []
    if sources:
        item = sources[0]
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("joint candidate retry source is malformed")
        source_id, path = item
        if (not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_id)
                or source_id in {ctx.job_id, spec["parent_job_id"]}):
            raise ValueError("joint candidate retry must be a different Run, not its model parent")
        directory = root.parent / source_id
        require_independent_path(directory)
        if Path(path).absolute() != directory or directory.resolve() != directory or not directory.is_dir():
            raise ValueError("joint candidate retry source must be an existing owned sibling")
        check()
        observed = [directory / "status.json", directory / "order.json"]
        status = json.loads(_read_file(observed[0], 8 * 1024 * 1024, missing_code="CANDIDATE_SOURCE_MISSING",
                                      read_guard=require_independent_path))
        saved = json.loads(_read_file(observed[1], 8 * 1024 * 1024, missing_code="CANDIDATE_SOURCE_MISSING",
                                     read_guard=require_independent_path))
        if (not isinstance(status, dict) or status.get("job_id") != source_id or status.get("status") != "failed"
                or status.get("order_id", order["order_id"]) != order["order_id"]
                or _canonical(saved) != _canonical(order)):
            raise ValueError("joint candidate direct retry requires the same immutable order and failed Run")
        if stages and (len(stages) != 1 or not isinstance(stages[0], (tuple, list)) or len(stages[0]) != 2
                or stages[0][0] != source_id or Path(stages[0][1]).absolute() != directory / "stages"):
            raise ValueError("joint candidate stage source disagrees with direct retry")
    elif stages:
        raise ValueError("joint candidate cannot restore stages without a direct retry source")
    check()
    # A new independent graph ensures no caller-owned object is mutated.
    profile = replace(profile, graph=ModelGraph.from_dict(profile.graph.to_dict()))
    for path in observed:
        require_independent_path(path)
    return JointCandidateRuntime(profile,
        ArtifactBindingSet.from_raw(profile.graph, {profile.graph.nodes[0].node_id + ".training_data": source.to_dict()}),
        digest, {"execution_shape": "joint_temporal_v1", "requested_delivery_format": "onnx",
            "resume_source_run_id": source_id,
            "joint_candidate": {"candidate_id": order["order_id"], "recipe": deepcopy(order["recipe_snapshot"])}})
