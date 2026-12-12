"""Read-only SAC parent file evidence; never candidate admission or tensor loading.

SQLite is authoritative. Before/after observations detect changes, not lock files.
Numerical snapshot/environment validation must still run in an isolated worker.
"""

import hashlib
import json
import re
import sqlite3
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.sac_semantics import validate_control_semantics
from dsnnml.service.candidate_parent import CandidateParentError, _read_file
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.sac_candidate_order import CONTRACT, _digest
from dsnnml.service.sac_candidate_parent_contract import (
    candidate_parent_contract,
    check_candidate_initialization,
)
from dsnnml.service.stage_manifest import stage_fingerprint


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def inspect_sac_parent_files(repository, jobs_root, job_id, *, read_guard=None):
    """Observe owned ordinary/fresh/candidate CPU parent files, without a new Run.

    Returns only hashes/identity, never a reusable authorization token. Successful
    file checks explicitly leave numerical eligibility and submission unavailable.
    Total artifact reads are bounded to 64 MiB per observation (two observations).
    """
    try:
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
            raise ValueError("invalid parent Run ID")
        root = Path(jobs_root).absolute() / job_id

        def read(path, limit, *, missing_code):
            if read_guard is not None:
                read_guard(path)
            value = _read_file(path, limit, missing_code=missing_code)
            if read_guard is not None:
                read_guard(path)
            return value

        def observe():
            record = repository.get_run_with_order(job_id)
            run, order = record["run"], record["order"]
            if (run.get("job_id") != job_id or run.get("status") != "succeeded"
                    or run.get("order_id") != order.get("order_id") or not order.get("order_id")
                    or run.get("device") != "cpu"
                    or order.get("requested_delivery_format") != "onnx"
                    or run.get("delivery_options") != order.get("delivery_options", {})):
                raise ValueError("parent must be an owned successful CPU Run")
            for filename, expected in (("order.json", order), ("status.json", run)):
                saved = json.loads(read(root / filename, 8 * 1024 * 1024,
                                             missing_code="SAC_PARENT_AUTHORITY_INVALID"))
                keys = ("job_id", "order_id", "status", "device", "delivery_options", "internal_execution_contract")
                if (filename == "order.json" and _canonical(saved) != _canonical(expected)
                        or filename == "status.json" and any(saved.get(k) != expected.get(k) for k in keys)):
                    raise ValueError("disk replica differs from authoritative order/Run")
            snapshot = deepcopy(order["recipe_snapshot"])
            spec = None
            if run.get("internal_execution_contract"):
                if run["internal_execution_contract"] != CONTRACT:
                    raise ValueError("unsupported parent execution contract")
                normalized, spec = candidate_parent_contract(order)
                if spec["parent_job_id"] == job_id:
                    raise ValueError("candidate Run cannot inherit itself")
                snapshot["nodes"][0]["parameters"] = normalized
            graph = ModelGraph.from_dict(snapshot)
            profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
            if len(graph.nodes) != 1 or graph.nodes[0].component != "SACAgent":
                raise ValueError("requires standalone SAC")
            node = graph.nodes[0]
            if "incremental" in node.parameters:
                raise ValueError("requires normalized SAC parameters")
            bindings = order["data_bindings"]
            if set(bindings) != {node.node_id + ".environment"}:
                raise ValueError("requires exactly the owned environment binding")
            source = ArtifactRef.from_value(bindings[node.node_id + ".environment"])
            if (source.format not in {"npz", "application/x-npz"} or not source.checksum
                    or source.metadata.get("contract_id", "offline-control-v1") != "offline-control-v1"):
                raise ValueError("requires pinned control environment")
            raw = source.metadata["control_semantics"]
            semantics = validate_control_semantics(raw, len(raw["state_variables"]), len(raw["action_variables"]))
            parameters = {**order.get("delivery_options", {}), "__sac_episode_contract__": "1.0",
                          "__sac_episode_order__": order["order_id"]}
            fingerprint = stage_fingerprint(profile, "SACAgent", inputs={"environment": source},
                execution_parameters=parameters, config_digest=execution_config_digest(profile, order))
            if spec is not None:
                fingerprint = _digest({"contract": CONTRACT, "order": order})
                if spec["observed_hashes"]["control_semantics"] != semantics["sha256"]:
                    raise ValueError("candidate parent semantics differ from admission")
            remaining, stage, hashes = 64 * 1024 * 1024, None, {}
            for key in ("model", "checkpoint", "selected_weights", "base_card"):
                path, size, manifest = _stage_snapshot_location(root, "SACAgent", key, read_guard=read_guard)
                if stage is not None and manifest != stage:
                    raise ValueError("stage changed while reading artifacts")
                stage = manifest
                if (stage.get("execution_fingerprint") != fingerprint or stage.get("node_id") != node.node_id
                        or stage.get("stage_id") != profile.stage_id("SACAgent")
                        or stage["execution_runtime"].get("device") != "cpu"):
                    raise ValueError("stage differs from authoritative execution")
                data = read(path, min(remaining, 32 * 1024 * 1024), missing_code="SAC_PARENT_ARTIFACT_INVALID")
                remaining -= len(data)
                hashes[key] = hashlib.sha256(data).hexdigest()
                if len(data) != size or hashes[key] != stage["artifact_integrity"][key]["sha256"]:
                    raise ValueError("artifact integrity mismatch")
                if key == "base_card":
                    card = json.loads(data)
                    summary = stage["outputs"]["summary"]
                    if (card.get("job_id") != job_id or card.get("training", {}).get("control_semantics") != semantics
                            or summary.get("control_semantics") != semantics
                            or card.get("component_definition") != node.parameters.get("component_definition")):
                        raise ValueError("delivered parent semantics/definition mismatch")
                    identity = card.get("training", {}).get("candidate_initialization")
                    if spec is not None:
                        check_candidate_initialization(identity, spec)
                        if summary.get("candidate_initialization") != identity:
                            raise ValueError("candidate parent stage lineage differs")
                    elif "candidate_initialization" in card.get("training", {}):
                        raise ValueError("ordinary parent cannot carry candidate initialization")
            return {"authority": _canonical(record), "stage": _canonical(stage), "hashes": hashes,
                    "fingerprint": fingerprint, "semantics": semantics["sha256"], "order_id": order["order_id"]}

        first = observe()
        if observe() != first:
            raise ValueError("parent authority or artifacts changed during inspection")
        return {"parent_job_id": job_id, "order_id": first["order_id"], "file_status": "verified",
                "eligibility": "not_fully_evaluated", "submission_status": "not_available",
                "artifact_sha256": first["hashes"], "execution_fingerprint": first["fingerprint"],
                "control_semantics_sha256": first["semantics"]}
    except (CandidateParentError, KeyError, TypeError, ValueError, AttributeError, OSError,
            RecursionError, sqlite3.DatabaseError) as exc:
        raise CandidateParentError("SAC_PARENT_AUTHORITY_INVALID",
            "SAC父Run、权威订单、控制语义或完成阶段制品不一致、缺失或检查期间变化；候选资格未通过。", 409) from exc
