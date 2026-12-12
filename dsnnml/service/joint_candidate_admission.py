"""Joint authority observations and retry files; never grant submission.

No tensors, optimizers or device discovery. SQLite Run/order reads supplement
the existing bounded file/numerical previews. Rechecking detects changes but
does not lock files or replace the future atomic submission/retry reservation.
"""

import hashlib
import json
import sqlite3
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.joint_incremental import validate_frozen_joint_recipe
from dsnnml.service.candidate_parent import (
    CandidateParentError,
    _read_file,
    inspect_candidate_parent,
)
from dsnnml.service.checkpoint_integrity import inspect_checkpoint
from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity
from dsnnml.service.joint_parent_contract import joint_parent_contract
from dsnnml.service.stage_manifest import stage_fingerprint


def is_joint_order(order, *, candidate=False):
    recipe = order.get("recipe_snapshot") if isinstance(order, dict) else None
    nodes = recipe.get("nodes", []) if isinstance(recipe, dict) else []
    return isinstance(nodes, list) and any(
        isinstance(node, dict) and node.get("component") == "JointTemporalField"
        and (not candidate or isinstance(node.get("parameters"), dict) and "incremental" in node["parameters"])
        for node in nodes
    )


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _authority(repository, jobs_root, job_id, status, *, read_guard=None):
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    record = repository.get_run_with_order(job_id)
    if (not isinstance(record, dict) or not isinstance(record.get("run"), dict)
            or not isinstance(record.get("order"), dict)):
        raise ValueError("authoritative Run/order is missing")
    run, order = record["run"], record["order"]
    if run.get("job_id") != job_id or run.get("status") != status or run.get("order_id") != order.get("order_id"):
        raise ValueError("authoritative Run/order state differs")
    directory = Path(jobs_root).absolute() / job_id
    observed = []
    for filename, expected in (("order.json", order), ("status.json", run)):
        path = directory / filename
        saved = json.loads(_read_file(path, 8 * 1024 * 1024, missing_code="JOINT_AUTHORITY_MISSING",
                                     read_guard=guard))
        observed.append(path)
        # Status disk replicas may have non-admission report details; authority
        # comes from SQLite. The fields governing ownership/device must agree.
        if filename == "status.json":
            keys = ("job_id", "order_id", "status", "device", "delivery_options", "internal_execution_contract",
                    "restart", "restart_request_fingerprint")
            if not isinstance(saved, dict) or any(saved.get(key) != expected.get(key) for key in keys):
                raise ValueError("saved Run admission fields differ from authority")
        elif _canonical(saved) != _canonical(expected):
            raise ValueError("saved order differs from immutable authority")
    for path in observed:
        guard(path)
    return record


def joint_parent_authority_guard(repository, jobs_root, parent, *, read_guard=None):
    """One guard reused before/after either existing public read-only preview.

    Other model paths keep their existing behavior. A Joint-shaped file report
    forces a check even if a forged disk recipe disguised a different DB model.
    The captured observation never becomes a reusable authorization token.
    """
    initial = None
    parent = deepcopy(parent)

    def check(force=False):
        nonlocal initial
        try:
            observed = repository.get_run_with_order(parent["job_id"])
            if not force and initial is None and not is_joint_order((observed or {}).get("order")):
                return
            current = _authority(repository, jobs_root, parent["job_id"], "succeeded", read_guard=read_guard)
            joint_parent_contract(current["run"], current["order"])
            if any(current["run"].get(key) != parent.get(key) for key in ("job_id", "order_id", "status", "device")):
                raise ValueError("requested parent observation differs from authority")
            token = _canonical(current)
            if initial is not None and token != initial:
                raise ValueError("authority changed during inspection")
            initial = token
        except (CandidateParentError, KeyError, TypeError, ValueError, OSError, RecursionError, sqlite3.DatabaseError) as exc:
            raise CandidateParentError("JOINT_PARENT_AUTHORITY_INVALID",
                "Joint父任务的权威状态、不可变订单与磁盘副本不一致、缺失或在预检期间变化；请检查服务记录后重新预检。", 409) from exc

    return check


def inspect_joint_candidate_retry(repository, jobs_root, source_job_id, *, read_guard=None):
    """Internal file-only readiness observation; no Run creation or pt loading.

    Even files_verified leaves numerical ownership/Adam/RNG checks to the
    worker, and submission_status remains not_available until public admission.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    read_guard = read_guard or require_independent_path
    try:
        source = _authority(repository, jobs_root, source_job_id, "failed", read_guard=read_guard)
        order, run = source["order"], source["run"]
        profile, artifact, digest, parameters = joint_candidate_order_identity(order)
        if run.get("device") != "cpu" or run.get("delivery_options") != order.get("delivery_options", {}):
            raise ValueError("candidate source execution options disagree")
        node = profile.graph.nodes[0]
        spec = node.parameters["incremental"]
        if spec["parent_job_id"] == source_job_id:
            raise ValueError("candidate cannot be its own parent")
        parent = _authority(repository, jobs_root, spec["parent_job_id"], "succeeded", read_guard=read_guard)
        validate_frozen_joint_recipe(parent["order"]["recipe_snapshot"], order["recipe_snapshot"])
        guard = joint_parent_authority_guard(repository, jobs_root, parent["run"], read_guard=read_guard)
        guard(force=True)
        directory = Path(jobs_root).absolute() / spec["parent_job_id"]
        _, hashes = inspect_candidate_parent(parent["run"], directory / "order.json",
            directory / "onnx/blackbox_step.onnx", allow_joint_preview=True, read_guard=read_guard)
        if any(spec[key] != hashes[key] for key in ("checkpoint_sha256", "model_sha256")):
            raise ValueError("candidate parent hashes differ from the pinned order")
        fingerprint = stage_fingerprint(profile, "JointTemporalField", inputs={"training_data": artifact},
            execution_parameters=parameters, config_digest=digest)
        budget = 128 * 1024 * 1024 + 1

        def consume(amount):
            nonlocal budget
            budget -= amount
            if budget < 0:
                raise ValueError("checkpoint byte budget exceeded")

        root = Path(jobs_root).absolute() / source_job_id / "checkpoints/in_progress"
        checkpoint_paths = set()

        def checkpoint_read(path):
            read_guard(path)
            checkpoint_paths.add(path)

        path, manifest, status = inspect_checkpoint(root, "JointTemporalField", node.node_id, fingerprint,
                                                    consume=consume, read_guard=checkpoint_read)
        if path is None or not isinstance(manifest, dict):
            raise ValueError("candidate checkpoint files invalid: " + status)
        interval = node.parameters.get("checkpoint_interval_batches", 0)
        batches = manifest.get("completed_batches")
        if (path is None or type(manifest.get("completed_epoch")) is not int
                or not (0 if interval else 1) <= manifest["completed_epoch"] <= node.parameters.get("epochs", 4)
                or (not interval and "completed_batches" in manifest)
                or (interval and (type(batches) is not int or batches < 0
                    or (manifest["completed_epoch"] == 0 and batches == 0)
                    or (manifest["completed_epoch"] == node.parameters.get("epochs", 4) and batches != 0)))):
            raise ValueError("candidate complete-epoch files invalid: " + status)
        _, final_hashes = inspect_candidate_parent(parent["run"], directory / "order.json",
            directory / "onnx/blackbox_step.onnx", allow_joint_preview=True, read_guard=read_guard)
        if final_hashes != hashes:
            raise ValueError("parent artifacts changed while inspecting progress")
        guard(force=True)
        if _canonical(_authority(repository, jobs_root, source_job_id, "failed", read_guard=read_guard)) != _canonical(source):
            raise ValueError("candidate authority changed while inspecting progress")
        for checkpoint_path in checkpoint_paths:
            read_guard(checkpoint_path)
        return {"submission_status": "not_available", "checkpoint_status": "files_verified",
            "checkpoint_eligibility": "not_fully_evaluated", "source_job_id": source_job_id,
            "order_id": order["order_id"], "completed_epoch": manifest["completed_epoch"],
            **({"completed_batches": batches} if interval else {}),
            "checkpoint_sha256": manifest["sha256"], "execution_fingerprint": fingerprint,
            "order_observation_sha256": hashlib.sha256(_canonical(order).encode("utf-8")).hexdigest()}
    except (CandidateParentError, KeyError, TypeError, ValueError, OSError, RecursionError, sqlite3.DatabaseError) as exc:
        raise CandidateParentError("JOINT_CANDIDATE_RETRY_INVALID",
            "Joint候选的权威父/订单、直接失败来源或完整epoch文件检查未通过；不会搜索祖先或静默从头训练。", 409) from exc
