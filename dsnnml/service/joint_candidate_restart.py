"""Explicit no-progress Joint restart into a new immutable order and Run.

This is not retry fallback. Inspect only the direct failed initial Run; any
progress residue or completed delivery blocks restart. Never delete evidence.
"""

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from dsnnml.service.candidate_parent import CandidateParentError, _read_file
from dsnnml.service.joint_candidate_admission import _authority, _canonical
from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity
from dsnnml.service.joint_parent_contract import CONTRACT
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError


@contextmanager
def errors():
    try:
        yield
    except CandidateParentError:
        raise
    except AuthorityChangedError as exc:
        raise CandidateParentError("JOINT_PARENT_AUTHORITY_INVALID", "重启来源或父模型权威记录变化，请重新预检。", 409) from exc
    except OrderConflictError as exc:
        raise CandidateParentError("JOB_RESTART_CONFLICT", "重启幂等键已对应不同请求；请核对原请求，不自动换键执行。", 409) from exc
    except RuntimeError as exc:
        raise CandidateParentError("JOINT_RESTART_REQUEST_FAILED", "重启受理或派发失败，可能已有failed Run；用相同请求查询，不自动换键。", 409) from exc
    except (KeyError, TypeError, ValueError, OSError, RecursionError, sqlite3.DatabaseError) as exc:
        raise CandidateParentError("JOINT_RESTART_INVALID", "重启来源、不可变订单、父模型或无进度检查未通过；未静默改为新训练。", 409) from exc


def _entry(path):
    """Absence is distinct from unreadable, redirected or dangling entries."""
    if path.resolve() != path.absolute():
        raise ValueError("restart observation cannot follow redirected paths")
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    if path.is_symlink():
        raise ValueError("restart observation cannot follow links")
    return True


def no_progress(directory, *, read_guard=None):
    """Conservative bounded observation, not proof files were never removed."""
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    observed = set()

    def check(path):
        guard(path)
        observed.add(path)

    def entry(path):
        check(path)
        return _entry(path)

    progress = directory / "checkpoints/in_progress"
    if entry(progress):
        if not progress.is_dir() or next(progress.iterdir(), None) is not None:
            raise CandidateParentError("JOINT_RESTART_PROGRESS_PRESENT",
                "发现检查点或残留进度文件；请检查原样retry资格，不能用重启绕过损坏进度，也不要为重启删除文件。", 409)
    for path in (directory / "card.json", directory / "onnx/blackbox_step.onnx"):
        if entry(path):
            raise CandidateParentError("JOINT_RESTART_PROGRESS_PRESENT", "已有交付制品，不能判定为无进度失败；请核对原样retry。", 409)
    stages = directory / "stages"
    if entry(stages):
        if not stages.is_dir():
            raise ValueError("stage directory is invalid")
        for index, path in enumerate(stages.iterdir()):
            if index > 0 or path.suffix != ".json":
                raise ValueError("restart stage inspection exceeds single-node scope")
            stage = json.loads(_read_file(path, 1024 * 1024, missing_code="JOINT_RESTART_INVALID", read_guard=check))
            if (not isinstance(stage, dict) or stage.get("component") != "JointTemporalField"
                    or stage.get("status") not in {"pending", "running", "failed", "canceled"}):
                raise CandidateParentError("JOINT_RESTART_PROGRESS_PRESENT", "发现完成阶段或无法确认的阶段记录，禁止无进度重启。", 409)
    for path in observed:
        guard(path)


def source_observation(manager, job_id):
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
        raise ValueError("restart source must be a safe owned Run ID")
    source = _authority(manager._orders, manager.jobs_dir, job_id, "failed", read_guard=manager.validate_storage_read)
    run, order = source["run"], source["order"]
    joint_candidate_order_identity(order)
    if (run.get("internal_execution_contract") != CONTRACT or run.get("source_job_id")
            or run.get("root_job_id") != job_id or type(run.get("attempt")) is not int or run["attempt"] != 1
            or run.get("device") != "cpu" or run.get("delivery_options") != order.get("delivery_options", {})):
        raise ValueError("restart requires a lifecycle-owned initial failed CPU candidate, never a retry Run")
    no_progress(Path(manager.jobs_dir).absolute() / job_id, read_guard=manager.validate_storage_read)
    return source


def _proposal(source, body):
    # Request fields have already been validated by the public schema; internal
    # callers cross the same contract so whitespace/unknown modes cannot bypass it.
    from dsnnml.service.schemas import JobRestartRequest

    body = JobRestartRequest(**body).model_dump()
    source_id = source["run"]["job_id"]
    token = hashlib.sha256((source_id + "\0" + body["idempotency_key"]).encode()).hexdigest()[:24]
    order = deepcopy(source["order"])
    order["order_id"] = "po-restart-" + token
    details = {"mode": body["mode"], "source_job_id": source_id,
        "source_order_id": source["order"]["order_id"], "reason": body["reason"]}
    fingerprint = hashlib.sha256(_canonical({"restart": details, "order": order}).encode()).hexdigest()
    return order, "restart-" + token, details, fingerprint


def _existing(manager, job_id, order, details, fingerprint):
    record = manager._orders.get_run_with_order(job_id)
    if record is None:
        return None
    run = record["run"]
    if (record["order"] != order or run.get("restart") != details
            or run.get("restart_request_fingerprint") != fingerprint
            or run.get("internal_execution_contract") != CONTRACT
            or run.get("source_job_id") or run.get("root_job_id") != job_id or run.get("attempt") != 1):
        raise OrderConflictError("restart request identity differs")
    return run


def report(manager, job_id, body):
    from dsnnml.service.joint_candidate_api import _require_available
    from dsnnml.service.joint_candidate_lifecycle import _observe, _unchanged

    result = dict(schema_version="1.0", job_id=job_id, check_scope="restart_from_parent_admission",
        eligible=False, idempotent_replay=False, existing_job_id=None, checked=[], issues=[],
        pending_checks=["parent_tensor_state", "data_artifacts", "device_capacity", "training_and_quality"])
    try:
        with errors():
            _require_available(manager)
            source = source_observation(manager, job_id)
            parent = _observe(manager, source["order"])[0]
            order, proposed, details, fingerprint = _proposal(source, body)
            existing = _existing(manager, proposed, order, details, fingerprint)
            _unchanged(manager, source)
            _unchanged(manager, parent)
            no_progress(Path(manager.jobs_dir).absolute() / job_id, read_guard=manager.validate_storage_read)
            result.update(eligible=True, idempotent_replay=existing is not None,
                existing_job_id=proposed if existing is not None else None,
                checked=["owned_initial_failed_candidate", "source_order", "no_progress_files",
                    "parent_authority_and_files", "idempotency"])
    except CandidateParentError as exc:
        result["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    return result


def restart(manager, job_id, body):
    from dsnnml.service.joint_candidate_lifecycle import _info, _preflight, _supported, _unchanged

    with errors():
        from dsnnml.service.joint_candidate_api import _require_available

        _require_available(manager)
        _supported(manager)
        source = source_observation(manager, job_id)
        order, proposed, details, fingerprint = _proposal(source, body)
        parent = _preflight(manager, order)
        _unchanged(manager, source)
        no_progress(Path(manager.jobs_dir).absolute() / job_id, read_guard=manager.validate_storage_read)
        initial = _info(manager, order, proposed)
        initial.update(restart=details, restart_request_fingerprint=fingerprint)
        _, replayed = manager._orders.reserve(order=order, job_id=proposed, request_fingerprint=fingerprint,
            idempotency_key=None, initial_run=initial, authority_observations=(source, parent))
        # Return the original restart Run, not a later retry of its new order.
        if replayed:
            existing = _existing(manager, proposed, order, details, fingerprint)
            if existing is None:
                raise OrderConflictError("restart reservation has no initial Run")
            return existing, True
        return manager._enqueue_run(initial, order, reserved=True), False


def execution_source(manager, run, order):
    """Revalidate restart origin before/after execution, also on its own retries."""
    details = run.get("restart")
    if details is None:
        return None
    if (not isinstance(details, dict) or set(details) != {"mode", "source_job_id", "source_order_id", "reason"}
            or details["mode"] != "from_parent" or not isinstance(details["reason"], str)
            or not details["reason"].strip() or len(details["reason"]) > 500
            or details["source_job_id"] in {run["job_id"], run.get("source_job_id")}):
        raise ValueError("invalid restart lineage")
    source = source_observation(manager, details["source_job_id"])
    expected = deepcopy(source["order"])
    if details["source_order_id"] != expected["order_id"] or order["order_id"] == expected["order_id"]:
        raise ValueError("restart requires a different order")
    expected["order_id"] = order["order_id"]
    fingerprint = hashlib.sha256(_canonical({"restart": details, "order": expected}).encode()).hexdigest()
    if expected != order or run.get("restart_request_fingerprint") != fingerprint:
        raise ValueError("restart must preserve the complete source order except identity")
    return source
