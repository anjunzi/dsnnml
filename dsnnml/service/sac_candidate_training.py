"""Owned candidate episode persistence; no public admission or ONNX publication."""

import json
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.sac_candidate_execution import fit_sac_candidate_order
from dsnnml.service.sac_candidate_order import CONTRACT, _digest
from dsnnml.service.sac_training import _load, validate_progress_envelope
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def train_sac_candidate_run(repository, jobs_root, job_id, *, check=lambda point: None,
                            on_selected_weights=None, checkpoint_interval_steps=0):
    """Authenticate child/direct source, persist complete episodes, return fit.

    Only the service-owned lifecycle may register this execution contract.
    No ancestor search, Actor-only resume or silent restart on missing progress.
    """
    jobs_root = Path(jobs_root).absolute()
    interval = checkpoint_interval_steps
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid SAC candidate checkpoint step interval")

    def observe(run_id, status):
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
            raise ValueError("invalid SAC candidate Run ID")
        record = deepcopy(repository.get_run_with_order(run_id))
        run, order = record["run"], record["order"]
        if (run.get("job_id") != run_id or run.get("status") != status or run.get("device") != "cpu"
                or run.get("internal_execution_contract") != CONTRACT or run.get("order_id") != order.get("order_id")
                or run.get("delivery_options") != order.get("delivery_options")):
            raise ValueError("SAC candidate Run differs from its authoritative execution contract")
        root = jobs_root / run_id
        if root.resolve() != root or not root.is_dir():
            raise ValueError("SAC candidate workspace must be an existing owned directory")
        for filename, expected in (("order.json", order), ("status.json", run)):
            saved = json.loads(_read_file(root / filename, 8 * 1024 * 1024, missing_code="SAC_CANDIDATE_AUTHORITY_MISSING"))
            keys = ("job_id", "order_id", "status", "device", "internal_execution_contract", "delivery_options",
                    "source_job_id", "root_job_id", "attempt")
            if (filename == "order.json" and saved != expected
                    or filename == "status.json" and any(saved.get(k) != run.get(k) for k in keys)):
                raise ValueError("SAC candidate disk replica differs from authority")
        return record

    check("sac_candidate_child_authority")
    current = observe(job_id, "running")
    order, run = current["order"], current["run"]
    node = order["recipe_snapshot"]["nodes"][0]
    configured = node["parameters"].get("checkpoint_interval_steps", 0)
    if type(configured) is not int or configured < 0 or (interval and configured and interval != configured):
        raise ValueError("invalid or conflicting SAC candidate checkpoint interval")
    interval = interval or configured
    spec = node["parameters"]["incremental"]
    if spec.get("contract") != CONTRACT or spec["parent_job_id"] == job_id:
        raise ValueError("SAC candidate cannot execute as its own model parent")
    source_id = run.get("source_job_id", "")
    source = None
    if source_id:
        if source_id in {job_id, spec["parent_job_id"]}:
            raise ValueError("SAC retry source must be a direct candidate, not the model parent")
        source = observe(source_id, "failed")
        if (source["order"] != order or run.get("root_job_id") != source["run"].get("root_job_id")
                or type(run.get("attempt")) is not int or type(source["run"].get("attempt")) is not int
                or run["attempt"] != source["run"]["attempt"] + 1):
            raise ValueError("SAC direct retry must retain its immutable order and lineage")
    elif run.get("root_job_id") != job_id or type(run.get("attempt")) is not int or run["attempt"] != 1:
        raise ValueError("SAC initial Run must own its root lineage")

    def recheck():
        check("sac_candidate_child_authority")
        if observe(job_id, "running") != current or source is not None and observe(source_id, "failed") != source:
            raise ValueError("SAC candidate or direct source changed during execution")

    root = jobs_root / job_id / "checkpoints/in_progress"
    if root.resolve() != root:
        raise ValueError("invalid SAC candidate checkpoint directory")
    store = RunCheckpointStore(root, component="SACAgent", node_id=node["node_id"],
        execution_fingerprint=_digest({"contract": CONTRACT, "order": order}), run_id=job_id,
        write_guard=require_independent_path)
    saved, status = _load(store, root)
    used_source = job_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("invalid local SAC candidate progress: " + status)
    if saved is None and source_id:
        saved, status = _load(store, jobs_root / source_id / "checkpoints/in_progress")
        if saved is None:
            raise ValueError("direct SAC candidate progress required: " + status)
        used_source = source_id
    if saved is not None:
        validate_progress_envelope(saved, interval)

    def persist(state):
        recheck()
        store.save({"sac_state": state}, completed_epoch=state["completed_episode"],
                   **({"completed_batches": state["completed_steps"]} if interval else {}))

    recheck()
    policy, report = fit_sac_candidate_order(repository, jobs_root, order, check=check,
        resume=saved["sac_state"] if saved else None, on_episode=persist, on_resume=persist,
        on_selected_weights=on_selected_weights, checkpoint_interval_steps=interval,
        on_step=persist if interval else None)
    recheck()
    report["resume_source_job_id"] = used_source if saved is not None else ""
    return policy, report
