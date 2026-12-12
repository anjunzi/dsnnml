"""Read-only evidence of an upstream failure; never a first-training grant."""

import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
from dsnnml.service.s3_temporal_pod_recovery import _bytes, _canonical

CONTRACT = "temporal-pretraining-observation-v1"
FIELD = "s3_temporal_pretraining_claim"


def _phase_records(records):
    """Require a complete all-unstarted chain, never a suffix of trained Runs."""
    from dsnnml.service.s3_temporal_recovery import FIELD as POD_FIELD
    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD, applies

    if type(records) not in (list, tuple) or not 1 <= len(records) <= 64:
        raise ValueError("temporal pretraining ancestry missing or excessive")
    ids = [record["run"]["job_id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("temporal pretraining ancestry repeats a Run")
    for index, record in enumerate(records):
        run, order = record["run"], record["order"]
        parent = ids[index + 1] if index + 1 < len(ids) else None
        if (not applies(order) or order != records[0]["order"]
                or run.get("device") != "cpu" or run.get("status") != "failed"
                or run.get("execution_mode") not in {"thread", "process"}
                or run.get("order_id") != order.get("order_id")
                or run.get("source_job_id") not in ((None, "") if parent is None else (parent,))
                or run.get("root_job_id") != ids[-1] or type(run.get("attempt")) is not int
                or run["attempt"] != len(ids) - index or order.get("initialization_policy") != "fresh"
                or POD_FIELD in run or TRAINING_FIELD in run
                or (FIELD in run if parent is None else type(run.get(FIELD)) is not dict)):
            raise ValueError("temporal pretraining ancestry or phase identity invalid")


def _registration_observation(record, observation):
    """Validate one observed phase against its immutable source invocation."""
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD

    run, order = record["run"], record["order"]
    keys = {"contract", "recovery_authorized", "phase", "source_job_id", "node_id", "upstream_node_id",
            "manifest_sha256", "execution_fingerprint", "source_checksum", "request_sha256", "authority_binding"}
    if (type(observation) is not dict or set(observation) != keys
            or observation["contract"] != CONTRACT or observation["recovery_authorized"] is not False
            or observation["phase"] != "upstream_failed_before_training"
            or observation["source_job_id"] != run["job_id"]):
        raise ValueError("temporal pretraining registration identity invalid")
    nodes = order["recipe_snapshot"]["nodes"]
    pod = next(node for node in nodes if node["component"] == "PODReducer")
    network = next(node for node in nodes if node["component"] == "LSTMBlackbox")
    source = ArtifactRef.from_value(order["data_bindings"][pod["node_id"] + ".snapshots"])
    authority = run[AUTHORITY_FIELD]
    entries = [entry for entry in authority["processes"].values() if entry["role"] == "node"]
    if (observation["node_id"] != network["node_id"] or observation["upstream_node_id"] != pod["node_id"]
            or observation["source_checksum"] != source.checksum
            or observation["authority_binding"] != authority["binding"]
            or len(entries) != 1 or entries[0]["node_id"] != pod["node_id"]
            or observation["request_sha256"] != entries[0]["request_sha256"]
            or any(type(observation[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", observation[key]) is None
                   for key in ("manifest_sha256", "execution_fingerprint", "request_sha256", "authority_binding"))):
        raise ValueError("temporal pretraining observation differs from source identity")
    return deepcopy(observation)


def registration_observation(records, evidence):
    """Bind every failed phase without I/O or granting first-training permission."""
    _phase_records(records)
    direct = _registration_observation(records[0], evidence.get("temporal_pretraining"))
    for index in range(1, len(records)):
        # Each immutable child already pins its direct failed parent. The
        # original Run transaction retains/checks all records, not just this
        # returned direct-parent observation.
        _registration_observation(records[index], records[index - 1]["run"][FIELD])
    return direct


def _empty_owned(path):
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("temporal unstarted evidence path redirected")
    if path.exists():
        with os.scandir(path) as entries:
            if next(entries, None) is not None:
                raise ValueError("temporal unstarted node has unexplained progress")


def _failed_files(order, jobs_dir, records):
    """Phase bytes only; deliberately has no access to process credentials."""
    from dsnnml.service.s3_temporal_pod_recovery import read_temporal_artifact
    from dsnnml.service.s3_temporal_recovery import context_for

    record = records[0]
    run_id = record["run"]["job_id"]
    context = context_for(order, jobs_dir, run_id)
    root = Path(jobs_dir) / run_id
    stages = root / "stages"
    name = hashlib.sha256(f"{context.stage_id}\0{context.node_id}".encode()).hexdigest()[:20] + ".json"
    pointer = stages / name
    # Select a distinct failed-phase contract, never fall back from an invalid
    # completed checkpoint or failed numerical inspection.
    before = _bytes(pointer, 1024 * 1024)
    stage = json.loads(before)
    if type(stage) is not dict or stage.get("status") != "failed":
        return None
    _phase_records(records)
    if root.resolve(strict=True) != root.absolute() or stages.resolve(strict=True) != stages.absolute():
        raise ValueError("temporal failed-stage workspace redirected")
    network = next(node for node in order["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    request_id = f"{run_id}:{context.stage_id}:{context.node_id}"
    expected = {"schema_version": "1.3", "status": "failed", "stage_id": context.stage_id,
        "node_id": context.node_id, "component": "PODReducer", "execution_fingerprint": context.execution_fingerprint,
        "cache_reusable": False, "execution_request_id": request_id,
        "execution_runtime": {"run_id": run_id, "device": "cpu", "executor": "node_process"},
        "inputs": {key: value.to_dict() for key, value in context.inputs.items()},
        "execution_envelope": context.envelope.to_dict(),
        **{key: {} for key in ("metrics", "artifacts", "artifact_integrity", "output_artifacts", "outputs")}}
    if (any(_canonical(stage.get(key)) != _canonical(value) for key, value in expected.items())
            or "cache_origin" in stage or not isinstance(stage.get("error"), str) or not stage["error"]):
        raise ValueError("temporal failed-stage identity or terminal evidence differs")

    def check_absence():
        with os.scandir(stages) as entries:
            only = next(entries, None)
            if only is None or only.name != name or next(entries, None) is not None:
                raise ValueError("temporal failed upstream has unexplained stage files")
        _empty_owned(root / "checkpoints/in_progress")
        _empty_owned(root / "temporal" / hashlib.sha256(network["node_id"].encode()).hexdigest()[:24])

    check_absence()
    read_temporal_artifact(context.inputs["snapshots"], MAX_TEMPORAL_BYTES)
    check_absence()
    if _bytes(pointer, 1024 * 1024) != before:
        raise ValueError("temporal failed upstream changed during observation")
    return {"contract": CONTRACT, "recovery_authorized": False, "phase": "upstream_failed_before_training",
        "source_job_id": run_id, "node_id": network["node_id"], "upstream_node_id": context.node_id,
        "manifest_sha256": hashlib.sha256(before).hexdigest(), "execution_fingerprint": context.execution_fingerprint,
        "source_checksum": context.inputs["snapshots"].checksum}


def _observe_failed_chain(order, jobs_dir, records):
    """Read each failed invocation once, oldest ancestors before its child."""
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.s3_temporal_recovery import context_for

    run = records[0]["run"]
    if "s3_temporal_checkpoint_claim" in run:
        # A trained source (including a failed import with no new checkpoint)
        # must go through the complete trained lineage, never the fresh phase.
        return None
    context = context_for(order, jobs_dir, run["job_id"])
    name = hashlib.sha256(f"{context.stage_id}\0{context.node_id}".encode()).hexdigest()[:20] + ".json"
    pointer = Path(jobs_dir) / run["job_id"] / "stages" / name
    before = _bytes(pointer, 1024 * 1024)
    stage = json.loads(before)
    if type(stage) is not dict or stage.get("status") != "failed":
        return None
    authority = run[AUTHORITY_FIELD]
    nodes = {key: entry for key, entry in authority["processes"].items() if entry["role"] == "node"}
    request_id = f"{run['job_id']}:{context.stage_id}:{context.node_id}"
    if set(nodes) != {request_id} or nodes[request_id]["node_id"] != context.node_id:
        raise ValueError("temporal unstarted training conflicts with recorded node invocations")
    if len(records) > 1:
        parent = _observe_failed_chain(order, jobs_dir, records[1:])
        if parent is None or _canonical(run.get(FIELD)) != _canonical(parent):
            raise ValueError("temporal failed parent differs from retained pretraining observation")
    observation = _failed_files(order, jobs_dir, records)
    if (observation is None or observation["manifest_sha256"] != hashlib.sha256(before).hexdigest()
            or _bytes(pointer, 1024 * 1024) != before):
        raise ValueError("temporal failed phase changed across invocation verification")
    return {**observation, "request_sha256": nodes[request_id]["request_sha256"],
            "authority_binding": authority["binding"]}


def observe_if_failed(order, jobs_dir, records):
    """Original stop checks first; recheck all phase bytes after the full read."""
    observation = _observe_failed_chain(order, jobs_dir, records)
    if observation is not None and len(records) > 1:
        for index, record in enumerate(records):
            phase = observation if index == 0 else records[index - 1]["run"][FIELD]
            verify_failed_files(order, jobs_dir, record, phase, records=records[index:])
    return observation


def observe_failed_ancestor(order, jobs_dir, records):
    """Locate and verify the entire failed suffix, never skip a middle Run."""
    for index in range(1, len(records)):
        observation = observe_if_failed(order, jobs_dir, records[index:])
        if observation is not None:
            return observation
    return None


def verify_failed_files(order, jobs_dir, record, observation, *, records=None):
    """Recheck failed-phase bytes, not stop permission or training eligibility."""
    keys = {"request_sha256", "authority_binding"}
    if (type(observation) is not dict or any(type(observation.get(key)) is not str
            or re.fullmatch(r"[0-9a-f]{64}", observation[key]) is None for key in keys)):
        raise ValueError("temporal failed ancestor observation identity missing")
    retained = [record] if records is None else records
    if not retained or retained[0] != record:
        raise ValueError("temporal failed file recheck differs from retained Run")
    actual = _failed_files(order, jobs_dir, retained)
    if actual is None or _canonical(actual) != _canonical({k: v for k, v in observation.items() if k not in keys}):
        raise ValueError("temporal failed ancestor files changed")
    return observation
