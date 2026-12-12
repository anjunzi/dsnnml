"""Completed root POD with no LSTM invocation: read-only, not a retry grant."""

import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _bytes, _canonical, stage_files_valid

CONTRACT = "temporal-pod-ready-observation-v1"


def registration_observation(records, observation):
    """Bind a completed, never-trained root in the original Run transaction."""
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.s3_temporal_pod_recovery import CONTRACT as POD_CONTRACT
    from dsnnml.service.temporal_pretraining_observation import _phase_records

    _phase_records(records)
    if len(records) != 1:
        raise ValueError("completed unstarted POD requires its complete root record")
    run, order = records[0]["run"], records[0]["order"]
    keys = {"contract", "phase", "recovery_authorized", "source_job_id", "pod_stage", "request_sha256", "authority_binding"}
    if (type(observation) is not dict or set(observation) != keys or observation["contract"] != CONTRACT
            or observation["phase"] != "pod_completed_before_training" or observation["recovery_authorized"] is not False
            or observation["source_job_id"] != run["job_id"]):
        raise ValueError("completed POD phase identity invalid")
    pod = next(node for node in order["recipe_snapshot"]["nodes"] if node["component"] == "PODReducer")
    authority = run[AUTHORITY_FIELD]
    entries = [entry for entry in authority["processes"].values() if entry["role"] == "node"]
    if (len(entries) != 1 or entries[0]["node_id"] != pod["node_id"]
            or observation["request_sha256"] != entries[0]["request_sha256"]
            or observation["authority_binding"] != authority["binding"]
            or any(type(observation[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", observation[key]) is None
                   for key in ("request_sha256", "authority_binding"))):
        raise ValueError("completed POD phase differs from original invocation")
    stage = observation["pod_stage"]
    if (type(stage) is not dict or set(stage) != {"contract", "source_job_id", "manifest_sha256", "projection"}
            or stage["contract"] != POD_CONTRACT or stage["source_job_id"] != run["job_id"]
            or type(stage["manifest_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", stage["manifest_sha256"]) is None):
        raise ValueError("completed POD stage identity invalid")
    projection = stage["projection"]
    if (type(projection) is not dict or set(projection) != {"artifact_id", "version", "checksum", "source_identity", "basis_identity"}
            or projection["artifact_id"] != f"{run['job_id']}:{pod['node_id']}:coefficients"
            or type(projection["version"]) is not str or not projection["version"]
            or type(projection["checksum"]) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", projection["checksum"]) is None
            or any(type(projection[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", projection[key]) is None
                   for key in ("source_identity", "basis_identity"))):
        raise ValueError("completed POD projection identity invalid")
    return deepcopy(observation)


def _files(order, jobs_dir, source_id, *, numerical=False):
    from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
    from dsnnml.service.s3_temporal_pod_recovery import (
        inspect_stage,
        read_stage_files,
        read_temporal_artifact,
    )
    from dsnnml.service.s3_temporal_recovery import context_for
    from dsnnml.service.temporal_pretraining_observation import _empty_owned

    context = context_for(order, jobs_dir, source_id)
    root = Path(jobs_dir) / source_id
    if root.resolve(strict=True) != root.absolute():
        raise ValueError("temporal ready workspace redirected")
    network = next(node for node in order["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    name = hashlib.sha256(f"{context.stage_id}\0{context.node_id}".encode()).hexdigest()[:20] + ".json"

    def absence():
        with os.scandir(root / "stages") as entries:
            only = next(entries, None)
            if only is None or only.name != name or next(entries, None) is not None:
                raise ValueError("temporal ready source has unexplained stages")
        _empty_owned(root / "checkpoints/in_progress")
        _empty_owned(root / "temporal" / hashlib.sha256(network["node_id"].encode()).hexdigest()[:24])

    absence()
    inspect = inspect_stage if numerical else read_stage_files
    claim, store, result = inspect(context, root / "stages", source_id)
    manifest = result.restored_manifest
    if ("cache_origin" in manifest or manifest.get("schema_version") != "1.3"
            or manifest.get("execution_request_id") != f"{source_id}:{context.stage_id}:{context.node_id}"
            or manifest.get("execution_runtime") != {"run_id": source_id, "device": "cpu", "executor": "node_process"}):
        raise ValueError("temporal ready POD is not its original completed invocation")
    read_temporal_artifact(context.inputs["snapshots"], MAX_TEMPORAL_BYTES)
    absence()
    # Identity/shape were checked against this exact manifest above. Re-read
    # the bounded manifest and all artifact bytes, not another full parse of
    # the same context. Neither file facts nor absence checks are cached.
    if (hashlib.sha256(_bytes(store._path(context), 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
            or not stage_files_valid(store, manifest)):
        raise ValueError("temporal ready POD changed during observation")
    absence()
    return claim


def inspect_worker(body):
    keys = {"order", "jobs_dir", "source_id", "pod_stage"}
    if type(body) is not dict or set(body) != keys:
        raise ValueError("temporal ready inspection request differs")
    claim = _files(body["order"], body["jobs_dir"], body["source_id"], numerical=True)
    if claim != body["pod_stage"]:
        raise ValueError("temporal ready numerical source changed")
    return {"request_sha256": hashlib.sha256(_canonical(body).encode()).hexdigest(),
            "pod_stage": claim, "recovery_authorized": False}


def verify_ready_files(order, jobs_dir, records, observation, *, numerical=False):
    """Worker-visible phase bytes only, with no access to launch credentials."""
    from dsnnml.service.temporal_pretraining_observation import _phase_records

    _phase_records(records)
    if (len(records) != 1 or type(observation) is not dict
            or set(observation) != {"contract", "phase", "recovery_authorized", "source_job_id", "pod_stage",
                                    "request_sha256", "authority_binding"}
            or observation["contract"] != CONTRACT or observation["phase"] != "pod_completed_before_training"
            or observation["recovery_authorized"] is not False
            or observation["source_job_id"] != records[0]["run"]["job_id"]
            or any(type(observation[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", observation[key]) is None
                   for key in ("request_sha256", "authority_binding"))
            or _files(order, jobs_dir, observation["source_job_id"], numerical=numerical) != observation["pod_stage"]):
        raise ValueError("completed unstarted ancestor differs from retained phase")
    return observation


def verify_report(body, report):
    if (type(report) is not dict or set(report) != {"request_sha256", "pod_stage", "recovery_authorized"}
            or report["request_sha256"] != hashlib.sha256(_canonical(body).encode()).hexdigest()
            or report["recovery_authorized"] is not False or report["pod_stage"] != body["pod_stage"]
            or _files(body["order"], body["jobs_dir"], body["source_id"]) != body["pod_stage"]):
        raise ValueError("temporal ready numerical report or source changed")
    return report


def observe_root(order, jobs_dir, records, *, verified_states=None, _inspector=None):
    """Original authority checks precede this observation; it grants no execution."""
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.pod_projection_worker import verify_temporal_ready_isolated
    from dsnnml.service.s3_temporal_recovery import context_for
    from dsnnml.service.temporal_pretraining_observation import _phase_records

    # Multi-generation completed-POD import requires its own retained phase
    # proof. Never treat a trained source with a missing checkpoint as fresh.
    if len(records) != 1:
        return None
    run = records[0]["run"]
    context = context_for(order, jobs_dir, run["job_id"])
    authority = run[AUTHORITY_FIELD]
    nodes = {key: entry for key, entry in authority["processes"].items() if entry["role"] == "node"}
    request_id = f"{run['job_id']}:{context.stage_id}:{context.node_id}"
    if set(nodes) != {request_id} or nodes[request_id]["node_id"] != context.node_id:
        return None
    _phase_records(records)
    cache = {} if verified_states is None else verified_states
    identity = {"order": order, "jobs_dir": str(Path(jobs_dir).absolute()), "source_id": run["job_id"]}
    if cache:
        if len(cache) != 1:
            raise ValueError("temporal ready observation cache is ambiguous")
        key = next(iter(cache))
        body = json.loads(key)
        if (type(body) is not dict or set(body) != set(identity) | {"pod_stage"}
                or _canonical(body) != key
                or _canonical({name: body[name] for name in identity}) != _canonical(identity)):
            raise ValueError("temporal ready source changed within the same observation")
        claim = body["pod_stage"]
    else:
        claim = _files(order, jobs_dir, run["job_id"])
        body = {**identity, "pod_stage": claim}
        key = _canonical(body)
    if key not in cache:
        # Ordinary admission still isolates numerical work. Only a decoder
        # whose original PID/request/Run is verified supplies a local adapter.
        inspect = verify_temporal_ready_isolated if _inspector is None else _inspector
        cache[key] = deepcopy(inspect(body))
    # Every invocation still reads the complete source and absence checks here;
    # only the duplicate pre-read is avoided on same-observation cache hits.
    verify_report(body, cache[key])
    return {"contract": CONTRACT, "phase": "pod_completed_before_training", "recovery_authorized": False,
            "source_job_id": run["job_id"], "pod_stage": claim,
            "request_sha256": nodes[request_id]["request_sha256"], "authority_binding": authority["binding"]}
