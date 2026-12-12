"""Retain failed trained-source imports without inventing training progress."""

import hashlib
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _canonical

INVOCATION = "temporal-trained-import-invocation-v1"
CONTRACT = "temporal-trained-import-failure-observation-v1"
EVIDENCE = "temporal_trained_imports"


def declaration(run):
    from dsnnml.service.s3_temporal_recovery import FIELD, PRETRAINING_FIELD, TRAINING_FIELD

    pod, checkpoint = run.get(FIELD), run.get(TRAINING_FIELD)
    if (PRETRAINING_FIELD in run or type(pod) is not dict or type(checkpoint) is not dict
            or run.get("device") != "cpu" or run.get("execution_mode") != "thread"
            or not run.get("source_job_id") or pod.get("source_job_id") != checkpoint.get("run_id")
            or type(checkpoint.get("run_id")) is not str
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", checkpoint["run_id"]) is None
            or checkpoint["run_id"] == run["job_id"]):
        raise ValueError("trained import requires its admitted POD and actual checkpoint source")
    return {"contract": INVOCATION, "claim_sha256": hashlib.sha256(_canonical(
        {"pod": pod, "checkpoint": checkpoint}).encode()).hexdigest(), "state": "declared", "failure_snapshot": None}


def registration(records, observations):
    """Original Run transaction checks only; no file or numerical work here."""
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD
    from dsnnml.service.temporal_import_observation import validate_journal

    expected = {}
    for record in records:
        run = record["run"]
        journal = run.get(authority.FIELD, {})
        fact = journal.get("temporal_import", {})
        if fact.get("contract") != INVOCATION or fact.get("state") != "failed":
            continue
        if (validate_journal(run, journal) != "failed" or journal.get("returned") is not True
                or journal.get("processes") != {} or fact.get("failure_snapshot") is None):
            raise ValueError("trained import lacks a returned no-child owner snapshot")
        expected[run["job_id"]] = {"contract": CONTRACT, "recovery_authorized": False,
            "source_job_id": run["job_id"], "authority_binding": journal["binding"],
            "failure_snapshot": deepcopy(fact["failure_snapshot"]),
            "admitted_pod": deepcopy(run[FIELD]), "admitted_training": deepcopy(run[TRAINING_FIELD])}
    if type(observations) is not dict or _canonical(observations) != _canonical(expected):
        raise ValueError("trained import observations differ from original owner records")
    return deepcopy(expected)


def verify_files(order, jobs_dir, record, observation):
    """Worker-visible bytes and admitted identities, never a stop grant."""
    from dsnnml.service.s3_temporal_pod_recovery import read_stage_files
    from dsnnml.service.s3_temporal_recovery import (
        FIELD,
        PRETRAINING_FIELD,
        TRAINING_FIELD,
        context_for,
    )
    from dsnnml.service.temporal_import_failure_files import capture, validate

    run = record["run"]
    keys = {"contract", "recovery_authorized", "source_job_id", "authority_binding",
            "failure_snapshot", "admitted_pod", "admitted_training"}
    if (type(observation) is not dict or set(observation) != keys
            or observation["contract"] != CONTRACT or observation["recovery_authorized"] is not False
            or observation["source_job_id"] != run["job_id"] or PRETRAINING_FIELD in run
            or type(observation["authority_binding"]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", observation["authority_binding"]) is None
            or _canonical(observation["admitted_pod"]) != _canonical(run.get(FIELD))
            or _canonical(observation["admitted_training"]) != _canonical(run.get(TRAINING_FIELD))):
        raise ValueError("trained import observation differs from original admitted source")
    fact = observation["failure_snapshot"]
    validate(fact)
    copied, stage = fact["copy"], fact["stage"]
    committed = stage is not None and not stage["name"].endswith(".tmp")
    # Only a committed stage has intervening file reads below. Bracket those
    # with two captures; a partial/uncommitted import needs the final capture
    # once, not two identical full directory scans around pure comparisons.
    if committed and capture(order, jobs_dir, run["job_id"]) != fact:
        raise ValueError("trained import retained files differ from owner snapshot")
    pod = observation["admitted_pod"]
    if copied is not None and copied["name"] == "checkpoint.pt":
        if "sha256:" + copied["sha256"] != pod["projection"]["checksum"]:
            raise ValueError("trained import complete copy differs from admitted basis")
    if committed:
        context = context_for(order, jobs_dir, run["job_id"])
        claim, _, result = read_stage_files(context, Path(jobs_dir) / run["job_id"] / "stages", run["job_id"])
        manifest = result.restored_manifest
        if (claim["manifest_sha256"] != stage["sha256"]
                or _canonical(claim["projection"]) != _canonical(pod["projection"])
                or _canonical(manifest.get("cache_origin", {}).get("temporal_pod_stage")) != _canonical(pod)
                or manifest.get("schema_version") != "1.3"
                or manifest.get("execution_request_id") != f"{run['job_id']}:{context.stage_id}:{context.node_id}"
                or manifest.get("execution_runtime") != {"run_id": run["job_id"], "device": "cpu", "executor": "node_process"}):
            raise ValueError("trained import committed stage differs from its admitted basis")
    if capture(order, jobs_dir, run["job_id"]) != fact:
        raise ValueError("trained import files changed during observation")
    return observation


def observe(order, jobs_dir, records):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD

    observations = {}
    for record in records:
        run = record["run"]
        journal = run.get(authority.FIELD, {})
        fact = journal.get("temporal_import", {})
        if fact.get("contract") == INVOCATION and fact.get("state") == "failed":
            observations[run["job_id"]] = {"contract": CONTRACT, "recovery_authorized": False,
                "source_job_id": run["job_id"], "authority_binding": journal["binding"],
                "failure_snapshot": deepcopy(fact["failure_snapshot"]),
                "admitted_pod": deepcopy(run[FIELD]), "admitted_training": deepcopy(run[TRAINING_FIELD])}
    registration(records, observations)
    for record in records:
        if record["run"]["job_id"] in observations:
            verify_files(order, jobs_dir, record, observations[record["run"]["job_id"]])
    return observations


def training_indices(records, phase, imports=None):
    from dsnnml.service.s3_temporal_recovery import _trained_count

    end = _trained_count(records, phase)
    imports = {} if imports is None else imports
    ids = [record["run"]["job_id"] for record in records]
    if (type(imports) is not dict or set(imports) - set(ids[:end])
            or not end or ids[end - 1] in imports):
        raise ValueError("trained import gaps require an actual trained ancestor")
    return [i for i in range(end) if ids[i] not in imports]


def verify_sources(records, stages, training, phase, imports):
    from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD

    indices = training_indices(records, phase, imports)
    if len(stages) != len(indices) or len(training) != len(indices):
        raise ValueError("trained import actual ancestor coverage differs")
    for index, record in enumerate(records):
        run = record["run"]
        if run["job_id"] not in (imports or {}):
            continue
        following = next((n for n, actual in enumerate(indices) if actual > index), None)
        if (following is None or _canonical(run.get(FIELD)) != _canonical(stages[following])
                or _canonical(run.get(TRAINING_FIELD)) != _canonical(training[following])):
            raise ValueError("trained import lost its nearest actual trained ancestor")


def prepare_source(context, *, before_launch=False):
    """Bind physical checkpoint selection to the enrolled original logical Run."""
    import os

    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import capture_pod_process
    from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD, context_for

    runtime, metadata = context.runtime, context.runtime.metadata
    token = metadata.get("ordinary_launch_token")
    root = runtime.local_workspace()
    database = root.parent / "control_plane.sqlite3"
    if (type(token) is not dict or set(token) != {"db_path", "run_id", "nonce", "binding"}
            or token["run_id"] != runtime.run_id or Path(token["db_path"]) != database.absolute()
            or database.resolve(strict=True) != database.absolute() or root.resolve() != root.absolute()):
        raise ValueError("trained import selection requires its owned active Run")
    repository = ReadOnlyRunRepository(database)
    repository.jobs_dir = root.parent
    current = repository.get_run_with_order(runtime.run_id)
    run, order = current["run"], current["order"]
    header = deepcopy(run.get(authority.FIELD))
    source = run.get("source_job_id")
    if (run.get("status") != "running" or run.get("device") != "cpu" or run.get("execution_mode") != "thread"
            or metadata.get("resume_source_run_id") != source or not source
            or type(header) is not dict or header.get("returned") is not False
            or run.get(authority.REQUIRED) is not True or header.get("nonce") != token["nonce"]
            or header.get("binding") != token["binding"] or header["binding"] != authority._binding(run, order)
            or header.get("contract") != authority.CONTRACT or header.get("scope") != authority.SCOPE
            or header.get("mode") != "thread" or authority._status(header.get("owner")) != "running"
            or _canonical(run.get(TRAINING_FIELD)) != _canonical(metadata.get(TRAINING_FIELD))):
        raise ValueError("trained import active Run differs from its admitted source")
    actor = capture_pod_process(os.getpid())
    request_id = f"{runtime.run_id}:{context.stage_id}:{context.node_id}"
    request = NodeExecutionRequest(request_id=request_id, envelope=context.envelope, runtime=runtime)
    entry = header["processes"].get(request_id)
    if before_launch:
        if context.component != "PODReducer" or header["processes"] != {} or actor != header["owner"]:
            raise ValueError("trained import selection is not its unused owner")
    elif (context.component != "LSTMBlackbox" or type(entry) is not dict or entry.get("state") != "bound"
            or entry.get("role") != "node" or entry.get("node_id") != context.node_id
            or entry.get("process") != actor or entry.get("request_sha256") != hashlib.sha256(request.to_json().encode()).hexdigest()):
        raise ValueError("trained import selection is not its recorded training node")
    expected = context_for(order, root.parent, runtime.run_id, component=context.component,
        upstream=context.inputs.get("coefficients"), source_claim=run[TRAINING_FIELD])
    expected_metadata = dict(expected.runtime.metadata, resume_source_run_id=source,
        ordinary_launch_token=token, executor="node_process")
    if (_canonical(expected.envelope.to_dict()) != _canonical(context.envelope.to_dict())
            or _canonical(expected_metadata) != _canonical(metadata)):
        raise ValueError("trained import request differs from the immutable order")
    guard = authority.require_dispatch(repository, runtime.run_id)
    physical = run[TRAINING_FIELD]["run_id"]
    if guard is None or run[FIELD]["source_job_id"] != physical:
        raise ValueError("trained import physical source lacks its full admitted ancestry")

    def recheck():
        guard["recheck"]()
        latest = repository.get_run_with_order(runtime.run_id)
        if before_launch and latest is not None:
            latest = deepcopy(latest)
            fact = latest["run"].get(authority.FIELD, {}).get("temporal_import", {})
            if fact.get("state") == "importing":
                fact["state"] = "declared"  # Sole owner transition during this import.
        if latest != current:
            raise ValueError("trained import active Run changed during source use")

    recheck()
    return physical, deepcopy(run[FIELD]), recheck
